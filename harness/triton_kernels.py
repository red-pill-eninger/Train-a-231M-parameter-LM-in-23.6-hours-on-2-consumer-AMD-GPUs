"""Triton kernels used where PyTorch is the limit (gfx1201 / ROCm).

1) rms_norm_bf16: bf16 in/out, fp32 accumulation. Avoids materialising fp32 copies of
   the hidden state (F.rms_norm on a .float() input saves a full fp32 tensor for backward).

2) FusedAdamW: bf16 params/grads, FP32 moments and FP32 update math.
   torch.optim.AdamW keeps moments in the param dtype (bf16), losing second-moment
   precision and rounding away small weight updates. 12 B/param vs 16 B/param.

3) fused_cross_entropy: chunked linear+CE so only a slice of the [N, V] logits is fp32
   at any time (the lm_head with V=49k is by far the largest activation).

Attention: PyTorch's EFFICIENT_ATTENTION (ROCm) is used; no Triton kernel needed.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


# ----------------------------------------------------------------------------
# RMSNorm
# ----------------------------------------------------------------------------
@triton.jit
def _rmsnorm_kernel(x_ptr, w_ptr, y_ptr, n_cols, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    x_ptr += row * n_cols
    y_ptr += row * n_cols
    offs = tl.arange(0, BLOCK)
    mask = offs < n_cols
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    var = tl.sum(x * x, axis=0) / n_cols
    rstd = 1.0 / tl.sqrt(var + eps)
    w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    y = x * rstd * w
    tl.store(y_ptr + offs, y.to(tl.bfloat16), mask=mask)


class _RMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, eps):
        shape = x.shape
        n = shape[-1]
        xf = x.reshape(-1, n)
        y = torch.empty_like(xf)
        BLOCK = triton.next_power_of_2(n)
        _rmsnorm_kernel[(xf.shape[0],)](xf, w, y, n, eps, BLOCK=BLOCK, num_warps=8)
        ctx.save_for_backward(xf, w)
        ctx.eps = eps
        ctx.shape = shape
        return y.view(shape)

    @staticmethod
    def backward(ctx, g):
        xf, w = ctx.saved_tensors
        n = xf.shape[-1]
        gf = g.reshape(-1, n)
        # recompute in fp32 (cheap) — backward of rms norm
        x = xf.float()
        var = (x * x).mean(-1, keepdim=True)
        rstd = torch.rsqrt(var + ctx.eps)
        w = w.float()
        x_hat = x * rstd
        g32 = gf.float()
        gx = (g32 * w - x_hat * (g32 * w * x_hat).mean(-1, keepdim=True)) * rstd
        gw = (g32 * x_hat).sum(0)
        return gx.to(xf.dtype).view(ctx.shape), gw.to(w.dtype), None


def rms_norm_bf16(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    if x.dtype != torch.bfloat16:
        return F.rms_norm(x.float(), (x.shape[-1],), w.float(), eps).to(x.dtype)
    return _RMSNormFn.apply(x, w, eps)


# ----------------------------------------------------------------------------
# Cross entropy over chunked logits (PyTorch autograd, fp32 per chunk)
# ----------------------------------------------------------------------------
def fused_cross_entropy(x: torch.Tensor, weight: torch.Tensor, targets: torch.Tensor,
                        chunk_tokens: int = 16384) -> torch.Tensor:
    """Mean CE over non-ignored targets. x: [..., D] bf16, weight: [V, D] bf16.

    Logits stay bf16 (F.cross_entropy's softmax uses fp32 accumulators internally);
    casting to fp32 here would force the backward dX GEMM into fp32 (6x slower on
    gfx1201). Chunk size avoids M=4096, where hipBLASLt picks a pathological kernel
    for the K=V reduction GEMM (measured 100ms vs 10ms).
    """
    xf = x.reshape(-1, x.shape[-1])
    tf = targets.reshape(-1)
    n = xf.shape[0]
    valid = (tf != -100).sum().clamp(min=1)
    def _ce(xs, ts):
        # linear in bf16 (autocast or bf16 weight); log_softmax in fp32 so the loss
        # value is exact and the sum does not lose precision; the backward of
        # log_softmax(dtype=fp32) hands a bf16 grad to the dX GEMM (keeps it fast).
        logits = F.linear(xs, weight)
        if logits.dtype != torch.bfloat16:
            logits = logits.to(torch.bfloat16)
        logp = F.log_softmax(logits, dim=-1, dtype=torch.float32)
        return F.nll_loss(logp, ts, ignore_index=-100, reduction="sum")
    if n <= chunk_tokens:
        return _ce(xf, tf) / valid
    total = xf.new_zeros((), dtype=torch.float32)
    for i in range(0, n, chunk_tokens):
        xs = xf[i:i + chunk_tokens]
        ts = tf[i:i + chunk_tokens]
        total = total + _ce(xs, ts)   # nll_loss ignore_index=-100 handles padded targets
    return total / valid


# ----------------------------------------------------------------------------
# FusedAdamW (bf16 params/grads, fp32 moments)
# ----------------------------------------------------------------------------
@triton.jit
def _adamw_kernel(
    p_ptr, g_ptr, m_ptr, v_ptr, n_elements,
    lr, beta1, beta2, eps, wd, bias_c1, bias_c2,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    p = tl.load(p_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    m = tl.load(m_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    v = tl.load(v_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    p = p - lr * wd * p            # decoupled weight decay
    m = beta1 * m + (1.0 - beta1) * g
    v = beta2 * v + (1.0 - beta2) * g * g
    m_hat = m / bias_c1
    v_hat = v / bias_c2
    p = p - lr * m_hat / (tl.sqrt(v_hat) + eps)
    tl.store(p_ptr + offs, p.to(tl.bfloat16), mask=mask)
    tl.store(m_ptr + offs, m, mask=mask)
    tl.store(v_ptr + offs, v, mask=mask)


class FusedAdamW(torch.optim.Optimizer):
    """AdamW with bf16 params/grads and fp32 moments. One Triton kernel per tensor."""

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0):
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = group["lr"]
            b1, b2 = group["betas"]
            eps = group["eps"]
            wd = group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                if p.dtype != torch.bfloat16:
                    raise TypeError(f"FusedAdamW expects bf16 params, got {p.dtype}")
                state = self.state[p]
                if len(state) == 0:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(p, dtype=torch.float32)
                    state["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32)
                state["step"] += 1
                t = state["step"]
                c1 = 1 - b1 ** t
                c2 = 1 - b2 ** t
                g = p.grad
                if g.dtype != torch.bfloat16:
                    g = g.to(torch.bfloat16)
                n = p.numel()
                grid = (triton.cdiv(n, 4096),)
                _adamw_kernel[grid](p, g, state["exp_avg"], state["exp_avg_sq"], n,
                                    lr, b1, b2, eps, wd, c1, c2, BLOCK=4096, num_warps=8)
        return loss
