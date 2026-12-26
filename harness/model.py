"""Transformer LM in plain PyTorch (GQA/MHA, SwiGLU/dense, RoPE, RMSNorm, tied emb).

Design notes for gfx1201 / ROCm:
- Weights are stored in bf16 directly (12 B/param with fp32-moment Adam via
  triton_kernels.FusedAdamW) which fits the 16 GB card at up to ~1.2B params.
- RMSNorm and the final cross-entropy run in fp32 for numerical stability.
- Attention uses F.scaled_dot_product_attention pinned to EFFICIENT_ATTENTION
  (ROCm mem-efficient kernel, measured 25x faster than MATH on gfx1201). If the
  backend ever falls back to MATH, attention_dispatch swaps in the Triton kernel.
"""
from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig
from .triton_kernels import rms_norm_bf16, fused_cross_entropy


# ----------------------------------------------------------------------------
# RoPE (precomputed cos/sin)
# ----------------------------------------------------------------------------
class Rotary(nn.Module):
    def __init__(self, head_dim: int, max_seq_len: int, theta: float = 10000.0):
        super().__init__()
        inv = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        t = torch.arange(max_seq_len, dtype=torch.float32)
        freqs = torch.outer(t, inv)                       # [T, hd/2]
        self.register_buffer("cos", freqs.cos(), persistent=False)   # [T, hd/2]
        self.register_buffer("sin", freqs.sin(), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, H, T, hd]
        T = x.shape[-2]
        cos = self.cos[:T].to(x.dtype)[None, None, :, :]   # [1,1,T,hd/2]
        sin = self.sin[:T].to(x.dtype)[None, None, :, :]
        x1, x2 = x[..., ::2], x[..., 1::2]
        o1 = x1 * cos - x2 * sin
        o2 = x1 * sin + x2 * cos
        out = torch.stack((o1, o2), dim=-1).flatten(-2)
        return out


# ----------------------------------------------------------------------------
class RMSNorm(nn.Module):
    """RMSNorm: bf16 in/out with fp32 accumulation (Triton). Weight is bf16."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return rms_norm_bf16(x, self.weight, self.eps)


class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig, rotary: Rotary):
        super().__init__()
        D, H, KV = cfg.d_model, cfg.n_heads, cfg.effective_kv_heads
        self.H, self.KV, self.hd = H, KV, D // H
        self.n_rep = H // KV
        self.q_proj = nn.Linear(D, H * self.hd, bias=False)
        self.k_proj = nn.Linear(D, KV * self.hd, bias=False)
        self.v_proj = nn.Linear(D, KV * self.hd, bias=False)
        self.o_proj = nn.Linear(H * self.hd, D, bias=False)
        self.rotary = rotary

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        q = self.q_proj(x).view(B, T, self.H, self.hd).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.KV, self.hd).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.KV, self.hd).transpose(1, 2)
        q = self.rotary(q)
        k = self.rotary(k)
        if self.n_rep > 1:
            # expand KV heads to match query heads (GQA); SDPA handles [B,H,T,hd]
            k = k[:, :, None, :, :].expand(B, self.KV, self.n_rep, T, self.hd).reshape(B, self.H, T, self.hd)
            v = v[:, :, None, :, :].expand(B, self.KV, self.n_rep, T, self.hd).reshape(B, self.H, T, self.hd)
        o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        o = o.transpose(1, 2).reshape(B, T, self.H * self.hd)
        return self.o_proj(o)


class SwiGLU(nn.Module):
    def __init__(self, D: int, F_hidden: int):
        super().__init__()
        self.w13 = nn.Linear(D, 2 * F_hidden, bias=False)
        self.w2 = nn.Linear(F_hidden, D, bias=False)

    def forward(self, x):
        a, b = self.w13(x).chunk(2, dim=-1)
        return self.w2(F.silu(a) * b)


class DenseFFN(nn.Module):
    def __init__(self, D: int, F_hidden: int):
        super().__init__()
        self.w1 = nn.Linear(D, F_hidden, bias=False)
        self.w2 = nn.Linear(F_hidden, D, bias=False)

    def forward(self, x):
        return self.w2(F.gelu(self.w1(x)))


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig, rotary: Rotary, checkpoint: bool = False):
        super().__init__()
        self.ln1 = RMSNorm(cfg.d_model)
        self.attn = Attention(cfg, rotary)
        self.ln2 = RMSNorm(cfg.d_model)
        if cfg.ffn_type == "swiglu":
            self.ffn = SwiGLU(cfg.d_model, cfg.ffn_width)
        else:
            self.ffn = DenseFFN(cfg.d_model, cfg.ffn_width)
        self.checkpoint = checkpoint

    def forward(self, x):
        if self.checkpoint and self.training and torch.is_grad_enabled():
            return torch.utils.checkpoint.checkpoint(self._inner, x, use_reentrant=False)
        return self._inner(x)

    def _inner(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x


class TransformerLM(nn.Module):
    def __init__(self, cfg: ModelConfig, dtype: torch.dtype = torch.float32,
                 checkpoint: bool = False):
        """dtype = master-weight dtype. Training uses fp32 master weights + bf16 autocast
        (pure-bf16 weights were measured to destabilise after ~50 steps at lr 3e-4)."""
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.rotary = Rotary(cfg.d_model // cfg.n_heads, cfg.context_length, cfg.rope_theta)
        self.blocks = nn.ModuleList([Block(cfg, self.rotary, checkpoint) for _ in range(cfg.n_layers)])
        self.ln_f = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.embed.weight
        self.apply(self._init)
        # scaled init for residual output projections (GPT-2 style)
        std = 0.02 / math.sqrt(2 * cfg.n_layers)
        for name, p in self.named_parameters():
            if name.endswith("o_proj.weight") or name.endswith("w2.weight"):
                nn.init.normal_(p, mean=0.0, std=std)
        self.to(dtype)
        # keep RoPE tables in fp32 regardless
        self.rotary.cos.data = self.rotary.cos.data.float()
        self.rotary.sin.data = self.rotary.sin.data.float()

    def _init(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor, targets: Optional[torch.Tensor] = None):
        x = self.embed(idx)
        for blk in self.blocks:
            x = blk(x)
        x = self.ln_f(x)
        if targets is not None:
            return fused_cross_entropy(x, self.lm_head.weight, targets)
        return self.lm_head(x)

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int, temperature: float = 1.0,
                 top_k: Optional[int] = None) -> torch.Tensor:
        self.eval()
        for _ in range(max_new_tokens):
            idx_c = idx[:, -self.cfg.context_length:]
            logits = self(idx_c)[:, -1, :]
            if top_k is not None:
                v, _ = torch.topk(logits, top_k)
                logits[logits < v[:, [-1]]] = -float("inf")
            probs = F.softmax(logits / temperature, dim=-1)
            next_tok = torch.multinomial(probs, 1)
            idx = torch.cat((idx, next_tok), dim=1)
        return idx
