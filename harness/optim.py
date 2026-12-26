"""Muon optimizer for the product-run decision (muon/PROMPT.md work item 1).

Source: https://github.com/KellerJordan/Muon  (muon.py, MIT License, Copyright (c) 2024 Keller Jordan)
Fetched 2026-12-24. `zeropower_via_newtonschulz5` and `muon_update` below are VERBATIM copies
(the only change is the module docstring and the import block being kept as-is).

Adapted, not copied (see notes at the bottom of this file):
  * `SingleDeviceMuonWithAuxAdam` in the reference steps the non-Muon params with a hand-rolled,
    non-fused Adam (eps 1e-10). This harness's baseline is `torch.optim.AdamW(fused=True)` with
    eps 1e-8 and bias correction, so to keep the AdamW-vs-Muon comparison CLEAN the non-Muon
    params here are stepped by torch.optim.AdamW itself, unchanged. Only the Muon branch is ours.
  * The reference asserts an exact key set on param groups; we relax that so the lr schedule can
    set per-group lr without tripping the assert.
"""
import torch
import torch.distributed as dist


def zeropower_via_newtonschulz5(G, steps: int):
    """
    Newton-Schulz iteration to compute the zeroth power / orthogonalization of G. We opt to use a
    quintic iteration whose coefficients are selected to maximize the slope at zero. For the purpose
    of minimizing steps, it turns out to be empirically effective to keep increasing the slope at
    zero even beyond the point where the iteration no longer converges all the way to one everywhere
    on the interval. This iteration therefore does not produce UV^T but rather something like US'V^T
    where S' is diagonal with S_{ii}' ~ Uniform(0.5, 1.5), which turns out not to hurt model
    performance at all relative to UV^T, where USV^T = G is the SVD.
    """
    assert G.ndim >= 2 # batched Muon implementation by @scottjmaddox, and put into practice in the record by @YouJiacheng
    a, b, c = (3.4445, -4.7750,  2.0315)
    X = G.bfloat16()
    if G.size(-2) > G.size(-1):
        X = X.mT

    # Ensure spectral norm is at most 1
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    # Perform the NS iterations
    for _ in range(steps):
        A = X @ X.mT
        B = b * A + c * A @ A # quintic computation strategy adapted from suggestion by @jxbz, @leloykun, and @YouJiacheng
        X = a * X + B @ X
    
    if G.size(-2) > G.size(-1):
        X = X.mT
    return X


def muon_update(grad, momentum, beta=0.95, ns_steps=5, nesterov=True):
    momentum.lerp_(grad, 1 - beta)
    update = grad.lerp_(momentum, beta) if nesterov else momentum
    if update.ndim == 4: # for the case of conv filters
        update = update.view(len(update), -1)
    update = zeropower_via_newtonschulz5(update, steps=ns_steps)
    update *= max(1, update.size(-2) / update.size(-1))**0.5
    return update


# ---- verbatim from the reference: single-device Muon step loop ----
class SingleDeviceMuon(torch.optim.Optimizer):
    """
    Muon variant for usage in non-distributed settings.
    """
    def __init__(self, params, lr=0.02, weight_decay=0, momentum=0.95):
        defaults = dict(lr=lr, weight_decay=weight_decay, momentum=momentum)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):

        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    # continue
                    p.grad = torch.zeros_like(p)  # Force synchronization
                state = self.state[p]
                if len(state) == 0:
                    state["momentum_buffer"] = torch.zeros_like(p)
                update = muon_update(p.grad, state["momentum_buffer"], beta=group["momentum"])
                p.mul_(1 - group["lr"] * group["weight_decay"])
                p.add_(update.reshape(p.shape), alpha=-group["lr"])

        return loss


# ---------------------------------------------------------------------------
# Adapter (this file's own code; the Muon step loop mirrors SingleDeviceMuon above).
# ---------------------------------------------------------------------------
class MuonWithAdamW:
    """One optimizer object for `--optimizer muon`: Muon on 2D hidden matrices, the harness's
    unchanged `torch.optim.AdamW(fused=True)` on everything else (embeddings/lm_head, norms,
    gains, biases). Exposes `.param_groups`, `.step()`, `.zero_grad()`, `.state_dict()` so
    harness/train.py's schedule loop, grad clip and resume path work without changes.

    lr handling: train.py writes the cosine schedule to every group's "lr" each step
    (`g["lr"] = lr`, lr = tcfg.lr). We give each group an `lr_scale`; Muon groups carry
    muon_lr / tcfg.lr so the SAME warmup+cosine shape drives both optimizers and only the peak
    differs (modded-nanoGPT does the same with a fixed Muon lr multiplier).
    """

    def __init__(self, muon_params, adamw_decay_params, adamw_no_decay_params, *,
                 muon_lr: float, adamw_lr: float, weight_decay: float, betas, momentum: float):
        self.muon = SingleDeviceMuon(muon_params, lr=muon_lr, weight_decay=weight_decay,
                                     momentum=momentum)
        self.adamw = torch.optim.AdamW([
            {"params": adamw_decay_params, "weight_decay": weight_decay},
            {"params": adamw_no_decay_params, "weight_decay": 0.0},
        ], lr=adamw_lr, betas=betas, fused=True)
        self.base_lr = adamw_lr
        for g in self.muon.param_groups:
            g["lr_scale"] = muon_lr / adamw_lr
        for g in self.adamw.param_groups:
            g["lr_scale"] = 1.0

    @property
    def param_groups(self):
        return self.muon.param_groups + self.adamw.param_groups

    def set_momentum(self, momentum: float):
        for g in self.muon.param_groups:
            g["momentum"] = momentum

    def zero_grad(self, set_to_none=True):
        self.muon.zero_grad(set_to_none=set_to_none)
        self.adamw.zero_grad(set_to_none=set_to_none)

    @torch.no_grad()
    def step(self, closure=None):
        self.muon.step(closure)
        self.adamw.step(None)

    def state_dict(self):
        return {"muon": self.muon.state_dict(), "adamw": self.adamw.state_dict()}

    def load_state_dict(self, sd):
        self.muon.load_state_dict(sd["muon"])
        self.adamw.load_state_dict(sd["adamw"])


def hidden_matrix_params(named_params):
    """modded-nanoGPT's `hidden_matrix_params` PATTERN applied to this model (harness/model.py):
    the 2D weight matrices inside transformer blocks (attention q/k/v/o and the FFN projections)
    go to Muon; embeddings (tied lm_head), 1D norms/gains and biases stay on AdamW.
    Returns (muon_params, adamw_decay_params, adamw_no_decay_params, muon_names)."""
    muon, aw_decay, aw_no_decay, muon_names = [], [], [], []
    for name, p in named_params:
        if not p.requires_grad:
            continue
        in_block = name.startswith("blocks.")
        is_2d = p.ndim >= 2
        if in_block and is_2d and not name.endswith("lm_head.weight"):
            muon.append(p); muon_names.append(name)
        elif is_2d:
            aw_decay.append(p)
        else:
            aw_no_decay.append(p)
    return muon, aw_decay, aw_no_decay, muon_names


# Adaptation notes (vs the reference file):
#  1. `SingleDeviceMuonWithAuxAdam` is NOT used; see the module docstring. Its Muon branch and
#     this file's `SingleDeviceMuon` are the same loop.
#  2. `MuonWithAdamW`, `hidden_matrix_params`: new, harness-specific (param naming from
#     harness/model.py: blocks.*.{q,k,v,o}_proj.weight, blocks.*.{w13,w2|w1,w2}.weight -> Muon).
#  3. The reference's momentum default is 0.95. train.py warms it 0.85 -> 0.95 over the first 300
#     steps per muon/PROMPT.md, via set_momentum().
