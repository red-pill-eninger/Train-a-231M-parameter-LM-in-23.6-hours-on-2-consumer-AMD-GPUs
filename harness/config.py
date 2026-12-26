"""Model/config schema and HARD-CONSTRAINT validator.

Any violation => run is INVALID and must be discarded (per mission spec).
Search space is enforced too: only the listed knobs may vary.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Optional

# ----------------------------------------------------------------------------
# Hard constraints (fixed by mission; agent may NOT change these)
# ----------------------------------------------------------------------------
HARD = {
    "vocab_size": (32000, 128000),
    "required_special_tokens": ["bos", "eos", "pad", "unk", "system", "user", "assistant"],
    "context_length": (1024, 4096),
    "params_total_max": 1.5e9,
    "vram_gb": 16.0,
    "n_layers": (8, 32),
    "d_model": (512, 2048),
    "ffn_width_multiple_of": 256,
    "attention_types": ("gqa", "mha"),
    "gqa_kv_heads": (2, 4, 8),
    "ffn_types": ("swiglu", "dense"),
    "moe_allowed": False,
}

REQUIRED_SPECIAL = ["<|bos|>", "<|eos|>", "<|pad|>", "<|unk|>",
                    "<|system|>", "<|user|>", "<|assistant|>"]


@dataclass
class ModelConfig:
    n_layers: int
    d_model: int
    ffn_width: int              # hidden dim of the FFN (for swiglu this is the
                                # intermediate dim; param count uses 3 matrices)
    attention: str              # "gqa" | "mha"
    n_kv_heads: int             # only meaningful for gqa
    ffn_type: str               # "swiglu" | "dense"
    n_heads: int = 0            # derived: d_model // head_dim, set below
    head_dim: int = 64
    vocab_size: int = 0         # filled from tokenizer
    context_length: int = 1024
    tie_embeddings: bool = True
    rope_theta: float = 10000.0
    max_seq_len_multiple: int = 1

    def finalize(self, vocab_size: int):
        self.vocab_size = vocab_size
        if self.n_heads == 0:
            self.n_heads = self.d_model // self.head_dim
        return self

    # ------------------------------------------------------------------
    @property
    def n_q_heads(self) -> int:
        return self.n_heads

    @property
    def effective_kv_heads(self) -> int:
        return self.n_heads if self.attention == "mha" else self.n_kv_heads

    def param_count(self) -> dict:
        V, D, L = self.vocab_size, self.d_model, self.n_layers
        H, KV = self.n_heads, self.effective_kv_heads
        hd = D // H
        # attention
        q = D * H * hd
        kv = 2 * D * KV * hd
        o = H * hd * D
        attn = L * (q + kv + o)
        # ffn
        if self.ffn_type == "swiglu":
            ffn = L * 3 * D * self.ffn_width
        else:
            ffn = L * 2 * D * self.ffn_width
        # norms
        norms = L * 2 * D + D
        emb = V * D
        total = attn + ffn + norms + emb
        if not self.tie_embeddings:
            total += emb
        return {"attn": attn, "ffn": ffn, "norms": norms, "emb": emb,
                "total": total, "non_emb": total - emb}


def config_hash(cfg: ModelConfig) -> str:
    """Stable hash of the architecture (excludes training hyperparams)."""
    keys = ["n_layers", "d_model", "ffn_width", "attention", "n_kv_heads",
            "ffn_type", "n_heads", "head_dim", "vocab_size", "context_length",
            "tie_embeddings", "rope_theta"]
    d = {k: getattr(cfg, k) for k in keys}
    s = json.dumps(d, sort_keys=True)
    return hashlib.sha256(s.encode()).hexdigest()[:12]


@dataclass
class TrainConfig:
    # data
    data_dir: str = "data"
    val_shards: int = 1
    # optimisation
    global_batch_tokens: int = 98304      # tokens per optimizer step (all GPUs)
    micro_batch_seqs: int = 8             # sequences per GPU per micro-step
    lr: float = 3e-4
    min_lr_frac: float = 0.1
    warmup_steps: int = 200
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    grad_accum_steps: int = 1
    dtype: str = "bf16"
    # optimizer selection (muon/PROMPT.md). "adamw" is the sweep baseline and leaves the code
    # path bit-identical. Muon hyperparams are starting points from muon/README.md, tuned down
    # from the speedrun for a 131072-token single-card global batch.
    optimizer: str = "adamw"                 # adamw | muon
    muon_lr: float = 0.02                     # peak Muon lr (2D hidden matrices)
    muon_momentum: float = 0.95               # final momentum
    muon_momentum_init: float = 0.85          # momentum at step 0, warmed to muon_momentum
    muon_momentum_warmup_steps: int = 300
    # schedule / budget
    max_tokens: int = int(1.2e9)          # hard token cap per run
    schedule_tokens: int = int(1.2e9)     # cosine horizon (independent of max_tokens)
    max_seconds: float = 2.0 * 3600       # per_run_gpu_hours=2 => 2h wall on 2 GPUs
    eval_every_tokens: int = 50_000_000
    eval_batches: int = 64                # fixed val set: fixed number of sequences
    seed: int = 0
    target_loss: Optional[float] = None   # L*; run stops early when reached
    # loss curve checkpoint used for kill rule
    kill_tokens: int = int(1e9)
    kill_margin: float = 0.3
    # systems
    compile: bool = True
    activation_checkpoint: bool = True
    out_dir: str = "runs/default"
    log_every: int = 20
    tensor_parallel: bool = False


def validate(cfg: ModelConfig, tokenizer) -> list[str]:
    """Return list of violations. Empty list == VALID."""
    v = []
    # tokenizer
    vs = len(tokenizer)
    if not (HARD["vocab_size"][0] <= vs <= HARD["vocab_size"][1]):
        v.append(f"vocab_size {vs} not in {HARD['vocab_size']}")
    for tok in REQUIRED_SPECIAL:
        if tok not in tokenizer.get_vocab():
            v.append(f"missing special token {tok}")
    ids = tokenizer.convert_tokens_to_ids(REQUIRED_SPECIAL)
    if any(i is None or i < 0 for i in ids):
        v.append("special tokens map to invalid ids")
    # chat template round trip
    try:
        msgs = [{"role": "system", "content": "You are helpful."},
                {"role": "user", "content": "Hello there!"},
                {"role": "assistant", "content": "Hi! How can I help?"}]
        s = tokenizer.apply_chat_template(msgs, tokenize=False)
        ids = tokenizer(s, add_special_tokens=False)["input_ids"]
        s2 = tokenizer.decode(ids)
        if s.strip() != s2.strip():
            v.append("chat template does not round-trip")
        if len(ids) > HARD["context_length"][1]:
            v.append("chat template round-trip truncates")
    except Exception as e:  # noqa
        v.append(f"chat template error: {type(e).__name__}: {e}")
    # context
    if not (HARD["context_length"][0] <= cfg.context_length <= HARD["context_length"][1]):
        v.append(f"context_length {cfg.context_length} not in {HARD['context_length']}")
    # params
    pc = cfg.param_count()
    if pc["total"] > HARD["params_total_max"]:
        v.append(f"params {pc['total']:.3e} > {HARD['params_total_max']:.1e}")
    # search space
    if not (HARD["n_layers"][0] <= cfg.n_layers <= HARD["n_layers"][1]):
        v.append(f"n_layers {cfg.n_layers} out of range")
    if not (HARD["d_model"][0] <= cfg.d_model <= HARD["d_model"][1]):
        v.append(f"d_model {cfg.d_model} out of range")
    if cfg.ffn_width % HARD["ffn_width_multiple_of"] != 0:
        v.append(f"ffn_width {cfg.ffn_width} not multiple of 256")
    if cfg.attention not in HARD["attention_types"]:
        v.append(f"attention {cfg.attention} not allowed")
    if cfg.attention == "gqa" and cfg.n_kv_heads not in HARD["gqa_kv_heads"]:
        v.append(f"gqa_kv_heads {cfg.n_kv_heads} not in {HARD['gqa_kv_heads']}")
    if cfg.ffn_type not in HARD["ffn_types"]:
        v.append(f"ffn_type {cfg.ffn_type} not allowed")
    if HARD["moe_allowed"] is False and getattr(cfg, "moe", False):
        v.append("MoE not allowed")
    # divisibility
    if cfg.d_model % cfg.n_heads != 0:
        v.append("d_model not divisible by n_heads")
    if cfg.attention == "gqa" and cfg.n_heads % cfg.n_kv_heads != 0:
        v.append("n_heads not divisible by n_kv_heads")
    return v


def to_json(cfg: ModelConfig, tcfg: Optional[TrainConfig] = None) -> str:
    d = {"model": asdict(cfg)}
    if tcfg is not None:
        d["train"] = asdict(tcfg)
    return json.dumps(d, indent=2, sort_keys=True)
