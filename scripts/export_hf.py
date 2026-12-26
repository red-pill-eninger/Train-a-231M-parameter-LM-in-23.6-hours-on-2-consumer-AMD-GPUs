"""Export a harness checkpoint to a HuggingFace model directory (LlamaForCausalLM).

Our TransformerLM is Llama-shaped: pre-norm RMSNorm (eps 1e-6), SwiGLU, RoPE, GQA,
tied embeddings, no biases. Two differences are removed here so the result loads with
stock transformers:

1. Our RoPE is INTERLEAVED: dims are paired (2i, 2i+1) and pair i rotates at frequency
   theta**(-2i/hd). HF Llama rotates SPLIT HALVES: (j, j + hd/2) at frequency
   theta**(-2j/hd). Permuting each head's rows of q_proj/k_proj by
   [0,2,4,...,1,3,5,...] maps one onto the other (dim 2j -> j, dim 2j+1 -> j+hd/2).
   v_proj and o_proj are not rotated and are copied as-is.
2. Our SwiGLU input projection is fused: w13 = [W_gate; W_up] (2F, D). HF wants separate
   gate_proj and up_proj.

Usage:
    python scripts/export_hf.py --ckpt <ckpt_final.pt> --out hf_release --verify
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def rope_perm(head_dim: int) -> torch.Tensor:
    """new order = deinterleaved: position j gets old dim 2j, position j+hd/2 gets 2j+1."""
    return torch.cat([torch.arange(0, head_dim, 2), torch.arange(1, head_dim, 2)])


def build_state_dict(sd: dict, cfg: dict) -> dict:
    m = cfg["model"]
    D, L = m["d_model"], m["n_layers"]
    H = D // m["head_dim"]
    KV = m["n_kv_heads"]
    hd = m["head_dim"]
    F = m["ffn_width"]
    perm = rope_perm(hd)
    out = {}
    out["model.embed_tokens.weight"] = sd["embed.weight"]
    out["model.norm.weight"] = sd["ln_f.weight"]
    for i in range(L):
        p = f"blocks.{i}."
        o = f"model.layers.{i}."
        out[o + "input_layernorm.weight"] = sd[p + "ln1.weight"]
        out[o + "post_attention_layernorm.weight"] = sd[p + "ln2.weight"]
        q = sd[p + "attn.q_proj.weight"].view(H, hd, D)[:, perm, :].reshape(H * hd, D)
        k = sd[p + "attn.k_proj.weight"].view(KV, hd, D)[:, perm, :].reshape(KV * hd, D)
        out[o + "self_attn.q_proj.weight"] = q.contiguous()
        out[o + "self_attn.k_proj.weight"] = k.contiguous()
        out[o + "self_attn.v_proj.weight"] = sd[p + "attn.v_proj.weight"]
        out[o + "self_attn.o_proj.weight"] = sd[p + "attn.o_proj.weight"]
        w13 = sd[p + "ffn.w13.weight"]
        out[o + "mlp.gate_proj.weight"] = w13[:F].contiguous()
        out[o + "mlp.up_proj.weight"] = w13[F:].contiguous()
        out[o + "mlp.down_proj.weight"] = sd[p + "ffn.w2.weight"]
    return out


def make_config(cfg: dict) -> dict:
    m = cfg["model"]
    D, L = m["d_model"], m["n_layers"]
    return {
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "hidden_size": D,
        "intermediate_size": m["ffn_width"],
        "num_hidden_layers": L,
        "num_attention_heads": D // m["head_dim"],
        "num_key_value_heads": m["n_kv_heads"],
        "head_dim": m["head_dim"],
        "max_position_embeddings": m["context_length"],
        "rope_theta": m["rope_theta"],
        "rms_norm_eps": 1e-6,
        "hidden_act": "silu",
        "attention_bias": False,
        "mlp_bias": False,
        "tie_word_embeddings": True,
        "vocab_size": m["vocab_size"],
        "bos_token_id": 49152,
        "eos_token_id": 49153,
        "pad_token_id": 49154,
        "torch_dtype": "bfloat16",
        "use_cache": True,
    }


def export(ckpt: str, out: str, tokenizer_dir: str) -> None:
    from transformers import LlamaConfig, LlamaForCausalLM, AutoTokenizer

    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    sd = ck["model"]
    hf_cfg = LlamaConfig(**make_config(cfg))
    model = LlamaForCausalLM(hf_cfg).to(torch.bfloat16)
    new_sd = build_state_dict(sd, cfg)
    missing, unexpected = model.load_state_dict(new_sd, strict=False)
    assert not unexpected, unexpected
    # the only allowed "missing" key is the tied lm_head
    assert all(k == "lm_head.weight" for k in missing), missing
    model.tie_weights()
    os.makedirs(out, exist_ok=True)
    model.save_pretrained(out, safe_serialization=True)
    tok = AutoTokenizer.from_pretrained(tokenizer_dir)
    tok.model_max_length = cfg["model"]["context_length"]
    tok.save_pretrained(out)
    meta = {"source_ckpt": os.path.basename(ckpt), "tokens": ck.get("tokens"),
            "trainer_val_loss": ck.get("val_loss"), "params": sum(p.numel() for p in model.parameters())}
    json.dump(meta, open(os.path.join(out, "export_meta.json"), "w"), indent=1)
    print("[export] wrote", out, meta, flush=True)


@torch.no_grad()
def verify(ckpt: str, out: str, n_windows: int = 32) -> None:
    """Compare HF logits and val nats against the harness model, same weights."""
    import numpy as np
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from harness.config import ModelConfig
    from harness.model import TransformerLM
    from scripts.bench import Scorer  # noqa: F401  (import check only)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    mc = cfg["model"]
    mcfgd = ModelConfig(**mc).finalize(mc["vocab_size"])
    h = TransformerLM(mcfgd, dtype=torch.float32, checkpoint=False)
    h.load_state_dict(ck["model"], strict=True)
    h = h.to(dev).eval()

    hf = AutoModelForCausalLM.from_pretrained(out, dtype=torch.bfloat16).to(dev).eval()
    tok = AutoTokenizer.from_pretrained(out)
    bos = tok.bos_token_id
    assert bos == 49152, bos

    # 1) logits on a fixed text
    ids = [bos] + tok("The capital of France is Paris, and the river that runs through it is the",
                      add_special_tokens=False)["input_ids"]
    x = torch.tensor([ids], device=dev)
    with torch.autocast("cuda", dtype=torch.bfloat16) if dev == "cuda" else torch.no_grad():
        lh = h(x).float()
    lf = hf(x).logits.float()
    d = (lh - lf).abs().max().item()
    agree = (lh.argmax(-1) == lf.argmax(-1)).float().mean().item()
    print("[verify] logits max abs diff %.4f | top-1 agreement %.3f" % (d, agree), flush=True)

    # 1b) logits on a full 1024-token val window (the case that matters: long context, RoPE)
    valv = np.memmap(os.path.join(ROOT, "data/val.bin"), dtype=np.uint32, mode="r")
    T0 = mcfgd.context_length
    wv = np.concatenate(([bos], valv[:T0 - 1])).astype(np.int64)
    xv = torch.tensor(wv, device=dev)[None]
    with torch.autocast("cuda", dtype=torch.bfloat16) if dev == "cuda" else torch.no_grad():
        lhv = h(xv).float()
    lfv = hf(xv).logits.float()
    print("[verify] 1024-token window: max abs diff %.4f | mean abs diff %.4f | top-1 agreement %.4f" % (
        (lhv - lfv).abs().max().item(), (lhv - lfv).abs().mean().item(),
        (lhv.argmax(-1) == lfv.argmax(-1)).float().mean().item()), flush=True)
    del lhv, lfv

    # 2) val nats on the first n_windows of data/val.bin. NOTE HF shifts labels internally, so
    #    pass labels=inp (unshifted); our model takes the already-shifted tgt.
    val = np.memmap(os.path.join(ROOT, "data/val.bin"), dtype=np.uint32, mode="r")
    T = mcfgd.context_length
    tot_h = tot_f = ntok = 0.0
    for i in range(n_windows):
        w = np.concatenate(([bos], val[i * (T - 1):(i + 1) * (T - 1)])).astype(np.int64)
        x = torch.tensor(w, device=dev)[None]
        inp, tgt = x[:, :-1], x[:, 1:].clone()
        with torch.autocast("cuda", dtype=torch.bfloat16) if dev == "cuda" else torch.no_grad():
            lh = h(inp, tgt)
            lf = hf(inp, labels=inp).loss
        tot_h += lh.item() * inp.numel()
        tot_f += lf.item() * inp.numel()
        ntok += inp.numel()
    print("[verify] val nats on %d windows: harness %.4f | HF %.4f | diff %+.4f" % (
        n_windows, tot_h / ntok, tot_f / ntok, (tot_f - tot_h) / ntok), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tokenizer", default=None, help="defaults to <ckpt dir>/../data/tokenizer via data/tokenizer")
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()
    tokdir = args.tokenizer or os.path.join(ROOT, "data", "tokenizer")
    if not os.path.exists(os.path.join(args.out, "config.json")):
        export(args.ckpt, args.out, tokdir)
    if args.verify:
        verify(args.ckpt, args.out)


if __name__ == "__main__":
    main()
