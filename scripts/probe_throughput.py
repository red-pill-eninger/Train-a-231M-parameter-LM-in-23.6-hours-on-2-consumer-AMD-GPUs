"""Throughput probe: short timed step loop per candidate (no loss curve).

Per candidate: build model (fp32 master + bf16 autocast), optimizer state allocated,
~8 warmup steps (incl. torch.compile), then ~25 timed steps. Records steady-state
tok/s, MFU (6N fwd+bwd over trainable GEMMs / measured BF16 peak) and peak VRAM.
Runs in ~1-2 min per candidate, so every candidate in the search space gets an
MFU/tok-s/VRAM row without spending GPU-hours on a full training run.

Usage: python scripts/probe_throughput.py --candidates configs/candidates.json --gpu 0 [--only a,b]
"""
from __future__ import annotations

import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from harness.config import ModelConfig, TrainConfig, config_hash, validate
from harness.model import TransformerLM
from harness.train import gemm_flops_per_token, peak_bf16_flops, harness_commit

PY_DICT = {"compile": True}


def probe(cand: dict, micro: int, warmup: int, iters: int, out_dir: str, compile_: bool = True):
    dev = torch.device("cuda:0")
    with open(cand["config_path"]) as f:
        raw = json.load(f)
    mcfg = ModelConfig(**raw["model"]).finalize(raw["model"]["vocab_size"])
    tcfg = TrainConfig(**raw.get("train", {}))
    T = mcfg.context_length
    # Probe measures steady-state per-micro-step throughput: accum=1 is sufficient and
    # keeps the probe at ~1 min/candidate (the optimizer step is <1% of step time).
    accum = 1
    peak = peak_bf16_flops(dev)
    with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
        m = TransformerLM(mcfg, dtype=torch.float32, checkpoint=tcfg.activation_checkpoint).to(dev)
    n_params = sum(p.numel() for p in m.parameters())
    if tcfg.optimizer == "muon":
        # mirror harness/train.py's grouping so the probe measures the Muon path (1 momentum
        # buffer instead of AdamW's 2, plus the Newton-Schulz step cost)
        from harness.optim import MuonWithAdamW, hidden_matrix_params
        muon_p, aw_d, aw_nd, _ = hidden_matrix_params(m.named_parameters())
        opt = MuonWithAdamW(muon_p, aw_d, aw_nd, muon_lr=tcfg.muon_lr, adamw_lr=1e-4,
                            weight_decay=tcfg.weight_decay, betas=(tcfg.beta1, tcfg.beta2),
                            momentum=tcfg.muon_momentum)
    else:
        opt = torch.optim.AdamW(m.parameters(), lr=1e-4, fused=True)
    f = torch.compile(m, dynamic=False) if compile_ else m
    x = torch.randint(0, mcfg.vocab_size, (micro, T), device=dev)
    inp, tgt = x[:, :-1].contiguous(), x[:, 1:].contiguous()
    per_tok, attn_t = gemm_flops_per_token(mcfg)
    fpt = per_tok + attn_t * T

    def step():
        for _ in range(accum):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = f(inp, tgt)
            (loss / accum).backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)

    t0 = time.time()
    for _ in range(warmup):
        step()
    torch.cuda.synchronize()
    t_compile = time.time() - t0
    torch.cuda.reset_peak_memory_stats(dev)
    t0 = time.time()
    for _ in range(iters):
        step()
    torch.cuda.synchronize()
    dt = (time.time() - t0) / iters
    tok_s = micro * accum * T / dt
    vram = torch.cuda.max_memory_allocated(dev) / 2 ** 30
    # the full trainer additionally allocates the validation CE buffer (bf16 logits + fp32
    # log_softmax over micro x (T-1) x vocab) and ~0.5GB of compile/workspace slack; the probe's
    # step-only peak under-counts that (d2048_L18 probed 11.66GB 'fits' but OOM'd in training).
    vocab = mcfg.vocab_size
    eval_overhead_gb = micro * (T - 1) * vocab * (2 + 4) / 2 ** 30 + 0.5
    fits = (vram + eval_overhead_gb) <= 15.5
    res = {
        "name": cand["name"], "config_hash": config_hash(mcfg), "harness_commit": harness_commit(),
        "params": n_params, "micro": micro, "accum": accum, "ctx": T,
        "global_batch_tokens": micro * accum * T, "step_ms": dt * 1e3, "tok_per_s": tok_s,
        "mfu": fpt * tok_s / peak, "peak_bf16_tflops": peak / 1e12, "flops_per_token": fpt,
        "peak_vram_gb": vram, "eval_overhead_gb": round(eval_overhead_gb, 2), "compile_warmup_s": t_compile,
        "fits_16gb": fits, "fits_criterion": "step_peak + eval_overhead <= 15.5GB",
        "activation_checkpoint": tcfg.activation_checkpoint, "compiled": compile_,
    }
    del m, opt, f
    torch.cuda.empty_cache()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", default="configs/candidates.json")
    ap.add_argument("--out", default="results/probe.jsonl")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--only", default=None)
    ap.add_argument("--micro", type=int, default=16)
    ap.add_argument("--warmup", type=int, default=6)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--no-compile", action="store_true")
    args = ap.parse_args()
    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    with open(args.candidates) as f:
        cands = json.load(f)
    only = set(args.only.split(",")) if args.only else None
    done = set()
    if os.path.exists(args.out):
        with open(args.out) as f:
            for line in f:
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                if "error" not in r:  # re-probe rows that failed (e.g. OOM at a larger micro)
                    done.add(r["name"])
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    for c in cands:
        if only is not None and c["name"] not in only:
            continue
        if c["name"] in done:
            continue
        try:
            r = probe(c, args.micro, args.warmup, args.iters, args.out, not args.no_compile)
            print(f"{c['name']:26s} tok/s={r['tok_per_s']/1e3:6.1f}K MFU={r['mfu']*100:5.1f}% "
                  f"vram={r['peak_vram_gb']:5.2f}GB step={r['step_ms']:6.0f}ms fits={r['fits_16gb']}", flush=True)
        except torch.OutOfMemoryError:
            r = {"name": c["name"], "config_hash": c.get("config_hash"), "error": "OOM", "fits_16gb": False,
                 "micro": args.micro}
            print(f"{c['name']:26s} OOM at micro={args.micro}", flush=True)
            torch.cuda.empty_cache()
        except Exception as e:
            r = {"name": c["name"], "config_hash": c.get("config_hash"), "error": f"{type(e).__name__}: {e}"[:300]}
            print(f"{c['name']:26s} ERROR {type(e).__name__}: {str(e)[:120]}", flush=True)
            torch.cuda.empty_cache()
        with open(args.out, "a") as f:
            f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
