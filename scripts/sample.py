#!/usr/bin/env python
"""Sample from a trained checkpoint: scripts/sample.py --ckpt results/<run>/ckpt_final.pt

Pipeline proof for the fastest <=1.5B model (the sweep's winner d1024_L16, with or without
Muon). Loads the bf16 state dict the trainer saved (train.py:530-532: {"model", "cfg", "tokens",
"val_loss"}), rebuilds the model from the saved cfg, encodes the prompt with the run's own
tokenizer (data/tokenizer, BOS-prefixed like training, data.py:46) and decodes with top-p
(nucleus) sampling. The harness's TransformerLM.generate is top-k only (model.py:176), so the
top-p loop lives here and leaves the model code untouched.

Model is built fp32 and run under bf16 autocast, exactly like training and the smoke test
(train.py:261, :558). With --device cpu it runs without a GPU (slow, but fine for a sanity check).

Usage:
  python scripts/sample.py --ckpt results/d1024_L16_muon/ckpt_final.pt --gpu 1
  python scripts/sample.py --ckpt ... --prompt "The economy of" --n 5 --max-new 80 --top-p 0.95
  python scripts/sample.py --ckpt ... --prompts-file my_prompts.txt --seed 1 --temperature 0.8
"""
import argparse
import json
import os
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from harness.config import ModelConfig          # noqa: E402
from harness.model import TransformerLM         # noqa: E402

DEFAULT_PROMPTS = [
    "The economy of",
    "Researchers found that",
    "In the early 20th century,",
    "The most important factor in",
    "According to the report,",
]


@torch.no_grad()
def sample_top_p(model, idx, max_new_tokens: int, temperature: float, top_p: float,
                 top_k: int | None, eos_id: int | None, generator) -> torch.Tensor:
    """Nucleus sampling loop. Returns the full sequence (prompt + new tokens) and the number
    of new tokens actually generated (stops early at EOS)."""
    model.eval()
    n_new = 0
    for _ in range(max_new_tokens):
        logits = model(idx[:, -model.cfg.context_length:])[:, -1, :].float()
        if top_k is not None:
            k = min(top_k, logits.shape[-1])
            v, _ = torch.topk(logits, k, dim=-1)
            logits[logits < v[:, [-1]]] = -float("inf")
        probs = F.softmax(logits / temperature, dim=-1)
        if top_p < 1.0:
            sp, si = torch.sort(probs, descending=True, dim=-1)
            cum = torch.cumsum(sp, dim=-1)
            # keep tokens while cumulative mass <= top_p, always at least the top token
            keep = (cum - sp) < top_p
            sp = sp * keep
            sp = sp / sp.sum(dim=-1, keepdim=True)
            nxt = si.gather(-1, torch.multinomial(sp, 1, generator=generator))
        else:
            nxt = torch.multinomial(probs, 1, generator=generator)
        idx = torch.cat((idx, nxt), dim=1)
        n_new += 1
        if eos_id is not None and nxt.item() == eos_id:
            break
    return idx, n_new


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="path to ckpt_final.pt")
    ap.add_argument("--gpu", type=int, default=None, help="CUDA_VISIBLE_DEVICES index (default: keep env)")
    ap.add_argument("--device", default=None, help="cuda | cpu (default: cuda if available)")
    ap.add_argument("--prompt", default=None, help="single prompt (default: a small built-in set)")
    ap.add_argument("--prompts-file", default=None, help="one prompt per line")
    ap.add_argument("--n", type=int, default=5, help="completions to print")
    ap.add_argument("--max-new", type=int, default=80)
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=None, help="optional top-k prefilter, e.g. 50")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--json", action="store_true", help="also write <out>.samples.json")
    args = ap.parse_args()

    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(os.path.join(args.data_dir, "tokenizer"))

    t0 = time.time()
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    mcfg = ModelConfig(**ck["cfg"]["model"]).finalize(ck["cfg"]["model"]["vocab_size"])
    model = TransformerLM(mcfg, dtype=torch.float32, checkpoint=False)
    missing, unexpected = model.load_state_dict(ck["model"], strict=False)
    # the saved dict is the raw (uncompiled) state; anything unmatched here is a real problem
    if missing or unexpected:
        raise SystemExit(f"state_dict mismatch: missing={missing[:5]} unexpected={unexpected[:5]}")
    model = model.to(device).eval()
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"ckpt     : {args.ckpt}")
    print(f"model    : L{mcfg.n_layers} d{mcfg.d_model} f{mcfg.ffn_width} {mcfg.attention}"
          f"/kv{mcfg.n_kv_heads} {mcfg.ffn_type} ctx{mcfg.context_length}  "
          f"{n_params/1e6:.1f}M params")
    print(f"trained  : {ck['tokens']/1e6:.1f}M tokens, val_loss {ck['val_loss']:.4f}")
    print(f"device   : {device}  load {time.time()-t0:.1f}s  "
          f"vram {torch.cuda.max_memory_allocated(device)/2**30:.2f} GB" if device.startswith("cuda")
          else f"device   : {device}  load {time.time()-t0:.1f}s")
    print(f"sampling : n={args.n} max_new={args.max_new} temperature={args.temperature} "
          f"top_p={args.top_p} top_k={args.top_k} seed={args.seed}\n")

    if args.prompt is not None:
        prompts = [args.prompt]
    elif args.prompts_file:
        with open(args.prompts_file) as f:
            prompts = [l.rstrip("\n") for l in f if l.strip()]
    else:
        prompts = DEFAULT_PROMPTS
    # --n completions: spread over the prompts (if fewer prompts than n, cycle them)
    jobs = [prompts[i % len(prompts)] for i in range(args.n)]

    bos, eos = tok.bos_token_id, tok.eos_token_id
    gen = torch.Generator(device=device)
    gen.manual_seed(args.seed)
    out_records = []
    t1 = time.time()
    total_new = 0
    with torch.autocast(device.split(":")[0], dtype=torch.bfloat16, enabled=device.startswith("cuda")):
        for i, prompt in enumerate(jobs, 1):
            ids = tok(prompt, return_tensors="pt", add_special_tokens=False)["input_ids"][0]
            ids = torch.cat([torch.tensor([bos]), ids]).to(device).unsqueeze(0)
            out, n_new = sample_top_p(model, ids, args.max_new, args.temperature, args.top_p,
                                      args.top_k, eos, gen)
            total_new += n_new
            text = tok.decode(out[0, 1:].tolist(), skip_special_tokens=False)
            print(f"--- [{i}] {prompt!r}  ({n_new} new tokens)")
            print(text)
            print()
            out_records.append({"prompt": prompt, "completion": text, "new_tokens": n_new})
    dt = time.time() - t1
    print(f"{total_new} tokens in {dt:.1f}s  ({total_new/dt:.1f} tok/s decode, "
          f"batch 1, no KV cache)")
    if args.json:
        path = args.ckpt + ".samples.json"
        with open(path, "w") as f:
            json.dump({"ckpt": args.ckpt, "tokens": ck["tokens"], "val_loss": ck["val_loss"],
                       "params": n_params, "sampling": {"temperature": args.temperature,
                                                        "top_p": args.top_p, "top_k": args.top_k,
                                                        "max_new": args.max_new, "seed": args.seed},
                       "samples": out_records}, f, indent=2)
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
