#!/usr/bin/env python
"""Tokenizer-independent head-to-head: bits-per-byte (and nats/token) on the SAME val text.

The val set of this project is data/val.bin = 8,000,000 tokens of the two held-out FineFineWeb
files (data/meta.json val_files), tokenized with the SmolLM2 tokenizer and separated by EOS.
Any model with a different tokenizer must see the same CHARACTERS, not the same token ids, so
this script rebuilds the exact val text (whole documents, in prep order, up to the 8M-token
boundary), writes it once to data/val_text.txt, and then scores it with each model's own
tokenizer, normalising by the UTF-8 byte count:

    BPB = nats / ln2 / bytes(text)

Protocol (identical for every model): the token stream is cut into non-overlapping windows of
1024 tokens; each window starts with the model's BOS token; every token is scored (mean nats),
so nats/token is directly comparable across models too. bytes/token is reported so the
difference between "better tokenizer" and "better model" stays visible.

Models
  --harness <ckpt.pt>      the trainer's own checkpoint (harness.model), BOS from data/tokenizer
  --hf <repo or path>      transformers AutoModelForCausalLM (SmolLM2-135M, gpt2, LFM2.5-350M, ...)
The val.bin number for the harness model (3.166 nats) is reproduced separately by
scripts/eval_ppl.py; here the text is the whole-document prefix so it differs by a hair.

Usage (GPU1 only):
  CUDA_VISIBLE_DEVICES=1 PYTHONPATH=$PWD python scripts/eval_compare.py --harness <ckpt.pt> \
      --hf HuggingFaceTB/SmolLM2-135M --hf gpt2 --out results/bench/head2head.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

PREP_TOKENIZER = "HuggingFaceTB/SmolLM2-135M"  # what prepare_data.py tokenized with
TRAINER_TOKENIZER = os.path.join(ROOT, "data/tokenizer")  # trainer's copy (BOS 49152)
VAL_TEXT = os.path.join(ROOT, "data", "val_text.txt")
VAL_TEXT_META = os.path.join(ROOT, "data", "val_text_meta.json")
CTX = 1024


def build_val_text(force=False, budget_tokens=8_000_000):
    """Whole documents of the 2 val files in prep order while the prep token count stays <= budget."""
    if os.path.exists(VAL_TEXT) and os.path.exists(VAL_TEXT_META) and not force:
        return json.load(open(VAL_TEXT_META))
    from transformers import AutoTokenizer
    from prepare_data import iter_docs
    tok = AutoTokenizer.from_pretrained(PREP_TOKENIZER)
    files = json.load(open(os.path.join(ROOT, "data/meta.json")))["val_files"]
    n_tok, n_bytes, n_docs = 0, 0, 0
    out = open(VAL_TEXT, "w", encoding="utf-8")
    for t in iter_docs(files):
        ids = tok(t, add_special_tokens=False)["input_ids"]
        L = len(ids) + 1  # + EOS, as prepare_data does
        if n_tok + L > budget_tokens:
            break
        out.write(t)
        n_tok += L
        n_bytes += len(t.encode("utf-8"))
        n_docs += 1
    out.close()
    meta = {"docs": n_docs, "prep_tokens": n_tok, "bytes": n_bytes, "bytes_per_token_prep": n_bytes / n_tok,
            "budget_tokens": budget_tokens, "val_files": files}
    json.dump(meta, open(VAL_TEXT_META, "w"), indent=1)
    print(f"[val_text] {n_docs} docs, {n_tok} prep tokens, {n_bytes/1e6:.2f} MB -> {VAL_TEXT}", flush=True)
    return meta


@torch.no_grad()
def eval_harness(ckpt, text_ids, bos, device="cuda", bs=16):
    from harness.model import ModelConfig, TransformerLM
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    cfgd = ck["cfg"] if isinstance(ck["cfg"], dict) else ck["cfg"].__dict__
    mc = cfgd["model"] if "model" in cfgd else cfgd
    mcfg = ModelConfig(**mc).finalize(mc["vocab_size"])
    T = mcfg.context_length
    model = TransformerLM(mcfg, dtype=torch.float32, checkpoint=False)
    model.load_state_dict(ck["model"], strict=True)
    model = model.to(device).eval()
    loss_fn = torch.nn.functional.cross_entropy
    tot, ntok, t0 = 0.0, 0, time.time()
    n = (len(text_ids) // T) * T
    for b0 in range(0, n, T * bs):
        win = [text_ids[i:i + T] for i in range(b0, min(b0 + T * bs, n), T)]
        x = torch.tensor([[bos] + w[:-1] for w in win], dtype=torch.long, device=device)
        y = torch.tensor([w[:] for w in win], dtype=torch.long, device=device)  # predict w[k] from BOS,w[:k]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x)
        # harness model returns (loss) when targets given; here logits
        l = loss_fn(logits.float().reshape(-1, logits.shape[-1]), y.reshape(-1)).item()
        tot += l * y.numel()
        ntok += y.numel()
        if b0 % (T * bs * 16) == 0 and b0:
            print(f"    {ntok/1e6:.2f}M tok  nats {tot/ntok:.4f}  {ntok/(time.time()-t0)/1e3:.0f}K tok/s", flush=True)
    return tot / ntok, ntok


@torch.no_grad()
def eval_hf(repo, text_ids, device="cuda", bs=8):
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained(repo)
    bos = tok.bos_token_id
    model = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.bfloat16).to(device).eval()
    T = min(CTX, getattr(model.config, "max_position_embeddings", CTX) or CTX)
    tot, ntok, t0 = 0.0, 0, time.time()
    n = (len(text_ids) // T) * T
    loss_fn = torch.nn.functional.cross_entropy
    for b0 in range(0, n, T * bs):
        win = [text_ids[i:i + T] for i in range(b0, min(b0 + T * bs, n), T)]
        x = torch.tensor([[bos] + w[:-1] for w in win], dtype=torch.long, device=device)
        y = torch.tensor([w[:] for w in win], dtype=torch.long, device=device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x).logits
        l = loss_fn(logits.float().reshape(-1, logits.shape[-1]), y.reshape(-1)).item()
        tot += l * y.numel()
        ntok += y.numel()
        if b0 % (T * bs * 16) == 0 and b0:
            print(f"    {ntok/1e6:.2f}M tok  nats {tot/ntok:.4f}  {ntok/(time.time()-t0)/1e3:.0f}K tok/s", flush=True)
    del model
    torch.cuda.empty_cache()
    return tot / ntok, ntok, bos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--harness", default=None)
    ap.add_argument("--hf", action="append", default=[])
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit-bytes", type=int, default=None, help="score only the first N bytes (smoke)")
    args = ap.parse_args()
    os.chdir(ROOT)
    meta = build_val_text()
    text = open(VAL_TEXT, encoding="utf-8").read()
    if args.limit_bytes:
        text = text[:args.limit_bytes]
    nbytes = len(text.encode("utf-8"))
    print(f"[text] {len(text)/1e6:.2f}M chars, {nbytes/1e6:.2f} MB, {meta['docs']} docs", flush=True)
    rows = []

    if args.harness:
        from transformers import AutoTokenizer
        tok_tr = AutoTokenizer.from_pretrained(TRAINER_TOKENIZER)
        ids = tok_tr(text, add_special_tokens=False)["input_ids"]
        print(f"[harness] tokenized with the trainer tokenizer: {len(ids)/1e6:.2f}M tokens, "
              f"{nbytes/len(ids):.3f} bytes/token, BOS {tok_tr.bos_token_id}", flush=True)
        nats, ntok = eval_harness(args.harness, ids, tok_tr.bos_token_id, args.device)
        row = {"model": os.path.basename(args.harness), "kind": "harness", "bos": tok_tr.bos_token_id,
               "tokens": ntok, "bytes": nbytes, "bytes_per_token": nbytes / ntok, "nats": nats,
               "ppl": math.exp(nats), "bpb": nats / math.log(2) / (nbytes / ntok)}
        rows.append(row)
        print("  %-34s nats %.4f  ppl %6.2f  bpb %.4f  (%.3f bytes/tok)" % (row["model"], nats, row["ppl"], row["bpb"], row["bytes_per_token"]), flush=True)

    for repo in args.hf:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(repo)
        ids = tok(text, add_special_tokens=False)["input_ids"]
        print(f"[{repo}] {len(ids)/1e6:.2f}M tokens, {nbytes/len(ids):.3f} bytes/token", flush=True)
        nats, ntok, bos = eval_hf(repo, ids, args.device)
        row = {"model": repo, "kind": "hf", "bos": bos, "tokens": ntok, "bytes": nbytes,
               "bytes_per_token": nbytes / ntok, "nats": nats, "ppl": math.exp(nats),
               "bpb": nats / math.log(2) / (nbytes / ntok)}
        rows.append(row)
        print("  %-34s nats %.4f  ppl %6.2f  bpb %.4f  (%.3f bytes/tok)" % (repo, nats, row["ppl"], row["bpb"], row["bytes_per_token"]), flush=True)

    json.dump({"text_bytes": nbytes, "meta": meta, "limit_bytes": args.limit_bytes, "rows": rows},
              open(args.out, "w"), indent=1)
    print("\n| model | tokens | bytes/tok | nats/tok | ppl | BPB |")
    print("|---|---|---|---|---|---|")
    for r in rows:
        print("| %s | %.2fM | %.3f | %.4f | %.2f | %.4f |" % (r["model"], r["tokens"] / 1e6, r["bytes_per_token"],
                                                              r["nats"], r["ppl"], r["bpb"]))


if __name__ == "__main__":
    main()
