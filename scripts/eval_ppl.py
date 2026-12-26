#!/usr/bin/env python
"""Held-out perplexity / bits-per-byte for our checkpoints (and a sanity reference).

Reproduces the trainer's validation exactly (harness/data.py: non-overlapping windows of
ctx-1 stream tokens, BOS prefix, predict positions 1..ctx-1, bf16 autocast, mean nats per
predicted token), but scores the WHOLE val set instead of the 64x16x2 sequences the trainer
samples during training.

BPB (bits per byte) normalises away the tokenizer: bpb = nats / ln(2) / (bytes / tokens).
Bytes are counted over exactly the text that was tokenised into val.bin: the same docs in the
same order, with the same 200..200k char filter. The stream is doc_tokens + EOS per doc,
truncated at 8,000,000 tokens, so the last doc is cut mid-way; its bytes are prorated by token
share (error < 1 doc / ~40k docs).

Usage:
  python scripts/eval_ppl.py --ckpt ckpts/ckpt_final.pt
  python scripts/eval_ppl.py --ckpt <pt> --all      # every archived key moment, one table
  python scripts/eval_ppl.py --ckpt <pt> --device cpu --limit-seqs 64   # quick smoke
"""
import argparse
import glob
import json
import math
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from harness.model import ModelConfig, TransformerLM  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

VAL_FILES = json.load(open(os.path.join(ROOT, "data/meta.json")))["val_files"]
TOKENIZER = json.load(open(os.path.join(ROOT, "data/meta.json")))["tokenizer"]  # prep-time tokenizer (BOS 0, vocab 49152)
# The TRAINER does not use that tokenizer for BOS: train.py:224 loads data/tokenizer, a copy with 7
# appended specials (<|bos|>=49152, <|eos|>=49153, ...), and uses tok.bos_token_id = 49152 for
# every sequence prefix. meta.json["bos"] = 0 is therefore NOT what the model saw at position 0.
# Scoring with 0 gives 6.13 nats on ckpt_final (a token the model never saw at position 0); with
# 49152 it gives 3.15, matching the trainer's logged 3.157 (2026-12-25). Always take BOS from the
# trainer's tokenizer, exactly as harness/train.py:247 does.
TRAINER_TOKENIZER = os.path.join(ROOT, "data/tokenizer")


def trainer_bos():
    """BOS id exactly as harness/train.py computes it (train.py:224,247)."""
    return AutoTokenizer.from_pretrained(TRAINER_TOKENIZER).bos_token_id


def load_model(ckpt_path, device):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfgd = ck["cfg"] if isinstance(ck["cfg"], dict) else ck["cfg"].__dict__
    mcfg = ModelConfig(**cfgd["model"]).finalize(cfgd["model"]["vocab_size"]) if "model" in cfgd else ModelConfig(**cfgd).finalize(cfgd["vocab_size"])
    model = TransformerLM(mcfg, dtype=torch.float32, checkpoint=False)
    missing, unexpected = model.load_state_dict(ck["model"], strict=False)
    tied = [k for k in missing if not k.endswith("lm_head.weight")]
    assert not tied, f"missing keys: {missing}"
    assert not unexpected, f"unexpected keys: {unexpected}"
    return model.to(device).eval(), ck, mcfg


@torch.no_grad()
def score(model, val, T, bos, device, bs, limit_seqs=None, progress_every=512):
    """Mean nats over every predicted token of every full window of val.bin."""
    n_seqs = len(val) // (T - 1)
    if limit_seqs:
        n_seqs = min(n_seqs, limit_seqs)
    tot_nats, n_tok = 0.0, 0
    t0 = time.time()
    for b0 in range(0, n_seqs, bs):
        idx = range(b0, min(b0 + bs, n_seqs))
        xs = np.stack([np.concatenate(([bos], val[i * (T - 1):(i + 1) * (T - 1)])) for i in idx]).astype(np.int64)
        x = torch.from_numpy(xs).to(device)
        inp, tgt = x[:, :-1].contiguous(), x[:, 1:].contiguous()
        with torch.autocast(device_type="cuda" if device.startswith("cuda") else "cpu", dtype=torch.bfloat16, enabled=device.startswith("cuda")):
            loss = model(inp, tgt)  # mean nats over the batch
        tot_nats += loss.item() * inp.numel()
        n_tok += inp.numel()
        if (b0 // bs) % progress_every == 0 and b0:
            print(f"  {n_tok/1e6:.1f}M tokens  ppl {math.exp(tot_nats/n_tok):.3f}  {n_tok/(time.time()-t0)/1e3:.0f}K tok/s", flush=True)
    return tot_nats / n_tok, n_tok, n_seqs


def val_bytes_and_tokens(tok, eos_id, target_tokens=8_000_000):
    """Replay the prep stream over the two val files: bytes and tokens of the exact
    text that made it into val.bin (truncated at target_tokens)."""
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    from prepare_data import iter_docs  # same filter as the data prep
    n_tok = 0
    n_bytes = 0
    docs = iter_docs(VAL_FILES)
    batch, bbytes = [], []
    done = False
    while not done:
        for d in docs:
            batch.append(d)
            bbytes.append(len(d.encode("utf-8")))
            if len(batch) >= 256:
                enc = tok(batch, add_special_tokens=False)["input_ids"]
                for ids, nb in zip(enc, bbytes):
                    L = len(ids) + 1  # + EOS
                    if n_tok + L >= target_tokens:
                        # last (partially used) doc: prorate bytes by token share
                        take = target_tokens - n_tok
                        n_bytes += nb * (take / L)
                        n_tok = target_tokens
                        done = True
                        break
                    n_tok += L
                    n_bytes += nb
                batch, bbytes = [], []
                if done:
                    break
        if done or not batch and n_tok >= target_tokens:
            break
        if not batch:
            # docs exhausted before target (shouldn't happen for 8M)
            break
    return n_bytes, n_tok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="checkpoint with {model, cfg}, or a dir to glob with --all")
    ap.add_argument("--all", action="store_true", help="eval every ckpt_*.pt in the ckpt's dir")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--limit-seqs", type=int, default=None, help="score only the first N windows (smoke)")
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()
    os.chdir(ROOT)

    tok = AutoTokenizer.from_pretrained(TOKENIZER)
    eos = tok.eos_token_id  # prep-time EOS (=0, the doc separator actually in val.bin)
    bos = trainer_bos()  # trainer-time BOS (=49152), what the model saw at position 0
    print(f"[bos] trainer bos_token_id={bos} (prep tokenizer bos={tok.bos_token_id}, vocab {len(tok)})", flush=True)
    val = np.memmap("data/val.bin", dtype=np.uint32, mode="r")
    cache = "data/val_bytes.json"
    if os.path.exists(cache):
        vb = json.load(open(cache))
    else:
        print("counting val bytes (replaying the prep stream over the 2 val files)...", flush=True)
        t0 = time.time()
        nb, nt = val_bytes_and_tokens(tok, eos, target_tokens=len(val))
        vb = {"val_bytes": nb, "val_tokens": nt, "val_bin_tokens": int(len(val)), "sec": time.time() - t0}
        json.dump(vb, open(cache, "w"), indent=1)
        print(f"  {nb/1e6:.2f} MB over {nt/1e6:.3f}M tokens = {nb/nt:.4f} bytes/token  ({vb['sec']:.0f}s)", flush=True)
    bpt = vb["val_bytes"] / vb["val_tokens"]

    ckpts = sorted(glob.glob(os.path.join(args.ckpt, "ckpt_*.pt"))) if args.all else [args.ckpt]
    if args.all:
        def moment(p):
            """key moment in tokens, or None for non-moment files (ckpt_latest_full.pt etc.)"""
            n = os.path.basename(p)[5:-3]
            return 1e18 if n == "final" else (float(n.rstrip("M")) * 1e6 if n.endswith("M") and n[:-1].isdigit() else None)
        ckpts = [p for p in ckpts if moment(p) is not None]
        ckpts.sort(key=moment)
    rows = []
    for p in ckpts:
        model, ck, mcfg = load_model(p, args.device)
        T = mcfg.context_length
        nats, n_tok, n_seqs = score(model, val, T, bos, args.device, args.bs, args.limit_seqs)
        ppl = math.exp(nats)
        bpb = nats / math.log(2) / bpt
        toks = ck.get("tokens")
        row = {"ckpt": os.path.basename(p), "tokens": toks, "val_loss": ck.get("val_loss"), "nats": nats, "ppl": ppl,
               "bpb": bpb, "scored_tokens": n_tok, "seqs": n_seqs, "bytes_per_token": bpt, "bos": bos}
        rows.append(row)
        print(f"{os.path.basename(p):16s} trained {toks/1e9:.2f}B  nats {nats:.4f}  ppl {ppl:.3f}  bpb {bpb:.4f}  ({n_tok/1e6:.2f}M scored)", flush=True)
        del model
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()
    if args.json_out:
        json.dump({"val_bytes_per_token": bpt, "rows": rows}, open(args.json_out, "w"), indent=1)


if __name__ == "__main__":
    main()
