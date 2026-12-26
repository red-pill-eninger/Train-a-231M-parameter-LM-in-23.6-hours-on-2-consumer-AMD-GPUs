"""Tokenize FineFineWeb-sample JSONL into packed uint32 token shards.

Deterministic: file order is seeded shuffle; val files are disjoint from train.
Each sequence = [bos] + (context_length-1) tokens; documents are concatenated with
eos between them, then chunked (standard GPT pretraining packing).
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import random
import sys
import time

import numpy as np

# corpus root: pass --src, or set FINEFINEW_SRC, or symlink the corpus at ./FineFineWeb-sample
ROOT = os.environ.get("FINEFINEW_SRC", "FineFineWeb-sample")


def list_files(root: str = None) -> list[str]:
    root = root or ROOT
    files = sorted(glob.glob(os.path.join(root, "*", "*.jsonl")))
    return files


def split_train_val(files: list[str], seed: int = 1234, n_val_files: int = 2):
    rng = random.Random(seed)
    files = list(files)
    rng.shuffle(files)
    val = sorted(files[:n_val_files])
    train = files[n_val_files:]
    return train, val


def iter_docs(paths, min_chars: int = 200, max_chars: int = 200_000):
    for p in paths:
        with open(p, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                try:
                    d = json.loads(line)
                except Exception:
                    continue
                t = d.get("text") or ""
                if len(t) < min_chars or len(t) > max_chars:
                    continue
                yield t


def encode_stream(tok, docs, eos_id: int, out_path: str, target_tokens: int,
                  chunk_docs: int = 256, log_every: int = 2_000_000):
    """Tokenize docs and append to a .bin (uint32) file. Returns n_tokens written."""
    buf = []
    n = 0
    batch = []
    t0 = time.time()
    written = 0
    with open(out_path, "ab") as fout:
        while n < target_tokens:
            for d in docs:
                batch.append(d)
                if len(batch) >= chunk_docs:
                    enc = tok(batch, add_special_tokens=False)["input_ids"]
                    for ids in enc:
                        buf.extend(ids)
                        buf.append(eos_id)
                    batch = []
                    if len(buf) > 20_000_000:
                        arr = np.asarray(buf[:len(buf) // 4 * 4], dtype=np.uint32)
                        take = min(len(arr), target_tokens - n)
                        fout.write(arr[:take].tobytes())
                        n += take
                        written += take
                        buf = buf[len(arr):] if take == len(arr) else buf[take:]
                        if n % log_every < 4_000_000:
                            print(f"  {out_path}: {n/1e6:.1f}M tokens  ({n/1e6/(time.time()-t0):.2f} M tok/s)", flush=True)
                        if n >= target_tokens:
                            break
            if n >= target_tokens:
                break
            if not batch:
                # docs exhausted
                break
    return n


def main():
    global ROOT
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", default="HuggingFaceTB/SmolLM2-135M")
    ap.add_argument("--out", default="data")
    ap.add_argument("--train-tokens", type=int, default=int(1.4e9))
    ap.add_argument("--val-tokens", type=int, default=int(8_000_000))
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--n-val-files", type=int, default=2)
    ap.add_argument("--shard-tokens", type=int, default=int(100_000_000))
    ap.add_argument("--max-files", type=int, default=0)
    ap.add_argument("--src", default=ROOT, help="root of the FineFineWeb-sample jsonl tree")
    args = ap.parse_args()
    ROOT = args.src

    os.makedirs(args.out, exist_ok=True)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    eos = tok.eos_token_id
    bos = tok.bos_token_id
    print("tokenizer", args.tokenizer, "vocab", len(tok), "bos", bos, "eos", eos, flush=True)

    files = list_files()
    train, val = split_train_val(files, seed=args.seed, n_val_files=args.n_val_files)
    if args.max_files:
        train = train[: args.max_files]
    print(f"files: {len(files)} total, {len(train)} train, {len(val)} val", flush=True)
    meta = {
        "tokenizer": args.tokenizer, "vocab_size": len(tok), "bos": bos, "eos": eos,
        "val_files": val, "seed": args.seed, "n_train_files": len(train),
    }
    with open(os.path.join(args.out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    # ---- val (fixed) ----
    val_path = os.path.join(args.out, "val.bin")
    if not os.path.exists(val_path) or os.path.getsize(val_path) < args.val_tokens * 4:
        if os.path.exists(val_path):
            os.remove(val_path)
        n = encode_stream(tok, iter_docs(val), eos, val_path, args.val_tokens)
        print(f"val: {n} tokens", flush=True)
    else:
        print("val exists", flush=True)

    # ---- train (sharded) ----
    docs = iter_docs(train)
    shard_idx = 0
    done = 0
    while done < args.train_tokens:
        sp = os.path.join(args.out, f"train_{shard_idx:05d}.bin")
        want = min(args.shard_tokens, args.train_tokens - done)
        if os.path.exists(sp) and os.path.getsize(sp) >= want * 4:
            done += want
            shard_idx += 1
            continue
        if os.path.exists(sp):
            os.remove(sp)
        n = encode_stream(tok, docs, eos, sp, want)
        done += n
        shard_idx += 1
        print(f"shard {shard_idx-1}: {n} tokens; total {done/1e6:.1f}M", flush=True)
        if n == 0:
            print("ran out of documents", flush=True)
            break
    print("DONE", done, flush=True)


if __name__ == "__main__":
    main()
