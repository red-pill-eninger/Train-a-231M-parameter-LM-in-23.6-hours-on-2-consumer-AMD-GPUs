#!/usr/bin/env python
"""Collect results/bench/*.json into one markdown comparison table (ours + external models).

Reads the per-model bench JSONs produced by scripts/bench.py and the head-to-head BPB JSON from
scripts/eval_compare.py, and prints:
  1. the 8-task benchmark table (acc / acc_norm as lm-eval reports them),
  2. the tokenizer-independent BPB / nats table (only models evaluated on data/val_text.txt).

No model is run here; it only aggregates what is on disk. Usage:
    python scripts/bench_table.py            # markdown to stdout
    python scripts/bench_table.py --json out.json
"""
from __future__ import annotations

import argparse
import glob
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TASKS = ["mmlu", "hellaswag", "arc_easy", "arc_challenge", "piqa", "boolq", "winogrande", "lambada"]
# lm-eval's headline metric per task: acc_norm where it exists, acc otherwise
HEADLINE = {"mmlu": "acc", "hellaswag": "acc_norm", "arc_easy": "acc_norm", "arc_challenge": "acc_norm",
            "piqa": "acc_norm", "boolq": "acc", "winogrande": "acc", "lambada": "acc"}


def collect():
    models = {}
    for p in sorted(glob.glob(os.path.join(ROOT, "results/bench/*.json"))):
        name = os.path.basename(p)
        if name in ("head2head.json",):
            continue
        d = json.load(open(p))
        label = ("ours (" + os.path.basename(d.get("ckpt") or "") + ")") if not d.get("hf") else d["hf"]
        models[label] = d
    return models


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    models = collect()
    print("### Benchmarks (lm-eval-style, same script/prompts for every model)\n")
    hdr = "| metric | " + " | ".join(models) + " |"
    print(hdr)
    print("|" + "---|" * (len(models) + 1))
    for t in TASKS:
        cells = []
        for m, d in models.items():
            r = d["results"].get(t)
            cells.append("-" if not r else "%.1f" % (r[HEADLINE[t]] * 100))
        print("| %s (%s) | " % (t, HEADLINE[t]) + " | ".join(cells) + " |")
    for extra, key in (("hellaswag acc", "hellaswag"), ("arc_easy acc", "arc_easy"), ("piqa acc", "piqa"),
                       ("lambada last-word ppl", "lambada")):
        cells = []
        for m, d in models.items():
            r = d["results"].get(key)
            if not r:
                cells.append("-")
            elif "ppl" in extra:
                cells.append("%.1f" % r["last_word_ppl"])
            else:
                cells.append("%.1f" % (r["acc"] * 100))
        print("| %s | " % extra + " | ".join(cells) + " |")

    hp = os.path.join(ROOT, "results/bench/head2head.json")
    if os.path.exists(hp):
        d = json.load(open(hp))
        print("\n### BPB on the same val text (37.43 MB, 12,284 docs, per-model tokenizer)\n")
        print("| model | tokens | bytes/token | nats/token | ppl | BPB |")
        print("|---|---|---|---|---|---|")
        for r in d["rows"]:
            print("| %s | %.2fM | %.3f | %.4f | %.2f | %.4f |" % (
                r["model"], r["tokens"] / 1e6, r["bytes_per_token"], r["nats"], r["ppl"], r["bpb"]))
    if args.json:
        json.dump({m: d["results"] for m, d in models.items()}, open(args.json, "w"), indent=1)


if __name__ == "__main__":
    main()
