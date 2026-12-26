#!/usr/bin/env python
"""Zero/few-shot benchmarks for a harness checkpoint, lm-eval-harness style, no `datasets`/`lm_eval`.

What this measures
------------------
For every task item we score logP(continuation | context) under the model for each candidate
continuation and pick the argmax. Two normalisations are reported where lm-eval does:
  acc       raw logP
  acc_norm  logP / len(continuation chars)   (ARC, HellaSwag, OpenBookQA, PIQA in lm-eval)
Partial evaluation (Winogrande): the context is the sentence with the blank filled by the option
and the continuation is the text AFTER the blank; only the continuation is scored.

Why a val gate
--------------
On 2026-12-25 every external evaluation of ckpt_final scored 5.9-6.1 nats while the trainer logged
3.157, because the prep tokenizer's BOS (0) was used instead of the trainer tokenizer's BOS (49152,
data/tokenizer). The model had only ever seen 49152 at position 0. Before any task runs, this
script scores 64 windows of data/val.bin exactly as harness/train.py does and REFUSES to continue
unless the nats are within --gate-tol of the checkpoint's recorded val_loss. A wrong BOS, a wrong
ModelConfig, or a stale checkpoint therefore cannot produce a silently wrong benchmark table.

Model load is the trainer's recipe (fp32 params, bf16 autocast, fused CE), from the bf16 export.

Tasks (shot counts are the lm-eval defaults; SmolLM2-135M reports the same)
---------------------------------------------------------------------------
  lambada_openai  0-shot  last-word accuracy + ppl            EleutherAI/lambada_openai  test_en  5153
  hellaswag      10-shot  acc_norm                             Rowan/hellaswag              val   10042
  arc_easy        0-shot  acc_norm + acc                       allenai/ai2_arc ARC-Easy     test   2376
  arc_challenge   0-shot  acc_norm + acc (bonus)               allenai/ai2_arc ARC-Challenge test   1172
  piqa            0-shot  acc_norm + acc                       baber/piqa                   test   1838
  boolq           0-shot  acc                                  google/boolq                 val    3270
  winogrande      0-shot  acc (partial eval)                    allenai/winogrande xl       val    1267
  mmlu            5-shot  acc, --mmlu-n stratified over 57 subj cais/mmlu all/test           14042

Usage (GPU1 only: GPU0 is the game card)
  CUDA_VISIBLE_DEVICES=1 PYTHONPATH=$PWD python scripts/bench.py --ckpt <ckpt.pt> --out results/bench/<name>.json
  add --tasks lambada,hellaswag to subset; --limit N for a smoke; --mmlu-n 200 (default 200).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from harness.model import ModelConfig, TransformerLM  # noqa: E402

TRAINER_TOKENIZER = os.path.join(ROOT, "data/tokenizer")  # the tokenizer the trainer used (BOS 49152)
HF_CACHE_DIR = os.path.join(ROOT, "data", "bench_cache")  # parquet/jsonl downloads (not committed)


# ----------------------------------------------------------------------------
# data access
# ----------------------------------------------------------------------------
def _hf(repo, fname):
    from huggingface_hub import hf_hub_download
    return hf_hub_download(repo, fname, repo_type="dataset", cache_dir=HF_CACHE_DIR)


def _parquet(repo, fname):
    import pyarrow.parquet as pq
    return pq.read_table(_hf(repo, fname)).to_pylist()


def _jsonl(repo, fname):
    return [json.loads(l) for l in open(_hf(repo, fname))]


def load_task(name, mmlu_n=200, seed=0):
    """Return dict(rows=[{context, continuations:[str], gold:int}], shots=[rows] | None, n_shot=int)."""
    if name == "lambada":
        rows = []
        for r in _jsonl("EleutherAI/lambada_openai", "data/lambada_test_en.jsonl"):
            t = r["text"].rstrip()
            i = t.rfind(" ")
            rows.append({"context": t[:i], "continuations": [t[i:]], "gold": 0})
        return {"rows": rows, "n_shot": 0, "type": "lambada"}
    if name == "hellaswag":
        val = _parquet("Rowan/hellaswag", "data/validation-00000-of-00001.parquet")
        tr = _parquet("Rowan/hellaswag", "data/train-00000-of-00001.parquet")
        rnd = random.Random(seed)
        shots = rnd.sample(tr, 10)
        # lm-eval: context = activity_label + ": " + ctx_a + " " + ctx_b.capitalize(); endings preprocessed
        def prep(r):
            ctx = (r["ctx_a"] + " " + r["ctx_b"].capitalize()).strip() if r["ctx_b"] else r["ctx_a"]
            return {"context": r["activity_label"] + ": " + ctx, "continuations": [" " + e for e in r["endings"]],
                    "gold": int(r["label"])}
        return {"rows": [prep(r) for r in val], "shots": [prep(r) for r in shots], "n_shot": 10, "type": "mc"}
    if name in ("arc_easy", "arc_challenge"):
        split = "ARC-Easy" if name == "arc_easy" else "ARC-Challenge"
        rows = []
        for r in _parquet("allenai/ai2_arc", f"{split}/test-00000-of-00001.parquet"):
            texts, labels = r["choices"]["text"], r["choices"]["label"]
            if r["answerKey"] not in labels:
                continue
            rows.append({"context": f"Question: {r['question']}\nAnswer:", "continuations": [" " + t for t in texts],
                         "gold": labels.index(r["answerKey"])})
        return {"rows": rows, "n_shot": 0, "type": "mc"}
    if name == "piqa":
        # baber/piqa's test split is UNLABELLED (label -1 for all 3084 rows). lm-eval scores the 1838-row
        # validation split, which is the standard PIQA eval set.
        rows = [{"context": f"Question: {r['goal']}\nAnswer:", "continuations": [" " + r["sol1"], " " + r["sol2"]],
                 "gold": int(r["label"])} for r in _parquet("baber/piqa", "piqa_validation.parquet")]
        return {"rows": rows, "n_shot": 0, "type": "mc"}
    if name == "boolq":
        rows = [{"context": f"{r['passage']}\nQuestion: {r['question']}?\nAnswer:",
                 "continuations": [" no", " yes"], "gold": int(bool(r["answer"]))} for r in _parquet("google/boolq", "data/validation-00000-of-00001.parquet")]
        return {"rows": rows, "n_shot": 0, "type": "mc"}
    if name == "winogrande":
        rows = []
        for r in _parquet("allenai/winogrande", "winogrande_xl/validation-00000-of-00001.parquet"):
            s = r["sentence"]
            i = s.index("_")
            pre, post = s[:i], s[i + 1:]
            # partial evaluation: option fills the blank (part of context), continuation = text after blank
            rows.append({"context": pre + r["option1"], "context2": pre + r["option2"], "continuations": [post],
                         "gold": int(r["answer"]) - 1})
        return {"rows": rows, "n_shot": 0, "type": "partial"}
    if name == "mmlu":
        test = _parquet("cais/mmlu", "all/test-00000-of-00001.parquet")
        dev = _parquet("cais/mmlu", "all/dev-00000-of-00001.parquet")
        by_subj = defaultdict(list)
        for r in dev:
            by_subj[r["subject"]].append(r)
        if mmlu_n and mmlu_n < len(test):
            rnd = random.Random(seed)
            by = defaultdict(list)
            for r in test:
                by[r["subject"]].append(r)
            subjects = sorted(by)
            per = {s: mmlu_n // len(subjects) for s in subjects}
            for s in subjects[:mmlu_n % len(subjects)]:  # round-robin the remainder: exactly mmlu_n
                per[s] += 1
            rows = []
            for s in subjects:
                rows += rnd.sample(by[s], min(per[s], len(by[s])))
        else:
            rows = list(test)
        # lm-eval mmlu 5-shot: header, the subject's 5 dev examples, then the test question.
        # Answer = the letter continuation " A".." D"; acc is exact match on the argmax choice.
        HDR = "The following are multiple choice questions (with answers) about {s}.\n\n"
        out = []
        for r in rows:
            subj = r["subject"]
            shots = "\n\n".join(_mmlu_q({**s, "subject": subj}, header=False) + " " + "ABCD"[int(s["answer"])]
                                 for s in by_subj.get(subj, [])[:5])
            ctx = HDR.format(s=" ".join(subj.split("_"))) + (shots + "\n\n" if shots else "") + _mmlu_q(r, header=False)
            out.append({"context": ctx, "continuations": [" " + c for c in "ABCD"[:len(r["choices"])]],
                        "gold": int(r["answer"])})
        return {"rows": out, "n_shot": 5, "type": "mc", "prebuilt": True}
    raise ValueError(name)


# ----------------------------------------------------------------------------
# model
# ----------------------------------------------------------------------------
class Scorer:
    """Scores a harness checkpoint (trainer recipe) or any HF causal LM (--hf repo)."""

    def __init__(self, ckpt=None, device="cuda", bs=16, hf=None):
        from transformers import AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(hf) if hf else AutoTokenizer.from_pretrained(TRAINER_TOKENIZER)
        self.bs = bs
        self.device = device
        if hf:
            # external model: its own tokenizer and BOS; context capped at 1024 so every model is
            # scored with the same window budget as ours (ours is 1024).
            from transformers import AutoModelForCausalLM
            self.is_hf = True
            self.hf = hf
            self.bos = self.tok.bos_token_id if self.tok.bos_token_id is not None else (self.tok.eos_token_id or 0)
            self.model = AutoModelForCausalLM.from_pretrained(hf, dtype=torch.bfloat16).to(device).eval()
            self.T = int(min(1024, getattr(self.model.config, "max_position_embeddings", 1024) or 1024))
            self.recorded_val = None  # no harness val curve for an external model
            self.mcfg = None
            return
        self.is_hf = False
        self.bos = self.tok.bos_token_id  # exactly as harness/train.py:247
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        cfgd = ck["cfg"] if isinstance(ck["cfg"], dict) else ck["cfg"].__dict__
        mc = cfgd["model"] if "model" in cfgd else cfgd
        self.mcfg = ModelConfig(**mc).finalize(mc["vocab_size"])
        self.T = self.mcfg.context_length
        self.model = TransformerLM(self.mcfg, dtype=torch.float32, checkpoint=False)
        self.model.load_state_dict(ck["model"], strict=True)
        self.model = self.model.to(device).eval()
        self.recorded_val = ck.get("val_loss")

    def logits(self, ids):
        out = self.model(ids)
        return out.logits if hasattr(out, "logits") else out

    @torch.no_grad()
    def val_gate(self, tol=0.15, n=128):
        """Score the first n windows of data/val.bin with the trainer's exact recipe. Aborts on mismatch.
        Per-window nats have std ~0.5, so the standard error at n=128 is ~0.045: tol 0.15 is ~3 sigma
        and still catches a BOS-class error (~+3 nats) by a factor of 20. First 64 windows score 3.21
        vs the full-set 3.166 on ckpt_final, i.e. the head of val.bin is slightly harder than average.
        Skipped for external models: val.bin is tokenized with the trainer tokenizer."""
        if getattr(self, "is_hf", False):
            return None
        val = np.memmap(os.path.join(ROOT, "data/val.bin"), dtype=np.uint32, mode="r")
        T = self.T
        xs = np.stack([np.concatenate(([self.bos], val[i * (T - 1):(i + 1) * (T - 1)])) for i in range(n)]).astype(np.int64)
        tot, ntok = 0.0, 0
        for b0 in range(0, n, self.bs):
            x = torch.from_numpy(xs[b0:b0 + self.bs]).to(self.device)
            inp, tgt = x[:, :-1].contiguous(), x[:, 1:].contiguous()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = self.model(inp, tgt)
            tot += loss.item() * inp.numel()
            ntok += inp.numel()
        nats = tot / ntok
        print(f"[gate] val nats {nats:.4f} on {n} windows | checkpoint recorded {self.recorded_val} | BOS {self.bos}", flush=True)
        if self.recorded_val is not None and abs(nats - self.recorded_val) > tol:
            raise SystemExit(f"[gate] FAIL: {nats:.4f} vs recorded {self.recorded_val:.4f} (tol {tol}). "
                             "Model/config/BOS mismatch; refusing to benchmark (see scripts/eval_ppl.py header).")
        return nats

    @torch.no_grad()
    def logprobs(self, token_lists):
        """logits -> log_softmax for a batch of token lists (right-padded). Returns (logp, mask) [B, L, V] fp32."""
        L = max(len(t) for t in token_lists)
        ids = torch.full((len(token_lists), L), self.bos, dtype=torch.long)
        for i, t in enumerate(token_lists):
            ids[i, :len(t)] = torch.tensor(t, dtype=torch.long)
        ids = ids.to(self.device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = self.logits(ids)
        return F.log_softmax(logits.float(), dim=-1), ids

    @torch.no_grad()
    def score_pairs(self, pairs):
        """pairs: [(ctx_tokens, cont_tokens)]. Returns sum logP(cont | ctx) per pair, in batches."""
        out = np.zeros(len(pairs), dtype=np.float64)
        # sort by length to reduce padding, keep index
        order = sorted(range(len(pairs)), key=lambda i: len(pairs[i][0]) + len(pairs[i][1]))
        for b0 in range(0, len(order), self.bs):
            idx = order[b0:b0 + self.bs]
            batch = [pairs[i] for i in idx]
            seqs = [c + t for c, t in batch]
            # always [BOS] + at most T-1 context tokens: a sequence of exactly T tokens must lose its
            # first token too (adding BOS on top of T tokens gave T+1 and overflowed the RoPE cache)
            seqs = [[self.bos] + s[-(self.T - 1):] for s in seqs]
            logp, ids = self.logprobs(seqs)
            for j, (i, (c, t)) in enumerate(zip(idx, batch)):
                L = len(seqs[j])
                # the continuation is the last len(t) tokens of the sequence; logit at p-1 predicts seq[p]
                tgt = ids[j, L - len(t):L]
                lp = logp[j, L - len(t) - 1:L - 1, :].gather(-1, tgt.unsqueeze(-1)).float().sum()
                out[i] = lp.item()
            del logp
        return out


# ----------------------------------------------------------------------------
# task drivers
# ----------------------------------------------------------------------------
def _ctx_len(s, tok):
    return len(tok(s, add_special_tokens=False)["input_ids"])


def run_mc(scorer, task, tok, limit=None, progress=None):
    rows = task["rows"][:limit] if limit else task["rows"]
    n_shot = task["n_shot"]
    pairs, meta = [], []
    for ri, r in enumerate(rows):
        if task["type"] == "partial":
            for ci in range(2):
                ctx = r["context"] if ci == 0 else r["context2"]
                pairs.append((ctx, r["continuations"][0]))
        else:
            ctx = r["context"]
            if n_shot and not task.get("prebuilt"):
                shots = task["shots"][r["subject"]] if isinstance(task["shots"], dict) else task["shots"]
                ctx = "\n\n".join(_shot_text(s, task) for s in shots) + "\n\n" + _question(r, task)
            pairs += [(ctx, c) for c in r["continuations"]]
    # tokenize once per unique string
    uniq = {}
    def enc(s):
        if s not in uniq:
            uniq[s] = tok(s, add_special_tokens=False)["input_ids"]
        return uniq[s]
    tpairs = [(enc(c), enc(t)) for c, t in pairs]
    lps = scorer.score_pairs(tpairs)
    correct = correct_norm = 0
    pos = 0
    for ri, r in enumerate(rows):
        k = len(r["continuations"]) if task["type"] != "partial" else 1
        if task["type"] == "partial":
            l = [lps[pos], lps[pos + 1]]
            pos += 2
        else:
            l = lps[pos:pos + k]
            pos += k
        pred = int(np.argmax(l))
        pred_n = int(np.argmax([x / max(1, len(c.strip())) for x, c in zip(l, r["continuations"])]))
        correct += pred == r["gold"]
        correct_norm += pred_n == r["gold"]
    n = len(rows)
    return {"n": n, "acc": correct / n, "acc_norm": correct_norm / n}


def _shot_text(s, task):
    """A few-shot demonstration line(s) for a question row `s`."""
    if task["type"] == "mc" and "choices" in s:  # mmlu-style raw row
        return _mmlu_q(s) + " " + s["choices"][int(s["answer"])]
    return _question(s, task) + s["continuations"][s["gold"]]


def _question(r, task):
    if "choices" in r and "subject" in r:  # raw mmlu test row
        return _mmlu_q(r)
    return r["context"]


def _mmlu_q(r, header=True):
    L = "ABCDEFGH"[:len(r["choices"])]
    h = (f"The following are multiple choice questions (with answers) about "
         f"{' '.join(r['subject'].replace('_', ' '))}.\n\n") if header else ""
    return (h + r["question"] + "\n" + "\n".join(f"{l}. {c}" for l, c in zip(L, r["choices"])) + "\nAnswer:")


@torch.no_grad()
def run_lambada(scorer, task, tok, limit=None):
    """Last-word prediction, GPT-2/GPT-3 convention: score logP of the target word tokens
    (last_word_ppl) and check whether GREEDY generation reproduces the word exactly (acc)."""
    rows = task["rows"][:limit] if limit else task["rows"]
    pairs = []
    for r in rows:
        c = tok(r["context"], add_special_tokens=False)["input_ids"]
        full = tok(r["context"] + r["continuations"][0], add_special_tokens=False)["input_ids"]
        pairs.append((c, full[len(c):]))
    lps = scorer.score_pairs(pairs)
    nats = -float(np.sum(lps))
    ntok = int(sum(len(t) for _, t in pairs))

    # greedy decoding of the last word. RIGHT-pad the batch: left padding would shift RoPE positions
    # and change the logits (that bug scored 1.77% here while the per-row path was fine).
    T = scorer.T
    cur = [([scorer.bos] + c[-(T - 1):]) for c, _ in pairs]
    gen = ["" for _ in cur]
    done = [False] * len(cur)
    for _ in range(8):
        live = [i for i in range(len(cur)) if not done[i]]
        if not live:
            break
        for b0 in range(0, len(live), 16):
            idx = live[b0:b0 + 16]
            L = max(len(cur[i]) for i in idx)
            ids = torch.zeros((len(idx), L), dtype=torch.long)
            for j, i in enumerate(idx):
                ids[j, :len(cur[i])] = torch.tensor(cur[i], dtype=torch.long)
            ids = ids.to(scorer.device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = scorer.logits(ids)
            for j, i in enumerate(idx):
                nxt = int(logits[j, len(cur[i]) - 1].argmax())
                cur[i].append(nxt)
                if len(cur[i]) > T:  # keep [BOS] + the newest T-1 tokens
                    cur[i] = [cur[i][0]] + cur[i][-T + 1:]
                gen[i] += tok.decode([nxt])
                g = gen[i]
                tgt = rows[i]["continuations"][0].strip()
                if g.strip() == tgt or g.endswith(" ") or "\n" in g or len(g) >= len(tgt) + 4:
                    done[i] = True
    acc = float(np.mean([gen[i].strip() == rows[i]["continuations"][0].strip() for i in range(len(rows))]))
    return {"n": len(rows), "acc": acc, "last_word_ppl": math.exp(nats / ntok), "words": ntok}


def run_bench(scorer, names, mmlu_n=200, limit=None, seed=0, partial_out=None):
    tok = scorer.tok
    results = {}
    for name in names:
        t0 = time.time()
        task = load_task(name, mmlu_n, seed)
        if name == "lambada":
            res = run_lambada(scorer, task, tok, limit)
        else:
            res = run_mc(scorer, task, tok, limit)
        res["sec"] = time.time() - t0
        res["n_shot"] = task["n_shot"]
        results[name] = res
        if partial_out:  # a crash in a later task must not lose the finished ones
            json.dump({"partial": True, "results": results}, open(partial_out, "w"), indent=1)
        acc = res["acc_norm"] if res.get("acc_norm") is not None else res["acc"]
        print(f"[{name}] n={res['n']} shot={task['n_shot']} acc={res['acc']*100:.2f}"
              + (f" acc_norm={res['acc_norm']*100:.2f}" if "acc_norm" in res else "")
              + (f" ppl={res['last_word_ppl']:.1f}" if "last_word_ppl" in res else "")
              + f"  ({res['sec']:.0f}s)", flush=True)
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--hf", default=None, help="score an external HF model instead of a harness ckpt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tasks", default="lambada,hellaswag,arc_easy,arc_challenge,piqa,boolq,winogrande,mmlu")
    ap.add_argument("--mmlu-n", type=int, default=200, help="0 = full 14042-question test set")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--gate-tol", type=float, default=0.15)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.chdir(ROOT)
    names = [n.strip() for n in args.tasks.split(",") if n.strip()]
    scorer = Scorer(args.ckpt, args.device, args.bs, hf=args.hf)
    gate = scorer.val_gate(args.gate_tol)
    res = run_bench(scorer, names, args.mmlu_n, args.limit, args.seed, partial_out=args.out + ".partial")
    out = {"ckpt": args.ckpt or args.hf, "hf": args.hf, "gate_val_nats": gate, "recorded_val_loss": scorer.recorded_val,
           "bos": scorer.bos, "limit": args.limit, "mmlu_n": args.mmlu_n, "seed": args.seed, "results": res}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=1)
    print("BENCH", json.dumps({k: round(v["acc"] * 100, 2) for k, v in res.items()}), flush=True)


if __name__ == "__main__":
    main()
