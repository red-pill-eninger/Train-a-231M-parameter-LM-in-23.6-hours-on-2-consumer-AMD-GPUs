#!/usr/bin/env python
"""BabyLM-style probes for a small model + a multi-domain BPB profile. Final model only.

Why these tasks
---------------
The standard lm-eval suite (MMLU/ARC-c/WinoGrande, see scripts/bench.py) is built for >=1B models:
at 231M params and 4.6B training tokens those tasks sit at their chance floor and cannot separate
a good small model from a bad one. This script runs the benchmark family that was designed for
exactly this regime (BabyLM, 100M-word track): grammaticality minimal pairs (BLiMP), story
completion (StoryCloze / ROCStories) and the SuperGLUE dev sets, scored the same way as
scripts/bench.py (loglikelihood of each candidate, argmax wins), plus a per-domain BPB profile.

Tasks (0-shot, loglikelihood; all scored with the trainer's tokenizer and BOS 49152)
  blimp         nyu-mll/blimp, 67 subtasks x 1000 minimal pairs: acc = P(ll(good) > ll(bad)).
                reported per subtask, macro-avg over the 67, and by field (syntax/morphology)
  storycloze    LSDSem/ROCStories spring2016 test, 1871 items: 4-sentence story, pick the
                correct ending out of 2
  superglue     dev sets, as in BabyLM: boolq (3270), rte (277), cb (56), wic (638), copa (100)
  --domains     multi-domain BPB with the same protocol as eval_compare.py: web (our own val
                text), wiki (wikitext-103 raw test), books (pg19 test), code (the-stack-smol
                python) - 4 MB of text each, BPB = nats/ln2/bytes

Not available without an HF token / not published on the hub: EWoK (ewok-core is a gated repo)
and BLiMP-supplement. Everything else here is what BabyLM's own eval harness uses.

Usage (GPU1 only):
  CUDA_VISIBLE_DEVICES=1 PYTHONPATH=$PWD python scripts/eval_babylm.py \
      --ckpt ckpts/ckpt_final.pt \
      --out results/bench/babylm_final.json --domains
"""
from __future__ import annotations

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
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import importlib.util
_spec = importlib.util.spec_from_file_location("bench", os.path.join(ROOT, "scripts", "bench.py"))
B = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(B)

CACHE = os.path.join(ROOT, "data", "bench_cache")


def _pq(repo, fname):
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    p = hf_hub_download(repo, fname, repo_type="dataset", cache_dir=CACHE)
    return pq.read_table(p).to_pylist()


# ----------------------------------------------------------------------------
# BLiMP
# ----------------------------------------------------------------------------
def run_blimp(scorer, tok):
    from huggingface_hub import list_repo_files
    files = sorted(f for f in list_repo_files("nyu-mll/blimp", repo_type="dataset")
                   if f.endswith(".parquet"))
    subtasks = {}
    t0 = time.time()
    for fi, f in enumerate(files):
        name = f.split("/")[0]
        rows = _pq("nyu-mll/blimp", f)
        good = [tok(r["sentence_good"], add_special_tokens=False)["input_ids"] for r in rows]
        bad = [tok(r["sentence_bad"], add_special_tokens=False)["input_ids"] for r in rows]
        pairs = [([], g) for g in good] + [([], b) for b in bad]
        lp = scorer.score_pairs(pairs)
        n = len(rows)
        win = (lp[:n] > lp[n:])
        subtasks[name] = {"n": n, "acc": float(win.mean()), "field": rows[0].get("field"),
                          "linguistics_term": rows[0].get("linguistics_term")}
        if (fi + 1) % 10 == 0:
            print(f"    blimp {fi+1}/{len(files)} subtasks, {time.time()-t0:.0f}s", flush=True)
    accs = [v["acc"] for v in subtasks.values()]
    ns = [v["n"] for v in subtasks.values()]
    res = {"n_subtasks": len(subtasks), "n_pairs": int(sum(ns)),
           "macro_acc": float(np.mean(accs)), "micro_acc": float(np.average(accs, weights=ns)),
           "min_acc": float(np.min(accs)), "max_acc": float(np.max(accs)),
           "subtasks": subtasks}
    byfield = {}
    for k, v in subtasks.items():
        byfield.setdefault(v["field"], []).append(v["acc"])
    res["by_field"] = {k: float(np.mean(v)) for k, v in byfield.items()}
    # worst / best 5 subtasks: the shape of what the model has and has not learned
    order = sorted(subtasks.items(), key=lambda kv: kv[1]["acc"])
    res["worst5"] = [(k, round(v["acc"], 3)) for k, v in order[:5]]
    res["best5"] = [(k, round(v["acc"], 3)) for k, v in order[-5:]]
    return res


# ----------------------------------------------------------------------------
# StoryCloze (ROCStories)
# ----------------------------------------------------------------------------
def run_storycloze(scorer, tok):
    """StoryCloze 2016 test (ROCStories). NOTE the canonical Muennighoff/story_cloze repo is gated;
    this mirror (gimmaru/story_cloze-2016) is open and carries 1000 of the 1871 test items."""
    rows = _pq("gimmaru/story_cloze-2016", "data/test-00000-of-00001-ee3c794e969e0e1f.parquet")
    ctx, e1, e2, gold = [], [], [], []
    for r in rows:
        story = " ".join(r[f"input_sentence_{i}"].strip() for i in range(1, 5))
        ctx.append(tok(story, add_special_tokens=False)["input_ids"])
        e1.append(tok(" " + r["sentence_quiz1"], add_special_tokens=False)["input_ids"])
        e2.append(tok(" " + r["sentence_quiz2"], add_special_tokens=False)["input_ids"])
        gold.append(int(r["answer_right_ending"]) - 1)
    pairs = [(c, a) for c, a in zip(ctx, e1)] + [(c, b) for c, b in zip(ctx, e2)]
    lp = scorer.score_pairs(pairs)
    n = len(rows)
    l1, l2 = lp[:n], lp[n:]
    pred = (l2 > l1).astype(int)
    acc = float((pred == np.array(gold)).mean())
    # length-normalised variant (longer endings are penalised by raw loglik)
    l1n, l2n = l1 / np.array([len(x) for x in e1]), l2 / np.array([len(x) for x in e2])
    acc_n = float(((l2n > l1n).astype(int) == np.array(gold)).mean())
    return {"n": n, "acc": acc, "acc_len_norm": acc_n}


# ----------------------------------------------------------------------------
# BabyLM 2023 pipeline zero-shot suite (filter_data.zip from
# github.com/babylm/evaluation-pipeline-2023): the filtered BLiMP (12 linguistics-term files)
# and the held-out BLiMP-supplement (5 files: hypernym, qa_congruence easy/tricky,
# subject_aux_inversion, turn_taking). Same metric as BLiMP: ll(good) > ll(bad), 0-shot.
# ----------------------------------------------------------------------------
BABYLM_DIR = os.path.join(ROOT, "data", "babylm", "filter-data")


def run_babylm_filtered(scorer, tok):
    import glob
    res = {}
    for kind in ("blimp_filtered", "supplement_filtered"):
        files = sorted(glob.glob(os.path.join(BABYLM_DIR, kind, "*.json")))
        if not files:
            raise SystemExit(f"missing {kind}: extract filter_data.zip into data/babylm/ (see docstring)")
        per = {}
        for f in files:
            rows = [json.loads(l) for l in open(f, encoding="utf-8") if l.strip()]
            good = [tok(r["sentence_good"], add_special_tokens=False)["input_ids"] for r in rows]
            bad = [tok(r["sentence_bad"], add_special_tokens=False)["input_ids"] for r in rows]
            lp = scorer.score_pairs([([], g) for g in good] + [([], b) for b in bad])
            n = len(rows)
            per[os.path.basename(f)[:-5]] = {"n": n, "acc": float((lp[:n] > lp[n:]).mean())}
        accs = [v["acc"] for v in per.values()]
        res[kind] = {"files": per, "macro_acc": float(np.mean(accs)), "n": int(sum(v["n"] for v in per.values()))}
        print("[%s] %d files, %d pairs, macro %.2f" % (kind, len(per), res[kind]["n"], res[kind]["macro_acc"] * 100), flush=True)
        for k, v in sorted(per.items(), key=lambda kv: kv[1]["acc"]):
            print("    %-28s n=%-5d acc %6.2f" % (k, v["n"], v["acc"] * 100), flush=True)
    return res


# ----------------------------------------------------------------------------
# EWoK (Elements of World Knowledge) - BabyLM 2024 pipeline protocol
#   data: ewok-core/ewok-core-1.0, released only as a password-protected zip (password "ewok" in the
#         TOU of github.com/ewok-core/ewok); the analysis table is ewok-paper/analyses/data.zip ->
#         data/items_in_results.csv (4,382 unique items after dedupe; the official core is 4,374).
#   prompt (lm_eval/tasks/ewok_filtered/_template_yaml): doc_to_text = Context1, choices =
#         [Target1, Target2], target = Target1; each item is also scored SWAPPED (Context2 with
#         choices [Target2, Target1]) as the pipeline's dl_and_filter.py doubles every item.
#   acc = fraction where the correct target has the higher loglikelihood, over both orientations.
# ----------------------------------------------------------------------------
EWOK_CSV = os.path.join(ROOT, "data", "ewok", "ex", "data", "items_in_results.csv")
EWOK_VOCAB = os.path.join(ROOT, "data", "ewok", "vocab.txt")  # babylm evaluation-pipeline-2024/ewok/vocab.txt


def ewok_items():
    import csv
    import io
    txt = open(EWOK_CSV, encoding="utf-8").read().split("\n", 1)[1]  # line 1 is the canary comment
    seen, items = set(), []
    for r in csv.DictReader(io.StringIO(txt)):
        k = (r["Context1"], r["Context2"], r["Target1"], r["Target2"])
        if k in seen:
            continue
        seen.add(k)
        items.append(r)
    return items


def run_ewok(scorer, tok, filter_vocab=False):
    import re
    items = ewok_items()
    if filter_vocab:
        vocab = {w.strip().lower() for w in open(EWOK_VOCAB, encoding="utf-8") if w.strip()}

        def keep(r):
            for k in ("Context1", "Context2", "Target1", "Target2"):
                for w in re.findall(r"\w+|[^\w\s]", r[k].lower()):
                    if w not in vocab:
                        return False
            return True
        items = [r for r in items if keep(r)]
    enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]
    # 4 pairs per item: (C1,T1) vs (C1,T2) and the swap (C2,T2) vs (C2,T1)
    pairs = []
    for r in items:
        c1, c2 = enc(r["Context1"]), enc(r["Context2"])
        t1, t2 = enc(r["Target1"]), enc(r["Target2"])
        pairs += [(c1, t1), (c1, t2), (c2, t2), (c2, t1)]
    lp = scorer.score_pairs(pairs).reshape(len(items), 4)
    ok = np.stack([(lp[:, 0] > lp[:, 1]), (lp[:, 2] > lp[:, 3])], 1).mean(1)  # per-item acc over 2 orientations
    acc = float(ok.mean())
    bydomain = {}
    for d in sorted({r["Domain"] for r in items}):
        m = np.array([r["Domain"] == d for r in items])
        bydomain[d] = {"n": int(m.sum()), "acc": float(ok[m].mean())}
    # bias check: how often does the model prefer Target1 / the first-listed choice when it is wrong
    res = {"n": len(items), "acc": acc, "filtered": filter_vocab,
           "by_domain": bydomain, "domain_macro": float(np.mean([v["acc"] for v in bydomain.values()])),
           "pref_target1_overall": float((lp[:, 0] > lp[:, 1]).mean())}
    print("[ewok%s] n=%d acc %.2f | domain macro %.2f | pick-Target1 rate %.1f%%" % (
        "_filtered" if filter_vocab else "", len(items), acc * 100, res["domain_macro"] * 100,
        res["pref_target1_overall"] * 100), flush=True)
    for d, v in sorted(bydomain.items(), key=lambda kv: kv[1]["acc"]):
        print("    %-24s n=%-4d acc %6.2f" % (d, v["n"], v["acc"] * 100), flush=True)
    return res


# ----------------------------------------------------------------------------
# SuperGLUE dev sets (as used by BabyLM)
# ----------------------------------------------------------------------------
# ----------------------------------------------------------------------------
# Age-of-acquisition (AoA) prediction - the BabyLM-2023 pipeline's AoA task
#   source: git clone of github.com/babylm/evaluation-pipeline-2023 -> lm_eval/tasks/aoa_pred.py
#           + aoa_data/{sent_words.json,word_list.csv}, copied to data/babylm/aoa_data/.
#   Portelance, Duan, Lupyan & Frank (2023): a word's AoA (months, American English children) is
#   regressed on its average surprisal in CHILDES child-directed speech, controlling for lexical
#   category, concreteness and unigram surprisal; LOO cross-validation; metric = MAD in months
#   (lower = the model's surprisal ordering matches the order children acquire words).
#   get_loo_mad_results() below is their sklearn code verbatim; only the surprisal collector is
#   reimplemented because our harness model is not HF-shaped (their lm_eval fork also needs
#   promptsource). 55,892 CHILDES utterances, 591 words, max_length 50 as in their script.
# ----------------------------------------------------------------------------
AOA_SENT = os.path.join(ROOT, "data", "babylm", "aoa_data", "sent_words.json")
AOA_WORDS = os.path.join(ROOT, "data", "babylm", "aoa_data", "word_list.csv")


def get_loo_mad_results(word_surprisals_n, word_list_dict):
    """Verbatim from babylm/evaluation-pipeline-2023 lm_eval/tasks/aoa_pred.py."""
    from sklearn.linear_model import LinearRegression
    from sklearn.preprocessing import OneHotEncoder, StandardScaler, PolynomialFeatures
    from sklearn.model_selection import LeaveOneOut
    data = []
    for w in word_list_dict:
        word = w['word_clean']
        lex_cat = w['lexical_category']
        concreteness = w['concreteness']
        frequency = w['frequency']
        aoa = w['aoa']
        avg_surprisal, count = word_surprisals_n[word]
        if count != 0:
            data.append([word, float(aoa), lex_cat, float(concreteness), avg_surprisal, int(frequency)])
    data = np.array(data)
    total = np.sum(data[:, 5].astype(int))
    unigram = -np.log(data[:, [5]].astype(int) / total)
    surp_model = LinearRegression().fit(unigram, data[:, 4])
    prediction = surp_model.predict(unigram)
    residuals = (data[:, 4].astype(float) - prediction)
    resid_surp = np.expand_dims(residuals, axis=1)
    data = np.concatenate((data[:, 0:4], resid_surp, unigram), axis=1)
    enc = OneHotEncoder(drop=['nouns'], categories=[['nouns', 'function_words', 'predicates']])
    dummy_coded_categorical_vars = enc.fit_transform(data[:, [2]]).toarray()
    scaler = StandardScaler()
    scaled_continuous_vars = scaler.fit_transform(data[:, 3:])
    scaled_data = np.concatenate((dummy_coded_categorical_vars, scaled_continuous_vars), axis=1)
    inter = PolynomialFeatures(interaction_only=True, include_bias=False)
    interactions = inter.fit_transform(scaled_data)
    X = np.concatenate((interactions[:, :5], interactions[:, 6:12]), axis=1)
    y = data[:, 1]
    loo = LeaveOneOut()
    n = loo.get_n_splits(X)
    overall_mad = 0
    noun_n = 0
    noun_mad = 0
    pred_n = 0
    pred_mad = 0
    fctword_n = 0
    fctword_mad = 0
    for i, (train_index, test_index) in enumerate(loo.split(X)):
        model = LinearRegression().fit(X[train_index], y[train_index])
        y_pred = model.predict(X[test_index])
        # NB: their original line is abs(float(y[test_index]) - float(y_pred)); numpy 2.4 refuses
        # float() on a 1-element array, so unwrap with .item() (numerically identical)
        abs_deviation = abs(float(np.asarray(y[test_index]).item()) - float(np.asarray(y_pred).item()))
        overall_mad += abs_deviation
        if bool(X[test_index, 1] == 1):
            pred_mad += abs_deviation
            pred_n += 1
        elif bool(X[test_index, 0] == 1):
            fctword_mad += abs_deviation
            fctword_n += 1
        else:
            noun_mad += abs_deviation
            noun_n += 1
    overall_mad = overall_mad / n
    noun_mad = noun_mad / noun_n
    pred_mad = pred_mad / pred_n
    fctword_mad = fctword_mad / fctword_n
    return {'overall_mad': overall_mad, 'n': n, 'noun_mad': noun_mad, 'n_noun': noun_n,
            'predicate_mad': pred_mad, 'n_predicate': pred_n,
            'functionword_mad': fctword_mad, 'n_functionword': fctword_n}


def run_aoa(scorer, tok, bs=32, max_length=50, add_bos=False):
    import csv as _csv
    if tok.pad_token_id is None:  # gpt2 / SmolLM2 tokenizers ship without a pad token
        tok.pad_token = tok.eos_token
    sents_data = json.load(open(AOA_SENT, encoding="utf-8"))
    rows = list(_csv.DictReader(open(AOA_WORDS, newline="", encoding="utf-8"), delimiter=",", quotechar="|"))
    # word -> candidate tokenizations (word-initial and space-prefixed, as their script does)
    wm = {}
    for r in rows:
        w = r["word_clean"]
        a = tok(w, add_special_tokens=False)["input_ids"]
        b = tok(" " + w, add_special_tokens=False)["input_ids"]
        wm[w] = [a] if a == b else [a, b]
    acc = {w: [0.0, 0] for w in wm}
    sents = [it["sent"] for it in sents_data]
    wlists = ["-".join(it["words"]) for it in sents_data]
    for i0 in range(0, len(sents), bs):
        batch_s, batch_w = sents[i0:i0 + bs], wlists[i0:i0 + bs]
        enc = tok(batch_s, padding=True, truncation=True, max_length=max_length,
                  return_tensors="pt", add_special_tokens=False)
        ids = enc["input_ids"]
        if add_bos:
            ids = torch.cat([torch.full((ids.shape[0], 1), scorer.bos, dtype=ids.dtype), ids], 1)
        ids = ids.to(scorer.device)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            logits = scorer.logits(ids)
        lp = torch.log_softmax(logits.float(), -1)
        S = torch.full(ids.shape, float("nan"), dtype=torch.float32)
        S[:, 1:] = -lp[:, :-1].gather(-1, ids[:, 1:].unsqueeze(-1)).squeeze(-1)
        S, L = S.cpu().numpy(), ids.cpu().numpy()
        for w in sorted({w for wl in batch_w for w in wl.split("-")}):
            for cand in wm[w]:
                n = len(cand)
                if n == 1:
                    m = (L == cand[0])
                    m[:, 0] = False
                    c = int(m.sum())
                    if c:
                        acc[w][0] += float(np.nansum(S[m])); acc[w][1] += c
                else:
                    for b in range(L.shape[0]):
                        row = L[b]
                        for j in range(1, row.shape[0] - n + 1):
                            if np.array_equal(row[j:j + n], cand):
                                v = S[b, j:j + n]
                                if not np.isnan(v).any():
                                    acc[w][0] += float(v.sum()); acc[w][1] += 1
    words_n = {w: [acc[w][0] / acc[w][1] if acc[w][1] else 0.0, acc[w][1]] for w in acc}
    res = get_loo_mad_results(words_n, rows)
    res["n_words_scored"] = int(sum(1 for w in words_n if words_n[w][1]))
    res["n_utterances"] = len(sents)
    res["add_bos"] = add_bos
    print("[aoa] MAD months overall %.2f | nouns %.2f (n=%d) | predicates %.2f (n=%d) | "
          "function words %.2f (n=%d) | words scored %d/%d, %d CHILDES utterances, bos=%s" % (
              res["overall_mad"], res["noun_mad"], res["n_noun"], res["predicate_mad"],
              res["n_predicate"], res["functionword_mad"], res["n_functionword"],
              res["n_words_scored"], len(wm), len(sents), add_bos), flush=True)
    res["word_surprisals_n"] = {w: words_n[w] for w in words_n}
    return res


def run_superglue(scorer, tok):
    out = {}
    # BoolQ: passage + question, yes/no
    rows = _pq("aps/super_glue", "boolq/validation-00000-of-00001.parquet")
    ctx = [tok(f"{r['passage']}\nQuestion: {r['question']}?\nAnswer:", add_special_tokens=False)["input_ids"] for r in rows]
    ch = [tok(" no", add_special_tokens=False)["input_ids"], tok(" yes", add_special_tokens=False)["input_ids"]]
    lp = scorer.score_pairs([(c, ch[0]) for c in ctx] + [(c, ch[1]) for c in ctx])
    n = len(rows)
    pred = (lp[n:] > lp[:n]).astype(int)
    out["boolq"] = {"n": n, "acc": float((pred == np.array([int(r["label"]) for r in rows])).mean())}
    # RTE: entailment / not
    rows = _pq("aps/super_glue", "rte/validation-00000-of-00001.parquet")
    ctx = [tok(f"{r['premise']}\nQuestion: {r['hypothesis']} True or False?\nAnswer:", add_special_tokens=False)["input_ids"] for r in rows]
    ch = [tok(" True", add_special_tokens=False)["input_ids"], tok(" False", add_special_tokens=False)["input_ids"]]
    lp = scorer.score_pairs([(c, ch[0]) for c in ctx] + [(c, ch[1]) for c in ctx])
    n = len(rows)
    pred = (lp[n:] > lp[:n]).astype(int)
    out["rte"] = {"n": n, "acc": float((pred == np.array([int(r["label"]) for r in rows])).mean())}
    # CB: entailment / contradiction / neutral
    rows = _pq("aps/super_glue", "cb/validation-00000-of-00001.parquet")
    ctx = [tok(f"{r['premise']}\nQuestion: {r['hypothesis']} True, False, or Neither?\nAnswer:", add_special_tokens=False)["input_ids"] for r in rows]
    ch = [tok(" True", add_special_tokens=False)["input_ids"], tok(" False", add_special_tokens=False)["input_ids"],
          tok(" Neither", add_special_tokens=False)["input_ids"]]
    lp = scorer.score_pairs([(c, x) for c in ctx for x in ch])
    n = len(rows)
    lp = lp.reshape(n, 3)
    out["cb"] = {"n": n, "acc": float((lp.argmax(1) == np.array([int(r["label"]) for r in rows])).mean()),
                 "chance": 1 / 3}
    # WiC: is the word used in the same sense in both sentences
    rows = _pq("aps/super_glue", "wic/validation-00000-of-00001.parquet")
    ctx = [tok(f"{r['sentence1']}\n{r['sentence2']}\nQuestion: Is the word \"{r['word']}\" used in the same way in both sentences?\nAnswer:",
               add_special_tokens=False)["input_ids"] for r in rows]
    ch = [tok(" no", add_special_tokens=False)["input_ids"], tok(" yes", add_special_tokens=False)["input_ids"]]
    lp = scorer.score_pairs([(c, ch[0]) for c in ctx] + [(c, ch[1]) for c in ctx])
    n = len(rows)
    pred = (lp[n:] > lp[:n]).astype(int)
    out["wic"] = {"n": n, "acc": float((pred == np.array([int(r["label"]) for r in rows])).mean()),
                  "acc_flipped": float(((1 - pred) == np.array([int(r["label"]) for r in rows])).mean())}
    # COPA: cause/effect, choose between two options
    rows = _pq("aps/super_glue", "copa/validation-00000-of-00001.parquet")
    ctx = [tok(f"{r['premise']} {r['question']}:", add_special_tokens=False)["input_ids"] for r in rows]
    c1 = [tok(" " + r["choice1"], add_special_tokens=False)["input_ids"] for r in rows]
    c2 = [tok(" " + r["choice2"], add_special_tokens=False)["input_ids"] for r in rows]
    lp = scorer.score_pairs([(c, x) for c, x in zip(ctx, c1)] + [(c, x) for c, x in zip(ctx, c2)])
    n = len(rows)
    pred = (lp[n:] > lp[:n]).astype(int)
    out["copa"] = {"n": n, "acc": float((pred == np.array([int(r["label"]) for r in rows])).mean())}
    return out


# ----------------------------------------------------------------------------
# multi-domain BPB
# ----------------------------------------------------------------------------
def domain_texts(per_domain_bytes=4_000_000):
    texts = {}
    # web: our own val text (FineFineWeb, the training distribution)
    t = open(os.path.join(ROOT, "data", "val_text.txt"), encoding="utf-8").read()
    texts["web (our val, FineFineWeb)"] = t[:per_domain_bytes]
    # wiki: WikiText-103 raw test
    rows = _pq("Salesforce/wikitext", "wikitext-103-raw-v1/test-00000-of-00001.parquet")
    buf, n = [], 0
    for r in rows:
        r = r["text"]
        if not r.strip():
            continue
        buf.append(r)
        n += len(r.encode())
        if n >= per_domain_bytes:
            break
    texts["wiki (WikiText-103 raw test)"] = "".join(buf)[:per_domain_bytes]
    # books: PG-19 test
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    p = hf_hub_download("emozilla/pg19-test", "data/test-00000-of-00001-29a571947c0b5ccc.parquet",
                        repo_type="dataset", cache_dir=CACHE)
    rows = pq.read_table(p).to_pylist()
    buf, n = [], 0
    for r in rows:
        r = r.get("text") or ""
        buf.append(r)
        n += len(r.encode())
        if n >= int(per_domain_bytes * 1.5):  # take the MIDDLE of a book, not its front matter
            break
    joined = "".join(buf)
    off = per_domain_bytes // 2
    texts["books (PG-19 test)"] = joined[off:off + per_domain_bytes]
    # code: CodeSearchNet python (pep8), open parquet (the-stack-smol is a gated repo)
    rows = _pq("kejian/codesearchnet-python-pep8-v1", "data/test-00000-of-00001.parquet")
    buf, n = [], 0
    for r in rows:
        c = (r.get("text") or "") + "\n\n"
        buf.append(c)
        n += len(c.encode())
        if n >= per_domain_bytes:
            break
    texts["code (CodeSearchNet python)"] = "".join(buf)[:per_domain_bytes]
    return texts


@torch.no_grad()
def bpb_profile(scorer, per_domain_bytes=4_000_000):
    out = {}
    for name, text in domain_texts(per_domain_bytes).items():
        text = text[:per_domain_bytes]
        nbytes = len(text.encode("utf-8"))
        ids = scorer.tok(text, add_special_tokens=False)["input_ids"]
        T = scorer.T
        n = (len(ids) // T) * T
        bwb = min(scorer.bs, 8)  # logits are [b, 1024, 49159] fp32: bs 32 OOMs on 16 GB
        tot, ntok = 0.0, 0
        for b0 in range(0, n, T * bwb):
            win = [ids[i:i + T] for i in range(b0, min(b0 + T * bwb, n), T)]
            x = torch.tensor([[scorer.bos] + w[:-1] for w in win], dtype=torch.long, device=scorer.device)
            y = torch.tensor([w for w in win], dtype=torch.long, device=scorer.device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = scorer.logits(x)
            l = torch.nn.functional.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), y.reshape(-1)).item()
            tot += l * y.numel()
            ntok += y.numel()
        nats = tot / ntok
        # bytes covered by the scored tokens: scale by the fraction of text tokenized and scored
        frac = n / len(ids)
        scored_bytes = nbytes * frac
        out[name] = {"bytes": nbytes, "tokens": ntok, "bytes_per_token": scored_bytes / ntok,
                     "nats": nats, "ppl": math.exp(nats), "bpb": nats / math.log(2) / (scored_bytes / ntok)}
        print("  %-32s nats %.4f  ppl %6.2f  bpb %.4f  (%.3f B/tok)" % (
            name, nats, out[name]["ppl"], out[name]["bpb"], out[name]["bytes_per_token"]), flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None, help="harness checkpoint (omit when --hf is given)")
    ap.add_argument("--hf", default=None, help="score an external HF model instead (its own tokenizer/BOS, T<=1024, no val gate)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tasks", default="blimp,storycloze,superglue")
    ap.add_argument("--domains", action="store_true")
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    os.chdir(ROOT)
    if not args.ckpt and not args.hf:
        ap.error("need --ckpt or --hf")
    scorer = B.Scorer(args.ckpt, args.device, args.bs, hf=args.hf)
    gate = scorer.val_gate(0.15)
    tok = scorer.tok
    names = [n.strip() for n in args.tasks.split(",") if n.strip()]  # --tasks "" = domains only
    res = {}
    for t in names:
        t0 = time.time()
        if t == "blimp":
            r = run_blimp(scorer, tok)
            print("[blimp] %d subtasks, %d pairs: macro %.2f  micro %.2f  (min %.2f, max %.2f)  %s  (%.0fs)" % (
                r["n_subtasks"], r["n_pairs"], r["macro_acc"] * 100, r["micro_acc"] * 100,
                r["min_acc"] * 100, r["max_acc"] * 100, r["by_field"], time.time() - t0), flush=True)
            print("         worst5:", r["worst5"], "\n         best5 :", r["best5"], flush=True)
        elif t == "storycloze":
            r = run_storycloze(scorer, tok)
            print("[storycloze] n=%d acc %.2f (len-norm %.2f)  (%.0fs)" % (r["n"], r["acc"] * 100, r["acc_len_norm"] * 100, time.time() - t0), flush=True)
        elif t == "ewok":
            r = run_ewok(scorer, tok, filter_vocab=False)
        elif t == "ewok_filtered":
            r = run_ewok(scorer, tok, filter_vocab=True)
        elif t == "aoa":
            r = run_aoa(scorer, tok, add_bos=False)
        elif t == "aoa_bos":
            r = run_aoa(scorer, tok, add_bos=True)
        elif t == "babylm":
            r = run_babylm_filtered(scorer, tok)
        elif t == "superglue":
            r = run_superglue(scorer, tok)
            for k, v in r.items():
                print("[superglue/%s] n=%d acc %.2f%s  (%.0fs)" % (k, v["n"], v["acc"] * 100,
                      ("  (flipped %.2f)" % (v["acc_flipped"] * 100)) if "acc_flipped" in v else "", time.time() - t0), flush=True)
        else:
            raise ValueError(t)
        res[t] = r
        json.dump({"ckpt": args.ckpt or args.hf, "hf": args.hf, "gate_val_nats": gate, "results": res}, open(args.out, "w"), indent=1)
    if args.domains:
        res["bpb_by_domain"] = bpb_profile(scorer)
        json.dump({"ckpt": args.ckpt or args.hf, "hf": args.hf, "gate_val_nats": gate, "results": res}, open(args.out, "w"), indent=1)
    print("WROTE", args.out, flush=True)


if __name__ == "__main__":
    main()
