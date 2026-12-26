# Findings

Every number here is reproducible from `results/*.json` with the scripts in `scripts/`.
Evaluated on the final checkpoint only unless a token count is given.

## 1. The BOS bug that made every external eval look broken

The trainer (`harness/train.py`) loads the tokenizer from `data/tokenizer` (a copy of
SmolLM2-135M with 7 special tokens appended, vocab 49,159) and prefixes every sequence with
`tok.bos_token_id` = **49152** (`<|bos|>`). The data preparation script tokenized with the
plain HF tokenizer, whose BOS is 0 (`<|endoftext|>`), and recorded `meta.json["bos"] = 0`.

Consequence: the model only ever saw 49152 at position 0. Prefixing 0 instead produces a
corrupted context for all 1023 predictions and costs about +2.9 nats. The same weights score
**5.9 to 6.1 nats / ppl ~400** with BOS 0 versus **3.17 nats / ppl 23.7** with BOS 49152.

Bisection that ruled out everything else: identical weight dicts (same keys/shapes), clean
`load_state_dict`, fp32 vs bf16, SDPA backends, fused vs `F.cross_entropy`, torch.compile vs
eager, a real `--resume` run (3.160 nats), and finally a diff of the trainer's captured val
batch against ours, which showed the first token.

Rules that follow: `scripts/eval_ppl.py` and `scripts/bench.py` read the BOS from
`data/tokenizer`, and `bench.py` refuses to score an external checkpoint unless 128 val
windows land within 0.15 nats of the recorded val loss.

## 2. Held-out perplexity / BPB

Full val set: 7,820 windows of 1023 scored tokens = 8.00M tokens. Bytes per token 4.678 from
`data/val_bytes.json` (37.43 MB of val text).

| tokens | 0.2B | 0.5B | 1B | 1.5B | 2B | 3B | 4B | 4.6B |
|---|---|---|---|---|---|---|---|---|
| nats | 3.9037 | 3.6987 | 3.6075 | 3.5410 | 3.4849 | 3.3433 | 3.2004 | 3.1663 |
| ppl | 49.58 | 40.40 | 36.87 | 34.50 | 32.62 | 28.31 | 24.54 | 23.72 |
| BPB | 1.2038 | 1.1406 | 1.1125 | 1.0920 | 1.0747 | 1.0310 | 0.9869 | 0.9764 |

Every point is within 0.01 nats of the trainer's own logged eval.

## 3. Benchmark suite and head-to-head

Metric is sum of loglikelihoods over the choice strings, argmax; `acc_norm` is
length-normalised. Model = final checkpoint. Full sets (not subsets) except where noted.

| task | n | shot | acc | acc_norm |
|---|---|---|---|---|
| MMLU | 14,042 | 5 | 25.12 | 25.12 |
| HellaSwag | 10,042 | 10 | 29.75 | 33.31 |
| ARC-easy | 2,376 | 0 | 46.84 | 41.62 |
| ARC-challenge | 1,172 | 0 | 20.31 | 23.89 |
| PIQA | 1,838 | 0 | 65.40 | 64.64 |
| BoolQ | 3,270 | 0 | 53.27 | 61.65 |
| WinoGrande | 1,267 | 0 | 51.38 | 49.57 |
| LAMBADA | 5,153 | 0 | 25.13 (word ppl 24.5) | |

Same script, same prompts, other models (own tokenizer, own BOS, context capped at 1024):

| model | MMLU | HellaSwag norm | ARC-e | ARC-c | PIQA | BoolQ | Wino | LAMBADA |
|---|---|---|---|---|---|---|---|---|
| ours 231M / 4.6B tok | 25.12 | 33.31 | 41.62 | 23.89 | 64.64 | 61.65 | 51.38 | 25.13 |
| gpt2-124M / ~40B | 26.22 | 31.0 | 40.1 | 22.5 | 62.2 | 53.7 | 50.4 | 32.3 |
| SmolLM2-135M / 2T | 25.82 | 44.1 | 57.5 | 29.1 | 68.9 | 60.6 | 53.1 | 43.8 |
| LFM2.5-350M-Base / 28T | 44.78 | 47.1 | 68.7 | 40.9 | 67.2 | 56.5 | 55.5 | 35.9 |

Read: at 4.6B tokens we are in the gpt2-124M class. MMLU, ARC-challenge and WinoGrande sit
at their chance floors at this size, so those three carry no signal.

Tokenizer-independent BPB on the same 37.4 MB of held-out text (each model tokenizes with
its own tokenizer, non-overlapping 1024-token BOS-prefixed windows):

| model | BPB | tokens | bytes/token |
|---|---|---|---|
| ours | 0.9889 | 7.99M | 4.686 |
| SmolLM2-135M | 0.9750 | | |
| gpt2-124M | 1.0782 | | |
| LFM2.5-350M-Base | 0.9669 | | |

## 4. What more tokens buy at fixed size (our own checkpoints)

| tokens | BPB | LAMBADA | HellaSwag norm | ARC-e norm | PIQA norm |
|---|---|---|---|---|---|
| 0.2B | 1.2038 | 9.9 | 35.6 | 34.2 | 57.9 |
| 1.0B | 1.1125 | 16.5 | 34.9 | 38.1 | 59.2 |
| 2.03B | 1.0747 | 17.6 | 37.4 | 38.5 | 60.9 |
| 4.05B | 0.9869 | 25.8 | 40.8 | 41.7 | 65.5 |
| 4.60B | 0.9764 | 24.0 | 40.0 | 41.6 | 64.6 |

23x tokens: BPB -0.227, LAMBADA +14.1, HellaSwag +4.4, ARC-e +7.4, PIQA +6.7. The last
0.55B is flat within noise (n=2500, +-0.9 pt) for capability while in-domain loss is still
moving. Cross-model at ~135M: 740x more data (2T tokens) buys 0.014 BPB.

## 5. Capacity, not data, is what EWoK measures

EWoK 1.0 (BabyLM-2024 protocol: Context1 with choices [Target1, Target2], each item also
scored swapped so the first-choice bias cancels, 0-shot, 4,382 unique items).

| model | params | tokens | EWoK |
|---|---|---|---|
| ours | 231M | 4.6B | 53.08 |
| gpt2 | 124M | 40B | 54.11 |
| gpt2-medium | 355M | 40B | 57.78 |
| gpt2-large | 774M | 40B | 58.50 |
| SmolLM2-135M | 135M | 2T | 57.53 |
| SmolLM2-360M | 360M | 2T | 61.13 |
| SmolLM2-1.7B | 1.7B | 2T | 66.54 |
| LFM2.5-350M-Base | 350M | 28T | 56.55 |
| Llama-3-8B (paper) | 8B | 15T | 74.6 |
| Llama-3-70B (paper) | 70B | 15T | 77.5 |
| **human** (paper's own ratings) | | | **93.96** |

The human number is computed from the ratings shipped inside the EWoK release
(`data/outputs_human_20240510/results_by_domain/`, response means for all four
context/target cells): 93.96 both-orientation accuracy, matching the paper's reported 0.951.
Per domain (human / ours): social-interactions 98.6/60.6, social-relations 98.4/51.0,
social-properties 98.1/55.7, quantitative 96.8/55.1, agent-properties 96.5/51.7,
spatial-relations 95.3/51.6, material-properties 92.7/52.0, material-dynamics 92.1/55.8,
physical-interactions 91.9/51.8, physical-dynamics 87.3/62.0, physical-relations 82.2/51.2.

Notes:
- ~8 points per decade of parameters at fixed data (gpt2 family 8.0, SmolLM2 family 8.2);
  6,000x more data buys +3.5 and then saturates (28T scores below 2T at similar size).
- Every model names Target1 64-68% of the time, so a single-orientation protocol would
  report ~64% for all four and measure position bias, not knowledge.
- EWoK has no child/age norms; the human sample is adults only.
- Canary check: the EWoK canary UUID appears 0 times in the two val files.

## 6. BabyLM-style probes (final checkpoint)

| probe | n | ours |
|---|---|---|
| BLiMP, all 67 subtasks (macro) | 67,000 pairs | 79.67 (morphology 91.7, syntax 75.2, semantics 75.9) |
| BLiMP filtered (12 files) | 57,812 pairs | 82.40 |
| BLiMP supplement (5 files) | 5,468 pairs | 66.25 |
| StoryCloze 2016 | 1,000 | 58.3 (len-norm 62.6) |
| SuperGLUE dev (COPA/RTE/WiC/BoolQ/CB) | | 62.0 / 53.8 / 53.3 / 53.1 / 42.9 |
| EWoK (all / vocab-filtered) | 4,382 / 3,852 | 53.08 / 53.05 |

Multi-domain BPB (same text, ~4 MB each): web (FineFineWeb) 0.9803, wiki (WikiText-103)
1.2123, books (PG-19) 1.4708, code (CodeSearchNet python) 2.0181.

Rulers for the same probes (same script/prompts, own tokenizer):

| model | BLiMP | BLiMP-filt | supplement | EWoK | StoryCloze |
|---|---|---|---|---|---|
| ours 231M | 79.67 | 82.40 | 66.25 | 53.08 | 58.3 |
| gpt2 124M | 82.37 | 84.64 | 66.59 | 54.11 | 57.5 |
| SmolLM2-135M | 80.26 | 82.35 | 71.33 | 57.53 | 62.3 |
| LFM2.5-350M-Base | 79.44 | 81.80 | 59.03 | 56.55 | 61.7 |

BLiMP is flat with parameters from 124M to 1.7B (80-83 at every size): syntax was the
data-cheap part and is saturated. The gap to SmolLM2 is in semantics/world knowledge
(supplement +5.1, EWoK +4.5, StoryCloze +4.0).

## 7. Age of acquisition (BabyLM-2023 pipeline)

Ported from `babylm/evaluation-pipeline-2023` (`lm_eval/tasks/aoa_pred.py` and
`aoa_data/`), 55,892 CHILDES child-directed utterances, 591 CDI words with child AoA in
months, `max_length 50`, per-word average subword surprisal, then the pipeline's
leave-one-out regression of AoA on lexical-category dummies, concreteness, unigram
surprisal, model-surprisal residual and interactions; metric = MAD in months.

| model | MAD | nouns | predicates | function words |
|---|---|---|---|---|
| ours | 2.041 | 1.970 | 1.886 | 2.522 |
| gpt2-124M | 2.042 | 1.967 | 1.855 | 2.588 |
| SmolLM2-135M | 2.029 | 1.956 | 1.846 | 2.561 |
| LFM2.5-350M | 2.035 | 1.971 | 1.856 | 2.531 |
| SmolLM2-1.7B | 2.042 | 1.967 | 1.860 | 2.580 |
| covariates only | 2.056 | 1.996 | 1.831 | 2.613 |
| predict the mean | 2.83 | | | |

Sanity check: corr(model surprisal, log adult frequency) = -0.46. But the model surprisal
moves MAD by 0.015 months (0.7%) and no model in the 124M-1.7B range separates. The residual
surprisal-AoA correlation for predicates and function words is negative in every model,
where Portelance et al. (2023) report positive. So this metric cannot support an "age" claim
for the model and the covariates are doing all the work.

## 8. Scaling questions

Data axis at fixed size: knee around 1-2T tokens (~10^4 tokens/param) for a ~135M model.
0.67B -> 4.6B tokens (our run) -> 40B (gpt2) -> 2T (SmolLM2) -> 28T (LFM2): BPB 0.9889 ->
0.9750 -> 0.9669 for the last three, EWoK 53.1 -> 57.5 -> 56.6.

Compute: our run is 6.37e18 FLOPs (47.3 GPU-h at 9.73e7 tokens/GPU-h). 2T tokens at 135M is
254x that, 28T at 350M is 9,235x, and 2T tokens needs 378x more unique data than our corpus
(5.29B tokens = 0.87 epoch).

Literature anchors used when reasoning about over-training: Hoffmann et al. 2022 (20:1 is
compute-optimal at every size), Sardana et al. 2024 (with inference cost the optimum shifts
to smaller and longer; validated out to 10,000 tokens/param), Gadre et al. 2024 (overtrained
regime still follows power laws, validated at 32x over-training), Muennighoff et al. 2023
(up to 4 epochs of repeated data is free, beyond that the value of compute decays to zero).

## 9. Sources of the external data

- Benchmarks: `EleutherAI/lambada_openai`, `Rowan/hellaswag`, `allenai/ai2_arc`,
  `baber/piqa` (validation split; the test split is unlabelled upstream), `google/boolq`,
  `allenai/winogrande`, `cais/mmlu`; SuperGLUE dev from `aps/super_glue`; BLiMP from
  `nyu-mll/blimp`; StoryCloze from `gimmaru/story_cloze-2016`.
- Multi-domain BPB: our own FineFineWeb val text, `Salesforce/wikitext`
  (wikitext-103-raw-v1), `emozilla/pg19-test`, `kejian/codesearchnet-python-pep8-v1`.
  All fetched with `huggingface_hub` into `data/bench_cache/` (not committed).
- BabyLM 2023: `filter_data.zip` (filtered BLiMP and supplement), `aoa_data/` (CHILDES +
  CDI words), from `github.com/babylm/evaluation-pipeline-2023` at commit 17b3806.
- EWoK: `ewok-paper/analyses/data.zip` (the TOU-password archive; the HF repo is gated),
  plus `ewok/vocab.txt` from `babylm/evaluation-pipeline-2024` for the filtered variant.
