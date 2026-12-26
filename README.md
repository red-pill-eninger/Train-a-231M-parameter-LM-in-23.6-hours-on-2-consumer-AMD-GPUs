# Train a 231M-parameter LM in 23.6 hours on 2 consumer AMD GPUs

Custom PyTorch + Triton trainer, DDP across both cards, **42% MFU** on a 98.94 TFLOPs
measured bf16 GEMM peak, 4.6B tokens, 23.64 h wall clock, 5.66 GB VRAM per card. No
vendor training framework, no HF Trainer, no DeepSpeed, no `datasets`, no `lm_eval`:
torch, numpy, Triton (bundled with torch), transformers for the tokenizer only.

This repository is the whole thing: the trainer, the Triton kernels, the Muon optimizer, the
DDP plumbing, the tokenizer build, the data pipeline, the throughput probe that picked the
architecture, and every evaluation number behind the results.

| | |
|---|---|
| **Model on Hugging Face** | [red-pill-eninger/Loki-231M](https://huggingface.co/red-pill-eninger/Loki-231M) (461 MB, bf16, MIT) |
| model | 230,727,680 params, decoder-only, 16 layers, d_model 1024, 16 heads / 4 KV (GQA), head_dim 64, SwiGLU 2816, RoPE, RMSNorm, tied embeddings, ctx 1024, vocab 49,159 |
| run | 4,600,102,912 tokens (20:1, Chinchilla-optimal for the compute), 85,118 s wall (23.64 h), **47.3 GPU-h** on 2x Radeon RX 9070 XT 16 GB (ROCm, gfx1201) |
| speed | **55,922 tok/s wall**, **41.96% MFU steady** (40.55% wall), 5.66 GB peak VRAM per rank, 184 evals, 0 nan / 0 NCCL error / 0 traceback |
| optimiser | Muon (lr 0.02, momentum 0.95) on matrix params + fused AdamW on the rest, cosine to 10%, warmup 100 steps, global batch 131,072 tokens, grad clip 1.0 |
| final val | **3.1663 nats / ppl 23.72 / BPB 0.9764** on 8.00M held-out tokens |

## The whole run in one table

| Stage | What happened | Read more |
|---|---|---|
| 1. Tokenizer | SmolLM2-135M byte-level BPE plus 7 special tokens, 49,159 tokens. BOS is 49152, and the trainer puts it at position 0 of every sequence. | `scripts/build_tokenizer.py` |
| 2. Data | FineFineWeb-sample, 3,235 JSONL files shuffled with a fixed seed, 2 held out for validation, packed into 46 shards of 100M uint32 tokens. 4.6B tokens = 0.87 epoch, so nothing was seen twice. | `scripts/prepare_data.py`, [FINDINGS](docs/FINDINGS.md) |
| 3. Architecture search | 12 candidates (width, depth, FFN width, KV heads, context). A 1-2 min throughput probe scored every candidate's MFU, tokens/s and VRAM first, then 2 GPU-h runs ranked them by wall-clock to a fixed loss. 16.77 GPU-h. | `scripts/probe_throughput.py`, `scripts/orchestrate.py`, `results/ablation.md` |
| 4. Trainer | Custom PyTorch + 3 Triton kernels (bf16 RMSNorm, chunked fused cross-entropy, fused AdamW with fp32 moments), Muon, per-block activation checkpointing, `torch.compile`, DDP with `no_sync`. | `harness/` |
| 5. The run | d1024_L16 + Muon, 231M parameters, 4.6B tokens, 2x RX 9070 XT, 23.64 h, 41.96% MFU, 55,922 tokens/s, 5.66 GB per card. | `configs/run_4p6B_ddp2_resolved.json` |
| 6. Evaluation | Held-out PPL/BPB, an 8-task loglikelihood suite, tokenizer-independent BPB, the BabyLM probes (BLiMP, StoryCloze, SuperGLUE, EWoK, age of acquisition), each with published models scored by the same script. | `scripts/bench.py`, `scripts/eval_babylm.py`, [FINDINGS](docs/FINDINGS.md) |
| 7. Release | Hugging Face export to stock `LlamaForCausalLM` with a verified weight conversion, model card, and the analysis in this repo. | `scripts/export_hf.py` |

## Watch it learn

Validation loss on held-out text (blue, every 25M tokens) over the training loss (faint, every 25
steps), with the MFU below it:

![Loss falls from 5.1 to 3.17 nats over 4.6B tokens, and flattens in the last 0.55B; MFU holds at 42%](docs/images/loss_curve.svg)

The fast part is the first 50M tokens (16 minutes, 5.13 -> 4.83 nats). The last 0.55B tokens buy
0.01 nats. The dips in the MFU panel are the 184 validation runs, 19 s each. The numbers behind the
chart are in [`docs/data/`](docs/data): every validation measurement and the training loss every
25 steps. The same chart as PNG is in `docs/images/loss_curve.png`.

## The stack: what is ours

Nothing here is a wrapper around a training framework. The pieces that had to be written
because they did not exist for this box:

| component | file | why it exists |
|---|---|---|
| `TransformerLM` | `harness/model.py` | GQA/SwiGLU/RoPE, tied embeddings, per-block activation checkpointing, SDPA pinned to `EFFICIENT_ATTENTION` (MATH is **25x slower** on this stack, FLASH **4x slower** than EFFICIENT) |
| `rms_norm_bf16` | `harness/triton_kernels.py` | bf16 in/out with fp32 accumulation, so the backward pass does not keep an fp32 copy of the hidden state |
| `fused_cross_entropy` | `harness/triton_kernels.py` | chunked lm_head GEMM + CE: only a slice of the `[N, 49159]` logits is fp32 at a time, otherwise the largest activation in the model |
| `FusedAdamW` | `harness/triton_kernels.py` | bf16 params/grads, **fp32 moments**, fp32 update math, 12 B/param instead of 16 (torch's AdamW keeps moments in the param dtype) |
| Muon | `harness/optim.py` | Newton-Schulz orthogonalised update for the matrix params, torch AdamW for the rest; 23.2 vs 28.6 min to the same loss at fixed architecture, for a 3.5% step cost |
| DDP | `harness/train.py` | `torchrun --nproc_per_node 2`, `no_sync()` on non-final micro-steps, per-rank batch split so the global batch stays 131,072, resume with full optimiser state |
| throughput probe | `scripts/probe_throughput.py` | 1-2 min per candidate: warmup, compile, 25 timed steps, steady tok/s + MFU + peak VRAM, so the whole architecture space can be ranked before spending GPU-hours |
| sweep runner | `scripts/orchestrate.py` | one candidate per GPU, 2 GPU-h cap each, kill rule against a dense baseline, budget ledger, disk gate |
| eval suite | `scripts/bench.py`, `scripts/eval_babylm.py`, `scripts/eval_compare.py`, `scripts/eval_ppl.py` | 8-task loglikelihood suite, BabyLM probes (BLiMP, StoryCloze, SuperGLUE, EWoK, AoA), tokenizer-independent BPB, val PPL/BPB. No `lm_eval`, no `datasets`: parquet/jsonl straight off the hub with pyarrow |

## Where the MFU comes from

MFU is defined against a **measured** peak, not a datasheet: `peak_bf16_flops()` runs an
8192-cubed bf16 GEMM loop on the card and caches the number (98.94 TFLOPs here). Then

```
MFU = 6 * N_gemm * tok/s / (world * peak)        55,922 * 1.4848e9 / (2 * 98.94e12) = 41.96%
```

The speed is shape alignment, not a smarter model. Every GEMM in the step is a whole number
of tensor-core tiles (bf16 MFMA atoms are 16x16x16, kernels pick 128x128/128x64 output tiles):

| choice | effect |
|---|---|
| `ffn_width 2816` = 11 x 256 | the FFN is 56% of the FLOPs; the config enforces a 256-multiple (`ffn_width_multiple_of`). 8/3 x 1024 = 2731 rounds up to 2816 (+3.1% params) and the model class is unchanged. Not a power of two: you align to the tile, not to binary |
| `head_dim 64`, 16 heads | native width of the mem-efficient attention kernel (wants a multiple of 16, <= 128); QK^T is a 64-deep K loop. Same head_dim as GPT-2 |
| `n_kv_heads 4` | KV projection is 1024x256 = 2 tiles of 128, and 4x less KV traffic in a bandwidth-bound kernel. (kv2 vs kv4 measured 42.5 vs 42.7% MFU, so GQA is memory, not speed) |
| `micro 8 x ctx 1024` | M = 8192 in every GEMM = 64 tiles of 128, no partial tile, and the biggest micro-batch that fits in 16 GB |
| `global batch 131072` | 2 GPUs x 8 seqs x 8 accum x 1024. Identical shape every step, so `torch.compile(dynamic=False)` specialises once; a 2.3 s step makes launch overhead irrelevant; one all-reduce per 8 micro-steps |
| `ctx 1024` | keeps QK^T/AV at 7% of the FLOPs; ctx 2048 dropped the same model from 44.7% to 36.9% MFU and 4.9 to 12.8 GB |

Measured across the candidate space (single card, probe): dense FFN 6144 hits **55.8%**, the
winner's SwiGLU 2816 hits 44.7%, SwiGLU 2560 38.0%, SwiGLU 5632 31.9% (needs micro 4), same
model at ctx 2048 36.9%. MFU tracks GEMM size, tile alignment and the memory headroom that
lets you keep the micro-batch big. It does not track parameter count: d1024_L16 (231M) gets a
higher MFU than d1536_L24 (680M).

Two honesty notes. (1) MFU counts *useful* FLOPs only; per-block activation checkpointing
recomputes one extra forward, so the hardware executes 8N where we count 6N, i.e. the kernels
really run at about **56%** of measured peak. (2) The 256-multiple FFN width was a hard
constraint from the start, so alignment is a mechanism argument plus the size trend above,
not an isolated A/B.

### DDP: what it took to get 1.77x

| step | result |
|---|---|
| `init_process_group("rccl")` | AssertionError on ROCm; the ROCm ProcessGroup registers as `"nccl"`. The DDP path had never run on this box |
| naive DDP (accumulation all-reduced after every micro-step: 8 x 880 MB fp32 = 7 GB/step) | 1.28x on 2 GPUs (34.6K vs 27.1K tok/s) |
| `no_sync()` on the non-final micro-steps | **1.62-1.77x** (42.1K steady; matched step row 42.7K vs 24.2K). Residual tax 0.59 s/step: the single remaining 880 MB all-reduce |
| bucket size 512 MB vs 64 MB | no throughput difference (34.7K vs 34.6K), only VRAM 5.66 to 4.80 GB. Bucket size is not a lever; the number of all-reduces is |
| grad correctness | `scripts/check_ddp_grads.py` (2-rank gloo vs single-process reference): 3.7e-9 max diff on the accum step, 0.0 after `zero_grad` |
| recipe fidelity | loss at matched tokens identical to single-card (6.09 vs 6.12 at 13.1M), and the full 4.6B run landed within 0.01 nats of every single-card eval |

The win the production run was bought with: a single-GPU sweep (17 GPU-h, 12 candidates) to
pick the architecture, then DDP on both cards for the 4.6B-token run.

## Held-out loss

| tokens | 0.2B | 0.5B | 1B | 1.5B | 2B | 3B | 4B | 4.6B |
|---|---|---|---|---|---|---|---|---|
| nats | 3.9037 | 3.6987 | 3.6075 | 3.5410 | 3.4849 | 3.3433 | 3.2004 | **3.1663** |
| ppl | 49.58 | 40.40 | 36.87 | 34.50 | 32.62 | 28.31 | 24.54 | **23.72** |
| BPB | 1.2038 | 1.1406 | 1.1125 | 1.0920 | 1.0747 | 1.0310 | 0.9869 | **0.9764** |

Every point within 0.01 nats of the trainer's own eval at that moment.

## Results on benchmarks

| task | ours | gpt2-124M | SmolLM2-135M | LFM2.5-350M-Base |
|---|---|---|---|---|
| MMLU (5-shot) | 25.12 | 26.22 | 25.82 | 44.78 |
| HellaSwag (10-shot, norm) | 33.31 | 31.0 | 44.1 | 47.1 |
| ARC-easy (norm) | 41.62 | 40.1 | 57.5 | 68.7 |
| ARC-challenge (norm) | 23.89 | 22.5 | 29.1 | 40.9 |
| PIQA (norm) | 64.64 | 62.2 | 68.9 | 67.2 |
| BoolQ (norm) | 61.65 | 53.7 | 60.6 | 56.5 |
| WinoGrande | 51.38 | 50.4 | 53.1 | 55.5 |
| LAMBADA | 25.13 | 32.3 | 43.8 | 35.9 |
| BPB on identical held-out text | 0.9889 | 1.0782 | 0.9750 | 0.9669 |
| BLiMP (67 subtasks) | 79.67 | 82.37 | 80.26 | 79.44 |
| EWoK (human 93.96) | 53.08 | 54.11 | 57.53 | 56.55 |

Same script and prompts for every row (own tokenizer, own BOS, context capped at 1024). At
4.6B tokens the model is in the gpt2-124M class; MMLU, ARC-c and WinoGrande sit at their
chance floors at this size. Full tables, plus the token ladder, the capacity ladder, the
EWoK human baseline, the BabyLM AoA task and the multip-domain BPB in
[docs/FINDINGS.md](docs/FINDINGS.md).

Two findings worth the read anyway: the trainer's BOS (49152) versus the tokenizer's HF
default (0) is worth 2.9 nats on the same weights, and EWoK is parameter-bound rather than
data-bound at this scale (about 8 points per decade of parameters, 6,000x more data buys 3.5).

## Hugging Face release

```bash
python scripts/export_hf.py --ckpt ckpts/ckpt_final.pt --out hf_release --verify
```

Converts our checkpoint to a stock `LlamaForCausalLM` directory (config.json, model.safetensors,
tokenizer files, model card). Two things have to be fixed in the weights: our RoPE is interleaved
(pairs (2i, 2i+1)) where Llama rotates split halves, so the head dimension of q_proj/k_proj is
permuted by [0,2,4,...,1,3,5,...]; and our SwiGLU gate/up projection is fused into one matrix and
is split in two. Verified against the source model: val cross-entropy 3.1525 (HF) vs 3.1528
(trainer) on the same 32 windows, 99.6% top-1 agreement on a 1024-token window.

Users of the HF model must prefix **BOS 49152** themselves (`AutoTokenizer` does not add it):
with it the model writes prose, without it you get `of of ofI W W W`.

## Reproduce

```bash
export PYTHONPATH=$PWD

# 1. tokenizer: SmolLM2-135M + 7 special tokens -> vocab 49,159, BOS 49152
python scripts/build_tokenizer.py --out data/tokenizer

# 2. data: FineFineWeb-sample jsonl -> 46 x 100M-token uint32 shards + fixed val
python scripts/prepare_data.py --src /path/to/FineFineWeb-sample --out data --train-tokens 4600000000

# 3. throughput probe (1-2 min per candidate) then the sweep, then the product run
python scripts/probe_throughput.py --candidates configs/candidates.json --gpu 0
torchrun --nproc_per_node 2 -m harness.train --config configs/run_4p6B_ddp2_resolved.json

# 4. evaluate
python scripts/eval_ppl.py  --ckpt ckpts/ckpt_final.pt --json-out results/eval_ppl.json
python scripts/bench.py     --hf hf_release --mmlu-n 0 --out results/bench_hf.json
python scripts/eval_compare.py --harness ckpts/ckpt_final.pt --hf gpt2 --out results/head2head.json
python scripts/eval_babylm.py --hf hf_release \
    --tasks blimp,babylm,storycloze,ewok,ewok_filtered,aoa --domains
python scripts/bench_table.py
```

The production config is `configs/run_4p6B_ddp2_resolved.json` (max_tokens and
schedule_tokens 4.6e9, Muon, global batch 131,072, eval every 25M tokens). Checkpoints are
not here; they live in a private archive. Sizes: `ckpt_final.pt` is 562 MB (bf16 state dict,
131 tensors, 281,066,496 params, which includes a second copy of the tied embedding as a
separate `lm_head`), `ckpt_latest.pt` is 2.81 GB because it also carries the fp32 master
weights and the Muon momentum and is the only one that can resume, and the released
`model.safetensors` is 461 MB (same bf16 weights, duplicate head dropped, RoPE permutation
applied).

`eval_ppl.py` and `eval_compare.py --harness` read `ckpt_final.pt`, so they need the
checkpoint. `bench.py --hf` and `eval_babylm.py --hf` take the released safetensors directory
instead: they prepend BOS 49152 from the tokenizer config, which is the trainer's own recipe,
so a reader can rescore the released model without any file of ours.

## What is in this repository

| Path | What it is |
|---|---|
| [`harness/`](harness) | the model (`model.py`: GQA/SwiGLU/RoPE, checkpointing), the hard config constraints (`config.py`), the uint32 memmap loader (`data.py`), the DDP trainer with kill rule, resume and peak-BF16 measurement (`train.py`), Muon (`optim.py`) and the three Triton kernels (`triton_kernels.py`) |
| [`scripts/`](scripts) | `probe_throughput.py` (MFU / tok-s / VRAM per candidate), `orchestrate.py` (sweep runner with budget ledger), `check_ddp_grads.py` (2-rank gloo vs single-process reference), `bench.py` (8-task loglikelihood suite), `eval_babylm.py` (BLiMP, StoryCloze, SuperGLUE, EWoK, age of acquisition), `eval_compare.py` (tokenizer-independent BPB), `eval_ppl.py`, `export_hf.py`, `plot_loss.py`, `build_tokenizer.py`, `prepare_data.py` |
| [`configs/`](configs) | `candidates.json` (the 12-candidate sweep), `d1024_L16_muon.json` (the winner, short-run budget), `run_4p6B_ddp2_resolved.json` (the production run, exactly as executed) |
| [`results/`](results) | every number quoted here: the sweep table `ablation.md`, `eval_ppl.json`, the benchmark JSONs for this and the comparison models, `head2head.json`, the BabyLM / EWoK / AoA JSONs, the human baseline |
| [`docs/FINDINGS.md`](docs/FINDINGS.md) | the analysis: the BOS bug, what tokens buy, what parameters buy, the human baselines |
| [`docs/images/`](docs/images), [`docs/data/`](docs/data) | the chart above and the CSV behind it |

## Caveats

- Benchmarks are scored by our own loglikelihood implementation, not `lm-eval`: same metric
  definition and prompts, but not interchangeable with published lm-eval tables to the decimal.
- BLiMP / EWoK comparisons across tokenizers are standard in the BabyLM pipeline, not strictly
  apples-to-apples. Every comparison row is scored by the same script, so deltas are honest.
- The MFU number is against a measured GEMM peak on this specific card; a different card will
  report a different peak and therefore a different MFU for the same code.
- `torch.compile` + Triton on ROCm is the fragile part of this stack: pin the torch version
  and expect to re-tune kernel launch parameters on a new GPU.

## Data and licence

Code: MIT (see LICENSE). Corpus: FineFineWeb-sample, Apache-2.0. Tokenizer: SmolLM2-135M
(Apache-2.0) plus our special tokens. Benchmarks (BLiMP, HellaSwag, ARC, PIQA, BoolQ,
WinoGrande, LAMBADA, MMLU, StoryCloze, EWoK, SuperGLUE) and the CHILDES/AoA words are used
unmodified from their public releases; exact sources in docs/FINDINGS.md.
