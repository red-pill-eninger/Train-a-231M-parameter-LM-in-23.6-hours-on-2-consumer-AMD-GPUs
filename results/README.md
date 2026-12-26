# results/

Every number quoted in the README and in `docs/FINDINGS.md` lives here as JSON, written by
the scripts in `scripts/`. Paths inside the JSONs are relative to the checkpoint archive.

| file | produced by | what it holds |
|---|---|---|
| `train_run_4p6B.json` | `harness/train.py` | the production run: tokens, wall seconds, tokens/s, MFU, peak VRAM, final val loss |
| `eval_ppl.json` | `scripts/eval_ppl.py --all` | val nats / ppl / BPB for every archived checkpoint (0.2B to 4.6B) |
| `d1024_L16_muon_4p6B_final.json` | `scripts/bench.py` | the 8-task benchmark suite, plus the val gate numbers |
| `gpt2_124m.json`, `smollm2_135m.json`, `lfm25_350m_base.json` | `scripts/bench.py --hf` | the same suite for the three comparison models |
| `head2head.json` | `scripts/eval_compare.py` | tokenizer-independent BPB on identical text |
| `ladder_*.json` | `scripts/bench.py` | token ladder: benchmarks on 5 of our checkpoints |
| `babylm_final.json`, `babylm_filtered_final.json`, `babylm_domains_final.json`, `babylm_ewok_final.json` | `scripts/eval_babylm.py` | BLiMP (67 subtasks), filtered BLiMP + supplement, StoryCloze, SuperGLUE, EWoK, multi-domain BPB |
| `babylm_{gpt2, gpt2-medium, gpt2-large, ...}.json` | `scripts/eval_babylm.py --hf` | the same probes for the ruler models |
| `ewok_human.json`, `ewok_human_items.csv` | computed from the EWoK release | the human baseline (93.96) and per-item ratings |
| `aoa_*.json` | `scripts/eval_babylm.py --tasks aoa` | the BabyLM-2023 AoA task (MAD in months) per model |
| `ewok_ladder_*.json` | `scripts/eval_babylm.py` | EWoK on the first checkpoints of the run (0.2B, 0.5B) |
