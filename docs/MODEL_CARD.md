---
license: mit
language:
- en
library_name: transformers
pipeline_tag: text-generation
tags:
- base-model
- pretrained
- small-language-model
- trained-from-scratch
- rocm
- amd
datasets:
- m-a-p/FineFineWeb-sample
---

# Loki-231M

A 231 million parameter base language model, trained **from scratch** as a solo project on two
consumer AMD graphics cards (RX 9070 XT, 16 GB) with a hand-written PyTorch and Triton trainer.
It has 4.6 billion tokens of training. It continues text and does not chat, it knows almost no
facts, and it writes bad code. It is small enough to run on a laptop, and the whole thing took
47 GPU-hours.

**The code and the full story:** [github.com/red-pill-eninger/Train-a-231M-parameter-LM-in-23.6-hours-on-2-consumer-AMD-GPUs](https://github.com/red-pill-eninger/Train-a-231M-parameter-LM-in-23.6-hours-on-2-consumer-AMD-GPUs):
the trainer, the three Triton kernels, the Muon optimizer, the DDP setup, the throughput probe that
picked the architecture out of 12 candidates, and every evaluation file behind the numbers below.

**About the BOS token:** this model was trained with `<|bos|>` (id 49152) at position 0 of every
sequence, and `AutoTokenizer` does not add it. If you feed a plain prompt the model falls apart.
Same weights, same prompt, greedy decoding:

```
with BOS   : ' the history of the Roman Empire. It is a story of the history of the Roman Empire. ...'
without BOS: ' of of ofI W W W W\nI W W W\nI W W W\n ...'
```

The same mistake costs 2.9 nats of perplexity (3.17 with, 5.9 to 6.1 without), which is how we
found out. Always put `tokenizer.bos_token_id` in front.
The tokenizer also has `<|eos|>`, `<|pad|>`, `<|unk|>`, `<|system|>`, `<|user|>` and `<|assistant|>`
tokens. Only `<|bos|>` means anything here: the model was never trained on a chat template, so
`apply_chat_template` will not turn it into a chat model.

## Try it

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

name = "red-pill-eninger/Loki-231M"
tokenizer = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).to("cuda")

prompt = "The History of the Roman Empire is a story of"
ids = [tokenizer.bos_token_id] + tokenizer(prompt, add_special_tokens=False)["input_ids"]
out = model.generate(torch.tensor([ids], device=model.device), max_new_tokens=80,
                     do_sample=False, pad_token_id=tokenizer.pad_token_id)
print(tokenizer.decode(out[0][len(ids):], skip_special_tokens=True))
```

Install with `pip install transformers torch`. The weight file is 461 MB and it also runs on a CPU,
slowly. Greedy decoding gives the most readable text for a model this size. Input is capped at
1,024 tokens: past that the positions were never trained.

## Results

Validation loss on held-out text, with the training loss behind it and the MFU below. The fast part
is the first 50M tokens (16 minutes); the last 0.55B tokens buy 0.01 nats. The dips in the MFU panel
are the 184 validation runs.

![Validation loss falls from 5.1 to 3.17 nats over 4.6B tokens and flattens in the last 0.55B; MFU holds at 42%](images/loss_curve.png)

| Test | Score |
|---|---|
| Held-out cross-entropy (8.0M tokens of web text) | 3.1663 nats/token |
| Perplexity | 23.72 |
| Bits per byte | 0.9764 |
| LAMBADA | 25.13% |
| HellaSwag (10-shot, length-normalised) | 33.31% |
| PIQA (length-normalised) | 64.64% |
| ARC-easy (length-normalised) | 41.62% |
| ARC-challenge (length-normalised) | 23.89% |
| BoolQ (length-normalised) | 61.65% |
| WinoGrande | 51.38% |
| MMLU (5-shot) | 25.12% |
| BLiMP, all 67 subtasks (grammar) | 79.67% |
| EWoK (basic world knowledge) | 53.08% |
| StoryCloze (story endings) | 58.3% |

We also ran the BabyLM age-of-acquisition test (how well word surprisal predicts the age children
learn a word): 2.041 months of mean absolute deviation, but a baseline with no model in it scores
2.056, so that number says nothing about this model.

For scale, the same script, same prompts, scored on three open models:

| | this model | gpt2-124M | SmolLM2-135M | LFM2.5-350M-Base |
|---|---|---|---|---|
| training tokens | 4.6B | ~40B | 2T | 28T |
| bits per byte, identical text | 0.9889 | 1.0782 | 0.9750 | 0.9669 |
| LAMBADA | 25.13 | 32.3 | 43.8 | 35.9 |
| HellaSwag (norm) | 33.31 | 31.0 | 44.1 | 47.1 |
| ARC-easy (norm) | 41.62 | 40.1 | 57.5 | 68.7 |
| BLiMP | 79.67 | 82.37 | 80.26 | 79.44 |
| EWoK | 53.08 | 54.11 | 57.53 | 56.55 |

So: grammar is already near what much bigger models get, and everything that needs knowledge or
world facts is at the floor. MMLU, ARC-challenge, WinoGrande and EWoK are all within noise of
chance for a model this size, and for humans EWoK is 93.96% (computed from the ratings shipped
with that dataset), which tells you how far the floor is from solved.

These scores come from our own test program, not from `lm-eval`, so small differences from other
published numbers mean little. Every row in a comparison uses that same program with each model's
own tokenizer and a 1,024-token cap, so the differences between rows are meaningful. The 8.0M
token held-out set is two FineFineWeb files that were never trained on.

## What it gets wrong

- **Instructions.** It was never fine-tuned. Give it a question and it continues the text instead
  of answering. There is no chat mode, no system prompt, no safety training. It will complete
  whatever you put in front of it.
- **Knowledge.** EWoK is 53% where chance is 50%. It does not reliably know that ice melts, that
  people have faces, or which object is heavier. MMLU is 25.12%, which is guessing.
- **Code.** 2.02 bits per byte on Python against 0.98 on web pages: it has seen very little code
  and writes broken code.
- **Long text.** Greedy decoding loops: the sample above repeats itself after a few words. Keep
  generations short.
- **Context.** 1,024 tokens, trained only to that length. Longer inputs are out of distribution.
- **English only**, and the corpus is one 5.29B-token web sample, so whole topics are missing.
- **Bias.** It is trained on web text with no filtering for toxicity or bias beyond length limits.
  Do not use it for anything where that matters, and do not use it for decisions about people.

## How it was made

| | |
|---|---|
| Design | Llama-style transformer: 16 layers, width 1,024, 16 attention heads (4 key/value), head_dim 64, SwiGLU (intermediate 2,816), RoPE (theta 10,000), RMSNorm, tied embeddings, no biases |
| Context | 1,024 tokens |
| Tokenizer | SmolLM2-135M byte-level BPE (49,152 tokens) plus 7 special tokens, 49,159 total |
| Pretraining | 35,096 steps, 4.6B tokens, 20 tokens per parameter (the compute-optimal ratio), bf16 with fp32 master weights |
| Optimizer | Muon (Newton-Schulz, lr 0.02) on matrix parameters plus fused AdamW on the rest, cosine to 10%, 100 warmup steps, batch 131,072 tokens |
| Trainer | hand-written PyTorch plus three Triton kernels (RMSNorm, fused cross-entropy, fused AdamW), DDP across both cards |
| Hardware | 2x AMD Radeon RX 9070 XT (16 GB, ROCm): 23.64 h wall, 47.3 GPU-hours, 55,922 tokens/s, 41.96% MFU, 5.66 GB per card |

**Training data, 4.6 billion tokens:** one sample of FineFineWeb
([m-a-p/FineFineWeb-sample](https://huggingface.co/datasets/m-a-p/FineFineWeb-sample), Apache-2.0),
a CommonCrawl-derived English web corpus with fine-grained domain labels. 3,235 of its JSONL files
were shuffled with a fixed seed, 2 were held out for validation, and the rest were tokenized and
packed into 46 shards of 100M tokens. Documents shorter than 200 characters or longer than 200,000
were dropped; nothing else was filtered. The run is 0.87 of one epoch, so no text was seen twice.

The architecture and the optimizer were chosen first, on a separate 40 million token budget and 12
candidates, and then this model was trained once at 4.6 billion tokens with no further tuning.
The two choices that mattered most were Muon (23 minutes instead of 28 to the same loss) and
keeping every matrix dimension a multiple of the tensor-core tile (256 for the FFN, 64 for the
attention head).

## Licence

The weights and the code are released under MIT. The training text is Apache-2.0
(m-a-p/FineFineWeb-sample); the tokenizer is Apache-2.0 (HuggingFaceTB/SmolLM2-135M) plus our
special tokens. The evaluation sets belong to their own authors.

## Thanks

To m-a-p for FineFineWeb, Hugging Face for the SmolLM2 tokenizer, Keller Jordan for the Muon
optimizer, AMD and the ROCm and Triton teams, and the people who released BLiMP, HellaSwag, ARC,
PIQA, BoolQ, WinoGrande, LAMBADA, MMLU, StoryCloze, EWoK and the BabyLM pipeline, which is how
this small model could be measured at all.
