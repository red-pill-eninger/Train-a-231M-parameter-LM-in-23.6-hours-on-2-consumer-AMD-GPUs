"""Build the fixed tokenizer for the mission.

Base: HuggingFaceTB/SmolLM2-135M BPE (49152 vocab) -- fast, English web text.
We ADD the 7 required special tokens (bos, eos, pad, unk, system, user, assistant)
and a ChatML-style template so the chat template round-trips.

Saved to <out>/tokenizer. The validator in harness/config.py checks this.
"""
import argparse
import json
import os


TEMPLATE = (
    "{% for message in messages %}"
    "{{ '<|system|>\n' + message['content'] + '<|eos|>\n' if message['role'] == 'system' else '' }}"
    "{{ '<|user|>\n' + message['content'] + '<|eos|>\n' if message['role'] == 'user' else '' }}"
    "{{ '<|assistant|>\n' + message['content'] + '<|eos|>\n' if message['role'] == 'assistant' else '' }}"
    "{% endfor %}"
    "{% if add_generation_prompt %}{{ '<|assistant|>\n' }}{% endif %}"
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="HuggingFaceTB/SmolLM2-135M")
    ap.add_argument("--out", default="data/tokenizer")
    args = ap.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.base)
    n0 = len(tok)
    specials = [
        "<|bos|>", "<|eos|>", "<|pad|>", "<|unk|>",
        "<|system|>", "<|user|>", "<|assistant|>",
    ]
    # Remove conflicting names from existing specials so we can register ours cleanly
    existing = set(tok.get_vocab().keys())
    new = [s for s in specials if s not in existing]
    tok.add_special_tokens({"additional_special_tokens": new})
    tok.bos_token = "<|bos|>"
    tok.eos_token = "<|eos|>"
    tok.pad_token = "<|pad|>"
    tok.unk_token = "<|unk|>"
    # system/user/assistant are kept as additional special tokens (no reserved attr in this transformers version)
    tok.chat_template = TEMPLATE
    os.makedirs(args.out, exist_ok=True)
    tok.save_pretrained(args.out)

    # round-trip verification
    msgs = [
        {"role": "system", "content": "You are a terse assistant."},
        {"role": "user", "content": "Write two sentences about AMD RDNA4 tensor cores & 'quotes' <tags> émoji 🚀"},
        {"role": "assistant", "content": "RDNA4 adds dedicated AI accelerators. They raise bf16 throughput per CU."},
    ]
    s = tok.apply_chat_template(msgs, tokenize=False)
    ids = tok(s, add_special_tokens=False)["input_ids"]
    s2 = tok.decode(ids)
    ok = s.strip() == s2.strip()
    print("vocab", n0, "->", len(tok))
    print("special ids:", {t: tok.convert_tokens_to_ids(t) for t in specials})
    print("round-trip OK:", ok, "| n tokens:", len(ids))
    print(repr(s))
    assert ok, "chat template round trip failed"
    assert 32000 <= len(tok) <= 128000
    meta = {"base": args.base, "vocab_size": len(tok),
            "specials": {t: tok.convert_tokens_to_ids(t) for t in specials}}
    with open(os.path.join(args.out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)


if __name__ == "__main__":
    main()
