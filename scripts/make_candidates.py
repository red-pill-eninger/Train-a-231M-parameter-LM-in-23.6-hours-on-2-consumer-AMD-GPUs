"""Generate candidate config JSONs + configs/candidates.json (ordered queue).

Each config: {name, config_path, order, is_baseline?, expect}
Training hyperparams live in the "train" block and are IDENTICAL across candidates
(global batch tokens, lr schedule shape, eval cadence) so only the architecture varies.
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from harness.config import ModelConfig, config_hash, validate, TrainConfig, to_json

VOCAB = 49159
OUT = "configs"

# name -> (ModelConfig kwargs, is_baseline)
CANDS = {
    # --- mandatory dense baseline: conventional ~0.7B GQA+SwiGLU, ctx 1024 ---
    "dense_baseline":   (dict(n_layers=24, d_model=1536, ffn_width=4096, attention="gqa", n_kv_heads=8, ffn_type="swiglu", context_length=1024), True),
    # --- width / depth ---
    "d1024_L16":        (dict(n_layers=16, d_model=1024, ffn_width=2816, attention="gqa", n_kv_heads=4, ffn_type="swiglu", context_length=1024), False),
    "d1024_L32":        (dict(n_layers=32, d_model=1024, ffn_width=2816, attention="gqa", n_kv_heads=4, ffn_type="swiglu", context_length=1024), False),
    "d2048_L18":        (dict(n_layers=18, d_model=2048, ffn_width=4096, attention="gqa", n_kv_heads=8, ffn_type="swiglu", context_length=1024), False),
    "d1280_L28":        (dict(n_layers=28, d_model=1280, ffn_width=4352, attention="gqa", n_kv_heads=4, ffn_type="swiglu", context_length=1024), False),
    "d1536_L16":        (dict(n_layers=16, d_model=1536, ffn_width=4096, attention="gqa", n_kv_heads=8, ffn_type="swiglu", context_length=1024), False),
    "d1536_L32":        (dict(n_layers=32, d_model=1536, ffn_width=4096, attention="gqa", n_kv_heads=8, ffn_type="swiglu", context_length=1024), False),
    # --- attention type / KV heads ---
    "d1536_L24_mha":    (dict(n_layers=24, d_model=1536, ffn_width=4096, attention="mha", n_kv_heads=24, ffn_type="swiglu", context_length=1024), False),
    "d1536_L24_kv4":    (dict(n_layers=24, d_model=1536, ffn_width=4096, attention="gqa", n_kv_heads=4, ffn_type="swiglu", context_length=1024), False),
    "d1536_L24_kv2":    (dict(n_layers=24, d_model=1536, ffn_width=4096, attention="gqa", n_kv_heads=2, ffn_type="swiglu", context_length=1024), False),
    # --- FFN type ---
    "d1536_L24_dense":  (dict(n_layers=24, d_model=1536, ffn_width=11008, attention="gqa", n_kv_heads=8, ffn_type="dense", context_length=1024), False),
    "d1536_L24_swiglu_wide": (dict(n_layers=24, d_model=1536, ffn_width=5632, attention="gqa", n_kv_heads=8, ffn_type="swiglu", context_length=1024), False),
    "d1536_L24_swiglu_narrow": (dict(n_layers=24, d_model=1536, ffn_width=2560, attention="gqa", n_kv_heads=8, ffn_type="swiglu", context_length=1024), False),
    # --- context length ---
    "d1536_L24_ctx2048": (dict(n_layers=24, d_model=1536, ffn_width=4096, attention="gqa", n_kv_heads=8, ffn_type="swiglu", context_length=2048), False),
    "d1536_L24_ctx4096": (dict(n_layers=24, d_model=1536, ffn_width=4096, attention="gqa", n_kv_heads=8, ffn_type="swiglu", context_length=4096), False),
    "d1024_L16_ctx2048": (dict(n_layers=16, d_model=1024, ffn_width=2816, attention="gqa", n_kv_heads=4, ffn_type="swiglu", context_length=2048), False),
    # --- larger, near the param cap ---
    "d2048_L24":        (dict(n_layers=24, d_model=2048, ffn_width=5632, attention="gqa", n_kv_heads=8, ffn_type="swiglu", context_length=1024), False),
    "d1536_L24_dense_big": (dict(n_layers=24, d_model=1536, ffn_width=14336, attention="gqa", n_kv_heads=8, ffn_type="dense", context_length=1024), False),
}

TRAIN = dict(
    global_batch_tokens=131072,   # 128 sequences x 1024 (same tokens/step for every arch)
    micro_batch_seqs=16,
    lr=3e-4, min_lr_frac=0.1, warmup_steps=100, weight_decay=0.1,
    max_tokens=int(1.2e9), max_seconds=2.0 * 3600,
    eval_every_tokens=5_000_000, eval_batches=24,
    kill_tokens=int(1e9), kill_margin=0.3,
    compile=True, seed=0, log_every=25,
)


def main():
    os.makedirs(OUT, exist_ok=True)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("data/tokenizer")
    assert len(tok) == VOCAB, len(tok)
    order = ["dense_baseline", "d1024_L16", "d2048_L18", "d1536_L24_mha", "d1536_L24_dense",
             "d1024_L32", "d1536_L24_kv4", "d1536_L24_kv2", "d1280_L28", "d1536_L16",
             "d1536_L24_swiglu_wide", "d1536_L24_swiglu_narrow", "d1536_L32", "d1536_L24_ctx2048",
             "d1024_L16_ctx2048", "d2048_L24", "d1536_L24_dense_big", "d1536_L24_ctx4096"]
    queue = []
    for i, name in enumerate(order):
        kw, is_base = CANDS[name]
        cfg = ModelConfig(**kw).finalize(VOCAB)
        v = validate(cfg, tok)
        if v:
            print("INVALID", name, v)
            continue
        pc = cfg.param_count()
        t = TrainConfig(**TRAIN)
        path = os.path.join(OUT, f"{name}.json")
        with open(path, "w") as f:
            f.write(to_json(cfg, t))
        queue.append({"name": name, "config_path": path, "order": i, "is_baseline": is_base,
                      "config_hash": config_hash(cfg), "params": pc["total"]})
        print(f"{name:26s} hash={config_hash(cfg)} params={pc['total']/1e6:7.1f}M ctx={cfg.context_length} {'BASELINE' if is_base else ''}")
    with open(os.path.join(OUT, "candidates.json"), "w") as f:
        json.dump(queue, f, indent=2)
    print(f"{len(queue)} candidates written")


if __name__ == "__main__":
    main()
