"""Single training run (one candidate), DDP across all visible GPUs.

Usage: torchrun --nproc_per_node=2 -m harness.train --config configs/x.yaml

Writes:
  <out_dir>/log.jsonl        one record per eval (tokens, loss, wall_s, tok/s, MFU, VRAM)
  <out_dir>/result.json      final summary incl. validity + config hash
  <out_dir>/ckpt_final.pt    final weights (bf16 state dict, ~params*2 bytes)
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import signal
import subprocess
import sys
import time
from typing import Optional

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.data import DataLoader, Dataset

from .config import ModelConfig, TrainConfig, config_hash, to_json, validate
from .data import TokenShards
from .model import TransformerLM


def harness_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL,
                                       text=True).strip()
    except Exception:
        return "unknown"


def gpu_env_setup():
    os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
    os.environ.setdefault("TORCH_NCCL_ASYNC_ERROR_HANDLING", "1")


class SeqDataset(Dataset):
    """Materialises sequence indices -> [T] tensors; wrapped by TokenShards."""
    def __init__(self, ts: TokenShards, indices: list[int]):
        self.ts = ts
        self.idx = indices

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        gi = self.idx[i]
        shard = 0
        while gi >= self.ts.seq_per_shard[shard]:
            gi -= self.ts.seq_per_shard[shard]
            shard += 1
        return torch.from_numpy(self.ts._get_seq(shard, gi))


class ValDataset(Dataset):
    def __init__(self, ts: TokenShards, n: int, world: int, rank: int):
        self.ts = ts
        self.ids = [i for i in range(min(n, ts.val_seqs)) if i % world == rank]

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        return torch.from_numpy(self.ts._get_seq_val(self.ids[i]))


def peak_bf16_flops(device: torch.device, m: int = 8192, iters: int = 30) -> float:
    """Measured sustained BF16 tensor-core GEMM peak (FLOP/s) for THIS card.
    This is the MFU denominator. Cached to results/peak_<name>.json."""
    os.makedirs("results", exist_ok=True)
    name = torch.cuda.get_device_name(device).replace(" ", "_")
    cache = f"results/peak_{name}.json"
    if os.path.exists(cache):
        with open(cache) as f:
            return json.load(f)["flops"]
    a = torch.randn(m, m, dtype=torch.bfloat16, device=device)
    b = torch.randn(m, m, dtype=torch.bfloat16, device=device)
    for _ in range(5):
        a @ b
    torch.cuda.synchronize(device)
    t = time.time()
    for _ in range(iters):
        a @ b
    torch.cuda.synchronize(device)
    dt = (time.time() - t) / iters
    fl = 2 * m ** 3 / dt
    del a, b
    torch.cuda.empty_cache()
    if dist.is_initialized():
        dist.barrier()
    if not dist.is_initialized() or dist.get_rank() == 0:
        with open(cache, "w") as f:
            json.dump({"flops": fl, "ms": dt * 1e3, "m": m, "device": str(device)}, f)
    return fl


def gemm_flops_per_token(cfg: ModelConfig, fwd_bwd: bool = True) -> tuple[float, float]:
    """FLOPs per token over trainable GEMMs (attn projections, FFN, lm_head) for a
    training step. fwd_bwd=True => 6*N convention (fwd + 2x bwd). The extra recompute
    from activation checkpointing is NOT counted, so MFU stays an honest
    "useful FLOPs / peak FLOPs".
    Returns (per_token, per_token_per_T): attention QK^T/AV GEMMs scale with T."""
    D, L, H, KV = cfg.d_model, cfg.n_layers, cfg.n_heads, cfg.effective_kv_heads
    hd = D // H
    qkvo = D * H * hd + 2 * D * KV * hd + H * hd * D
    ffn = 3 * D * cfg.ffn_width if cfg.ffn_type == "swiglu" else 2 * D * cfg.ffn_width
    head = D * cfg.vocab_size
    mult = 6 if fwd_bwd else 2
    per_tok = mult * (L * (qkvo + ffn) + head)
    # attention: causal => ~T/2 effective keys per query on average; QK^T and AV
    attn_t = mult * 0.5 * (L * 2 * H * hd)  # multiplied by T at call site
    return per_tok, attn_t


@torch.no_grad()
def evaluate(model, loader, device) -> tuple[float, int]:
    model.eval()
    tot, n = 0.0, 0
    for x in loader:
        x = x.to(device, non_blocking=True)
        inp, tgt = x[:, :-1].contiguous(), x[:, 1:].contiguous()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(inp, tgt)
        tot += loss.item() * inp.numel()
        n += inp.numel()
    model.train()
    return tot / max(n, 1), n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--max-tokens", type=int, default=None)
    ap.add_argument("--max-seconds", type=float, default=None)
    ap.add_argument("--target-loss", type=float, default=None)
    ap.add_argument("--target-loss-file", default=None,
                    help="JSON {target_loss: L*}; re-read at every eval so L* can be set while runs are in flight")
    ap.add_argument("--eval-every", type=int, default=None)
    ap.add_argument("--micro-bs", type=int, default=None)
    ap.add_argument("--global-bs", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--optimizer", choices=["adamw", "muon"], default=None,
                    help="adamw (default, sweep baseline) or muon (harness/optim.py, muon/PROMPT.md)")
    ap.add_argument("--log-every", type=int, default=None)
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--ddp-bucket-mb", type=int, default=512,
                    help="DDP gradient bucket size (MB); larger = fewer all-reduce launches")
    ap.add_argument("--smoke-only", action="store_true")
    ap.add_argument("--baseline-loss-file", default=None,
                    help="JSON file with loss_at_kill_tokens written by the baseline run; read at "
                         "kill_tokens time so candidates can run in parallel with the baseline")
    ap.add_argument("--is-baseline", action="store_true",
                    help="this run is the dense baseline: write baseline-loss-file at kill_tokens")
    ap.add_argument("--resume", default=None,
                    help="ckpt_latest.pt from a previous run of the same config: restores fp32 weights, "
                         "optimizer state, token count and data position")
    ap.add_argument("--ckpt-every-tokens", type=int, default=25_000_000,
                    help="write <out>/ckpt_latest.pt (atomic, rank 0) every N tokens (0 = only at the end)")
    ap.add_argument("--schedule-tokens", type=int, default=None,
                    help="cosine LR horizon in tokens (default: config value)")
    ap.add_argument("--no-stop-on-signal", action="store_true",
                    help="do not install the SIGTERM/SIGINT save-and-exit handler (default: a stop "
                         "request finishes the current step, saves ckpt_latest.pt and exits 0)")
    args = ap.parse_args()

    gpu_env_setup()
    with open(args.config) as f:
        raw = json.load(f)
    mcfg = ModelConfig(**raw["model"]).finalize(raw["model"]["vocab_size"])
    # CLI overrides: --eval-every -> eval_every_tokens, --global-bs -> global_batch_tokens
    overrides = {k: v for k, v in vars(args).items()
                 if v is not None and k in TrainConfig.__dataclass_fields__}
    if args.eval_every is not None:
        overrides["eval_every_tokens"] = args.eval_every
    if args.global_bs is not None:
        overrides["global_batch_tokens"] = args.global_bs
    if args.max_tokens is not None:
        overrides["max_tokens"] = args.max_tokens
    if args.max_seconds is not None:
        overrides["max_seconds"] = args.max_seconds
    if args.target_loss is not None:
        overrides["target_loss"] = args.target_loss
    if args.micro_bs is not None:
        overrides["micro_batch_seqs"] = args.micro_bs
    if args.lr is not None:
        overrides["lr"] = args.lr
    if args.log_every is not None:
        overrides["log_every"] = args.log_every
    tcfg = TrainConfig(**{**raw.get("train", {}), **overrides})
    if args.out:
        tcfg.out_dir = args.out
    os.makedirs(tcfg.out_dir, exist_ok=True)

    rank = int(os.environ.get("RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    if world > 1:
        # On ROCm the backend is still named "nccl": PyTorch loads RCCL under that name
        # (torch.version.hip builds ship the rccl ProcessGroup as "nccl"). Passing "rccl"
        # raises AssertionError: Unknown backend type rccl (distributed_c10d.py:3042), which is
        # what happened on the first DDP smoke on this box (2026-12-24 03:09).
        dist.init_process_group("nccl")
    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(device)
    torch.manual_seed(tcfg.seed + rank)
    np.random.seed(tcfg.seed + rank)
    is_main = rank == 0
    log_path = os.path.join(tcfg.out_dir, "log.jsonl")
    step_log_path = os.path.join(tcfg.out_dir, "steps.jsonl")

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(tcfg.data_dir + "/tokenizer")

    # ---------------- validity ----------------
    violations = validate(mcfg, tok)
    pc = mcfg.param_count()
    chash = config_hash(mcfg)
    result = {
        "config_hash": chash, "harness_commit": harness_commit(),
        "model": json.loads(to_json(mcfg)), "train": json.loads(to_json(mcfg, tcfg))["train"],
        "params": pc, "validity": {"pass": len(violations) == 0, "violations": violations},
        "world_size": world, "device": torch.cuda.get_device_name(device),
    }
    if is_main:
        with open(os.path.join(tcfg.out_dir, "config_resolved.json"), "w") as f:
            json.dump(result, f, indent=2)
    if violations:
        if is_main:
            print("INVALID CONFIG:", violations, flush=True)
            with open(os.path.join(tcfg.out_dir, "result.json"), "w") as f:
                json.dump(result, f, indent=2)
        return

    # ---------------- data ----------------
    bos = tok.bos_token_id
    ts = TokenShards(tcfg.data_dir, bos, mcfg.context_length, seed=tcfg.seed)
    # global batch tokens fixed => number of sequences per step depends on context_length
    seqs_per_step = max(1, tcfg.global_batch_tokens // mcfg.context_length)
    per_rank = seqs_per_step // world
    micro = tcfg.micro_batch_seqs if tcfg.micro_batch_seqs else per_rank
    accum = max(1, per_rank // micro)
    eff_global_tokens = micro * accum * world * mcfg.context_length
    if is_main:
        print(f"[data] shards={len(ts.shards)} tokens={ts.total_tokens/1e6:.0f}M seqs={ts.total_seqs/1e3:.0f}K "
              f"| global batch {eff_global_tokens} tok = {micro*accum*world} seqs x {mcfg.context_length} "
              f"(micro {micro} x accum {accum} x world {world})", flush=True)

    rng = np.random.RandomState(tcfg.seed)
    order = rng.permutation(ts.total_seqs)
    my_order = order[rank::world]
    train_ds = SeqDataset(ts, my_order.tolist())
    val_bs = micro  # eval at train micro size: keeps peak VRAM honest (big eval logits would inflate it)
    n_val_total = 2048 * world  # fixed val set = 2048 seqs (~2M tokens at ctx 1024), independent of micro
    val_ds = ValDataset(ts, n_val_total, world, rank)

    pin = True
    train_loader = DataLoader(train_ds, batch_size=micro, shuffle=False, num_workers=3,
                              pin_memory=pin, drop_last=True, persistent_workers=True,
                              prefetch_factor=6)
    val_loader = DataLoader(val_ds, batch_size=val_bs, shuffle=False, num_workers=2,
                            pin_memory=pin, drop_last=True)

    # ---------------- model ----------------
    peak = peak_bf16_flops(device)
    with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
        model = TransformerLM(mcfg, dtype=torch.float32, checkpoint=tcfg.activation_checkpoint).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    assert n_params == pc["total"], f"param mismatch {n_params} vs {pc['total']}"
    if is_main:
        print(f"[model] params={n_params/1e6:.1f}M nonemb={pc['non_emb']/1e6:.1f}M peak={peak/1e12:.1f} TFLOPS", flush=True)
    if world > 1:
        # First DDP measurement on this box (2026-12-24 03:16, 231M model, accum 8): 1.28x on 2 GPUs.
        # The cost is the NUMBER of all-reduces, not their size: the loop reduced grads after every
        # accumulation micro-step (8 x 880 MB = 7 GB/step), and 512 MB buckets measured identical
        # to 64 MB (34.7K vs 34.6K tok/s, only VRAM 5.66 -> 4.80 GB). The fix is no_sync() on the
        # non-final micro-steps (training loop below). gradient_as_bucket_view is left off: bucket
        # layout measured irrelevant for throughput here (b512 = b64), so it would only add a
        # sharp edge for no gain. Grad correctness of the no_sync + set_to_none path:
        # scripts/check_ddp_grads.py PASS (3.7e-9 accum step, 0.0 after zero_grad).
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local_rank],
                                                          bucket_cap_mb=args.ddp_bucket_mb)
        if is_main:
            print(f"[ddp] world {world} bucket_cap_mb {args.ddp_bucket_mb}", flush=True)
    raw_model = model.module if world > 1 else model
    decay, no_decay = [], []
    for n_, p in raw_model.named_parameters():
        (decay if p.ndim >= 2 else no_decay).append(p)
    if tcfg.optimizer == "muon":
        from .optim import MuonWithAdamW, hidden_matrix_params
        muon_p, aw_decay, aw_no_decay, muon_names = hidden_matrix_params(raw_model.named_parameters())
        opt = MuonWithAdamW(muon_p, aw_decay, aw_no_decay, muon_lr=tcfg.muon_lr, adamw_lr=tcfg.lr,
                            weight_decay=tcfg.weight_decay, betas=(tcfg.beta1, tcfg.beta2),
                            momentum=tcfg.muon_momentum_init)
        if is_main:
            n_muon = sum(p.numel() for p in muon_p)
            n_adamw = sum(p.numel() for p in aw_decay) + sum(p.numel() for p in aw_no_decay)
            print(f"[optim] muon: {len(muon_p)} hidden matrices ({n_muon/1e6:.1f}M params, lr {tcfg.muon_lr}, "
                  f"momentum {tcfg.muon_momentum_init}->{tcfg.muon_momentum} over {tcfg.muon_momentum_warmup_steps} steps); "
                  f"adamw: {len(aw_decay)+len(aw_no_decay)} tensors ({n_adamw/1e6:.1f}M params, lr {tcfg.lr})", flush=True)
    else:
        opt = torch.optim.AdamW([
            {"params": decay, "weight_decay": tcfg.weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ], lr=tcfg.lr, betas=(tcfg.beta1, tcfg.beta2), fused=True)
    per_tok, attn_t = gemm_flops_per_token(mcfg)
    T = mcfg.context_length
    flops_per_token = per_tok + attn_t * T

    use_compile = tcfg.compile and not args.no_compile
    cmodel = model
    if use_compile:
        try:
            cmodel = torch.compile(model, dynamic=False)
        except Exception as e:
            print("compile failed, falling back:", e, flush=True)
            cmodel = model

    # resume: restore the FULL training state (fp32 weights + optimizer state + position). The
    # bf16-only ckpt_final.pt cannot be resumed (no optimizer state); ckpt_latest.pt can.
    start_tokens = 0
    resume_batches = 0
    if args.resume and os.path.exists(args.resume):
        sd = torch.load(args.resume, map_location="cpu", weights_only=False)
        if "opt" not in sd or sd.get("model_fp32") is None:
            raise SystemExit(f"--resume {args.resume} has no optimizer/fp32 state (bf16-only export); "
                             "resume from ckpt_latest.pt, not ckpt_final.pt")
        raw_model.load_state_dict(sd["model_fp32"])
        opt.load_state_dict(sd["opt"])
        start_tokens = int(sd["tokens"])
        resume_batches = start_tokens // (micro * T * world)   # batch index, same on every rank
        if is_main:
            print(f"[resume] {args.resume}: {start_tokens/1e6:.2f}M tokens, val {sd.get('val_loss')}, "
                  f"continuing at batch {resume_batches}", flush=True)

    if args.smoke_only:
        smoke_test(raw_model, tok, device, is_main, tcfg.out_dir)
        return

    # ---------------- training ----------------
    model.train()
    # lr schedule horizon is independent of the run's token cap so that short
    # (debug / budget-limited) runs see the same schedule as a full-length run
    total_lr_steps = max(1, tcfg.schedule_tokens // eff_global_tokens)
    warmup = tcfg.warmup_steps

    def lr_at(step):
        if step < warmup:
            return tcfg.lr * (step + 1) / warmup
        p = (step - warmup) / max(1, total_lr_steps - warmup)
        p = min(1.0, p)
        return tcfg.lr * (tcfg.min_lr_frac + (1 - tcfg.min_lr_frac) * 0.5 * (1 + math.cos(math.pi * p)))

    t_start = time.time()
    tokens = start_tokens
    step = start_tokens // eff_global_tokens
    next_eval = (tokens // tcfg.eval_every_tokens + 1) * tcfg.eval_every_tokens
    reached_at = None
    killed = False
    best = float("inf")
    i_micro = 0
    opt.zero_grad(set_to_none=True)
    # Resume = pure index offset: the loader walks SeqDataset(my_order) in order with
    # shuffle=False, so skipping the first `resume_batches` batches is a Subset, not a replay.
    if resume_batches:
        train_ds = torch.utils.data.Subset(train_ds, range(resume_batches * micro, len(train_ds)))
        train_loader = DataLoader(train_ds, batch_size=micro, shuffle=False, num_workers=3,
                                  pin_memory=pin, drop_last=True, persistent_workers=True,
                                  prefetch_factor=6)
    data_iter = iter(train_loader)
    if is_main:
        print(f"[train] steps total {total_lr_steps} warmup {warmup} lr {tcfg.lr} "
              f"next_eval {next_eval/1e6:.0f}M", flush=True)

    # ---- stop-at-any-time: a SIGTERM/SIGINT (pkill, torchrun teardown, Ctrl-C) sets a flag;
    # the loop finishes the current optimizer step, writes ckpt_latest.pt and exits 0.
    # Under DDP every rank receives the signal from torchrun and stops on the same step
    # (all ranks share `tokens`), so no rank hangs in a collective.
    stop_requested = {"flag": False}

    def _on_stop(signum, frame):
        if not stop_requested["flag"]:
            print(f"[stop] signal {signum}: finishing this step, then checkpointing", flush=True)
        stop_requested["flag"] = True

    if not args.no_stop_on_signal:
        signal.signal(signal.SIGTERM, _on_stop)
        signal.signal(signal.SIGINT, _on_stop)

    ckpt_path = os.path.join(tcfg.out_dir, "ckpt_latest.pt")
    last_ckpt_tokens = start_tokens

    def save_ckpt(vl):
        """Rank 0 only. Atomic (tmp + os.replace): a kill during the write never leaves a torn file."""
        sd = {"model_fp32": {k: v.detach().cpu().clone() for k, v in raw_model.state_dict().items()},
              "opt": opt.state_dict(), "cfg": json.loads(to_json(mcfg)), "tokens": tokens,
              "step": step, "val_loss": vl,
              # bf16 export for scripts/sample.py and smoke_from_ckpt.py, same key they read
              "model": {k: v.to(torch.bfloat16).cpu() for k, v in raw_model.state_dict().items()}}
        tmp = ckpt_path + ".tmp"
        torch.save(sd, tmp)
        os.replace(tmp, ckpt_path)
        print(f"[ckpt] {ckpt_path} at {tokens/1e6:.2f}M tokens (val {vl:.4f})", flush=True)
    loss_acc, n_acc = 0.0, 0
    gnorm_max = 0.0
    t_last = time.time()
    tokens_last = tokens
    nan_hit = False
    nan_abort = False
    torch.cuda.reset_peak_memory_stats(device)
    it = 0
    stopped = False
    while tokens < tcfg.max_tokens:
        # stop request: honoured at a step boundary, between optimizer steps (no partial grads)
        if stop_requested["flag"]:
            stopped = True
            break
        lr = lr_at(step)
        for g in opt.param_groups:
            g["lr"] = lr * g.get("lr_scale", 1.0)
        if tcfg.optimizer == "muon" and step < tcfg.muon_momentum_warmup_steps:
            frac = step / max(1, tcfg.muon_momentum_warmup_steps)
            opt.set_momentum(tcfg.muon_momentum_init + (tcfg.muon_momentum - tcfg.muon_momentum_init) * frac)
        for a_i in range(accum):
            try:
                x = next(data_iter)
            except StopIteration:
                data_iter = iter(train_loader)
                x = next(data_iter)
            x = x.to(device, non_blocking=True)
            inp, tgt = x[:, :-1].contiguous(), x[:, 1:].contiguous()
            # DDP: skip the gradient all-reduce on every accumulation micro-step except the last,
            # so grads are reduced once per optimizer step instead of once per backward
            # (8 micro-steps x 880 MB fp32 grads = 7 GB/step of PCIe traffic, measured as a
            # 1.37 s tax on a 3.79 s step = 1.28x scaling on 2026-12-24 03:16). no_sync is a
            # no-op for world == 1, so single-GPU runs are bit-identical.
            sync_ctx = model.no_sync() if (world > 1 and a_i < accum - 1) else contextlib.nullcontext()
            with sync_ctx, torch.autocast("cuda", dtype=torch.bfloat16):
                loss = cmodel(inp, tgt)
            (loss / accum).backward()
            lval = loss.detach().item()
            if not math.isfinite(lval):
                nan_hit = True
            loss_acc += lval if math.isfinite(lval) else 0.0
            n_acc += 1
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg.grad_clip)
        if not math.isfinite(float(gnorm)):
            nan_hit = True
        gnorm_max = max(gnorm_max, float(gnorm))
        if nan_hit:
            # non-finite loss/grad: abort immediately (do not burn the budget on a dead run).
            # The orchestrator retries once with a fresh process (fresh compile).
            if is_main:
                print(f"[nan] non-finite loss/grad at step {step} tok {tokens/1e6:.2f}M; aborting", flush=True)
            nan_abort = True
            break
        opt.step()
        opt.zero_grad(set_to_none=True)
        tokens += eff_global_tokens
        step += 1
        it += 1

        if is_main and it % tcfg.log_every == 0:
            now = time.time()
            tok_s = (tokens - tokens_last) * 1 / (now - t_last)
            mfu = flops_per_token * tok_s / (peak * world)
            if is_main:
                with open(step_log_path, "a") as f:
                    f.write(json.dumps({"tokens": tokens, "step": step, "tok_per_s": tok_s, "mfu": mfu,
                                        "train_loss": loss_acc / max(n_acc, 1), "lr": lr, "gnorm_max": gnorm_max,
                                        "vram_gb": torch.cuda.max_memory_allocated(device) / 2 ** 30}) + "\n")
            print(f"step {step} tok {tokens/1e6:.1f}M loss {loss_acc/max(n_acc,1):.4f} "
                  f"lr {lr:.2e} tok/s {tok_s/1e3:.0f}K MFU {mfu*100:.1f}% "
                  f"vram {torch.cuda.max_memory_allocated(device)/2**30:.2f}GB "
                  f"elapsed {(now-t_start)/60:.1f}m", flush=True)
            loss_acc, n_acc = 0.0, 0
            gnorm_max = 0.0
            t_last, tokens_last = now, tokens

        # -------- eval --------
        if tokens >= next_eval:
            torch.cuda.synchronize(device)
            vl, nval = evaluate(cmodel, val_loader, device)
            if world > 1:
                t_ = torch.tensor([vl * nval, nval], device=device)
                dist.all_reduce(t_)
                vl = (t_[0] / t_[1]).item()
            now = time.time()
            wall = now - t_start + (0 if not args.resume else 0)
            tok_s = (tokens - start_tokens) / wall if wall > 0 else 0
            mfu = flops_per_token * tok_s / (peak * world)
            vram = torch.cuda.max_memory_allocated(device) / 2 ** 30
            rec = {"tokens": tokens, "val_loss": vl, "wall_s": wall, "tok_per_s": tok_s,
                   "mfu": mfu, "vram_gb": vram, "step": step, "lr": lr}
            if is_main:
                with open(log_path, "a") as f:
                    f.write(json.dumps(rec) + "\n")
                print(f"[eval] tok {tokens/1e6:.0f}M val_loss {vl:.4f} wall {wall/60:.1f}m "
                      f"tok/s {tok_s/1e3:.0f}K MFU {mfu*100:.1f}%", flush=True)
            # periodic checkpoint (rank 0): the fresh val loss rides along
            if (is_main and args.ckpt_every_tokens > 0
                    and tokens - last_ckpt_tokens >= args.ckpt_every_tokens):
                save_ckpt(vl)
                last_ckpt_tokens = tokens
            # target reached? (CLI value, or a target-loss-file that may appear/be updated mid-run)
            tgt = tcfg.target_loss
            if args.target_loss_file and os.path.exists(args.target_loss_file):
                try:
                    with open(args.target_loss_file) as f:
                        tgt = json.load(f).get("target_loss", tgt)
                except Exception:
                    pass
            if tgt is not None and reached_at is None and vl <= tgt:
                reached_at = {"tokens": tokens, "wall_s": wall, "val_loss": vl, "target_loss": tgt}
                if is_main:
                    print(f"[target] L* reached at {wall/60:.1f}m", flush=True)
                break
            # kill rule
            if tokens >= tcfg.kill_tokens and not killed:
                base = None
                if args.baseline_loss_file and os.path.exists(args.baseline_loss_file):
                    try:
                        with open(args.baseline_loss_file) as f:
                            base = json.load(f).get("loss_at_kill_tokens")
                    except Exception:
                        base = None
                if is_main and args.is_baseline and not os.path.exists(args.baseline_loss_file or ""):
                    tmp = (args.baseline_loss_file or "") + ".tmp"
                    with open(tmp, "w") as f:
                        json.dump({"loss_at_kill_tokens": vl, "tokens": tokens,
                                   "config_hash": chash, "harness_commit": result["harness_commit"]}, f, indent=2)
                    os.replace(tmp, args.baseline_loss_file)
                    print(f"[baseline] wrote {args.baseline_loss_file}: {vl:.4f}", flush=True)
                if base is not None and not args.is_baseline and vl > base + tcfg.kill_margin:
                    killed = True
                    if is_main:
                        print(f"[kill] loss {vl:.3f} > baseline {base:.3f} + {tcfg.kill_margin}", flush=True)
                    break
            next_eval += tcfg.eval_every_tokens
            if now - t_start > tcfg.max_seconds:
                if is_main:
                    print("[stop] time budget reached", flush=True)
                break
    # ---------------- final ----------------
    torch.cuda.synchronize(device)
    if stopped and is_main:
        print(f"[stop] stopped by request at {tokens/1e6:.2f}M tokens", flush=True)
    wall = time.time() - t_start
    if reached_at is None:
        with torch.no_grad():
            vl, nval = evaluate(cmodel, val_loader, device)
            if world > 1:
                t_ = torch.tensor([vl * nval, nval], device=device)
                dist.all_reduce(t_)
                vl = (t_[0] / t_[1]).item()
        final_loss = vl
    else:
        final_loss = reached_at["val_loss"]
    # a stopped run must be resumable: leave the full-state checkpoint next to the bf16 export
    if stopped and is_main:
        save_ckpt(final_loss)
    vram = torch.cuda.max_memory_allocated(device) / 2 ** 30
    if world > 1:
        v_ = torch.tensor([vram], device=device)
        dist.all_reduce(v_, op=dist.ReduceOp.MAX)
        vram = v_.item()
    tok_s = (tokens - start_tokens) / wall if wall > 0 else 0
    mfu = flops_per_token * tok_s / (peak * world)
    # steady-state throughput from the step logger (excludes compile/eval time);
    # this is the number reported in the ablation table, wall-clock tok/s kept too.
    steady = []
    if is_main and os.path.exists(step_log_path):
        with open(step_log_path) as f:
            for line in f:
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                if rec.get("tok_per_s"):
                    steady.append(rec["tok_per_s"])
    steady_tok = float(np.median(steady[-10:])) if steady else tok_s
    steady_mfu = flops_per_token * steady_tok / (peak * world)
    result.update({
        "tokens": tokens, "final_val_loss": final_loss, "wall_s": wall,
        "tok_per_s": steady_tok, "wall_tok_per_s": tok_s, "mfu": steady_mfu, "wall_mfu": mfu,
        "peak_vram_gb": vram, "peak_bf16_tflops": peak / 1e12,
        "reached_target": reached_at, "killed": killed, "gpu_hours": wall * world / 3600,
        "nan_abort": nan_abort, "stopped_by_signal": stopped, "resumed_from_tokens": start_tokens,
        "eff_global_batch_tokens": eff_global_tokens, "flops_per_token": flops_per_token,
        "micro_bs": micro, "accum": accum, "compiled": use_compile,
        "smoke": None,
    })
    if is_main:
        # record loss @ kill_tokens for the kill rule (used if this is the baseline)
        kill_rec = None
        if os.path.exists(log_path):
            with open(log_path) as f:
                for line in f:
                    rec = json.loads(line)
                    if rec["tokens"] >= tcfg.kill_tokens:
                        kill_rec = rec
                        break
        if kill_rec:
            result["loss_at_kill_tokens"] = kill_rec["val_loss"]
            result["kill_tokens"] = kill_rec["tokens"]
        ck = os.path.join(tcfg.out_dir, "ckpt_final.pt")
        torch.save({"model": {k: v.to(torch.bfloat16).cpu() for k, v in raw_model.state_dict().items()},
                    "cfg": json.loads(to_json(mcfg)), "tokens": tokens, "val_loss": final_loss}, ck)
        # inference smoke test on the trained model (32 generated tokens, no NaN/OOM).
        # training peak VRAM was already captured in result["peak_vram_gb"].
        try:
            result["smoke"] = smoke_test(raw_model, tok, device, is_main, tcfg.out_dir)
        except torch.OutOfMemoryError as e:
            result["smoke"] = {"pass": False, "oom": True, "error": str(e)[:200]}
        result["validity"] = {"pass": bool(result.get("validity", {}).get("pass", True)) and bool(result["smoke"]["pass"]),
                              "violations": result.get("validity", {}).get("violations", [])}
        with open(os.path.join(tcfg.out_dir, "result.json"), "w") as f:
            json.dump(result, f, indent=2)
        print("RESULT", json.dumps({k: result[k] for k in ["config_hash", "tokens", "final_val_loss",
                                                           "wall_s", "tok_per_s", "mfu", "peak_vram_gb",
                                                           "killed", "reached_target"]}), flush=True)
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


def smoke_test(model, tok, device, is_main, out_dir):
    """Inference smoke: load, generate 32 tokens, no NaN, no OOM."""
    model.eval()
    bos = tok.bos_token_id
    x = torch.full((1, 1), bos, dtype=torch.long, device=device)
    smoke_peak_before = torch.cuda.max_memory_allocated(device)
    t = time.time()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = model.generate(x, 32, temperature=1.0, top_k=50)
    torch.cuda.synchronize(device)
    logits = model(out[:, -8:])
    ok_nan = bool(torch.isfinite(logits).all().item())
    res = {"generate_tokens": int(out.shape[1] - 1), "no_nan": ok_nan,
           "vram_gb": torch.cuda.max_memory_allocated(device) / 2 ** 30, "sec": time.time() - t,
           "oom": False, "pass": ok_nan and out.shape[1] - 1 == 32}
    if is_main:
        print("SMOKE", json.dumps(res), flush=True)
        print("sample:", repr(tok.decode(out[0, 1:33])), flush=True)
        with open(os.path.join(out_dir, "smoke.json"), "w") as f:
            json.dump(res, f, indent=2)
    return res


if __name__ == "__main__":
    main()
