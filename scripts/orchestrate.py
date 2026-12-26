"""Orchestrator: runs the candidate sweep within the GPU-hour budget.

Strategy
- One candidate per GPU in parallel (single-GPU runs). per_run_gpu_hours=2 => each run
  gets a 2h wall budget on its GPU. total_gpu_hours=48 => 24 runs max.
- Dense baseline is in the queue (mandatory row) and writes results/baseline_loss.json
  {loss_at_kill_tokens} as soon as it passes 1B tokens. Candidates read that file at
  their own 1B-token mark to apply the kill rule (loss > baseline + 0.3 => stop).
- A post-hoc kill sweep (scripts/report.py) also marks any run whose logged loss at
  kill_tokens exceeds the threshold, so the table is correct even if the file was late.

Usage: python scripts/orchestrate.py --candidates configs/candidates.json
"""
from __future__ import annotations

import argparse, atexit, json, os, shutil, subprocess, sys, time, signal
from datetime import datetime

PY = os.environ.get("HARNESS_PY", sys.executable)  # interpreter for the child runs
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def gpu_hours_used(results_dir: str) -> float:
    tot = 0.0
    if not os.path.isdir(results_dir):
        return 0.0
    for d in os.listdir(results_dir):
        if "__" in d:  # archived dirs (<name>__diskfull_dec21 etc.) are not ledger rows
            continue
        p = os.path.join(results_dir, d, "result.json")
        if os.path.exists(p):
            try:
                with open(p) as f:
                    r = json.load(f)
            except (json.JSONDecodeError, OSError):  # truncated by a disk-full crash
                continue
            tot += r.get("gpu_hours", 0.0) or 0.0
    return tot


ARCHIVE = os.environ.get("HARNESS_ARCHIVE", os.path.join(ROOT, "archive"))
MIN_FREE_GB = 8.0  # a ckpt is ~1.5GB and inductor cache grows during compile; below this the
                   # LLVM backend dies with 'IO failure on output stream' (lost 8 runs on Dec 21)


def disk_free_gb(path: str = ".") -> float:
    st = os.statvfs(path)
    return st.f_bavail * st.f_frsize / 2 ** 30


def wait_disk_free(min_gb: float = MIN_FREE_GB, max_wait: float = 3600.0) -> float:
    """Block until the results filesystem has >= min_gb free (the trainer writes ckpts and the
    inductor cache there). Returns seconds waited."""
    t0 = time.time()
    while disk_free_gb(ROOT) < min_gb and time.time() - t0 < max_wait:
        time.sleep(30)
        print(f"[orch] disk low ({disk_free_gb(ROOT):.1f}G free < {min_gb}G); holding launches", flush=True)
    return time.time() - t0


def gpu_holders(gpu: int) -> list:
    """PIDs of live processes that have this GPU visible (via /dev/kfd holders' environ).
    More trustworthy than rocm-smi's VRAM/use counters, which can show phantom GB and %
    for days after a crashed run (seen on GPU 0 after the Dec-21 disk-full death)."""
    import subprocess
    pids = []
    try:
        out = subprocess.run(["fuser", "/dev/kfd"], capture_output=True, text=True, timeout=10)
        cand = [int(x) for x in out.stdout.split() if x.isdigit()]
    except Exception:
        cand = []
    for p in cand:
        try:
            env = open(f"/proc/{p}/environ", "rb").read().decode("utf8", "ignore").split("\0")
            vis = next((e.split("=", 1)[1] for e in env if e.startswith("CUDA_VISIBLE_DEVICES=")), None)
            if vis is None or str(gpu) in [v.strip() for v in vis.split(",")]:
                pids.append(p)
        except OSError:
            continue
    return pids


def wait_gpu_free(gpu: int, max_wait: float = 120.0) -> float:
    """Block until no live process holds `gpu` (HIP release and dataloader-worker teardown can
    lag the parent's exit by several seconds). Process-based; ignores phantom sensor readings."""
    t0 = time.time()
    while True:
        if not gpu_holders(gpu):
            return time.time() - t0
        if time.time() - t0 > max_wait:
            print(f"[orch] gpu{gpu} still held by {gpu_holders(gpu)} after {max_wait:.0f}s; launching anyway",
                  flush=True)
            return time.time() - t0
        time.sleep(2)


def kill_trainer(p: subprocess.Popen) -> None:
    """SIGKILL the trainer's whole process group (it was started with start_new_session=True, so
    the pgid == p.pid). SIGTERM is ignored inside a HIP kernel (README gotcha 1) and the
    dataloader/compile workers hold /dev/kfd too, so killing only the main PID leaks the GPU."""
    try:
        os.killpg(os.getpgid(p.pid), signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass
    try:
        p.wait(timeout=30)
    except Exception:
        pass


def compile_cache_dir(cand: dict) -> str:
    return os.path.join(ARCHIVE, "compile_cache", cand["name"])


def compile_cache_poisoned(out_dir: str, rc: int, elapsed_s: float) -> bool:
    """True when a run died almost immediately on a corrupt inductor FxGraphCache entry.
    Seen 2026-12-23 after the 23:51 GPU hang: the trainer was killed mid-write, leaving a
    truncated pickle -> `EOFError: Ran out of input` -> `InductorError: module ... has no
    attribute 'call'` within ~25 s. Not an OOM, not a NaN, so the other requeue rules miss it
    and the orchestrator would burn the whole queue at gh=0.01 each."""
    if rc in (0, None) or elapsed_s > 120:
        return False
    try:
        with open(os.path.join(out_dir, "stdout.log"), errors="replace") as f:
            txt = f.read()
    except OSError:
        return False
    # only look at the newest launch's slice: stdout.log is appended across relaunches
    txt = txt.rsplit("==== launch", 1)[-1]
    return "InductorError" in txt and ("FxGraphCache" in txt or "has no attribute 'call'" in txt)


def run_one(cand: dict, gpu: int, results_dir: str, budget_s: float,
            target_loss: float | None, extra: list[str], target_loss_file: str = None):
    out_dir = os.path.join(results_dir, cand["name"])
    os.makedirs(out_dir, exist_ok=True)
    # a result.json from a previous dead attempt (hang, poisoned cache, cancel) must not stand in
    # for this run: it would be counted in the ledger now and reported as this candidate's result
    # forever if the new run dies without writing its own (seen 2026-12-23, d2048_L18). Park it
    # beside the stdout.log of that attempt; the live run writes a fresh one at the end.
    stale = os.path.join(out_dir, "result.json")
    if os.path.exists(stale):
        os.replace(stale, os.path.join(out_dir, f"result.stale.{datetime.now():%Y%m%dT%H%M%S}.json"))
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env["PYTHONPATH"] = ROOT
    env.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
    # keep the compile caches off the 99%-full root NVMe; per-candidate dir avoids collisions
    # between the two GPUs' concurrent compiles
    cache_root = compile_cache_dir(cand)
    os.makedirs(cache_root, exist_ok=True)
    env.setdefault("TORCHINDUCTOR_CACHE_DIR", cache_root)
    env.setdefault("TRITON_CACHE_DIR", os.path.join(cache_root, "triton"))
    cmd = [PY, "-m", "harness.train", "--config", cand["config_path"], "--out", out_dir,
           "--max-seconds", str(budget_s),
           "--baseline-loss-file", os.path.join(results_dir, "baseline_loss.json")]
    if target_loss is not None:
        cmd += ["--target-loss", str(target_loss)]
    if target_loss_file and os.path.exists(target_loss_file):
        cmd += ["--target-loss-file", target_loss_file]
    if cand.get("is_baseline"):
        cmd += ["--is-baseline"]
    cmd += extra
    logf = open(os.path.join(out_dir, "stdout.log"), "a")
    logf.write(f"\n==== launch {datetime.now().isoformat()} gpu={gpu} ====\n{' '.join(cmd)}\n")
    logf.flush()
    p = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, cwd=ROOT, env=env,
                         start_new_session=True)
    return p, out_dir, logf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", default="configs/candidates.json")
    ap.add_argument("--results", default="results")
    ap.add_argument("--gpus", default="0,1")
    ap.add_argument("--per-run-gpu-hours", type=float, default=2.0)
    ap.add_argument("--total-gpu-hours", type=float, default=48.0)
    ap.add_argument("--target-loss", type=float, default=None, help="L*")
    ap.add_argument("--target-loss-file", default=os.path.join("results", "target_loss.json"),
                    help="passed to harness.train; L* can be written here mid-sweep")
    ap.add_argument("--only", default=None, help="comma separated candidate names")
    ap.add_argument("--skip", default=None)
    ap.add_argument("--extra", default="--eval-every 2500000", help="extra args passed to harness.train")
    ap.add_argument("--probe", default=os.path.join("results", "probe.jsonl"),
                    help="skip candidates whose latest probe row says they do not fit 16GB")
    ap.add_argument("--no-probe-filter", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    with open(args.candidates) as f:
        cands = json.load(f)
    gpus = [int(g) for g in args.gpus.split(",")]
    os.makedirs(args.results, exist_ok=True)
    only = set(args.only.split(",")) if args.only else None
    skip = set(args.skip.split(",")) if args.skip else None
    queue = [c for c in cands if (only is None or c["name"] in only) and (skip is None or c["name"] not in skip)]
    # drop candidates the throughput probe found do not fit a 16GB card with fp32 master weights
    if not args.no_probe_filter and os.path.exists(args.probe):
        fits = {}
        with open(args.probe) as f:
            for line in f:
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                fits[r["name"]] = bool(r.get("fits_16gb", False))
        dropped = [c["name"] for c in queue if c["name"] in fits and not fits[c["name"]]]
        if dropped:
            print(f"[orch] skipping (probe: does not fit 16GB): {', '.join(dropped)}", flush=True)
        queue = [c for c in queue if c["name"] not in dropped]
    queue.sort(key=lambda c: c.get("order", 999))
    budget_s = args.per_run_gpu_hours * 3600
    extra = args.extra.split() if args.extra else []

    running: dict[int, tuple] = {}
    retries: dict[str, int] = {}
    t0 = time.time()

    def _reap_children(*_a) -> None:
        # A cancelled / signalled orchestrator must not leave its trainers holding the GPUs:
        # run_one uses start_new_session=True, so the children survive our death (2026-12-23).
        for p, *_ in list(running.values()):
            if p.poll() is None:
                kill_trainer(p)
    atexit.register(_reap_children)
    for _sig in (signal.SIGTERM, signal.SIGHUP):
        try:
            signal.signal(_sig, lambda s, f: (print(f"[orch] got signal {s}; killing trainers", flush=True),
                                               _reap_children(), sys.exit(143)))
        except (ValueError, OSError):
            pass
    print(f"[orch] {len(queue)} candidates, gpus={gpus}, per-run {args.per_run_gpu_hours} GPU-h, "
          f"total {args.total_gpu_hours} GPU-h", flush=True)
    if args.dry_run:
        for c in queue:
            print(" ", c["name"], c["config_path"])
        return

    while queue or running:
        for g in list(running):
            p, out_dir, logf, cand, start = running[g]
            rc = p.poll()
            if rc is None:
                if time.time() - start > budget_s + 900:
                    print(f"[orch] {cand['name']} over budget, killing", flush=True)
                    kill_trainer(p)
                    rc = -9
                else:
                    continue
            logf.close()
            gh = (time.time() - start) / 3600
            rp = os.path.join(out_dir, "result.json")
            res = {}
            if os.path.exists(rp):
                with open(rp) as f:
                    res = json.load(f)
            else:
                res = {"error": "no result.json", "rc": rc}
            if "gpu_hours" not in res or res["gpu_hours"] is None:
                res["gpu_hours"] = gh
            res["orch_gpu"] = g
            res["orch_rc"] = rc
            with open(rp, "w") as f:
                json.dump(res, f, indent=2)
            print(f"[orch] done {cand['name']} rc={rc} loss={res.get('final_val_loss')} "
                  f"tok/s={round(res.get('tok_per_s') or 0)} mfu={round((res.get('mfu') or 0)*100, 1)}% "
                  f"killed={res.get('killed')} gh={res['gpu_hours']:.2f}", flush=True)
            # a non-finite blow-up in the first minutes is treated as transient (e.g. corrupt
            # compile cache): retry once with a fresh process before giving up on the candidate
            if res.get("nan_abort") and res.get("tokens", 0) < 10_000_000 and retries.get(cand["name"], 0) < 1:
                retries[cand["name"]] = retries.get(cand["name"], 0) + 1
                print(f"[orch] {cand['name']} nan-aborted early; requeueing once", flush=True)
                queue.insert(0, cand)
            # an OOM within the first 10M tokens with <1 GB headroom is usually the neighbour's
            # lingering VRAM, not the candidate itself: retry once after a clean memory wait
            elif (rc not in (0, None) and res.get("tokens", 0) < 10_000_000
                  and retries.get(cand["name"], 0) < 1):
                try:
                    with open(os.path.join(out_dir, "stdout.log")) as f:
                        oom = "OutOfMemoryError" in f.read()
                except Exception:
                    oom = False
                if oom:
                    retries[cand["name"]] = retries.get(cand["name"], 0) + 1
                    print(f"[orch] {cand['name']} OOM'd early; requeueing once after VRAM wait", flush=True)
                    queue.insert(0, cand)
            # a corrupt inductor cache (GPU hang mid-compile) kills the run before the first step
            # with an InductorError; wipe that candidate's cache dir and retry once from cold
            elif (rc not in (0, None) and retries.get(cand["name"], 0) < 1
                  and compile_cache_poisoned(out_dir, rc, time.time() - start)):
                retries[cand["name"]] = retries.get(cand["name"], 0) + 1
                shutil.rmtree(compile_cache_dir(cand), ignore_errors=True)
                print(f"[orch] {cand['name']} died on a corrupt compile cache; wiped it, requeueing once",
                      flush=True)
                queue.insert(0, cand)
            del running[g]

        while queue and len(running) < len(gpus):
            used = gpu_hours_used(args.results) + sum((time.time() - s) / 3600 for (_, _, _, _, s) in running.values())
            if used + args.per_run_gpu_hours > args.total_gpu_hours + 1e-6:
                print(f"[orch] total budget exhausted ({used:.2f}/{args.total_gpu_hours} GPU-h)", flush=True)
                queue = []
                break
            free = [g for g in gpus if g not in running]
            g = free[0]
            c = queue.pop(0)
            waited = wait_gpu_free(g)
            if waited > 0:
                print(f"[orch] waited {waited:.0f}s for gpu{g} VRAM release", flush=True)
            waited = wait_disk_free()
            if waited > 0:
                print(f"[orch] waited {waited:.0f}s for disk space ({disk_free_gb(ROOT):.1f}G free)", flush=True)
            p, out_dir, logf = run_one(c, g, args.results, budget_s, args.target_loss, extra, args.target_loss_file)
            running[g] = (p, out_dir, logf, c, time.time())
            print(f"[orch] launch {c['name']} on gpu{g}  (used {used:.2f} GPU-h)", flush=True)
        time.sleep(5)

    print(f"[orch] ALL DONE wall={(time.time()-t0)/3600:.2f}h GPU-h={gpu_hours_used(args.results):.2f}", flush=True)


if __name__ == "__main__":
    main()
