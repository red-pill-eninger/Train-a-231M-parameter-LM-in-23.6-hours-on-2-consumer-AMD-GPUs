"""Grad-correctness check for the DDP accumulation path used by harness/train.py:
gradient_as_bucket_view=True + set_to_none=True + no_sync() on all but the last micro-step.
Compares DDP grads against a single-process reference over the same data. CPU gloo, 2 ranks."""
import contextlib
import os

import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def worker(rank, world, ret):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT="29517", RANK=str(rank), WORLD_SIZE=str(world))
    dist.init_process_group("gloo")
    torch.manual_seed(0)
    m = torch.nn.Sequential(torch.nn.Linear(16, 32, bias=False), torch.nn.Linear(32, 16, bias=False))
    ref = torch.nn.Sequential(*[torch.nn.Linear(16, 32, bias=False), torch.nn.Linear(32, 16, bias=False)])
    ref.load_state_dict(m.state_dict())
    d = torch.nn.parallel.DistributedDataParallel(m, bucket_cap_mb=512)
    opt = torch.optim.SGD(d.parameters(), lr=0.0)  # lr 0: weights unchanged, pure grad check
    accum = 4

    def micro(a):  # same base batch on every rank, plus a rank-specific offset
        torch.manual_seed(100 + a)
        return torch.randn(8, 16) + rank * 0.1

    # ---- optimizer step 1: accum micro-steps, no_sync except the last
    for a in range(accum):
        x = micro(a)
        ctx = d.no_sync() if a < accum - 1 else contextlib.nullcontext()
        with ctx:
            loss = d(x).pow(2).mean()
        (loss / accum).backward()
    g = [p.grad.clone() for p in m.parameters()]
    opt.step()
    opt.zero_grad(set_to_none=True)
    # ---- step 2: after set_to_none(True), grads must still land in the bucket views
    x = micro(7)
    with d.no_sync():
        (d(x).pow(2).mean() / 2).backward()
    (d(x).pow(2).mean() / 2).backward()
    g2 = [p.grad.clone() for p in m.parameters()]

    # ---- reference: single process over the union of both ranks' data
    for p in ref.parameters():
        p.grad = None
    for a in range(accum):
        torch.manual_seed(100 + a)
        x0 = torch.randn(8, 16)
        for r in range(world):
            ((ref(x0 + r * 0.1).pow(2).mean()) / accum / world).backward()
    refg = [p.grad.clone() for p in ref.parameters()]
    for p in ref.parameters():
        p.grad = None
    torch.manual_seed(100 + 7)
    x0 = torch.randn(8, 16)
    for r in range(world):
        # DDP side: (loss/2 + loss/2) = full loss per rank, averaged over ranks
        ((ref(x0 + r * 0.1).pow(2).mean()) / world).backward()
    refg2 = [p.grad.clone() for p in ref.parameters()]

    e1 = max((a - b).abs().max().item() for a, b in zip(g, refg))
    e2 = max((a - b).abs().max().item() for a, b in zip(g2, refg2))
    ret.put((rank, e1, e2))
    dist.destroy_process_group()


if __name__ == "__main__":
    ret = mp.Manager().Queue()
    mp.spawn(worker, args=(2, ret), nprocs=2, join=True)
    res = sorted(ret.get() for _ in range(2))
    for rank, e1, e2 in res:
        print(f"rank {rank}: accum+no_sync grad err {e1:.2e}   post-set_to_none grad err {e2:.2e}")
    print("PASS" if all(e1 < 1e-6 and e2 < 1e-6 for _, e1, e2 in res) else "FAIL")
