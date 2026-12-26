"""Packed token shards -> fixed-length sequences, memmapped, with deterministic order.

Tokens are laid out contiguously (BOS + T-1 tokens per sequence). Different
architectures with different context_length see the SAME token stream, so
loss-vs-tokens is comparable across candidates.
"""
from __future__ import annotations

import glob
import os
import random
from typing import Iterator

import numpy as np
import torch

from .config import ModelConfig, TrainConfig


class TokenShards:
    def __init__(self, data_dir: str, bos_id: int, context_length: int, seed: int = 0):
        self.data_dir = data_dir
        self.bos = bos_id
        self.T = context_length
        self.seed = seed
        self.shards = sorted(glob.glob(os.path.join(data_dir, "train_*.bin")))
        if not self.shards:
            raise FileNotFoundError(f"no train_*.bin in {data_dir}")
        # A shard being written by prepare_data.py exists at 0 bytes until its first flush;
        # np.memmap raises on an empty file. Such a shard carries no tokens, so skip it (the
        # trainer then simply uses the complete shards; a partial trailing shard is still
        # read, which is safe: only whole uint32 words are ever consumed).
        empty = [p for p in self.shards if os.path.getsize(p) == 0]
        if empty:
            print(f"[data] WARNING: skipping {len(empty)} empty shard(s) (prep still writing?): "
                  f"{os.path.basename(empty[-1])}", flush=True)
            self.shards = [p for p in self.shards if os.path.getsize(p) > 0]
        self.mmaps = [np.memmap(p, dtype=np.uint32, mode="r") for p in self.shards]
        self.sizes = [len(m) for m in self.mmaps]
        self.total_tokens = int(sum(self.sizes))
        # sequences per shard given the BOS shift: a sequence needs T-1 tokens after BOS
        self.seq_per_shard = [s // (self.T - 1) for s in self.sizes]
        self.total_seqs = int(sum(self.seq_per_shard))
        # fixed val
        vp = os.path.join(data_dir, "val.bin")
        self.val = np.memmap(vp, dtype=np.uint32, mode="r")
        self.val_seqs = len(self.val) // (self.T - 1)

    def _get_seq(self, shard: int, i: int) -> np.ndarray:
        """Return [T] tokens for sequence i of shard."""
        m = self.mmaps[shard]
        start = i * (self.T - 1)
        toks = m[start:start + self.T - 1]
        out = np.empty(self.T, dtype=np.int64)
        out[0] = self.bos
        out[1:] = toks.astype(np.int64)
        return out

    def val_batch(self, start: int, bs: int, device: str):
        """Fixed val batch: sequences [start, start+bs) of val.bin."""
        xs = np.stack([self._get_seq_val(start + j) for j in range(bs)])
        x = torch.from_numpy(xs).to(device, non_blocking=True)
        return x[:, :-1].contiguous(), x[:, 1:].contiguous()

    def _get_seq_val(self, i: int) -> np.ndarray:
        m = self.val
        start = i * (self.T - 1)
        toks = m[start:start + self.T - 1]
        out = np.empty(self.T, dtype=np.int64)
        out[0] = self.bos
        out[1:] = toks.astype(np.int64)
        return out

    def epoch_batches(self, batch_seqs: int, rank: int, world: int,
                      offset_seqs: int = 0) -> Iterator[torch.Tensor]:
        """Yield [batch_seqs, T] int64 tensors in a deterministic shuffled order.

        Sequences are assigned round-robin to ranks so each rank sees a disjoint
        stream; offset_seqs skips already-consumed sequences (resume support).
        """
        order = list(range(self.total_seqs))
        rng = random.Random(self.seed)
        rng.shuffle(order)
        # rank striding
        my = order[rank::world]
        if offset_seqs:
            my = my[offset_seqs:]
        buf = []
        for gi in my:
            # locate shard
            shard = 0
            while gi >= self.seq_per_shard[shard]:
                gi -= self.seq_per_shard[shard]
                shard += 1
            buf.append(self._get_seq(shard, gi))
            if len(buf) == batch_seqs:
                yield torch.from_numpy(np.stack(buf))
                buf = []

    def val_loader(self, bs: int, n_batches: int, device: str, rank: int = 0, world: int = 1):
        """Fixed val set: n_batches*bs sequences total, split across ranks."""
        total = n_batches * bs
        for b in range(n_batches):
            xs = []
            for j in range(bs):
                i = (b * bs + j) * world + rank
                if i < self.val_seqs:
                    xs.append(self._get_seq_val(i))
            if not xs:
                continue
            x = torch.from_numpy(np.stack(xs)).to(device, non_blocking=True)
            yield x[:, :-1].contiguous(), x[:, 1:].contiguous()
