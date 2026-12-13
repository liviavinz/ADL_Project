"""test_bucketing.py - padding with and without bucketing, on fake lengths shaped like the cohort
(3,024 patients, median about 19 bins, max 126, a spike of patients at the 126 cap)."""
import numpy as np
import torch
from torch.utils.data import DataLoader
import bin_tokens as bt

rng = np.random.default_rng(1)
n = 3024
L = np.clip(np.round(rng.lognormal(np.log(19), 0.9, n)), 1, 126).astype(int)
L[rng.choice(n, 160, replace=False)] = 126            # patients still in the ICU at 6 weeks
print(f"fake lengths: median {np.median(L):.0f}, max {L.max()}, at cap {np.sum(L == 126)}")

B = 32
rand = [list(range(i, min(i + B, n))) for i in range(0, n, B)]
rand = [list(np.random.default_rng(0).permutation(n)[b]) for b in rand]
print(f"\npadding, random batches            : {bt.padding_share(rand, L):.0%}")
for pb in (2, 4, 8, 16, 95):
    s = bt.BucketBatchSampler(L, batch_size=B, pool_batches=pb, seed=0)
    bs = s.batches()
    s.set_epoch(1); bs1 = s.batches()
    same = len({tuple(sorted(b)) for b in bs} & {tuple(sorted(b)) for b in bs1}) / len(bs)
    print(f"padding, bucketing pool = {pb:2d} batches: {bt.padding_share(bs, L):.0%}   "
          f"| same batches in epoch 1 and 2: {same:.0%}")

# checks: every patient exactly once per epoch, len() correct, new batches each epoch
s = bt.BucketBatchSampler(L, batch_size=B, pool_batches=8, seed=0)
for ep in range(3):
    s.set_epoch(ep)
    bs = list(s)
    flat = sorted(i for b in bs for i in b)
    assert flat == list(range(n)), "every patient once"
    assert len(bs) == len(s), "len()"
    assert all(len(b) <= B for b in bs)
print("\nevery patient exactly once per epoch, len() correct")

# with the real Dataset + DataLoader (test grid, 3 patients)
ds = bt.GridDataset(bt.read_grid("test_grid.csv"))
dl = DataLoader(ds, batch_sampler=bt.BucketBatchSampler(ds.lengths, batch_size=2, seed=0),
                collate_fn=bt.collate)
for b in dl:
    print("batch:", b["patient_id"], "lengths", b["pad_mask"].sum(1).tolist(), "-> padded to", b["cons"].shape[1])
print("all checks passed")
