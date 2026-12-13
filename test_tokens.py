"""test_tokens.py - checks the tokenization on test_grid.csv (run make_test_data.py first)."""
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
import bin_tokens as bt

pd.set_option("display.width", 250, "display.max_columns", 30)

# 1. read + checks
df = bt.read_grid("test_grid.csv")
print(f"read: {df.PatientID.nunique()} patients, {len(df)} bins\n")

# 2. every column once NA: which NA are accepted, which are refused?
print("NA in one row of each column:")
for c in df.columns:
    d = df.copy()
    d[c] = d[c].astype(object)
    d.loc[3, c] = np.nan                   # row 3 = P1 bin 4 (an arousable bin)
    try:
        bt.read_grid(d)
        print(f"  {c:10s} accepted")
    except ValueError as e:
        print(f"  {c:10s} refused -> {str(e)[:70]}")

# 3. other broken tables must be refused
broken = {
    "gap in bins":        lambda d: d.drop(index=4),
    "duplicated bin":     lambda d: pd.concat([d, d.iloc[[0]]]),
    "unknown cons '-4'":  lambda d: d.assign(cons=d.cons.where(d.index != 3, "-4")),
    "item value 2":       lambda d: d.assign(item2=d.item2.where(d.index != 3, 2)),
    "coma bin with item": lambda d: d.assign(item2=d.item2.where(d.index != 0, 1)),
    "exposure = 1":       lambda d: d.assign(e_ass_sdv=d.e_ass_sdv.where(d.index != 0, 1.0)),
    "v_air = 0.5":        lambda d: d.assign(v_air=d.v_air.where(d.index != 0, 0.5)),
}
print("\nbroken tables:")
for name, f in broken.items():
    try:
        bt.read_grid(f(df.copy()))
        print(f"  {name:20s} NOT refused  <-- problem")
    except ValueError:
        print(f"  {name:20s} refused")

# 4. tokens of P1, back to text
ds = bt.GridDataset(df)
print("\nP1 as tokens (decoded):")
print(bt.decode(ds.seqs[ds.ids.index("P1")]).drop(columns=bt.EXPO[1:5]).to_string(index=False))
print("\nP1 as integers (what the model gets):")
s = ds.seqs[ds.ids.index("P1")]
print("cons :", s["cons"].tolist())
print("kind :", s["kind"].tolist())
print("items (bins 4-5):", s["items"][3:5].tolist())

# 5. every token of the vocabularies is in the test data (except <pad>, <mask>)
seen = lambda key: set(torch.cat([q[key].flatten() for q in ds.seqs]).tolist())
for key, vocab in [("cons", bt.CONS_VOCAB), ("items", bt.ITEM_VOCAB), ("kind", bt.KIND_VOCAB)]:
    missing = [vocab[i] for i in range(2, len(vocab)) if i not in seen(key)]
    print(f"{key:5s}: all tokens present" if not missing else f"{key}: MISSING {missing}")
for j, c in enumerate(bt.ITEMS):        # each item: absent, present, not assessable
    v = set(torch.cat([q["items"][:, j] for q in ds.seqs]).tolist())
    assert {bt.ITEM_ID[t] for t in ("absent", "present", "not_assessable", "not_applicable")} <= v, c

# 6. batch + embedding
dl = DataLoader(ds, batch_size=3, collate_fn=bt.collate)
b = next(iter(dl))
print("\nbatch:", {k: tuple(v.shape) for k, v in b.items() if torch.is_tensor(v)})
print("real bins per patient:", dict(zip(b["patient_id"], b["pad_mask"].sum(1).tolist())))
torch.manual_seed(0)
emb = bt.BinEmbedding(d=64)
h = emb(b)
print("embedding out:", tuple(h.shape), "| parameters:", sum(p.numel() for p in emb.parameters()))
assert h.shape == (3, 126, 64)
assert torch.all(h[~b["pad_mask"]] == 0), "padded bins must be 0"
assert torch.isfinite(h).all()
print("\nall checks passed")
