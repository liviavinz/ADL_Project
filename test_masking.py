"""test_masking.py - checks mask_batch() on the 3-patient test grid and on a fake cohort.
Run make_test_data.py first. No real patient data."""
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
import bin_tokens as bt
import masking as mk

ITEMS = bt.ITEMS


def fake_grid(n=400, seed=1):
    """Fake cohort in the format of model_data_real_kg.csv: skewed lengths, runs of
    coma / arousable / empty bins, some RASS missing, some items not assessable."""
    rng = np.random.default_rng(seed)
    rows = []
    for p in range(n):
        L = int(np.clip(round(rng.lognormal(np.log(19), 0.9)), 1, 126))
        state = rng.choice(["coma", "arousable", "empty"], p=[.3, .5, .2])
        for b in range(1, L + 1):
            if rng.random() > 0.7:                       # change state now and then (runs)
                state = rng.choice(["coma", "arousable", "rass_only", "empty"], p=[.2, .5, .05, .25])
            r = {"PatientID": f"F{p:04d}", "bin": b, "idx": 60000 + p + b - 1}
            if state == "coma":
                r["cons"] = "coma"; r.update({c: np.nan for c in ITEMS})
            elif state == "empty":
                r["cons"] = np.nan; r.update({c: np.nan for c in ITEMS})
            elif state == "rass_only":
                r["cons"] = rng.choice(bt.RASS_GROUPS); r.update({c: np.nan for c in ITEMS})
            else:
                r["cons"] = rng.choice(bt.RASS_GROUPS) if rng.random() > 0.04 else np.nan
                r.update({c: (np.nan if rng.random() < 0.1 else float(rng.random() < 0.4)) for c in ITEMS})
                if all(np.isnan(r[c]) for c in ITEMS):
                    r["item2"] = 1.0
            on = state != "empty"
            for c in bt.EXPO:
                r[c] = round(rng.random() * 0.9, 2) if on and rng.random() < 0.4 else 0.0
            r["v_air"] = int(state == "arousable" and rng.random() < 0.15)
            rows.append(r)
    return pd.DataFrame(rows)


def check_rules(batch, masked, info):
    """The rules every masked batch must follow."""
    obs = batch["pad_mask"] & torch.isin(batch["kind"], torch.tensor(mk.OBSERVED_KINDS))
    hid_c = masked["cons"] == bt.MASK
    hid_i = masked["items"] == bt.MASK
    any_hidden = hid_c | hid_i.any(-1)
    assert torch.all(any_hidden == info["bin_masked"]), "bin_masked = some field hidden"
    assert not (any_hidden & ~obs).any(), "only observed bins are masked (never empty, never padding)"
    # unmasked fields unchanged; context never touched; input batch not changed
    assert torch.equal(masked["cons"][~hid_c], batch["cons"][~hid_c])
    assert torch.equal(masked["items"][~hid_i], batch["items"][~hid_i])
    for k in ("cov", "air", "pos", "shift", "pad_mask", "kind"):
        assert torch.equal(masked[k], batch[k]), f"{k} must not change"
    assert not (batch["cons"] == bt.MASK).any() and not (batch["items"] == bt.MASK).any(), "input batch untouched"
    # whole bins: cons + all 7 items hidden together
    whole = info["bin_masked"] & ~info["field_bin"]
    assert torch.all(hid_c[whole]) and torch.all(hid_i[whole]), "whole bin = everything hidden"
    # coma bins are never field-masked
    assert not (info["field_bin"] & (batch["kind"] == bt.KIND_ID["coma"])).any()
    # loss only on hidden fields with a real value; targets = the original values
    assert not (info["cons_loss"] & ~hid_c).any() and not (info["item_loss"] & ~hid_i).any()
    assert torch.all(batch["cons"][info["cons_loss"]] >= bt.CONS_ID["coma"]), "no_rass is not a target"
    it = batch["items"][info["item_loss"]]
    assert torch.all((it == mk.ABSENT) | (it == mk.PRESENT)), "not assessable / not applicable are not targets"
    assert torch.equal(info["cons_target"][info["cons_loss"]] + mk.CONS_FIRST, batch["cons"][info["cons_loss"]])
    assert torch.equal(info["item_target"][info["item_loss"]], (it == mk.PRESENT).float())
    assert info["cons_target"][info["cons_loss"]].max() < mk.N_CONS_CLASSES


# ---- 1. test grid: one masked batch, shown ---------------------------------------
ds = bt.GridDataset(bt.read_grid("test_grid.csv"))
batch = bt.collate([ds[i] for i in range(len(ds))])
g = torch.Generator().manual_seed(3)
masked, info = mk.mask_batch(batch, p_mask=0.3, generator=g)
check_rules(batch, masked, info)
i = batch["patient_id"].index("P1")
L = int(batch["pad_mask"][i].sum())
show = pd.DataFrame({
    "bin": batch["pos"][i, :L].tolist(),
    "kind": [bt.KIND_VOCAB[k] for k in batch["kind"][i, :L]],
    "cons before": [bt.CONS_VOCAB[c] for c in batch["cons"][i, :L]],
    "cons after": [bt.CONS_VOCAB[c] for c in masked["cons"][i, :L]],
    "items after (2..8)": [" ".join("M" if v == bt.MASK else {2: "-", 3: "na", 4: "0", 5: "1"}[int(v)]
                                    for v in masked["items"][i, t]) for t in range(L)],
    "in loss": ["cons" * bool(info["cons_loss"][i, t]) + f" {int(info['item_loss'][i, t].sum())} items"
                if info["bin_masked"][i, t] else "" for t in range(L)],
})
print("P1, 30% of observed bins masked (M = <mask>, - = not applicable, na = not assessable):")
print(show.to_string(index=False))

# ---- 2. fake cohort: rules over many batches, rate, spans --------------------------
fdf = bt.read_grid(fake_grid())
fds = bt.GridDataset(fdf)
dl = DataLoader(fds, batch_sampler=bt.BucketBatchSampler(fds.lengths, batch_size=32, seed=0),
                collate_fn=bt.collate)
g = torch.Generator().manual_seed(0)
n_obs = n_mask = 0
run_lengths = []
for rep in range(5):
    for b in dl:
        m, inf = mk.mask_batch(b, generator=g)
        check_rules(b, m, inf)
        obs = b["pad_mask"] & torch.isin(b["kind"], torch.tensor(mk.OBSERVED_KINDS))
        n_obs += int(obs.sum()); n_mask += int(inf["bin_masked"].sum())
        for row in inf["bin_masked"].int().tolist():      # runs of consecutive masked grid bins
            r = 0
            for v in row + [0]:
                if v: r += 1
                elif r: run_lengths.append(r); r = 0
print(f"\nfake cohort ({len(fds)} patients, {n_obs // 5} observed bins), 5 passes: all rules hold")
print(f"masked share of observed bins: {n_mask / n_obs:.3f} (target 0.20)")
rl = np.array(run_lengths)
print("runs of consecutive masked bins:", {k: f"{np.mean(rl == k):.0%}" for k in range(1, 5)},
      f">=5: {np.mean(rl >= 5):.0%}")

# ---- 3. field mode ----------------------------------------------------------------
g = torch.Generator().manual_seed(0)
n_ar = n_field = n_cons_only = 0
for b in dl:
    m, inf = mk.mask_batch(b, p_field=0.3, generator=g)
    check_rules(b, m, inf)
    ar = inf["bin_masked"] & (b["kind"] == bt.KIND_ID["arousable"])
    n_ar += int(ar.sum()); n_field += int(inf["field_bin"].sum())
    n_cons_only += int((inf["field_bin"] & (m["cons"] == bt.MASK)).sum())
print(f"\nfield mode p_field = 0.3: {n_field / n_ar:.2f} of the masked arousable bins in field mode; "
      f"of these {n_cons_only / n_field:.0%} cons only, {1 - n_cons_only / n_field:.0%} 1-2 items")

# ---- 4. reproducible with a seed, new mask otherwise -------------------------------
b = next(iter(dl))
a1 = mk.mask_batch(b, generator=torch.Generator().manual_seed(7))[1]["bin_masked"]
a2 = mk.mask_batch(b, generator=torch.Generator().manual_seed(7))[1]["bin_masked"]
a3 = mk.mask_batch(b, generator=torch.Generator().manual_seed(8))[1]["bin_masked"]
assert torch.equal(a1, a2) and not torch.equal(a1, a3)
print("same seed -> same mask, other seed -> other mask")

# ---- 5. masked batch goes through the embedding -----------------------------------
h = bt.BinEmbedding(d=64)(mk.mask_batch(b, generator=g)[0])
assert h.shape[-1] == 64 and torch.isfinite(h).all()
print("masked batch -> BinEmbedding:", tuple(h.shape))
print("\nall checks passed")
