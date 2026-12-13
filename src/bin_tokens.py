"""bin_tokens.py - step 1 of the pretraining: turn the grid into tokens.

One token = one 8-hour bin of one patient.
A patient = a sequence of L <= 126 tokens.
A batch = B patients, padded to the longest patient in the batch; attention only runs
along the bins of ONE patient (never across patients).

Per bin we store (integers = indices into a vocabulary, floats = covariates):
    cons   [L]     long   index into CONS_VOCAB
    items  [L, 7]  long   index into ITEM_VOCAB, one per ICDSC item 2-8
    kind   [L]     long   index into KIND_VOCAB - metadata only (which bins can be masked),
                          NOT a model input: it is a function of cons + items
    cov    [L, 5]  float  5 exposures x = S/(1+S) in [0, 1)
    air    [L]     long   v_air: 0 = no airway / not relevant, 1 = airway preventing speech
    pos    [L]     long   bin number 1..126 (0 = padding)
    shift  [L]     long   shift of the day 1..3 (0 = padding / unknown), needs column `idx`

BinEmbedding turns this into one vector of size d per bin:  [B, L, d].
Masking (pretraining) is NOT done here: the tokens kept here are also the targets.
"""
import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset

ITEMS = [f"item{j}" for j in range(2, 9)]
EXPO = ["e_ass_sdv", "e_ass_opi", "e_ass_bzd", "e_ass_ap", "e_ass_a2"]
COVS = EXPO + ["v_air"]
RASS_GROUPS = ["<=-3", "-2", "-1", "0", "+1", "+2", ">=+3"]       # cons_cats in calib.R
H_BINS = 126

# Sensitivity (12 Dec): EXPO_LOG=1 in the environment -> the three classes that can cause coma enter the model as
# log(1 + S) = -log(1 - x) instead of x = S/(1+S), as in the HMM. Read once at import, so pretraining, VAE training
# and clustering all see the same input without changes to their scripts. Default: off (x for all five, primary runs).
EXPO_LOG = os.environ.get("EXPO_LOG", "0") == "1"
LOG_EXPO = ["e_ass_sdv", "e_ass_opi", "e_ass_bzd"]

# special tokens first (as in BERT): 0 = padding, 1 = [MASK]
PAD, MASK = 0, 1
CONS_VOCAB = ["<pad>", "<mask>", "no_rass", "coma"] + RASS_GROUPS   # 11 tokens
ITEM_VOCAB = ["<pad>", "<mask>", "not_applicable", "not_assessable", "absent", "present"]
KIND_VOCAB = ["<pad>", "<mask>", "empty", "coma", "rass_only", "arousable"]
CONS_ID = {t: i for i, t in enumerate(CONS_VOCAB)}
ITEM_ID = {t: i for i, t in enumerate(ITEM_VOCAB)}
KIND_ID = {t: i for i, t in enumerate(KIND_VOCAB)}


# ---------------------------------------------------------------------------
# 1. Read and check the grid (same rules as the checks in model_data.R)
# ---------------------------------------------------------------------------
def read_grid(path_or_df):
    """Read the CSV written by model_data.R (or take a DataFrame) and check it.
    NA is allowed only where it means something: cons (no RASS / empty) and items."""
    if isinstance(path_or_df, pd.DataFrame):
        df = path_or_df.copy()
    else:   # cons stays text: "0", "-2", "+1" are RASS groups, not numbers
        df = pd.read_csv(path_or_df, dtype={"cons": str, "PatientID": str},
                         na_values=["NA", ""], keep_default_na=False)
    need = ["PatientID", "bin", "cons"] + ITEMS + COVS
    miss = [c for c in need if c not in df.columns]
    if miss:
        raise ValueError(f"columns missing: {miss}")

    err = []
    for c in ["PatientID", "bin"] + COVS + (["idx"] if "idx" in df.columns else []):
        n = int(df[c].isna().sum())
        if n:
            err.append(f"{c}: {n} NA (not allowed)")
    if err:
        raise ValueError("; ".join(err))

    df["bin"] = df["bin"].astype(int)
    df = df.sort_values(["PatientID", "bin"], kind="stable").reset_index(drop=True)
    if df.duplicated(["PatientID", "bin"]).any():
        err.append("duplicated PatientID x bin")
    g = df.groupby("PatientID")["bin"]
    ok_bins = g.agg(lambda b: b.iloc[0] == 1 and (np.diff(b.values) == 1).all())
    if not ok_bins.all():
        err.append(f"bins not 1, 2, 3, ... without gaps: {list(ok_bins.index[~ok_bins])}")
    if df["bin"].max() > H_BINS:
        err.append(f"bin > {H_BINS}")

    bad_cons = set(df["cons"].dropna()) - set(["coma"] + RASS_GROUPS)
    if bad_cons:
        err.append(f"unknown cons values: {sorted(bad_cons)}")
    for c in ITEMS:
        bad = set(df[c].dropna().unique()) - {0, 1}
        if bad:
            err.append(f"{c}: values other than 0/1/NA: {sorted(bad)}")
    coma = df["cons"].eq("coma")
    if df.loc[coma, ITEMS].notna().any().any():
        err.append("coma bin with an item value")
    e = df[EXPO].to_numpy(float)
    if (e < 0).any() or (e >= 1).any():
        err.append("exposure outside [0, 1)")
    if not df["v_air"].isin([0, 1]).all():
        err.append("v_air not 0/1")
    if err:
        raise ValueError("; ".join(err))
    return df


# ---------------------------------------------------------------------------
# 2. Raw values -> token indices
# ---------------------------------------------------------------------------
def bin_kind(cons, items_row_observed):
    """kind of a bin from what was observed (model_data.R M1)."""
    if cons == "coma":
        return "coma"
    if items_row_observed:
        return "arousable"
    if isinstance(cons, str):
        return "rass_only"
    return "empty"


def expo_values(p):
    """The 5 exposures of one patient [L, 5]: x = S/(1+S), or log(1 + S) for LOG_EXPO when EXPO_LOG is on."""
    x = p[EXPO].to_numpy(np.float64, copy=True)
    if EXPO_LOG:
        j = [EXPO.index(c) for c in LOG_EXPO]
        x[:, j] = -np.log1p(-x[:, j])                    # x < 1 is checked in read_grid, so this is finite
    return x.astype(np.float32)


def encode_patient(p):
    """One patient's rows (sorted by bin) -> dict of tensors, length L."""
    L = len(p)
    it = p[ITEMS].to_numpy(float)                        # 0 / 1 / nan
    obs_any = ~np.isnan(it).all(axis=1)
    kinds = [bin_kind(c if isinstance(c, str) else None, o)
             for c, o in zip(p["cons"], obs_any)]

    cons = [CONS_ID[c] if isinstance(c, str) else CONS_ID["no_rass"] for c in p["cons"]]
    items = np.empty((L, len(ITEMS)), dtype=np.int64)
    for t, k in enumerate(kinds):
        for j in range(len(ITEMS)):
            v = it[t, j]
            if k in ("coma", "empty"):
                items[t, j] = ITEM_ID["not_applicable"]   # structurally missing
            elif np.isnan(v):
                items[t, j] = ITEM_ID["not_assessable"]   # NA in an assessed bin
            else:
                items[t, j] = ITEM_ID["present"] if v == 1 else ITEM_ID["absent"]

    out = {
        "cons":  torch.tensor(cons, dtype=torch.long),
        "items": torch.from_numpy(items),
        "kind":  torch.tensor([KIND_ID[k] for k in kinds], dtype=torch.long),
        "cov":   torch.tensor(expo_values(p)),
        "air":   torch.tensor(p["v_air"].to_numpy(np.int64)),
        "pos":   torch.tensor(p["bin"].to_numpy(np.int64)),
    }
    if "idx" in p.columns:                               # shift of the day: idx %% 3 -> 1..3
        out["shift"] = torch.tensor(p["idx"].to_numpy(np.int64) % 3 + 1)
    else:
        out["shift"] = torch.zeros(L, dtype=torch.long)  # unknown
    return out


class GridDataset(Dataset):
    """One item = one patient (a sequence of bins)."""
    def __init__(self, df):
        if EXPO_LOG:
            print("bin_tokens: EXPO_LOG=1 -> log(1 + S) for", ", ".join(LOG_EXPO), "(sensitivity input)")
        self.ids, self.seqs = [], []
        for pid, p in df.groupby("PatientID", sort=True):
            self.ids.append(pid)
            self.seqs.append(encode_patient(p))

    def __len__(self):
        return len(self.seqs)

    @property
    def lengths(self):                   # number of bins per patient (for bucketing)
        return [len(s["cons"]) for s in self.seqs]

    def __getitem__(self, i):
        return {"patient_id": self.ids[i], **self.seqs[i]}


def collate(batch):
    """Pad B patients to the longest one in the batch. pad_mask: True = real bin."""
    B = len(batch)
    Lmax = max(len(b["cons"]) for b in batch)
    out = {
        "cons":  torch.full((B, Lmax), PAD, dtype=torch.long),
        "items": torch.full((B, Lmax, len(ITEMS)), PAD, dtype=torch.long),
        "kind":  torch.full((B, Lmax), PAD, dtype=torch.long),
        "cov":   torch.zeros((B, Lmax, len(EXPO))),
        "air":   torch.zeros((B, Lmax), dtype=torch.long),
        "pos":   torch.zeros((B, Lmax), dtype=torch.long),
        "shift": torch.zeros((B, Lmax), dtype=torch.long),
        "pad_mask": torch.zeros((B, Lmax), dtype=torch.bool),
        "patient_id": [b["patient_id"] for b in batch],
    }
    for i, b in enumerate(batch):
        L = len(b["cons"])
        for k in ("cons", "items", "kind", "cov", "air", "pos", "shift"):
            out[k][i, :L] = b[k]
        out["pad_mask"][i, :L] = True
    return out


# ---------------------------------------------------------------------------
# 3. Tokens -> vectors (the first layer of the encoder)
# ---------------------------------------------------------------------------
class BinEmbedding(nn.Module):
    """h_t = E_cons[cons] + sum_j E_item_j[item_j] + E_air[v_air] + W_cov cov
             + E_pos[bin] + E_shift[shift]            -> LayerNorm -> [B, L, d]"""
    def __init__(self, d=64):
        super().__init__()
        n_it = len(ITEM_VOCAB)
        self.cons = nn.Embedding(len(CONS_VOCAB), d, padding_idx=PAD)
        self.items = nn.Embedding(len(ITEMS) * n_it, d)   # own table per item (item 3 'present' != item 5 'present')
        self.register_buffer("item_offset", torch.arange(len(ITEMS)) * n_it)
        self.air = nn.Embedding(2, d)                     # v_air 0 / 1: a label, own table
        self.cov = nn.Linear(len(EXPO), d)                # 5 drug numbers -> d numbers: W (d x 5) cov + b
        self.pos = nn.Embedding(H_BINS + 1, d, padding_idx=0)
        self.shift = nn.Embedding(4, d, padding_idx=0)
        self.norm = nn.LayerNorm(d)

    def forward(self, b):
        h = (self.cons(b["cons"])
             + self.items(b["items"] + self.item_offset).sum(dim=-2)   # [B, L, 7, d] -> [B, L, d]
             + self.air(b["air"])
             + self.cov(b["cov"])
             + self.pos(b["pos"])
             + self.shift(b["shift"]))
        h = self.norm(h)
        return h * b["pad_mask"].unsqueeze(-1)            # padded bins = 0


def decode(seq, n=None):
    """Tokens of one patient back to a readable table (for checking)."""
    L = len(seq["cons"]) if n is None else n
    rows = []
    for t in range(L):
        r = {"bin": int(seq["pos"][t]), "shift": int(seq["shift"][t]),
             "kind": KIND_VOCAB[seq["kind"][t]], "cons": CONS_VOCAB[seq["cons"][t]]}
        for j, c in enumerate(ITEMS):
            r[c] = ITEM_VOCAB[seq["items"][t, j]]
        for j, c in enumerate(EXPO):
            r[c] = round(float(seq["cov"][t, j]), 2)
        r["v_air"] = int(seq["air"][t])
        rows.append(r)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 4. Bucketing: batches of patients with similar length (less padding)
# ---------------------------------------------------------------------------
class BucketBatchSampler(torch.utils.data.Sampler):
    """Yields lists of patient indices (one list = one batch).

    Each epoch: shuffle all patients -> cut into pools of `pool_batches` batches -> sort each
    pool by length -> cut the pool into batches -> shuffle the order of all batches.
    Small pools = more randomness in which patients share a batch, more padding;
    one pool for everything = least padding, but the same batches every epoch.
    Every patient is used exactly once per epoch (the last batch may be smaller)."""
    def __init__(self, lengths, batch_size=32, pool_batches=16, shuffle=True, seed=0):
        self.lengths = np.asarray(lengths)
        self.batch_size, self.pool = batch_size, batch_size * pool_batches
        self.shuffle, self.seed, self.epoch = shuffle, seed, 0

    def set_epoch(self, epoch):           # call at the start of each epoch: new batches
        self.epoch = epoch

    def batches(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        idx = rng.permutation(len(self.lengths)) if self.shuffle else np.arange(len(self.lengths))
        out = []
        for s in range(0, len(idx), self.pool):
            pool = idx[s:s + self.pool]
            pool = pool[np.argsort(self.lengths[pool], kind="stable")]
            out += [pool[i:i + self.batch_size].tolist() for i in range(0, len(pool), self.batch_size)]
        if self.shuffle:
            out = [out[i] for i in rng.permutation(len(out))]
        return out

    def __iter__(self):
        return iter(self.batches())

    def __len__(self):
        n, p, b = len(self.lengths), self.pool, self.batch_size
        return sum(-(-min(p, n - s) // b) for s in range(0, n, p))


def padding_share(batches, lengths):
    """Share of padded positions over all batches (0 = no padding)."""
    lengths = np.asarray(lengths)
    real = sum(lengths[b].sum() for b in batches)
    total = sum(len(b) * lengths[b].max() for b in batches)
    return 1 - real / total