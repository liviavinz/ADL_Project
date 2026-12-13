"""plot_vae_hmm_map.py - where the HMM K = 4 subtypes lie in the VAE latent space, and how VAE K = 2 cuts them (10 Dec)

Three panels:
  (a) VAE latent space (first two principal components of mu, active dimensions), coloured by VAE K = 2
  (b) the SAME points, coloured by HMM K = 4 (modal class)
  (c) per HMM subtype: % of its patients in VAE low / high burden (stacked bar, n on top)
Reading: if K = 2 only merged HMM subtypes, each colour in (b) would sit on one side of the split in (a) and each bar
in (c) would be ~0% or ~100%. Bars in between = VAE K = 2 cuts ACROSS the HMM subtypes (another axis: burden).

Inputs: <run>/latent.csv (mu_*), <run>/clusters.csv, <run>/metrics.json (kl_dim -> active dims), hmm_classes.csv
Usage (Code/VAE_model):
  python3 plot_vae_hmm_map.py --run runs/vae_ar --hmm hmm_classes.csv
  options: --labels "persistent,coma-alternating,resolving,relapsing"  --out runs/vae_ar/fig_vae_hmm_map.png
           --vae-col <column of clusters.csv>  --hmm-col <column of hmm_classes.csv>   (if not found automatically)
Panel (a)/(b) shows one point per patient (latent coordinates only, no IDs, no clinical values): check the
hospital's export rules before taking it out. Panel (c) is aggregate. --bars-only writes (c) alone.
"""
import argparse, json, re
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

a = argparse.ArgumentParser()
a.add_argument("--run", default="runs/vae_ar")
a.add_argument("--hmm", default="hmm_classes.csv")
a.add_argument("--labels", default="persistent,coma-alternating,resolving,relapsing")
a.add_argument("--vae-col", default=""); a.add_argument("--hmm-col", default="")
a.add_argument("--out", default="")
a.add_argument("--bars-only", action="store_true")
a.add_argument("--seed", type=int, default=1)
args = a.parse_args()
run = Path(args.run); out = Path(args.out) if args.out else run / "fig_vae_hmm_map.png"
LABS = [s.strip() for s in args.labels.split(",")]

def id_col(df):
    for c in ("PatientID", "patient_id", "id", "ID"):
        if c in df.columns: return c
    raise SystemExit(f"no PatientID column in {list(df.columns)}")

def pick(df, given, patterns, what):
    if given:
        if given not in df.columns: raise SystemExit(f"{given} not in {list(df.columns)}")
        return given
    for p in patterns:
        hit = [c for c in df.columns if re.search(p, c, re.I)]
        if len(hit) == 1: return hit[0]
    raise SystemExit(f"cannot find the {what} column in {list(df.columns)}: set it with the option")

lat = pd.read_csv(run / "latent.csv"); cl = pd.read_csv(run / "clusters.csv"); hm = pd.read_csv(args.hmm)
vcol = pick(cl, args.vae_col, [r"k.?means.*k?2$", r"^k2$"], "VAE K = 2")
hcol = pick(hm, args.hmm_col, [r"k4", r"^class$", r"hmm", r"subtype"], "HMM K = 4")
print(f"VAE column: {vcol} | HMM column: {hcol}")
for d in (lat, cl, hm): d["_id"] = d[id_col(d)].astype(str)
df = (lat.merge(cl[["_id", vcol]], on="_id").merge(hm[["_id", hcol]], on="_id"))
print(f"{len(df)} patients in latent, clusters and HMM classes")

# VAE groups: 0/1 or 1/2 -> 1/2; name low / high burden by the HMM persistent + relapsing share (as cross_f05.R)
v = df[vcol].astype(int); v = v - v.min() + 1; df["vae"] = v
h = df[hcol]
if h.dtype == object and not h.astype(str).str.fullmatch(r"\d+").all():   # text labels
    df["hmm"] = pd.Categorical(h, categories=[l for l in LABS if l in set(h)] or sorted(h.unique()))
else:
    h = h.astype(int); h = h - h.min() + 1
    df["hmm"] = pd.Categorical([LABS[i - 1] if i <= len(LABS) else f"subtype {i}" for i in h], categories=LABS)
burden = df.groupby("vae")["hmm"].apply(lambda s: np.mean(s.isin(["persistent", "relapsing"])))
hi = int(burden.idxmax()); VAE_LAB = {hi: "VAE high burden", 3 - hi: "VAE low burden"}
df["vae_lab"] = df["vae"].map(VAE_LAB)

HMM_COL = dict(zip(LABS, ["#8e44ad", "#7f8c8d", "#16a085", "#e67e22"]))
VAE_COL = {"VAE low burden": "#5dade2", "VAE high burden": "#a93226"}

# (c) shares
tab = pd.crosstab(df["hmm"], df["vae_lab"])
tab = tab[[c for c in ("VAE low burden", "VAE high burden") if c in tab.columns]]
pct = 100 * tab.div(tab.sum(axis=1), axis=0)
print("\n% of each HMM subtype in the VAE groups:\n", pct.round(0).astype(int).assign(n=tab.sum(axis=1)).to_string())

def bars(ax):
    left = np.zeros(len(pct))
    for c in pct.columns:
        ax.barh(pct.index.astype(str), pct[c], left=left, color=VAE_COL[c], label=c, height=.6)
        for i, (l, w) in enumerate(zip(left, pct[c])):
            if w >= 8: ax.text(l + w / 2, i, f"{w:.0f}%", ha="center", va="center", color="white", fontsize=8)
        left += pct[c].values
    for i, n in enumerate(tab.sum(axis=1)):
        ax.text(101, i, f"n={n}", va="center", fontsize=7, color="grey")
    ax.set_xlim(0, 112); ax.invert_yaxis(); ax.set_xlabel("% of the HMM subtype")
    ax.legend(fontsize=7, frameon=False, loc="lower center", bbox_to_anchor=(.45, 1.0), ncol=2)
    for s in ("top", "right"): ax.spines[s].set_visible(False)

if args.bars_only:
    fig, ax = plt.subplots(figsize=(5.2, 2.8)); bars(ax); ax.set_title("HMM K = 4 subtypes split by VAE K = 2", fontsize=10, loc="left", pad=22)
    fig.tight_layout(); fig.savefig(out, dpi=200); print("written:", out); raise SystemExit

# active dimensions (KL > 0.01 as cluster_latent.py) -> PCA to 2D
mu_cols = [c for c in lat.columns if c.startswith("mu_")]
act = mu_cols
m = run / "metrics.json"
if m.exists():
    kl = json.loads(m.read_text()).get("val", {}).get("kl_dim")
    if kl and len(kl) == len(mu_cols): act = [c for c, k in zip(mu_cols, kl) if k > 0.01]
X = df[act].values; X = X - X.mean(0)
U, S, Vt = np.linalg.svd(X, full_matrices=False); P = X @ Vt[:2].T; ev = S ** 2 / np.sum(S ** 2)
print(f"active dims {len(act)}; PC1 {100 * ev[0]:.0f}%, PC2 {100 * ev[1]:.0f}% of the variance")
order = np.random.default_rng(args.seed).permutation(len(df))   # random drawing order: no colour hides another

fig = plt.figure(figsize=(13, 4.2)); gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.05])
axs = [fig.add_subplot(gs[0, i]) for i in range(3)]
for ax, col, cmap, title in ((axs[0], "vae_lab", VAE_COL, "(a) coloured by VAE K = 2"),
                             (axs[1], "hmm", HMM_COL, "(b) same points, coloured by HMM K = 4")):
    c = df[col].astype(str).map(cmap).values
    ax.scatter(P[order, 0], P[order, 1], c=c[order], s=4, alpha=.5, linewidths=0)
    for k, v in cmap.items():
        ax.scatter([], [], c=v, s=20, label=k)
    ax.legend(fontsize=7, frameon=False, markerscale=1, loc="best")
    ax.set_xlabel(f"PC1 ({100 * ev[0]:.0f}%)"); ax.set_ylabel(f"PC2 ({100 * ev[1]:.0f}%)")
    ax.set_title(title, fontsize=10, loc="left"); ax.set_xticks([]); ax.set_yticks([])
bars(axs[2]); axs[2].set_title("(c) each HMM subtype split by VAE K = 2", fontsize=10, loc="left", pad=22)
fig.tight_layout(); fig.savefig(out, dpi=200); print("written:", out)