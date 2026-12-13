"""fig_phase2.py - phase 2 of the simulation benchmark: why ar, k 8, beta 1 + k-means.

    python fig_phase2.py sim_dl_summary.csv            # -> fig_phase2.png (next to the CSV)

Reads sim_dl_summary.csv (summarise_sim_dl.py, selection reps 1-5). One grid of k x beta for the ar
decoder with k-means (the clustering chosen in phase 1), three panels:
  A  correct K over ALL four worlds (the amended selection criterion), e.g. 8/20
  B  ARI at the true K, mean over the three worlds with subtypes (HMM and benchmark in the title)
  C  active latent dimensions (mean over all datasets): beta sets them, k hardly
The chosen setting is framed.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

f = Path(sys.argv[1] if len(sys.argv) > 1 else "sim_dl_summary.csv")
S = pd.read_csv(f)
hmm = S[S.method.str.startswith("shared HMM")]
S = S[S.method.str.match(r"ar k\d+ b[\d.]+ \| k-means$")].copy()
S["k"] = S.method.str.extract(r"ar k(\d+)").astype(int)
S["beta"] = S.method.str.extract(r" b([\d.]+) ").astype(float)
S["n_ok"] = S.pct_trueK * S.n / 100

ks, betas = sorted(S.k.unique()), sorted(S.beta.unique())
ok = S.groupby(["k", "beta"]).n_ok.sum().unstack()
n = S.groupby(["k", "beta"]).n.sum().unstack()
sub = S[S.world != "med_null"]
ari = sub.groupby(["k", "beta"]).ARI_trueK.mean().unstack()
act = S.groupby(["k", "beta"]).active.mean().unstack()
hmm_sub = hmm[hmm.world != "med_null"]
hmm_ari = hmm_sub.ARI_trueK.mean()
hmm_ok = (hmm.pct_trueK * hmm.n / 100).sum(); hmm_n = hmm.n.sum()
bench = sub.groupby("world").bench.first().mean()
chosen = (8, 1.0)

fig, ax = plt.subplots(1, 3, figsize=(13, 3.9), constrained_layout=True)
panels = [(ok / n * 100, "A  Correct K, all 4 worlds",
           lambda i, j: f"{ok.iloc[i, j]:.0f}/{n.iloc[i, j]:.0f}", "Blues", (0, 60)),
          (ari, f"B  ARI at the true K (HMM {hmm_ari:.2f}, benchmark {bench:.2f})",
           lambda i, j: f"{ari.iloc[i, j]:.3f}", "Greens", (0.15, 0.30)),
          (act, "C  Active latent dimensions",
           lambda i, j: f"{act.iloc[i, j]:.1f}", "Purples", (0, 6))]
for a, (M, title, lab, cmap, lim) in zip(ax, panels):
    a.imshow(M.loc[ks, betas].values, cmap=cmap, vmin=lim[0], vmax=lim[1], aspect="auto")
    for i in range(len(ks)):
        for j in range(len(betas)):
            a.text(j, i, lab(i, j), ha="center", va="center", fontsize=10)
    a.set_xticks(range(len(betas))); a.set_xticklabels([f"{b:g}" for b in betas])
    a.set_yticks(range(len(ks))); a.set_yticklabels(ks)
    a.set_xlabel("beta (KL weight)"); a.set_ylabel("k (latent size)"); a.set_title(title, fontsize=10, loc="left")
    i, j = ks.index(chosen[0]), betas.index(chosen[1])
    a.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, lw=2.5, ec="#d94801"))
fig.suptitle(f"Phase 2 (ar decoder + k-means, reps 1-5): chosen k 8, beta 1 (framed). "
             f"Shared HMM: {hmm_ok:.0f}/{hmm_n:.0f} correct K", fontsize=10)
out = f.with_name("fig_phase2.png")
fig.savefig(out, dpi=150)
print("written:", out)
print("\ncorrect K, all worlds:\n", ok.astype(int).astype(str) + "/" + n.astype(int).astype(str))
print("\nARI at the true K:\n", ari.round(3)); print("\nactive dimensions:\n", act.round(1))
