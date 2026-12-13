"""plot_k_choice.py - how many clusters? The curves behind the choice of K for one VAE run.

    python plot_k_choice.py runs/vae_ar            # -> runs/vae_ar/k_choice.png

Reads cluster.json (cluster_latent.py), aggregate numbers only:
  A  k-means: gap statistic per K with +- s (PRIMARY, the rule tested in the simulation:
     smallest K with gap(K) >= gap(K+1) - s(K+1)); the chosen K is marked
  B  GMM: BIC per K (the analogue of the HMM's BIC curve; NOT used to choose K - in the
     simulation BIC over-split on the VAE latent space)
"""
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

run = Path(sys.argv[1] if len(sys.argv) > 1 else "runs/vae_ar")
c = json.loads((run / "cluster.json").read_text())
km = c["kmeans"]
gap, s = np.array(km["gap"]), np.array(km["s"])
K = np.arange(1, len(gap) + 1)
bic = np.array([r["BIC"] for r in c["bic"]], dtype=float)

fig, ax = plt.subplots(1, 2, figsize=(10, 3.8), constrained_layout=True)
a = ax[0]
a.errorbar(K, gap, yerr=s, fmt="o-", color="#08519c", capsize=4)
a.axvline(km["K_gap"], color="#d94801", ls="--", lw=1.5)
a.text(km["K_gap"] + 0.08, a.get_ylim()[0] + 0.05 * np.ptp(a.get_ylim()), f"chosen K = {km['K_gap']}",
       color="#d94801", fontsize=9)
a.set(xlabel="number of clusters K", ylabel="gap statistic (+- s)", xticks=K,
      title="A  k-means: gap statistic (primary)")
a = ax[1]
a.plot(K, bic, "o-", color="#666666")
a.axvline(c["K_bic"], color="#666666", ls=":", lw=1)
a.set(xlabel="number of clusters K", ylabel="BIC (lower = better)", xticks=K,
      title=f"B  GMM: BIC (comparison only; min at K = {c['K_bic']})")
for x in ax:
    x.spines[["top", "right"]].set_visible(False)
fig.suptitle(f"{run.name}: {len(c['active'])} active latent dimensions, {c.get('n', '')}".rstrip(", "), fontsize=10)
out = run / "k_choice.png"
fig.savefig(out, dpi=150)
print("written:", out)
print("K      :", K.tolist())
print("gap    :", np.round(gap, 3).tolist())
print("s      :", np.round(s, 3).tolist())
print("gap(K) - [gap(K+1) - s(K+1)] :", np.round(gap[:-1] - (gap[1:] - s[1:]), 3).tolist(), "(>= 0 -> stop)")
print("BIC    :", np.round(bic, 1).tolist())
