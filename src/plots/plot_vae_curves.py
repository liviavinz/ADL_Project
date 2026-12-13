
"""plot_vae_curves.py - training curves of the VAE from log.csv (written by train_vae.py each epoch), 10 Dec

Two panels, one line per run (train dashed, validation solid):
  (a) reconstruction loss per patient: train vs validation. Comparable over ALL epochs (no KL weight in it);
      train uses sampled z, validation z = mu, so validation can sit slightly below train.
  (b) KL per patient (validation) and the KL weight w (grey, right axis): annealing 0 -> 1.
Vertical lines: end of the KL annealing (dotted) and the best epoch of each run (marker on the validation curve).
The total loss is not plotted against train: during annealing the train loss uses w * KL, validation w = 1.

Usage (folder Code/VAE_model):
  python3 plot_vae_curves.py runs/vae_ar_s2 runs/vae_ar_s3 runs/vae_ar_s4 runs/vae_ar_s5 runs/vae_ar_pre2
  python3 plot_vae_curves.py --out fig_vae_curves.png runs/vae_ar_*      (runs without log.csv are skipped)
No patient data in the figure (means over patients per epoch).
"""
import argparse, json
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

a = argparse.ArgumentParser()
a.add_argument("runs", nargs="+")
a.add_argument("--out", default="runs/fig_vae_curves.png")
a.add_argument("--simple", action="store_true", help="one panel per run: train vs validation loss only")
args = a.parse_args()

logs = {}
for r in args.runs:
    f = Path(r) / "log.csv"
    if not f.exists():
        print(f"skipped (no log.csv): {r}"); continue
    d = pd.read_csv(f)
    best = None
    m = Path(r) / "metrics.json"
    if m.exists():
        best = json.loads(m.read_text()).get("best_epoch")
    logs[Path(r).name] = (d, best)
if not logs:
    raise SystemExit("no run with log.csv")

if args.simple:
    # one panel per run: train vs validation reconstruction loss (= the loss without the KL term, comparable
    # over all epochs); dotted line: end of KL annealing; dot: best epoch
    fig, axs = plt.subplots(1, len(logs), figsize=(4.6 * len(logs), 3.6), squeeze=False)
    for x, (name, (d, best)) in zip(axs[0], logs.items()):
        x.plot(d.epoch, d.train_recon, color="#1f77b4", lw=1.5, label="train")
        x.plot(d.epoch, d.recon, color="#ff7f0e", lw=1.5, label="validation")
        if "w" in d and (d.w >= 1).any():
            x.axvline(int(d.loc[d.w >= 1, "epoch"].min()), ls=":", color="grey", lw=1)
        if best is not None and best in set(d.epoch):
            x.plot(best, d.loc[d.epoch == best, "recon"].iloc[0], "o", color="#ff7f0e", ms=5)
        x.set_title(name, fontsize=10, loc="left"); x.set_xlabel("epoch"); x.set_ylabel("reconstruction cross-entropy\nper patient (sum over bins)")
        x.legend(fontsize=8, frameon=False)
    fig.tight_layout(); Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=200); print("written:", args.out); raise SystemExit

fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
cols = plt.rcParams["axes.prop_cycle"].by_key()["color"]
anneal_end = None
for j, (name, (d, best)) in enumerate(logs.items()):
    c = cols[j % len(cols)]
    ax[0].plot(d.epoch, d.train_recon, "--", color=c, lw=1, alpha=.8)
    ax[0].plot(d.epoch, d.recon, "-", color=c, lw=1.5, label=name)
    ax[1].plot(d.epoch, d.kl, "-", color=c, lw=1.5, label=name)
    if best is not None and best in set(d.epoch):
        y = d.loc[d.epoch == best]
        ax[0].plot(best, y.recon.iloc[0], "o", color=c, ms=5)
        ax[1].plot(best, y.kl.iloc[0], "o", color=c, ms=5)
    if "w" in d and (d.w >= 1).any():
        anneal_end = int(d.loc[d.w >= 1, "epoch"].min())
    print(f"{name}: {len(d)} epochs, best {best}, val loss at best "
          f"{d.loc[d.epoch == best, 'val_loss'].iloc[0]:.1f}" if best in set(d.epoch) else f"{name}: {len(d)} epochs")

d0 = next(iter(logs.values()))[0]
axw = ax[1].twinx()
if "w" in d0:
    axw.plot(d0.epoch, d0.w, color="grey", lw=1)
axw.set_ylim(0, 1.05); axw.set_ylabel("KL weight w", color="grey"); axw.tick_params(axis="y", colors="grey")
for x in ax:
    if anneal_end:
        x.axvline(anneal_end, ls=":", color="grey", lw=1)
    x.set_xlabel("epoch")
ax[0].set_ylabel("reconstruction loss per patient")
ax[0].set_title("(a) reconstruction: train (dashed) vs validation", fontsize=10, loc="left")
ax[1].set_ylabel("KL per patient (validation)")
ax[1].set_title("(b) KL term and annealing weight", fontsize=10, loc="left")
ax[0].legend(fontsize=7, frameon=False)
fig.text(0.01, 0.005, "dots: best epoch (lowest validation loss after the annealing); dotted line: end of KL annealing",
         fontsize=7, color="grey")
fig.tight_layout(rect=(0, 0.03, 1, 1))
Path(args.out).parent.mkdir(parents=True, exist_ok=True)
fig.savefig(args.out, dpi=200)
print("written:", args.out)