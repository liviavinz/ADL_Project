"""plot_log.py - training curves from log.csv (written by train_pretrain.py).

    python plot_log.py runs/pre1            # -> runs/pre1/curves.png

Three panels: (1) loss, train vs validation, with the marginal baseline and the best epoch;
(2) cons accuracy on masked bins vs copy-last and marginal; (3) item AUROC vs marginal.
"""
import sys
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

run = Path(sys.argv[1] if len(sys.argv) > 1 else "runs/pretrain")
log = pd.read_csv(run / "log.csv")
best = log.loc[log["val_loss"].idxmin()]

fig, ax = plt.subplots(1, 3, figsize=(13, 3.8), constrained_layout=True)
C_TR, C_VAL, C_BASE = "#4C72B0", "#DD8452", "#8C8C8C"

a = ax[0]
a.plot(log.epoch, log.train_loss, color=C_TR, label="train")
a.plot(log.epoch, log.val_loss, color=C_VAL, label="validation")
a.axhline(log.loss_marg.iloc[0], color=C_BASE, ls="--", lw=1, label="marginal baseline")
a.axvline(best.epoch, color="k", ls=":", lw=1, label=f"best epoch ({int(best.epoch)})")
a.set(title="Loss on masked bins", xlabel="epoch", ylabel="cross-entropy + BCE")
a.legend(frameon=False, fontsize=8)

a = ax[1]
a.plot(log.epoch, log.cons_acc, color=C_VAL, label="model")
a.axhline(log.cons_acc_copy.iloc[0], color=C_BASE, ls="--", lw=1, label="copy-last")
a.axhline(log.cons_acc_marg.iloc[0], color=C_BASE, ls=":", lw=1, label="marginal")
a.set(title="cons accuracy (validation)", xlabel="epoch", ylabel="accuracy", ylim=(0, 1))
a.legend(frameon=False, fontsize=8)

a = ax[2]
a.plot(log.epoch, log.item_auc, color=C_VAL, label="model")
a.axhline(log.item_auc_marg.iloc[0], color=C_BASE, ls=":", lw=1, label="marginal")
a.axhline(0.5, color=C_BASE, lw=0.5)
a.set(title="Item AUROC (validation)", xlabel="epoch", ylabel="AUROC", ylim=(0.4, 1))
a.legend(frameon=False, fontsize=8)

for a in ax:
    a.spines[["top", "right"]].set_visible(False)
fig.savefig(run / "curves.png", dpi=150)
print("written:", run / "curves.png")
