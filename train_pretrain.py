"""train_pretrain.py - step 4 of the pretraining: train the masked-bin model.

    python train_pretrain.py --data model_data_real_kg.csv --out runs/pre1
    python train_pretrain.py --fake 600 --out runs/fake       # fake cohort, for testing the code

Per epoch: BucketBatchSampler (all training patients, new batches) -> collate -> mask_batch
(new random mask) -> model -> masked_loss -> AdamW step.
Validation: held-out patients (split by patient), with the SAME masks every epoch (fixed seed),
so the validation loss is comparable across epochs. Compared with two baselines:
  copy-last : the last observed, unmasked bin before the masked one (else the marginal)
  marginal  : the training-set frequency of each cons class / each item
Early stopping on the validation loss. Output (--out): best.pt (model + config), log.csv.
Patient-level data: keep --out on the machine where the data is.
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

import bin_tokens as bt
import masking as mk
from model import MaskedBinModel, masked_loss


def get_args():
    a = argparse.ArgumentParser()
    a.add_argument("--data", help="CSV from model_data.R (model_data_real_kg.csv)")
    a.add_argument("--fake", type=int, default=0, help="use a fake cohort of this size instead")
    a.add_argument("--out", default="runs/pretrain")
    a.add_argument("--arch", choices=["transformer", "lstm"], default="transformer",
                   help="encoder: self-attention (transformer) or bidirectional LSTM")
    a.add_argument("--d", type=int, default=64)
    a.add_argument("--layers", type=int, default=4)
    a.add_argument("--heads", type=int, default=4)
    a.add_argument("--d_ff", type=int, default=128)
    a.add_argument("--dropout", type=float, default=0.1)
    a.add_argument("--batch", type=int, default=32)
    a.add_argument("--pool_batches", type=int, default=16)
    a.add_argument("--p_mask", type=float, default=0.2)
    a.add_argument("--max_span", type=int, default=3)
    a.add_argument("--p_field", type=float, default=0.0)
    a.add_argument("--lam", type=float, default=1.0, help="weight of the item loss")
    a.add_argument("--lr", type=float, default=1e-3)
    a.add_argument("--weight_decay", type=float, default=0.01)
    a.add_argument("--warmup", type=float, default=0.05, help="share of steps with rising lr")
    a.add_argument("--epochs", type=int, default=100)
    a.add_argument("--patience", type=int, default=10)
    a.add_argument("--val_share", type=float, default=0.1)
    a.add_argument("--val_masks", type=int, default=3, help="masked copies of the validation set")
    a.add_argument("--seed", type=int, default=1)
    return a.parse_args()


def to_dev(b, dev):
    return {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in b.items()}


def auroc(y, s):
    """Area under the ROC curve (rank formula; ties get the mean rank)."""
    y, s = np.asarray(y), np.asarray(s)
    n1, n0 = y.sum(), len(y) - y.sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = pd.Series(s).rank().to_numpy()
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def marginals(ds):
    """Training-set frequencies: cons classes (8) and P(item present) (7)."""
    cons = torch.cat([s["cons"] for s in ds.seqs])
    cons = cons[cons >= mk.CONS_FIRST] - mk.CONS_FIRST
    p_cons = torch.bincount(cons, minlength=mk.N_CONS_CLASSES).float() + 1
    items = torch.cat([s["items"] for s in ds.seqs])
    scored = (items == mk.ABSENT) | (items == mk.PRESENT)
    p_item = ((items == mk.PRESENT) & scored).sum(0).float() / scored.sum(0).clamp(min=1)
    return p_cons / p_cons.sum(), p_item


def copy_last(masked, info):
    """Baseline: for each masked bin, the last earlier bin that is observed and not masked."""
    B, L = masked["cons"].shape
    vis = (masked["pad_mask"] & torch.isin(masked["kind"], torch.tensor(mk.OBSERVED_KINDS, device=masked["kind"].device))
           & ~info["bin_masked"])
    cons_pred = torch.full((B, L), -1, dtype=torch.long)
    item_pred = torch.full((B, L, len(bt.ITEMS)), -1.0)
    c, it, v = masked["cons"].cpu(), masked["items"].cpu(), vis.cpu()
    for i in range(B):
        last_c, last_i = -1, torch.full((len(bt.ITEMS),), -1.0)
        for t in range(L):
            if info["bin_masked"][i, t]:
                cons_pred[i, t], item_pred[i, t] = last_c, last_i
            if v[i, t]:
                if c[i, t] >= mk.CONS_FIRST:
                    last_c = int(c[i, t]) - mk.CONS_FIRST
                sc = (it[i, t] == mk.ABSENT) | (it[i, t] == mk.PRESENT)
                last_i = torch.where(sc, (it[i, t] == mk.PRESENT).float(), last_i)
    return cons_pred, item_pred


@torch.no_grad()
def evaluate(model, val_batches, p_cons, p_item, lam, dev):
    """Loss and accuracy on the fixed masked validation batches, model vs baselines."""
    model.eval()
    tot, n = 0.0, 0
    rows = {k: [] for k in ("c_true", "c_pred", "c_copy", "i_true", "i_prob", "i_copy", "i_j")}
    ce_marg_c, ce_marg_i = [], []
    for masked, info in val_batches:
        m, inf = to_dev(masked, dev), to_dev(info, dev)
        out = model(m)
        loss, parts = masked_loss(out, inf, lam)
        tot += loss.item() * parts["n_cons"]; n += parts["n_cons"]
        cl, il = info["cons_loss"], info["item_loss"]
        ct = info["cons_target"][cl]
        rows["c_true"].append(ct)
        rows["c_pred"].append(out["cons_logits"].cpu()[cl].argmax(-1))
        cp, ip = copy_last(masked, info)
        rows["c_copy"].append(torch.where(cp[cl] >= 0, cp[cl], p_cons.argmax()))
        ce_marg_c.append(-torch.log(p_cons[ct]))
        it = info["item_target"][il]
        rows["i_true"].append(it)
        rows["i_prob"].append(torch.sigmoid(out["item_logits"].cpu()[il]))
        j = il.nonzero()[:, 2]
        rows["i_j"].append(j)
        rows["i_copy"].append(torch.where(ip[il] >= 0, ip[il], (p_item[j] > 0.5).float()))
        pj = p_item[j].clamp(1e-6, 1 - 1e-6)
        ce_marg_i.append(-(it * torch.log(pj) + (1 - it) * torch.log(1 - pj)))
    R = {k: torch.cat(v) for k, v in rows.items()}
    ce_c, ce_i = torch.cat(ce_marg_c).mean().item(), torch.cat(ce_marg_i).mean().item()
    return {
        "val_loss": tot / max(n, 1),
        "cons_acc": (R["c_pred"] == R["c_true"]).float().mean().item(),
        "cons_acc_copy": (R["c_copy"] == R["c_true"]).float().mean().item(),
        "cons_acc_marg": (R["c_true"] == p_cons.argmax()).float().mean().item(),
        "item_auc": auroc(R["i_true"].numpy(), R["i_prob"].numpy()),
        "item_acc": ((R["i_prob"] > 0.5).float() == R["i_true"]).float().mean().item(),
        "item_acc_copy": (R["i_copy"] == R["i_true"]).float().mean().item(),
        "item_auc_marg": auroc(R["i_true"].numpy(), p_item[R["i_j"]].numpy()),
        "loss_marg": ce_c + lam * ce_i,
    }


def main():
    args = get_args()
    args.expo_log = bt.EXPO_LOG                          # recorded in best.pt and args.json
    torch.manual_seed(args.seed)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else
                       "mps" if torch.backends.mps.is_available() else "cpu")

    if args.fake:
        from make_test_data import fake_cohort
        df = bt.read_grid(fake_cohort(args.fake, seed=args.seed))
    else:
        df = bt.read_grid(args.data)
    ds = bt.GridDataset(df)

    # split by PATIENT (never bins of one patient in both sets)
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(len(ds))
    n_val = int(round(args.val_share * len(ds)))
    val_idx, tr_idx = sorted(perm[:n_val]), sorted(perm[n_val:])
    tr = torch.utils.data.Subset(ds, tr_idx)
    tr_len = [ds.lengths[i] for i in tr_idx]
    sampler = bt.BucketBatchSampler(tr_len, batch_size=args.batch, pool_batches=args.pool_batches, seed=args.seed)
    dl = DataLoader(tr, batch_sampler=sampler, collate_fn=bt.collate)

    # validation: fixed masks (same every epoch), several masked copies
    g_val = torch.Generator().manual_seed(10_000 + args.seed)
    val_batches = []
    for _ in range(args.val_masks):
        for i in range(0, len(val_idx), args.batch):
            b = bt.collate([ds[j] for j in val_idx[i:i + args.batch]])
            val_batches.append(mk.mask_batch(b, args.p_mask, args.max_span, args.p_field, generator=g_val))

    tr_sub = bt.GridDataset.__new__(bt.GridDataset)        # marginals from TRAINING patients only
    tr_sub.ids, tr_sub.seqs = [ds.ids[i] for i in tr_idx], [ds.seqs[i] for i in tr_idx]
    p_cons, p_item = marginals(tr_sub)

    model = MaskedBinModel(args.d, args.layers, args.heads, args.d_ff, args.dropout, arch=args.arch).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total = args.epochs * len(sampler)
    warm = max(1, int(args.warmup * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))

    print(f"patients: {len(tr_idx)} train / {len(val_idx)} val | bins: {sum(tr_len)} train | "
          f"batches/epoch: {len(sampler)} | encoder {args.arch} | parameters: {sum(p.numel() for p in model.parameters()):,} | device: {dev}")
    g_tr = torch.Generator().manual_seed(args.seed)
    log, best, bad = [], float("inf"), 0
    for ep in range(args.epochs):
        model.train(); sampler.set_epoch(ep)
        t0, tl, tn = time.time(), 0.0, 0
        for b in dl:
            masked, info = mk.mask_batch(b, args.p_mask, args.max_span, args.p_field, generator=g_tr)
            loss, parts = masked_loss(model(to_dev(masked, dev)), to_dev(info, dev), args.lam)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            tl += loss.item() * parts["n_cons"]; tn += parts["n_cons"]
        ev = evaluate(model, val_batches, p_cons, p_item, args.lam, dev)
        row = {"epoch": ep + 1, "train_loss": tl / max(tn, 1), **ev, "lr": sched.get_last_lr()[0],
               "sec": time.time() - t0}
        log.append(row)
        pd.DataFrame(log).to_csv(out / "log.csv", index=False)
        print(f"ep {ep + 1:3d} | train {row['train_loss']:.3f} | val {ev['val_loss']:.3f} (marg {ev['loss_marg']:.3f}) | "
              f"cons acc {ev['cons_acc']:.2f} (copy {ev['cons_acc_copy']:.2f}, marg {ev['cons_acc_marg']:.2f}) | "
              f"item AUC {ev['item_auc']:.3f} (marg {ev['item_auc_marg']:.3f}) acc {ev['item_acc']:.2f} "
              f"(copy {ev['item_acc_copy']:.2f})")
        if ev["val_loss"] < best - 1e-4:
            best, bad = ev["val_loss"], 0
            torch.save({"model": model.state_dict(), "config": model.config, "args": vars(args),
                        "epoch": ep + 1, "val": ev, "val_ids": [ds.ids[i] for i in val_idx]}, out / "best.pt")
        else:
            bad += 1
            if bad >= args.patience:
                print(f"early stop: no improvement for {args.patience} epochs")
                break
    print(f"best val loss {best:.3f} -> {out / 'best.pt'}")
    (out / "args.json").write_text(json.dumps(vars(args), indent=1))


if __name__ == "__main__":
    main()