"""train_vae.py - train the VAE on top of the pretrained encoder, then write the latent space.

    python train_vae.py --data model_data_real_kg.csv --pretrained runs/pre1/best.pt --decoder mlp --out runs/vae_mlp
    python train_vae.py --fake 800 --pretrained runs/fake/best.pt --decoder ar --out runs/fake_vae_ar   # test

No masking: the bottleneck z (k numbers per patient) does that job.
Split: the SAME validation patients as the pretraining (val_ids in best.pt), so the encoder has never
seen them. Each epoch: BucketBatchSampler -> collate -> VAE -> loss = recon + beta * w * KL, with
w rising 0 -> 1 over --anneal epochs (KL annealing). Encoder lr --lr_enc (fine-tuning), rest --lr.
Early stopping on the validation loss at full weight (w = 1), counted only after the annealing.

Output (--out):
  best.pt       VAE (+ config)
  log.csv       per epoch: train / val loss, recon, KL, active units
  latent.csv    ALL patients: PatientID, split, n_bins, mu_1..k, logvar_1..k  (mu = the patient's position)
  metrics.json  validation at the best epoch: recon, KL per dimension, active units, z usage
                (recon with the patient's own mu vs with mu of another patient vs with z = 0)
Patient-level output: keep --out on the machine with the data.
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset

import bin_tokens as bt
import vae as V


def get_args():
    a = argparse.ArgumentParser()
    a.add_argument("--data"); a.add_argument("--fake", type=int, default=0)
    a.add_argument("--pretrained", help="best.pt of train_pretrain.py; without it the encoder starts random")
    a.add_argument("--out", default="runs/vae")
    a.add_argument("--decoder", choices=list(V.DECODERS), default="mlp")
    a.add_argument("--k", type=int, default=8, help="latent size")
    a.add_argument("--beta", type=float, default=1.0)
    a.add_argument("--anneal", type=int, default=20, help="epochs for the KL weight to rise 0 -> 1")
    a.add_argument("--p_prev_drop", type=float, default=0.3, help="ar decoder: share of hidden previous outcomes")
    a.add_argument("--lr", type=float, default=1e-3); a.add_argument("--lr_enc", type=float, default=1e-4)
    a.add_argument("--weight_decay", type=float, default=0.01)
    a.add_argument("--batch", type=int, default=32); a.add_argument("--pool_batches", type=int, default=16)
    a.add_argument("--epochs", type=int, default=150); a.add_argument("--patience", type=int, default=15)
    a.add_argument("--val_share", type=float, default=0.1, help="only if the checkpoint has no val_ids")
    a.add_argument("--active_thr", type=float, default=0.01, help="a dimension is active if mean KL > this")
    a.add_argument("--seed", type=int, default=1)
    return a.parse_args()


def to_dev(b, dev):
    return {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in b.items()}


def batches(ds, idx, size):
    for i in range(0, len(idx), size):
        yield bt.collate([ds[j] for j in idx[i:i + size]])


@torch.no_grad()
def evaluate(model, ds, idx, dev, beta, size=64):
    """Validation loss at w = 1 with z = mu (deterministic), KL per dimension, z usage."""
    model.eval()
    rec_own = rec_swap = rec_zero = kl = 0.0; n_t = 0; n_p = 0; kld = 0
    g = torch.Generator().manual_seed(0)
    for b in batches(ds, idx, size):
        b = to_dev(b, dev)
        mu, logvar, _ = model.encode(b)
        for which, z in (("own", mu), ("swap", mu[torch.randperm(len(mu), generator=g).to(dev)]),
                         ("zero", torch.zeros_like(mu))):
            c, i = model.decoder(z, b)
            r, n = V.recon_per_patient({"cons_logits": c, "item_logits": i}, b)
            if which == "own": rec_own += r.sum().item(); n_t += n.sum().item()
            elif which == "swap": rec_swap += r.sum().item()
            else: rec_zero += r.sum().item()
        k_ = V.kl_per_dim(mu, logvar)
        kl += k_.sum().item(); kld = kld + k_.sum(0).cpu(); n_p += len(mu)
    kl_dim = (kld / n_p).numpy()
    return {"val_loss": (rec_own + beta * kl) / n_p, "recon": rec_own / n_p, "kl": kl / n_p,
            "recon_per_target": rec_own / max(n_t, 1),
            "recon_swap": rec_swap / n_p, "recon_zero": rec_zero / n_p,
            "z_gain_swap": (rec_swap - rec_own) / n_p,      # how much worse with another patient's z
            "z_gain_zero": (rec_zero - rec_own) / n_p,      # how much worse with z = 0 (the prior mean)
            "kl_dim": kl_dim.round(4).tolist()}


def main():
    args = get_args()
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    if os.environ.get("SLURM_CPUS_PER_TASK"):
        torch.set_num_threads(int(os.environ["SLURM_CPUS_PER_TASK"]))
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else
                       "mps" if torch.backends.mps.is_available() else "cpu")

    if args.fake:
        from make_test_data import fake_cohort
        df = bt.read_grid(fake_cohort(args.fake, seed=args.seed))
    else:
        df = bt.read_grid(args.data)
    ds = bt.GridDataset(df)

    dec_kw = {"p_prev_drop": args.p_prev_drop} if args.decoder == "ar" else {}
    val_ids = None
    if args.pretrained:
        model = V.BinVAE.from_pretrained(args.pretrained, k=args.k, decoder=args.decoder, dec_kwargs=dec_kw)
        val_ids = torch.load(args.pretrained, map_location="cpu", weights_only=False).get("val_ids")
    else:
        model = V.BinVAE(k=args.k, decoder=args.decoder, dec_kwargs=dec_kw)
    model.to(dev)

    # split: the pretraining's validation patients (the encoder has never trained on them)
    if val_ids is not None:
        vs = set(map(str, val_ids))
        val_idx = [i for i, p in enumerate(ds.ids) if str(p) in vs]
        if len(val_idx) != len(vs):
            raise SystemExit(f"checkpoint has {len(vs)} val_ids but {len(val_idx)} are in this data: same data as the pretraining?")
    else:
        perm = np.random.default_rng(args.seed).permutation(len(ds))
        val_idx = sorted(perm[:int(round(args.val_share * len(ds)))].tolist())
    vset = set(val_idx)
    tr_idx = [i for i in range(len(ds)) if i not in vset]
    sampler = bt.BucketBatchSampler([ds.lengths[i] for i in tr_idx], batch_size=args.batch,
                                    pool_batches=args.pool_batches, seed=args.seed)
    dl = DataLoader(Subset(ds, tr_idx), batch_sampler=sampler, collate_fn=bt.collate)

    enc = set(map(id, model.encoder_parameters()))
    opt = torch.optim.AdamW([{"params": model.encoder_parameters(), "lr": args.lr_enc},
                             {"params": [p for p in model.parameters() if id(p) not in enc], "lr": args.lr}],
                            weight_decay=args.weight_decay)
    arch = model.config["enc_config"].get("arch", "transformer")
    print(f"VAE: encoder {arch}, decoder {args.decoder}, k {args.k}, beta {args.beta} | patients {len(tr_idx)} train / {len(val_idx)} val"
          f" | parameters {sum(p.numel() for p in model.parameters()):,} | encoder {'pretrained' if args.pretrained else 'random'} | {dev}")

    log, best, bad, best_ep = [], float("inf"), 0, 0
    for ep in range(args.epochs):
        model.train(); sampler.set_epoch(ep)
        w = min(1.0, (ep + 1) / args.anneal) if args.anneal > 0 else 1.0
        t0, s_loss, s_rec, s_kl, n = time.time(), 0.0, 0.0, 0.0, 0
        for b in dl:
            b = to_dev(b, dev)
            loss, parts = V.vae_loss(model(b), b, args.beta, w)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            m = parts["n_pat"]; s_loss += loss.item() * m; s_rec += parts["recon"] * m; s_kl += parts["kl"] * m; n += m
        ev = evaluate(model, ds, val_idx, dev, args.beta)
        act = int((np.array(ev["kl_dim"]) > args.active_thr).sum())
        row = {"epoch": ep + 1, "w": w, "train_loss": s_loss / n, "train_recon": s_rec / n, "train_kl": s_kl / n,
               **{k: v for k, v in ev.items() if k not in ("kl_dim", "active_units")}, "active_units": act,
               "sec": time.time() - t0}
        log.append(row); pd.DataFrame(log).to_csv(out / "log.csv", index=False)
        print(f"ep {ep + 1:3d} w {w:.2f} | train {row['train_loss']:.1f} | val {ev['val_loss']:.1f} "
              f"(recon {ev['recon']:.1f}, KL {ev['kl']:.2f}, {ev['recon_per_target']:.3f}/target) | "
              f"active {act}/{args.k} | z gain: swap {ev['z_gain_swap']:.1f}, zero {ev['z_gain_zero']:.1f}")
        if w < 1.0:
            continue                                   # loss not comparable while the KL weight rises
        if ev["val_loss"] < best - 1e-3:
            best, bad, best_ep = ev["val_loss"], 0, ep + 1
            torch.save({"model": model.state_dict(), "config": model.config, "args": vars(args),
                        "epoch": ep + 1, "val": row, "val_ids": [ds.ids[i] for i in val_idx]}, out / "best.pt")
            best_ev = {**ev, "active_units": act, "epoch": ep + 1}
        else:
            bad += 1
            if bad >= args.patience:
                print(f"early stop: no improvement for {args.patience} epochs"); break

    # latent space of ALL patients from the best model
    ck = torch.load(out / "best.pt", map_location=dev, weights_only=False)
    model.load_state_dict(ck["model"]); model.eval()
    rows = []
    with torch.no_grad():
        for b in batches(ds, list(range(len(ds))), 64):
            mu, logvar, _ = model.encode(to_dev(b, dev))
            for j, pid in enumerate(b["patient_id"]):
                rows.append([pid, int(b["pad_mask"][j].sum())] + mu[j].cpu().tolist() + logvar[j].cpu().tolist())
    lat = pd.DataFrame(rows, columns=["PatientID", "n_bins"] + [f"mu_{i + 1}" for i in range(args.k)]
                       + [f"logvar_{i + 1}" for i in range(args.k)])
    lat.insert(1, "split", np.where(lat.PatientID.astype(str).isin(set(map(str, ck["val_ids"]))), "val", "train"))
    lat.to_csv(out / "latent.csv", index=False)
    best_ev["kl_dim"] = [round(x, 4) for x in best_ev["kl_dim"]]
    (out / "metrics.json").write_text(json.dumps({"best_epoch": best_ep, "arch": arch, "decoder": args.decoder, "k": args.k,
                                                  "beta": args.beta, "val": best_ev, "args": vars(args)}, indent=1))
    print(f"best epoch {best_ep}: val loss {best:.1f}, active units {best_ev['active_units']}/{args.k} "
          f"-> {out / 'best.pt'}, {out / 'latent.csv'}")


if __name__ == "__main__":
    main()
