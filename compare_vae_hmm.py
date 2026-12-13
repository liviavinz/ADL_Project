"""compare_vae_hmm.py - VAE clusters vs HMM subtypes on the same patients (real data).

    python compare_vae_hmm.py --vae runs/vae_ar --hmm hmm_classes.csv --data model_data_real_kg.csv

Questions:
  1. How do the groupings relate? Cross-tables (counts, row %, column %), ARI, and for every HMM subtype
     where its patients go in the VAE (is the VAE grouping a merge / split of the HMM subtypes, or unrelated?).
     Also VAE K = 2 x K = 3 (is K = 3 a refinement of K = 2?). Soft version: mean HMM posterior per VAE cluster.
  2. What differs between the groups? The SAME course measures for VAE clusters and HMM subtypes, from the
     grid (model_data_real_kg.csv), per patient then averaged per group:
       bins           bins in the 6-week window (length of follow-up)
       pct_empty      % of the bins without an assessment
       coma_d7        days in coma in week 1 (coma bins in bins 1-21, / 3)
       del_d7         days "delirium-like" in week 1: assessed bins with >= 4 of ICDSC items 2-8 positive, / 3
                      (proxy: the model data hold items 2-8, not item 1 / the ICDSC state)
       pct_del        % of the assessed (arousable) bins that are delirium-like, whole window
       items_mean     mean number of positive items (2-8) per arousable assessment
       rass_med       median RASS group of the arousable assessments (-3 = <=-3 ... +3 = >=+3)
       sdv / opi      mean exposure x = S/(1+S) of sedatives / opioids over the assessed bins
Output (aggregate only, may be shared): vae_hmm_crosstab.csv, vae_hmm_ari.csv, vae_hmm_soft.csv,
  vae_hmm_course.csv, fig_vae_hmm.png - in --out (default: the --vae folder).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

import bin_tokens as bt

# HMM subtype names of the shared 4-state fit of 8 Dec (Results_K4_K2_08Dec.md); check after any refit
LABELS = {"shared_K4": {1: "persistent", 2: "coma-dominated", 3: "resolving", 4: "relapsing"},
          "shared_K2": {1: "delirium-dominant", 2: "little delirium"}}
RASS_NUM = {"<=-3": -3, "-2": -2, "-1": -1, "0": 0, "+1": 1, "+2": 2, ">=+3": 3}


def get_args():
    a = argparse.ArgumentParser()
    a.add_argument("--vae", default="runs/vae_ar", help="folder with clusters.csv (cluster_latent.py)")
    a.add_argument("--hmm", default="hmm_classes.csv", help="export_hmm_classes.R")
    a.add_argument("--data", default="model_data_real_kg.csv")
    a.add_argument("--vae2", help="optional second VAE run (e.g. runs/vae_ar_lstm): compared like the HMMs")
    a.add_argument("--vae_k", default="2,3", help="VAE k-means solutions to compare (columns kmeans_K<K>)")
    a.add_argument("--out", help="output folder (default: --vae)")
    a.add_argument("--no_labels", action="store_true", help="do not name the HMM subtypes (after a refit)")
    return a.parse_args()


def course_per_patient(df):
    """Course measures per patient from the grid (see header)."""
    it = df[bt.ITEMS]
    n_scored = it.notna().sum(axis=1)
    n_pos = (it == 1).sum(axis=1)
    arous = n_scored > 0
    coma = df.cons.eq("coma")
    empty = df.cons.isna() & ~arous
    dl = arous & (n_pos >= 4)
    w1 = df.bin <= 21
    d = pd.DataFrame({"PatientID": df.PatientID.astype(str), "bins": 1, "empty": empty, "coma_w1": coma & w1,
                      "del_w1": dl & w1, "arous": arous, "del": dl,
                      "npos_ar": np.where(arous, n_pos, np.nan),
                      "rass": np.where(arous, df.cons.map(RASS_NUM), np.nan),
                      "sdv": np.where(~empty, df.e_ass_sdv, np.nan), "opi": np.where(~empty, df.e_ass_opi, np.nan)})
    g = d.groupby("PatientID")
    P = pd.DataFrame({"bins": g.bins.sum(), "pct_empty": 100 * g.empty.mean(),
                      "coma_d7": g.coma_w1.sum() / 3, "del_d7": g.del_w1.sum() / 3,
                      "pct_del": 100 * g["del"].sum() / g.arous.sum().replace(0, np.nan),
                      "items_mean": g.npos_ar.mean(), "rass_med": g.rass.median(),
                      "sdv": g.sdv.mean(), "opi": g.opi.mean()})
    return P


def describe(P, groups, name, labels=None):
    """Mean (median for bins) of every course measure per group."""
    X = P.join(groups.rename("g"), how="inner")
    rows = []
    for g, d in X.groupby("g"):
        r = {"grouping": name, "group": int(g), "label": (labels or {}).get(int(g), ""), "n": len(d),
             "pct": round(100 * len(d) / len(X), 1), "bins_median": d.bins.median()}
        for c in ["pct_empty", "coma_d7", "del_d7", "pct_del", "items_mean", "rass_med", "sdv", "opi"]:
            r[c] = round(d[c].mean(), 2)
        rows.append(r)
    return pd.DataFrame(rows)


def main():
    args = get_args()
    out = Path(args.out or args.vae); out.mkdir(parents=True, exist_ok=True)
    V = pd.read_csv(Path(args.vae) / "clusters.csv", dtype={"PatientID": str}).set_index("PatientID")
    H = pd.read_csv(args.hmm, dtype={"PatientID": str}).set_index("PatientID")
    vk = [int(k) for k in args.vae_k.split(",")]
    if args.vae2:                                   # second VAE run = one more grouping per K
        V2 = pd.read_csv(Path(args.vae2) / "clusters.csv", dtype={"PatientID": str}).set_index("PatientID")
        tag = "vae2" if Path(args.vae2).name == Path(args.vae).name else Path(args.vae2).name.replace("_", "")
        for k in [int(x) for x in args.vae_k.split(",")]:
            H[f"{tag}_K{k}"] = V2[f"kmeans_K{k}"].reindex(H.index)
        H = H.dropna(subset=[f"{tag}_K{k}" for k in [int(x) for x in args.vae_k.split(",")]])
        for c in H.columns:
            if c.startswith(tag + "_K"):
                H[c] = H[c].astype(int)
    hmm_cols = [c for c in H.columns if c.count("_") == 1 and c.split("_")[1].startswith("K")]
    common = V.index.intersection(H.index)
    print(f"patients: VAE {len(V)}, HMM {len(H)}, both {len(common)}")
    if len(common) < 0.95 * max(len(V), len(H)):
        print("WARNING: fewer than 95% of the patients in both files - same cohort / same model_data?")
    V, H = V.loc[common], H.loc[common]
    labels = {} if args.no_labels else LABELS

    # ---- 1. how the groupings relate ----
    ari, tabs, soft = [], [], []
    pairs = [(f"VAE_K{k}", V[f"kmeans_K{k}"], h, H[h]) for k in vk for h in hmm_cols]
    if len(vk) > 1:
        pairs.append((f"VAE_K{vk[0]}", V[f"kmeans_K{vk[0]}"], f"VAE_K{vk[1]}", V[f"kmeans_K{vk[1]}"]))
    for a_name, a, b_name, b in pairs:
        ari.append({"grouping_a": a_name, "grouping_b": b_name, "ARI": round(adjusted_rand_score(a, b), 3)})
        ct = pd.crosstab(a, b)
        for i in ct.index:
            for j in ct.columns:
                tabs.append({"grouping_a": a_name, "a": int(i), "grouping_b": b_name, "b": int(j),
                             "b_label": labels.get(b_name, {}).get(int(j), ""),
                             "n": int(ct.loc[i, j]),
                             "row_pct": round(100 * ct.loc[i, j] / ct.loc[i].sum(), 1),     # share of VAE cluster i
                             "col_pct": round(100 * ct.loc[i, j] / ct[j].sum(), 1)})        # where HMM subtype j goes
    for k in vk:
        for h in hmm_cols:
            pc = [c for c in H.columns if c.startswith(h + "_p") and c != h + "_pmax"]
            if not pc:
                continue
            S = H[pc].groupby(V[f"kmeans_K{k}"]).mean().round(3)
            for i in S.index:
                soft.append({"vae": f"VAE_K{k}", "cluster": int(i), "hmm": h,
                             **{c.replace(h + "_p", "mean_post_"): S.loc[i, c] for c in pc}})
    A = pd.DataFrame(ari); T = pd.DataFrame(tabs); Sf = pd.DataFrame(soft)
    A.to_csv(out / "vae_hmm_ari.csv", index=False)
    T.to_csv(out / "vae_hmm_crosstab.csv", index=False)
    Sf.to_csv(out / "vae_hmm_soft.csv", index=False)
    pd.set_option("display.width", 200, "display.max_rows", 200)
    print("\n=== agreement (ARI: 1 = same grouping, 0 = no more than chance) ===")
    print(A.to_string(index=False))
    for a_name, b_name in [(a, b) for a, _, b, _ in pairs]:
        d = T[(T.grouping_a == a_name) & (T.grouping_b == b_name)]
        print(f"\n--- {a_name} (rows) x {b_name} (columns): n  [% of the column = where each {b_name} group goes] ---")
        n = d.pivot(index="a", columns="b", values="n")
        cp = d.pivot(index="a", columns="b", values="col_pct")
        lab = d.drop_duplicates("b").set_index("b").b_label
        n.columns = [f"{j} {lab.get(j, '')}".strip() for j in n.columns]
        cp.columns = n.columns
        print((n.astype(str) + "  [" + cp.astype(str) + "%]").to_string())

    # ---- 2. what differs between the groups ----
    df = bt.read_grid(args.data)
    P = course_per_patient(df).loc[lambda x: x.index.isin(common)]
    D = [describe(P, V[f"kmeans_K{k}"], f"VAE_K{k}") for k in vk]
    D += [describe(P, H[h], h, labels.get(h)) for h in hmm_cols]
    D = pd.concat(D, ignore_index=True)
    D.to_csv(out / "vae_hmm_course.csv", index=False)
    print("\n=== course per group (week 1 = days 1-7 after the first delirium; delirium-like = >= 4 of items 2-8) ===")
    print(D.to_string(index=False))

    # ---- figure: where the HMM subtypes go (column %), one panel per HMM grouping, VAE K = first ----
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        k0 = f"VAE_K{vk[0]}"
        fig, ax = plt.subplots(1, len(hmm_cols), figsize=(3.6 * len(hmm_cols) + 1, 3.4), constrained_layout=True,
                               squeeze=False)
        for a, h in zip(ax[0], hmm_cols):
            d = T[(T.grouping_a == k0) & (T.grouping_b == h)]
            M = d.pivot(index="a", columns="b", values="col_pct")
            a.imshow(M.values, cmap="Blues", vmin=0, vmax=100, aspect="auto")
            for i in range(M.shape[0]):
                for j in range(M.shape[1]):
                    a.text(j, i, f"{M.iloc[i, j]:.0f}%", ha="center", va="center", fontsize=9,
                           color="white" if M.iloc[i, j] > 60 else "black")
            lab = labels.get(h, {})
            a.set_xticks(range(M.shape[1])); a.set_xticklabels([f"{j}\n{lab.get(j, '')}" for j in M.columns], fontsize=8)
            a.set_yticks(range(M.shape[0])); a.set_yticklabels([f"VAE {i}" for i in M.index])
            r = A[(A.grouping_a == k0) & (A.grouping_b == h)].ARI.iloc[0]
            a.set_title(f"{h} (ARI {r:.2f})", fontsize=9)
        fig.suptitle(f"Where each HMM subtype goes in the VAE clusters ({k0}); % of the HMM subtype", fontsize=10)
        fig.savefig(out / "fig_vae_hmm.png", dpi=150)
        print("\nwritten:", ", ".join(str(out / f) for f in ["vae_hmm_ari.csv", "vae_hmm_crosstab.csv",
                                                            "vae_hmm_soft.csv", "vae_hmm_course.csv", "fig_vae_hmm.png"]))
    except Exception as e:
        print("figure skipped:", e)


if __name__ == "__main__":
    main()
