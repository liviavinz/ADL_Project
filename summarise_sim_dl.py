"""summarise_sim_dl.py - simulation benchmark: VAE settings x clustering vs the shared HMM.

    python summarise_sim_dl.py --hmm stage3_reps.csv                         # selection (reps of runs_sim)
    python summarise_sim_dl.py --runs runs_confirm --hmm stage3_reps.csv     # confirmation (new reps)
    python summarise_sim_dl.py --hmm stage3_reps_s4.csv --hmm_name "shared HMM (4 states)" --bench stage3_reps.csv
    python summarise_sim_dl.py --from_reps sim_dl_reps.csv        # laptop: tables + figure from the CSV only

Reads runs*/<world>_w<weeks>_r<rep>/<setting>/cluster.json (run_sim_dl.sh). Every latent space gives
three methods: "<decoder> k<k> b<beta> | GMM" (BIC + 5%), "... | Bayes-GMM" (Dirichlet process,
components >= 5%) and "... | k-means" (gap statistic).
With --hmm: the HMM on the SAME datasets (stage3_reps.csv of summarise_stage3.R; only the reps run here).
Per world x method: datasets, % true K, K chosen 1..5, ARI at the true K (mean, MCSE), ARI at the chosen K.

SELECTION RULE (amended 5 Dec after phase 2 - the reason is part of the report):
  1. correct K over ALL worlds together (med_null: K = 1; the others: the true K)   - higher is better
  2. ARI at the true K over the worlds with subtypes                                - higher is better
  3. tie: the simpler setting (decoder mlp < ar < transformer, smaller k, GMM < Bayes-GMM < k-means)
  A difference of one dataset in rule 1 counts as a tie (5 reps per world).
  First rule (fixed before the results): med_null first, then % true K, then ARI. It picked beta 2,
  which is degenerate: 1 active dimension, K = 1 in med_cur and K = 2 in both Lindroth worlds, i.e. no
  correct K where subtypes exist (0/15); it passed the null only because it never splits. Judging
  over all worlds together follows Checklist_clean_rerun.md ("never by one world"). The winner is then
  rerun on NEW reps (confirmation) and only those numbers are reported.
Output: sim_dl_reps.csv, sim_dl_summary.csv, sim_dl_selection.csv
Phase 2 grid figure (k x beta): fig_phase2.py sim_dl_summary.csv
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

WORLDS = ["med_null", "med_exprnull", "med_cur", "lindroth3", "lindroth4"]
DEC_ORDER = {"mlp": 0, "ar": 1, "transformer": 2}


def get_args():
    a = argparse.ArgumentParser()
    a.add_argument("--runs", default="runs_sim")
    a.add_argument("--from_reps", help="sim_dl_reps.csv of an earlier run (HMM and benchmark already merged): "
                                       "redo tables and figure without the run folders, e.g. on a laptop")
    a.add_argument("--hmm", help="stage3_reps.csv of the HMM run (same datasets)")
    a.add_argument("--hmm_name", default="shared HMM")
    a.add_argument("--bench", help="stage3_reps.csv of the 3-state run: benchmark ARI (true model) per dataset, "
                                   "the same for every fit of that dataset (the _s4 run did not compute it)")
    a.add_argument("--k_max", type=int, default=5)
    a.add_argument("--out", default=".")
    return a.parse_args()


def mcse(x):
    x = pd.Series(x, dtype=float).dropna()
    return x.std() / np.sqrt(len(x)) if len(x) > 1 else np.nan


def main():
    args = get_args()
    if args.from_reps:
        R = pd.read_csv(args.from_reps)
        R["correct_K"] = R.K_chosen == R.K_true
    else:
        rows = []
        for f in sorted(Path(args.runs).glob("*/*/cluster.json")):
            m = re.match(r"(.+)_w(\d+)_r(\d+)$", f.parent.parent.name)
            if not m:
                continue
            c = json.loads(f.read_text())
            mt = json.loads((f.parent / "metrics.json").read_text()) if (f.parent / "metrics.json").exists() else {}
            dec, k, beta = mt.get("decoder", f.parent.name), mt.get("k", c.get("k")), mt.get("beta", 1.0)
            arch = mt.get("arch", "transformer")
            base = {"world": m.group(1), "weeks": int(m.group(2)), "rep": int(m.group(3)), "setting": f.parent.name,
                    "arch": arch, "decoder": dec, "k": k, "beta": beta, "K_true": c.get("K_true"), "active": len(c["active"]),
                    "z_gain_swap": c.get("vae", {}).get("z_gain_swap")}
            label = ("LSTM " if arch == "lstm" else "") + f"{dec} k{k} b{beta:g}"
            rows.append({**base, "clusterer": "GMM", "method": f"{label} | GMM", "K_chosen": c["K_bic"],
                         "ARI_trueK": c.get("ARI_trueK"), "ARI_chosen": c.get("ARI_chosen"),
                         "ARI_trueK_val": c.get("ARI_trueK_val")})
            bg = c.get("bgmm")
            if bg:
                rows.append({**base, "clusterer": "Bayes-GMM", "method": f"{label} | Bayes-GMM", "K_chosen": bg["K_dp"],
                             "ARI_trueK": bg.get("ARI_trueK"), "ARI_chosen": bg.get("ARI_chosen"),
                             "ARI_trueK_val": bg.get("ARI_trueK_val")})
            km = c.get("kmeans")
            if km:
                rows.append({**base, "clusterer": "k-means", "method": f"{label} | k-means", "K_chosen": km["K_gap"],
                             "ARI_trueK": km.get("ARI_trueK"), "ARI_chosen": km.get("ARI_chosen"),
                             "ARI_trueK_val": km.get("ARI_trueK_val")})
        if not rows:
            raise SystemExit(f"no cluster.json in {args.runs}/*/*/")
        R = pd.DataFrame(rows)
        if args.hmm:
            H = pd.read_csv(args.hmm)
            H = H.merge(R[["world", "weeks", "rep"]].drop_duplicates(), on=["world", "weeks", "rep"])
            R = pd.concat([R, pd.DataFrame({"world": H.world, "weeks": H.weeks, "rep": H.rep, "method": args.hmm_name,
                                            "clusterer": "HMM", "K_true": H.K_true, "K_chosen": H.K_bic,
                                            "ARI_trueK": H.ARI_trueK, "ARI_chosen": H.get("ARI_chosen"),
                                            "ARI_bench": H.get("ARI_bench")})], ignore_index=True)
        if args.bench:
            Bm = pd.read_csv(args.bench)[["world", "weeks", "rep", "ARI_bench"]].drop_duplicates(["world", "weeks", "rep"])
            R = R.drop(columns=["ARI_bench"], errors="ignore").merge(Bm, on=["world", "weeks", "rep"], how="left")
        R["correct_K"] = R.K_chosen == R.K_true
        R.to_csv(Path(args.out) / "sim_dl_reps.csv", index=False)

    def summ(d):
        kd = "/".join(str(int((d.K_chosen == k).sum())) for k in range(1, args.k_max + 1))
        g = lambda c: d[c].astype(float).mean() if c in d else np.nan
        return pd.Series({"n": len(d), "pct_trueK": 100 * d.correct_K.mean(), "K_1to5": kd,
                          "ARI_trueK": g("ARI_trueK"), "mcse": mcse(d.ARI_trueK) if "ARI_trueK" in d else np.nan,
                          "ARI_chosen": g("ARI_chosen"), "ARI_val": g("ARI_trueK_val"), "bench": g("ARI_bench"),
                          "active": g("active")})
    S = R.groupby(["world", "weeks", "method"]).apply(summ, include_groups=False).reset_index()
    S["world"] = pd.Categorical(S.world, [w for w in WORLDS if w in set(S.world)] +
                                sorted(set(S.world) - set(WORLDS)), ordered=True)
    S = S.sort_values(["world", "weeks", "method"])
    S.to_csv(Path(args.out) / "sim_dl_summary.csv", index=False)
    pd.set_option("display.width", 220, "display.max_rows", 500)
    print("=== per world and method: % true K, K chosen 1/2/3/4/5, ARI at the true K ===")
    print("(med_null: true K = 1 -> % true K = share WITHOUT invented subtypes; no ARI)")
    print(S.round(3).to_string(index=False))

    # ---- selection ranking (rule in the header) ----
    null = R[R.world.isin(["med_null", "med_exprnull"])]
    sub = R[R.K_true.fillna(1) > 1]
    sel = pd.DataFrame({
        "correct_all": R.groupby("method").correct_K.sum(),
        "n_all": R.groupby("method").size(),
        "null_K1": null.groupby("method").correct_K.sum(),
        "n_null": null.groupby("method").size(),
        "trueK_sub": sub.groupby("method").correct_K.sum(),
        "n_sub": sub.groupby("method").size(),
        "ARI_trueK": sub.groupby("method").ARI_trueK.apply(lambda x: x.astype(float).mean()),
        "mcse": sub.groupby("method").ARI_trueK.apply(mcse)}).reset_index()
    sel["pct_all"] = 100 * sel.correct_all / sel.n_all
    info = R.drop_duplicates("method").set_index("method")[["decoder", "k", "clusterer"]]
    sel = sel.join(info, on="method")
    sel["_d"] = sel.decoder.map(DEC_ORDER).fillna(9)
    sel["_c"] = sel.clusterer.map({"GMM": 0, "Bayes-GMM": 1, "k-means": 2}).fillna(3)
    sel = sel.sort_values(["pct_all", "ARI_trueK", "_d", "k", "_c"],
                          ascending=[False, False, True, True, True]).drop(columns=["_d", "_c"])
    sel.to_csv(Path(args.out) / "sim_dl_selection.csv", index=False)
    print("\n=== selection ranking (amended rule: correct K over ALL worlds, then ARI, then simpler) ===")
    print(sel.round(3).to_string(index=False))
    print("(one dataset difference in correct_all = tie -> ARI decides; confirm the winner on new reps)")
    print("written: sim_dl_reps.csv, sim_dl_summary.csv, sim_dl_selection.csv")


if __name__ == "__main__":
    main()
