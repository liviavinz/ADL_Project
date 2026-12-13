"""robust_summary.py - how stable is the VAE clustering across seeds / encoders?

Reads clusters.csv + cluster.json of several VAE runs (cluster_latent.py output) and writes ONE small table:
per run the K chosen by the gap statistic, active dims, val loss, the k-means K2 group sizes, and the ARI of
its K = 2 (and K = 3) solution with the reference run; plus the mean pairwise ARI over all runs.
Output is aggregate only (no PatientIDs), so it may be shared.

    python3 robust_summary.py --ref runs/vae_ar --runs runs/vae_ar_s2 runs/vae_ar_s3 runs/vae_ar_s4 runs/vae_ar_s5 \
        runs/vae_ar_lstm --out runs/robust_summary.csv
"""
import argparse, itertools, json, os
import numpy as np, pandas as pd
from sklearn.metrics import adjusted_rand_score as ari


def load(run):
    cl = pd.read_csv(os.path.join(run, "clusters.csv"), dtype={"PatientID": str}).set_index("PatientID")
    js = json.load(open(os.path.join(run, "cluster.json")))
    return cl, js


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--ref", required=True, help="reference run (seed 1)")
    a.add_argument("--runs", nargs="+", required=True)
    a.add_argument("--Ks", default="2,3")
    a.add_argument("--out", default="runs/robust_summary.csv")
    args = a.parse_args()
    Ks = [int(k) for k in args.Ks.split(",")]
    runs = [args.ref] + [r for r in args.runs if r != args.ref]
    data = {r: load(r) for r in runs}
    ids = sorted(set.intersection(*[set(cl.index) for cl, _ in data.values()]))
    ref_cl = data[args.ref][0].loc[ids]

    rows = []
    for r in runs:
        cl, js = data[r]; cl = cl.loc[ids]
        row = {"run": os.path.basename(r.rstrip("/")), "K_gap": js["kmeans"]["K_gap"],
               "active_dims": len(js["active"]), "val_loss": round(js["vae"]["val_loss"], 2),
               "K2_sizes_pct": "/".join(f"{x:.0f}" for x in
                                        sorted(cl["kmeans_K2"].value_counts(normalize=True) * 100, reverse=True))}
        for K in Ks:
            row[f"ARI_K{K}_vs_ref"] = round(ari(ref_cl[f"kmeans_K{K}"], cl[f"kmeans_K{K}"]), 3)
        rows.append(row)
    tab = pd.DataFrame(rows)

    # mean / min pairwise ARI over all runs (not only vs the reference)
    summ = {"run": f"pairwise over {len(runs)} runs", "K_gap": "/".join(str(x) for x in tab["K_gap"])}
    for K in Ks:
        v = [ari(data[x][0].loc[ids, f"kmeans_K{K}"], data[y][0].loc[ids, f"kmeans_K{K}"])
             for x, y in itertools.combinations(runs, 2)]
        summ[f"ARI_K{K}_vs_ref"] = f"mean {np.mean(v):.3f}, min {np.min(v):.3f}"
    tab = pd.concat([tab, pd.DataFrame([summ])], ignore_index=True)
    tab.to_csv(args.out, index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(tab.to_string(index=False))
    print(f"\n{len(ids)} patients in all runs; written: {args.out}")


if __name__ == "__main__":
    main()