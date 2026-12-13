"""cluster_latent.py - stage 3: clustering of the latent means mu, two methods, K = 1..K_MAX.

    python cluster_latent.py --run runs/vae_mlp                                # real data: no truth
    python cluster_latent.py --run runs_sim/med_cur_w6_r001/mlp --sim_dir sim_vae   # truth + true K from the names
    python cluster_latent.py --run runs_sim/med_cur_w6_r001/mlp --truth med_cur_w6_r001_truth.csv --k_true 2

  GMM      full covariance, K by BIC with smallest subtype >= 5% (K = 1 allowed) - the HMM's rule
  Bayes-GMM  Bayesian GMM with a Dirichlet-process prior on the weights (favours few clusters), started
           with K_MAX components: unneeded components get weight ~0. K = components with >= 5% of the
           patients (the patients of smaller ones go to the most likely large one). No BIC needed.
           ARI at the true K: the same model with exactly K_true components.
  k-means  K by the gap statistic (Tibshirani 2001: smallest K with gap(K) >= gap(K+1) - s(K+1);
           reference data uniform in the box of the principal axes; K = 1 allowed), as the features
           method of the HMM study
Only reads latent.csv: re-clustering never needs retraining.

Uses latent.csv (all patients) and only the ACTIVE dimensions (mean KL > --active_thr): inactive ones
are ~0 for everybody and only add noise / singular covariances. GMM with full covariance, K = 1..K_MAX,
several starts. K rule as choose_K() / summarise_stage3.R: smallest BIC among the solutions whose
smallest subtype is >= 5% (K = 1 always allowed).
Output (--run): clusters.csv (PatientID, class at every K, posterior max at the chosen K),
                cluster.json (BIC per K, chosen K, shares; with --truth: ARI at the chosen and true K).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import BayesianGaussianMixture, GaussianMixture

TRUE_K = {"med_null": 1, "med_exprnull": 1, "med_cur": 2, "lindroth3": 3, "lindroth4": 4}


def bayes_gmm(X, k_max, min_share, seed=1, alpha=0.01):
    """Dirichlet-process GMM with k_max components; K = components holding >= min_share of patients."""
    bg = BayesianGaussianMixture(n_components=k_max, covariance_type="full",
                                 weight_concentration_prior_type="dirichlet_process",
                                 weight_concentration_prior=alpha, n_init=5, max_iter=1000,
                                 reg_covar=1e-4, random_state=seed).fit(X)
    post = bg.predict_proba(X)
    share = np.bincount(post.argmax(1), minlength=k_max) / len(X)
    big = np.where(share >= min_share)[0]
    if len(big) == 0:
        big = np.array([share.argmax()])
    cl = post[:, big].argmax(1) + 1                    # small components -> most likely large one
    return len(big), cl, bg.weights_


def bayes_gmm_fixed(X, K, seed=1):
    """The same model with exactly K components (for the ARI at the true K)."""
    bg = BayesianGaussianMixture(n_components=K, covariance_type="full",
                                 weight_concentration_prior_type="dirichlet_distribution",
                                 n_init=5, max_iter=1000, reg_covar=1e-4, random_state=seed).fit(X)
    return bg.predict(X) + 1


def gap_statistic(X, k_max, B=20, seed=1):
    """k-means for K = 1..k_max+1 and the gap statistic; returns (K_gap, gap, s, classes per K)."""
    rng = np.random.default_rng(seed)
    Xc = X - X.mean(0)
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    Z = Xc @ Vt.T                                         # principal axes (reference box, Tibshirani)
    lo, hi = Z.min(0), Z.max(0)
    Ks = range(1, k_max + 2)
    logW, refW, cls = [], [], {}
    for K in Ks:
        km = KMeans(K, n_init=10, random_state=seed).fit(X)
        logW.append(np.log(km.inertia_)); cls[K] = km.labels_ + 1
        r = [np.log(KMeans(K, n_init=3, random_state=seed + b).fit(rng.uniform(lo, hi, Z.shape)).inertia_)
             for b in range(B)]
        refW.append((np.mean(r), np.std(r) * np.sqrt(1 + 1 / B)))
    gap = np.array([refW[i][0] - logW[i] for i in range(len(Ks))])
    s = np.array([refW[i][1] for i in range(len(Ks))])
    K_gap = next((K for K in range(1, k_max + 1) if gap[K - 1] >= gap[K] - s[K]), k_max)
    return K_gap, gap[:k_max], s[:k_max], {K: c for K, c in cls.items() if K <= k_max}


def get_args():
    a = argparse.ArgumentParser()
    a.add_argument("--run", required=True, help="folder of train_vae.py (latent.csv, metrics.json)")
    a.add_argument("--truth", help="CSV PatientID, z (simulation)")
    a.add_argument("--sim_dir", help="folder of the exported datasets: truth and true K from the run path "
                                     "runs_sim/<world>_w<weeks>_r<rep>/<setting>")
    a.add_argument("--k_true", type=int, help="true K (simulation; 1 = no subtypes, then no ARI)")
    a.add_argument("--k_max", type=int, default=5)
    a.add_argument("--min_share", type=float, default=0.05)
    a.add_argument("--active_thr", type=float, default=0.01)
    a.add_argument("--n_init", type=int, default=10)
    a.add_argument("--gap_B", type=int, default=20, help="reference datasets of the gap statistic")
    a.add_argument("--seed", type=int, default=1)
    return a.parse_args()


def main():
    args = get_args()
    run = Path(args.run)
    if args.sim_dir:                                       # names: <world>_w<weeks>_r<rep>/<setting>
        name = run.resolve().parent.name
        world = name.split("_w")[0]
        if world not in TRUE_K:
            raise SystemExit(f"unknown world {world}: add it to TRUE_K")
        args.truth = args.truth or str(Path(args.sim_dir) / f"{name}_truth.csv")
        args.k_true = args.k_true or TRUE_K[world]
    lat = pd.read_csv(run / "latent.csv", dtype={"PatientID": str})
    k = sum(c.startswith("mu_") for c in lat.columns)
    mu = lat[[f"mu_{i + 1}" for i in range(k)]].to_numpy()
    lv = lat[[f"logvar_{i + 1}" for i in range(k)]].to_numpy()
    kl_dim = (0.5 * (mu ** 2 + np.exp(lv) - lv - 1)).mean(0)         # over ALL patients
    active = np.where(kl_dim > args.active_thr)[0]
    X = mu[:, active]
    print(f"{run}: {len(lat)} patients, k = {k}, active dimensions {len(active)} {(active + 1).tolist()}")

    res, classes, best_post = [], {}, {}
    for K in range(1, args.k_max + 1):
        if len(active) == 0:
            res.append({"K": K, "BIC": np.nan if K > 1 else 0.0, "share_min": 1.0 if K == 1 else np.nan}); continue
        gm = GaussianMixture(K, covariance_type="full", n_init=args.n_init, reg_covar=1e-4,
                             max_iter=500, random_state=args.seed).fit(X)
        post = gm.predict_proba(X); cl = post.argmax(1) + 1
        share = np.bincount(cl, minlength=K + 1)[1:] / len(cl)
        res.append({"K": K, "BIC": gm.bic(X), "share_min": share.min(), "shares": share.round(3).tolist(),
                    "converged": bool(gm.converged_)})
        classes[K] = cl; best_post[K] = post.max(1)
    R = pd.DataFrame(res)
    ok = R.BIC.notna() & ((R.K == 1) | (R.share_min >= args.min_share))
    K_bic = int(R.K[ok].iloc[R.BIC[ok].values.argmin()]) if ok.any() else 1
    print(R[["K", "BIC", "share_min"]].round(3).to_string(index=False))
    print(f"chosen K (BIC, smallest subtype >= {args.min_share:.0%}): {K_bic}")

    cl_df = pd.DataFrame({"PatientID": lat.PatientID, "split": lat.split})
    for K, c in classes.items():
        cl_df[f"class_K{K}"] = c
    if K_bic in best_post:
        cl_df["post_max"] = best_post[K_bic]

    out = {"run": str(run), "k": k, "active": (active + 1).tolist(), "kl_dim": kl_dim.round(4).tolist(),
           "K_bic": K_bic, "bic": R.to_dict("records")}
    if len(active):
        K_gap, gap, s_gap, km_cls = gap_statistic(X, args.k_max, B=args.gap_B, seed=args.seed)
    else:
        K_gap, gap, s_gap, km_cls = 1, np.zeros(args.k_max), np.zeros(args.k_max), {K: np.ones(len(X), int) for K in range(1, args.k_max + 1)}
    for K, c in km_cls.items():
        cl_df[f"kmeans_K{K}"] = c
    print("k-means gap:", np.round(gap, 3).tolist(), "| chosen K (gap statistic):", K_gap)
    out["kmeans"] = {"K_gap": K_gap, "gap": gap.round(4).tolist(), "s": s_gap.round(4).tolist()}
    if len(active):
        K_dp, dp_cl, dp_w = bayes_gmm(X, args.k_max, args.min_share, seed=args.seed)
    else:
        K_dp, dp_cl, dp_w = 1, np.ones(len(X), int), np.r_[1.0, np.zeros(args.k_max - 1)]
    cl_df["bgmm"] = dp_cl
    print("Bayes-GMM weights:", np.round(np.sort(dp_w)[::-1], 3).tolist(), "| chosen K:", K_dp)
    out["bgmm"] = {"K_dp": K_dp, "weights": np.round(np.sort(dp_w)[::-1], 4).tolist()}
    cl_df.to_csv(run / "clusters.csv", index=False)
    if args.truth:
        tr = pd.read_csv(args.truth, dtype={"PatientID": str})
        z = cl_df[["PatientID"]].merge(tr, on="PatientID", how="left")["z"]
        if z.isna().any():
            raise SystemExit(f"{z.isna().sum()} patients without a true subtype")
        kt = args.k_true if args.k_true else int(tr.z.nunique())
        out["K_true"] = kt
        out["correct_K"] = K_bic == kt
        out["kmeans"]["correct_K"] = K_gap == kt
        out["bgmm"]["correct_K"] = K_dp == kt
        v = (cl_df.split == "val").to_numpy()
        if kt > 1:
            out["ARI_chosen"] = adjusted_rand_score(z, classes[K_bic]) if K_bic > 1 else 0.0
            out["ARI_trueK"] = adjusted_rand_score(z, classes[kt]) if kt in classes else None
            # only patients the encoder never trained on (validation), at the true K
            out["ARI_trueK_val"] = adjusted_rand_score(z[v], classes[kt][v]) if kt in classes else None
            out["kmeans"]["ARI_chosen"] = adjusted_rand_score(z, km_cls[K_gap]) if K_gap > 1 else 0.0
            out["kmeans"]["ARI_trueK"] = adjusted_rand_score(z, km_cls[kt]) if kt in km_cls else None
            out["kmeans"]["ARI_trueK_val"] = adjusted_rand_score(z[v], km_cls[kt][v]) if kt in km_cls else None
            out["bgmm"]["ARI_chosen"] = adjusted_rand_score(z, dp_cl) if K_dp > 1 else 0.0
            dp_kt = bayes_gmm_fixed(X, kt, seed=args.seed) if len(active) else np.ones(len(X), int)
            out["bgmm"]["ARI_trueK"] = adjusted_rand_score(z, dp_kt)
            out["bgmm"]["ARI_trueK_val"] = adjusted_rand_score(z[v], dp_kt[v])
        r3 = lambda d: {k_: (round(v_, 3) if isinstance(v_, float) else v_) for k_, v_ in d.items()
                        if k_ in ("K_true", "K_bic", "K_gap", "K_dp", "correct_K", "ARI_chosen", "ARI_trueK", "ARI_trueK_val")}
        print("GMM      ", r3(out)); print("k-means  ", r3({**out["kmeans"], "K_true": kt}))
        print("Bayes-GMM", r3({**out["bgmm"], "K_true": kt}))
    m = run / "metrics.json"
    if m.exists():
        out["vae"] = json.loads(m.read_text())["val"]
    (run / "cluster.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
