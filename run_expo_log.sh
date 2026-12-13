#!/bin/bash
# run_expo_log.sh - sensitivity run (12 Dec): medication as log(1 + S) for sedatives, opioids, benzodiazepines
# (as in the HMM) instead of x = S/(1+S). Transformer reference setting, seed 1: pretraining -> VAE -> clustering,
# then agreement with the reference run runs/vae_ar.
#
# Needs the patched bin_tokens.py (EXPO_LOG switch) and train_pretrain.py (records expo_log).
# The primary runs are untouched: without EXPO_LOG=1 everything behaves as before.
# Run in Code/VAE_model with the dl_env active:   nohup bash run_expo_log.sh > runs/expo_log.txt 2>&1 &
set -euo pipefail
export EXPO_LOG=1                       # every python call below reads the exposures as log(1 + S)

PRE=runs/pre_explog                      # new pretraining folder
VAE=runs/vae_ar_explog                   # new VAE folder (k 8, beta 1, ar decoder, as runs/vae_ar)

# 1. masked pretraining, transformer, seed 1 (same split and masks as runs/pre1: the split depends only on the seed)
python3 train_pretrain.py --data model_data_real_kg.csv --out "$PRE" --arch transformer --seed 1
python3 -c "import torch; c = torch.load('$PRE/best.pt', weights_only=False); print('expo_log in checkpoint:', c['args'].get('expo_log'), '| best epoch', c['epoch'])"

# 2. VAE (ar decoder, k 8, beta 1, seed 1 - as runs/vae_ar in run_robust.sh) and 3. clustering (k-means + gap)
python3 train_vae.py --data model_data_real_kg.csv --pretrained "$PRE/best.pt" --decoder ar --k 8 --beta 1 --seed 1 --out "$VAE"
python3 cluster_latent.py --run "$VAE"

# 4. agreement with the reference run (ARI of the K = 2 and K = 3 partitions)
python3 - <<'EOF'
import pandas as pd
from sklearn.metrics import adjusted_rand_score as ari
a = pd.read_csv("runs/vae_ar/clusters.csv", dtype={"PatientID": str}).set_index("PatientID")
b = pd.read_csv("runs/vae_ar_explog/clusters.csv", dtype={"PatientID": str}).set_index("PatientID")
ids = a.index.intersection(b.index)
print(f"patients in both: {len(ids)}")
for k in (2, 3):
    c = f"kmeans_K{k}"
    if c in a and c in b:
        print(f"K = {k}: ARI reference vs log(1+S) = {ari(a.loc[ids, c], b.loc[ids, c]):.3f}; "
              f"sizes log run: {b.loc[ids, c].value_counts(normalize=True).round(3).to_dict()}")
for f in ("runs/vae_ar", "runs/vae_ar_explog"):
    print(f, "columns:", ", ".join(pd.read_csv(f + "/clusters.csv", nrows=1).columns))
EOF
# 5. the same summary as for the seeds (K by gap, active dims, val loss, sizes, ARI with runs/vae_ar)
python3 robust_summary.py --ref runs/vae_ar --runs "$VAE" --out runs/robust_explog.csv
echo "done. Bring back: $PRE/log.csv (last lines), the K chosen by cluster_latent (printed above), the ARI lines and runs/robust_explog.csv."