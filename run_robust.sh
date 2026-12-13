#!/usr/bin/env bash
# run_robust.sh - VAE robustness on the real data (hospital machine). Same settings as runs/vae_ar
# (ar decoder, k 8, beta 1, k-means + gap); only the seed changes.
#   bash run_robust.sh            # part A: VAE seeds 2-5 from the existing encoder (runs/pre1)
#   PRETRAIN=1 bash run_robust.sh # part B too: a new pretraining (seed 2) + VAE on it (overnight)
# Finished steps are skipped, so you can rerun after an error.
set -e
DATA=${DATA:-model_data_real_kg.csv}
PRE=${PRE:-runs/pre1/best.pt}
REF=${REF:-runs/vae_ar}              # seed 1 (existing)
LSTM=${LSTM:-runs/vae_ar_lstm}       # existing LSTM VAE, if the folder exists
SEEDS=${SEEDS:-"2 3 4 5"}

vae () {  # vae <pretrained best.pt> <seed> <out>
  [ -f "$3/latent.csv" ] || python3 train_vae.py --data "$DATA" --pretrained "$1" --decoder ar --k 8 --beta 1 --seed "$2" --out "$3"
  [ -f "$3/cluster.json" ] || python3 cluster_latent.py --run "$3"
}

# A. VAE seeds: same encoder, new init of pooling/heads/decoder, new batch order and sampling
RUNS=""
for s in $SEEDS; do vae "$PRE" "$s" "runs/vae_ar_s$s"; RUNS="$RUNS runs/vae_ar_s$s"; done

# B. new pretraining seed (new 90/10 split, new masks, new init) + VAE on it
if [ "${PRETRAIN:-0}" = "1" ]; then
  [ -f runs/pre2/best.pt ] || python3 train_pretrain.py --data "$DATA" --seed 2 --out runs/pre2
  vae runs/pre2/best.pt 1 runs/vae_ar_pre2
  RUNS="$RUNS runs/vae_ar_pre2"
fi
[ -d "$LSTM" ] && RUNS="$RUNS $LSTM"

python3 robust_summary.py --ref "$REF" --runs $RUNS --out runs/robust_summary.csv