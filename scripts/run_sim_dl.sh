#!/bin/bash
#SBATCH --job-name=simdl
#SBATCH --partition=earth-3
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=0-12:00:00
#SBATCH --output=logs/simdl_%A_%a.out
#
# run_sim_dl.sh - DL chain on ONE simulated dataset (one array task = one dataset of sim_vae/):
#   pretraining -> VAE with each decoder -> GMM on mu (K = 1-5, BIC + 5%) -> ARI with the true subtypes
# Datasets: shipped in sim_vae/ (<world>_w6_r<rep>_grid.csv + _truth.csv); the R generator
#   that produced them used the thesis HMM fits on the private data and is not in this repo.
#
# Usage (from the repository root; the Python lives in src/, the sim datasets in sim_vae/):
#   mkdir -p logs
#   check once: SLURM_ARRAY_TASK_ID=1 PRE_ARGS="--epochs 2" VAE_ARGS="--epochs 3 --anneal 1" bash scripts/run_sim_dl.sh
#   all:        n=$(ls sim_vae/*_grid.csv | wc -l); sbatch --array=1-$n scripts/run_sim_dl.sh
#   summary:    python3 src/summarise_sim_dl.py --hmm stage3_reps.csv
# Options (env): DATA_DIR=sim_vae OUT_DIR=runs_sim
#                CONFIGS = settings "decoder:k:beta", default "mlp:8:1 transformer:8:1 ar:8:1"
#                  phase 2 (tuning, best decoder D):  CONFIGS="D:4:0.5 D:4:1 D:4:2 D:8:0.5 D:8:2 D:16:0.5 D:16:1 D:16:2"
#                  folder per setting: <decoder> for k 8 / beta 1 (phase 1), else <decoder>_k<k>_b<beta>
#                ARCH = transformer (default) | lstm: encoder of the pretraining; with lstm the folders get
#                  the suffix _lstm (pre_lstm/, ar_lstm/ ...), so both encoders sit side by side
#                PRE_ARGS / VAE_ARGS extra arguments
#                PY = the Python with torch, sklearn, pandas (default: the micromamba env "pytorch"
#                     that python-pytorch-mnist-gpu/load_env.sh creates; load_env.sh itself is NOT
#                     sourced: it does not activate the env and its "set -u" would break this script)
# A dataset / decoder already done (cluster.json exists) is skipped -> resubmitting is safe.

cd "$(dirname "$0")/.."                 # repo root, so sim_vae/ and src/ resolve wherever it is launched
PY=${PY:-/cfs/earth/scratch/${USER}/.conda/envs/pytorch/bin/python}
PRE_ARGS=${PRE_ARGS:-}; VAE_ARGS=${VAE_ARGS:-}
ARCH=${ARCH:-transformer}; if [ "$ARCH" = "transformer" ]; then SFX=""; else SFX="_$ARCH"; fi
DATA_DIR=${DATA_DIR:-sim_vae}; OUT_DIR=${OUT_DIR:-runs_sim}
CONFIGS=${CONFIGS:-"mlp:8:1 transformer:8:1 ar:8:1"}
TASK=${SLURM_ARRAY_TASK_ID:?set SLURM_ARRAY_TASK_ID (1..number of datasets)}

GRID=$(ls "$DATA_DIR"/*_grid.csv | sort | sed -n "${TASK}p")
[ -n "$GRID" ] || { echo "no dataset number $TASK in $DATA_DIR"; exit 1; }
NAME=$(basename "$GRID" _grid.csv); TRUTH="$DATA_DIR/${NAME}_truth.csv"
WORLD=${NAME%%_w[0-9]*}
case $WORLD in
  med_null) KT=1;; med_exprnull) KT=1;; med_cur) KT=2;; lindroth3) KT=3;; lindroth4) KT=4;;
  *) echo "unknown world $WORLD: add its true K to run_sim_dl.sh"; exit 1;;
esac
echo "task $TASK: $NAME (world $WORLD, true K $KT) start $(date)"
$PY -c "import torch, sklearn, pandas; print('torch', torch.__version__, '| threads', torch.get_num_threads())" || exit 1
set -e

D="$OUT_DIR/$NAME"
if [ ! -f "$D/pre$SFX/best.pt" ]; then
  $PY src/train_pretrain.py --data "$GRID" --arch "$ARCH" --out "$D/pre$SFX" $PRE_ARGS
fi
for C in $CONFIGS; do
  IFS=: read -r DEC KK BB <<< "$C"
  if [ "$KK" = "8" ] && [ "$BB" = "1" ]; then S="$DEC$SFX"; else S="${DEC}_k${KK}_b${BB}$SFX"; fi
  if [ -f "$D/$S/cluster.json" ]; then echo "done already: $D/$S"; continue; fi
  $PY src/train_vae.py --data "$GRID" --pretrained "$D/pre$SFX/best.pt" --decoder "$DEC" --k "$KK" --beta "$BB" --out "$D/$S" $VAE_ARGS
  $PY src/cluster_latent.py --run "$D/$S" --sim_dir "$DATA_DIR"
done
echo "end $(date)"
