#!/usr/bin/env bash
# run_tests.sh - checks the DL code on fake data (no real data needed)
# Run from the repository root:  bash scripts/run_tests.sh
set -e
cd "$(dirname "$0")/.."                       # repo root, whatever the caller's CWD
export PYTHONPATH="$PWD/src:$PWD/tests"        # so the flat imports (bin_tokens, model, ...) resolve
python3 tests/make_test_data.py
python3 tests/test_tokens.py
python3 tests/test_bucketing.py
python3 tests/test_masking.py
python3 src/train_pretrain.py --fake 800 --epochs 30 --out runs/fake
python3 tests/test_model.py
python3 src/plots/plot_log.py runs/fake
python3 src/train_pretrain.py --fake 800 --epochs 15 --arch lstm --out runs/fake_lstm
python3 tests/test_vae.py
python3 -c "from make_test_data import fake_cohort; fake_cohort(800, seed=1, with_truth=True)[1].to_csv('runs/fake_truth.csv', index=False)"
python3 src/train_vae.py --fake 800 --pretrained runs/fake/best.pt --decoder mlp --epochs 25 --anneal 8 --patience 6 --out runs/fake_vae_mlp
python3 src/cluster_latent.py --run runs/fake_vae_mlp --truth runs/fake_truth.csv --k_true 3
python3 src/train_vae.py --fake 800 --pretrained runs/fake_lstm/best.pt --decoder ar --epochs 25 --anneal 8 --patience 6 --out runs/fake_vae_ar_lstm
python3 src/cluster_latent.py --run runs/fake_vae_ar_lstm --truth runs/fake_truth.csv --k_true 3
echo
echo "ALL TESTS PASSED (fake data: 3 built-in types, ARI at K = 3 should be high)"
