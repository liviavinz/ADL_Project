# Course subtypes of ICU delirium — unsupervised clustering with a VAE

Code for the Advanced Deep Learning project. It asks whether a variational autoencoder
(VAE), with no assumptions about the number of states or a first-order Markov course, finds
course subtypes of ICU delirium, and whether they agree with the mixture hidden Markov
model (HMM) of the thesis.

Each patient's 8-hourly course (single ICDSC items, RASS, medication, airway) is turned
into a sequence of tokens. The pipeline has three steps, run identically on every dataset:

1. **Masked pretraining** of an encoder (BERT-style) — one transformer and one BiLSTM
   encoder of matched size, to test whether self-attention matters for courses this short.
2. **VAE** whose encoder is the pretrained one, compressing each patient into a latent
   distribution.
3. **Clustering** of the latent means into subtypes.

Model options and hyperparameters were selected and tested on a **simulation study** (true
subtypes known), then the chosen setting was applied to the **real cohort**. The full
write-up, with results, is in [`report.pdf`](report.pdf) (source in [`report/`](report/)).

## Data

The analysis uses routine clinical records from the ICU of the University Hospital Zurich.
**These data cannot be shared and are not in this repository — this is code only.** The
test suite and the `--fake` flags generate synthetic cohorts, so the code runs without the
real data.

## Layout

```
src/        model + pipeline code (flat package; modules import each other by name)
              bin_tokens, masking, model, vae      core: tokenization, encoders, VAE
              train_pretrain, train_vae            training
              cluster_latent                       clustering
              robust_summary, summarise_sim_dl     result summaries
              plots/plot_log, plots/plot_vae_curves   training-curve figures
tests/      self-contained tests on fake data (make_test_data.py builds the cohorts)
scripts/    run_sim_dl.sh (simulation pipeline, SLURM array), run_tests.sh
report.pdf  the compiled report (14 pp); LaTeX source in report/
report/     report.tex, refs.bib, tables/, figures/ (PNGs + TikZ figure sources)
sim_vae/    simulation input datasets (<world>_w6_r<rep>_grid.csv + _truth.csv)
results/    committed CSV outputs: simulation/ (selection + confirmation) and real_data/
```

Training outputs are written to `runs/` (and `runs_sim/`), which are git-ignored and
regenerated locally.

## Requirements

Python 3 with `torch`, `numpy`, `pandas`, `scikit-learn` and `matplotlib`. There is no GPU
requirement; the courses are short and everything runs on CPU.

The `src/` modules import each other as flat siblings, so run the scripts from the
repository root with `src/` on the path, e.g. `PYTHONPATH=src python src/train_vae.py ...`
(the shell drivers in `scripts/` set this up themselves).

## Running

```bash
# Verify the code on synthetic data (no real data needed):
bash scripts/run_tests.sh

# One manual pass of the pipeline (replace <grid.csv> with a dataset from sim_vae/):
PYTHONPATH=src python src/train_pretrain.py --data <grid.csv> --arch transformer --out runs/pre1
PYTHONPATH=src python src/train_vae.py --data <grid.csv> --pretrained runs/pre1/best.pt \
    --decoder ar --k 8 --beta 1 --out runs/vae_ar
PYTHONPATH=src python src/cluster_latent.py --run runs/vae_ar --sim_dir sim_vae
```

The simulation study was run on the ZHAW high-performance computing (HPC) cluster as a
SLURM job array (`scripts/run_sim_dl.sh`, one array task per dataset) and summarised with
`src/summarise_sim_dl.py`. The script carries usage notes in its header and is
cluster-specific (paths, the Python environment), so adapt those before running elsewhere.

The real-data analysis (training on the clinical cohort, the robustness seeds, and the
comparison with the thesis HMM) used the same `src/` pipeline, but its driver and glue
scripts read the private clinical data and the thesis HMM outputs, so they are not included
here. This repository is the part of the project that runs on the shipped simulation and
synthetic data.

## License

Released under the [MIT License](LICENSE). The license covers the code only; it does not
grant any rights to the clinical data, which are not part of this repository.
