# export_sim_for_vae.R - Stage 3 datasets as CSV for the VAE (5 Dec)
#
# Regenerates the datasets of run_stage3.R with the SAME calls and seeds (seed = rep, n = 3,024,
# window 6 weeks) and writes them in the format of model_data_real_kg.csv, so the DL chain
# (train_pretrain.py -> VAE -> GMM) runs on exactly the datasets the shared HMM was fitted on.
# The HMM results for the same datasets are in stage3_reps.csv (K chosen, ARI at the true K, benchmark).
#
# Per world x rep:
#   <OUT_DIR>/<world>_w<weeks>_r<rep>_grid.csv    PatientID, bin, cons, item2-8, e_ass_<5 classes>, v_air
#   <OUT_DIR>/<world>_w<weeks>_r<rep>_truth.csv   PatientID, z (true subtype)
# Only the included patients of the run (D$ids) and bins 1 .. weeks x 21.
# Simulated data only (no patient data).
#
# Usage (HPC, in the stage_2 folder, as run_stage3.sh):
#   R=/path/to/.conda/envs/rsim/bin/Rscript
#   test first:  N_OBS=300 WORLDS=med_cur REPS=1 OUT_DIR=sim_vae_test $R export_sim_for_vae.R
#   then:        $R export_sim_for_vae.R                 (4 worlds x reps 1-5)
#   options:     WORLDS=med_null,med_cur,lindroth3,lindroth4  REPS=1:5  WEEKS=6  N_OBS=3024  OUT_DIR=sim_vae

suppressPackageStartupMessages({ library(dplyr) })
source("stage3_layer.R")                         # methods_lag.R + K-subtype worlds (as run_stage3.R)
source("stage2_design.R")                        # default_cfg, s2_variants

n_obs   <- as.integer(Sys.getenv("N_OBS", 3024))
weeks   <- as.integer(Sys.getenv("WEEKS", 6))
reps    <- eval(parse(text = Sys.getenv("REPS", "1:5")))
worlds  <- strsplit(Sys.getenv("WORLDS", "med_null,med_cur,lindroth3,lindroth4"), ",")[[1]]
out_dir <- Sys.getenv("OUT_DIR", "sim_vae")
variant <- Sys.getenv("VARIANT", "co_ass_lag")   # only decides which patients s2_data includes
tfile   <- Sys.getenv("TARGETS_STAGE1", "targets_stage1.csv")
dir.create(out_dir, showWarnings = FALSE)

inp <- read_inputs(tfile, S_ar = 3)
v   <- s2_variants[match(variant, s2_variants$variant), ]
stopifnot(nrow(v) == 1)
H   <- as.integer(weeks * 21)
expo <- paste0("e_ass_", c("sdv", "opi", "bzd", "ap", "a2"))
need <- c("PatientID", "bin", "cons", paste0("item", 2:8), expo, "v_air")

summ <- list()
for (wd in worlds) {
  wr <- readRDS(file.path("worlds", paste0("world_", wd, "_stage2.rds")))
  if (!identical(wr$generator, stage2_generator_version))
    stop("world ", wd, " built with generator ", wr$generator, ", loaded ", stage2_generator_version)
  w <- wr$par
  for (r in reps) {
    t0  <- Sys.time()
    sim <- simulate_world(w, inp, n_obs = n_obs, seed = r)          # = run_stage3.R line 93
    cl_w <- if (is.null(w$meds)) med_classes else w$meds$classes
    D <- s2_data(sim, weeks, timing = v$timing, airway = v$airway, dose = v$dose, classes = cl_w,
                 cov_items = v$cov_items,
                 coma_classes = if (identical(v$coma_cls, "sedating")) intersect(coma_like, cl_w) else NULL,
                 miss_items = isTRUE(v$miss_ch))                    # = run_stage3.R lines 96-99

    md <- as.data.frame(sim$model_data)
    if (wd == worlds[1] && r == reps[1]) {
      cat("columns of sim$model_data:\n"); print(names(md))
      cat("first rows:\n"); print(head(md, 4))
    }
    # drug classes absent from this world: exposure 0 (the tokenizer needs all five columns)
    for (e in setdiff(expo, names(md))) { md[[e]] <- 0; message(wd, ": no column ", e, " -> set to 0") }
    if (!"v_air" %in% names(md)) { md$v_air <- 0L; message(wd, ": no v_air -> set to 0") }
    if (length(m <- setdiff(need, names(md))))
      stop("sim$model_data lacks ", paste(m, collapse = ", "), " - columns are: ", paste(names(md), collapse = ", "))

    md <- md[md$PatientID %in% D$ids & md$bin >= 1 & md$bin <= H, need]
    md <- md[order(md$PatientID, md$bin), ]
    md$cons <- as.character(md$cons)
    md$v_air <- as.integer(md$v_air)
    # as the real export (model_data.R M2): exposure and airway 0 in EMPTY bins (no assessment, no
    # time point); the simulator keeps the drug level there
    empty <- is.na(md$cons) & rowSums(!is.na(md[, paste0("item", 2:8)])) == 0
    n_set <- sum(empty & (rowSums(md[, expo] != 0) > 0 | md$v_air != 0))
    md[empty, expo] <- 0
    md$v_air[empty] <- 0L
    if (wd == worlds[1] && r == reps[1])
      cat(sprintf("empty bins: %d; exposure / airway set to 0 in %d of them (as model_data.R)\n", sum(empty), n_set))

    # checks: same format as model_data.R (bins 1, 2, 3, ... without gaps, every included patient)
    gaps <- md %>% group_by(PatientID) %>% summarise(ok = min(bin) == 1 && all(diff(bin) == 1), .groups = "drop")
    if (!all(gaps$ok)) stop(wd, " rep ", r, ": ", sum(!gaps$ok), " patients without bins 1, 2, 3, ... (is `bin` counted from time zero?)")
    if (n_distinct(md$PatientID) != length(D$ids)) stop(wd, " rep ", r, ": patients in the grid ", n_distinct(md$PatientID), " vs included ", length(D$ids))
    if (any(md[, expo] < 0 | md[, expo] >= 1, na.rm = TRUE) || anyNA(md[, expo])) stop(wd, ": exposure NA or outside [0, 1)")
    bad <- setdiff(unique(na.omit(md$cons)), c("coma", cons_cats))
    if (length(bad)) stop(wd, ": unknown cons values ", paste(bad, collapse = ", "))

    truth <- sim$truth[match(D$ids, sim$truth$PatientID), c("PatientID", "z")]
    stem  <- file.path(out_dir, sprintf("%s_w%d_r%03d", wd, weeks, r))
    write.csv(md, paste0(stem, "_grid.csv"), row.names = FALSE, na = "NA")
    write.csv(truth, paste0(stem, "_truth.csv"), row.names = FALSE)

    n_items <- rowSums(!is.na(md[, paste0("item", 2:8)]))
    summ[[length(summ) + 1]] <- data.frame(
      world = wd, rep = r, patients = n_distinct(md$PatientID), bins = nrow(md),
      pct_coma = round(100 * mean(md$cons %in% "coma"), 1),
      pct_arousable = round(100 * mean(n_items > 0), 1),
      pct_empty = round(100 * mean(is.na(md$cons) & n_items == 0), 1),
      subtypes = paste(table(truth$z), collapse = "/"),
      sec = round(as.numeric(difftime(Sys.time(), t0, units = "secs"))))
    cat(sprintf("%s rep %d: %d patients, %d bins -> %s_grid.csv\n", wd, r, n_distinct(md$PatientID), nrow(md), stem))
  }
}
S <- bind_rows(summ)
cat("\n=== exported datasets ===\n"); print(S, row.names = FALSE)
cat("(real cohort for comparison: 3,024 patients, 100,054 bins)\n")
write.csv(S, file.path(out_dir, "export_summary.csv"), row.names = FALSE)
