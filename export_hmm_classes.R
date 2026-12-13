# export_hmm_classes.R - HMM subtypes per patient as CSV, for the comparison with the VAE clusters
#
# Run in the folder of fit_real.R (where real_out_kg_s4/ ... are). Reads the fitted HMMs and writes
# hmm_classes.csv: PatientID + for every model and K: class (highest posterior), its posterior and the
# posterior of every subtype. Patient-level: stays on the hospital machine.
#   Rscript export_hmm_classes.R
#   HMM_DIRS="shared=real_out_kg_s4,unshared=real_out_kg_s4_un" KS=2,4 WEEKS=6 Rscript export_hmm_classes.R
# Then copy hmm_classes.csv next to the VAE runs (compare_vae_hmm.py).

dirs  <- Sys.getenv("HMM_DIRS", "shared=real_out_kg_s4,unshared=real_out_kg_s4_un")
dirs  <- strsplit(strsplit(dirs, ",")[[1]], "=")
dirs  <- setNames(sapply(dirs, `[`, 2), sapply(dirs, `[`, 1))
Ks    <- as.integer(strsplit(Sys.getenv("KS", "2,4"), ",")[[1]])
weeks <- as.numeric(Sys.getenv("WEEKS", "6"))

out <- NULL
for (m in names(dirs)) for (K in Ks) {
  f <- file.path(dirs[[m]], sprintf("fit_w%g_K%d.rds", weeks, K))
  if (!file.exists(f)) { message("not found (skipped): ", f); next }
  x <- readRDS(f)
  stopifnot(!is.null(x$ids), !is.null(x$class), !is.null(x$post), length(x$ids) == length(x$class))
  pre <- sprintf("%s_K%d", m, K)
  d <- data.frame(PatientID = as.character(x$ids), cls = as.integer(x$class),
                  pmax = round(apply(x$post, 1, max), 4))
  P <- round(x$post, 4); colnames(P) <- paste0(pre, "_p", seq_len(ncol(P)))
  names(d)[2:3] <- c(pre, paste0(pre, "_pmax"))
  d <- cbind(d, P)
  out <- if (is.null(out)) d else merge(out, d, by = "PatientID", all = TRUE)
  cat(sprintf("%s K = %d: %d patients, shares %s\n", m, K, nrow(d),
              paste(round(100 * prop.table(table(d[[pre]]))), collapse = " / ")))
}
if (is.null(out)) stop("no fit found: check HMM_DIRS (folders of fit_real.R output)")
write.csv(out, "hmm_classes.csv", row.names = FALSE)
cat("written: hmm_classes.csv (", nrow(out), " patients, columns: ", paste(names(out)[-1], collapse = ", "), ")\n", sep = "")
