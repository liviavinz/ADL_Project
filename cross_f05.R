# cross_f05.R - VAE K = 2 x shared HMM K = 4 (most probable subtype): n and crude F05 % per cell.
# Shows whether the HMM course types still differ INSIDE a VAE group (e.g. coma-alternating vs resolving
# inside the low-burden group). Descriptive, crude, most probable class (not BCH).
# Output is aggregate only (cell counts, %) -> may be shared. Cells with n < 10 are shown as "<10".
#
#   VAE_RUN=runs/vae_ar Rscript cross_f05.R
# env: VAE_RUN (folder with clusters.csv), HMM (hmm_classes.csv), PT (patient_table.rds),
#      HMM_COL (shared_K4), LABELS (HMM subtype names in class order), OUT (csv)
run    <- Sys.getenv("VAE_RUN", "runs/vae_ar")
hmmf   <- Sys.getenv("HMM", "hmm_classes.csv")
ptf    <- Sys.getenv("PT", "patient_table.rds")
hcol   <- Sys.getenv("HMM_COL", "shared_K4")
labs   <- strsplit(Sys.getenv("LABELS", "persistent,coma-alternating,resolving,relapsing"), ",")[[1]]
out    <- Sys.getenv("OUT", file.path(run, "cross_f05_K2xK4.csv"))
HIGH   <- c("persistent", "relapsing")       # used only to name the VAE groups

vae <- read.csv(file.path(run, "clusters.csv"), colClasses = c(PatientID = "character"))[, c("PatientID", "kmeans_K2")]
hmm <- read.csv(hmmf, colClasses = c(PatientID = "character"))[, c("PatientID", hcol)]
pt  <- readRDS(ptf); pt$PatientID <- as.character(pt$PatientID)
if (!"delirium_icd" %in% names(pt)) stop("patient_table has no column delirium_icd")
oc  <- intersect(c("delirium_icd", "death_90d_post_icu"), names(pt))
d <- merge(merge(vae, hmm, by = "PatientID"), pt[, c("PatientID", oc)], by = "PatientID")
cat(nrow(d), "patients in VAE, HMM and patient_table\n")

d$hmm <- factor(labs[d[[hcol]]], levels = labs)
# name the VAE groups: the one holding more persistent + relapsing patients = high burden
sh <- tapply(d$hmm %in% HIGH, d$kmeans_K2, mean)
hi <- as.integer(names(which.max(sh)))
d$vae <- factor(ifelse(d$kmeans_K2 == hi, "VAE high burden", "VAE low burden"),
                levels = c("VAE low burden", "VAE high burden"))
cat(sprintf("VAE group %d = high burden (%.0f%% persistent/relapsing vs %.0f%%)\n", hi, 100 * max(sh), 100 * min(sh)))

cell <- function(x) {
  n <- length(x); y <- x[!is.na(x)]
  if (n < 10) return(c(n = "<10", pct = ""))
  c(n = as.character(n), pct = if (length(y) >= 10) sprintf("%.0f%% (n=%d)", 100 * mean(as.numeric(y)), length(y)) else "")
}
rows <- list()
for (v in c(levels(d$vae), "all")) for (h in c(levels(d$hmm), "all")) {
  s <- d[(v == "all" | d$vae == v) & (h == "all" | d$hmm == h), ]
  r <- data.frame(vae = v, hmm = h, n = cell(s$delirium_icd)["n"], F05 = cell(s$delirium_icd)["pct"])
  if ("death_90d_post_icu" %in% oc) r$death90_crude <- cell(s$death_90d_post_icu)["pct"]
  rows[[length(rows) + 1]] <- r
}
tab <- do.call(rbind, rows); rownames(tab) <- NULL
write.csv(tab, out, row.names = FALSE)
print(tab, right = FALSE)
cat("\nF05: crude % among patients with a diagnosis record (n in brackets). death90 crude, ICU survivors with",
    "follow-up as coded in patient_table. Written:", out, "\n")