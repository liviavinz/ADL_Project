# fig_posterior_map_vae.R - the HMM posterior map (fig_posterior_map.R) coloured by the VAE subtype (12 Dec)
#
# Same layout as fig_posterior_map.R: the four HMM subtypes at the corners of a square, each patient at the average of
# the corners weighted by their HMM posterior probabilities. Colour = VAE group (K = 2), opacity = the HMM posterior
# of the most probable subtype. Corner labels give the share of each HMM subtype's posterior mass in the high-burden
# VAE group. Shows whether the VAE split follows the HMM subtypes (nesting) on the HMM's own scale.
#
# Input: HMM posteriors from hmm_classes.csv (PatientID, <HMM_COL>_p1.._p4; default) or HMM_FIT=<fit rds>,
#        VAE clusters from <VAE_RUN>/clusters.csv (column kmeans_K2).
# Usage (Code/VAE_model):
#   VAE_RUN=runs/vae_ar Rscript fig_posterior_map_vae.R
#   options: HMM_CSV (default hmm_classes.csv), HMM_COL (shared_K4), HMM_FIT (rds instead of the CSV),
#            LABELS (HMM subtypes 1..4), VAE_LABELS ("low burden,high burden" = VAE cluster 1, 2),
#            ORDER (corner order clockwise from top left, default 1,2,3,4), OUT (png name)
suppressPackageStartupMessages({ library(dplyr); library(ggplot2) })
env <- function(x, d) { v <- Sys.getenv(x, ""); if (nzchar(v)) v else d }
LABS  <- trimws(strsplit(env("LABELS", "persistent,coma-alternating,resolving,relapsing"), ",")[[1]])
VLABS <- trimws(strsplit(env("VAE_LABELS", "low burden,high burden"), ",")[[1]])
run   <- env("VAE_RUN", "runs/vae_ar")
ORD   <- as.integer(strsplit(env("ORDER", "1,2,3,4"), ",")[[1]])
out   <- env("OUT", file.path(run, "fig_posterior_map_vae.png"))

# ---- HMM posteriors ----
if (nzchar(Sys.getenv("HMM_FIT"))) {
  f <- readRDS(Sys.getenv("HMM_FIT")); ids <- as.character(f$ids); P <- as.matrix(f$post)
} else {
  hc <- read.csv(env("HMM_CSV", "hmm_classes.csv"), check.names = FALSE, stringsAsFactors = FALSE)
  hcol <- env("HMM_COL", "shared_K4")
  pc <- grep(paste0("^", hcol, "_p[0-9]+$"), names(hc), value = TRUE)
  pc <- pc[order(as.integer(sub(paste0("^", hcol, "_p"), "", pc)))]
  if (length(pc) != 4) stop("need 4 columns ", hcol, "_p1.._p4; found: ", paste(pc, collapse = ", "))
  ids <- as.character(hc$PatientID); P <- as.matrix(hc[, pc])
}
ok <- complete.cases(P); ids <- ids[ok]; P <- P[ok, , drop = FALSE]; P <- P / rowSums(P)

# ---- VAE groups ----
cl <- read.csv(file.path(run, "clusters.csv"), check.names = FALSE, stringsAsFactors = FALSE)
v  <- as.integer(cl$kmeans_K2); if (min(v) == 0) v <- v + 1L
vae <- v[match(ids, as.character(cl$PatientID))]
keep <- !is.na(vae); ids <- ids[keep]; P <- P[keep, , drop = FALSE]; vae <- vae[keep]
cat(length(ids), "patients with HMM posteriors and a VAE group\n")

# ---- layout as in fig_posterior_map.R ----
corner <- matrix(c(-1, 1, 1, 1, 1, -1, -1, -1), ncol = 2, byrow = TRUE)   # clockwise from top left
C <- matrix(NA_real_, 4, 2); C[ORD, ] <- corner
xy <- P %*% C
maxp <- apply(P, 1, max)
D <- tibble(x = xy[, 1], y = xy[, 2], vae = factor(VLABS[vae], levels = VLABS), maxp = maxp)
D <- D[sample(nrow(D)), ]                                                 # no group drawn on top of the other

hi <- which(VLABS == VLABS[2])
mass_hi <- colSums(P[vae == hi, , drop = FALSE]) / colSums(P)              # share of each subtype's mass in high burden
cat("share of each HMM subtype's posterior mass in", VLABS[2], ":\n")
print(setNames(round(100 * mass_hi), LABS))
cat("mean x position (left = persistent/relapsing side):",
    paste(sprintf("%s %.2f", VLABS, tapply(D$x, D$vae, mean)), collapse = ", "), "\n")

vcol <- setNames(c("#5DADE2", "#A93226"), VLABS)
lab_df <- tibble(x = C[, 1], y = C[, 2] * 1.07, hj = ifelse(C[, 1] < 0, 0, 1), vj = ifelse(C[, 2] > 0, 0, 1),
                 txt = sprintf("%s\n%.0f%% in %s", LABS, 100 * mass_hi, VLABS[2]))
p <- ggplot(D, aes(x, y)) +
  annotate("rect", xmin = -1, xmax = 1, ymin = -1, ymax = 1, fill = NA, colour = "grey80", linewidth = 0.3) +
  annotate("point", x = 0, y = 0, shape = 3, colour = "grey55", size = 2) +
  geom_point(aes(colour = vae, alpha = maxp), size = 0.7, stroke = 0) +
  annotate("point", x = C[, 1], y = C[, 2], colour = "grey35", size = 2.4, shape = 15) +
  geom_text(data = lab_df, aes(x = x, y = y, label = txt, hjust = hj, vjust = vj),
            size = 7 / .pt, lineheight = 0.95, colour = "grey20") +
  scale_colour_manual(values = vcol, name = "VAE group") +
  scale_alpha_continuous(range = c(0.15, 0.9), limits = c(0.25, 1), breaks = c(.4, .6, .8, 1),
                         name = "HMM posterior of the\nmost probable subtype") +
  coord_equal(xlim = c(-1.08, 1.08), ylim = c(-1.38, 1.38), clip = "off") +
  theme_void(base_size = 9) +
  theme(legend.position = "bottom", legend.box = "vertical", legend.title = element_text(size = 8),
        legend.text = element_text(size = 7), plot.margin = margin(6, 6, 6, 6)) +
  guides(colour = guide_legend(override.aes = list(size = 2.5, alpha = 1), order = 1),
         alpha = guide_legend(override.aes = list(size = 2, colour = "grey20"), nrow = 1, order = 2))
ggsave(out, p, width = 4.5, height = 5.6, dpi = 400, bg = "white")
cat("written:", out, "\n")