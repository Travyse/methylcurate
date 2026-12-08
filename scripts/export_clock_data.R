#!/usr/bin/env Rscript
#' Export CorticalAge and PCBrainAge model data to flat CSV files.
#'
#' Reads the R data files shipped with the original clock packages under
#' examples/CorticalClock and examples/calcPCBrainAge and writes them as
#' flat CSV files for consumption by scripts/build_clock_models.py.
#'
#' Usage: Rscript export_clock_data.R <repo_root> <out_dir>

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 2) {
  stop("Usage: Rscript export_clock_data.R <repo_root> <out_dir>")
}
repo_root <- normalizePath(args[[1]])
out_dir <- args[[2]]
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

load_one <- function(path) {
  env <- new.env()
  load(path, envir = env)
  obj_names <- ls(env)
  if (length(obj_names) != 1) {
    stop("Expected exactly one object in ", path, ", found: ", paste(obj_names, collapse = ", "))
  }
  get(obj_names, envir = env)
}

cortical_dir <- file.path(repo_root, "examples", "CorticalClock", "PredCorticalAge")
pcbrain_dir <- file.path(repo_root, "examples", "calcPCBrainAge", "data")

ref <- load_one(file.path(cortical_dir, "Ref_DNAm_brain_values.rdat"))
write.csv(
  data.frame(cpg = names(ref), ref_mean = as.numeric(ref)),
  file.path(out_dir, "ref_dnam_brain.csv"),
  row.names = FALSE,
  quote = FALSE
)

rotation <- rbind(
  load_one(file.path(pcbrain_dir, "rotation1.rda")),
  load_one(file.path(pcbrain_dir, "rotation2.rda")),
  load_one(file.path(pcbrain_dir, "rotation3.rda"))
)
write.csv(
  data.frame(cpg = rownames(rotation), rotation, check.names = FALSE),
  file.path(out_dir, "pcbrainage_rotation.csv"),
  row.names = FALSE,
  quote = FALSE
)

center <- c(
  load_one(file.path(pcbrain_dir, "centering1.rda")),
  load_one(file.path(pcbrain_dir, "centering2.rda"))
)
write.csv(
  data.frame(cpg = names(center), center = as.numeric(center)),
  file.path(out_dir, "pcbrainage_center.csv"),
  row.names = FALSE,
  quote = FALSE
)

model_fit <- load_one(file.path(pcbrain_dir, "modelFit.rda"))
write.csv(
  data.frame(coef = as.numeric(model_fit$coefs)),
  file.path(out_dir, "pcbrainage_coefs.csv"),
  row.names = FALSE,
  quote = FALSE
)
write.csv(
  data.frame(intercept = as.numeric(model_fit$intercept)),
  file.path(out_dir, "pcbrainage_intercept.csv"),
  row.names = FALSE,
  quote = FALSE
)

imputation <- load_one(file.path(pcbrain_dir, "imputeMissingBrainCpGs.rda"))
write.csv(
  data.frame(cpg = names(imputation), ref_mean = as.numeric(imputation)),
  file.path(out_dir, "pcbrainage_imputation.csv"),
  row.names = FALSE,
  quote = FALSE
)

cat("Exported clock data to", out_dir, "\n")
