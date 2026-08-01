# ============================================================
# Reproducible pipeline runner
# ============================================================
# Usage:
#   Rscript R/run_pipeline.R
#   Rscript R/run_pipeline.R --with-social
#   Rscript R/run_pipeline.R --with-exploratory
#   Rscript R/run_pipeline.R --all
#
# The primary pipeline never uploads or copies the restricted dataset.
# Set SISTRAT_DATA_PATH when the data are not stored at the default
# local path Data/251001_c1_1025_df_prev1y.rds.
# ============================================================

args <- commandArgs(trailingOnly = TRUE)
run_social <- any(args %in% c("--with-social", "--all"))
run_exploratory <- any(args %in% c("--with-exploratory", "--all"))

if (!file.exists("FONDECYT POSTDOCTORADO.Rproj")) {
  stop(
    "Run this script from the project root directory.",
    call. = FALSE
  )
}

dir.create("outputs", showWarnings = FALSE, recursive = TRUE)

run_script <- function(path) {
  started <- Sys.time()
  cat(
    "\n",
    paste(rep("=", 72), collapse = ""),
    "\nRUNNING: ", path,
    "\n",
    paste(rep("=", 72), collapse = ""),
    "\n",
    sep = ""
  )

  if (!file.exists(path)) {
    stop("Pipeline script not found: ", path, call. = FALSE)
  }

  sys.source(path, envir = .GlobalEnv)
  elapsed <- difftime(Sys.time(), started, units = "mins")
  cat(sprintf("\nCOMPLETED: %s (%.1f minutes)\n", path, as.numeric(elapsed)))
}

primary_scripts <- c(
  "R/00_data_assembly.R",
  "R/01_preprocessing_pipeline.R",
  "R/02_model_development.R",
  "R/03_incremental_blocks.R",
  "R/06_tuning.R",
  "R/07_shap_final.R",
  "R/08_calibration_bootstrap.R",
  "R/09_figures.R",
  "R/10_flowchart.R",
  "R/11_sensitivity_no_year.R",
  "R/12_sensitivity_year_representation.R"
)

walk_pipeline <- function(paths) {
  for (path in paths) {
    run_script(path)
  }
}

pipeline_started <- Sys.time()
walk_pipeline(primary_scripts)

if (run_exploratory) {
  exploratory_scripts <- c(
    "R/02b_binary_experiment.R",
    "R/04_shap_analysis.R",
    "R/05_plan_type_sensitivity.R"
  )
  walk_pipeline(exploratory_scripts)
}

if (run_social) {
  run_script("R/13_sensitivity_social_integration.R")
}

capture.output(
  sessionInfo(),
  file = "outputs/session_info.txt"
)

elapsed_total <- difftime(Sys.time(), pipeline_started, units = "hours")
cat(
  sprintf(
    "\nPIPELINE COMPLETED SUCCESSFULLY IN %.2f HOURS\n",
    as.numeric(elapsed_total)
  )
)
cat("R session information saved to outputs/session_info.txt\n")

