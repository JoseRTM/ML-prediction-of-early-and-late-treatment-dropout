# Multiclass prediction of substance-use treatment dropout in Chile

This repository contains the reproducible R analysis pipeline for a
retrospective longitudinal prediction study of treatment completion, early
dropout, and late dropout in Chile's publicly funded substance-use disorder
treatment system.

The analysis compares penalized multinomial regression, random forest,
XGBoost, and CatBoost using patient-level train/test separation and grouped
five-fold cross-validation. The final XGBoost model includes Bayesian
hyperparameter optimization, TreeSHAP interpretation, calibration assessment,
patient-level bootstrap confidence intervals, incremental predictor-domain
analysis, and prespecified sensitivity analyses.

## Data availability and confidentiality

The individual-level SISTRAT data are subject to a data-use agreement and are
**not included in this repository**. Do not commit raw data, analytical
datasets, patient identifiers, or fitted model objects derived from restricted
records.

Authorized users can provide the local input path in either of two ways:

1. Place the authorized file at
   `Data/251001_c1_1025_df_prev1y.rds`; or
2. Copy `.Renviron.example` to `.Renviron` and set `SISTRAT_DATA_PATH` to the
   authorized local file.

The `.gitignore` file blocks common raw-data and model-object formats, but every
contributor remains responsible for checking staged files before publishing.

## Repository structure

```text
R/
  00_data_assembly.R
  01_preprocessing_pipeline.R
  02_model_development.R
  02b_binary_experiment.R
  03_incremental_blocks.R
  04_shap_analysis.R
  05_plan_type_sensitivity.R
  06_tuning.R
  07_shap_final.R
  08_calibration_bootstrap.R
  09_figures.R
  10_flowchart.R
  11_sensitivity_no_year.R
  12_sensitivity_year_representation.R
  13_sensitivity_social_integration.R
  run_pipeline.R
outputs/
  Generated aggregate metrics and figures
```

Scripts `02b`, `04`, `05`, and `13` are complementary or exploratory analyses;
they are not required to reproduce the primary model.

## Requirements

- R 4.4 or later
- A local installation of the packages loaded by the scripts
- CatBoost and `treesnip` for the CatBoost benchmark
- DiagrammeR, DiagrammeRsvg, and rsvg for the analytical flowchart

Core package families include:

- `tidyverse`, `tidymodels`, `tableone`
- `glmnet`, `ranger`, `xgboost`, `catboost`, `treesnip`
- `tune`, `finetune`, `GPfit`, `doParallel`
- `bundle`, `shapviz`
- `probably`, `patchwork`, `ggplot2`

Scripts use `pacman::p_load()` to load packages. For a publication archive,
the generated `outputs/session_info.txt` records the versions used in the
completed run.

## Running the analysis

Run commands from the project root.

Primary analysis:

```r
Rscript R/run_pipeline.R
```

Primary analysis plus the social-integration sensitivity:

```r
Rscript R/run_pipeline.R --with-social
```

All primary and exploratory analyses:

```r
Rscript R/run_pipeline.R --all
```

The full analysis is computationally intensive. Bayesian optimization,
bootstrap resampling, and TreeSHAP are the longest stages.

## Analytical safeguards

- All episodes from the same patient remain in the same train/test partition
  and cross-validation fold.
- Predictors are restricted to information available before or at admission.
- Model and hyperparameter selection use grouped cross-validation only.
- The held-out test set is reserved for final evaluation and sensitivity
  reporting.
- Bootstrap resampling occurs at the patient level.
- Discharge-time social-integration measures are excluded to prevent leakage.
- Test-set isotonic calibration is saved as a diagnostic object only and must
  not be used as a deployable recalibration model.

## Main outputs

After a complete run, the principal results are located in:

- `outputs/metrics/`: benchmark comparisons
- `outputs/tuning/`: final model metrics and model-selection audit
- `outputs/blocks/`: incremental predictor-domain analysis
- `outputs/shap_final/`: global and class-specific TreeSHAP results
- `outputs/calibration/`: calibration diagnostics and Brier scores
- `outputs/bootstrap/`: patient-level bootstrap confidence intervals
- `outputs/figures/`: publication figures
- `outputs/sensitivity_no_year/`: sensitivity excluding admission year
- `outputs/sensitivity_year_representation/`: continuous versus categorical
  year encoding

Fitted `.rds` objects are intentionally ignored by Git.

## Reproducibility notes

Random seeds are fixed for patient splitting, grouped folds, tuning, model
engines, bootstrap resampling, and SHAP sampling. Re-running the complete
pipeline after changing preprocessing is necessary because every downstream
object depends on the saved training and test sets.

## Funding

This work was supported by FONDECYT Postdoctorado No. 3260111 and FONDECYT Regular No. 1240138.

