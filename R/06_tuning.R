# ============================================================
# PAPER N°1 — Moderate Tuning of XGBoost (Final Model)
# ============================================================
# Strategy   : Bayesian optimization (tune_bayes)
#              10 initial configurations (LHS) +
#              up to 40 adaptive iterations = 50 max.
#              Early stopping: no_improve = 15 iterations.
#
# Stopping rule: if AUC_tuned − AUC_benchmark < 0.005,
#                benchmark hyperparameters are retained.
#
# Tuned hyperparameters:
#   trees          200 – 800
#   tree_depth     3   – 8
#   learn_rate     0.005 – 0.15 (log scale)
#   min_n          5   – 40
#   sample_size    0.6 – 1.0
#   loss_reduction 0   – 5  (gamma; pruning regularization)
#
#   colsample_bytree fixed at 0.8 (good default coverage)
#
# Target metric: Hand-Till ROC-AUC (multiclass)
#
# Input   : outputs/train_data.rds   (dataset final post-pipeline)
#           outputs/test_data.rds
#
# Outputs : outputs/tuning/  → resultados, modelo final, params
#
# admission_year is encoded as one continuous numeric predictor in the
# primary model. Script 12 compares this representation with categorical
# year indicators under otherwise identical modeling conditions.
#
# Author  : Jose Ruiz-Tagle Maturana
# Date    : 2026-07-04 (updated 2026-07-06)
# ============================================================
# ============================================================
# 1. PAQUETES
# ============================================================

pacman::p_load(
  tidyverse, tidymodels, bundle,
  xgboost, GPfit,       # GPfit: Gaussian process backend para tune_bayes
  doParallel            # parallel backend: distributes folds across cores within each iteration
)

dir.create("outputs/tuning", showWarnings = FALSE, recursive = TRUE)


# ============================================================
# 2. DATOS
# ============================================================

train_data <- readRDS("outputs/train_data.rds")
test_data  <- readRDS("outputs/test_data.rds")

cat("Training:", nrow(train_data), "obs |",
    n_distinct(train_data$hash_key), "patients\n")
cat("Test    :", nrow(test_data),  "obs |",
    n_distinct(test_data$hash_key),  "patients\n")
cat("Outcome levels:", paste(levels(train_data$tr_compliance_rec7),
                             collapse = " | "), "\n")


# ============================================================
# 3. RECIPE (identical to the tree track in 02_model_development.R)
# ============================================================

recipe_final <- recipe(tr_compliance_rec7 ~ ., data = train_data) |>
  update_role(hash_key, new_role = "id") |>
  # admission_year as continuous: factor → integer year; "Unknown" → NA → imputed below
  step_mutate(admission_year_num = as.integer(as.character(admission_year))) |>
  step_rm(admission_year) |>
  step_impute_median(all_numeric_predictors(), -days_since_prev_episode_log) |>
  step_dummy(all_nominal_predictors()) |>
  step_zv(all_predictors())

cat("\nPredictores en receta:",
    prep(recipe_final, train_data) |> juice() |> ncol() - 1, "\n")
cat("(admission_year encoded as single numeric — 13 fewer dummies than v1)\n")


# ============================================================
# 4. MODEL SPECIFICATION WITH PARAMETERS TO TUNE
# ============================================================

spec_tune <- boost_tree(
  trees          = tune(),
  tree_depth     = tune(),
  learn_rate     = tune(),
  min_n          = tune(),
  sample_size    = tune(),
  loss_reduction = tune()
) |>
  set_engine(
    "xgboost",
    colsample_bytree = 0.8,
    counts           = FALSE,
    eval_metric      = "mlogloss",
    seed             = 5174
  ) |>
  set_mode("classification")

wf_tune <- workflow() |>
  add_recipe(recipe_final) |>
  add_model(spec_tune)


# ============================================================
# 5. PARAMETER SPACE
# ============================================================

param_space <- extract_parameter_set_dials(wf_tune) |>
  update(
    trees          = trees(range          = c(200L, 800L)),
    tree_depth     = tree_depth(range     = c(3L, 8L)),
    learn_rate     = learn_rate(range     = c(-2.3, -0.82)),  # ~0.005–0.15
    min_n          = min_n(range          = c(5L, 40L)),
    sample_size    = sample_prop(range    = c(0.6, 1.0)),
    loss_reduction = loss_reduction(range = c(-5, 1.6))
  )


# ============================================================
# 6. RESAMPLES AND METRIC
# ============================================================
# Same folds as in 02/03 for comparability.
# Identical seed (7342) → folds are equivalent
# (as long as train_data has not changed in size).

set.seed(7342)
cv_folds <- group_vfold_cv(train_data, group = hash_key, v = 5)

tuning_metric <- metric_set(roc_auc)   # Hand-Till por defecto en multiclass

# Reference XGBoost evaluated with the SAME recipe, folds, and metric as
# the tuned candidates. The held-out test set is not used for model
# selection.
benchmark_params <- tibble(
  trees          = 300L,
  tree_depth     = 6L,
  learn_rate     = 0.05,
  min_n          = 10L,
  sample_size    = 0.8,
  loss_reduction = 0
)

spec_benchmark <- boost_tree(
  trees          = benchmark_params$trees,
  tree_depth     = benchmark_params$tree_depth,
  learn_rate     = benchmark_params$learn_rate,
  min_n          = benchmark_params$min_n,
  sample_size    = benchmark_params$sample_size,
  loss_reduction = benchmark_params$loss_reduction
) |>
  set_engine(
    "xgboost",
    colsample_bytree = 0.8,
    counts           = FALSE,
    eval_metric      = "mlogloss",
    seed             = 5174
  ) |>
  set_mode("classification")

wf_benchmark <- workflow() |>
  add_recipe(recipe_final) |>
  add_model(spec_benchmark)


# ============================================================
# 7. BAYESIAN OPTIMIZATION
# ============================================================

ctrl_bayes <- control_bayes(
  verbose       = TRUE,
  verbose_iter  = TRUE,
  no_improve    = 15,      # early stopping proxy
  save_pred     = FALSE,
  save_workflow = FALSE,
  seed          = 3819,
  parallel_over = "resamples"   # parallelizes the 5 folds within each iteration
)

cat("\n--- STARTING BAYESIAN TUNING ---\n")
cat("Initial configurations (LHS): 10\n")
cat("Maximum additional iterations: 40\n")
cat("Early stopping: no_improve = 15\n\n")

# Register parallel cluster: the 5 folds within each iteration are evaluated in parallel.
# tune_bayes remains sequential across iterations (required by the Gaussian process),
# but per-fold speedup is substantial.
# One core is left free for the main process. A five-core cap avoids
# excessive memory use on high-core-count workstations.
n_cores <- max(1L, min(5L, parallel::detectCores() - 1L))
if (n_cores > 1L) {
  cl <- makePSOCKcluster(n_cores)
  registerDoParallel(cl)
}
cat(sprintf("Parallel backend: %d core(s)\n\n", n_cores))

cat("--- EVALUATING REFERENCE XGBOOST IN THE SAME CV FOLDS ---\n")
set.seed(5174)
benchmark_results <- fit_resamples(
  wf_benchmark,
  resamples = cv_folds,
  metrics = tuning_metric,
  control = control_resamples(
    save_pred = FALSE,
    parallel_over = "resamples"
  )
)

set.seed(3819)
tune_results <- tune_bayes(
  wf_tune,
  resamples  = cv_folds,
  initial    = 10,         # initial Latin Hypercube design
  iter       = 40,         # iteraciones bayesianas adicionales
  param_info = param_space,
  metrics    = tuning_metric,
  control    = ctrl_bayes
)

if (n_cores > 1L) {
  stopCluster(cl)
  registerDoSEQ()   # restore sequential execution
}


# ============================================================
# 8. RESULTADOS DEL TUNING
# ============================================================

cat("\n--- TOP 10 CONFIGURATIONS (by ROC-AUC) ---\n")
show_best(tune_results, metric = "roc_auc", n = 10) |>
  select(trees, tree_depth, learn_rate, min_n,
         sample_size, loss_reduction, mean, std_err, .iter) |>
  print()

# Reference and tuned AUC are cross-validated estimates obtained from
# the same patients, folds, preprocessing recipe, and metric.
benchmark_auc <- collect_metrics(benchmark_results) |>
  filter(.metric == "roc_auc") |>
  pull(mean) |>
  first()

best_tune <- select_best(tune_results, metric = "roc_auc")
best_auc  <- show_best(tune_results, metric = "roc_auc", n = 1)$mean

cat(sprintf("\nAUC reference (grouped CV, same recipe)    : %.4f\n",
            benchmark_auc))
cat(sprintf("AUC tuned (CV, best configuration)        : %.4f\n", best_auc))
cat(sprintf("Δ AUC (tuned − benchmark)                 : %+.4f\n",
            best_auc - benchmark_auc))

# Stopping rule: if improvement < 0.005, retain benchmark hyperparameters
IMPROVEMENT_THRESHOLD <- 0.005
use_benchmark_params  <- !is.na(benchmark_auc) &&
                         (best_auc - benchmark_auc < IMPROVEMENT_THRESHOLD)

if (use_benchmark_params) {
  cat(sprintf(
    "\n⚠  Improvement < %.3f — benchmark hyperparameters retained.\n",
    IMPROVEMENT_THRESHOLD
  ))
  cat("   Rationale: added complexity of tuning is not justified.\n")
} else {
  cat("\n✔  Improvement >= 0.005 — tuned hyperparameters adopted.\n")
}


# ============================================================
# 9. FINAL MODEL: FIT ON FULL TRAINING DATA
# ============================================================
# Finalize the workflow with the best configuration found
# (or with benchmark params if improvement was insufficient).

if (use_benchmark_params) {
  best_params <- benchmark_params
  cat("\nFinal hyperparameters (benchmark):\n")
} else {
  best_params <- best_tune
  cat("\nFinal hyperparameters (tuned):\n")
}

print(best_params)

# Finalize workflow with best parameters
wf_final <- wf_tune |> finalize_workflow(best_params)

cat("\nFitting final model on full training data...\n")
fit_final <- fit(wf_final, train_data)


# ============================================================
# 10. TEST SET EVALUATION
# ============================================================

evaluate_test <- function(fitted_wf, model_name) {
  preds_class <- predict(fitted_wf, test_data)
  preds_prob  <- predict(fitted_wf, test_data, type = "prob")

  results_class <- test_data |>
    select(tr_compliance_rec7) |>
    bind_cols(preds_class)

  results_prob <- test_data |>
    select(tr_compliance_rec7) |>
    bind_cols(preds_prob)

  bind_rows(
    f_meas(results_class,
           truth = tr_compliance_rec7, estimate = .pred_class,
           estimator = "macro"),
    bal_accuracy(results_class,
                 truth = tr_compliance_rec7, estimate = .pred_class,
                 estimator = "macro"),
    roc_auc(results_prob,
            truth = tr_compliance_rec7,
            starts_with(".pred_"),
            estimator = "hand_till"),
    mn_log_loss(results_prob,
                truth = tr_compliance_rec7,
                starts_with(".pred_"))
  ) |>
    mutate(model = model_name, .before = 1)
}

final_model_label <- if (
  use_benchmark_params
) {
  "XGBoost Final (reference)"
} else {
  "XGBoost Final (tuned)"
}

test_metrics_final <- evaluate_test(fit_final, final_model_label)

cat("\n--- TEST SET METRICS — FINAL MODEL ---\n")
test_metrics_final |>
  select(model, .metric, .estimate) |>
  print()

# Confusion matrix
preds_final <- bind_cols(
  test_data |> select(tr_compliance_rec7),
  predict(fit_final, test_data)
)
cat("\n--- CONFUSION MATRIX (Test Set) ---\n")
cm_final <- conf_mat(
  preds_final,
  truth    = tr_compliance_rec7,
  estimate = .pred_class
)
print(cm_final)

# Class-specific measures are required to characterize the clinically
# difficult early-dropout class; global macro metrics alone are not enough.
cm_table <- as.matrix(cm_final$table)
class_metrics_final <- tibble(
  class         = colnames(cm_table),
  support       = colSums(cm_table),
  true_positive = diag(cm_table),
  sensitivity   = diag(cm_table) / colSums(cm_table),
  precision     = diag(cm_table) / rowSums(cm_table)
) |>
  mutate(f1 = 2 * sensitivity * precision / (sensitivity + precision))

cat("\n--- TEST SET METRICS BY CLASS ---\n")
print(class_metrics_final)


# ============================================================
# 11. SAVE RESULTS
# ============================================================

# Final model (bundle for safe serialization)
saveRDS(bundle(fit_final), "outputs/tuning/fit_final_xgb.rds")

# Best hyperparameters
write_csv(as_tibble(best_params), "outputs/tuning/best_params.csv")

# Resultados completos del tuning
write_csv(
  collect_metrics(tune_results),
  "outputs/tuning/tune_results_all.csv"
)

# Test metrics for the final model
write_csv(test_metrics_final, "outputs/tuning/test_metrics_final.csv")
write_csv(
  class_metrics_final,
  "outputs/tuning/test_metrics_by_class_final.csv"
)
write_csv(
  as.data.frame(cm_final$table) |>
    as_tibble() |>
    rename(truth = Truth, prediction = Prediction, n = Freq),
  "outputs/tuning/confusion_matrix_final.csv"
)
write_csv(
  collect_metrics(benchmark_results),
  "outputs/tuning/cv_metrics_reference_same_recipe.csv"
)

# Summary of the tuning decision
tuning_decision <- tibble(
  reference_cv_auc           = benchmark_auc,
  best_tuned_cv_auc          = best_auc,
  delta_cv_auc               = best_auc - benchmark_auc,
  threshold                  = IMPROVEMENT_THRESHOLD,
  comparison_basis           = "same_recipe_same_grouped_cv_folds",
  test_set_used_for_selection = FALSE,
  decision = if_else(
    use_benchmark_params,
    "reference_params_retained",
    "tuned_params_adopted"
  )
)
write_csv(tuning_decision, "outputs/tuning/tuning_decision.csv")

cat("\n--- OUTPUTS GUARDADOS ---\n")
cat("  outputs/tuning/fit_final_xgb.rds\n")
cat("  outputs/tuning/best_params.csv\n")
cat("  outputs/tuning/tune_results_all.csv\n")
cat("  outputs/tuning/test_metrics_final.csv\n")
cat("  outputs/tuning/test_metrics_by_class_final.csv\n")
cat("  outputs/tuning/confusion_matrix_final.csv\n")
cat("  outputs/tuning/cv_metrics_reference_same_recipe.csv\n")
cat("  outputs/tuning/tuning_decision.csv\n")
cat("\nModelo final congelado. Siguiente paso: 07_shap_final.R\n")
