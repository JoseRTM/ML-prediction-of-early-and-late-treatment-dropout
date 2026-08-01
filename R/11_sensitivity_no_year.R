# ============================================================
# PAPER N°1 — Sensitivity Analysis: XGBoost Without Admission Year
# ============================================================
# Purpose  : Evaluate whether admission_year is driving model
#            performance. Fits an identical XGBoost model using
#            the same tuned hyperparameters but with admission_year
#            removed from the feature set.
#
# Design   : Same hyperparameters as the final model (outputs/tuning/
#            best_params.csv). Only the recipe changes.
#            Same CV folds (seed = 7342) for directly comparable
#            cross-validated AUC.
#
# Outputs  : outputs/sensitivity_no_year/
#              metrics_comparison.csv
#              cv_metrics_no_year.csv
#              confusion_matrix_no_year.txt
#
# Author   : Jose Ruiz-Tagle Maturana
# Date     : 2026-07-06
# ============================================================

pacman::p_load(
  tidyverse, tidymodels, bundle,
  xgboost, doParallel
)

dir.create("outputs/sensitivity_no_year", showWarnings = FALSE, recursive = TRUE)


# ============================================================
# 1. DATA & HYPERPARAMETERS
# ============================================================

train_data <- readRDS("outputs/train_data.rds")
test_data  <- readRDS("outputs/test_data.rds")

best_params <- read_csv("outputs/tuning/best_params.csv",
                        show_col_types = FALSE) |>
  select(trees, tree_depth, learn_rate, min_n,
         sample_size, loss_reduction)

cat("Training:", nrow(train_data), "obs |",
    n_distinct(train_data$hash_key), "patients\n")
cat("Test    :", nrow(test_data),  "obs\n")
cat("\nHyperparameters (same as final model):\n")
print(best_params)

# Confirm admission_year is present
cat("\nadmission_year levels (n =",
    nlevels(train_data$admission_year), "):",
    paste(levels(train_data$admission_year), collapse = ", "), "\n")


# ============================================================
# 2. RECIPE — identical to final model, minus admission_year
# ============================================================

recipe_no_year <- recipe(tr_compliance_rec7 ~ ., data = train_data) |>
  update_role(hash_key,        new_role = "id") |>
  step_rm(admission_year) |>                        # <-- only change
  step_impute_median(all_numeric_predictors(),
                     -days_since_prev_episode_log) |>
  step_dummy(all_nominal_predictors()) |>
  step_zv(all_predictors())

# Confirm admission_year is gone and compare against the current
# continuous-year primary recipe (no hard-coded predictor counts).
n_preds_no_year <- prep(recipe_no_year, train_data) |>
  bake(new_data = NULL, all_predictors()) |> ncol()

recipe_full <- recipe(tr_compliance_rec7 ~ ., data = train_data) |>
  update_role(hash_key, new_role = "id") |>
  step_mutate(
    admission_year_num = as.integer(as.character(admission_year))
  ) |>
  step_rm(admission_year) |>
  step_impute_median(
    all_numeric_predictors(),
    -days_since_prev_episode_log
  ) |>
  step_dummy(all_nominal_predictors()) |>
  step_zv(all_predictors())

n_preds_full <- prep(recipe_full, train_data) |>
  bake(new_data = NULL, all_predictors()) |>
  ncol()

cat("\nPredictors in recipe (full model)  :", n_preds_full, "\n")
cat("Predictors in recipe (no year)     :", n_preds_no_year, "\n")
cat("Removed predictors:", n_preds_full - n_preds_no_year, "\n")


# ============================================================
# 3. WORKFLOW WITH TUNED HYPERPARAMETERS
# ============================================================

spec_fixed <- boost_tree(
  trees          = best_params$trees,
  tree_depth     = best_params$tree_depth,
  learn_rate     = best_params$learn_rate,
  min_n          = best_params$min_n,
  sample_size    = best_params$sample_size,
  loss_reduction = best_params$loss_reduction
) |>
  set_engine(
    "xgboost",
    colsample_bytree = 0.8,
    counts           = FALSE,
    eval_metric      = "mlogloss",
    seed             = 5174
  ) |>
  set_mode("classification")

wf_no_year <- workflow() |>
  add_recipe(recipe_no_year) |>
  add_model(spec_fixed)


# ============================================================
# 4. 5-FOLD CROSS-VALIDATION (same folds as main model)
# ============================================================

set.seed(7342)   # identical seed → comparable folds
cv_folds <- group_vfold_cv(train_data, group = hash_key, v = 5)

n_cores <- max(1L, min(5L, parallel::detectCores() - 1L))
if (n_cores > 1L) {
  cl <- makePSOCKcluster(n_cores)
  registerDoParallel(cl)
}
cat(sprintf("\nRunning 5-fold CV on %d core(s)...\n", n_cores))

set.seed(5174)
cv_results_no_year <- fit_resamples(
  wf_no_year,
  resamples = cv_folds,
  metrics   = metric_set(roc_auc, f_meas, bal_accuracy, mn_log_loss),
  control   = control_resamples(save_pred = FALSE, parallel_over = "resamples")
)

if (n_cores > 1L) {
  stopCluster(cl)
  registerDoSEQ()
}

cv_metrics_no_year <- collect_metrics(cv_results_no_year)
cat("\n--- CV METRICS (no admission year) ---\n")
cv_metrics_no_year |>
  select(.metric, mean, std_err) |>
  print()


# ============================================================
# 5. FIT ON FULL TRAINING SET & EVALUATE ON TEST
# ============================================================

cat("\nFitting on full training data...\n")
fit_no_year <- fit(wf_no_year, train_data)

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

test_metrics_no_year <- evaluate_test(fit_no_year, "XGBoost (no admission year)")

cat("\n--- TEST SET METRICS (no admission year) ---\n")
test_metrics_no_year |>
  select(model, .metric, .estimate) |>
  print()


# ============================================================
# 6. SIDE-BY-SIDE COMPARISON
# ============================================================

final_metrics <- read_csv("outputs/tuning/test_metrics_final.csv",
                           show_col_types = FALSE)

comparison <- bind_rows(
  final_metrics |> mutate(model = "Full model (with year)"),
  test_metrics_no_year |> select(model, .metric, .estimator, .estimate)
) |>
  select(model, .metric, .estimate) |>
  pivot_wider(names_from = model, values_from = .estimate) |>
  rename(metric = .metric) |>
  mutate(
    delta = `XGBoost (no admission year)` - `Full model (with year)`,
    pct_change = round(delta / abs(`Full model (with year)`) * 100, 2)
  )

cat("\n=== SENSITIVITY ANALYSIS: METRICS COMPARISON ===\n")
print(comparison, digits = 4)


# ============================================================
# 6b. BOOTSTRAP 95% CI (marginal + paired delta)
# ============================================================
# Method: patient-level cluster bootstrap (percentile), B = 2,000, matching
# 08_calibration_bootstrap.R. The same resampled patient sets are applied
# to the full model and the no-year model within each replicate, giving a
# valid PAIRED bootstrap CI for the delta (not two independently-derived
# marginal CIs naively subtracted).

cat("\n--- BOOTSTRAP 95% CI (B = 2,000) ---\n")
B_BOOT <- 2000

prob_cols_boot <- paste0(".pred_", levels(test_data$tr_compliance_rec7))

get_predictions <- function(fitted_wf) {
  preds_prob  <- predict(fitted_wf, test_data, type = "prob")
  preds_class <- predict(fitted_wf, test_data)
  test_data |>
    select(hash_key, tr_compliance_rec7) |>
    bind_cols(preds_prob, preds_class)
}

compute_boot_metrics <- function(d) {
  tryCatch({
    f1  <- f_meas(d, truth = tr_compliance_rec7, estimate = .pred_class,
                  estimator = "macro")$.estimate
    bac <- bal_accuracy(d, truth = tr_compliance_rec7, estimate = .pred_class,
                        estimator = "macro")$.estimate
    auc <- roc_auc(d, truth = tr_compliance_rec7, all_of(prob_cols_boot),
                   estimator = "hand_till")$.estimate
    ll  <- mn_log_loss(d, truth = tr_compliance_rec7, all_of(prob_cols_boot))$.estimate
    c(f_meas = f1, bal_accuracy = bac, roc_auc = auc, mn_log_loss = ll)
  }, error = function(e) c(f_meas = NA_real_, bal_accuracy = NA_real_,
                           roc_auc = NA_real_, mn_log_loss = NA_real_))
}

fit_final     <- readRDS("outputs/tuning/fit_final_xgb.rds") |> unbundle()
preds_full    <- get_predictions(fit_final)
preds_no_year <- get_predictions(fit_no_year)

patients_boot   <- unique(test_data$hash_key)
n_patients_boot <- length(patients_boot)

set.seed(8823)
boot_patient_sets <- map(
  seq_len(B_BOOT),
  ~ sample(patients_boot, n_patients_boot, replace = TRUE)
)

bootstrap_marginal_ci <- function(preds, label) {
  boot_vals <- map_dfr(boot_patient_sets, function(keys) {
    d <- tibble(hash_key = keys) |>
      left_join(preds, by = "hash_key", relationship = "many-to-many")
    compute_boot_metrics(d)
  }) |>
    drop_na()

  point_est <- compute_boot_metrics(preds)

  boot_vals |>
    summarise(across(everything(), list(
      lo_95 = ~ quantile(.x, 0.025), hi_95 = ~ quantile(.x, 0.975)
    ))) |>
    pivot_longer(everything(), names_to = c("metric", ".value"),
                 names_pattern = "(.+)_(lo_95|hi_95)") |>
    mutate(model = label, estimate = point_est[metric],
           ic_95 = sprintf("[%.4f, %.4f]", lo_95, hi_95)) |>
    select(model, metric, estimate, lo_95, hi_95, ic_95)
}

bootstrap_delta_ci <- function(preds_a, preds_b, label) {
  boot_deltas <- map_dfr(boot_patient_sets, function(keys) {
    keys_tbl <- tibble(hash_key = keys)
    da <- keys_tbl |> left_join(preds_a, by = "hash_key",
                                relationship = "many-to-many")
    db <- keys_tbl |> left_join(preds_b, by = "hash_key",
                                relationship = "many-to-many")
    compute_boot_metrics(db) - compute_boot_metrics(da)
  }) |>
    drop_na()

  point_delta <- compute_boot_metrics(preds_b) - compute_boot_metrics(preds_a)

  boot_deltas |>
    summarise(across(everything(), list(
      lo_95 = ~ quantile(.x, 0.025), hi_95 = ~ quantile(.x, 0.975)
    ))) |>
    pivot_longer(everything(), names_to = c("metric", ".value"),
                 names_pattern = "(.+)_(lo_95|hi_95)") |>
    mutate(comparison = label, delta = point_delta[metric],
           ic_95 = sprintf("[%.4f, %.4f]", lo_95, hi_95)) |>
    select(comparison, metric, delta, lo_95, hi_95, ic_95)
}

sensitivity_metrics_ci <- bind_rows(
  bootstrap_marginal_ci(preds_full,    "Full model (with year)"),
  bootstrap_marginal_ci(preds_no_year, "XGBoost (no admission year)")
)

sensitivity_delta_ci <- bootstrap_delta_ci(
  preds_full, preds_no_year,
  "No admission year minus full model"
)

cat("\n--- MARGINAL 95% BOOTSTRAP CI ---\n")
print(sensitivity_metrics_ci, n = Inf)
cat("\n--- PAIRED DELTA 95% BOOTSTRAP CI (no year minus full model) ---\n")
cat("(A CI excluding zero indicates admission year contributes\n")
cat(" discrimination beyond resampling noise, at the 5% level.)\n")
print(sensitivity_delta_ci, n = Inf)

comparison <- comparison |>
  left_join(
    sensitivity_delta_ci |>
      select(metric, delta_lo_95 = lo_95, delta_hi_95 = hi_95,
             delta_ic_95 = ic_95),
    by = "metric"
  )


# ============================================================
# 7. CONFUSION MATRIX (test set)
# ============================================================

preds_no_year <- bind_cols(
  test_data |> select(tr_compliance_rec7),
  predict(fit_no_year, test_data)
)

cat("\n--- CONFUSION MATRIX (no admission year, test set) ---\n")
cm <- conf_mat(preds_no_year,
               truth    = tr_compliance_rec7,
               estimate = .pred_class)
print(cm)


# ============================================================
# 8. SAVE OUTPUTS
# ============================================================

write_csv(comparison,          "outputs/sensitivity_no_year/metrics_comparison.csv")
write_csv(cv_metrics_no_year,  "outputs/sensitivity_no_year/cv_metrics_no_year.csv")
write_csv(sensitivity_metrics_ci, "outputs/sensitivity_no_year/metrics_ci.csv")
write_csv(sensitivity_delta_ci,   "outputs/sensitivity_no_year/delta_ci.csv")
saveRDS(bundle(fit_no_year),   "outputs/sensitivity_no_year/fit_no_year_xgb.rds")
write_csv(
  as.data.frame(cm$table) |>
    as_tibble() |>
    rename(truth = Truth, prediction = Prediction, n = Freq),
  "outputs/sensitivity_no_year/confusion_matrix_no_year.csv"
)

# Confusion matrix as text
sink("outputs/sensitivity_no_year/confusion_matrix_no_year.txt")
print(cm)
sink()

cat("\n--- OUTPUTS SAVED ---\n")
cat("  outputs/sensitivity_no_year/metrics_comparison.csv\n")
cat("  outputs/sensitivity_no_year/cv_metrics_no_year.csv\n")
cat("  outputs/sensitivity_no_year/fit_no_year_xgb.rds\n")
cat("  outputs/sensitivity_no_year/confusion_matrix_no_year.csv\n")
cat("  outputs/sensitivity_no_year/confusion_matrix_no_year.txt\n")
