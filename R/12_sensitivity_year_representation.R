# ============================================================
# PAPER N°1 — Sensitivity Analysis: Admission-Year Encoding
# ============================================================
# Purpose  : Compare continuous and categorical representations
#            of admission year while holding the cohort, folds,
#            predictors, algorithm, and hyperparameters constant.
#
# Primary  : Continuous year (the final-model specification).
# Alternate: Categorical year represented by dummy indicators.
#
# Design   : Both representations are evaluated with identical
#            patient-grouped 5-fold CV and the same held-out test set.
#            The no-year sensitivity from script 11 is added to the
#            test-set comparison when available.
#
# Outputs  : outputs/sensitivity_year_representation/
#              cv_metrics.csv
#              test_metrics.csv
#              metrics_comparison.csv
#              confusion_matrix_year_categorical.csv
#              fit_year_categorical.rds
# ============================================================

pacman::p_load(
  tidyverse, tidymodels, bundle, xgboost, doParallel
)

output_dir <- "outputs/sensitivity_year_representation"
dir.create(output_dir, showWarnings = FALSE, recursive = TRUE)

train_data <- readRDS("outputs/train_data.rds")
test_data  <- readRDS("outputs/test_data.rds")
best_params <- read_csv(
  "outputs/tuning/best_params.csv",
  show_col_types = FALSE
) |>
  select(
    trees, tree_depth, learn_rate, min_n,
    sample_size, loss_reduction
  )

make_recipe <- function(year_encoding = c("continuous", "categorical")) {
  year_encoding <- match.arg(year_encoding)

  rec <- recipe(tr_compliance_rec7 ~ ., data = train_data) |>
    update_role(hash_key, new_role = "id")

  if (year_encoding == "continuous") {
    rec <- rec |>
      step_mutate(
        admission_year_num =
          as.integer(as.character(admission_year))
      ) |>
      step_rm(admission_year)
  }

  rec |>
    step_impute_median(
      all_numeric_predictors(),
      -days_since_prev_episode_log
    ) |>
    step_dummy(all_nominal_predictors()) |>
    step_zv(all_predictors())
}

recipe_continuous  <- make_recipe("continuous")
recipe_categorical <- make_recipe("categorical")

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

wf_continuous <- workflow() |>
  add_recipe(recipe_continuous) |>
  add_model(spec_fixed)

wf_categorical <- workflow() |>
  add_recipe(recipe_categorical) |>
  add_model(spec_fixed)

set.seed(7342)
cv_folds <- group_vfold_cv(train_data, group = hash_key, v = 5)
metrics_multiclass <- metric_set(
  roc_auc, f_meas, bal_accuracy, mn_log_loss
)

n_cores <- max(1L, min(5L, parallel::detectCores() - 1L))
if (n_cores > 1L) {
  cl <- makePSOCKcluster(n_cores)
  registerDoParallel(cl)
}

cat(sprintf("\nRunning paired 5-fold CV on %d core(s)...\n", n_cores))

set.seed(5174)
cv_continuous <- fit_resamples(
  wf_continuous,
  resamples = cv_folds,
  metrics = metrics_multiclass,
  control = control_resamples(
    save_pred = FALSE,
    parallel_over = "resamples"
  )
)

set.seed(5174)
cv_categorical <- fit_resamples(
  wf_categorical,
  resamples = cv_folds,
  metrics = metrics_multiclass,
  control = control_resamples(
    save_pred = FALSE,
    parallel_over = "resamples"
  )
)

if (n_cores > 1L) {
  stopCluster(cl)
  registerDoSEQ()
}

cv_metrics <- bind_rows(
  collect_metrics(cv_continuous) |>
    mutate(year_encoding = "Continuous (primary)", .before = 1),
  collect_metrics(cv_categorical) |>
    mutate(year_encoding = "Categorical", .before = 1)
)

cat("\nFitting both year representations on the full training set...\n")
fit_continuous  <- fit(wf_continuous, train_data)
fit_categorical <- fit(wf_categorical, train_data)

evaluate_test <- function(fitted_wf, model_name) {
  preds_class <- predict(fitted_wf, test_data)
  preds_prob  <- predict(fitted_wf, test_data, type = "prob")

  results_class <- bind_cols(
    test_data |> select(tr_compliance_rec7),
    preds_class
  )
  results_prob <- bind_cols(
    test_data |> select(tr_compliance_rec7),
    preds_prob
  )

  bind_rows(
    f_meas(
      results_class,
      truth = tr_compliance_rec7,
      estimate = .pred_class,
      estimator = "macro"
    ),
    bal_accuracy(
      results_class,
      truth = tr_compliance_rec7,
      estimate = .pred_class,
      estimator = "macro"
    ),
    roc_auc(
      results_prob,
      truth = tr_compliance_rec7,
      starts_with(".pred_"),
      estimator = "hand_till"
    ),
    mn_log_loss(
      results_prob,
      truth = tr_compliance_rec7,
      starts_with(".pred_")
    )
  ) |>
    mutate(year_encoding = model_name, .before = 1)
}

test_metrics <- bind_rows(
  evaluate_test(fit_continuous, "Continuous (primary)"),
  evaluate_test(fit_categorical, "Categorical")
)

comparison <- test_metrics |>
  select(year_encoding, .metric, .estimate) |>
  pivot_wider(names_from = year_encoding, values_from = .estimate) |>
  mutate(
    delta_categorical_minus_continuous =
      Categorical - `Continuous (primary)`
  )

no_year_path <- "outputs/sensitivity_no_year/metrics_comparison.csv"
if (file.exists(no_year_path)) {
  no_year <- read_csv(no_year_path, show_col_types = FALSE) |>
    select(metric, `XGBoost (no admission year)`) |>
    rename(
      .metric = metric,
      `No admission year` = `XGBoost (no admission year)`
    )

  comparison <- comparison |>
    left_join(no_year, by = ".metric")
}

# ============================================================
# BOOTSTRAP 95% CI (marginal + paired deltas)
# ============================================================
# Method: patient-level cluster bootstrap (percentile), B = 2,000, matching
# 08_calibration_bootstrap.R. The same resampled patient sets are applied
# to both year representations (and, when available, the no-year model)
# within each replicate, giving valid PAIRED bootstrap CIs for the deltas.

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

preds_continuous_full  <- get_predictions(fit_continuous)
preds_categorical_full <- get_predictions(fit_categorical)

no_year_fit_path <- "outputs/sensitivity_no_year/fit_no_year_xgb.rds"
has_no_year_fit  <- file.exists(no_year_fit_path)
if (has_no_year_fit) {
  fit_no_year_loaded <- readRDS(no_year_fit_path) |> unbundle()
  preds_no_year <- get_predictions(fit_no_year_loaded)
}

patients_boot   <- unique(test_data$hash_key)
n_patients_boot <- length(patients_boot)

set.seed(3390)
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

year_metrics_ci <- bind_rows(
  bootstrap_marginal_ci(preds_continuous_full,  "Continuous (primary)"),
  bootstrap_marginal_ci(preds_categorical_full, "Categorical"),
  if (has_no_year_fit) bootstrap_marginal_ci(preds_no_year, "No admission year") else NULL
)

year_delta_ci <- bind_rows(
  bootstrap_delta_ci(preds_continuous_full, preds_categorical_full,
                     "Categorical minus continuous"),
  if (has_no_year_fit) {
    bootstrap_delta_ci(preds_continuous_full, preds_no_year,
                       "No admission year minus continuous")
  } else NULL
)

cat("\n--- MARGINAL 95% BOOTSTRAP CI ---\n")
print(year_metrics_ci, n = Inf)
cat("\n--- PAIRED DELTA 95% BOOTSTRAP CI ---\n")
print(year_delta_ci, n = Inf)

comparison <- comparison |>
  left_join(
    year_delta_ci |>
      filter(comparison == "Categorical minus continuous") |>
      select(.metric = metric,
             delta_categorical_lo_95 = lo_95,
             delta_categorical_hi_95 = hi_95,
             delta_categorical_ic_95 = ic_95),
    by = ".metric"
  )

if (has_no_year_fit) {
  comparison <- comparison |>
    left_join(
      year_delta_ci |>
        filter(comparison == "No admission year minus continuous") |>
        select(.metric = metric,
               delta_no_year_lo_95 = lo_95,
               delta_no_year_hi_95 = hi_95,
               delta_no_year_ic_95 = ic_95),
      by = ".metric"
    )
}

preds_categorical <- bind_cols(
  test_data |> select(tr_compliance_rec7),
  predict(fit_categorical, test_data)
)
cm_categorical <- conf_mat(
  preds_categorical,
  truth = tr_compliance_rec7,
  estimate = .pred_class
)

write_csv(cv_metrics, file.path(output_dir, "cv_metrics.csv"))
write_csv(test_metrics, file.path(output_dir, "test_metrics.csv"))
write_csv(
  comparison,
  file.path(output_dir, "metrics_comparison.csv")
)
write_csv(year_metrics_ci, file.path(output_dir, "metrics_ci.csv"))
write_csv(year_delta_ci,   file.path(output_dir, "delta_ci.csv"))
write_csv(
  as.data.frame(cm_categorical$table) |>
    as_tibble() |>
    rename(truth = Truth, prediction = Prediction, n = Freq),
  file.path(output_dir, "confusion_matrix_year_categorical.csv")
)
saveRDS(
  bundle(fit_categorical),
  file.path(output_dir, "fit_year_categorical.rds")
)

cat("\n=== ADMISSION-YEAR REPRESENTATION: TEST SET ===\n")
print(comparison, n = Inf)
cat("\nContinuous year remains the prespecified primary representation.\n")

