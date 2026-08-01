# ============================================================
# PAPER N°1 — Sensitivity Analysis: Social Integration Needs
# ============================================================
# Purpose  : Evaluate whether admission-time assessments of
#            social integration needs add predictive information
#            beyond the final model predictors.
#
# Measures : Global social integration needs
#            Human capital needs
#            Physical capital needs
#            Social capital needs
#
# Cohort   : 2016–2024. These variables were structurally absent
#            before 2015, reached 72.6% coverage in 2015, and
#            exceeded 96% coverage from 2016 onward.
#
# Design   : Ceteris paribus comparison within the same restricted
#            cohort:
#              A. Final predictor set without social-integration needs
#              B. Same predictor set plus the four new measures
#
#            Both models use:
#              - the original patient-level train/test allocation
#              - identical grouped 5-fold CV splits
#              - the final tuned XGBoost hyperparameters
#              - admission_year as a continuous predictor
#              - the same preprocessing and evaluation metrics
#
# Important: Social-integration measures recorded at discharge
#            (*_egr_or) are NOT used because they occur after the
#            prediction time point and would introduce leakage.
#
# Inputs   : Data/251001_c1_1025_df_prev1y.rds
#            outputs/train_data.rds
#            outputs/test_data.rds
#            outputs/tuning/best_params.csv
#
# Outputs  : outputs/sensitivity_social_integration/
#              coverage_by_year.csv
#              cohort_summary.csv
#              cv_metrics.csv
#              test_metrics.csv
#              metrics_comparison.csv
#              confusion_matrix_without_social.csv
#              confusion_matrix_with_social.csv
#              shap_importance_with_social.csv
#              fit_without_social.rds
#              fit_with_social.rds
#
# Author   : Jose Ruiz-Tagle Maturana
# Date     : 2026-07-27
# ============================================================

pacman::p_load(
  tidyverse, tidymodels, bundle, xgboost, doParallel, shapviz
)

output_dir <- "outputs/sensitivity_social_integration"
dir.create(output_dir, showWarnings = FALSE, recursive = TRUE)


# ============================================================
# 1. CONSTANTS
# ============================================================

START_YEAR <- 2016L
SEED_FOLDS <- 7342L
SEED_MODEL <- 5174L
SEED_SHAP  <- 4712L
SHAP_N     <- 5000L

social_vars <- c(
  "dg_global_nec_int_soc_or",
  "dg_nec_int_soc_cap_hum_or",
  "dg_nec_int_soc_cap_fis_or",
  "dg_nec_int_soc_cap_soc_or"
)

social_labels <- c(
  dg_global_nec_int_soc_or  = "Global social integration needs",
  dg_nec_int_soc_cap_hum_or = "Human capital needs",
  dg_nec_int_soc_cap_fis_or = "Physical capital needs",
  dg_nec_int_soc_cap_soc_or = "Social capital needs"
)

outcome_levels <- c("completion", "early dropout", "late dropout")


# ============================================================
# 2. LOAD DATA AND FINAL HYPERPARAMETERS
# ============================================================

raw_data    <- readRDS("Data/251001_c1_1025_df_prev1y.rds")
train_saved <- readRDS("outputs/train_data.rds")
test_saved  <- readRDS("outputs/test_data.rds")

best_params <- read_csv(
  "outputs/tuning/best_params.csv",
  show_col_types = FALSE
) |>
  select(trees, tree_depth, learn_rate, min_n,
         sample_size, loss_reduction)

required_raw <- c(
  "hash_key", "adm_date_rec2", "TABLE", "tr_compliance_rec7",
  social_vars
)
stopifnot(
  "Required variables are missing from the raw dataset" =
    all(required_raw %in% names(raw_data))
)
stopifnot(
  "Saved training and test sets must contain hash_key" =
    all(c("hash_key", "tr_compliance_rec7", "admission_year") %in%
          names(train_saved)) &&
    all(c("hash_key", "tr_compliance_rec7", "admission_year") %in%
          names(test_saved))
)

cat("\nFinal hyperparameters reused without modification:\n")
print(best_params)


# ============================================================
# 3. COVERAGE OF SOCIAL-INTEGRATION MEASURES BY YEAR
# ============================================================

coverage_by_year <- raw_data |>
  filter(tr_compliance_rec7 %in% outcome_levels) |>
  transmute(
    admission_year = as.integer(as.character(TABLE)),
    across(all_of(social_vars), ~ !is.na(.x))
  ) |>
  group_by(admission_year) |>
  summarise(
    n_episodes = n(),
    across(
      all_of(social_vars),
      list(
        n_available   = ~ sum(.x),
        pct_available = ~ round(mean(.x) * 100, 1)
      ),
      .names = "{.col}_{.fn}"
    ),
    .groups = "drop"
  ) |>
  arrange(admission_year)

write_csv(coverage_by_year, file.path(output_dir, "coverage_by_year.csv"))

cat("\n--- AVAILABILITY BY YEAR ---\n")
print(coverage_by_year)


# ============================================================
# 4. LINK ADMISSION-TIME MEASURES TO SAVED ANALYTICAL EPISODES
# ============================================================
# The saved analytical files no longer contain the episode ID or
# admission date. Episodes are therefore linked using:
#   patient ID + chronological sequence among eligible outcomes.
#
# The original pipeline preserved this chronological ordering.
# Outcome and admission year are checked after the join; the script
# stops immediately if any episode is mismatched.

raw_social <- raw_data |>
  arrange(hash_key, adm_date_rec2) |>
  filter(tr_compliance_rec7 %in% outcome_levels) |>
  group_by(hash_key) |>
  mutate(.eligible_episode_index = row_number()) |>
  ungroup() |>
  transmute(
    hash_key = as.character(hash_key),
    .eligible_episode_index,
    .raw_outcome = as.character(tr_compliance_rec7),
    .raw_admission_year = as.integer(as.character(TABLE)),
    across(all_of(social_vars))
  )

attach_social_measures <- function(saved_data, split_name) {
  linked <- saved_data |>
    mutate(hash_key = as.character(hash_key)) |>
    group_by(hash_key) |>
    mutate(.eligible_episode_index = row_number()) |>
    ungroup() |>
    left_join(
      raw_social,
      by = c("hash_key", ".eligible_episode_index"),
      relationship = "many-to-one"
    )

  n_unmatched <- sum(is.na(linked$.raw_outcome))
  outcome_mismatch <- sum(
    as.character(linked$tr_compliance_rec7) != linked$.raw_outcome,
    na.rm = TRUE
  )
  year_mismatch <- sum(
    as.integer(as.character(linked$admission_year)) !=
      linked$.raw_admission_year,
    na.rm = TRUE
  )

  cat(sprintf(
    "\n%s linkage: %d rows | unmatched = %d | outcome mismatch = %d | year mismatch = %d\n",
    split_name, nrow(linked), n_unmatched, outcome_mismatch, year_mismatch
  ))

  stopifnot(
    "Some analytical episodes could not be linked to the raw data" =
      n_unmatched == 0,
    "Outcome mismatch detected during episode linkage" =
      outcome_mismatch == 0,
    "Admission-year mismatch detected during episode linkage" =
      year_mismatch == 0
  )

  linked |>
    select(-.eligible_episode_index, -.raw_outcome, -.raw_admission_year)
}

train_augmented <- attach_social_measures(train_saved, "Training")
test_augmented  <- attach_social_measures(test_saved,  "Test")


# ============================================================
# 5. RECODE SOCIAL-INTEGRATION MEASURES
# ============================================================
# Missing values within 2016–2024 remain explicit "Unknown"
# categories. "Not observed" and "Under assessment" are retained
# as recorded assessment states rather than converted to missing.

recode_social_need <- function(x) {
  x_clean <- str_to_lower(str_squish(as.character(x)))

  recoded <- case_when(
    x_clean == "bajas"        ~ "Low",
    x_clean == "medias"       ~ "Medium",
    x_clean == "altas"        ~ "High",
    x_clean == "no observado" ~ "Not observed",
    x_clean == "en estudio"   ~ "Under assessment",
    is.na(x_clean) | x_clean == "" ~ "Unknown",
    TRUE ~ "Unknown"
  )
  recoded <- ifelse(recoded == "Unknown", "Not observed", recoded)
  
  factor(
    recoded,
    levels = c(
      "Low", "Medium", "High",
      "Not observed", "Under assessment"
    )
  )
}

prepare_restricted_cohort <- function(data) {
  data |>
    mutate(
      admission_year_num_check =
        as.integer(as.character(admission_year)),
      across(all_of(social_vars), recode_social_need)
    ) |>
    filter(admission_year_num_check >= START_YEAR) |>
    select(-admission_year_num_check)
}

train_social <- prepare_restricted_cohort(train_augmented)
test_social  <- prepare_restricted_cohort(test_augmented)

stopifnot(
  "Patients overlap between restricted training and test sets" =
    length(intersect(unique(train_social$hash_key),
                     unique(test_social$hash_key))) == 0,
  "Outcome levels changed in the restricted training cohort" =
    all(outcome_levels %in% unique(as.character(
      train_social$tr_compliance_rec7
    ))),
  "Outcome levels changed in the restricted test cohort" =
    all(outcome_levels %in% unique(as.character(
      test_social$tr_compliance_rec7
    )))
)

cohort_summary <- bind_rows(
  train_social |> mutate(split = "Train"),
  test_social  |> mutate(split = "Test")
) |>
  count(split, tr_compliance_rec7, name = "n_episodes") |>
  group_by(split) |>
  mutate(pct_episodes = round(n_episodes / sum(n_episodes) * 100, 2)) |>
  ungroup() |>
  arrange(split, tr_compliance_rec7)

# Patient counts are saved separately to avoid mixing episode- and
# patient-level denominators in the outcome rows.
patient_summary <- tibble(
  split = c("Train", "Test"),
  n_episodes = c(nrow(train_social), nrow(test_social)),
  n_patients = c(
    n_distinct(train_social$hash_key),
    n_distinct(test_social$hash_key)
  )
)

write_csv(cohort_summary, file.path(output_dir, "cohort_summary.csv"))
write_csv(patient_summary, file.path(output_dir, "patient_summary.csv"))

cat("\n--- RESTRICTED COHORT (2016–2024) ---\n")
print(patient_summary)
print(cohort_summary)

cat("\n--- SOCIAL-INTEGRATION DISTRIBUTIONS (TRAIN) ---\n")
train_social |>
  select(all_of(social_vars)) |>
  pivot_longer(everything(), names_to = "variable", values_to = "level") |>
  count(variable, level) |>
  group_by(variable) |>
  mutate(pct = round(n / sum(n) * 100, 2)) |>
  ungroup() |>
  print(n = Inf)


# ============================================================
# 6. IDENTICAL RECIPES, EXCEPT FOR THE FOUR NEW MEASURES
# ============================================================

make_recipe <- function(include_social) {
  rec <- recipe(tr_compliance_rec7 ~ ., data = train_social) |>
    update_role(hash_key, new_role = "id")

  if (!include_social) {
    rec <- rec |> step_rm(all_of(social_vars))
  }

  rec |>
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
}

recipe_without_social <- make_recipe(include_social = FALSE)
recipe_with_social    <- make_recipe(include_social = TRUE)

n_predictors_without <- prep(recipe_without_social, train_social) |>
  bake(new_data = NULL, all_predictors()) |>
  ncol()
n_predictors_with <- prep(recipe_with_social, train_social) |>
  bake(new_data = NULL, all_predictors()) |>
  ncol()

cat("\nPredictors after preprocessing:\n")
cat("  Without social-integration measures:", n_predictors_without, "\n")
cat("  With social-integration measures   :", n_predictors_with, "\n")


# ============================================================
# 7. FIXED FINAL XGBOOST SPECIFICATION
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
    seed             = SEED_MODEL
  ) |>
  set_mode("classification")

wf_without_social <- workflow() |>
  add_recipe(recipe_without_social) |>
  add_model(spec_fixed)

wf_with_social <- workflow() |>
  add_recipe(recipe_with_social) |>
  add_model(spec_fixed)


# ============================================================
# 8. IDENTICAL GROUPED 5-FOLD CROSS-VALIDATION
# ============================================================

set.seed(SEED_FOLDS)
cv_folds <- group_vfold_cv(train_social, group = hash_key, v = 5)

metrics_multiclass <- metric_set(
  roc_auc, f_meas, bal_accuracy, mn_log_loss
)

n_cores <- max(1L, min(5L, parallel::detectCores() - 1L))
if (n_cores > 1L) {
  cl <- makePSOCKcluster(n_cores)
  registerDoParallel(cl)
}
cat(sprintf("\nRunning paired 5-fold CV on %d core(s)...\n", n_cores))

set.seed(SEED_MODEL)
cv_without <- fit_resamples(
  wf_without_social,
  resamples = cv_folds,
  metrics = metrics_multiclass,
  control = control_resamples(
    save_pred = FALSE,
    parallel_over = "resamples"
  )
)

set.seed(SEED_MODEL)
cv_with <- fit_resamples(
  wf_with_social,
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
  collect_metrics(cv_without) |>
    mutate(model = "Without social-integration measures", .before = 1),
  collect_metrics(cv_with) |>
    mutate(model = "With social-integration measures", .before = 1)
)

write_csv(cv_metrics, file.path(output_dir, "cv_metrics.csv"))

cat("\n--- CROSS-VALIDATION METRICS ---\n")
cv_metrics |>
  select(model, .metric, mean, std_err) |>
  print(n = Inf)


# ============================================================
# 9. FIT BOTH MODELS AND EVALUATE THE SAME TEST SET
# ============================================================

cat("\nFitting both models on the restricted training cohort...\n")
fit_without_social <- fit(wf_without_social, train_social)
fit_with_social    <- fit(wf_with_social, train_social)

evaluate_test <- function(fitted_wf, model_name) {
  preds_class <- predict(fitted_wf, test_social)
  preds_prob  <- predict(fitted_wf, test_social, type = "prob")

  results_class <- bind_cols(
    test_social |> select(tr_compliance_rec7),
    preds_class
  )
  results_prob <- bind_cols(
    test_social |> select(tr_compliance_rec7),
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
    mutate(model = model_name, .before = 1)
}

test_metrics <- bind_rows(
  evaluate_test(
    fit_without_social,
    "Without social-integration measures"
  ),
  evaluate_test(
    fit_with_social,
    "With social-integration measures"
  )
)

metrics_comparison <- test_metrics |>
  select(model, .metric, .estimate) |>
  pivot_wider(names_from = model, values_from = .estimate) |>
  mutate(
    delta_with_minus_without =
      `With social-integration measures` -
      `Without social-integration measures`,
    pct_change = round(
      delta_with_minus_without /
        abs(`Without social-integration measures`) * 100,
      2
    )
  ) |>
  arrange(match(
    .metric,
    c("roc_auc", "f_meas", "bal_accuracy", "mn_log_loss")
  ))

write_csv(test_metrics, file.path(output_dir, "test_metrics.csv"))
write_csv(
  metrics_comparison,
  file.path(output_dir, "metrics_comparison.csv")
)

cat("\n=== TEST-SET COMPARISON: SOCIAL-INTEGRATION MEASURES ===\n")
print(metrics_comparison, n = Inf)
cat("\nInterpret log-loss in the opposite direction: lower is better.\n")


# ============================================================
# 9b. BOOTSTRAP 95% CI (marginal + paired delta)
# ============================================================
# Method: patient-level cluster bootstrap (percentile), B = 2,000, matching
# 08_calibration_bootstrap.R. Patients are resampled from the restricted
# 2016-2024 test cohort (test_social); the same resampled patient sets are
# applied to both models within each replicate, giving a valid PAIRED
# bootstrap CI for the delta reported in Table S6.

cat("\n--- BOOTSTRAP 95% CI (B = 2,000) ---\n")
B_BOOT <- 2000

prob_cols_boot <- paste0(".pred_", levels(test_social$tr_compliance_rec7))

get_predictions <- function(fitted_wf) {
  preds_prob  <- predict(fitted_wf, test_social, type = "prob")
  preds_class <- predict(fitted_wf, test_social)
  test_social |>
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

preds_without_social <- get_predictions(fit_without_social)
preds_with_social    <- get_predictions(fit_with_social)

patients_boot   <- unique(test_social$hash_key)
n_patients_boot <- length(patients_boot)

set.seed(5561)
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

social_metrics_ci <- bind_rows(
  bootstrap_marginal_ci(preds_without_social, "Without social-integration measures"),
  bootstrap_marginal_ci(preds_with_social,    "With social-integration measures")
)

social_delta_ci <- bootstrap_delta_ci(
  preds_without_social, preds_with_social,
  "With minus without social-integration measures"
)

cat("\n--- MARGINAL 95% BOOTSTRAP CI ---\n")
print(social_metrics_ci, n = Inf)
cat("\n--- PAIRED DELTA 95% BOOTSTRAP CI ---\n")
cat("(A CI excluding zero indicates social-integration measures add\n")
cat(" discrimination beyond resampling noise, at the 5% level.)\n")
print(social_delta_ci, n = Inf)

metrics_comparison <- metrics_comparison |>
  left_join(
    social_delta_ci |>
      select(.metric = metric, delta_lo_95 = lo_95, delta_hi_95 = hi_95,
             delta_ic_95 = ic_95),
    by = ".metric"
  )

# Re-save metrics_comparison.csv now that the bootstrap CI columns have
# been added (the earlier write_csv() call above only had point estimates).
write_csv(
  metrics_comparison,
  file.path(output_dir, "metrics_comparison.csv")
)
write_csv(social_metrics_ci, file.path(output_dir, "metrics_ci.csv"))
write_csv(social_delta_ci,   file.path(output_dir, "delta_ci.csv"))


# ============================================================
# 10. CONFUSION MATRICES
# ============================================================

save_confusion_matrix <- function(fitted_wf, filename) {
  predictions <- bind_cols(
    test_social |> select(tr_compliance_rec7),
    predict(fitted_wf, test_social)
  )

  cm <- conf_mat(
    predictions,
    truth = tr_compliance_rec7,
    estimate = .pred_class
  )

  cm_tidy <- as.data.frame(cm$table) |>
    as_tibble() |>
    rename(truth = Truth, prediction = Prediction, n = Freq)

  write_csv(cm_tidy, file.path(output_dir, filename))
  cm
}

cm_without <- save_confusion_matrix(
  fit_without_social,
  "confusion_matrix_without_social.csv"
)
cm_with <- save_confusion_matrix(
  fit_with_social,
  "confusion_matrix_with_social.csv"
)

cat("\n--- CONFUSION MATRIX: WITHOUT SOCIAL-INTEGRATION MEASURES ---\n")
print(cm_without)
cat("\n--- CONFUSION MATRIX: WITH SOCIAL-INTEGRATION MEASURES ---\n")
print(cm_with)


# ============================================================
# 11. TREESHAP IMPORTANCE FOR THE AUGMENTED MODEL
# ============================================================
# Exact TreeSHAP values are calculated on a reproducible sample of
# up to 5,000 training episodes. The output retains dummy-level
# categories, including Unknown, so their contribution can be
# inspected explicitly.

set.seed(SEED_SHAP)
shap_sample <- train_social |>
  slice_sample(n = min(SHAP_N, nrow(train_social)))

recipe_fit_with <- extract_recipe(fit_with_social)
xgb_fit_with    <- extract_fit_engine(fit_with_social)

X_shap <- recipe_fit_with |>
  bake(new_data = shap_sample, all_predictors()) |>
  as.matrix()

shap_object <- shapviz(
  xgb_fit_with,
  X_pred = X_shap,
  interactions = FALSE
)

mean_abs_shap <- function(mshap_obj) {
  shap_matrices <- lapply(
    mshap_obj,
    function(s) abs(get_shap_values(s))
  )
  mean_across_classes <- Reduce("+", shap_matrices) /
    length(shap_matrices)
  col_means <- colMeans(mean_across_classes)

  tibble(
    variable = names(col_means),
    mean_abs_shap = as.numeric(col_means)
  ) |>
    arrange(desc(mean_abs_shap)) |>
    mutate(rank = row_number())
}

shap_importance <- mean_abs_shap(shap_object) |>
  mutate(
    predictor_group = case_when(
      str_starts(variable, "dg_global_nec_int_soc_or_") ~
        social_labels[["dg_global_nec_int_soc_or"]],
      str_starts(variable, "dg_nec_int_soc_cap_hum_or_") ~
        social_labels[["dg_nec_int_soc_cap_hum_or"]],
      str_starts(variable, "dg_nec_int_soc_cap_fis_or_") ~
        social_labels[["dg_nec_int_soc_cap_fis_or"]],
      str_starts(variable, "dg_nec_int_soc_cap_soc_or_") ~
        social_labels[["dg_nec_int_soc_cap_soc_or"]],
      TRUE ~ "Original final-model predictor"
    ),
    is_social_integration =
      predictor_group != "Original final-model predictor"
  )

write_csv(
  shap_importance,
  file.path(output_dir, "shap_importance_with_social.csv")
)

cat("\n--- SOCIAL-INTEGRATION SHAP TERMS ---\n")
shap_importance |>
  filter(is_social_integration) |>
  print(n = Inf)


# ============================================================
# 12. SAVE FITTED MODELS
# ============================================================

saveRDS(
  bundle(fit_without_social),
  file.path(output_dir, "fit_without_social.rds")
)
saveRDS(
  bundle(fit_with_social),
  file.path(output_dir, "fit_with_social.rds")
)

cat("\n--- OUTPUTS SAVED ---\n")
cat("Directory:", output_dir, "\n")
cat("Primary comparison: metrics_comparison.csv\n")
cat("SHAP ranking      : shap_importance_with_social.csv\n")
cat("Models            : fit_without_social.rds / fit_with_social.rds\n")
