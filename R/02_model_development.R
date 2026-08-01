# ============================================================
# PAPER N°1 — Benchmark Model Training & Evaluation
# ============================================================
# Purpose  : Train four benchmark classifiers on train_data,
#            compare 5-fold CV and held-out test performance.
#            No hyperparameter tuning is performed here.
#            Tuning will be applied to the best-performing model
#            in a separate script (03_tuning.R).
#
# Outcome  : tr_compliance_rec7
#            (completion | early dropout | late dropout)
#            Reference level → "completion"
#
# Models   : Multinomial logistic regression (glmnet)
#            Random forest                  (ranger)
#            XGBoost                        (xgboost)
#            CatBoost                       (catboost + treesnip)
#
# Metrics  : Macro-F1, balanced accuracy, Hand-Till ROC-AUC,
#            multinomial log loss, confusion matrix
#
# CV note  : Group-aware 5-fold CV: all episodes from the same
#            patient (hash_key) are kept in the same fold to
#            prevent data leakage across folds.
#
# Input    : outputs/train_data.rds
#            outputs/test_data.rds
#
# Outputs  : outputs/models/   → bundled fitted workflows (.rds)
#            outputs/metrics/  → CV metrics, test metrics,
#                                confusion matrices
#
# Author   : Jose Ruiz-Tagle Maturana
# Date     : 2026-07-01
# ============================================================


# ============================================================
# 1. LOAD PACKAGES AND DATA
# ============================================================

# CatBoost requires installation from the GitHub release page
# (not available on CRAN). Run once if not yet installed:
#
#install.packages('remotes')
# remotes::install_url('https://github.com/catboost/catboost/releases/download/v1.2.10/catboost-R-windows-x86_64-1.2.10.tgz', INSTALL_opts = c("--no-multiarch", "--no-test-load"))

# Install the CatBoost-enabled treesnip extension according to the
# repository documentation if it is not already available.

pacman::p_load(
  tidyverse,    # data wrangling
  tidymodels,   # modelling framework (recipes, parsnip, yardstick, rsample)
  bundle,       # safe serialization of fitted model objects
  glmnet,       # multinomial logistic regression engine
  ranger,       # random forest engine
  xgboost,      # gradient boosting engine
  vip           # variable importance plots
)

# CatBoost loaded separately — graceful fallback if not installed
catboost_available <- requireNamespace("catboost", quietly = TRUE) &&
                      requireNamespace("treesnip", quietly = TRUE)

if (catboost_available) {
  library(catboost)
  library(treesnip)
  message("CatBoost: available.")
} else {
  message(
    "CatBoost not available — install catboost + treesnip to include it.\n",
    "All other benchmark models will proceed."
  )
}

# Output directories
dir.create("outputs/models",  showWarnings = FALSE, recursive = TRUE)
dir.create("outputs/metrics", showWarnings = FALSE, recursive = TRUE)

# Load preprocessed data
train_data <- readRDS("outputs/train_data.rds")
test_data  <- readRDS("outputs/test_data.rds")

cat("Training :", nrow(train_data), "obs |",
    n_distinct(train_data$hash_key), "patients\n")
cat("Test     :", nrow(test_data),  "obs |",
    n_distinct(test_data$hash_key),  "patients\n")
cat("Outcome levels:", paste(levels(train_data$tr_compliance_rec7),
                             collapse = " | "), "\n")
cat("\nOutcome distribution (train):\n")
print(prop.table(table(train_data$tr_compliance_rec7)), digits = 3)
cat("\nOutcome distribution (test):\n")
print(prop.table(table(test_data$tr_compliance_rec7)), digits = 3)


# ============================================================
# 2. DEFINE OUTCOME AND PREDICTOR ROLES
# ============================================================
# hash_key           → role = "id"   (never a predictor)
# tr_compliance_rec7 → outcome
# All other columns  → predictor (recipe default)

# Confirm numeric columns with residual NAs (should be median-imputed in recipe)
cat("\nNumeric columns with NA in train_data:\n")
train_data |>
  select(-hash_key, -tr_compliance_rec7) |>
  select(where(is.numeric)) |>
  summarise(across(everything(), ~sum(is.na(.)))) |>
  pivot_longer(everything(), names_to = "variable", values_to = "n_na") |>
  filter(n_na > 0) |>
  print()

# Factor columns should have zero NAs (encoded as "Unknown" in pipeline 01)
cat("\nFactor columns with NA in train_data (should be 0):\n")
train_data |>
  select(-hash_key, -tr_compliance_rec7) |>
  select(where(is.factor)) |>
  summarise(across(everything(), ~sum(is.na(.)))) |>
  pivot_longer(everything(), names_to = "variable", values_to = "n_na") |>
  filter(n_na > 0) |>
  print()


# ============================================================
# 3. BUILD PREPROCESSING RECIPES
# ============================================================
# Three recipe tracks, one per model family:
#
#   recipe_linear   → logistic regression
#                     (median impute → dummy → normalize → zero-var)
#
#   recipe_tree     → random forest, XGBoost
#                     (median impute → dummy → zero-var)
#                     RF handles factor levels well with dummies;
#                     XGBoost requires numeric input.
#
#   recipe_catboost → CatBoost only
#                     (median impute → zero-var; factors kept natively)
#
# Key point: hash_key is assigned role = "id" in all recipes
# so it is never treated as a predictor.

recipe_base <- recipe(tr_compliance_rec7 ~ ., data = train_data) |>
  update_role(hash_key, new_role = "id") |>
  # days_since_prev_episode_log: NA = first episode (XGBoost handles NA
  # natively). Excluding it from imputation preserves that signal.
  step_impute_median(all_numeric_predictors(), -days_since_prev_episode_log)

# Logistic regression — needs dummies and normalization
# step_zv must precede step_normalize: dummy columns for levels with
# no observations (e.g. *_Unknown when a variable had zero NAs) would
# otherwise trigger a zero-variance warning during scaling.
# days_since_prev_episode_log: NAs are structural (first episode).
# step_indicate_na() creates a binary flag preserving that signal;
# step_impute_median() then fills the original column so glmnet
# receives no NAs. Both columns enter the model.
recipe_linear <- recipe_base |>
  step_indicate_na(days_since_prev_episode_log) |>
  step_impute_median(days_since_prev_episode_log) |>
  step_dummy(all_nominal_predictors()) |>
  step_zv(all_predictors()) |>
  step_normalize(all_numeric_predictors())

# Tree-based (RF, XGBoost) — dummies but no normalization
recipe_tree <- recipe_base |>
  step_dummy(all_nominal_predictors()) |>
  step_zv(all_predictors())

# CatBoost — keeps factors, handles them natively
recipe_catboost <- recipe_base |>
  step_zv(all_predictors())

# Sanity check: baked dimensions on training data
cat("\nBaked predictor dims (linear recipe):",
    prep(recipe_linear, train_data) |> juice() |> ncol() - 1, "predictors\n")
cat("Baked predictor dims (tree recipe)  :",
    prep(recipe_tree,   train_data) |> juice() |> ncol() - 1, "predictors\n")


# ============================================================
# 4. TRAIN BENCHMARK MODELS
# ============================================================

# ---- 4a. Model specifications (default/reference hyperparameters) ----

# Multinomial logistic regression — L1 regularization, small penalty
# (Elastic net: penalty and mixture are set at benchmark values;
#  not tuned here. mixture = 1 → LASSO.)
spec_lr <- multinom_reg(penalty = 0.001, mixture = 1) |>
  set_engine("glmnet") |>
  set_mode("classification")

# Random forest — 500 trees, importance retained for post-hoc analysis
spec_rf <- rand_forest(trees = 500) |>
  set_engine(
    "ranger",
    importance  = "impurity",
    num.threads = parallel::detectCores() - 1,
    seed        = 2891
  ) |>
  set_mode("classification")

# XGBoost — moderate trees, learning rate, and subsampling
spec_xgb <- boost_tree(
  trees       = 300,
  learn_rate  = 0.05,
  tree_depth  = 6,
  min_n       = 10,
  sample_size = 0.8        # row subsampling via parsnip (not set_engine)
) |>
  set_engine(
    "xgboost",
    colsample_bytree = 0.8,
    counts           = FALSE,  # treat colsample_bytree as proportion, not count
    eval_metric      = "mlogloss",
    seed             = 5174
  ) |>
  set_mode("classification")

# CatBoost — moderate trees, similar learning rate
if (catboost_available) {
  spec_catboost <- boost_tree(trees = 300, learn_rate = 0.05) |>
    set_engine(
      "catboost",
      loss_function = "MultiClass",
      random_seed   = 6037
    ) |>
    set_mode("classification")
}


# ---- 4b. Workflows ----

wf_lr <- workflow() |>
  add_recipe(recipe_linear) |>
  add_model(spec_lr)

wf_rf <- workflow() |>
  add_recipe(recipe_tree) |>
  add_model(spec_rf)

wf_xgb <- workflow() |>
  add_recipe(recipe_tree) |>
  add_model(spec_xgb)

if (catboost_available) {
  wf_catboost <- workflow() |>
    add_recipe(recipe_catboost) |>
    add_model(spec_catboost)
}


# ---- 4c. Group-aware 5-fold cross-validation ----
# All episodes from the same patient stay in the same fold.

set.seed(7342)

cv_folds <- group_vfold_cv(
  train_data,
  group = hash_key,
  v     = 5
)

cat("\nCV folds:", nrow(cv_folds), "| Grouping: hash_key (no strata: patients have mixed outcomes)\n")


# ---- 4d. Metric set ----
# roc_auc      → Hand-Till estimator (multiclass default in yardstick)
# f_meas       → macro average across classes
# bal_accuracy → macro balanced accuracy
# mn_log_loss  → multinomial log loss (lower = better)

multiclass_metrics <- metric_set(
  roc_auc,
  f_meas,
  bal_accuracy,
  mn_log_loss
)

ctrl_rs <- control_resamples(save_pred = TRUE, verbose = FALSE)


# ---- 4e. Fit on resamples ----

cat("\n[1/4] Logistic Regression — fitting resamples...\n")
rs_lr <- fit_resamples(wf_lr, cv_folds,
                       metrics = multiclass_metrics,
                       control = ctrl_rs)

cat("[2/4] Random Forest — fitting resamples...\n")
rs_rf <- fit_resamples(wf_rf, cv_folds,
                       metrics = multiclass_metrics,
                       control = ctrl_rs)

cat("[3/4] XGBoost — fitting resamples...\n")
rs_xgb <- fit_resamples(wf_xgb, cv_folds,
                        metrics = multiclass_metrics,
                        control = ctrl_rs)

if (catboost_available) {
  cat("[4/4] CatBoost — fitting resamples...\n")
  rs_catboost <- fit_resamples(wf_catboost, cv_folds,
                               metrics = multiclass_metrics,
                               control = ctrl_rs)
} else {
  cat("[4/4] CatBoost — SKIPPED (engine not available)\n")
}


# ============================================================
# 5. EVALUATE ON TEST SET
# ============================================================

# ---- 5a. Fit final models on full training data ----

cat("\nFitting final models on full training data...\n")
fit_lr  <- fit(wf_lr,  train_data)
fit_rf  <- fit(wf_rf,  train_data)
fit_xgb <- fit(wf_xgb, train_data)

if (catboost_available) {
  fit_catboost <- fit(wf_catboost, train_data)
}


# ---- 5b. Test-set evaluation helper ----
# Returns a tidy tibble of all four multiclass metrics.

evaluate_on_test <- function(fitted_wf, model_name) {
  preds_class <- predict(fitted_wf, test_data)
  preds_prob  <- predict(fitted_wf, test_data, type = "prob")

  # Keep class and probability predictions in separate data frames.
  # If combined, starts_with(".pred_") would also select .pred_class
  # alongside the three probability columns, causing a level-count
  # mismatch in roc_auc() and mn_log_loss().
  results_class <- test_data |>
    select(tr_compliance_rec7) |>
    bind_cols(preds_class)

  results_prob <- test_data |>
    select(tr_compliance_rec7) |>
    bind_cols(preds_prob)

  f1  <- f_meas(results_class,
                truth = tr_compliance_rec7, estimate = .pred_class,
                estimator = "macro")

  bac <- bal_accuracy(results_class,
                      truth = tr_compliance_rec7, estimate = .pred_class,
                      estimator = "macro")

  auc <- roc_auc(results_prob,
                 truth = tr_compliance_rec7,
                 starts_with(".pred_"),
                 estimator = "hand_till")

  ll  <- mn_log_loss(results_prob,
                     truth = tr_compliance_rec7,
                     starts_with(".pred_"))

  bind_rows(f1, bac, auc, ll) |>
    mutate(model = model_name, .before = 1)
}


# ---- 5c. Compute test metrics for all models ----

test_metrics_list <- list(
  evaluate_on_test(fit_lr,       "Logistic Regression"),
  evaluate_on_test(fit_rf,       "Random Forest"),
  evaluate_on_test(fit_xgb,      "XGBoost"),
  if (catboost_available) evaluate_on_test(fit_catboost, "CatBoost")
)

test_metrics <- bind_rows(test_metrics_list) |>
  select(model, .metric, .estimate)


# ---- 5d. CV metrics summary ----

cv_metrics <- bind_rows(
  collect_metrics(rs_lr)  |> mutate(model = "Logistic Regression"),
  collect_metrics(rs_rf)  |> mutate(model = "Random Forest"),
  collect_metrics(rs_xgb) |> mutate(model = "XGBoost"),
  if (catboost_available)
    collect_metrics(rs_catboost) |> mutate(model = "CatBoost")
  else
    NULL
) |>
  select(model, .metric, mean, std_err)


# ---- 5e. Combined comparison table (CV mean vs test) ----

comparison_table <- cv_metrics |>
  rename(cv_mean = mean, cv_se = std_err) |>
  left_join(
    test_metrics |> rename(test_estimate = .estimate),
    by = c("model", ".metric")
  ) |>
  arrange(.metric, desc(test_estimate))

cat("\n--- BENCHMARK RESULTS: CV (5-fold) vs Test Set ---\n")
print(comparison_table, n = Inf)


# ============================================================
# 5f. BOOTSTRAP 95% CI FOR TEST-SET METRICS
# ============================================================
# Method: patient-level cluster bootstrap (percentile), B = 2,000.
# Patients (hash_key) are resampled with replacement and all their
# episodes are carried along, preserving within-patient correlation
# (same method as the final model's bootstrap in 08_calibration_bootstrap.R).
# The same B resampled patient sets are reused across all four models so
# the four CIs are computed under identical resampling.

cat("\n--- BOOTSTRAP 95% CI FOR TEST-SET METRICS (B = 2,000) ---\n")
B_BOOT <- 2000

get_test_predictions <- function(fitted_wf) {
  preds_prob  <- predict(fitted_wf, test_data, type = "prob")
  preds_class <- predict(fitted_wf, test_data)
  test_data |>
    select(hash_key, tr_compliance_rec7) |>
    bind_cols(preds_prob, preds_class)
}

prob_cols_boot <- paste0(".pred_", levels(test_data$tr_compliance_rec7))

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

patients_boot   <- unique(test_data$hash_key)
n_patients_boot <- length(patients_boot)

set.seed(9146)
boot_patient_sets <- map(
  seq_len(B_BOOT),
  ~ sample(patients_boot, n_patients_boot, replace = TRUE)
)

bootstrap_test_ci <- function(fitted_wf, model_name) {
  preds <- get_test_predictions(fitted_wf)

  boot_vals <- map_dfr(boot_patient_sets, function(keys) {
    d <- tibble(hash_key = keys) |>
      left_join(preds, by = "hash_key", relationship = "many-to-many")
    compute_boot_metrics(d)
  }) |>
    drop_na()

  point_est <- compute_boot_metrics(preds)

  boot_vals |>
    summarise(across(everything(), list(
      lo_95 = ~ quantile(.x, 0.025),
      hi_95 = ~ quantile(.x, 0.975)
    ))) |>
    pivot_longer(everything(),
                 names_to = c(".metric", ".value"),
                 names_pattern = "(.+)_(lo_95|hi_95)") |>
    mutate(
      model         = model_name,
      test_estimate = point_est[.metric],
      ic_95         = sprintf("[%.4f, %.4f]", lo_95, hi_95)
    ) |>
    select(model, .metric, test_estimate, lo_95, hi_95, ic_95)
}

test_metrics_ci <- bind_rows(
  bootstrap_test_ci(fit_lr,  "Logistic Regression"),
  bootstrap_test_ci(fit_rf,  "Random Forest"),
  bootstrap_test_ci(fit_xgb, "XGBoost"),
  if (catboost_available) bootstrap_test_ci(fit_catboost, "CatBoost") else NULL
)

cat("\n--- TEST-SET METRICS WITH 95% BOOTSTRAP CI ---\n")
print(test_metrics_ci, n = Inf)

comparison_table <- comparison_table |>
  left_join(
    test_metrics_ci |>
      select(model, .metric, test_lo_95 = lo_95, test_hi_95 = hi_95,
             test_ic_95 = ic_95),
    by = c("model", ".metric")
  )


# ============================================================
# 6. CONFUSION MATRICES (TEST SET)
# ============================================================

make_conf_mat <- function(fitted_wf, model_name) {
  preds <- bind_cols(
    test_data |> select(tr_compliance_rec7),
    predict(fitted_wf, test_data)
  )
  list(
    model    = model_name,
    conf_mat = conf_mat(preds,
                        truth    = tr_compliance_rec7,
                        estimate = .pred_class)
  )
}

conf_matrices <- list(
  make_conf_mat(fit_lr,  "Logistic Regression"),
  make_conf_mat(fit_rf,  "Random Forest"),
  make_conf_mat(fit_xgb, "XGBoost")
)

if (catboost_available) {
  conf_matrices <- c(
    conf_matrices,
    list(make_conf_mat(fit_catboost, "CatBoost"))
  )
}

cat("\n--- CONFUSION MATRICES (Test Set) ---\n")
walk(conf_matrices, function(cm_obj) {
  cat("\n", cm_obj$model, "\n", sep = "")
  print(cm_obj$conf_mat)
})


# ============================================================
# 7. SAVE MODEL OBJECTS AND EXPORT METRICS
# ============================================================

# ---- 7a. Bundle and save fitted workflows ----
# bundle() ensures safe serialization for xgboost, ranger, etc.

saveRDS(bundle(fit_lr),  "outputs/models/fit_lr.rds")
saveRDS(bundle(fit_rf),  "outputs/models/fit_rf.rds")
saveRDS(bundle(fit_xgb), "outputs/models/fit_xgb.rds")

if (catboost_available) {
  saveRDS(bundle(fit_catboost), "outputs/models/fit_catboost.rds")
}

# To reload and use a saved model:
#   fit_rf <- readRDS("outputs/models/fit_rf.rds") |> unbundle()
#   predict(fit_rf, new_data)


# ---- 7b. Export metrics ----

write_csv(cv_metrics,       "outputs/metrics/cv_metrics_benchmark.csv")
write_csv(test_metrics,     "outputs/metrics/test_metrics_benchmark.csv")
write_csv(test_metrics_ci,  "outputs/metrics/test_metrics_benchmark_ci.csv")
write_csv(comparison_table, "outputs/metrics/comparison_benchmark.csv")
saveRDS(conf_matrices,      "outputs/metrics/conf_matrices_benchmark.rds")


