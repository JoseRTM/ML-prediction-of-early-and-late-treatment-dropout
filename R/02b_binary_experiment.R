# ============================================================
# PAPER N°1 — Binary Outcome Experiment
# ============================================================
# Exact same pipeline as 02_model_development.R.
# Only change: outcome collapsed to two classes.
#
#   completion   → completion   (unchanged)
#   early dropout ┐
#   late dropout  ┘ → dropout
#
# Purpose: assess whether binary framing yields better
#          benchmark performance than the 3-class version.
#
# Differences from 02_model_development.R (minimal):
#   - Outcome recoded to 2 levels
#   - logistic_reg replaces multinom_reg (binary-appropriate)
#   - roc_auc: binary estimator, single prob column
#   - f_meas / bal_accuracy: event_level = "second" (dropout)
#   - mn_log_loss: single prob column
#
# Input    : outputs/train_data.rds
#            outputs/test_data.rds
#
# Outputs  : outputs/models_binary/   → bundled fitted workflows
#            outputs/metrics_binary/  → CV metrics, test metrics,
#                                       confusion matrices
#
# Author   : Jose Ruiz-Tagle Maturana
# Date     : 2026-07-01
# ============================================================


# ============================================================
# 1. LOAD PACKAGES AND DATA
# ============================================================

pacman::p_load(
  tidyverse, tidymodels, bundle, glmnet, ranger, xgboost, vip
)

catboost_available <- requireNamespace("catboost", quietly = TRUE) &&
                      requireNamespace("treesnip", quietly = TRUE)
if (catboost_available) { library(catboost); library(treesnip) }

dir.create("outputs/models_binary",  showWarnings = FALSE, recursive = TRUE)
dir.create("outputs/metrics_binary", showWarnings = FALSE, recursive = TRUE)


# ============================================================
# 2. RECODE OUTCOME: 3 classes → 2 classes
# ============================================================
# "completion"    → "completion"  (first / reference level)
# "early dropout" → "dropout"     (second / event level)
# "late dropout"  → "dropout"

collapse_outcome <- function(df) {
  df |>
    mutate(tr_compliance_rec7 = factor(
      case_when(
        tr_compliance_rec7 == "completion" ~ "completion",
        TRUE                               ~ "dropout"
      ),
      levels = c("completion", "dropout")
    ))
}

train_b <- readRDS("outputs/train_data.rds") |> collapse_outcome()
test_b  <- readRDS("outputs/test_data.rds")  |> collapse_outcome()

cat("Outcome distribution (train):\n")
print(prop.table(table(train_b$tr_compliance_rec7)), digits = 3)
cat("\nOutcome distribution (test):\n")
print(prop.table(table(test_b$tr_compliance_rec7)), digits = 3)


# ============================================================
# 3. BUILD PREPROCESSING RECIPES
# ============================================================
# Identical structure to 02_model_development.R.

recipe_base_b <- recipe(tr_compliance_rec7 ~ ., data = train_b) |>
  update_role(hash_key, new_role = "id") |>
  step_impute_median(all_numeric_predictors())

recipe_linear_b <- recipe_base_b |>
  step_dummy(all_nominal_predictors()) |>
  step_zv(all_predictors()) |>
  step_normalize(all_numeric_predictors())

recipe_tree_b <- recipe_base_b |>
  step_dummy(all_nominal_predictors()) |>
  step_zv(all_predictors())

recipe_catboost_b <- recipe_base_b |>
  step_zv(all_predictors())


# ============================================================
# 4. TRAIN BENCHMARK MODELS
# ============================================================

# ---- Model specs ----
# logistic_reg replaces multinom_reg: semantically correct for binary,
# and glmnet's binomial family is more efficient than multinomial here.

spec_lr_b <- logistic_reg(penalty = 0.001, mixture = 1) |>
  set_engine("glmnet") |>
  set_mode("classification")

spec_rf_b <- rand_forest(trees = 500) |>
  set_engine("ranger",
             importance  = "impurity",
             num.threads = parallel::detectCores() - 1,
             seed        = 2891) |>
  set_mode("classification")

spec_xgb_b <- boost_tree(
  trees       = 300,
  learn_rate  = 0.05,
  tree_depth  = 6,
  min_n       = 10,
  sample_size = 0.8
) |>
  set_engine("xgboost",
             colsample_bytree = 0.8,
             counts           = FALSE,
             eval_metric      = "logloss",
             seed             = 5174) |>
  set_mode("classification")

if (catboost_available) {
  spec_catboost_b <- boost_tree(trees = 300, learn_rate = 0.05) |>
    set_engine("catboost",
               loss_function = "Logloss",
               random_seed   = 6037) |>
    set_mode("classification")
}

# ---- Workflows ----

wf_lr_b <- workflow() |> add_recipe(recipe_linear_b)   |> add_model(spec_lr_b)
wf_rf_b <- workflow() |> add_recipe(recipe_tree_b)     |> add_model(spec_rf_b)
wf_xgb_b <- workflow() |> add_recipe(recipe_tree_b)   |> add_model(spec_xgb_b)
if (catboost_available)
  wf_catboost_b <- workflow() |> add_recipe(recipe_catboost_b) |> add_model(spec_catboost_b)

# ---- Group-aware 5-fold CV ----

set.seed(7342)

cv_folds_b <- group_vfold_cv(train_b, group = hash_key, v = 5)

# ---- Metric set ----
# roc_auc: binary (symmetric, same value regardless of event level)
# f_meas / bal_accuracy: event_level = "second" → "dropout" as positive class
# mn_log_loss: binary log loss

binary_metrics <- metric_set(roc_auc, f_meas, bal_accuracy, mn_log_loss)

ctrl_rs <- control_resamples(save_pred = TRUE, verbose = FALSE)

# ---- Fit on resamples ----

cat("\n[1/4] Logistic Regression — fitting resamples...\n")
rs_lr_b <- fit_resamples(wf_lr_b, cv_folds_b,
                         metrics = binary_metrics, control = ctrl_rs)

cat("[2/4] Random Forest — fitting resamples...\n")
rs_rf_b <- fit_resamples(wf_rf_b, cv_folds_b,
                         metrics = binary_metrics, control = ctrl_rs)

cat("[3/4] XGBoost — fitting resamples...\n")
rs_xgb_b <- fit_resamples(wf_xgb_b, cv_folds_b,
                           metrics = binary_metrics, control = ctrl_rs)

if (catboost_available) {
  cat("[4/4] CatBoost — fitting resamples...\n")
  rs_catboost_b <- fit_resamples(wf_catboost_b, cv_folds_b,
                                 metrics = binary_metrics, control = ctrl_rs)
} else {
  cat("[4/4] CatBoost — SKIPPED\n")
}


# ============================================================
# 5. EVALUATE ON TEST SET
# ============================================================

# ---- Fit final models on full training data ----

cat("\nFitting final models on full training data...\n")
fit_lr_b  <- fit(wf_lr_b,  train_b)
fit_rf_b  <- fit(wf_rf_b,  train_b)
fit_xgb_b <- fit(wf_xgb_b, train_b)
if (catboost_available) fit_catboost_b <- fit(wf_catboost_b, train_b)

# ---- Test-set evaluation helper ----
# For binary outcomes, roc_auc, f_meas, bal_accuracy, and mn_log_loss
# all receive a single probability column (.pred_dropout).
# event_level = "second" designates "dropout" as the positive class.

evaluate_on_test_b <- function(fitted_wf, model_name) {
  preds_class <- predict(fitted_wf, test_b)
  preds_prob  <- predict(fitted_wf, test_b, type = "prob")

  results_class <- test_b |>
    select(tr_compliance_rec7) |>
    bind_cols(preds_class)

  results_prob <- test_b |>
    select(tr_compliance_rec7) |>
    bind_cols(preds_prob)

  f1  <- f_meas(results_class,
                truth = tr_compliance_rec7, estimate = .pred_class,
                event_level = "second")

  bac <- bal_accuracy(results_class,
                      truth = tr_compliance_rec7, estimate = .pred_class,
                      event_level = "second")

  auc <- roc_auc(results_prob,
                 truth = tr_compliance_rec7,
                 .pred_dropout,
                 event_level = "second")

  ll  <- mn_log_loss(results_prob,
                     truth = tr_compliance_rec7,
                     .pred_dropout,
                     event_level = "second")

  bind_rows(f1, bac, auc, ll) |>
    mutate(model = model_name, .before = 1)
}

# ---- Compute test metrics ----

test_metrics_b <- bind_rows(
  evaluate_on_test_b(fit_lr_b,  "Logistic Regression"),
  evaluate_on_test_b(fit_rf_b,  "Random Forest"),
  evaluate_on_test_b(fit_xgb_b, "XGBoost"),
  if (catboost_available) evaluate_on_test_b(fit_catboost_b, "CatBoost")
) |>
  select(model, .metric, .estimate)

# ---- CV metrics summary ----

cv_metrics_b <- bind_rows(
  collect_metrics(rs_lr_b)  |> mutate(model = "Logistic Regression"),
  collect_metrics(rs_rf_b)  |> mutate(model = "Random Forest"),
  collect_metrics(rs_xgb_b) |> mutate(model = "XGBoost"),
  if (catboost_available)
    collect_metrics(rs_catboost_b) |> mutate(model = "CatBoost")
) |>
  select(model, .metric, mean, std_err)

# ---- Print comparison ----

comparison_b <- cv_metrics_b |>
  rename(cv_mean = mean, cv_se = std_err) |>
  left_join(
    test_metrics_b |> rename(test_estimate = .estimate),
    by = c("model", ".metric")
  ) |>
  arrange(.metric, desc(test_estimate))

cat("\n--- BINARY EXPERIMENT: CV (5-fold) vs Test Set ---\n")
print(comparison_b, n = Inf)


# ============================================================
# 6. CONFUSION MATRICES (TEST SET)
# ============================================================

make_conf_mat_b <- function(fitted_wf, model_name) {
  preds <- bind_cols(
    test_b |> select(tr_compliance_rec7),
    predict(fitted_wf, test_b)
  )
  list(
    model    = model_name,
    conf_mat = conf_mat(preds,
                        truth    = tr_compliance_rec7,
                        estimate = .pred_class)
  )
}

conf_matrices_b <- list(
  make_conf_mat_b(fit_lr_b,  "Logistic Regression"),
  make_conf_mat_b(fit_rf_b,  "Random Forest"),
  make_conf_mat_b(fit_xgb_b, "XGBoost")
)
if (catboost_available)
  conf_matrices_b <- c(conf_matrices_b,
                       list(make_conf_mat_b(fit_catboost_b, "CatBoost")))

cat("\n--- CONFUSION MATRICES (Test Set) ---\n")
walk(conf_matrices_b, function(cm) {
  cat("\n", cm$model, "\n", sep = "")
  print(cm$conf_mat)
})


# ============================================================
# 7. SAVE MODEL OBJECTS AND EXPORT METRICS
# ============================================================

saveRDS(bundle(fit_lr_b),  "outputs/models_binary/fit_lr_b.rds")
saveRDS(bundle(fit_rf_b),  "outputs/models_binary/fit_rf_b.rds")
saveRDS(bundle(fit_xgb_b), "outputs/models_binary/fit_xgb_b.rds")
if (catboost_available)
  saveRDS(bundle(fit_catboost_b), "outputs/models_binary/fit_catboost_b.rds")

write_csv(cv_metrics_b,    "outputs/metrics_binary/cv_metrics_binary.csv")
write_csv(test_metrics_b,  "outputs/metrics_binary/test_metrics_binary.csv")
write_csv(comparison_b,    "outputs/metrics_binary/comparison_binary.csv")
saveRDS(conf_matrices_b,   "outputs/metrics_binary/conf_matrices_binary.rds")

cat("\n--- OUTPUTS SAVED (binary experiment) ---\n")
cat("  outputs/models_binary/\n")
cat("  outputs/metrics_binary/\n")
cat("\nBinary experiment complete.\n")
