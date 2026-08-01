# ============================================================
# PAPER N°1 — Sensitivity Analysis: plan_type_corr
# ============================================================
# Research question: does plan_type_corr absorb signal from other variables?
#
# Design:
#   Model WITH  → XGBoost with plan_type_corr (3 categories: PR / PAB / PAI)
#   Model WITHOUT → XGBoost excluding plan_type_corr
#
# If removing plan_type_corr causes:
#   · succ_prev_trt or n_prev_episodes_rec to rise in SHAP ranking
#     → those variables were partially eclipsed by plan_type_corr
#   · AUC to drop > 0.03 points
#     → treatment modality is a strong determinant of dropout risk
#
# Metrics   : Hand-Till ROC-AUC, Macro-F1, Balanced accuracy, Log loss
# SHAP      : TreeSHAP via {shapviz}, n = 3,000 training episodes
#
# Inputs    : outputs/train_data.rds
#             outputs/test_data.rds
#
# Outputs   : outputs/sensitivity/  → metrics, SHAP rankings, plots
#
# Author    : Jose Ruiz-Tagle Maturana
# Date      : 2026-07-04
# ============================================================


# ============================================================
# 1. PACKAGES AND DIRECTORIES
# ============================================================

pacman::p_load(
  tidyverse, tidymodels, bundle,
  xgboost, shapviz, patchwork
)

dir.create("outputs/sensitivity", showWarnings = FALSE, recursive = TRUE)


# ============================================================
# 2. LOAD DATA
# ============================================================
# From 01_preprocessing_pipeline.R (final version), the dataset already includes:
#   - plan_type_corr recoded to 3 categories (PR / PAB / PAI)
#   - prev_plan_type recoded to 3 categories + First episode
#   - days_since_prev_episode_log (log1p; NA for first episodes)
#   - admission_year (formerly TABLE)
#   - yr_block excluded

train_data <- readRDS("outputs/train_data.rds")
test_data  <- readRDS("outputs/test_data.rds")

cat("Training:", nrow(train_data), "obs |", n_distinct(train_data$hash_key), "patients\n")
cat("Test    :", nrow(test_data),  "obs |", n_distinct(test_data$hash_key),  "patients\n")

cat("\nplan_type_corr distribution (3 categories) in train:\n")
print(table(train_data$plan_type_corr))

cat("\nprev_plan_type distribution (4 levels) in train:\n")
print(table(train_data$prev_plan_type))

cat("\ndays_since_prev_episode_log — summary (train):\n")
summary(train_data$days_since_prev_episode_log)


# ============================================================
# 3. XGBOOST SPECIFICATION (identical to benchmark)
# ============================================================

spec_xgb <- boost_tree(
  trees       = 300,
  learn_rate  = 0.05,
  tree_depth  = 6,
  min_n       = 10,
  sample_size = 0.8
) |>
  set_engine(
    "xgboost",
    colsample_bytree = 0.8,
    counts           = FALSE,
    eval_metric      = "mlogloss",
    seed             = 5174
  ) |>
  set_mode("classification")


# ============================================================
# 4. BASE RECIPE
# ============================================================

make_recipe <- function(data, exclude_plan_type = FALSE) {
  r <- recipe(tr_compliance_rec7 ~ ., data = data) |>
    update_role(hash_key, new_role = "id") |>
    # days_since_prev_episode_log: NA = first episode → do not impute
    step_impute_median(all_numeric_predictors(), -days_since_prev_episode_log)

  if (exclude_plan_type) {
    r <- r |> step_rm(plan_type_corr)
  }

  r |>
    step_dummy(all_nominal_predictors()) |>
    step_zv(all_predictors())
}

recipe_con <- make_recipe(train_data, exclude_plan_type = FALSE)
recipe_sin <- make_recipe(train_data, exclude_plan_type = TRUE)

# Verify predictor dimensions
cat("\nPredictors — model WITH plan_type_corr:",
    prep(recipe_con, train_data) |> juice() |> ncol() - 1, "\n")
cat("Predictors — model WITHOUT plan_type_corr:",
    prep(recipe_sin, train_data) |> juice() |> ncol() - 1, "\n")


# ============================================================
# 5. WORKFLOWS AND 5-FOLD CV
# ============================================================

wf_con <- workflow() |> add_recipe(recipe_con) |> add_model(spec_xgb)
wf_sin <- workflow() |> add_recipe(recipe_sin) |> add_model(spec_xgb)

set.seed(7342)
cv_folds <- group_vfold_cv(train_data, group = hash_key, v = 5)

multiclass_metrics <- metric_set(roc_auc, f_meas, bal_accuracy, mn_log_loss)
ctrl_rs <- control_resamples(save_pred = TRUE, verbose = FALSE)

cat("\n[1/2] CV — Model WITH plan_type_corr...\n")
rs_con <- fit_resamples(wf_con, cv_folds, metrics = multiclass_metrics, control = ctrl_rs)

cat("[2/2] CV — Model WITHOUT plan_type_corr...\n")
rs_sin <- fit_resamples(wf_sin, cv_folds, metrics = multiclass_metrics, control = ctrl_rs)


# ============================================================
# 6. FINAL FIT AND TEST SET EVALUATION
# ============================================================

cat("\nFitting final models on full training data...\n")
fit_con <- fit(wf_con, train_data)
fit_sin <- fit(wf_sin, train_data)

evaluate_test <- function(fitted_wf, model_name) {
  preds_class <- predict(fitted_wf, test_data)
  preds_prob  <- predict(fitted_wf, test_data, type = "prob")

  results_class <- test_data |> select(tr_compliance_rec7) |> bind_cols(preds_class)
  results_prob  <- test_data |> select(tr_compliance_rec7) |> bind_cols(preds_prob)

  bind_rows(
    f_meas(results_class,       truth = tr_compliance_rec7, estimate = .pred_class, estimator = "macro"),
    bal_accuracy(results_class, truth = tr_compliance_rec7, estimate = .pred_class, estimator = "macro"),
    roc_auc(results_prob,       truth = tr_compliance_rec7, starts_with(".pred_"), estimator = "hand_till"),
    mn_log_loss(results_prob,   truth = tr_compliance_rec7, starts_with(".pred_"))
  ) |>
    mutate(model = model_name, .before = 1)
}

test_metrics_con <- evaluate_test(fit_con, "WITH plan_type_corr")
test_metrics_sin <- evaluate_test(fit_sin, "WITHOUT plan_type_corr")

# Comparative table: CV vs test
cv_summary <- bind_rows(
  collect_metrics(rs_con) |> mutate(model = "WITH plan_type_corr"),
  collect_metrics(rs_sin) |> mutate(model = "WITHOUT plan_type_corr")
) |>
  select(model, .metric, cv_mean = mean, cv_se = std_err)

test_summary <- bind_rows(test_metrics_con, test_metrics_sin) |>
  select(model, .metric, test_estimate = .estimate)

comparison <- cv_summary |>
  left_join(test_summary, by = c("model", ".metric")) |>
  arrange(.metric, model)

cat("\n--- METRIC COMPARISON: WITH vs WITHOUT plan_type_corr ---\n")
print(comparison, n = Inf)

# AUC difference on test set
auc_con <- test_metrics_con |> filter(.metric == "roc_auc") |> pull(.estimate)
auc_sin <- test_metrics_sin |> filter(.metric == "roc_auc") |> pull(.estimate)
cat(sprintf("\nΔ AUC (WITH − WITHOUT) = %.4f\n", auc_con - auc_sin))


# ============================================================
# 7. SHAP: WITH vs WITHOUT plan_type_corr
# ============================================================

set.seed(4712)
train_sample <- train_data |> slice_sample(n = 3000)

bake_matrix <- function(fitted_wf, new_data) {
  fitted_wf |>
    extract_recipe() |>
    bake(new_data = new_data, all_predictors()) |>
    as.matrix()
}

X_con <- bake_matrix(fit_con, train_sample)
X_sin <- bake_matrix(fit_sin, train_sample)

xgb_con <- extract_fit_engine(fit_con)
xgb_sin <- extract_fit_engine(fit_sin)

shap_con <- shapviz(xgb_con, X_pred = X_con, interactions = FALSE)
shap_sin <- shapviz(xgb_sin, X_pred = X_sin, interactions = FALSE)

# Global importance: mean |SHAP| averaged across classes
mean_abs_shap <- function(mshap_obj, model_label) {
  shap_matrices <- lapply(mshap_obj, function(s) abs(get_shap_values(s)))
  mean_across   <- Reduce("+", shap_matrices) / length(shap_matrices)
  col_means     <- colMeans(mean_across)

  tibble(
    variable  = names(col_means),
    mean_shap = col_means,
    model     = model_label
  ) |>
    arrange(desc(mean_shap)) |>
    mutate(rank = row_number())
}

imp_con <- mean_abs_shap(shap_con, "WITH plan_type_corr")
imp_sin <- mean_abs_shap(shap_sin, "WITHOUT plan_type_corr")

cat("\n--- TOP 20 — Model WITH plan_type_corr ---\n")
print(head(imp_con, 20))

cat("\n--- TOP 20 — Model WITHOUT plan_type_corr ---\n")
print(head(imp_sin, 20))

# Variables of interest: do they rise in rank when plan_type_corr is removed?
vars_interes <- c("succ_prev_trt",
                  "n_prev_episodes_rec",
                  "days_since_prev_episode_log",
                  "prev_plan_type")

# Compare ranks for variables of interest
rank_comparison <- full_join(
  imp_con |> select(variable, rank_con = rank, shap_con = mean_shap),
  imp_sin |> select(variable, rank_sin = rank, shap_sin = mean_shap),
  by = "variable"
) |>
  filter(str_detect(variable, paste(
    c("succ_prev_trt", "n_prev_episodes", "days_since_prev_episode_log",
      "prev_plan_type"),
    collapse = "|"
  ))) |>
  mutate(rank_change = rank_con - rank_sin) |>   # positive = rose in rank when plan_type_corr removed
  arrange(rank_sin)

cat("\n--- RANK CHANGE (longitudinal history variables) ---\n")
cat("rank_change > 0: variable ranks higher without plan_type_corr\n")
print(rank_comparison)


# ============================================================
# 8. COMPARATIVE SHAP PLOTS
# ============================================================

# Variables to highlight in both plots
highlight_vars <- c(
  "succ_prev_trt_First.episode",
  "succ_prev_trt_Failure",
  "succ_prev_trt_Success",
  "n_prev_episodes_rec_First.episode",
  "days_since_prev_episode_log",
  "prev_plan_type_Residencial..PR.",
  "prev_plan_type_Amb..B.sico..PAB.",
  "prev_plan_type_Amb..Intensivo..PAI."
)

plot_importance <- function(imp_df, title_text) {
  top20 <- imp_df |> slice_head(n = 20)

  top20 |>
    mutate(
      variable    = fct_reorder(variable, mean_shap),
      highlighted = variable %in% highlight_vars
    ) |>
    ggplot(aes(x = mean_shap, y = variable, fill = highlighted)) +
    geom_col(show.legend = FALSE) +
    scale_fill_manual(values = c("FALSE" = "grey60", "TRUE" = "#D55E00")) +
    labs(
      title    = title_text,
      subtitle = "Mean |SHAP| averaged across 3 classes | n = 3,000",
      x        = "Mean |SHAP|",
      y        = NULL
    ) +
    theme_bw(base_size = 11) +
    theme(plot.title = element_text(face = "bold", size = 11))
}

p_con <- plot_importance(imp_con, "WITH plan_type_corr (3 categories)")
p_sin <- plot_importance(imp_sin, "WITHOUT plan_type_corr")

combined <- p_con + p_sin +
  plot_annotation(
    title    = "SHAP sensitivity: does plan_type_corr eclipse other variables?",
    subtitle = "Longitudinal history variables highlighted in orange",
    theme    = theme(
      plot.title    = element_text(face = "bold", size = 13),
      plot.subtitle = element_text(size = 10)
    )
  )

print(combined)

ggsave("outputs/sensitivity/shap_con_vs_sin_plan_type.png",
       combined, width = 14, height = 7, dpi = 300)


# ============================================================
# 9. SAVE RESULTS
# ============================================================

write_csv(comparison,      "outputs/sensitivity/metrics_comparison.csv")
write_csv(imp_con,         "outputs/sensitivity/shap_importance_con.csv")
write_csv(imp_sin,         "outputs/sensitivity/shap_importance_sin.csv")
write_csv(rank_comparison, "outputs/sensitivity/rank_change_historial.csv")

saveRDS(bundle(fit_con), "outputs/sensitivity/fit_con.rds")
saveRDS(bundle(fit_sin), "outputs/sensitivity/fit_sin.rds")

cat("\n--- OUTPUTS GUARDADOS ---\n")
cat("  outputs/sensitivity/metrics_comparison.csv\n")
cat("  outputs/sensitivity/shap_importance_con.csv\n")
cat("  outputs/sensitivity/shap_importance_sin.csv\n")
cat("  outputs/sensitivity/rank_change_historial.csv\n")
cat("  outputs/sensitivity/shap_con_vs_sin_plan_type.png\n")
cat("  outputs/sensitivity/fit_con.rds\n")
cat("  outputs/sensitivity/fit_sin.rds\n")
cat("\nSensitivity analysis complete.\n")
