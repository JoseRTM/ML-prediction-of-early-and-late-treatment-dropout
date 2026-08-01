# ============================================================
# PAPER N°1 — Incremental Variable Block Analysis
# ============================================================
# Purpose  : Quantify the marginal contribution of each
#            variable domain to predictive performance by
#            training XGBoost on four cumulative variable sets.
#
#   Block A — Demographic only              (12 predictors)
#   Block B — A + Clinical                  (24 predictors)
#   Block C — B + Treatment                 (27 predictors)
#   Block D — C + Longitudinal / history    (32 predictors)
#
# Model    : XGBoost (best benchmark model; fixed hyperparameters)
#            Same spec as 02_model_development.R.
#            One algorithm eliminates model-selection confound:
#            any performance difference is due to variables, not
#            the algorithm.
#
# Outcome  : tr_compliance_rec7 (3 classes)
#            completion | early dropout | late dropout
#
# Metrics  : Hand-Till ROC-AUC, Macro-F1 (primary comparisons)
#            Balanced accuracy, Log loss (secondary)
#
# Input    : outputs/train_data.rds
#            outputs/test_data.rds
#
# Outputs  : outputs/blocks/  → fitted models, metrics, plot
#
# Author   : Jose Ruiz-Tagle Maturana
# Date     : 2026-07-01
# ============================================================


# ============================================================
# 1. LOAD PACKAGES AND DATA
# ============================================================

pacman::p_load(
  tidyverse, tidymodels, bundle, xgboost, ggplot2
)

dir.create("outputs/blocks", showWarnings = FALSE, recursive = TRUE)

train_data <- readRDS("outputs/train_data.rds")
test_data  <- readRDS("outputs/test_data.rds")
cat("Training:", nrow(train_data), "obs |",
    n_distinct(train_data$hash_key), "patients\n")
cat("Test    :", nrow(test_data),  "obs |",
    n_distinct(test_data$hash_key),  "patients\n")


# ============================================================
# 2. DEFINE VARIABLE BLOCKS (CUMULATIVE)
# ============================================================
# Each block is a superset of the previous one.
# hash_key and tr_compliance_rec7 are added automatically.
#
# Variables excluidas del dataset final:
#   yr_block              → redundante con adm_age_rec3 + admission_year
#   days_since_prev_episode → reemplazada por days_since_prev_episode_log
#   TABLE                 → renombrada a admission_year en preprocessing

vars_A <- c(
  # Sociodemographic
  "adm_age_rec3", "sex_rec", "nationality_rec",
  "ed_attainment_corr", "marital_status", "numero_de_hijos",
  "occupation_condition_corr24", "housing_type_rec",
  "living_arrangement_rec", "tenure_status_household",
  # Area-level contextual
  "porc_pobr", "km2_log"
)

vars_B <- c(vars_A,
  # Substance use profile
  "primary_sub", "first_sub_used", "prim_sub_freq", "prim_sub_route",
  "polysubstance_strict", "sub_dep_icd10_status",
  "age_subs_onset_rec2", "age_primary_onset_rec2",
  # Clinical / admission
  "adm_motive", "biopsych_comp", "clasificacion",
  "usuario_tribunal_trat_droga"
)

vars_C <- c(vars_B,
  # Treatment characteristics
  "plan_type_corr", "pub_center",
  "admission_year"   # año de admisión (época de tratamiento); ex-TABLE
)

vars_D <- c(vars_C,
  # Treatment history / longitudinal
  "n_prev_episodes_rec", "num_trat_ant", "succ_prev_trt",
  "prev_plan_type", "days_since_prev_episode_log"
)

blocks <- list(
  A = vars_A,
  B = vars_B,
  C = vars_C,
  D = vars_D
)

block_labels <- c(
  A = "A: Demographic",
  B = "B: + Clinical",
  C = "C: + Treatment",
  D = "D: + Longitudinal"
)

cat("\nVariable counts per block:\n")
walk2(names(blocks), blocks, ~cat(" Block", .x, ":", length(.y), "predictors\n"))


# ============================================================
# 3. RECIPE BUILDER
# ============================================================
# Constructs a recipe restricted to a given variable subset.
# Preprocessing steps mirror 06_tuning.R (updated recipe):
#   admission_year → numeric (integer year; Unknown → NA → imputed)
#   impute median → dummy → remove zero-variance.

build_recipe <- function(block_vars, data) {
  cols_to_keep <- c("tr_compliance_rec7", "hash_key", block_vars)
  data_block   <- data[, intersect(names(data), cols_to_keep)]

  has_year     <- "admission_year"               %in% block_vars
  has_days_log <- "days_since_prev_episode_log"  %in% block_vars

  r <- recipe(tr_compliance_rec7 ~ ., data = data_block) |>
    update_role(hash_key, new_role = "id")

  # admission_year as continuous: factor → integer; "Unknown" → NA → imputed
  if (has_year) {
    r <- r |>
      step_mutate(admission_year_num = as.integer(as.character(admission_year))) |>
      step_rm(admission_year)
  }

  if (has_days_log) {
    r <- r |> step_impute_median(all_numeric_predictors(),
                                 -days_since_prev_episode_log)
  } else {
    r <- r |> step_impute_median(all_numeric_predictors())
  }

  r |>
    step_dummy(all_nominal_predictors()) |>
    step_zv(all_predictors())
}


# ============================================================
# 4. MODEL SPEC AND CV SETUP
# ============================================================
# Identical to 02_model_development.R — no changes.

spec_xgb <- boost_tree(
  trees       = 300,
  learn_rate  = 0.05,
  tree_depth  = 6,
  min_n       = 10,
  sample_size = 0.8
) |>
  set_engine("xgboost",
             colsample_bytree = 0.8,
             counts           = FALSE,
             eval_metric      = "mlogloss",
             seed             = 5174) |>
  set_mode("classification")

set.seed(7342)
cv_folds <- group_vfold_cv(train_data, group = hash_key, v = 5)

multiclass_metrics <- metric_set(roc_auc, f_meas, bal_accuracy, mn_log_loss)
ctrl_rs <- control_resamples(save_pred = TRUE, verbose = FALSE)


# ============================================================
# 5. FIT ALL FOUR BLOCKS
# ============================================================


fit_block <- function(block_vars, block_name) {   # imap: f(value, name)
  cat("\n[Block", block_name, "] Fitting —",
      length(block_vars), "predictors...\n")

  rec <- build_recipe(block_vars, train_data)
  wf  <- workflow() |> add_recipe(rec) |> add_model(spec_xgb)

  rs  <- fit_resamples(wf, cv_folds,
                       metrics = multiclass_metrics,
                       control = ctrl_rs)

  fit <- fit(wf, train_data)

  list(
    block    = block_name,
    n_vars   = length(block_vars),
    workflow = wf,
    rs       = rs,
    fit      = fit
  )
}

block_results <- imap(blocks, fit_block)


# ============================================================
# 6. EVALUATE ON TEST SET
# ============================================================

evaluate_block <- function(result) {
  fitted_wf  <- result$fit
  block_name <- result$block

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
    mutate(block = block_name, n_vars = result$n_vars, .before = 1)
}

test_metrics_blocks <- map_dfr(block_results, evaluate_block)

# CV metrics
cv_metrics_blocks <- map_dfr(block_results, function(r) {
  collect_metrics(r$rs) |>
    mutate(block = r$block, n_vars = r$n_vars)
}) |>
  select(block, n_vars, .metric, mean, std_err)


# ============================================================
# 6b. BOOTSTRAP 95% CI FOR TEST-SET METRICS AND INCREMENTAL GAINS
# ============================================================
# Method: patient-level cluster bootstrap (percentile), B = 2,000, matching
# 08_calibration_bootstrap.R. The same B resampled patient sets are reused
# across all four blocks, which additionally allows a valid PAIRED
# bootstrap CI for the consecutive-block gains (B-A, C-B, D-C): the same
# resample is applied to both blocks within each replicate, so the delta's
# sampling variability is assessed on a common test-set resample rather
# than by naively differencing two independent CIs.

cat("\n--- BOOTSTRAP 95% CI FOR TEST-SET METRICS (B = 2,000) ---\n")
B_BOOT <- 2000

prob_cols_boot <- paste0(".pred_", levels(test_data$tr_compliance_rec7))

get_block_predictions <- function(result) {
  fitted_wf   <- result$fit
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

patients_boot   <- unique(test_data$hash_key)
n_patients_boot <- length(patients_boot)

set.seed(4471)
boot_patient_sets <- map(
  seq_len(B_BOOT),
  ~ sample(patients_boot, n_patients_boot, replace = TRUE)
)

block_predictions <- map(block_results, get_block_predictions)

bootstrap_block_ci <- function(preds, block_name) {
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
      block         = block_name,
      test_estimate = point_est[.metric],
      ic_95         = sprintf("[%.4f, %.4f]", lo_95, hi_95)
    ) |>
    select(block, .metric, test_estimate, lo_95, hi_95, ic_95)
}

test_metrics_blocks_ci <- imap_dfr(
  block_predictions,
  ~ bootstrap_block_ci(.x, .y)
)

cat("\n--- TEST-SET METRICS BY BLOCK WITH 95% BOOTSTRAP CI ---\n")
test_metrics_blocks_ci |>
  filter(.metric %in% c("roc_auc", "f_meas")) |>
  print(n = Inf)

# Paired bootstrap CI for consecutive incremental gains: the same resampled
# patients are applied to both blocks within each replicate.
bootstrap_gain_ci <- function(preds_prev, preds_next, gain_label) {
  boot_deltas <- map_dfr(boot_patient_sets, function(keys) {
    keys_tbl <- tibble(hash_key = keys)
    d_prev <- keys_tbl |> left_join(preds_prev, by = "hash_key",
                                    relationship = "many-to-many")
    d_next <- keys_tbl |> left_join(preds_next, by = "hash_key",
                                    relationship = "many-to-many")
    compute_boot_metrics(d_next) - compute_boot_metrics(d_prev)
  }) |>
    drop_na()

  point_delta <- compute_boot_metrics(preds_next) -
    compute_boot_metrics(preds_prev)

  boot_deltas |>
    summarise(across(everything(), list(
      lo_95 = ~ quantile(.x, 0.025),
      hi_95 = ~ quantile(.x, 0.975)
    ))) |>
    pivot_longer(everything(),
                 names_to = c(".metric", ".value"),
                 names_pattern = "(.+)_(lo_95|hi_95)") |>
    mutate(
      gain     = gain_label,
      estimate = point_delta[.metric],
      ic_95    = sprintf("[%.4f, %.4f]", lo_95, hi_95)
    ) |>
    select(gain, .metric, estimate, lo_95, hi_95, ic_95)
}

incremental_gain_ci <- bind_rows(
  bootstrap_gain_ci(block_predictions$A, block_predictions$B, "B minus A"),
  bootstrap_gain_ci(block_predictions$B, block_predictions$C, "C minus B"),
  bootstrap_gain_ci(block_predictions$C, block_predictions$D, "D minus C")
)

cat("\n--- INCREMENTAL GAIN WITH 95% PAIRED BOOTSTRAP CI ---\n")
cat("(A CI excluding zero indicates the added domain contributes\n")
cat(" discrimination beyond resampling noise, at the 5% level.)\n")
incremental_gain_ci |>
  filter(.metric %in% c("roc_auc", "f_meas")) |>
  print(n = Inf)


# ============================================================
# 7. PRINT RESULTS
# ============================================================

cat("\n--- CV METRICS BY BLOCK (5-fold) ---\n")
cv_metrics_blocks |>
  filter(.metric %in% c("roc_auc", "f_meas")) |>
  mutate(label = block_labels[block]) |>
  arrange(.metric, block) |>
  select(label, n_vars, .metric, mean, std_err) |>
  print(n = Inf)

cat("\n--- TEST SET METRICS BY BLOCK ---\n")
test_metrics_blocks |>
  filter(.metric %in% c("roc_auc", "f_meas")) |>
  mutate(label = block_labels[block]) |>
  arrange(.metric, block) |>           # arrange BEFORE select
  select(label, n_vars, .metric, .estimate) |>
  print(n = Inf)

# Incremental gain in ROC-AUC and F1 (test set)
# NA for Block A is expected: no predecessor block to compare against.
cat("\n--- INCREMENTAL GAIN (Test Set) ---\n")
cat("(NA for Block A is expected: no predecessor block)\n")
test_metrics_blocks |>
  filter(.metric %in% c("roc_auc", "f_meas")) |>
  arrange(.metric, block) |>
  group_by(.metric) |>
  mutate(gain = round(.estimate - lag(.estimate), 4)) |>
  ungroup() |>
  mutate(label = block_labels[block]) |>
  select(label, .metric, .estimate, gain) |>
  print(n = Inf)


# ============================================================
# 8. VISUALIZE INCREMENTAL PERFORMANCE
# ============================================================

plot_data <- test_metrics_blocks |>
  filter(.metric %in% c("roc_auc", "f_meas")) |>
  left_join(
    test_metrics_blocks_ci |> select(block, .metric, lo_95, hi_95),
    by = c("block", ".metric")
  ) |>
  mutate(
    label  = factor(block_labels[block], levels = block_labels),
    metric_label = case_when(
      .metric == "roc_auc" ~ "Hand-Till ROC-AUC",
      .metric == "f_meas"  ~ "Macro F1"
    )
  )

ggplot(plot_data, aes(x = label, y = .estimate, group = metric_label)) +
  geom_errorbar(aes(ymin = lo_95, ymax = hi_95), width = 0.12, alpha = 0.6) +
  geom_line(linewidth = 0.8) +
  geom_point(size = 3) +
  geom_label(
    aes(label = round(.estimate, 3)),
    vjust = -0.4, size = 3.2,
    fill = "white", label.size = 0, label.padding = unit(0.12, "lines")
  ) +
  facet_wrap(~metric_label, scales = "free_y") +
  scale_x_discrete(labels = function(x) str_wrap(x, width = 12)) +
  scale_y_continuous(expand = expansion(mult = c(0.05, 0.18))) +
  labs(x = NULL, y = "Metric value") +
  theme_bw(base_size = 12) +
  theme(
    strip.background = element_blank(),
    strip.text       = element_text(face = "bold")
  )

ggsave("outputs/blocks/incremental_performance.png",
       width = 9, height = 4.5, dpi = 300)


# ============================================================
# 9. SAVE OUTPUTS
# ============================================================

# Save fitted models (bundled for safe serialization)
iwalk(block_results, function(r, nm) {
  saveRDS(bundle(r$fit),
          paste0("outputs/blocks/fit_block_", nm, ".rds"))
})

write_csv(cv_metrics_blocks,   "outputs/blocks/cv_metrics_blocks.csv")
write_csv(test_metrics_blocks, "outputs/blocks/test_metrics_blocks.csv")
write_csv(test_metrics_blocks_ci, "outputs/blocks/test_metrics_blocks_ci.csv")
write_csv(incremental_gain_ci,    "outputs/blocks/incremental_gain_ci.csv")


