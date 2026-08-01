# ============================================================
# PAPER N°1 — Calibration and Bootstrap CI
# ============================================================
# Two post-modeling analyses for the manuscript:
#
# A. CALIBRATION
#    - Calibration plots by class (observed vs predicted probability)
#    - Reliability curves (isotonic and Platt methods)
#    - Multiclass Brier score (weighted average across classes)
#    - Brier score by class
#
# B. BOOTSTRAP (95% CI for test set metrics)
#    - Method: percentile cluster bootstrap, B = 2,000 replicates
#    - Metrics: Hand-Till ROC-AUC, Macro-F1, Balanced Accuracy,
#      multinomial log loss, multiclass + per-class Brier score,
#      per-class sensitivity, precision and F1
#    - Output: table with point estimate + 95% CI for every metric
#      reported in the manuscript (Table 2, Table S4, Table S5)
#
# Input   : outputs/tuning/fit_final_xgb.rds
#           outputs/test_data.rds
#
# Outputs : outputs/calibration/
#           outputs/bootstrap/
#
# Author  : Jose Ruiz-Tagle Maturana
# Date    : 2026-07-04
# ============================================================
# ============================================================
# 1. PAQUETES
# ============================================================

pacman::p_load(
  tidyverse, tidymodels, bundle,
  probably,    # calibration plots + isotonic/Platt
  patchwork,
  xgboost
)

dir.create("outputs/calibration", showWarnings = FALSE, recursive = TRUE)
dir.create("outputs/bootstrap",   showWarnings = FALSE, recursive = TRUE)


# ============================================================
# 2. CARGAR MODELO Y DATOS
# ============================================================

fit_final <- readRDS("outputs/tuning/fit_final_xgb.rds") |> unbundle()
test_data <- readRDS("outputs/test_data.rds")

# Predicciones en test set
preds_prob <- predict(fit_final, test_data, type = "prob")
preds_class <- predict(fit_final, test_data)

results_full <- test_data |>
  select(hash_key, tr_compliance_rec7) |>
  bind_cols(preds_prob, preds_class)

cat("Test set:", nrow(results_full), "episodios\n")
cat("Clases  :", paste(levels(results_full$tr_compliance_rec7),
                       collapse = " | "), "\n")


# ============================================================
# A. CALIBRATION
# ============================================================

# ---- A1. Brier score ----
# Multiclass Brier score = average of per-class Brier scores
# BS_k = mean((I(y = k) - p_k)^2)   for each class k
# BS_multiclass = (1/K) * sum(BS_k)

outcome_levels <- levels(test_data$tr_compliance_rec7)

brier_by_class <- map_dfr(outcome_levels, function(cls) {
  p_col <- paste0(".pred_", cls)
  y_bin <- as.numeric(results_full$tr_compliance_rec7 == cls)
  p_hat <- results_full[[p_col]]
  bs    <- mean((y_bin - p_hat)^2)
  tibble(class = cls, brier_score = bs)
})

brier_multiclass <- mean(brier_by_class$brier_score)

cat("\n--- BRIER SCORE ---\n")
cat(sprintf("Multiclass Brier score (average): %.4f\n", brier_multiclass))
cat("(0 = perfect, 1 = worst possible, ~0.33 = null model for 3 classes)\n")
print(brier_by_class)


# ---- A2. Calibration plots (probably::cal_plot_windowed) ----

# probably works with results in long format by class;
# we generate one plot per class and combine with patchwork.

class_labels_cal <- c(
  "completion"    = "Completion",
  "early dropout" = "Early Dropout",
  "late dropout"  = "Late Dropout"
)

make_cal_plot <- function(cls) {
  p_col  <- paste0(".pred_", cls)
  df_cls <- results_full |>
    rename(truth_bin = tr_compliance_rec7,
           pred_prob = !!sym(p_col)) |>
    mutate(truth_bin = factor(
      if_else(as.character(truth_bin) == cls, cls, "other"),
      levels = c(cls, "other")
    ))

  cal_plot_windowed(
    df_cls,
    truth       = truth_bin,
    estimate    = pred_prob,
    event_level = "first",
    step_size   = 0.05,
    window_size = 0.1
  ) +
    labs(
      title = class_labels_cal[cls],
      x     = "Mean Predicted Probability",
      y     = "Fraction of Positives"
    ) +
    theme_bw(base_size = 11) +
    theme(
      plot.title       = element_text(face = "bold", size = 11,
                                      hjust = 0.5, margin = margin(b = 6)),
      axis.title       = element_text(size = 9),
      axis.text        = element_text(size = 8),
      panel.grid.minor = element_blank(),
      plot.margin      = margin(8, 10, 8, 10)
    )
}

cal_plots <- map(outcome_levels, make_cal_plot)
cal_combined <- wrap_plots(cal_plots, ncol = 3) &
  theme(plot.background = element_rect(fill = "white", color = NA))


print(cal_combined)
ggsave("outputs/calibration/calibration_plots.png",
       cal_combined, width = 15, height = 5, dpi = 300)


# ---- A3. Isotonic calibration via probably (cal_estimate_isotonic) ----
# Assesses how far the model is from perfect calibration.
# probably::cal_apply() can correct probabilities if desired.

# Calibration object fitted on the test set for DIAGNOSTIC PURPOSES ONLY.
# It must not be applied as a clinical recalibration model. Any deployable
# correction requires a separate calibration/validation cohort.
cat("\n--- ISOTONIC CALIBRATION (diagnostic) ---\n")
cal_object <- cal_estimate_isotonic_boot(
  results_full,
  truth    = tr_compliance_rec7,
  estimate = starts_with(".pred_"),
  times    = 200
)
cat("Objeto de calibración creado.\n")
print(cal_object)


# ============================================================
# B. BOOTSTRAP — 95% CI for test set metrics
# ============================================================
# Method: nonparametric cluster bootstrap (percentile), B = 2,000.
# Patients (hash_key) are resampled with replacement; all their
# episodes are included, preserving within-patient correlation.

cat("\n--- BOOTSTRAP 95% CI (B = 2,000) ---\n")
B <- 2000

# Explicit probability column names to avoid starts_with() capturing .pred_class
prob_cols <- paste0(".pred_", levels(results_full$tr_compliance_rec7))

# Short, regex-safe tags for building per-class metric names (avoids the
# literal spaces in "early dropout" / "late dropout" as column names).
class_tag     <- make.names(outcome_levels)
class_of_tag  <- setNames(outcome_levels, class_tag)   # tag -> readable class

metric_names_boot <- c(
  "f1", "bal_acc", "auc", "log_loss", "brier_multiclass",
  paste0("brier_", class_tag),
  paste0("sens_",  class_tag),
  paste0("prec_",  class_tag),
  paste0("f1cls_", class_tag)
)

# Cluster bootstrap: resample patients (hash_key) with replacement and take
# all their episodes. Preserves within-patient correlation, unlike a
# row-level bootstrap that would treat correlated episodes as independent.
# Computes every metric reported for the final model in one pass so all
# replicates share the same resampled patients (internally consistent CIs).
compute_metrics_boot <- function(d) {
  tryCatch({
    f1  <- f_meas(d, truth = tr_compliance_rec7,
                  estimate = .pred_class, estimator = "macro")$.estimate
    bac <- bal_accuracy(d, truth = tr_compliance_rec7,
                        estimate = .pred_class, estimator = "macro")$.estimate
    auc <- roc_auc(d, truth = tr_compliance_rec7,
                   all_of(prob_cols),
                   estimator = "hand_till")$.estimate
    ll  <- mn_log_loss(d, truth = tr_compliance_rec7,
                       all_of(prob_cols))$.estimate

    # Brier score (one-vs-rest), per class and multiclass average
    brier_cls <- vapply(outcome_levels, function(cls) {
      p_col <- paste0(".pred_", cls)
      y_bin <- as.numeric(d$tr_compliance_rec7 == cls)
      mean((y_bin - d[[p_col]])^2)
    }, numeric(1))
    names(brier_cls) <- paste0("brier_", class_tag)
    brier_avg <- mean(brier_cls)

    # Per-class sensitivity, precision and F1 from the 3x3 confusion matrix
    cm <- table(
      factor(d$tr_compliance_rec7, levels = outcome_levels),
      factor(d$.pred_class,        levels = outcome_levels)
    )
    sens_cls   <- diag(cm) / rowSums(cm)
    prec_cls   <- diag(cm) / colSums(cm)
    f1cls_cls  <- 2 * sens_cls * prec_cls / (sens_cls + prec_cls)
    names(sens_cls)  <- paste0("sens_",  class_tag)
    names(prec_cls)  <- paste0("prec_",  class_tag)
    names(f1cls_cls) <- paste0("f1cls_", class_tag)

    c(f1 = f1, bal_acc = bac, auc = auc, log_loss = ll,
      brier_multiclass = brier_avg, brier_cls, sens_cls, prec_cls, f1cls_cls)
  }, error = function(e) {
    setNames(rep(NA_real_, length(metric_names_boot)), metric_names_boot)
  })
}

patients   <- unique(results_full$hash_key)
n_patients <- length(patients)
cat(sprintf("Unique patients in test set: %d\n", n_patients))

set.seed(6214)
boot_dist <- map(seq_len(B), function(b) {
  sampled_keys <- sample(patients, n_patients, replace = TRUE)
  d <- tibble(hash_key = sampled_keys) |>
    left_join(results_full, by = "hash_key", relationship = "many-to-many")
  compute_metrics_boot(d)
})

boot_df <- boot_dist |>
  map_dfr(as.list) |>
  drop_na()

cat(sprintf("Valid replicates: %d / %d\n", nrow(boot_df), B))

# Point estimates (on full test set)
point_estimates <- compute_metrics_boot(results_full)

# IC 95% por percentil
# `metric` keeps the raw computation key (joined downstream by 09_figures.R);
# `metric_label` / `class` provide the human-readable breakdown used to
# populate the manuscript tables (Table 2, Table S4, Table S5).
metric_labels_boot <- c(
  f1               = "Macro-F1",
  bal_acc          = "Balanced Accuracy",
  auc              = "ROC-AUC (Hand-Till)",
  log_loss         = "Multinomial Log Loss",
  brier_multiclass = "Multiclass Brier Score"
)

boot_ci <- boot_df |>
  summarise(across(everything(), list(
    mean   = mean,
    lo_95  = ~ quantile(.x, 0.025),
    hi_95  = ~ quantile(.x, 0.975),
    sd     = sd
  ))) |>
  pivot_longer(everything(),
               names_to  = c("metric", ".value"),
               names_pattern = "(.+)_(mean|lo_95|hi_95|sd)") |>
  mutate(
    point_estimate = point_estimates[metric],
    ic_95          = sprintf("[%.4f, %.4f]", lo_95, hi_95),
    class          = case_when(
      str_starts(metric, "brier_") ~ class_of_tag[str_remove(metric, "^brier_")],
      str_starts(metric, "sens_")  ~ class_of_tag[str_remove(metric, "^sens_")],
      str_starts(metric, "prec_")  ~ class_of_tag[str_remove(metric, "^prec_")],
      str_starts(metric, "f1cls_") ~ class_of_tag[str_remove(metric, "^f1cls_")],
      TRUE ~ NA_character_
    ),
    metric_label = case_when(
      metric %in% names(metric_labels_boot) ~ metric_labels_boot[metric],
      str_starts(metric, "brier_")  ~ paste0("Brier score: ", class),
      str_starts(metric, "sens_")   ~ paste0("Sensitivity: ", class),
      str_starts(metric, "prec_")   ~ paste0("Precision: ", class),
      str_starts(metric, "f1cls_")  ~ paste0("F1: ", class),
      TRUE ~ metric
    )
  ) |>
  select(metric, metric_label, class, point_estimate, mean, sd, lo_95, hi_95, ic_95) |>
  arrange(match(metric, metric_names_boot))

cat("\n--- BOOTSTRAP RESULTS (all metrics) ---\n")
print(boot_ci, n = Inf)


# ---- Bootstrap distribution histograms (headline metrics) ----

headline_metrics <- c("f1", "bal_acc", "auc", "log_loss", "brier_multiclass")

hist_plots <- boot_df |>
  select(all_of(headline_metrics)) |>
  pivot_longer(everything(), names_to = "metric", values_to = "value") |>
  left_join(
    boot_ci |>
      filter(metric %in% headline_metrics) |>
      select(metric, metric_label, lo_95, hi_95, point_estimate),
    by = "metric"
  ) |>
  mutate(metric_label = factor(metric_label,
                               levels = unname(metric_labels_boot[headline_metrics]))) |>
  ggplot(aes(x = value)) +
  geom_histogram(bins = 60, fill = "steelblue", alpha = 0.75) +
  geom_vline(aes(xintercept = point_estimate), color = "black",
             linewidth = 0.8) +
  geom_vline(aes(xintercept = lo_95), color = "#D55E00",
             linetype = "dashed", linewidth = 0.7) +
  geom_vline(aes(xintercept = hi_95), color = "#D55E00",
             linetype = "dashed", linewidth = 0.7) +
  facet_wrap(~metric_label, scales = "free_x") +
  labs(
    title    = "Bootstrap distribution of test set metrics",
    subtitle = "Black line = point estimate | Orange dashed lines = 95% CI (percentile)",
    x        = "Metric value",
    y        = "Frequency (B = 2,000)"
  ) +
  theme_bw(base_size = 11) +
  theme(
    plot.title    = element_text(face = "bold", size = 12),
    strip.text    = element_text(face = "bold")
  )

print(hist_plots)
ggsave("outputs/bootstrap/bootstrap_distributions.png",
       hist_plots, width = 14, height = 8, dpi = 300)


# ============================================================
# 3. SAVE RESULTS
# ============================================================

# ---- Enrich point-estimate tables with bootstrap CI ----

# Brier score by class (Table S5), with 95% CI added
brier_by_class_ci <- brier_by_class |>
  left_join(
    boot_ci |>
      filter(str_starts(metric, "brier_"), !is.na(class)) |>
      select(class, lo_95, hi_95, ic_95),
    by = "class"
  )

write_csv(brier_by_class_ci, "outputs/calibration/brier_by_class.csv")
write_csv(
  boot_ci |> filter(metric == "brier_multiclass") |>
    transmute(brier_multiclass = point_estimate, lo_95, hi_95, ic_95),
  "outputs/calibration/brier_multiclass.csv"
)
saveRDS(
  cal_object,
  "outputs/calibration/calibration_diagnostic_isotonic_test_only.rds"
)

# Headline metrics for Table 2 (AUC, macro-F1, balanced accuracy, log loss,
# multiclass Brier score) — now all with 95% bootstrap CI.
summary_metrics_ci <- boot_ci |>
  filter(metric %in% headline_metrics) |>
  select(metric, metric_label, point_estimate, lo_95, hi_95, ic_95)

write_csv(summary_metrics_ci, "outputs/bootstrap/summary_metrics_ci.csv")

# Per-class sensitivity, precision and F1 with 95% CI (Table S4)
class_metrics_ci <- boot_ci |>
  filter(!is.na(class), !str_starts(metric, "brier_")) |>
  select(class, metric, metric_label, point_estimate, lo_95, hi_95, ic_95)

write_csv(class_metrics_ci, "outputs/bootstrap/class_metrics_ci.csv")

# Merge the confusion-matrix-derived class table from 06_tuning.R (support,
# true positives) with the bootstrap CI for sensitivity/precision/F1, when
# available (06_tuning.R runs earlier in the pipeline).
class_metrics_final_path <- "outputs/tuning/test_metrics_by_class_final.csv"
if (file.exists(class_metrics_final_path)) {
  class_metrics_with_ci <- read_csv(
    class_metrics_final_path, show_col_types = FALSE
  ) |>
    left_join(
      class_metrics_ci |>
        filter(str_starts(metric, "sens_")) |>
        select(class, sensitivity_lo_95 = lo_95, sensitivity_hi_95 = hi_95,
               sensitivity_ic_95 = ic_95),
      by = "class"
    ) |>
    left_join(
      class_metrics_ci |>
        filter(str_starts(metric, "prec_")) |>
        select(class, precision_lo_95 = lo_95, precision_hi_95 = hi_95,
               precision_ic_95 = ic_95),
      by = "class"
    ) |>
    left_join(
      class_metrics_ci |>
        filter(str_starts(metric, "f1cls_")) |>
        select(class, f1_lo_95 = lo_95, f1_hi_95 = hi_95, f1_ic_95 = ic_95),
      by = "class"
    )

  write_csv(
    class_metrics_with_ci,
    "outputs/bootstrap/class_metrics_with_ci.csv"
  )
} else {
  message(
    "outputs/tuning/test_metrics_by_class_final.csv not found — ",
    "skipping merged class-metrics-with-CI table. Class-level CIs are ",
    "still available in outputs/bootstrap/class_metrics_ci.csv."
  )
}

write_csv(boot_ci,   "outputs/bootstrap/bootstrap_ci_95.csv")
write_csv(boot_df,   "outputs/bootstrap/bootstrap_raw_dist.csv")

cat("\n--- BOOTSTRAP CI OUTPUTS SAVED ---\n")
cat("  outputs/bootstrap/bootstrap_ci_95.csv        (all metrics)\n")
cat("  outputs/bootstrap/summary_metrics_ci.csv     (Table 2)\n")
cat("  outputs/bootstrap/class_metrics_ci.csv       (Table S4, sens/prec/F1)\n")
cat("  outputs/bootstrap/class_metrics_with_ci.csv  (Table S4, merged with support/TP)\n")
cat("  outputs/calibration/brier_by_class.csv       (Table S5, with CI)\n")
