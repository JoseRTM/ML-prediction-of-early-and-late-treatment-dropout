# ============================================================
# PAPER N°1 — Publication-Ready Figures
# ============================================================
# Recreates all result figures from exported CSVs/RDS files.
# No models are re-run. Figures follow a unified scientific
# aesthetic: theme_bw, no plot titles/subtitles, proper
# variable labels, colorblind-friendly palette.
#
# Inputs  : outputs/metrics/comparison_benchmark.csv
#           outputs/shap_final/importance_global.csv
#           outputs/shap_final/importance_by_class.csv
#           outputs/bootstrap/bootstrap_raw_dist.csv
#           outputs/bootstrap/bootstrap_ci_95.csv
#           outputs/calibration/brier_by_class.csv
#           outputs/test_data.rds + outputs/tuning/fit_final_xgb.rds
#
# Outputs : outputs/figures/
#
# Author  : Jose Ruiz-Tagle Maturana
# Date    : 2026-07-04
# ============================================================

pacman::p_load(
  tidyverse, patchwork, bundle, tidymodels, probably, xgboost
)

dir.create("outputs/figures", showWarnings = FALSE, recursive = TRUE)


# ============================================================
# 0. SHARED AESTHETICS
# ============================================================

# Colorblind-friendly palette (Okabe-Ito)
model_colors <- c(
  "XGBoost"             = "#0072B2",
  "Random Forest"       = "#E69F00",
  "Logistic Regression" = "#009E73",
  "CatBoost"            = "#CC79A7"
)

class_colors <- c(
  "Completion"     = "#0072B2",
  "Early dropout"  = "#E69F00",
  "Late dropout"   = "#CC79A7"
)

theme_pub <- theme_bw(base_size = 11) +
  theme(
    plot.title         = element_blank(),
    plot.subtitle      = element_blank(),
    panel.grid.minor   = element_blank(),
    panel.grid.major.y = element_line(linewidth = 0.3, color = "grey88"),
    panel.grid.major.x = element_line(linewidth = 0.3, color = "grey88"),
    strip.background   = element_rect(fill = "grey92", color = "grey70"),
    strip.text         = element_text(face = "bold", size = 10),
    legend.position    = "bottom",
    legend.title       = element_blank(),
    axis.title         = element_text(size = 10),
    axis.text          = element_text(size = 9)
  )

# Metric label mapping
metric_labels <- c(
  bal_accuracy = "Balanced Accuracy",
  f_meas       = "Macro F1-Score",
  roc_auc      = "ROC-AUC (Hand-Till)",
  mn_log_loss  = "Multinomial Log Loss"
)

# Variable label lookup (raw name → readable label)
var_labels <- c(
  plan_type_corr_Residencial..PR.                                       = "Residential care plan",
  adm_age_rec3                                                          = "Age \u226545 at admission",
  first_sub_used_Other                                                  = "First substance: Other",
  housing_type_rec_Homeless                                             = "Homeless",
  succ_prev_trt_Yes                                                     = "Successful prior treatment",
  porc_pobr                                                             = "Poverty rate (%)",
  biopsych_comp_X3.severe                                               = "Biopsychosocial complexity: Severe",
  primary_sub_CBP                                                       = "Primary substance: CBP",
  ed_attainment_corr_X3.Completed.primary.school.or.less               = "Education: Primary or less",
  km2_log                                                               = "Distance to center (log km\u00b2)",
  housing_type_rec_Unknown                                              = "Housing: Unknown",
  marital_status_Unknown                                                = "Marital status: Unknown",
  ed_attainment_corr_Unknown                                            = "Education: Unknown",
  housing_type_rec_Other                                                = "Housing: Other",
  days_since_prev_episode_log                                           = "Days since prior episode (log)",
  pub_center_TRUE.                                                      = "Public treatment center",
  clasificacion_Rural                                                   = "Rural area",
  prim_sub_route_Other                                                  = "Use route: Other",
  sex_rec_mujer                                                         = "Female sex",
  primary_sub_Marijuana                                                 = "Primary substance: Marijuana",
  living_arrangement_rec_Living.with.children                           = "Living with children",
  tenure_status_household_others                                        = "Housing tenure: Other",
  prim_sub_freq_X5..Daily                                               = "Use frequency: Daily",
  adm_motive_justice.sector                                             = "Referral: Justice sector",
  adm_motive_sanitary.sector                                            = "Referral: Health sector",
  prev_plan_type_Residencial..PR.                                       = "Prior plan: Residential",
  prim_sub_freq_X2..1.day.a.week                                        = "Use frequency: 1 day/week",
  first_sub_used_Cocaine                                                = "First substance: Cocaine",
  adm_motive_spontaneous.consultation                                   = "Referral: Self-referral",
  occupation_condition_corr24_unemployed                                = "Employment: Unemployed",
  numero_de_hijos                                                       = "Number of children",
  sub_dep_icd10_status_hazardous.consumption                            = "Substance use: Hazardous",
  tenure_status_household_owner.transferred.dwellings.pays.dividends    = "Housing tenure: Owner/mortgage",
  biopsych_comp_Unknown                                                 = "Biopsychosocial complexity: Unknown",
  tenure_status_household_Unknown                                       = "Housing tenure: Unknown",
  housing_type_rec_Temporary.Shelter                                    = "Housing: Temporary shelter",
  nationality_rec_Other                                                 = "Nationality: Other",
  age_primary_onset_rec2                                                = "Age at first treatment \u226518",
  prim_sub_freq_X4..4.to.6.days.a.week                                 = "Use frequency: 4\u20136 days/week",
  plan_type_corr_Amb..Intensivo..PAI.                                   = "Intensive outpatient plan",
  usuario_tribunal_trat_droga_Unknown                                   = "Drug court referral: Unknown",
  adm_motive_other                                                      = "Referral: Other",
  first_sub_used_Marijuana                                              = "First substance: Marijuana",
  first_sub_used_CBP                                                    = "First substance: CBP",
  marital_status_separated.divorced.annulled                            = "Marital status: Separated/divorced",
  succ_prev_trt_No                                                      = "No successful prior treatment",
  num_trat_ant                                                          = "Prior treatment episodes (n)",
  age_subs_onset_rec2                                                   = "Age at substance onset \u226518",
  occupation_condition_corr24_inactive                                  = "Employment: Inactive",
  primary_sub_Other                                                     = "Primary substance: Other",
  usuario_tribunal_trat_droga_si                                        = "Drug court referral: Yes",
  n_prev_episodes_rec_Segundo.episodio                                  = "Episode number: 2nd",
  prim_sub_freq_X3..2.to.3.days.a.week                                  = "Use frequency: 2\u20133 days/week",
  marital_status_widowed                                                = "Marital status: Widowed",
  polysubstance_strict                                                  = "Polysubstance use",
  ed_attainment_corr_X2.Completed.high.school.or.less                  = "Education: High school or less",
  living_arrangement_rec_Living.with.family.of.origin                  = "Living with family of origin",
  tenure_status_household_renting                                       = "Housing tenure: Renting",
  prim_sub_freq_Unknown                                                 = "Use frequency: Unknown",
  prev_plan_type_Amb..Intensivo..PAI.                                   = "Prior plan: Intensive outpatient",
  living_arrangement_rec_Other                                          = "Living arrangement: Other",
  living_arrangement_rec_Living.with.partner                           = "Living with partner",
  n_prev_episodes_rec_Tercer.episodio                                   = "Episode number: 3rd+",
  prim_sub_route_Smoked.or.pulmonary.aspiration                        = "Use route: Smoked/inhaled",
  prim_sub_route_Oral..drunk.or.eaten.                                  = "Use route: Oral",
  marital_status_single                                                 = "Marital status: Single",
  clasificacion_Urbana                                                  = "Urban area",
  housing_type_rec_House                                                = "Housing: House",
  biopsych_comp_X2.moderate                                            = "Biopsychosocial complexity: Moderate",
  tenure_status_household_stays.temporarily.with.a.relative            = "Housing tenure: Staying with relative",
  n_prev_episodes_rec_Primer.episodio                                   = "Episode number: 1st",
  prev_plan_type_First.episode                                          = "Prior plan: First episode",
  sex_rec_Unknown                                                       = "Sex: Unknown",
  prim_sub_route_Unknown                                                = "Use route: Unknown",
  pub_center_Unknown                                                    = "Center type: Unknown",
  primary_sub_Cocaine                                                   = "Primary substance: Cocaine"
)

# Helper to apply variable labels (falls back to a cleaned version if missing)
label_var <- function(x) {
  year_match <- stringr::str_match(x, "admission_year_X(\\d{4})")
  is_year    <- !is.na(year_match[, 2])
  out        <- ifelse(is_year,
                       paste0("Admission year: ", year_match[, 2]),
                       ifelse(!is.na(var_labels[x]), var_labels[x], x))
  out
}


# ============================================================
# FIGURE 1: MODEL PERFORMANCE COMPARISON
# ============================================================

bench <- read_csv("outputs/metrics/comparison_benchmark.csv",
                  show_col_types = FALSE) |>
  mutate(
    model  = factor(model, levels = names(model_colors)),
    metric = recode(.metric, !!!metric_labels),
    metric = factor(metric, levels = metric_labels)
  )

# Metrics where higher = better vs. lower = better
higher_better <- c("Balanced Accuracy", "Macro F1-Score", "ROC-AUC (Hand-Till)")

fig1 <- bench |>
  mutate(
    cv_lo = cv_mean - 1.96 * cv_se,
    cv_hi = cv_mean + 1.96 * cv_se
  ) |>
  ggplot(aes(y = model, color = model)) +
  geom_linerange(aes(xmin = cv_lo, xmax = cv_hi),
                 linewidth = 0.6, alpha = 0.7) +
  geom_linerange(aes(xmin = test_lo_95, xmax = test_hi_95),
                 linewidth = 1.1, alpha = 0.9) +
  geom_point(aes(x = cv_mean), shape = 16, size = 2.5) +
  geom_point(aes(x = test_estimate), shape = 18, size = 3.5) +
  scale_color_manual(values = model_colors, guide = "none") +
  facet_wrap(~metric, scales = "free_x", ncol = 2) +
  labs(
    x = "Metric value",
    y = NULL,
    caption = paste(
      "Circles = 5-fold CV mean \u00b1 1.96 SE;",
      "diamonds = test set estimate with 95% patient-level bootstrap CI"
    )
  ) +
  theme_pub +
  theme(
    panel.grid.major.x = element_line(linewidth = 0.3, color = "grey88"),
    panel.grid.major.y = element_blank(),
    legend.position    = "none"
  )

ggsave("outputs/figures/fig1_model_comparison.png",
       fig1, width = 9, height = 6, dpi = 300)
cat("Figure 1 saved.\n")


# ============================================================
# FIGURE 2: SHAP GLOBAL IMPORTANCE (TOP 20)
# ============================================================

shap_global <- read_csv("outputs/shap_final/importance_global.csv",
                        show_col_types = FALSE) |>
  slice_max(mean_shap, n = 20) |>
  mutate(label = label_var(variable),
         label = fct_reorder(label, mean_shap))

fig2 <- ggplot(shap_global, aes(x = mean_shap, y = label)) +
  geom_col(fill = "#0072B2", alpha = 0.85, width = 0.7) +
  geom_text(aes(label = sprintf("%.3f", mean_shap)),
            hjust = -0.1, size = 3, color = "grey30") +
  scale_x_continuous(
    expand = expansion(mult = c(0, 0.18)),
    labels = scales::number_format(accuracy = 0.01)
  ) +
  labs(x = "Mean |SHAP| value", y = NULL) +
  theme_pub +
  theme(
    panel.grid.major.y = element_blank(),
    panel.grid.major.x = element_line(linewidth = 0.3, color = "grey88")
  )

ggsave("outputs/figures/fig2_shap_global.png",
       fig2, width = 9, height = 7, dpi = 300)
cat("Figure 2 saved.\n")


# ============================================================
# FIGURE 3: SHAP IMPORTANCE BY CLASS (TOP 15 PER CLASS)
# ============================================================

class_map <- c(
  Class_1 = "Completion",
  Class_2 = "Early dropout",
  Class_3 = "Late dropout"
)

shap_class <- read_csv("outputs/shap_final/importance_by_class.csv",
                       show_col_types = FALSE) |>
  mutate(outcome = recode(class, !!!class_map),
         outcome = factor(outcome, levels = names(class_colors))) |>
  group_by(outcome) |>
  slice_max(mean_shap, n = 15) |>
  ungroup() |>
  mutate(
    label        = label_var(variable),
    # reorder_within gives each panel its own independent descending order
    label_ordered = tidytext::reorder_within(label, mean_shap, outcome)
  )

fig3 <- ggplot(shap_class, aes(x = mean_shap, y = label_ordered, fill = outcome)) +
  geom_col(alpha = 0.85, width = 0.7) +
  scale_fill_manual(values = class_colors, guide = "none") +
  scale_x_continuous(
    expand = expansion(mult = c(0, 0.15)),
    labels = scales::number_format(accuracy = 0.01)
  ) +
  tidytext::scale_y_reordered() +
  facet_wrap(~outcome, scales = "free_y", ncol = 3) +
  labs(x = "Mean |SHAP| value", y = NULL) +
  theme_pub +
  theme(
    panel.grid.major.y = element_blank(),
    panel.grid.major.x = element_line(linewidth = 0.3, color = "grey88")
  )

ggsave("outputs/figures/fig3_shap_by_class.png",
       fig3, width = 14, height = 7, dpi = 300)
cat("Figure 3 saved.\n")


# ============================================================
# FIGURE 4: BOOTSTRAP DISTRIBUTIONS (95% CI)
# ============================================================

# NOTE: bootstrap_raw_dist.csv and bootstrap_ci_95.csv share the same raw
# metric keys (f1, bal_acc, auc, log_loss, brier_multiclass, plus per-class
# metrics). Joining on these raw keys — rather than on human-readable labels
# assigned independently in each script — avoids a silent join failure.
headline_metrics <- c("f1", "bal_acc", "auc", "log_loss", "brier_multiclass")

boot_raw <- read_csv("outputs/bootstrap/bootstrap_raw_dist.csv",
                     show_col_types = FALSE) |>
  select(all_of(headline_metrics))

boot_ci_df <- read_csv("outputs/bootstrap/bootstrap_ci_95.csv",
                        show_col_types = FALSE)

metric_label_map <- boot_ci_df |>
  filter(metric %in% headline_metrics) |>
  select(metric, metric_label) |>
  deframe()

boot_long <- boot_raw |>
  pivot_longer(everything(), names_to = "metric", values_to = "value") |>
  left_join(
    boot_ci_df |> select(metric, lo_95, hi_95, point_estimate),
    by = "metric"
  ) |>
  mutate(metric = factor(metric_label_map[metric],
                         levels = unname(metric_label_map[headline_metrics])))

fig4 <- ggplot(boot_long, aes(x = value)) +
  geom_histogram(bins = 60, fill = "#0072B2", alpha = 0.75, color = NA) +
  geom_vline(aes(xintercept = point_estimate),
             color = "grey20", linewidth = 0.9) +
  geom_vline(aes(xintercept = lo_95),
             color = "#D55E00", linetype = "dashed", linewidth = 0.75) +
  geom_vline(aes(xintercept = hi_95),
             color = "#D55E00", linetype = "dashed", linewidth = 0.75) +
  facet_wrap(~metric, scales = "free_x", ncol = 3) +
  labs(
    x       = "Metric value",
    y       = "Frequency",
    caption = "Solid line = point estimate | Dashed lines = 95% CI (cluster bootstrap, B = 2,000)"
  ) +
  theme_pub

ggsave("outputs/figures/fig4_bootstrap.png",
       fig4, width = 12, height = 8, dpi = 300)
cat("Figure 4 saved.\n")


# ============================================================
# FIGURE 5: CALIBRATION PLOTS
# ============================================================

fit_final  <- readRDS("outputs/tuning/fit_final_xgb.rds") |> unbundle()
test_data  <- readRDS("outputs/test_data.rds")

preds_prob  <- predict(fit_final, test_data, type = "prob")
preds_class <- predict(fit_final, test_data)

results_cal <- test_data |>
  select(tr_compliance_rec7) |>
  bind_cols(preds_prob, preds_class)

brier_by_class <- read_csv("outputs/calibration/brier_by_class.csv",
                            show_col_types = FALSE)

outcome_levels <- levels(test_data$tr_compliance_rec7)
class_label_map <- c(
  completion     = "Completion",
  `early dropout` = "Early dropout",
  `late dropout`  = "Late dropout"
)

make_cal_plot <- function(cls) {
  cls_label <- class_label_map[cls]
  p_col     <- paste0(".pred_", cls)
  bs_val    <- brier_by_class$brier_score[brier_by_class$class == cls]

  df_cls <- results_cal |>
    rename(pred_prob = !!sym(p_col)) |>
    mutate(truth_bin = factor(
      if_else(as.character(tr_compliance_rec7) == cls, cls, "other"),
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
    annotate("text", x = 0.02, y = 0.95,
             label = sprintf("Brier = %.3f", bs_val),
             hjust = 0, vjust = 1, size = 3.2, color = "grey30") +
    labs(
      x = "Mean predicted probability",
      y = sprintf("Observed proportion (%s)", cls_label)
    ) +
    theme_pub +
    theme(legend.position = "none")
}

cal_plots <- map(outcome_levels, make_cal_plot)
fig5 <- wrap_plots(cal_plots, ncol = 3)

ggsave("outputs/figures/fig5_calibration.png",
       fig5, width = 13, height = 5, dpi = 300)
cat("Figure 5 saved.\n")


# ============================================================
# FIGURE 6: CONFUSION MATRIX HEATMAP (TEST SET — FINAL MODEL)
# ============================================================

conf_raw <- bind_cols(
  test_data |> select(tr_compliance_rec7),
  predict(fit_final, test_data)
) |>
  count(tr_compliance_rec7, .pred_class) |>
  group_by(tr_compliance_rec7) |>
  mutate(pct = n / sum(n)) |>
  ungroup() |>
  mutate(
    truth = factor(
      recode(as.character(tr_compliance_rec7),
             "completion"    = "Completion",
             "early dropout" = "Early dropout",
             "late dropout"  = "Late dropout"),
      levels = c("Completion", "Early dropout", "Late dropout")
    ),
    pred = factor(
      recode(as.character(.pred_class),
             "completion"    = "Completion",
             "early dropout" = "Early dropout",
             "late dropout"  = "Late dropout"),
      levels = c("Completion", "Early dropout", "Late dropout")
    )
  )

fig6 <- ggplot(conf_raw, aes(x = pred, y = truth, fill = pct)) +
  geom_tile(color = "white", linewidth = 0.5) +
  geom_text(aes(label = sprintf("%d\n(%.1f%%)", n, pct * 100)),
            size = 3.5, color = "grey15") +
  scale_fill_gradient(low = "white", high = "#0072B2",
                      labels = scales::percent_format(accuracy = 1),
                      name = "Row proportion") +
  scale_x_discrete(position = "top") +
  labs(x = "Predicted class", y = "Observed class") +
  theme_pub +
  theme(
    panel.grid    = element_blank(),
    legend.position = "right",
    axis.text     = element_text(size = 10)
  )

ggsave("outputs/figures/fig6_confusion_matrix.png",
       fig6, width = 7, height = 5.5, dpi = 300)
cat("Figure 6 saved.\n")

cat("\nAll figures saved to outputs/figures/\n")
