# ============================================================
# PAPER N°1 — SHAP Analysis: Model C vs Model D
# ============================================================
# Purpose  : Compare SHAP-based variable importance between
#            Block C (without longitudinal variables) and
#            Block D (with longitudinal variables) to assess
#            the marginal informational contribution of:
#              - n_prev_episodes_rec
#              - succ_prev_trt
#              - days_since_prev_episode
#
#            If these variables rank low in Model D, the
#            conclusion is robust: they add little incremental
#            information in this operationalization.
#
# Method   : TreeSHAP via {shapviz} (exact, not approximate).
#            Computed on a random sample of training episodes
#            (n = 3,000) for efficiency.
#            For multiclass outcomes, mean |SHAP| is averaged
#            across the three classes to obtain a single
#            global importance score per variable.
#
# Input    : block_results (fitted XGBoost models C and D)
#            train_data
#
# Outputs  : outputs/shap/  → importance plots, CSV rankings
#
# Author   : Jose Ruiz-Tagle Maturana
# Date     : 2026-07-01
# ============================================================


# ============================================================
# 1. PACKAGES
# ============================================================

pacman::p_load(tidyverse, tidymodels, shapviz, ggplot2, patchwork)

dir.create("outputs/shap", showWarnings = FALSE, recursive = TRUE)

# Longitudinal variables of interest
longitudinal_vars <- c(
  "n_prev_episodes_rec",
  "succ_prev_trt",
  "days_since_prev_episode"
)


# ============================================================
# 2. PREPARE BAKED MATRIX
# ============================================================
# TreeSHAP requires the same numeric matrix the XGBoost model
# was trained on (post-recipe). We bake via the fitted workflow.
# A random sample of 3,000 training episodes is used for
# efficiency; TreeSHAP is exact (not approximate) regardless.

set.seed(4712)
train_sample <- train_data |> slice_sample(n = 3000)

bake_predictors <- function(fitted_wf, new_data) {
  fitted_wf |>
    extract_recipe() |>
    bake(new_data = new_data, all_predictors()) |>
    as.matrix()
}

X_c <- bake_predictors(block_results$C$fit, train_sample)
X_d <- bake_predictors(block_results$D$fit, train_sample)

cat("Baked dims — Model C:", dim(X_c), "\n")
cat("Baked dims — Model D:", dim(X_d), "\n")


# ============================================================
# 3. COMPUTE SHAP VALUES
# ============================================================
# shapviz() on an xgboost multiclass model returns an
# mshapviz object: one SHAP matrix per class.

xgb_c <- extract_fit_engine(block_results$C$fit)
xgb_d <- extract_fit_engine(block_results$D$fit)

shap_c <- shapviz(xgb_c, X_pred = X_c, interactions = FALSE)
shap_d <- shapviz(xgb_d, X_pred = X_d, interactions = FALSE)

cat("SHAP object class (C):", class(shap_c), "\n")
cat("SHAP object class (D):", class(shap_d), "\n")


# ============================================================
# 4. GLOBAL IMPORTANCE: mean |SHAP| averaged across classes
# ============================================================

mean_abs_shap <- function(mshap_obj, model_label) {
  # mshapviz has one matrix per class; collapse to mean |SHAP| per variable
  shap_matrices <- lapply(mshap_obj, function(s) abs(get_shap_values(s)))
  # Average across classes, then across observations
  mean_across_classes <- Reduce("+", shap_matrices) / length(shap_matrices)
  col_means <- colMeans(mean_across_classes)

  tibble(
    variable  = names(col_means),
    mean_shap = col_means,
    model     = model_label
  ) |>
    arrange(desc(mean_shap)) |>
    mutate(rank = row_number())
}

importance_c <- mean_abs_shap(shap_c, "Model C (no longitudinal)")
importance_d <- mean_abs_shap(shap_d, "Model D (+ longitudinal)")

cat("\n--- TOP 15 VARIABLES — Model C ---\n")
print(head(importance_c, 15), n = 15)

cat("\n--- TOP 15 VARIABLES — Model D ---\n")
print(head(importance_d, 15), n = 15)

# Rank of longitudinal variables in Model D
cat("\n--- RANK OF LONGITUDINAL VARIABLES IN MODEL D ---\n")
importance_d |>
  filter(variable %in% longitudinal_vars) |>
  select(rank, variable, mean_shap) |>
  print()


# ============================================================
# 5. IMPORTANCE PLOTS
# ============================================================

# ---- 5a. Top-20 bar plots for each model ----

plot_importance <- function(importance_df, title, highlight_vars) {
  top20 <- importance_df |> slice_head(n = 20)

  top20 |>
    mutate(
      variable    = fct_reorder(variable, mean_shap),
      highlighted = variable %in% highlight_vars
    ) |>
    ggplot(aes(x = mean_shap, y = variable, fill = highlighted)) +
    geom_col(show.legend = FALSE) +
    scale_fill_manual(values = c("FALSE" = "grey60", "TRUE" = "#D55E00")) +
    labs(
      title    = title,
      subtitle = "Mean |SHAP| averaged across 3 outcome classes",
      x        = "Mean |SHAP|",
      y        = NULL
    ) +
    theme_bw(base_size = 11) +
    theme(plot.title = element_text(face = "bold", size = 11))
}

p_c <- plot_importance(
  importance_c,
  "Model C: Demographic + Clinical + Treatment",
  longitudinal_vars   # none present in C, so nothing highlighted
)

p_d <- plot_importance(
  importance_d,
  "Model D: + Longitudinal variables",
  longitudinal_vars   # highlighted in orange if they appear in top 20
)

combined_plot <- p_c + p_d +
  plot_annotation(
    title    = "SHAP variable importance: Model C vs Model D",
    subtitle = "Longitudinal variables highlighted in orange | n = 3,000 training episodes",
    theme    = theme(
      plot.title    = element_text(face = "bold", size = 13),
      plot.subtitle = element_text(size = 10)
    )
  )

print(combined_plot)

ggsave("outputs/shap/shap_importance_C_vs_D.png",
       combined_plot, width = 14, height = 7, dpi = 300)


# ---- 5b. Rank comparison: where do longitudinal vars land in D? ----

rank_comparison <- full_join(
  importance_c |>
    filter(variable %in% longitudinal_vars) |>
    select(variable, rank_c = rank, mean_shap_c = mean_shap),
  importance_d |>
    filter(variable %in% longitudinal_vars) |>
    select(variable, rank_d = rank, mean_shap_d = mean_shap),
  by = "variable"
)

cat("\n--- RANK COMPARISON FOR LONGITUDINAL VARIABLES ---\n")
cat("(rank_c = NA: variable absent from Model C by design)\n")
print(rank_comparison)


# ============================================================
# 6. BEESWARM PLOTS (Model D only — shows direction of effect)
# ============================================================
# sv_importance with kind = "beeswarm" shows both magnitude
# and direction of each variable's contribution.

# sv_importance for each class separately then patchwork
classes <- names(shap_d)

beeswarm_plots <- imap(shap_d, function(s, cls) {
  sv_importance(s, kind = "beeswarm", max_display = 15) +
    labs(title = paste0("Class: ", cls)) +
    theme_bw(base_size = 10) +
    theme(plot.title = element_text(face = "bold", size = 10))
})

beeswarm_combined <- wrap_plots(beeswarm_plots, ncol = 3) +
  plot_annotation(
    title    = "Model D — SHAP beeswarm by outcome class",
    subtitle = "Top 15 variables | n = 3,000 training episodes",
    theme    = theme(plot.title = element_text(face = "bold", size = 13))
  )

print(beeswarm_combined)

ggsave("outputs/shap/shap_beeswarm_model_D.png",
       beeswarm_combined, width = 16, height = 7, dpi = 300)


# ============================================================
# 7. SAVE IMPORTANCE TABLES
# ============================================================

write_csv(importance_c, "outputs/shap/importance_model_C.csv")
write_csv(importance_d, "outputs/shap/importance_model_D.csv")
write_csv(rank_comparison, "outputs/shap/rank_longitudinal_vars.csv")

cat("\n--- OUTPUTS SAVED ---\n")
cat("  outputs/shap/shap_importance_C_vs_D.png\n")
cat("  outputs/shap/shap_beeswarm_model_D.png\n")
cat("  outputs/shap/importance_model_C.csv\n")
cat("  outputs/shap/importance_model_D.csv\n")
cat("  outputs/shap/rank_longitudinal_vars.csv\n")
cat("\nSHAP analysis complete.\n")
