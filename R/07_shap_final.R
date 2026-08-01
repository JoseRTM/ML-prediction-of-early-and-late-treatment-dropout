# ============================================================
# PAPER N°1 — Full SHAP Analysis: Final Model
# ============================================================
# Purpose: exhaustive SHAP analysis of the final XGBoost model
#          (post-tuning, frozen) for the manuscript.
#
# Analyses included:
#   1. Global importance    — mean |SHAP| per variable and class
#   2. Beeswarm plots       — magnitude + direction by class
#   3. Dependence plots     — marginal effect of top variables
#   4. Force plots (sample) — individual-level explanations
#   5. CSV tables           — for paper tables
#
# Methodological note:
#   TreeSHAP is exact (not an approximation) for XGBoost.
#   A sample of n = 5,000 training episodes is used for plots
#   (speed); global importance uses the full training set.
#
# Input   : outputs/tuning/fit_final_xgb.rds
#           outputs/train_data.rds
#           outputs/test_data.rds
#
# Outputs : outputs/shap_final/
#
# Author  : Jose Ruiz-Tagle Maturana
# Date    : 2026-07-04
# ============================================================
# ============================================================
# 1. PAQUETES
# ============================================================

pacman::p_load(
  tidyverse, tidymodels, bundle,
  shapviz, patchwork, ggplot2
)

dir.create("outputs/shap_final", showWarnings = FALSE, recursive = TRUE)


# ============================================================
# 2. CARGAR MODELO Y DATOS
# ============================================================

fit_final  <- readRDS("outputs/tuning/fit_final_xgb.rds") |> unbundle()
train_data <- readRDS("outputs/train_data.rds")
test_data  <- readRDS("outputs/test_data.rds")

xgb_model <- extract_fit_engine(fit_final)
recipe_fit <- extract_recipe(fit_final)

cat("Model loaded. Classes:", paste(xgb_model$params$num_class, "classes"), "\n")
cat("Training:", nrow(train_data), "obs\n")


# ============================================================
# 3. BAKED MATRICES
# ============================================================
# Global importance: full training set (more stable).
# Visual plots: random sample of 5,000 training episodes.

bake_matrix <- function(rec, new_data) {
  rec |>
    bake(new_data = new_data, all_predictors()) |>
    as.matrix()
}

# Full training set for global importance
X_train_full <- bake_matrix(recipe_fit, train_data)
cat("Full matrix dimensions:", dim(X_train_full), "\n")

# Sample for visual plots
set.seed(4712)
train_sample <- train_data |> slice_sample(n = 5000)
X_sample     <- bake_matrix(recipe_fit, train_sample)
cat("Sample matrix dimensions  :", dim(X_sample), "\n")

# Test set for reliability analysis
X_test <- bake_matrix(recipe_fit, test_data)
cat("Test matrix dimensions    :", dim(X_test), "\n")


# ============================================================
# 4. COMPUTAR SHAP VALUES
# ============================================================

cat("\nComputing SHAP on full training set...\n")
shap_full   <- shapviz(xgb_model, X_pred = X_train_full, interactions = FALSE)

cat("Computing SHAP on sample (5,000)...\n")
shap_sample <- shapviz(xgb_model, X_pred = X_sample, interactions = FALSE)

cat("SHAP object class:", class(shap_full), "\n")
cat("Outcome classes:", names(shap_full), "\n")


# ============================================================
# 5. IMPORTANCIA GLOBAL: mean |SHAP| — training completo
# ============================================================

mean_abs_shap <- function(mshap_obj, model_label = "Final XGBoost") {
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

importance_global <- mean_abs_shap(shap_full, "Final XGBoost")

cat("\n--- TOP 20 VARIABLES (global importance) ---\n")
print(head(importance_global, 20))

# Importance by class
importance_by_class <- imap_dfr(shap_full, function(s, cls) {
  col_means <- colMeans(abs(get_shap_values(s)))
  tibble(
    variable  = names(col_means),
    mean_shap = col_means,
    class     = cls
  ) |>
    arrange(desc(mean_shap)) |>
    mutate(rank = row_number())
})

cat("\n--- TOP 10 BY CLASS ---\n")
importance_by_class |>
  group_by(class) |>
  slice_head(n = 10) |>
  select(class, rank, variable, mean_shap) |>
  print(n = 30)


# ============================================================
# 5.5. VARIABLE LABEL DICTIONARY & RENAME HELPERS
# ============================================================

var_labels <- c(
  # Current treatment plan
  "plan_type_corr_Residencial..PR."             = "Treatment Plan: Residential",
  "plan_type_corr_Amb..Intensivo..PAI."         = "Treatment Plan: Intensive Outpatient",
  # Admission year
  "admission_year_X2011" = "Admission Year: 2011",
  "admission_year_X2012" = "Admission Year: 2012",
  "admission_year_X2013" = "Admission Year: 2013",
  "admission_year_X2014" = "Admission Year: 2014",
  "admission_year_X2015" = "Admission Year: 2015",
  "admission_year_X2016" = "Admission Year: 2016",
  "admission_year_X2017" = "Admission Year: 2017",
  "admission_year_X2018" = "Admission Year: 2018",
  "admission_year_X2019" = "Admission Year: 2019",
  "admission_year_X2020" = "Admission Year: 2020",
  "admission_year_X2021" = "Admission Year: 2021",
  "admission_year_X2022" = "Admission Year: 2022",
  "admission_year_X2023" = "Admission Year: 2023",
  "admission_year_X2024" = "Admission Year: 2024",
  "admission_year_num"   = "Admission Year",
  # Demographics
  "adm_age_rec3"                                = "Age at Admission",
  "sex_rec_mujer"                               = "Sex: Female",
  "sex_rec_Unknown"                             = "Sex: Unknown",
  "numero_de_hijos"                             = "No. of Children",
  "nationality_rec_Other"                       = "Nationality: Other",
  # Marital status
  "marital_status_separated.divorced.annulled"  = "Marital Status: Separated/Divorced",
  "marital_status_single"                       = "Marital Status: Single",
  "marital_status_widowed"                      = "Marital Status: Widowed",
  "marital_status_Unknown"                      = "Marital Status: Unknown",
  # Education
  "ed_attainment_corr_X2.Completed.high.school.or.less"    = "Education: \u2264 High School",
  "ed_attainment_corr_X3.Completed.primary.school.or.less" = "Education: \u2264 Primary School",
  "ed_attainment_corr_Unknown"                             = "Education: Unknown",
  # Occupation
  "occupation_condition_corr24_inactive"        = "Occupation: Inactive",
  "occupation_condition_corr24_unemployed"      = "Occupation: Unemployed",
  # Household tenure
  "tenure_status_household_others"                                     = "Household Tenure: Other",
  "tenure_status_household_owner.transferred.dwellings.pays.dividends" = "Household Tenure: Mortgage",
  "tenure_status_household_renting"                                    = "Household Tenure: Renting",
  "tenure_status_household_stays.temporarily.with.a.relative"          = "Household Tenure: Temporary (Relative)",
  "tenure_status_household_Unknown"                                    = "Household Tenure: Unknown",
  # Housing type
  "housing_type_rec_Homeless"          = "Housing: Homeless",
  "housing_type_rec_House"             = "Housing: House",
  "housing_type_rec_Other"             = "Housing: Other",
  "housing_type_rec_Temporary.Shelter" = "Housing: Temporary Shelter",
  "housing_type_rec_Unknown"           = "Housing: Unknown",
  # Living arrangement
  "living_arrangement_rec_Living.with.children"         = "Living With: Children",
  "living_arrangement_rec_Living.with.family.of.origin" = "Living With: Family of Origin",
  "living_arrangement_rec_Living.with.partner"          = "Living With: Partner",
  "living_arrangement_rec_Other"                        = "Living With: Other",
  # Substance use
  "polysubstance_strict"    = "Polysubstance Use",
  "age_subs_onset_rec2"     = "Age at Substance Onset",
  "age_primary_onset_rec2"  = "Age at Primary Substance Onset",
  "first_sub_used_CBP"      = "First Substance: Cocaine Base Paste",
  "first_sub_used_Cocaine"  = "First Substance: Cocaine",
  "first_sub_used_Marijuana"= "First Substance: Marijuana",
  "first_sub_used_Other"    = "First Substance: Other",
  "primary_sub_CBP"         = "Primary Substance: Cocaine Base Paste",
  "primary_sub_Cocaine"     = "Primary Substance: Cocaine",
  "primary_sub_Marijuana"   = "Primary Substance: Marijuana",
  "primary_sub_Other"       = "Primary Substance: Other",
  # Frequency / route
  "prim_sub_freq_X2..1.day.a.week"                = "Use Frequency: 1 day/week",
  "prim_sub_freq_X3..2.to.3.days.a.week"          = "Use Frequency: 2\u20133 days/week",
  "prim_sub_freq_X4..4.to.6.days.a.week"          = "Use Frequency: 4\u20136 days/week",
  "prim_sub_freq_X5..Daily"                        = "Use Frequency: Daily",
  "prim_sub_freq_Unknown"                          = "Use Frequency: Unknown",
  "prim_sub_route_Oral..drunk.or.eaten."           = "Route of Use: Oral",
  "prim_sub_route_Smoked.or.pulmonary.aspiration"  = "Route of Use: Smoked",
  "prim_sub_route_Other"                           = "Route of Use: Other",
  "prim_sub_route_Unknown"                         = "Route of Use: Unknown",
  "sub_dep_icd10_status_hazardous.consumption"     = "ICD-10 Status: Hazardous Use",
  # Clinical complexity
  "biopsych_comp_X2.moderate" = "Biopsychosocial Complexity: Moderate",
  "biopsych_comp_X3.severe"   = "Biopsychosocial Complexity: Severe",
  "biopsych_comp_Unknown"     = "Biopsychosocial Complexity: Unknown",
  # Admission
  "num_trat_ant"                        = "No. of Prior Treatments",
  "adm_motive_justice.sector"           = "Admission Motive: Justice",
  "adm_motive_other"                    = "Admission Motive: Other",
  "adm_motive_sanitary.sector"          = "Admission Motive: Health Sector",
  "adm_motive_spontaneous.consultation" = "Admission Motive: Spontaneous",
  # Structural / geographic
  "porc_pobr"           = "Poverty Rate (%)",
  "km2_log"             = "Catchment Area (log km\u00b2)",
  "clasificacion_Rural" = "Locality: Rural",
  "clasificacion_Urbana"= "Locality: Urban",
  # Service type
  "pub_center_TRUE."                    = "Public Treatment Center",
  "pub_center_Unknown"                  = "Center Type: Unknown",
  "usuario_tribunal_trat_droga_si"      = "Drug Court User: Yes",
  "usuario_tribunal_trat_droga_Unknown" = "Drug Court User: Unknown",
  # Treatment history (longitudinal)
  "days_since_prev_episode_log"          = "Days Since Prior Episode (log)",
  "n_prev_episodes_rec_Primer.episodio"  = "Treatment History: 1st Episode",
  "n_prev_episodes_rec_Segundo.episodio" = "Treatment History: 2nd Episode",
  "n_prev_episodes_rec_Tercer.episodio"  = "Treatment History: 3rd+ Episode",
  "succ_prev_trt_No"                     = "Prior Treatment Outcome: No",
  "succ_prev_trt_Yes"                    = "Prior Treatment Outcome: Yes",
  "prev_plan_type_Amb..Intensivo..PAI."  = "Prior Plan: Intensive Outpatient",
  "prev_plan_type_First.episode"         = "Prior Plan: First Episode",
  "prev_plan_type_Residencial..PR."      = "Prior Plan: Residential"
)

# Helper: rename columns inside a single shapviz object
rename_shapviz <- function(sv, labels) {
  old <- colnames(sv[["S"]])
  new <- ifelse(old %in% names(labels), labels[old], old)
  colnames(sv[["S"]]) <- new
  colnames(sv[["X"]]) <- new
  sv
}

# Helper: apply to all classes in an mshapviz
rename_mshapviz <- function(msv, labels) {
  result <- lapply(msv, rename_shapviz, labels = labels)
  structure(result, class = class(msv), names = names(msv))
}

# Class label mapping
class_labels <- c(
  "Class_1" = "Completion",
  "Class_2" = "Early Dropout",
  "Class_3" = "Late Dropout"
)

# Class colors (ColorBrewer RdYlBu-inspired, colorblind-friendly)
class_colors <- c(
  "Completion"    = "#2166AC",
  "Early Dropout" = "#D73027",
  "Late Dropout"  = "#FDAE61"
)

# Apply renaming + class relabeling
shap_full_lab   <- rename_mshapviz(shap_full,   var_labels)
shap_sample_lab <- rename_mshapviz(shap_sample, var_labels)
names(shap_full_lab)   <- class_labels[names(shap_full_lab)]
names(shap_sample_lab) <- class_labels[names(shap_sample_lab)]

cat("Labeled class names:", names(shap_full_lab), "\n")

# Rebuild importance_global with display names for plots
importance_global_lab <- importance_global |>
  mutate(variable = ifelse(variable %in% names(var_labels),
                           var_labels[variable], variable))


# ============================================================
# 6. PLOTS — GLOBAL IMPORTANCE
# ============================================================

# Longitudinal/treatment-history variables to highlight
# (using display names, after renaming)
highlight_longitudinal <- c(
  "Days Since Prior Episode (log)",
  "Treatment History: 1st Episode",
  "Treatment History: 2nd Episode",
  "Treatment History: 3rd+ Episode",
  "Prior Treatment Outcome: No",
  "Prior Treatment Outcome: Yes",
  "Prior Plan: Intensive Outpatient",
  "Prior Plan: First Episode",
  "Prior Plan: Residential"
)

p_global <- importance_global_lab |>
  slice_head(n = 25) |>
  mutate(
    variable    = fct_reorder(variable, mean_shap),
    highlighted = variable %in% highlight_longitudinal
  ) |>
  ggplot(aes(x = mean_shap, y = variable, fill = highlighted)) +
  geom_col(show.legend = TRUE, width = 0.7) +
  scale_fill_manual(
    values = c("FALSE" = "#78909C", "TRUE" = "#C62828"),
    labels = c("FALSE" = "Other predictor", "TRUE" = "Treatment history"),
    name   = NULL
  ) +
  scale_x_continuous(expand = expansion(mult = c(0, 0.04))) +
  labs(x = "Mean |SHAP value|", y = NULL) +
  theme_bw(base_size = 11) +
  theme(
    legend.position  = "bottom",
    legend.key.size  = unit(0.4, "cm"),
    panel.grid.major.y = element_blank(),
    axis.text.y      = element_text(size = 9)
  )

print(p_global)
ggsave("outputs/shap_final/01_global_importance.png",
       p_global, width = 9, height = 8, dpi = 300)


# ============================================================
# 7. BEESWARM PLOTS BY CLASS (sample of 5,000)
# ============================================================
# Shows both magnitude AND direction of each variable's effect.
# Color encodes feature value (low = blue, high = red) — standard SHAP convention.

beeswarm_plots <- imap(shap_sample_lab, function(s, cls) {
  sv_importance(s, kind = "beeswarm", max_display = 20) +
    theme_bw(base_size = 10) +
    labs(title = NULL, tag = cls) +
    theme(
      plot.tag.position = "top",
      plot.tag          = element_text(face = "bold", size = 10, hjust = 0),
      axis.text.y       = element_text(size = 8)
    )
})

beeswarm_combined <- wrap_plots(beeswarm_plots, ncol = 3)

print(beeswarm_combined)
ggsave("outputs/shap_final/02_beeswarm_by_class.png",
       beeswarm_combined, width = 18, height = 9, dpi = 300)


# ============================================================
# 8. IMPORTANCE BY CLASS — separate bar plots
# ============================================================

class_bar_plots <- imap(shap_sample_lab, function(s, cls) {
  p <- sv_importance(s, kind = "bar", max_display = 15) +
    theme_bw(base_size = 10) +
    labs(title = NULL, tag = cls,
         x = "Mean |SHAP value|", y = NULL) +
    theme(
      plot.tag.position = "top",
      plot.tag          = element_text(face = "bold", size = 10, hjust = 0),
      axis.text.y       = element_text(size = 8),
      panel.grid.major.y = element_blank()
    )
  # Override default fill with class-specific color
  p$layers[[1]]$aes_params$fill <- class_colors[[cls]]
  p
})

class_bar_combined <- wrap_plots(class_bar_plots, ncol = 3)

print(class_bar_combined)
ggsave("outputs/shap_final/03_importance_by_class_bar.png",
       class_bar_combined, width = 18, height = 7, dpi = 300)


# ============================================================
# 9. DEPENDENCE PLOTS — top 6 global variables
# ============================================================
# Marginal effect of each variable on SHAP values, by class.
# Plotted for Early Dropout (most clinically relevant).

top6_vars_lab <- importance_global_lab |>
  slice_head(n = 6) |>
  pull(variable)

cat("\nTop 6 variables for dependence plots (display names):\n")
print(top6_vars_lab)

target_class_lab <- names(shap_sample_lab)[2]   # "Early Dropout"
cat("Class for dependence plots:", target_class_lab, "\n")

dep_plots <- map(top6_vars_lab, function(v) {
  tryCatch(
    sv_dependence(shap_sample_lab[[target_class_lab]], v = v,
                  color_var = "auto") +
      theme_bw(base_size = 9) +
      labs(title = NULL,
           x     = v,
           y     = "SHAP value") +
      theme(axis.title.x = element_text(size = 8, face = "bold")),
    error = function(e) NULL
  )
}) |>
  compact()

if (length(dep_plots) > 0) {
  dep_combined <- wrap_plots(dep_plots, ncol = 3)
  print(dep_combined)
  ggsave("outputs/shap_final/04_dependence_plots.png",
         dep_combined, width = 15, height = 10, dpi = 300)
}


# ============================================================
# 10. WATERFALL PLOTS — representative cases
# ============================================================
# Individual-level explanation for 3 episodes:
#   - One correctly predicted as "completion"
#   - One correctly predicted as "early dropout"
#   - One where the model is wrong (incorrect prediction)

preds_test <- bind_cols(
  test_data |> select(tr_compliance_rec7),
  predict(fit_final, test_data),
  predict(fit_final, test_data, type = "prob")
) |>
  mutate(row_idx = row_number(),
         correct = tr_compliance_rec7 == .pred_class)

# Indices of interest
idx_completion  <- preds_test |>
  filter(tr_compliance_rec7 == "completion", correct) |>
  slice_sample(n = 1) |>
  pull(row_idx)

idx_early_drop  <- preds_test |>
  filter(tr_compliance_rec7 == "early dropout", correct) |>
  slice_sample(n = 1) |>
  pull(row_idx)

idx_wrong       <- preds_test |>
  filter(!correct) |>
  slice_sample(n = 1) |>
  pull(row_idx)

# Bake test data para SHAP (with display names)
shap_test_raw <- shapviz(xgb_model, X_pred = X_test, interactions = FALSE)
shap_test     <- rename_mshapviz(shap_test_raw, var_labels)
names(shap_test) <- class_labels[names(shap_test)]

# Map true outcome to display label for indexing
true_class_lab <- class_labels[as.character(preds_test$tr_compliance_rec7[idx_wrong])]

waterfall_case <- function(shap_obj, row_i, class_lab) {
  tryCatch(
    sv_waterfall(shap_obj[[class_lab]], row = row_i,
                 max_display = 12) +
      labs(title = NULL, tag = class_lab) +
      theme_bw(base_size = 9) +
      theme(
        plot.tag.position = "top",
        plot.tag          = element_text(face = "bold", size = 9, hjust = 0),
        axis.text.y       = element_text(size = 7)
      ),
    error = function(e) NULL
  )
}

set.seed(9901)

wf_comp <- waterfall_case(shap_test, idx_completion, "Completion")
wf_drop <- waterfall_case(shap_test, idx_early_drop, "Early Dropout")
wf_err  <- waterfall_case(shap_test, idx_wrong, true_class_lab)

cases_list <- compact(list(wf_comp, wf_drop, wf_err))
if (length(cases_list) > 0) {
  cases_combined <- wrap_plots(cases_list, ncol = length(cases_list))
  print(cases_combined)
  ggsave("outputs/shap_final/05_waterfall_cases.png",
         cases_combined, width = 5 * length(cases_list), height = 7, dpi = 300)
}


# ============================================================
# 11. GUARDAR TABLAS
# ============================================================

write_csv(importance_global,   "outputs/shap_final/importance_global.csv")
write_csv(importance_by_class, "outputs/shap_final/importance_by_class.csv")


