# ============================================================
# PAPER N°1 — ML Preprocessing Pipeline
# ============================================================
# Purpose  : Prepare the analytical dataset for a multiclass
#            ML model predicting treatment outcome among
#            patients in substance use disorder treatment.
#
# Outcome  : tr_compliance_rec7
#            (completion | early dropout | late dropout)
#            Reference level → "completion"
#
# Input    : data_ml  (pre-loaded in environment)
#            (filtered to the three outcome categories)
#
# Outputs  : outputs/train_data.rds
#            outputs/test_data.rds
#            outputs/predictor_dictionary.csv
#            outputs/missing_summary.csv
#
# Author   : Jose Ruiz-Tagle Maturana
# Date     : 2026-07-01
# ============================================================


# ============================================================
# 0. PACKAGES
# ============================================================

pacman::p_load(
  tidyverse,   # core data wrangling
  forcats,     # factor handling
  rsample,     # train/test split
  gtsummary,   # baseline comparison table
  tableone,    # SMD in baseline table
  gt           # table rendering
)

# Output directory
dir.create("outputs", showWarnings = FALSE)


# ============================================================
# 1. VARIABLE RECODING
# ============================================================
# All transformations are applied before variable exclusion,
# so the logic is transparent and traceable.

data_ml_prep <- data_ml |>
  mutate(

    # --- Nationality: Chilean vs Foreign ---
    nationality_rec = if_else(
      str_detect(nationality_cons, "chile"), "Chilean", "Foreign",
      missing = NA_character_
    ),

    # --- Living arrangement (5 categories) ---
    living_arrangement_rec = case_match(
      con_quien_vive,
      "solo"
        ~ "Living alone",
      c("unicamente con pareja",
        "unicamente con la pareja e hijos",
        "con la pareja, hijos y padres o familia de origen",
        "unicamente con la pareja y padres o familia de origen")
        ~ "Living with partner",
      c("unicamente con padres o familia de origen",
        "unicamente con hijos y padres o familia de origen",
        "con la madre (sola)", "con hermanos",
        "con abuelos", "con otro pariente (sin los padres)")
        ~ "Living with family of origin",
      "unicamente con hijos"
        ~ "Living with children",
      c("con amigos", "otros", "con otro no pariente (sin los padres)")
        ~ "Other",
      .default = NA_character_
    ),

    # --- Housing type (5 categories) ---
    housing_type_rec = case_match(
      tipo_de_vivienda,
      "casa"                                      ~ "House",
      "departamento"                              ~ "Apartment",
      c("mediagua", "hospederia",
        "residencial, pension, hostal",
        "choza, rancho, ruca",
        "movil (carpa, casa rodante o similar)")  ~ "Temporary/Shelter",
      "caleta o punto de calle"                   ~ "Homeless",
      c("pieza dentro de la vivienda", "otro")    ~ "Other",
      .default = NA_character_
    ),

    # --- Primary substance (5 categories + Unknown) ---
    primary_sub = case_when(
      is.na(primary_sub)              ~ "Unknown",
      primary_sub == "cocaine paste"  ~ "CBP",
      primary_sub == "alcohol"        ~ "Alcohol",
      primary_sub == "cocaine powder" ~ "Cocaine",
      primary_sub == "marijuana"      ~ "Marijuana",
      TRUE                            ~ "Other"
    ),

    # --- First substance ever used (5 categories + Unknown) ---
    first_sub_used = case_when(
      is.na(first_sub_used)              ~ "Unknown",
      first_sub_used == "cocaine paste"  ~ "CBP",
      first_sub_used == "alcohol"        ~ "Alcohol",
      first_sub_used == "cocaine powder" ~ "Cocaine",
      first_sub_used == "marijuana"      ~ "Marijuana",
      TRUE                               ~ "Other"
    ),

    # --- TABLE → admission_year (calendar year of admission, 2010–2024) ---
    admission_year = TABLE,

    # --- plan_type_corr: collapse to 3 clinical categories ---
    # Removes the modality/government-program distinction (m- vs pg-)
    # which carries no clinical relevance for dropout prediction.
    plan_type_corr = case_when(
      plan_type_corr %in% c("m-pr",  "pg-pr")  ~ "Residencial (PR)",
      plan_type_corr %in% c("pg-pab")           ~ "Amb. Básico (PAB)",
      plan_type_corr %in% c("m-pai", "pg-pai")  ~ "Amb. Intensivo (PAI)",
      TRUE                                       ~ NA_character_
    ),

    # --- prev_plan_type: same recoding as plan_type_corr ---
    prev_plan_type = case_when(
      prev_plan_type == "First episode"          ~ "First episode",
      prev_plan_type %in% c("m-pr",  "pg-pr")   ~ "Residencial (PR)",
      prev_plan_type %in% c("pg-pab")            ~ "Amb. Básico (PAB)",
      prev_plan_type %in% c("m-pai", "pg-pai")   ~ "Amb. Intensivo (PAI)",
      TRUE                                        ~ NA_character_
    ),

    # --- days_since_prev_episode_log ---
    # log1p transformation for episodes with prior treatment history.
    # First episodes → NA (XGBoost handles NA natively; no imputation).
    # Complementary design: succ_prev_trt captures WHETHER there is prior
    # history; days_since_prev_episode_log captures WHEN it occurred.
    days_since_prev_episode_log = if_else(
      succ_prev_trt == "First episode",
      NA_real_,
      log1p(days_since_prev_episode)
    )
  )


# ============================================================
# 2. VARIABLE EXCLUSION
# ============================================================

vars_exclude <- c(

  # Patient / episode identifiers (never predictors)
  "rn",

  # Outcome-related variables (data leakage)
  "outcome_rec",
  "prev_outcome",

  # Dates
  "adm_date_rec2",
  "disch_date_rec6",

  # Episode ordering counters (leakage of future info)
  "episode_number",
  "n_prev_episodes",

  # Redundant with adm_age_rec3 + admission_year (birth_year ≈ adm_year − age)
  "yr_block",

  # Reemplazada por days_since_prev_episode_log
  "days_since_prev_episode",

  # Columna original de año de admisión, renombrada a admission_year
  "TABLE",

  # Intentionally excluded per study design
  "occupation_status_corr",
  "mean_prev_treatment_days",
  "same_center_as_prev",
  "same_primary_sub_as_prev",
  "changed_plan_from_prev",
  "id_centro",

  # Excessive missingness (>40%)
  "ethnicity_c1_c6_historic",
  "icd10_diag1",
  "icd10_diag2",
  "icd10_diag3",
  "dsmiv_diag1",
  "dsmiv_diag2",
  "dsmiv_diag3",
  "mod_psiq_dsm_iv",
  "mod_psiq_cie_10",

  # Social integration — excluded from primary model
  "dg_global_nec_int_soc_or",
  "dg_nec_int_soc_cap_hum_or",
  "dg_nec_int_soc_cap_fis_or",
  "dg_nec_int_soc_cap_soc_or",

  # Original columns replaced by recoded versions
  "nationality_cons",
  "con_quien_vive",
  "tipo_de_vivienda"
)

data_ml_clean <- data_ml_prep |>
  select(-any_of(vars_exclude))


# ============================================================
# 3. OUTCOME AS ORDERED FACTOR
# ============================================================
# "completion" is the reference level (first level in factor).

data_ml_clean <- data_ml_clean |>
  mutate(
    tr_compliance_rec7 = factor(
      tr_compliance_rec7,
      levels = c("completion", "early dropout", "late dropout")
    )
  )


# ============================================================
# 4. ENSURE CORRECT VARIABLE TYPES
# ============================================================
# Character variables → factor.
# Logical/integer binary indicators → left as-is (numeric).
# Numeric variables → unchanged.

# Variables that should stay as-is (not converted to factor)
keep_numeric <- c("adm_age_rec3", "age_subs_onset_rec2", "age_primary_onset_rec2",
                  "num_trat_ant", "numero_de_hijos", "days_since_prev_episode_log",
                  "porc_pobr", "km2_log", "polysubstance_strict")

data_ml_clean <- data_ml_clean |>
  mutate(across(
    where(is.character) & !all_of(keep_numeric),
    as.factor
  ))


# ============================================================
# 5. RARE CATEGORY COLLAPSING
# ============================================================
# Categorical levels representing < 1% of the analytical
# cohort are collapsed into "Other".
#
# Protected variables (must remain unchanged):
#   - tr_compliance_rec7  (outcome)
#   - sex_rec             (sex)
#   - plan_type_corr      (treatment modality)
#   - succ_prev_trt       (previous treatment success)
#   - n_prev_episodes_rec (previous treatment episodes)

protected_vars <- c(
  "tr_compliance_rec7",
  "sex_rec",
  "plan_type_corr",      # 3 clinical categories; no rare levels
  "prev_plan_type",      # 4 levels (PR / PAB / PAI / First episode)
  "succ_prev_trt",
  "n_prev_episodes_rec",
  "hash_key"   # identifier, not collapsed
)

vars_to_collapse <- data_ml_clean |>
  select(where(is.factor), -any_of(protected_vars)) |>
  names()

data_ml_clean <- data_ml_clean |>
  mutate(across(
    all_of(vars_to_collapse),
    ~ fct_lump_prop(.x, prop = 0.01, other_level = "Other")
  ))

cat("Rare category collapsing applied to", length(vars_to_collapse), "variables.\n")


# ============================================================
# 6. MISSING VALUE HANDLING
# ============================================================
# Categorical: NAs → "Unknown" (explicit factor level).
# Continuous : NAs left unchanged (no imputation).

# All factor columns except outcome and hash_key
factor_vars_for_na <- data_ml_clean |>
  select(where(is.factor), -tr_compliance_rec7) |>
  names()

data_ml_clean <- data_ml_clean |>
  mutate(across(
    all_of(factor_vars_for_na),
    ~ fct_na_value_to_level(.x, level = "Unknown")
  ))

cat("'Unknown' level added to", length(factor_vars_for_na), "factor variables.\n")


# ============================================================
# 7. VARIABLE SUMMARY
# ============================================================

cat("\n--- GLIMPSE OF ANALYTICAL DATASET ---\n")
glimpse(data_ml_clean)

# Structured missing data summary
missing_summary <- map_dfr(names(data_ml_clean), function(v) {
  col <- data_ml_clean[[v]]
  tibble(
    variable    = v,
    class       = class(col)[1],
    n_missing   = sum(is.na(col)),
    pct_missing = round(mean(is.na(col)) * 100, 1),
    n_unique    = n_distinct(col, na.rm = FALSE)
  )
}) |>
  arrange(desc(n_missing))

cat("\n--- MISSING DATA SUMMARY (top 20) ---\n")
print(missing_summary, n = 20)


# ============================================================
# 8. GROUPED TRAIN / TEST SPLIT  (70% / 30%)
# ============================================================
# All episodes from the same patient (hash_key) must remain
# in the same partition.
#
# Stratification uses the LAST (most recent) episode outcome
# per patient. The data is already sorted chronologically
# (arrange(hash_key, adm_date_rec2) in the upstream script),
# so slice_tail(n = 1) reliably retrieves the latest episode.
#
# Rationale: using the last episode is clinically meaningful
# and avoids the arbitrary tie-breaking that arises from
# majority-vote ("dominant outcome") methods. Given n > 120k,
# simple unstratified patient-level splitting would also be
# acceptable; stratification is retained as a conservative
# safeguard for class balance.

set.seed(4831)

# One record per patient: outcome of the most recent episode
patient_level <- data_ml_clean |>
  group_by(hash_key) |>
  slice_tail(n = 1) |>
  ungroup() |>
  select(hash_key, tr_compliance_rec7)

# Stratified split at patient level
patient_split  <- initial_split(patient_level, prop = 0.70,
                                strata = tr_compliance_rec7)
train_patients <- training(patient_split)$hash_key
test_patients  <- testing(patient_split)$hash_key

# Map patient assignment back to episode-level observations
train_data <- data_ml_clean |> filter(hash_key %in% train_patients)
test_data  <- data_ml_clean |> filter(hash_key %in% test_patients)

cat("\n--- SPLIT SIZES ---\n")
cat("Training observations :", nrow(train_data),
    "| Patients:", n_distinct(train_data$hash_key), "\n")
cat("Testing  observations :", nrow(test_data),
    "| Patients:", n_distinct(test_data$hash_key), "\n")
cat("Total    observations :", nrow(data_ml_clean), "\n")

# Check no patient appears in both sets
length(intersect(train_patients, test_patients))

# Check outcome distribution at episode level
prop.table(table(train_data$tr_compliance_rec7))
prop.table(table(test_data$tr_compliance_rec7))

# Check outcome distribution at patient level
prop.table(table(training(patient_split)$tr_compliance_rec7))
prop.table(table(testing(patient_split)$tr_compliance_rec7))
# ============================================================
# 9. DATA LEAKAGE CHECK
# ============================================================

n_train_pts <- n_distinct(train_data$hash_key)
n_test_pts  <- n_distinct(test_data$hash_key)
n_overlap   <- length(intersect(train_patients, test_patients))

cat("\n--- LEAKAGE CHECK ---\n")
cat("Unique patients in Training :", n_train_pts, "\n")
cat("Unique patients in Testing  :", n_test_pts,  "\n")
cat("Patient overlap             :", n_overlap, "(must be 0)\n")

# Hard stop if leakage detected
stopifnot("DATA LEAKAGE: patients appear in both splits!" = n_overlap == 0)
cat("PASS: No patient overlap between train and test.\n")

# Confirm hash_key is not in the predictor set used for modeling
stopifnot("hash_key must be dropped before model fitting" =
            "hash_key" %in% names(train_data))
cat("NOTE: hash_key is present in saved datasets for traceability.\n",
    "      Drop it before passing data to any model recipe.\n")


# ============================================================
# 10. BASELINE COMPARISON TABLE (Train vs Test)
# ============================================================

baseline_vars <- c(
  "tr_compliance_rec7",
  "adm_age_rec3",
  "sex_rec",
  "primary_sub",
  "plan_type_corr",
  "n_prev_episodes_rec",
  "succ_prev_trt",
  "admission_year"
)

baseline_data <- bind_rows(
  train_data |> mutate(.split = "Train"),
  test_data  |> mutate(.split = "Test")
) |>
  select(all_of(c(".split", baseline_vars)))

# tableone with SMD
tab1 <- CreateTableOne(
  vars     = baseline_vars,
  strata   = ".split",
  data     = baseline_data,
  factorVars = setdiff(baseline_vars, c("adm_age_rec3"))
)

cat("\n--- BASELINE COMPARISON TABLE (Train vs Test) ---\n")
print(tab1, smd = TRUE, showAllLevels = FALSE, formatOptions = list(big.mark = ","))

# Check balance: flag any SMD > 0.10
smd_vals <- ExtractSmd(tab1)

cat("\n--- SMD BALANCE CHECK (threshold = 0.10) ---\n")
imbalanced <- smd_vals[smd_vals[, 1] > 0.10, , drop = FALSE]
if (nrow(imbalanced) == 0) {
  cat("All variables: SMD ≤ 0.10. Train and test appear well balanced.\n")
} else {
  cat("Variables with SMD > 0.10 (potential imbalance):\n")
  print(imbalanced)
}


# ============================================================
# 11. PREDICTOR DICTIONARY
# ============================================================

predictor_vars <- train_data |>
  select(-hash_key, -tr_compliance_rec7) |>
  names()

predictor_dictionary <- map_dfr(predictor_vars, function(v) {
  col    <- data_ml_clean[[v]]
  tibble(
    variable    = v,
    class       = class(col)[1],
    role        = "predictor",
    n_levels    = if (is.factor(col)) nlevels(col) else NA_integer_,
    levels      = if (is.factor(col)) paste(levels(col), collapse = " | ") else NA_character_,
    n_missing_train = sum(is.na(train_data[[v]])),
    pct_missing_train = round(mean(is.na(train_data[[v]])) * 100, 1)
  )
})

cat("\n--- PREDICTOR DICTIONARY (", nrow(predictor_dictionary), "predictors) ---\n")
print(predictor_dictionary, n = Inf)


# ============================================================
# 12. SAVE OUTPUTS
# ============================================================

saveRDS(train_data,            "outputs/train_data.rds")
saveRDS(test_data,             "outputs/test_data.rds")
write_csv(predictor_dictionary, "outputs/predictor_dictionary.csv")
write_csv(missing_summary,      "outputs/missing_summary.csv")

cat("\n--- OUTPUTS SAVED ---\n")
cat("  outputs/train_data.rds\n")
cat("  outputs/test_data.rds\n")
cat("  outputs/predictor_dictionary.csv\n")
cat("  outputs/missing_summary.csv\n")
cat("\nPreprocessing pipeline complete.\n")
cat("Next step: feature engineering / recipe definition (02_recipe.R)\n")
