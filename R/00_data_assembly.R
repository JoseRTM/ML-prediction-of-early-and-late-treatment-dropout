# ============================================================
# PAPER N°1 — Analytical Cohort Assembly
# ============================================================
# Purpose  : Load the restricted SISTRAT extract, select variables
#            available for the study, reconstruct longitudinal
#            treatment-history features, and create `data_ml`.
#
# Input    : Environment variable SISTRAT_DATA_PATH, or by default
#            Data/251001_c1_1025_df_prev1y.rds
#
# Output   : data_ml in the current R session. The next script,
#            01_preprocessing_pipeline.R, performs preprocessing,
#            patient-level splitting, and saves analytical files.
#
# Security : The source dataset contains restricted health data and
#            must never be committed to a public repository.
# ============================================================

pacman::p_load(tidyverse)

data_path <- Sys.getenv(
  "SISTRAT_DATA_PATH",
  unset = "Data/251001_c1_1025_df_prev1y.rds"
)

if (!file.exists(data_path)) {
  stop(
    paste0(
      "Restricted input data not found: ", data_path, "\n",
      "Set SISTRAT_DATA_PATH to the authorized local RDS file."
    ),
    call. = FALSE
  )
}

required_variables <- c(
  # Outcome and identifiers
  "tr_compliance_rec7", "hash_key", "rn",
  # Time
  "TABLE", "yr_block", "adm_date_rec2", "disch_date_rec6",
  # Demographic
  "sex_rec", "adm_age_rec3", "ethnicity_c1_c6_historic",
  "nationality_cons", "marital_status", "numero_de_hijos",
  "con_quien_vive",
  # Socioeconomic
  "ed_attainment_corr", "occupation_condition_corr24",
  "occupation_status_corr", "tipo_de_vivienda",
  "tenure_status_household",
  # Substance use
  "first_sub_used", "primary_sub", "polysubstance_strict",
  "age_subs_onset_rec2", "age_primary_onset_rec2",
  "prim_sub_freq", "prim_sub_route", "num_trat_ant",
  "adm_motive",
  # Clinical
  "sub_dep_icd10_status", "biopsych_comp",
  "mod_psiq_cie_10", "mod_psiq_dsm_iv",
  "icd10_diag1", "icd10_diag2", "icd10_diag3",
  "dsmiv_diag1", "dsmiv_diag2", "dsmiv_diag3",
  # Social integration (excluded from primary model in script 01)
  "dg_global_nec_int_soc_or",
  "dg_nec_int_soc_cap_hum_or",
  "dg_nec_int_soc_cap_fis_or",
  "dg_nec_int_soc_cap_soc_or",
  # Treatment
  "plan_type_corr", "pub_center", "id_centro",
  "usuario_tribunal_trat_droga",
  # Context
  "porc_pobr", "clasificacion", "km2_log"
)

raw_data <- readRDS(data_path)

missing_variables <- setdiff(required_variables, names(raw_data))
if (length(missing_variables) > 0) {
  stop(
    paste(
      "Required variables missing from the input extract:",
      paste(missing_variables, collapse = ", ")
    ),
    call. = FALSE
  )
}

data <- raw_data |>
  select(all_of(required_variables)) |>
  arrange(hash_key, adm_date_rec2) |>
  group_by(hash_key) |>
  mutate(
    .treatment_days = as.numeric(disch_date_rec6 - adm_date_rec2),
    episode_number = row_number(),
    n_prev_episodes = episode_number - 1L,
    n_prev_episodes_rec = case_when(
      n_prev_episodes == 0 ~ "Primer episodio",
      n_prev_episodes == 1 ~ "Segundo episodio",
      n_prev_episodes == 2 ~ "Tercer episodio",
      n_prev_episodes >= 3 ~ "4 o más episodios"
    ),
    outcome_rec = case_when(
      tr_compliance_rec7 %in% c(
        "adm truncated",
        "late adm discharge",
        "early adm discharge"
      ) ~ "Adm Discharge",
      TRUE ~ tr_compliance_rec7
    ),
    prev_outcome = lag(outcome_rec),
    succ_prev_trt = case_when(
      is.na(prev_outcome) ~ "First episode",
      prev_outcome == "completion" ~ "Yes",
      TRUE ~ "No"
    ),
    days_since_prev_episode =
      as.numeric(adm_date_rec2 - lag(disch_date_rec6)),
    mean_prev_treatment_days = lag(cummean(.treatment_days)),
    prev_plan_type = case_when(
      is.na(lag(plan_type_corr)) ~ "First episode",
      TRUE ~ as.character(lag(plan_type_corr))
    ),
    changed_plan_from_prev = case_when(
      is.na(lag(plan_type_corr)) ~ NA,
      TRUE ~ plan_type_corr != lag(plan_type_corr)
    ),
    same_primary_sub_as_prev = case_when(
      is.na(lag(primary_sub)) ~ NA,
      TRUE ~ primary_sub == lag(primary_sub)
    ),
    same_center_as_prev = case_when(
      is.na(lag(id_centro)) ~ NA,
      TRUE ~ id_centro == lag(id_centro)
    )
  ) |>
  select(-starts_with(".")) |>
  ungroup()

data_ml <- data |>
  filter(
    tr_compliance_rec7 %in%
      c("completion", "early dropout", "late dropout")
  )

stopifnot(
  "Analytical cohort contains duplicated episode identifiers" =
    !anyDuplicated(data_ml$rn),
  "Analytical outcome contains unexpected values" =
    all(data_ml$tr_compliance_rec7 %in%
          c("completion", "early dropout", "late dropout")),
  "Patient identifier contains missing values" =
    !any(is.na(data_ml$hash_key))
)

cat("\n--- ANALYTICAL COHORT ASSEMBLED ---\n")
cat("Episodes:", nrow(data_ml), "\n")
cat("Patients:", n_distinct(data_ml$hash_key), "\n")
print(table(data_ml$tr_compliance_rec7))

rm(raw_data)

