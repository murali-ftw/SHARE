# Feature encoder (Phase 2, 2026-12-22)

One encoder, `spatial.features`, used unchanged by every model. Fit on train rows only: rows whose time is before val_timestamp (2020-01-01); all rows of static tables.

## Rules

- Primary keys, foreign keys and the time column are not features.
- Numeric columns (int, float, bool dtype): standardised with the train-row mean and population std (std 0 or undefined becomes 1), clipped to [-10, 10]. Missing values become 0 (the train mean) and every numeric column gets a 0/1 missing indicator.
- String columns: categorical if, on train rows, 1 <= number of distinct values <= 5000 and distinct <= 0.5 x non-null count; otherwise treated as text and dropped. Columns with no non-null train value are dropped.
- Categorical vocabulary: the 100 most frequent train values. Code 0 = missing, 1 = other (outside the vocabulary), 2..101 = vocabulary. Each column has a learned embedding (dim = hidden size).
- Time: for tables with a time column, one feature age = (seed time - row time) in years / 10, computed per sampled node against the seed it was sampled for. Static tables have no age.
- No pretrained text encoder. Text columns are dropped.
- Encoder module (`FeatureEncoder`): per node type, Linear(numeric + indicators + age -> hidden, no bias) + sum of categorical embeddings + a learned per-type bias vector. A node type with no features gets only the bias.

## Columns per table

| Table | Numeric | Categorical (vocab size) | Dropped as text | Dropped (empty) |
|---|---|---|---|---|
| conditions | - | - | mesh_term | - |
| conditions_studies | - | - | - | - |
| designs | - | allocation (2), intervention_model (5), observational_model (9), primary_purpose (10), time_perspective (4), masking (5), subject_masked (1), caregiver_masked (1), investigator_masked (1), outcomes_assessor_masked (1) | masking_description, intervention_model_description | - |
| drop_withdrawals | count | - | period, reason | - |
| eligibilities | - | sampling_method (2), gender (3), minimum_age (100), maximum_age (100), healthy_volunteers (2), gender_based (1), adult (2), child (2), older_adult (2) | population, criteria, gender_description | - |
| facilities | - | country (100) | name, city, state, zip | - |
| facilities_studies | - | - | - | - |
| interventions | - | - | mesh_term | - |
| interventions_studies | - | - | - | - |
| outcome_analyses | param_value, dispersion_value, p_value, ci_percent, ci_lower_limit, ci_upper_limit | non_inferiority_type (8), param_type (100), dispersion_type (3), p_value_modifier (9), ci_n_sides (2), ci_upper_limit_na_comment (16), method (100) | non_inferiority_description, p_value_description, method_description, estimate_description, groups_description, other_analysis_description | - |
| outcomes | - | outcome_type (4), units_analyzed (100), dispersion_type (29), param_type (9) | title, description, time_frame, population, units | - |
| reported_event_totals | subjects_affected, subjects_at_risk | event_type (3), classification (3) | - | - |
| sponsors | - | agency_class (9) | name | - |
| sponsors_studies | - | lead_or_collaborator (2) | - | - |
| studies | enrollment, number_of_arms, number_of_groups | target_duration (100), study_type (4), phase (8), enrollment_type (2), has_dmc (2), is_fda_regulated_drug (2), is_fda_regulated_device (2), is_unapproved_device (1), is_ppsd (1), is_us_export (2), biospec_retention (3), source_class (8), fdaaa801_violation (1), plan_to_share_ipd (3) | acronym, baseline_population, brief_title, official_title, source, biospec_description, baseline_type_units_analyzed, detailed_descriptions, brief_summaries | - |

The same as-of rule serves the tabular baselines (Phase 5): the entity's own row with its age relative to the seed time, plus neighbour aggregates over rows with time <= t.
