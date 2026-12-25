# rel-trial schema and tasks (Phase 1, 2026-12-22)

Source: `stanford-star/relbench-v1/rel-trial` via `relbench.load_dataset` (RelBench 3.1.0). Hub snapshot: `21d7284df2a9621c71f21bc4a1a30b7e8effb8dd`. val_timestamp 2020-01-01, test_timestamp 2021-01-01. `ds.get_db()` default `upto_test_timestamp=True` (rows after the test timestamp removed).

Disk used by the Hugging Face cache for this repo: 739M.

## Tables

| Table | Rows | Primary key | Time column | Time range | FK columns |
|---|---|---|---|---|---|
| conditions | 3,973 | condition_id | (none, static) |  | - |
| conditions_studies | 408,422 | id | date | 2000-01-01 to 2021-01-01 | nct_id, condition_id |
| designs | 249,093 | id | date | 2000-01-01 to 2021-01-01 | nct_id |
| drop_withdrawals | 381,199 | id | date | 2000-05-31 to 2021-01-01 | nct_id |
| eligibilities | 249,730 | id | date | 2000-01-01 to 2021-01-01 | nct_id |
| facilities | 453,233 | facility_id | (none, static) |  | - |
| facilities_studies | 1,798,765 | id | date | 2000-01-01 to 2021-01-01 | nct_id, facility_id |
| interventions | 3,462 | intervention_id | (none, static) |  | - |
| interventions_studies | 171,771 | id | date | 2000-01-01 to 2021-01-01 | nct_id, intervention_id |
| outcome_analyses | 225,846 | id | date | 2000-07-31 to 2021-01-01 | nct_id, outcome_id |
| outcomes | 411,933 | id | date | 2000-05-31 to 2021-01-01 | nct_id |
| reported_event_totals | 383,064 | id | date | 2000-05-31 to 2021-01-01 | nct_id |
| sponsors | 53,241 | sponsor_id | (none, static) |  | - |
| sponsors_studies | 391,462 | id | date | 2000-01-01 to 2021-01-01 | nct_id, sponsor_id |
| studies | 249,730 | nct_id | start_date | 2000-01-01 to 2021-01-01 | - |

## Columns and dtypes

- **conditions** (2): `condition_id` Int64, `mesh_term` object
- **conditions_studies** (4): `id` Int64, `nct_id` Int64, `condition_id` Int64, `date` datetime64[ns]
- **designs** (15): `id` Int64, `nct_id` Int64, `allocation` object, `intervention_model` object, `observational_model` object, `primary_purpose` object, `time_perspective` object, `masking` object, `masking_description` object, `intervention_model_description` object, `subject_masked` object, `caregiver_masked` object, `investigator_masked` object, `outcomes_assessor_masked` object, `date` datetime64[ns]
- **drop_withdrawals** (6): `id` Int64, `nct_id` Int64, `period` object, `reason` object, `count` float64, `date` datetime64[ns]
- **eligibilities** (15): `id` Int64, `nct_id` Int64, `sampling_method` object, `gender` object, `minimum_age` object, `maximum_age` object, `healthy_volunteers` object, `population` object, `criteria` object, `gender_description` object, `gender_based` object, `adult` object, `child` object, `older_adult` object, `date` datetime64[ns]
- **facilities** (6): `facility_id` Int64, `name` object, `city` object, `state` object, `zip` object, `country` object
- **facilities_studies** (4): `id` Int64, `nct_id` Int64, `facility_id` Int64, `date` datetime64[ns]
- **interventions** (2): `intervention_id` Int64, `mesh_term` object
- **interventions_studies** (4): `id` Int64, `nct_id` Int64, `intervention_id` Int64, `date` datetime64[ns]
- **outcome_analyses** (23): `id` int64, `nct_id` int64, `outcome_id` int64, `non_inferiority_type` object, `non_inferiority_description` object, `param_type` object, `param_value` float64, `dispersion_type` object, `dispersion_value` float64, `p_value_modifier` object, `p_value` float64, `ci_n_sides` object, `ci_percent` float64, `ci_lower_limit` float64, `ci_upper_limit` float64, `ci_upper_limit_na_comment` object, `p_value_description` object, `method` object, `method_description` object, `estimate_description` object, `groups_description` object, `other_analysis_description` object, `date` datetime64[ns]
- **outcomes** (12): `id` Int64, `nct_id` Int64, `outcome_type` object, `title` object, `description` object, `time_frame` object, `population` object, `units` object, `units_analyzed` object, `dispersion_type` object, `param_type` object, `date` datetime64[ns]
- **reported_event_totals** (7): `id` Int64, `nct_id` Int64, `event_type` object, `classification` object, `subjects_affected` float64, `subjects_at_risk` float64, `date` datetime64[ns]
- **sponsors** (3): `sponsor_id` Int64, `name` object, `agency_class` object
- **sponsors_studies** (5): `id` Int64, `nct_id` Int64, `sponsor_id` Int64, `lead_or_collaborator` object, `date` datetime64[ns]
- **studies** (28): `nct_id` int64, `start_date` datetime64[ns], `target_duration` object, `study_type` object, `acronym` object, `baseline_population` object, `brief_title` object, `official_title` object, `phase` object, `enrollment` float64, `enrollment_type` object, `source` object, `number_of_arms` float64, `number_of_groups` float64, `has_dmc` object, `is_fda_regulated_drug` object, `is_fda_regulated_device` object, `is_unapproved_device` object, `is_ppsd` object, `is_us_export` object, `biospec_retention` object, `biospec_description` object, `source_class` object, `baseline_type_units_analyzed` object, `fdaaa801_violation` object, `plan_to_share_ipd` object, `detailed_descriptions` object, `brief_summaries` object

## Foreign keys

| # | Child table | Column | Parent table |
|---|---|---|---|
| 1 | conditions_studies | condition_id | conditions |
| 2 | conditions_studies | nct_id | studies |
| 3 | designs | nct_id | studies |
| 4 | drop_withdrawals | nct_id | studies |
| 5 | eligibilities | nct_id | studies |
| 6 | facilities_studies | facility_id | facilities |
| 7 | facilities_studies | nct_id | studies |
| 8 | interventions_studies | intervention_id | interventions |
| 9 | interventions_studies | nct_id | studies |
| 10 | outcome_analyses | nct_id | studies |
| 11 | outcome_analyses | outcome_id | outcomes |
| 12 | outcomes | nct_id | studies |
| 13 | reported_event_totals | nct_id | studies |
| 14 | sponsors_studies | nct_id | studies |
| 15 | sponsors_studies | sponsor_id | sponsors |

- **Number of foreign keys: 15**
- **Directed edge types (one forward, one reverse per FK): 30** (= 2 x 15)
- Table pairs linked by more than one FK: none
- Tables with FKs to two or more different parent tables (link tables; other columns listed): conditions_studies (other columns: none); facilities_studies (other columns: none); interventions_studies (other columns: none); outcome_analyses (other columns: ci_lower_limit, ci_n_sides, ci_percent, ci_upper_limit, ci_upper_limit_na_comment, dispersion_type, dispersion_value, estimate_description, groups_description, method, method_description, non_inferiority_description, non_inferiority_type, other_analysis_description, p_value, p_value_description, p_value_modifier, param_type, param_value); sponsors_studies (other columns: lead_or_collaborator)

## Tasks provided by the package

| Task | Kind | Type | Entity table | Entity col | Target col | Time col | Horizon | Metric(s) | Train rows | Val rows | Test rows | Level |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| condition-sponsor-run | forecast | recommendation | conditions -> sponsors | condition_id -> sponsor_id | sponsor_id | timestamp | 365 d | map | 36,934 | 2,081 | 2,057 | link |
| eligibilities-adult | autocomplete | binary_classification | eligibilities | id | adult | date | 0 d | roc_auc | 234,839 | 14,891 | 23,430 | node |
| eligibilities-child | autocomplete | binary_classification | eligibilities | id | child | date | 0 d | roc_auc | 234,839 | 14,891 | 23,430 | node |
| site-sponsor-run | forecast | recommendation | facilities -> sponsors | facility_id -> sponsor_id | sponsor_id | timestamp | 365 d | map | 669,310 | 37,003 | 27,428 | link |
| site-success | forecast | regression | facilities | facility_id | success_rate | timestamp | 365 d | nmae | 151,407 | 19,740 | 22,617 | node |
| studies-enrollment | autocomplete | regression | studies | nct_id | enrollment | start_date | 0 d | nmae | 233,545 | 14,891 | 23,430 | node |
| studies-has_dmc | autocomplete | binary_classification | studies | nct_id | has_dmc | start_date | 0 d | roc_auc | 203,210 | 12,313 | 18,944 | node |
| study-adverse | forecast | regression | studies | nct_id | num_of_adverse_events | timestamp | 365 d | nmae | 43,335 | 3,596 | 3,098 | node |
| study-outcome | forecast | binary_classification | studies | nct_id | outcome | timestamp | 365 d | roc_auc | 11,994 | 960 | 825 | node |

Node-level tasks (7): eligibilities-adult, eligibilities-child, site-success, studies-enrollment, studies-has_dmc, study-adverse, study-outcome.

Note: tasks of kind `autocomplete` predict a column of the entity table itself (RelBench v2 tasks hosted on the v1 database); `forecast` tasks are the original RelBench v1 tasks, whose labels come from future rows.

## Licence

Hugging Face dataset card for `stanford-star/relbench-v1` (front matter): `license: other`, `license_name: per-database`, `license_link: LICENSE.md`.

Card text: "Each database keeps the license of its upstream source, listed in the `license` and `source_url` columns of `STATS/databases.parquet`. Our contributions (the conversion to this format, schemas, task definitions, splits and statistics) are [CDLA-Permissive-2.0](https://cdla.dev/permissive-2-0/)."

`STATS/databases.parquet`, row `rel-trial`: license = "ClinicalTrials.gov terms (US Government data; attribution required)", source_url = https://clinicaltrials.gov/about-site/terms-conditions

## Gate G1

Needs at least about 20 directed edge types (at least 10 FKs) and at least 2 node-level tasks. Found 15 FKs, 30 directed edge types, 7 node-level tasks. **G1 PASS.**

_Generated by `scripts/phase1_schema.py` in 24 s._
