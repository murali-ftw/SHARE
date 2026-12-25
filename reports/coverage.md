# Edge-type coverage by depth (Phase 7 prep, 2026-12-22)

Validation seeds only; no labels read. Graph: real edges.

**Depth rule, fixed before this report was computed:** the model depth (layers = sampled hops, fanout 10 per hop) is the smallest number of hops at which every edge type that has at least one edge visible at the validation seed time is reachable from the seed table. Validation accuracy plays no part.

Seed table: `studies` (both tasks). Validation seed times: 2020-01-01.

## Edge types: first reachable hop and edges visible at the validation seed time

Visible = edge time <= t and source node time <= t (the sampler's rule), counted over the whole graph at the validation seed time t.

| # | Edge type (src, relation, dst) | First reachable at hop | Edges visible at val time | Edges in graph |
|---|---|---|---|---|
| 1 | (conditions_studies, f2p_nct_id, studies) | 1 | 385,321 | 408,422 |
| 2 | (designs, f2p_nct_id, studies) | 1 | 234,204 | 249,093 |
| 3 | (drop_withdrawals, f2p_nct_id, studies) | 1 | 349,849 | 381,199 |
| 4 | (eligibilities, f2p_nct_id, studies) | 1 | 234,839 | 249,730 |
| 5 | (facilities_studies, f2p_nct_id, studies) | 1 | 1,734,616 | 1,798,765 |
| 6 | (interventions_studies, f2p_nct_id, studies) | 1 | 165,656 | 171,771 |
| 7 | (outcome_analyses, f2p_nct_id, studies) | 1 | 210,085 | 225,846 |
| 8 | (outcomes, f2p_nct_id, studies) | 1 | 373,915 | 411,933 |
| 9 | (reported_event_totals, f2p_nct_id, studies) | 1 | 351,336 | 383,064 |
| 10 | (sponsors_studies, f2p_nct_id, studies) | 1 | 368,618 | 391,462 |
| 11 | (conditions, rev_f2p_condition_id, conditions_studies) | 2 | 385,321 | 408,422 |
| 12 | (facilities, rev_f2p_facility_id, facilities_studies) | 2 | 1,734,616 | 1,798,765 |
| 13 | (interventions, rev_f2p_intervention_id, interventions_studies) | 2 | 165,656 | 171,771 |
| 14 | (outcome_analyses, f2p_outcome_id, outcomes) | 2 | 210,085 | 225,846 |
| 15 | (outcomes, rev_f2p_outcome_id, outcome_analyses) | 2 | 210,085 | 225,846 |
| 16 | (sponsors, rev_f2p_sponsor_id, sponsors_studies) | 2 | 368,618 | 391,462 |
| 17 | (studies, rev_f2p_nct_id, conditions_studies) | 2 | 385,321 | 408,422 |
| 18 | (studies, rev_f2p_nct_id, designs) | 2 | 234,204 | 249,093 |
| 19 | (studies, rev_f2p_nct_id, drop_withdrawals) | 2 | 349,849 | 381,199 |
| 20 | (studies, rev_f2p_nct_id, eligibilities) | 2 | 234,839 | 249,730 |
| 21 | (studies, rev_f2p_nct_id, facilities_studies) | 2 | 1,734,616 | 1,798,765 |
| 22 | (studies, rev_f2p_nct_id, interventions_studies) | 2 | 165,656 | 171,771 |
| 23 | (studies, rev_f2p_nct_id, outcome_analyses) | 2 | 210,085 | 225,846 |
| 24 | (studies, rev_f2p_nct_id, outcomes) | 2 | 373,915 | 411,933 |
| 25 | (studies, rev_f2p_nct_id, reported_event_totals) | 2 | 351,336 | 383,064 |
| 26 | (studies, rev_f2p_nct_id, sponsors_studies) | 2 | 368,618 | 391,462 |
| 27 | (conditions_studies, f2p_condition_id, conditions) | 3 | 385,321 | 408,422 |
| 28 | (facilities_studies, f2p_facility_id, facilities) | 3 | 1,734,616 | 1,798,765 |
| 29 | (interventions_studies, f2p_intervention_id, interventions) | 3 | 165,656 | 171,771 |
| 30 | (sponsors_studies, f2p_sponsor_id, sponsors) | 3 | 368,618 | 391,462 |

| Depth | Edge types reachable (schema) | of which with visible edges | Visible edge types not yet reachable |
|---|---|---|---|
| 2 | 26 of 30 | 26 of 30 | conditions_studies.f2p_condition_id, facilities_studies.f2p_facility_id, interventions_studies.f2p_intervention_id, sponsors_studies.f2p_sponsor_id |
| 3 | 30 of 30 | 30 of 30 | none |
| 4 | 30 of 30 | 30 of 30 | none |

**Depth by the rule: 3.**

## Edges sampled per edge type from validation seeds (fanout 10 per hop)

500 validation seeds per task (drawn with seed 0), sampled at depth 2, 3 and 4; numbers are sampled edges per seed (mean). '-' = none sampled.

| Edge type | study-outcome d2 | study-outcome d3 | study-outcome d4 | study-adverse d2 | study-adverse d3 | study-adverse d4 |
|---|---|---|---|---|---|---|
| (conditions_studies, f2p_nct_id, studies) | 1.8 | 26.7 | 26.7 | 1.9 | 24.4 | 24.4 |
| (designs, f2p_nct_id, studies) | 1.0 | 12.9 | 12.9 | 1.0 | 11.5 | 11.5 |
| (drop_withdrawals, f2p_nct_id, studies) | - | - | - | - | - | - |
| (eligibilities, f2p_nct_id, studies) | 1.0 | 12.9 | 12.9 | 1.0 | 11.5 | 11.5 |
| (facilities_studies, f2p_nct_id, studies) | 5.6 | 90.9 | 90.9 | 4.3 | 65.6 | 65.6 |
| (interventions_studies, f2p_nct_id, studies) | 0.9 | 14.6 | 14.6 | 0.8 | 11.5 | 11.5 |
| (outcome_analyses, f2p_nct_id, studies) | - | - | - | - | - | - |
| (outcomes, f2p_nct_id, studies) | - | - | - | - | - | - |
| (reported_event_totals, f2p_nct_id, studies) | - | - | - | - | - | - |
| (sponsors_studies, f2p_nct_id, studies) | 1.6 | 21.3 | 21.3 | 1.6 | 18.5 | 18.5 |
| (conditions, rev_f2p_condition_id, conditions_studies) | 1.8 | 1.8 | 44.9 | 1.9 | 1.9 | 42.9 |
| (facilities, rev_f2p_facility_id, facilities_studies) | 5.6 | 5.6 | 128.6 | 4.3 | 4.3 | 95.7 |
| (interventions, rev_f2p_intervention_id, interventions_studies) | 0.9 | 0.9 | 23.6 | 0.8 | 0.8 | 19.3 |
| (outcome_analyses, f2p_outcome_id, outcomes) | - | - | - | - | - | - |
| (outcomes, rev_f2p_outcome_id, outcome_analyses) | - | - | - | - | - | - |
| (sponsors, rev_f2p_sponsor_id, sponsors_studies) | 1.6 | 1.6 | 35.7 | 1.6 | 1.6 | 32.4 |
| (studies, rev_f2p_nct_id, conditions_studies) | 1.8 | 1.8 | 44.9 | 1.9 | 1.9 | 42.9 |
| (studies, rev_f2p_nct_id, designs) | 1.0 | 1.0 | 12.9 | 1.0 | 1.0 | 11.5 |
| (studies, rev_f2p_nct_id, drop_withdrawals) | - | - | - | - | - | - |
| (studies, rev_f2p_nct_id, eligibilities) | 1.0 | 1.0 | 12.9 | 1.0 | 1.0 | 11.5 |
| (studies, rev_f2p_nct_id, facilities_studies) | 5.6 | 5.6 | 128.6 | 4.3 | 4.3 | 95.7 |
| (studies, rev_f2p_nct_id, interventions_studies) | 0.9 | 0.9 | 23.6 | 0.8 | 0.8 | 19.3 |
| (studies, rev_f2p_nct_id, outcome_analyses) | - | - | - | - | - | - |
| (studies, rev_f2p_nct_id, outcomes) | - | - | - | - | - | - |
| (studies, rev_f2p_nct_id, reported_event_totals) | - | - | - | - | - | - |
| (studies, rev_f2p_nct_id, sponsors_studies) | 1.6 | 1.6 | 35.7 | 1.6 | 1.6 | 32.4 |
| (conditions_studies, f2p_condition_id, conditions) | - | 18.2 | 18.2 | - | 18.5 | 18.5 |
| (facilities_studies, f2p_facility_id, facilities) | - | 37.7 | 37.7 | - | 30.1 | 30.1 |
| (interventions_studies, f2p_intervention_id, interventions) | - | 9.0 | 9.0 | - | 7.8 | 7.8 |
| (sponsors_studies, f2p_sponsor_id, sponsors) | - | 14.4 | 14.4 | - | 13.8 | 13.8 |
| **edge types with sampled edges** | 16 | 20 | 20 | 16 | 20 | 20 |
| **sampled nodes per seed** | 35 | 281 | 751 | 30 | 233 | 618 |
