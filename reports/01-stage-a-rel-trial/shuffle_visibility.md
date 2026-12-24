# Neighbours visible at seed time: real vs shuffled graph (Phase 3, 2026-12-22)

Mean number of eligible incoming edges (edge time and source node time <= seed time) into the seed `studies` node, per edge type, for 2,000 seeds drawn with seed 0 from each split. Shuffle: run seed 0 (shuffle seed 2026). Train and validation seeds only.

## study-outcome, train (2,000 seeds)

| Edge type into studies | Real | Shuffled |
|---|---|---|
| conditions_studies | 1.90 | 1.03 |
| designs | 1.00 | 0.53 |
| drop_withdrawals | 0.00 | 5.52 |
| eligibilities | 1.00 | 0.51 |
| facilities_studies | 31.32 | 20.02 |
| interventions_studies | 1.20 | 0.69 |
| outcome_analyses | 0.00 | 5.92 |
| outcomes | 0.00 | 4.49 |
| reported_event_totals | 0.00 | 3.43 |
| sponsors_studies | 1.50 | 0.78 |
| **all** | **37.90** | **42.92** |

## study-outcome, val (960 seeds)

| Edge type into studies | Real | Shuffled |
|---|---|---|
| conditions_studies | 1.90 | 1.79 |
| designs | 1.00 | 0.93 |
| drop_withdrawals | 0.00 | 11.97 |
| eligibilities | 1.00 | 0.93 |
| facilities_studies | 39.75 | 38.36 |
| interventions_studies | 0.89 | 0.86 |
| outcome_analyses | 0.00 | 11.17 |
| outcomes | 0.00 | 9.80 |
| reported_event_totals | 0.00 | 8.03 |
| sponsors_studies | 1.65 | 1.53 |
| **all** | **46.19** | **85.39** |

## study-adverse, train (2,000 seeds)

| Edge type into studies | Real | Shuffled |
|---|---|---|
| conditions_studies | 1.86 | 1.00 |
| designs | 1.00 | 0.54 |
| drop_withdrawals | 0.00 | 3.27 |
| eligibilities | 1.00 | 0.50 |
| facilities_studies | 19.65 | 12.56 |
| interventions_studies | 1.17 | 0.73 |
| outcome_analyses | 0.00 | 1.77 |
| outcomes | 0.00 | 3.15 |
| reported_event_totals | 0.00 | 3.00 |
| sponsors_studies | 1.52 | 0.83 |
| **all** | **26.19** | **27.36** |

## study-adverse, val (2,000 seeds)

| Edge type into studies | Real | Shuffled |
|---|---|---|
| conditions_studies | 1.93 | 1.82 |
| designs | 1.00 | 0.94 |
| drop_withdrawals | 0.00 | 7.86 |
| eligibilities | 1.00 | 0.93 |
| facilities_studies | 21.58 | 20.79 |
| interventions_studies | 0.99 | 0.96 |
| outcome_analyses | 0.00 | 4.16 |
| outcomes | 0.00 | 9.04 |
| reported_event_totals | 0.00 | 7.35 |
| sponsors_studies | 1.63 | 1.52 |
| **all** | **28.12** | **55.38** |

Reading: the shuffle (as specified: per-FK permutation of parent endpoints on the full graph, timestamps kept on the edge rows) preserves every node's degree on the full graph, but not the number of neighbours visible at a given seed time. A child row keeps its own date while moving to a random parent, so a study can receive rows dated before the seed time that belonged to other studies, including rows of tables (outcomes, outcome_analyses, reported_event_totals, drop_withdrawals) that a real study at that time does not yet have. Real and shuffled subgraphs therefore differ in size and in which tables appear, not only in which neighbours are connected. The ported Temporal-SHARE `permute_relations` has a `cohort` option (permute only within groups of rows with the same entry time) that would keep visible degrees equal at chosen snapshots; it is not used, because the prompt fixes the shuffle as above. This is reported for the user's decision.
