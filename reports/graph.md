# Graph (Phase 2, 2026-12-22)

Built by `spatial.graph.build_graph` from `task.get_db()` of study-outcome (same database as study-adverse: neither task removes columns). The database is cut at the test timestamp 2021-01-01 by RelBench.

Load 3 s, graph build 1 s, feature build 4 s; peak RSS of the process 5.5 GB.

## Nodes

| Node type | Nodes | Time | Num. feats (incl. indicators, age) | Cat. feats |
|---|---|---|---|---|
| conditions | 3,973 | static (t0) | 0 | 0 |
| conditions_studies | 408,422 | row time | 1 | 0 |
| designs | 249,093 | row time | 1 | 10 |
| drop_withdrawals | 381,199 | row time | 3 | 0 |
| eligibilities | 249,730 | row time | 1 | 9 |
| facilities | 453,233 | static (t0) | 0 | 1 |
| facilities_studies | 1,798,765 | row time | 1 | 0 |
| interventions | 3,462 | static (t0) | 0 | 0 |
| interventions_studies | 171,771 | row time | 1 | 0 |
| outcome_analyses | 225,846 | row time | 13 | 7 |
| outcomes | 411,933 | row time | 1 | 4 |
| reported_event_totals | 383,064 | row time | 5 | 2 |
| sponsors | 53,241 | static (t0) | 0 | 1 |
| sponsors_studies | 391,462 | row time | 1 | 1 |
| studies | 249,730 | row time | 7 | 14 |

Total nodes: 5,434,924. t0 (earliest time, given to static rows) = 2000-01-01T00:00:00.

Static tables: conditions, facilities, interventions, sponsors.

## Directed edge types

| # | Edge type (src, relation, dst) | Edges | FK rows dropped (null or missing parent) |
|---|---|---|---|
| 1 | (conditions_studies, f2p_condition_id, conditions) | 408,422 | 0 |
| 2 | (conditions, rev_f2p_condition_id, conditions_studies) | 408,422 | 0 |
| 3 | (conditions_studies, f2p_nct_id, studies) | 408,422 | 0 |
| 4 | (studies, rev_f2p_nct_id, conditions_studies) | 408,422 | 0 |
| 5 | (designs, f2p_nct_id, studies) | 249,093 | 0 |
| 6 | (studies, rev_f2p_nct_id, designs) | 249,093 | 0 |
| 7 | (drop_withdrawals, f2p_nct_id, studies) | 381,199 | 0 |
| 8 | (studies, rev_f2p_nct_id, drop_withdrawals) | 381,199 | 0 |
| 9 | (eligibilities, f2p_nct_id, studies) | 249,730 | 0 |
| 10 | (studies, rev_f2p_nct_id, eligibilities) | 249,730 | 0 |
| 11 | (facilities_studies, f2p_facility_id, facilities) | 1,798,765 | 0 |
| 12 | (facilities, rev_f2p_facility_id, facilities_studies) | 1,798,765 | 0 |
| 13 | (facilities_studies, f2p_nct_id, studies) | 1,798,765 | 0 |
| 14 | (studies, rev_f2p_nct_id, facilities_studies) | 1,798,765 | 0 |
| 15 | (interventions_studies, f2p_intervention_id, interventions) | 171,771 | 0 |
| 16 | (interventions, rev_f2p_intervention_id, interventions_studies) | 171,771 | 0 |
| 17 | (interventions_studies, f2p_nct_id, studies) | 171,771 | 0 |
| 18 | (studies, rev_f2p_nct_id, interventions_studies) | 171,771 | 0 |
| 19 | (outcome_analyses, f2p_nct_id, studies) | 225,846 | 0 |
| 20 | (studies, rev_f2p_nct_id, outcome_analyses) | 225,846 | 0 |
| 21 | (outcome_analyses, f2p_outcome_id, outcomes) | 225,846 | 0 |
| 22 | (outcomes, rev_f2p_outcome_id, outcome_analyses) | 225,846 | 0 |
| 23 | (outcomes, f2p_nct_id, studies) | 411,933 | 0 |
| 24 | (studies, rev_f2p_nct_id, outcomes) | 411,933 | 0 |
| 25 | (reported_event_totals, f2p_nct_id, studies) | 383,064 | 0 |
| 26 | (studies, rev_f2p_nct_id, reported_event_totals) | 383,064 | 0 |
| 27 | (sponsors_studies, f2p_nct_id, studies) | 391,462 | 0 |
| 28 | (studies, rev_f2p_nct_id, sponsors_studies) | 391,462 | 0 |
| 29 | (sponsors_studies, f2p_sponsor_id, sponsors) | 391,462 | 0 |
| 30 | (sponsors, rev_f2p_sponsor_id, sponsors_studies) | 391,462 | 0 |

Directed edge types: 30. Edges per direction: 7,667,551 (each also present reversed).

## Time rule

Node time = the row's time column (static tables: t0). Edge time = the child row's time, for both directions. A sampled edge is eligible for a seed at time t only if edge time <= t and its source node's time <= t; the limit is t at every hop. Sampler: `spatial.sampling.TemporalNeighborSampler`, fanout per hop and incoming edge type, uniform without replacement (Floyd), seeded numpy Generator, disjoint tree per seed. Feasibility placeholder fanout [10, 10].

## Tests

All pass (`.venv/bin/python -m pytest tests/test_graph.py tests/test_features.py tests/test_leakage_real.py`), 2026-12-22.

- `tests/test_graph.py` (mini graph with known future rows; 4 tables, 3 FKs, 6 directed edge types): for every node as seed at four seed times, the sampled 2-hop subgraph is compared with a brute-force enumeration of the edges and nodes allowed within 2 hops. With fanout above every degree the sample equals the reference exactly; with fanout 1 it is a subset. No sampled node or edge is later than the seed time. Every edge type, forward and reverse, is exercised. Named future rows (a later child row, a later parent reached at hop 2, a later grandchild) are checked to be unreachable. A separate test checks sampling is without replacement, close to uniform (2,000 draws, 7 of 40) and reproducible from a seed.
- `tests/test_leakage_real.py` (real rel-trial, fanout [10, 10]): 200 validation seeds per task, drawn with seed 0. study-outcome: 7,081 sampled nodes, 6,881 sampled edges. study-adverse: 6,229 nodes, 6,029 edges. Every sampled node and edge has time <= its seed's time; every sampled edge's endpoints match the graph.
- `tests/test_features.py`: the encoder rules on a small table (train-only statistics, clipping, missing indicator, text and empty columns dropped, vocabulary cap).

## Observation on the 2-hop subgraphs of `studies` seeds (validation, seed time 2020-01-01)

16 of the 30 edge types appear in the sampled subgraphs. From a `studies` seed, hop 1 uses the 10 edge types into `studies`; hop 2 runs from those child rows to their parents. Edge types that end in `conditions`, `facilities`, `interventions`, `sponsors` or `outcomes` would need such a node as a centre, which needs a third hop. In addition, for these validation seeds no row of `outcomes`, `outcome_analyses`, `reported_event_totals` or `drop_withdrawals` is dated at or before the seed time (mean 11.3, 10.1, 9.5 and 16.5 such rows per study exist later), so those edge types carry nothing at this seed time. This is the time mask working, not a fault, but it means these tables do not enter the validation subgraphs at 2 hops. The study is not changed because of it; it is recorded here.

