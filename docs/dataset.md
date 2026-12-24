# Dataset: rel-trial, as used in Stage A

Scope: the data behind the two Stage A tasks, study-outcome and study-adverse. The basis-count sweep uses the same data unchanged ([addendum_sweep.md](../prereg/addendum_sweep.md) §3).

Tags on interpretive sentences: **[tested]** a result in this repo shows it; **[supported]** results are consistent with it but it was not isolated; **[hypothesis]** untested. "Not in repo" means that no file in this repository records the value.

## 1. Source

| Item | Value | Source |
|---|---|---|
| Database | rel-trial (clinical-trial records), loaded as `stanford-star/relbench-v1/rel-trial` | [schema.md](../reports/common/schema.md) |
| Loader | RelBench 3.1.0 | [schema.md](../reports/common/schema.md) |
| Hub snapshot | `21d7284df2a9621c71f21bc4a1a30b7e8effb8dd` | [schema.md](../reports/common/schema.md) |
| Licence | ClinicalTrials.gov terms (US Government data; attribution required). RelBench contributions: CDLA-Permissive-2.0 | [schema.md](../reports/common/schema.md) |
| Time cut | Rows after the test timestamp, 2021-01-01, are removed by the loader | [schema.md](../reports/common/schema.md) |
| Size | 15 tables, 15 foreign keys, 5,434,924 rows | [schema.md](../reports/common/schema.md), [graph.md](../reports/common/graph.md) |

Both tasks use the same database. Neither task removes columns ([graph.md](../reports/common/graph.md)).

## 2. Tables and nodes

Every table row is a node, and the node's type is its table. Feature counts are model inputs after encoding. "Numeric" includes missing indicators and the age feature. Source for every number in this table: [graph.md](../reports/common/graph.md).

| Table (node type) | Nodes | Time | Numeric inputs | Categorical inputs |
|---|---|---|---|---|
| conditions | 3,973 | static | 0 | 0 |
| conditions_studies | 408,422 | row time | 1 | 0 |
| designs | 249,093 | row time | 1 | 10 |
| drop_withdrawals | 381,199 | row time | 3 | 0 |
| eligibilities | 249,730 | row time | 1 | 9 |
| facilities | 453,233 | static | 0 | 1 |
| facilities_studies | 1,798,765 | row time | 1 | 0 |
| interventions | 3,462 | static | 0 | 0 |
| interventions_studies | 171,771 | row time | 1 | 0 |
| outcome_analyses | 225,846 | row time | 13 | 7 |
| outcomes | 411,933 | row time | 1 | 4 |
| reported_event_totals | 383,064 | row time | 5 | 2 |
| sponsors | 53,241 | static | 0 | 1 |
| sponsors_studies | 391,462 | row time | 1 | 1 |
| studies | 249,730 | row time | 7 | 14 |

Static tables have no time column. Their rows get the earliest time in the database, 2000-01-01 ([graph.md](../reports/common/graph.md)). Column names and types are in [schema.md](../reports/common/schema.md).

## 3. Relations and edges

Each foreign key gives two directed edge types: `f2p_<column>` from child to parent, and `rev_f2p_<column>` from parent to child. 15 foreign keys give 30 directed edge types. There are 7,667,551 edges per direction. Source for every number in this table: [graph.md](../reports/common/graph.md).

| Foreign key (child.column → parent) | Edges per direction | Rows dropped |
|---|---|---|
| conditions_studies.condition_id → conditions | 408,422 | 0 |
| conditions_studies.nct_id → studies | 408,422 | 0 |
| designs.nct_id → studies | 249,093 | 0 |
| drop_withdrawals.nct_id → studies | 381,199 | 0 |
| eligibilities.nct_id → studies | 249,730 | 0 |
| facilities_studies.facility_id → facilities | 1,798,765 | 0 |
| facilities_studies.nct_id → studies | 1,798,765 | 0 |
| interventions_studies.intervention_id → interventions | 171,771 | 0 |
| interventions_studies.nct_id → studies | 171,771 | 0 |
| outcome_analyses.nct_id → studies | 225,846 | 0 |
| outcome_analyses.outcome_id → outcomes | 225,846 | 0 |
| outcomes.nct_id → studies | 411,933 | 0 |
| reported_event_totals.nct_id → studies | 383,064 | 0 |
| sponsors_studies.nct_id → studies | 391,462 | 0 |
| sponsors_studies.sponsor_id → sponsors | 391,462 | 0 |

## 4. Splits

The splits are RelBench's own: validation from 2020-01-01, test from 2021-01-01 ([schema.md](../reports/common/schema.md)).

| Task | Train rows | Validation rows | Test rows | Source |
|---|---|---|---|---|
| study-outcome | 11,994 | 960 | 825 | [schema.md](../reports/common/schema.md) |
| study-adverse | 43,335 | 3,596 | 3,098 | [schema.md](../reports/common/schema.md) |

| Label or time fact | Value | Source |
|---|---|---|
| Validation seed time, both tasks | 2020-01-01 | [coverage.md](../reports/01-stage-a-rel-trial/coverage.md) |
| study-outcome positive rate, validation | 58.4% | [addendum.md](../prereg/addendum.md) §12.5 |
| study-outcome positive rate, train and test | not in repo | |
| study-adverse training-label SD (the NMAE denominator) | not in repo | |
| Training seed times | not in repo | |

## 5. Time rule

- An edge's time is the child row's time, in both directions.
- For a prediction at time t, an edge is usable only if its time and its source node's time are both at or before t. The limit is t at every hop.
- Tests compare the sampler with a brute-force reference on a small graph, and check 200 validation seeds per task on the real graph. No sampled node or edge was later than its seed time.

Source: [graph.md](../reports/common/graph.md).

## 6. Graph facts

| Fact | Value | Source |
|---|---|---|
| Foreign keys that point into `studies` | 10 of 15 | [schema.md](../reports/common/schema.md) |
| Table pairs linked by more than one foreign key | none | [schema.md](../reports/common/schema.md) |
| Share of all edges carried by the two `facilities_studies` foreign keys | 46.9% (3,597,530 of 7,667,551 per direction) | computed from [graph.md](../reports/common/graph.md) |
| Share of edges into `studies` that come from `facilities_studies` | 38.5% (1,798,765 of 4,671,285) | computed from [graph.md](../reports/common/graph.md) |
| Edge types reachable from `studies` at depth 2 / 3 / 4 | 26 / 30 / 30 of 30 | [coverage.md](../reports/01-stage-a-rel-trial/coverage.md) |
| Edge types actually sampled from validation seeds at depth 2 / 3 / 4 | 16 / 20 / 20 of 30 | [coverage.md](../reports/01-stage-a-rel-trial/coverage.md) |
| Sampled nodes per validation seed at depth 3 | 281 (study-outcome), 233 (study-adverse) | [coverage.md](../reports/01-stage-a-rel-trial/coverage.md) |
| Share of sampled edges into `studies` from `facilities_studies`, depth 3 | 50.7% (90.9 of 179.3), 45.9% (65.6 of 143.0) | computed from [coverage.md](../reports/01-stage-a-rel-trial/coverage.md) |
| Visible one-hop neighbours per validation seed, mean | 46.19 (study-outcome), 28.12 (study-adverse) | [shuffle_visibility.md](../reports/01-stage-a-rel-trial/shuffle_visibility.md) |
| Effective number of relation types | not in repo | |

**Ten edge types are empty for validation seeds.** No `outcomes`, `outcome_analyses`, `reported_event_totals` or `drop_withdrawals` row of a validation trial is dated at or before its seed time ([graph.md](../reports/common/graph.md)). These tables describe results, so they are filled in after the prediction is made. [supported] Whether test seeds show the same pattern is not in repo.

**What this may mean for the comparison.**
- Most relations meet at one hub table, so relation-specific weights may have little to add. [hypothesis]
- Each pair of tables shares at most one foreign key, and each table has its own input map. A relation-blind model may therefore still tell relations apart. [hypothesis]

## 7. Missing values and feature rules

The feature encoder is fit on training rows only: rows dated before 2020-01-01, plus all rows of static tables. Source: [features.md](../reports/common/features.md) and [features.py](../src/spatial/features.py).

| Input | Rule | Missing value |
|---|---|---|
| Numeric column | Standardised with training mean and SD, clipped to ±10 | Set to 0, the training mean, plus a 0/1 missing indicator |
| String column, categorical | At most 5,000 distinct values, and distinct values at most half of the non-null rows. The 100 most frequent values are kept | Code 0. Values outside the vocabulary get code 1 |
| String column, text | Any other string column | Column dropped |
| String column with no training value | | Column dropped |
| Row age | (seed time − row time) in years / 10, for tables with a time column | No age for static tables |
| Primary key, foreign key, time column | Not used as features | |
| Foreign key that is null or has no parent | Gives no edge | 0 rows affected ([graph.md](../reports/common/graph.md)) |

- **LightGBM** gets raw numeric values with missing left as NaN. Its neighbour means and SDs skip missing values, and are NaN when a trial has no value ([baselines.py](../src/spatial/baselines.py)).
- **Tables with no usable feature.** `conditions` and `interventions` have only a text column, which is dropped. Their nodes get one learned vector per table, so different conditions look the same to the encoder before message passing ([features.md](../reports/common/features.md)).
- **Missing-value rates per column:** not in repo.
