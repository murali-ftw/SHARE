# Spatial-SHARE on rel-trial: Stage A and the basis-count sweep

## 1. Summary

- **Question.** On one relational database, does SHARE differ from RGCN and RGAT when everything else is held fixed? SHARE is a graph encoder that builds per-relation weights from a few shared matrices and uses one attention vector for all relations. RGCN and RGAT are two standard graph encoders that do use relation types.
- **Dataset.** rel-trial from RelBench: clinical-trial records in 15 tables linked by 15 foreign keys. There are two prediction tasks on trials: outcome (ROC-AUC) and adverse events (NMAE).
- **What was found.** No pre-registered comparison found a difference between SHARE and RGCN or RGAT. SHARE and RGAT were labelled "equivalent" on both tasks.
- **Real edges matter.** Real edges beat randomly rewired edges on both tasks ("difference"). Real edges beat no edges on study-adverse only.
- **Tabular baseline.** On study-adverse, a gradient-boosted tree model (LightGBM) with one-hop neighbour statistics beat SHARE ("difference").
- **The sweep.** On study-outcome, it found SHARE with 1 shared matrix "equivalent" to free per-relation weights. On study-adverse, it found "no detectable difference" everywhere.
- **What was not found.** No result here shows that SHARE is better than RGCN or RGAT. No result explains why the architectures do not separate.

## 2. Scope

- Only the spatial (graph) encoder is studied. There is no temporal encoder and no use-case-specific prediction heads.
- Every model gets the same data, features, sampler and training settings. There is no per-model tuning.
- Null and negative results are reported as they came out.
- Test numbers were computed only after a pre-registration addendum was committed and locked. Each addendum fixes the analysis before any test number exists: [prereg/addendum.md](prereg/addendum.md) for Stage A and [prereg/addendum_sweep.md](prereg/addendum_sweep.md) for the sweep.

## 3. Dataset: rel-trial

- **Source.** RelBench 3.1.0, loaded as `stanford-star/relbench-v1/rel-trial`, Hub snapshot `21d7284df2a9621c71f21bc4a1a30b7e8effb8dd` ([reports/schema.md](reports/schema.md)).
- **Licence.** ClinicalTrials.gov terms of use (US Government data; attribution required). RelBench's own contributions are under CDLA-Permissive-2.0.
- **Time cut.** Rows after the test timestamp (2021-01-01) are removed by RelBench.

**From tables to a graph** ([reports/graph.md](reports/graph.md), `spatial.graph.build_graph`):
- Every table row is a node. The node's type is its table.
- Every foreign key (FK: a column that points to a row of another table) gives two directed edge types. The forward type, `f2p_<column>`, goes from child to parent. The reverse type, `rev_f2p_<column>`, goes from parent to child. 15 FKs give 30 directed edge types.
- An edge's time is the child row's time. The four static tables (conditions, facilities, interventions, sponsors) get the earliest time in the database, 2000-01-01.
- A model predicting for a trial at time t sees an edge only if the edge time and its source node's time are both at or before t, at every hop.

**Nodes** (from [reports/graph.md](reports/graph.md); total 5,434,924):

| Table (node type) | Nodes | Time |
|---|---|---|
| conditions | 3,973 | static |
| conditions_studies | 408,422 | row time |
| designs | 249,093 | row time |
| drop_withdrawals | 381,199 | row time |
| eligibilities | 249,730 | row time |
| facilities | 453,233 | static |
| facilities_studies | 1,798,765 | row time |
| interventions | 3,462 | static |
| interventions_studies | 171,771 | row time |
| outcome_analyses | 225,846 | row time |
| outcomes | 411,933 | row time |
| reported_event_totals | 383,064 | row time |
| sponsors | 53,241 | static |
| sponsors_studies | 391,462 | row time |
| studies | 249,730 | row time |

**Edges** (from [reports/graph.md](reports/graph.md)): each of the 15 FKs gives the same number of edges in both directions, for 7,667,551 edges per direction. No FK row was dropped.

| FK (child.column → parent) | Edge types | Edges per direction |
|---|---|---|
| conditions_studies.condition_id → conditions | f2p_condition_id, rev_f2p_condition_id | 408,422 |
| conditions_studies.nct_id → studies | f2p_nct_id, rev_f2p_nct_id | 408,422 |
| designs.nct_id → studies | f2p_nct_id, rev_f2p_nct_id | 249,093 |
| drop_withdrawals.nct_id → studies | f2p_nct_id, rev_f2p_nct_id | 381,199 |
| eligibilities.nct_id → studies | f2p_nct_id, rev_f2p_nct_id | 249,730 |
| facilities_studies.facility_id → facilities | f2p_facility_id, rev_f2p_facility_id | 1,798,765 |
| facilities_studies.nct_id → studies | f2p_nct_id, rev_f2p_nct_id | 1,798,765 |
| interventions_studies.intervention_id → interventions | f2p_intervention_id, rev_f2p_intervention_id | 171,771 |
| interventions_studies.nct_id → studies | f2p_nct_id, rev_f2p_nct_id | 171,771 |
| outcome_analyses.nct_id → studies | f2p_nct_id, rev_f2p_nct_id | 225,846 |
| outcome_analyses.outcome_id → outcomes | f2p_outcome_id, rev_f2p_outcome_id | 225,846 |
| outcomes.nct_id → studies | f2p_nct_id, rev_f2p_nct_id | 411,933 |
| reported_event_totals.nct_id → studies | f2p_nct_id, rev_f2p_nct_id | 383,064 |
| sponsors_studies.nct_id → studies | f2p_nct_id, rev_f2p_nct_id | 391,462 |
| sponsors_studies.sponsor_id → sponsors | f2p_sponsor_id, rev_f2p_sponsor_id | 391,462 |

**The hub around `studies`.** Both tasks predict for `studies` rows.
- 10 of the 15 FKs point into `studies` ([reports/schema.md](reports/schema.md)).
- `facilities_studies` is the largest table. Its two FKs carry 3,597,530 of the 7,667,551 edges per direction (46.9%). Its FK into `studies` carries 1,798,765 of the 4,671,285 edges into `studies` (38.5%). Both shares are computed here from the counts in [reports/graph.md](reports/graph.md); neither is stored in a report.
- Each pair of tables is linked by at most one FK ([reports/schema.md](reports/schema.md)). So the type of a neighbour's table identifies the relation that was used to reach it.
- **Edge types the model actually uses.** At depth 3, edges of only 20 of the 30 edge types appear in the subgraphs sampled for validation trials ([reports/coverage.md](reports/coverage.md)). No `outcomes`, `outcome_analyses`, `reported_event_totals` or `drop_withdrawals` row of a validation trial is dated at or before the prediction time, so those 10 edge types carry nothing for these trials.
- `facilities_studies` dominates the sampled subgraphs. At depth 3, of the sampled edges per trial that end in `studies`, the type `facilities_studies` → `studies` gives 90.9 of 179.3 (50.7%) on study-outcome and 65.6 of 143.0 (45.9%) on study-adverse. Computed here from [reports/coverage.md](reports/coverage.md).
- **Effective number of relation types** (for example, the exponential of the entropy of edge shares): not recorded. It would belong in [reports/graph.md](reports/graph.md) or [reports/coverage.md](reports/coverage.md).

## 4. Tasks, settings and statistics

**Tasks** ([prereg/addendum.md](prereg/addendum.md) §3; [reports/schema.md](reports/schema.md)):

| Task | What is predicted | Metric | Train / val / test rows | δ (equivalence margin) |
|---|---|---|---|---|
| study-outcome | whether a trial meets its outcome (binary) | ROC-AUC, higher is better | 11,994 / 960 / 825 | 0.01 |
| study-adverse | number of adverse events (regression) | NMAE = MAE / train-label SD, lower is better | 43,335 / 3,596 / 3,098 | 0.002 |

**Splits.** These are RelBench's own: validation from 2020-01-01, test from 2021-01-01.

**Fixed settings, the same for every graph model** ([prereg/addendum.md](prereg/addendum.md) §4–§6):
- **Features.**
  - One encoder for every model, fit on training rows only.
  - Numeric columns are standardised and clipped. Categorical columns keep their top 100 values.
  - Every timed table gets an age feature. Text columns are dropped.
  - Each table gets its own input map to 64 dimensions.
- **Sampler.**
  - Depth 3, i.e. 3 hops, chosen by an edge-type coverage rule rather than by accuracy.
  - Fanout 10 per hop, i.e. [10, 10, 10], sampled uniformly without replacement.
  - Batch of 512 training trials.
- **Model and training.**
  - Hidden size 64.
  - AdamW, learning rate 1e-3, weight decay 1e-4, gradient-norm clip 1.0.
  - At most 50 epochs, with early stopping on validation after 4 epochs without improvement.
- **Runs.** CPU only, deterministic algorithms, one fresh process per fit. Seeds 0–9 (10 seeds) per arm. The exception is the global-shuffle sensitivity row, which has seeds 0–4.

**How a comparison is decided** ([prereg/addendum.md](prereg/addendum.md) §12):
- **Sign.** Differences are sign × (A − B), with the sign chosen so that a positive value means A is better.
- **Paired seed interval.** Take the 10 per-seed differences, then compute a t-interval and a paired t-test.
- **Paired entity bootstrap.** Resample the test rows 2,000 times with a fixed generator. Use the same rows for both arms in each resample.
- **Holm.** Holm's step-down correction is applied within each task across the primary comparisons. It is applied separately to the seed p-values and the bootstrap p-values.
- **Labels.** These are the only words used for results:
  - "difference": both Holm-adjusted p-values are below 0.05, and the seed estimate and the bootstrap estimate have the same sign.
  - "equivalent": both 90% intervals lie strictly inside ±δ. This is unadjusted, per comparison.
  - "no detectable difference": neither of the above. It means the data cannot separate the arms. It does not mean the arms are the same.

## 5. Candidates

Parameter counts are totals at depth 3, read from [reports/stageA_results.md](reports/stageA_results.md). The feature encoder (66,368) and the output head (65) are the same in every graph model ([prereg/addendum.md](prereg/addendum.md) §7). Parameter counts are not matched across models.

| Candidate | What it does | Uses relation types | Uses attention | Parameters (total) |
|---|---|---|---|---|
| SHARE (B = 10) | Per-relation weights W_r = Σ_b a_rb V_b from 10 shared basis matrices; one shared attention vector, softmax over all incoming neighbours | yes (through the basis coefficients) | yes, relation-blind | 203,077 |
| RGCN | Per-relation weights from 10 basis matrices; mean over neighbours | yes | no | 202,693 |
| RGAT | Per-relation weights with additive attention; softmax across all incoming relations | yes | yes, per relation | 214,213 |
| GAT | One weight matrix and one attention vector for all edges | no | yes | 91,585 |
| GraphSAGE | One weight matrix, mean aggregator | no | no | 91,201 |
| SHARE, no edges | Zero hops: sees only the trial's own row (encoder + head) | no | no | 203,077 (graph layers unused) |
| SHARE, cohort shuffle | SHARE on edges whose parent ends are permuted only among rows with the same timestamp, so every node keeps the same number of visible edges at every time | yes | yes | 203,077 |
| SHARE, global shuffle (sensitivity only) | Parent ends permuted across the whole FK; does not keep neighbourhood sizes | yes | yes | 203,077 |
| LightGBM snapshot | Gradient-boosted trees on the `studies` row's features at the prediction time | no graph | no | not applicable |
| LightGBM snapshot + aggregates | Adds, for each of the 10 edge types into `studies`, the count and the mean and SD of each numeric column over visible neighbours (one hop) | per edge type, as separate columns | no | not applicable |

The five graph layers are ported from Temporal-SHARE; see [PORTS.md](PORTS.md).

## 6. Stage A results (test split)

These are copied from [reports/stageA_results.md](reports/stageA_results.md): code commit `c40d771`, 190 of 190 fits ([reports/stageA_run_notes.md](reports/stageA_run_notes.md)). Values are means over seeds with 95% t-intervals.

**study-outcome** (ROC-AUC, higher is better; 825 test rows)

| Arm | Seeds | Mean | 95% interval | SD |
|---|---|---|---|---|
| SHARE | 10 | 0.7126 | [0.7070, 0.7182] | 0.0078 |
| RGCN | 10 | 0.7066 | [0.7025, 0.7107] | 0.0058 |
| RGAT | 10 | 0.7098 | [0.7058, 0.7138] | 0.0056 |
| GAT | 10 | 0.7095 | [0.7045, 0.7146] | 0.0071 |
| GraphSAGE | 10 | 0.7026 | [0.6981, 0.7072] | 0.0064 |
| SHARE, no edges | 10 | 0.6927 | [0.6882, 0.6972] | 0.0063 |
| SHARE, cohort shuffle | 10 | 0.6837 | [0.6764, 0.6909] | 0.0101 |
| SHARE, global shuffle | 5 | 0.6702 | [0.6612, 0.6791] | 0.0072 |
| LightGBM snapshot | 10 | 0.7037 | [0.6995, 0.7079] | 0.0059 |
| LightGBM snapshot + aggregates | 10 | 0.7019 | [0.6974, 0.7064] | 0.0063 |

**study-adverse** (NMAE, lower is better; 3,098 test rows)

| Arm | Seeds | Mean | 95% interval | SD |
|---|---|---|---|---|
| SHARE | 10 | 0.1432 | [0.1423, 0.1441] | 0.0013 |
| RGCN | 10 | 0.1411 | [0.1397, 0.1426] | 0.0020 |
| RGAT | 10 | 0.1435 | [0.1425, 0.1445] | 0.0014 |
| GAT | 10 | 0.1426 | [0.1418, 0.1434] | 0.0011 |
| GraphSAGE | 10 | 0.1410 | [0.1400, 0.1421] | 0.0015 |
| SHARE, no edges | 10 | 0.1528 | [0.1523, 0.1532] | 0.0006 |
| SHARE, cohort shuffle | 10 | 0.1498 | [0.1490, 0.1506] | 0.0011 |
| SHARE, global shuffle | 5 | 0.1556 | [0.1533, 0.1579] | 0.0018 |
| LightGBM snapshot | 10 | 0.1280 | [0.1261, 0.1298] | 0.0026 |
| LightGBM snapshot + aggregates | 10 | 0.1214 | [0.1208, 0.1220] | 0.0008 |

**Pre-registered comparisons** (positive = A better). "Seed" is the paired seed estimate with its 95% interval. "Boot" is the bootstrap 95% interval.

| # | A vs B | study-outcome: seed [95%]; boot [95%] | Label | study-adverse: seed [95%]; boot [95%] | Label |
|---|---|---|---|---|---|
| 1 | SHARE vs RGCN | +0.0060 [+0.0008, +0.0112]; [+0.0001, +0.0122] | no detectable difference | −0.0020 [−0.0039, −0.0002]; [−0.0046, +0.0002] | no detectable difference |
| 2 | SHARE vs RGAT | +0.0028 [−0.0028, +0.0085]; [−0.0003, +0.0064] | equivalent | +0.0004 [−0.0008, +0.0015]; [−0.0004, +0.0012] | equivalent |
| 3 | SHARE vs SHARE, cohort shuffle | +0.0289 [+0.0212, +0.0367]; [+0.0105, +0.0484] | difference, in A's favour | +0.0067 [+0.0059, +0.0074]; [+0.0045, +0.0089] | difference, in A's favour |
| 4 | SHARE vs SHARE, no edges | +0.0200 [+0.0115, +0.0284]; [+0.0009, +0.0412] | no detectable difference | +0.0096 [+0.0086, +0.0106]; [+0.0073, +0.0119] | difference, in A's favour |
| 5 | SHARE vs LightGBM snapshot + aggregates | +0.0107 [+0.0049, +0.0165]; [−0.0102, +0.0331] | no detectable difference | −0.0218 [−0.0225, −0.0210]; [−0.0341, −0.0110] | difference, in B's favour |
| 6 | RGAT vs RGCN | +0.0032 [−0.0016, +0.0080]; [−0.0024, +0.0089] | equivalent | −0.0024 [−0.0041, −0.0007]; [−0.0054, +0.0003] | no detectable difference |

GAT and GraphSAGE were exploratory arms. They get intervals and unadjusted p-values but no label. Their comparisons are in [reports/stageA_results.md](reports/stageA_results.md) and in section 8 below.

## 7. Basis-count sweep (test split)

**Question.** SHARE builds each relation's weight from B shared basis matrices, and Stage A fixed B = 10. How does the test metric depend on B? And how does SHARE compare with one free weight matrix per directed edge type? ([prereg/addendum_sweep.md](prereg/addendum_sweep.md) §1)

**Arms.**
- B = 1, 2, 4, 8 and 30 were fit new, 10 seeds each per task.
- B = 30 means 30 independent 64 × 64 matrices, one per directed edge type, with no basis.
- B = 10 reuses the 10 Stage A records per task.
- All other settings are as in Stage A.
- The results come from [reports/sweep_results_study-outcome.md](reports/sweep_results_study-outcome.md) and [reports/sweep_results_study-adverse.md](reports/sweep_results_study-adverse.md). The code commit is `5ccdb95` and the records were made at `74b6569`.

**Means per arm** (10 seeds each, 95% t-interval):

| Arm | Parameters (total) | study-outcome ROC-AUC | study-adverse NMAE |
|---|---|---|---|
| B = 1 | 91,675 | 0.7098 [0.7072, 0.7125] | 0.1441 [0.1429, 0.1453] |
| B = 2 | 104,053 | 0.7110 [0.7070, 0.7151] | 0.1440 [0.1426, 0.1455] |
| B = 4 | 128,809 | 0.7097 [0.7068, 0.7127] | 0.1446 [0.1425, 0.1467] |
| B = 8 | 178,321 | 0.7106 [0.7071, 0.7141] | 0.1423 [0.1412, 0.1435] |
| B = 10 (Stage A records) | 203,077 | 0.7126 [0.7070, 0.7182] | 0.1432 [0.1423, 0.1441] |
| B = 30 (free per relation) | 447,937 | 0.7132 [0.7105, 0.7159] | 0.1432 [0.1410, 0.1455] |

**Primary comparisons** (positive = A better; Holm across these three, per task):

| # | A vs B | study-outcome: seed [95%]; boot [95%] | Label | study-adverse: seed [95%]; boot [95%] | Label |
|---|---|---|---|---|---|
| 1 | B = 10 vs B = 30 | −0.0006 [−0.0062, +0.0051]; [−0.0057, +0.0049] | equivalent | +0.0001 [−0.0024, +0.0025]; [−0.0009, +0.0010] | no detectable difference |
| 2 | B = 4 vs B = 30 | −0.0035 [−0.0082, +0.0013]; [−0.0095, +0.0030] | equivalent | −0.0014 [−0.0045, +0.0018]; [−0.0020, −0.0007] | no detectable difference |
| 3 | B = 1 vs B = 30 | −0.0033 [−0.0072, +0.0005]; [−0.0108, +0.0043] | equivalent | −0.0009 [−0.0032, +0.0015]; [−0.0015, −0.0002] | no detectable difference |

On study-adverse, comparisons 2 and 3 have bootstrap Holm p-values of 0.0030 and 0.0300, in B = 30's favour. Their seed Holm p-values are both 1.0000. A "difference" needs both, so the label is "no detectable difference".

**Curve shape**, by the fixed descriptive rule of §9. It describes the seed means and is not a test.
- study-outcome: **flat** (max − min of the seed means is below δ).
- study-adverse: **plateau**.

**Figures.**
- study-outcome: [metric against B](reports/sweep_study-outcome_by_B.svg) and [metric against parameters](reports/sweep_study-outcome_by_params.svg).
- study-adverse: [metric against B](reports/sweep_study-adverse_by_B.svg) and [metric against parameters](reports/sweep_study-adverse_by_params.svg).

**Parameters.** B = 10 has 244,860 fewer parameters than B = 30, which is 64% of B = 30's graph-layer parameters (§10).

**Cost per arm** (mean over seeds; seconds per fit / epochs run / peak memory in GB):

| Arm | study-outcome | study-adverse |
|---|---|---|
| B = 1 | 132 / 11.8 / 10.85 | 443 / 12.8 / 11.30 |
| B = 2 | 123 / 11.0 / 10.94 | 474 / 13.8 / 11.37 |
| B = 4 | 127 / 11.3 / 10.88 | 498 / 14.5 / 11.19 |
| B = 8 | 126 / 11.2 / 10.98 | 513 / 14.9 / 11.36 |
| B = 10 (Stage A) | 127 / 11.5 / 14.44 | 482 / 14.1 / 14.97 |
| B = 30 | 122 / 10.8 / 10.78 | 438 / 12.7 / 11.63 |

**Disclosure (§5.1).** Every arm except B = 10 was rescaled at initialisation, so that each layer's overall variance of W_r matches B = 10. Per-relation starting scales still differ between the basis path and the free path. Every comparison with an arm other than B = 10 includes that difference.

**The pre-written reading (§10), applied per task:**
- **study-outcome, comparison 1 "equivalent":** "Sharing at B = 10 costs no accuracy beyond ±δ on this task, with 64% fewer graph-layer parameters."
- **study-outcome, B = 1 "equivalent" to B = 30:** "B = 1 keeps one scalar gain per relation. Beyond that, 30 separate matrices add no detectable accuracy within ±δ on this task."
- **study-adverse, "no detectable difference" in all three:** "The sweep does not separate the arms on this task. No claim about the cost or benefit of sharing is made." For comparison 1 alone: "The sweep cannot say whether sharing at B = 10 costs accuracy on this task."
- **No rel-trial-wide statement.** §10 allows a statement about rel-trial only when both tasks give the same label. Here the labels differ, so no statement about rel-trial as a whole is made.

The run is logged in [reports/sweep_run_notes.md](reports/sweep_run_notes.md), including one fit that was refused before it started and then rerun unchanged.

## 8. Why the architectures do not separate on this dataset

Each reason is tagged:
- **[tested]**: a result in this repo shows it.
- **[supported]**: results are consistent with it, but it was not isolated.
- **[hypothesis]**: untested.

GAT and GraphSAGE comparisons are exploratory. They are unadjusted, carry no label, and are never primary.

**Reasons that apply to all models.**
- **Edges matter on this dataset.** Real edges beat the cohort shuffle on both tasks ("difference"). SHARE beat no edges on study-adverse ("difference"), but not on study-outcome ("no detectable difference"). [tested]
- **Little for relation-specific weights to use.** Three facts point this way:
  - 10 of 15 FKs point into `studies`.
  - `facilities_studies` carries about half of the sampled edges.
  - Only 20 of 30 edge types carry any sampled edge for validation trials.

  On study-outcome, B = 1 (one scalar gain per relation) was "equivalent" to 30 free matrices. [supported] That the hub structure is the cause was not isolated. [hypothesis]
- **study-outcome is weak evidence for any null.** It has only 825 test rows. The model-vs-model bootstrap 95% intervals have half-widths of about 0.003 to 0.011. The controls' intervals are wider, about ±0.02 for SHARE vs no edges. Differences smaller than these widths cannot be detected there. [supported by the interval widths in §6 and §7]
- **Much of the usable signal is first-order neighbour statistics.** LightGBM with one-hop aggregates beat SHARE on study-adverse ("difference", −0.0218). On study-outcome the result was "no detectable difference". [supported]
- **Neighbour table identifies the relation.** Each table has its own input map, and each pair of tables is linked by at most one FK. So a relation-blind model can still tell neighbours of different relations apart. [hypothesis] The planted-graph control's comparison P5 is meant to test this on synthetic data. It compares relation-aware with relation-blind models, using one input map per table as in Stage A. It has not been run (section 10).

**Per candidate.**

- **SHARE (B = 10).**
  - What it did: 0.7126 on study-outcome and 0.1432 on study-adverse. Against RGCN, "no detectable difference" on both tasks. Against RGAT, "equivalent" on both tasks.
  - Why it did not beat RGCN or RGAT: all three see the same features and neighbours. They differ only in how relations are weighted, and the sweep shows little gain from relation-specific weights on study-outcome. [supported]
  - What a SHARE advantage would look like: "difference, in A's favour" on comparison 1 or 2. That needs both Holm-adjusted p below 0.05. On study-outcome vs RGCN, the seed Holm p was 0.0878 and the bootstrap Holm p was 0.2149.
- **RGCN.**
  - What it did: 0.7066 / 0.1411. Against SHARE, "no detectable difference" on both tasks. Against RGAT (comparison 6), "equivalent" on study-outcome and "no detectable difference" on study-adverse.
  - Why: the same reasons as SHARE. Mean aggregation without attention loses nothing detectable here. [supported] Attention may add little when one relation dominates the sampled edges. [hypothesis]
  - What an advantage would look like: "difference" in RGCN's favour on comparison 1 or 6.
- **RGAT.**
  - What it did: 0.7098 / 0.1435. "Equivalent" to SHARE on both tasks.
  - Why: per-relation attention and per-relation weights add no detectable accuracy over SHARE's shared attention on this data. [tested, as the "equivalent" label] Why they add nothing is not tested. [hypothesis]
  - What an advantage would look like: "difference" in RGAT's favour on comparison 2 or 6.
- **GAT (relation-blind; exploratory).**
  - What it did: 0.7095 / 0.1426. Against SHARE: −0.0031 [−0.0107, +0.0046] on study-outcome and +0.0006 [−0.0008, +0.0019] on study-adverse. The intervals include 0 on both tasks, with about 45% of SHARE's parameters.
  - Why it kept up without relation types: per-table input maps may already carry relation identity. [hypothesis; the planted control's P5 is the test]
  - What an advantage would look like: an interval wholly above 0 against SHARE, RGCN or RGAT. As an exploratory arm, it could not get a label.
- **GraphSAGE (relation-blind; exploratory).**
  - What it did: 0.7026 / 0.1410. Against SHARE: −0.0100 [−0.0171, −0.0028] on study-outcome, i.e. SHARE ahead. On study-adverse: +0.0021 [+0.0014, +0.0028], i.e. GraphSAGE ahead. Both are unadjusted, with no label. So the relation-blind models did not match or beat SHARE on both tasks: GraphSAGE was behind on study-outcome and ahead on study-adverse. [tested, exploratory]
  - Why it led on study-adverse: mean aggregation is close to the neighbour averages that helped LightGBM there. [hypothesis]
  - What an advantage would look like: intervals above 0 against the relation-aware models on both tasks, confirmed in a pre-registered comparison.
- **SHARE, no edges.**
  - What it did: 0.6927 / 0.1528. It was below SHARE with edges on both tasks. That is a "difference" on study-adverse and "no detectable difference" on study-outcome. Its bootstrap interval was [+0.0009, +0.0412], with a bootstrap Holm p of 0.2149.
  - Why: the neighbourhood adds information beyond the trial's own row. [tested on study-adverse] On study-outcome, the 825 test rows leave the bootstrap too wide to confirm it. [supported]
- **SHARE, cohort shuffle.**
  - What it did: 0.6837 / 0.1498. Below real edges on both tasks ("difference").
  - Why: which neighbour a trial is linked to matters, not only how many neighbours it has, because the shuffle keeps neighbourhood sizes. [tested]
- **LightGBM snapshot + aggregates.**
  - What it did: 0.7019 / 0.1214. It was the best arm on study-adverse ("difference" against SHARE, in LightGBM's favour). Against SHARE on study-outcome, "no detectable difference".
  - Why it beat the graph models on study-adverse: exact one-hop counts and averages over every visible neighbour capture the signal. The graph models sample 10 neighbours per hop and learn from them. [hypothesis] That one-hop statistics carry much of the signal is [supported] by this result.
  - What a graph-model advantage would look like: "difference, in A's favour" on comparison 5.

## 9. What this does not show

- It does not show that SHARE is better than RGCN, RGAT, GAT or GraphSAGE. No pre-registered comparison found a difference in SHARE's favour against another encoder.
- It does not generalise beyond rel-trial and these two tasks.
- On study-adverse, the sweep is inconclusive: every primary comparison is "no detectable difference".
- "No detectable difference" never means the arms are the same.
- Every mechanism in section 8 tagged [hypothesis] is untested.

## 10. Status and next steps

- **Done:** Stage A (190 fits) and the basis-count sweep (100 new fits).
- **Pending: planted-graph positive control.** This is a synthetic graph with a known rule. It checks whether this pipeline can detect a SHARE advantage or a per-relation advantage when one exists, and it includes comparison P5 (section 8). Its addendum is a draft on branch `planted` and is not locked. Its gate fits must be rerun on the revised generator before the lock.
- **Pending, gated: optional AdventureWorks side test.** Not started. New-dataset work was put on hold on 2026-12-23.
- Nothing else is planned.

## 11. How to reproduce

From the repository root. The commands are read from the module docstrings and [prereg/addendum_sweep.md](prereg/addendum_sweep.md) §2.

```
python3.11 -m venv .venv && .venv/bin/pip install -r requirements.lock
.venv/bin/python -m pytest tests            # pyproject.toml sets pythonpath = src, tests
```

The `spatial` package is not installed, so module commands need `PYTHONPATH=src`. Graph runners refuse to start unless all of these hold:
- the right lock file holds the sha256 of its committed addendum;
- the git tree is clean;
- `git diff --name-only <code commit>..HEAD` lists only `prereg/`.

The current `testing` HEAD has later commits outside `prereg/`. So rerun each stage from a checkout of the commit recorded in its records: `da09ef4` for Stage A and `74b6569` for the sweep.

**Stage A** ([prereg/addendum.md](prereg/addendum.md), lock `prereg/LOCK`):
```
PYTHONPATH=src caffeinate -i .venv/bin/python -m spatial.runner          # run or resume all 190 fits into runs/stageA/
PYTHONPATH=src .venv/bin/python -m spatial.runner --list                 # print the design, run nothing
PYTHONPATH=src .venv/bin/python -m spatial.analysis                      # writes reports/stageA_results.md and .json
```

**Basis-count sweep** ([prereg/addendum_sweep.md](prereg/addendum_sweep.md), lock `prereg/LOCK_sweep`):
```
PYTHONPATH=src caffeinate -i .venv/bin/python -m spatial.sweep_runner --part 1   # reproduction gate, then 50 study-outcome fits
PYTHONPATH=src .venv/bin/python -m spatial.sweep_analysis --task study-outcome
PYTHONPATH=src caffeinate -i .venv/bin/python -m spatial.sweep_runner --part 2   # 50 study-adverse fits
PYTHONPATH=src .venv/bin/python -m spatial.sweep_analysis --task study-adverse
```

Each lock file is written by the study owner, never by code. Run outputs go to `runs/`, which is not committed.
