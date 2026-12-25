# Tasks, comparisons and allowed claims

Scope: Stage A and the basis-count sweep on rel-trial. The rules here were fixed in locked addenda before any test number existed: [addendum.md](../prereg/addendum.md) and [addendum_sweep.md](../prereg/addendum_sweep.md).

Tags on interpretive sentences: **[tested]**, **[supported]**, **[hypothesis]**, as defined in [dataset.md](dataset.md). "Not in repo" means that no file in this repository records the value.

## 1. Tasks

| | study-outcome | study-adverse | Source |
|---|---|---|---|
| Predicted for | one `studies` row at a seed time | one `studies` row at a seed time | [schema.md](../reports/common/schema.md) |
| Target column | `outcome` | `num_of_adverse_events` | [schema.md](../reports/common/schema.md) |
| Type | binary classification | regression | [schema.md](../reports/common/schema.md) |
| Horizon | 365 days | 365 days | [schema.md](../reports/common/schema.md) |
| Metric | ROC-AUC, higher is better | NMAE (mean absolute error / training-label SD), lower is better | [addendum.md](../prereg/addendum.md) §3 |
| Train / validation / test rows | 11,994 / 960 / 825 | 43,335 / 3,596 / 3,098 | [addendum.md](../prereg/addendum.md) §3 |
| Equivalence margin δ | 0.01 ROC-AUC | 0.002 NMAE | [addendum.md](../prereg/addendum.md) §12.4 |

The exact label definitions (the queries that build the two targets) are not in repo; they come with RelBench. The reason for choosing these δ values is also not in repo.

**Splits.** Validation starts on 2020-01-01 and test on 2021-01-01 ([addendum.md](../prereg/addendum.md) §2). Validation is used for early stopping and for the gates. The test split opens in code only when a lock file holds the sha256 of its committed addendum ([lock.py](../src/spatial/lock.py)).

## 2. Admissibility gates

A task had to pass three gates before Stage A was locked. All of them read validation data only.

| Gate | Rule | Result | Source |
|---|---|---|---|
| G1, dataset size | At least about 20 directed edge types and at least 2 node-level tasks | 30 edge types, 7 node-level tasks: pass | [schema.md](../reports/common/schema.md) |
| G2, cost | Peak memory below 18 GB, and at most 90 minutes per fit at the 50-epoch cap | 12.96 GB, 29.4 minutes: pass | [gates_depth3.md](../reports/01-stage-a-rel-trial/gates_depth3.md) |
| G3, graph matters | (a) Real edges beat shuffled edges by more than 2 × the larger seed SD. (b) LightGBM with aggregates is not within 2 × the real-edge seed SD of SHARE | pass on both tasks | [gates_depth3.md](../reports/01-stage-a-rel-trial/gates_depth3.md) |

G3 at depth 3, SHARE, seeds 0 to 2, cohort shuffle. Source for every number: [gates_depth3.md](../reports/01-stage-a-rel-trial/gates_depth3.md).

| Task | (a) Real − shuffled | Threshold | (b) Gap to LightGBM + aggregates | Threshold | Direction of (b) |
|---|---|---|---|---|---|
| study-outcome | +0.0347 | 0.0097 | 0.0190 | 0.0025 | LightGBM worse than SHARE |
| study-adverse | +0.0041 | 0.0009 | 0.0286 | 0.0009 | LightGBM better than SHARE |

On study-adverse, part (b) passes because the tabular baseline is far better than SHARE. The rule asks only for a gap, not for its direction. The gate was kept as written, and the caveat was recorded before the lock ([addendum.md](../prereg/addendum.md) §14).

## 3. Primary comparisons

**Stage A**, six per task ([addendum.md](../prereg/addendum.md) §12):

| # | A vs B | What it asks |
|---|---|---|
| 1 | SHARE vs RGCN | Does shared attention differ from per-relation means? |
| 2 | SHARE vs RGAT | Does one shared attention vector differ from one per relation? |
| 3 | SHARE vs SHARE on cohort-shuffled edges | Does it matter which nodes are linked? |
| 4 | SHARE vs SHARE with no edges | Does the neighbourhood add signal? |
| 5 | SHARE vs LightGBM with neighbour aggregates | Does the graph model differ from one-hop statistics in a tree model? |
| 6 | RGAT vs RGCN | Do the two reference encoders differ? |

**Basis-count sweep**, three per task ([addendum_sweep.md](../prereg/addendum_sweep.md) §8):

| # | A vs B |
|---|---|
| 1 | SHARE with B = 10 vs B = 30 (free weights per relation) |
| 2 | SHARE with B = 4 vs B = 30 |
| 3 | SHARE with B = 1 vs B = 30 |

GAT, GraphSAGE, the global shuffle, the LightGBM snapshot, and the B = 2, B = 8 and B = 1 vs B = 10 comparisons are exploratory. They get unadjusted intervals and p-values, never a label ([addendum.md](../prereg/addendum.md) §13, [addendum_sweep.md](../prereg/addendum_sweep.md) §9).

## 4. Statistics

Source: [addendum.md](../prereg/addendum.md) §12. The sweep uses the same code ([addendum_sweep.md](../prereg/addendum_sweep.md) §8).

- **Sign.** Every difference is sign × (A − B), so a positive value means A did better.
- **Seed test.** Ten paired per-seed differences (seeds 0 to 9) give a t-interval and a paired t-test.
- **Entity bootstrap.** Test rows are resampled 2,000 times with a fixed generator. Both arms use the same rows in each resample. The interval is a percentile interval.
- **Holm.** Holm's correction is applied within each task at 0.05, across the six Stage A comparisons or the three sweep comparisons. It is applied separately to the seed p-values and to the bootstrap p-values. The two tasks are never pooled.

**Labels.**

| Label | Rule |
|---|---|
| "difference" | Both Holm-adjusted p-values are below 0.05 and both estimates have the same sign |
| "equivalent" | Both 90% intervals lie strictly inside ±δ. Unadjusted, per comparison |
| "no detectable difference" | Neither of the above. It does not mean the arms are the same |

**Power.** study-outcome has 825 test rows and was expected to be underpowered. The addendum estimated that AUC differences below about 0.02 would be unlikely to be detected, assuming a correlation of 0.8 between the arms' errors ([addendum.md](../prereg/addendum.md) §12.5).

## 5. Results by label

Numbers and intervals are in [stageA_results.md](../reports/01-stage-a-rel-trial/stageA_results.md), [sweep_results_study-outcome.md](../reports/02-basis-sweep/sweep_results_study-outcome.md) and [sweep_results_study-adverse.md](../reports/02-basis-sweep/sweep_results_study-adverse.md).

| Comparison | study-outcome | study-adverse |
|---|---|---|
| Stage A 1: SHARE vs RGCN | no detectable difference | no detectable difference |
| Stage A 2: SHARE vs RGAT | equivalent | equivalent |
| Stage A 3: SHARE vs cohort shuffle | difference, real edges ahead | difference, real edges ahead |
| Stage A 4: SHARE vs no edges | no detectable difference | difference, real edges ahead |
| Stage A 5: SHARE vs LightGBM + aggregates | no detectable difference | difference, LightGBM ahead |
| Stage A 6: RGAT vs RGCN | equivalent | no detectable difference |
| Sweep 1: B = 10 vs B = 30 | equivalent | no detectable difference |
| Sweep 2: B = 4 vs B = 30 | equivalent | no detectable difference |
| Sweep 3: B = 1 vs B = 30 | equivalent | no detectable difference |

## 6. Claims each phase allows

| Phase | Allowed | Not allowed |
|---|---|---|
| 01 Stage A | Per-task statements that repeat a label. SHARE and RGAT are equivalent within δ on each task. [tested] Which nodes are linked matters to SHARE on both tasks. [tested] LightGBM with aggregates beats SHARE on study-adverse. [tested] | An advantage for SHARE over any encoder. That SHARE and RGCN are the same. Anything beyond these two tasks |
| 02 Basis sweep | On study-outcome, B = 10 costs no accuracy beyond ±δ against free weights, with 64% fewer graph-layer parameters. [tested] | A statement about sharing on study-adverse, or about rel-trial as a whole, because the two tasks have different labels ([addendum_sweep.md](../prereg/addendum_sweep.md) §10) |
| 03 Planted control | None. Not locked, no test result | Any |
| 04 AdventureWorks | None. Draft addendum, not locked, no test result | Any |
| 05 Not run | None | Any |

**Standing limits.**
- Every sweep comparison with an arm other than B = 10 carries a disclosure: per-relation starting scales still differ between the basis path and the free path ([addendum_sweep.md](../prereg/addendum_sweep.md) §5.1).
- The reasons why the encoders do not separate were not isolated. Candidates are listed, with tags, in the [overview](00-overview/README.md).
