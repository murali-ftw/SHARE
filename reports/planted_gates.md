# Planted control: gates and generator-change log (B5, B6)

Validation split only. No test labels exist on disk for planted data until prereg/LOCK_planted is
written; every fit here is `with_test=False`. Metric: NMAE (lower is better), denominator = the train-period
target SD (RelBench convention).

## Gate definitions (written before any planted fit was run)

Units for gates: generator seed 0, model seeds 0 and 1. "SD" = sample SD over the two model seeds.

- **G1 oracle.** Non-null cells: oracle NMAE at least 0.20 below predict-the-train-mean. Null cell: oracle equals
  predict-the-mean (no signal).
- **G2 row-oracle (learnability ceiling).** Rule applied to the rows a depth-2 model can see (the sampler's
  fanout-10 draw per relation): within 0.02 of the oracle in every cell.
- **G3 shuffle.** Every non-null cell: mean(SHARE cohort-shuffled) - mean(SHARE real) > 2 x the larger of the
  two arms' SDs.
- **G4 null.** Null cell: SHARE real does not beat SHARE no-edge by more than 2 x the larger SD + 0.005.
- **G5 learnability.** Every non-null cell: SHARE real closes at least half of the gap between SHARE no-edge
  and the row-oracle: (none - real) / (none - row_oracle) >= 0.5.
- **G6 smallest detectable difference.** SDD = 2.8 x sqrt(2) x SD(SHARE real) / sqrt(6) (paired difference
  of two arms over 3 generator seeds x 2 model seeds, 80% power at two-sided 5%, independent errors assumed).
  Gate: SDD <= delta, with delta = 0.10 x (none - row_oracle) for the cell (the draft addendum's delta).

Anti-tuning rule (B6): generator parameters change only to make a failing gate pass; every change is logged
below with the gate it was for, before and after. Model and training settings are never changed.

## Generator parameters at the start of B5

From the Phase 2 approval: 2,500 nodes, 300,000 rows over R relation tables, 8 features per row, row
noise SIGMA_ROW = 1 around a per-(node, relation) latent, oracle share RHO = 0.5, heavy skew ratio 50,
K = 3 shared patterns, row times on a 10-day grid, depth 2. R = 30 (60 directed edge types).

## Results (validation; generator seed 0; SHARE B = 10, depth 2, shared map on; model seeds 0, 1)

Mean (SD over the two model seeds). "G3 diff / 2xSD" = mean(shuffled) - mean(real) against the threshold.
"G5 share closed" = (none - real) / (none - row-oracle). delta = 0.10 x (none - row-oracle).

| cell | oracle | row-oracle | mean-pred | real | shuffled | none | G3 diff / 2xSD | G5 share closed | delta | SDD | G6 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| R30_uniform_shared_g0 | 0.5710 | 0.5710 | 0.8663 | 0.6648 (0.0053) | 0.7852 (0.0174) | 0.8666 (0.0001) | 0.1205 / 0.0347 | 0.683 | 0.02956 | 0.0085 | pass |
| R30_uniform_distinct_g0 | 0.5652 | 0.5652 | 0.8746 | 0.6698 (0.0021) | 0.7971 (0.0043) | 0.8650 (0.0004) | 0.1274 / 0.0086 | 0.651 | 0.02999 | 0.0034 | pass |
| R30_heavy_shared_g0 | 0.5701 | 0.5710 | 0.9279 | 0.6742 (0.0032) | 0.8301 (0.0047) | 0.9206 (0.0010) | 0.1559 / 0.0094 | 0.705 | 0.03496 | 0.0052 | pass |
| R30_heavy_distinct_g0 | 0.5542 | 0.5552 | 0.8971 | 0.6677 (0.0017) | 0.7843 (0.0081) | 0.8889 (0.0037) | 0.1166 / 0.0162 | 0.663 | 0.03337 | 0.0028 | pass |
| R30_heavy_null_g0 | 0.7882 | 0.7882 | 0.7883 | 0.7883 (0.0000) | 0.7883 (0.0000) | 0.7883 (0.0000) | -0.0000 / 0.0000 | nan | 0.00001 | 0.0000 | pass |


| gate | result |
|---|---|
| G1 oracle | pass: oracle 0.554 to 0.571 vs predict-the-mean 0.866 to 0.928 (gap >= 0.29) in the four signal cells; null cell oracle 0.7882 = predict-the-mean 0.7883 |
| G2 row-oracle | pass: within 0.001 of the oracle in every cell (fanout 10 sees almost all of a node's rows: about 4 per relation per node in uniform cells) |
| G3 shuffle | pass in all four signal cells (smallest margin: uniform shared, 0.1205 vs threshold 0.0347) |
| G4 null | pass: real - none = -0.000006 NMAE (threshold 0.005) |
| G5 learnability | pass: 0.651 to 0.705 of the gap closed (threshold 0.5) |
| G6 smallest detectable difference | pass in the four signal cells (SDD 0.003 to 0.009 vs delta 0.030 to 0.035) |

All gates passed with the generator as approved; no generator parameter was changed.

**delta in the null cell is degenerate.** There, none - row-oracle = 0.0000 and delta = 0.00001 NMAE, so the
draft rule cannot serve P4 ("no arm beats no-edge by more than delta"). Not a gate failure (G6 is trivially met,
SD 0), and not fixable by a generator change within the anti-tuning rule. Decision for Murali: e.g. P4 uses the
delta of the matched heavy signal cell (heavy distinct 0.0334 or heavy shared 0.0350), or a fixed 0.005.

**Null cell fits learn nothing.** SHARE real, shuffled and no-edge all stop at the patience limit (5 epochs)
at 0.7883, the predict-the-mean value.

## Diagnostic: relation-aware vs relation-blind, distinct regime (validation, generator seed 0)

| cell | model | shared map | val NMAE s0, s1 | mean |
 | shared map | val NMAE s0, s1 | mean |
|---|---|---|---|---|
| R30_uniform_distinct_g0 | share | True | 0.6712, 0.6683 | 0.6698 |
| R30_uniform_distinct_g0 | share | False | 0.6672, 0.6629 | 0.6650 |
| R30_uniform_distinct_g0 | rgcn | True | 0.5973, 0.5959 | 0.5966 |
| R30_uniform_distinct_g0 | rgcn | False | 0.5898, 0.5854 | 0.5876 |
| R30_uniform_distinct_g0 | gat | True | 0.8359, 0.8412 | 0.8386 |
| R30_uniform_distinct_g0 | gat | False | 0.6579, 0.6562 | 0.6570 |
| R30_uniform_distinct_g0 | sage | True | 0.8589, 0.8583 | 0.8586 |
| R30_uniform_distinct_g0 | sage | False | 0.6527, 0.6542 | 0.6535 |
| R30_heavy_distinct_g0 | share | True | 0.6690, 0.6665 | 0.6677 |
| R30_heavy_distinct_g0 | share | False | 0.6575, 0.6524 | 0.6549 |
| R30_heavy_distinct_g0 | rgcn | True | 0.5907, 0.5889 | 0.5898 |
| R30_heavy_distinct_g0 | rgcn | False | 0.5718, 0.5726 | 0.5722 |
| R30_heavy_distinct_g0 | gat | True | 0.8399, 0.8450 | 0.8425 |
| R30_heavy_distinct_g0 | gat | False | 0.6544, 0.6535 | 0.6540 |
| R30_heavy_distinct_g0 | sage | True | 0.8541, 0.8615 | 0.8578 |
| R30_heavy_distinct_g0 | sage | False | 0.6492, 0.6399 | 0.6446 |


With the shared relation feature map, the relation-blind models (GAT, GraphSAGE) stay near SHARE no-edge
(0.84 to 0.86 vs 0.865 / 0.889); with one map per table (the Stage A encoder) they reach 0.64 to 0.66, level with
SHARE. So the per-table encoder lets a relation-blind model separate relations, as the confound note said; the
relation-aware vs relation-blind contrast exists only with the shared map. Validation diagnostics only; no claim
about which model is better.

## Generator property found during B5 (logged, not changed)

The nodes' noise features f0..f2 are unique per node and constant over time, and the target has a persistent
per-node part (the latent z), so a model can learn part of a node's target from its earlier labels without
edges. R30 heavy distinct g0, validation: LightGBM snapshot (f0..f2 and age only) NMAE 0.750 vs predict-the-mean
0.897; the gain is all on f0..f2; permuting f0..f2 across validation nodes gives 1.032; corr(y day 700,
y day 800) = 0.563. SHARE no-edge does not exploit it (0.889), but tree models do. It narrows the no-edge gap
for LightGBM only. No gate failed because of it, so it stays (B6). Option for Murali before the lock: drop f0..f2.

## Predict-the-mean above 0.80

For a normal target, MAE of the mean = 0.798 SD; the validation-period SD (1.51 to 1.64) exceeds the
train-period SD used as the NMAE denominator (1.40 to 1.43), because nodes accumulate rows over time, so fewer
relation terms are 0 at day 800; hence 0.87 to 0.93.

| cell | target SD train period | target SD validation period |
|---|---|---|
| R30 uniform shared | 1.397 | 1.512 |
| R30 uniform distinct | 1.414 | 1.552 |
| R30 heavy shared | 1.412 | 1.641 |
| R30 heavy distinct | 1.429 | 1.616 |
| R30 heavy null | 1.009 | 0.991 |

## Generator-change log

1. **2026-12-23, after the first gate run: nodes' fixed noise features f0..f2 removed.** Reason: found in
   review (node identity via fixed features), not from model comparisons. f0..f2 were unique per node and
   constant over time, so with the persistent per-node part of the target a model could learn a node's target
   from its earlier labels without edges (LightGBM snapshot 0.750 vs predict-the-mean 0.897, above). Change: the
   nodes table carries one constant column `const` = 1.0; the f0..f2 random draw is kept and discarded, so every
   relation row, direction, scale and target is bit-identical to the first run
   (`tests/test_planted.py::test_relation_rows_and_target_unchanged_by_the_node_feature_fix`). Not made to pass
   a gate: every gate had passed. The results above are therefore from the generator **before** this change.

## Gate added in review (2026-12-23)

- **G7 no node identity.** Every cell: mean(LightGBM snapshot, no edges) must not beat predict-the-mean by more
  than the cell's delta: mean_pred - lgbm_snapshot <= delta_cell. In the null cell the tolerance is the smallest
  delta among the four signal cells (the null cell's own delta is degenerate). First run, for reference only
  (generator before the change, one fit): R30 heavy distinct 0.8971 - 0.7504 = 0.147 > 0.0334, so G7 would have
  failed there.

## Rerun (pending)

The 69 gate and diagnostic fits plus 10 LightGBM snapshot fits (plans `gates2`, `diag2`) are rerun with the
fixed generator only after the basis-count sweep has finished (both parts done); the runner refuses earlier
(exit 7). Then `python -m spatial.planted_runner gates --plan gates2` gives G1 to G7, and this file is updated.
