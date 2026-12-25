# Admissibility gate (SupplyGraph, validation only)

Written by `scripts/06-supplygraph/run_scg.py`. Per task T1-T5: SHARE on real edges, SHARE with no edges, and LightGBM with
neighbour aggregates, seeds 0-9 (150 fits). Metric on validation: ROC-AUC for T1 and T2 (higher is better), NMAE = MAE /
mean actual value of the validation rows, in original units, for T3-T5 (lower is better). SD = sample SD over the ten seeds
(ddof 1). No test value is read.

## Rule

A task passes if both hold, and the test split has at least 2,000 rows (2,160 by the split definition):

- (a) SHARE on real edges beats SHARE with no edges by more than 2 x the larger of the two seed SDs. "Beats" means a higher
  AUC for T1 and T2 and a lower NMAE for T3-T5.
- (b) |LightGBM + aggregates mean - SHARE real mean| > 2 x the SD of SHARE real.

A task that does not pass leaves the plan and no test number is opened for it. If (a) fails, the result is inconclusive, not
evidence of no signal.

## Why the shuffled arm is not used in the gate

AdventureWorks compared real with shuffled edges in (a). On SCG, 88% of product pairs are linked in some family, so
shuffling barely changes the graph, and a small real-minus-shuffled gap would not show that the graph is unhelpful. The
shuffled arm is kept in the main run. Limit of the rule used here: passing (a) shows that same-day information from other
products helps SHARE, not that the specific supply-chain links matter.

## Results

| task | metric | SHARE real, mean (SD) | SHARE no edges, mean (SD) | LightGBM + agg, mean (SD) | (a) gap vs threshold | (b) gap vs threshold | verdict |
|---|---|---|---|---|---|---|---|
| T1 | roc_auc | 0.9177 (0.0023) | 0.9197 (0.0052) | 0.9280 (0.0019) | -0.0020 vs 0.0104 | 0.0103 vs 0.0047 (LightGBM better) | gate not passed: seed noise exceeds the gap (inconclusive, not evidence of no signal) |
| T2 | roc_auc | 0.8063 (0.0056) | 0.7958 (0.0192) | 0.8141 (0.0039) | +0.0105 vs 0.0384 | 0.0078 vs 0.0111 (LightGBM better) | gate not passed: seed noise exceeds the gap (inconclusive, not evidence of no signal) |
| T3 | nmae | 0.6851 (0.0319) | 0.6316 (0.0089) | 0.6028 (0.0075) | -0.0535 vs 0.0638 | 0.0824 vs 0.0638 (LightGBM better) | gate not passed: seed noise exceeds the gap (inconclusive, not evidence of no signal) |
| T4 | nmae | 0.7654 (0.0584) | 0.6351 (0.0123) | 0.5980 (0.0047) | -0.1304 vs 0.1168 | 0.1675 vs 0.1168 (LightGBM better) | gate not passed: seed noise exceeds the gap (inconclusive, not evidence of no signal) |
| T5 | nmae | 0.5077 (0.0446) | 0.3805 (0.0203) | 0.3511 (0.0038) | -0.1272 vs 0.0891 | 0.1566 vs 0.0891 (LightGBM better) | gate not passed: seed noise exceeds the gap (inconclusive, not evidence of no signal) |
