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

Not run yet. `run_scg.py --gate-report` replaces this line with the results table.
