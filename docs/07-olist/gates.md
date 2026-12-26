# Admissibility gate (Olist, validation only)

Written by `scripts/07-olist/run_olist.py --gate-report`. SHARE seeds 0, 1, 2 on real edges and with the day-cohort shuffle, fanouts [10, 5, 3, 3, 3]; LightGBM + aggregates, seed 0. Metric: validation ROC-AUC. SD: sample SD over the seeds. No test label is read; test rows are only counted.

**Rule.** A task passes if (a) real - shuffle > 2 x the larger seed SD, it has at least 2,000 test rows, and at least 150 positives in train and in validation. Criterion (b) of AdventureWorks, |LightGBM - real| > 2 x the real-edge SD, is reported and does not gate.

The shuffle also hides some rows from a seed, including items on its own order; see [shuffle.md](shuffle.md).

## O1

Graph fits ran on cuda.

| Arm | Seed 0 | Seed 1 | Seed 2 | Mean | SD |
|---|---|---|---|---|---|
| SHARE, real edges | 0.7513 | 0.7543 | 0.7559 | 0.7538 | 0.0023 |
| SHARE, day-cohort shuffle | 0.5608 | 0.5766 | 0.5755 | 0.5710 | 0.0088 |
| LightGBM snapshot + aggregates | 0.6688 | | | 0.6688 | one fit |

- (a) real - shuffle = +0.1829, threshold 0.0176.
- (b), not gating: LightGBM - real = -0.0851, threshold 0.0046: met.
- Test rows: 12,507. Positives: train 5,890, validation 1,000.
- **passed**

## O2

Graph fits ran on cuda.

| Arm | Seed 0 | Seed 1 | Seed 2 | Mean | SD |
|---|---|---|---|---|---|
| SHARE, real edges | 0.6227 | 0.6248 | 0.6294 | 0.6256 | 0.0034 |
| SHARE, day-cohort shuffle | 0.5320 | 0.5410 | 0.5400 | 0.5377 | 0.0050 |
| LightGBM snapshot + aggregates | 0.6053 | | | 0.6053 | one fit |

- (a) real - shuffle = +0.0879, threshold 0.0099.
- (b), not gating: LightGBM - real = -0.0203, threshold 0.0069: met.
- Test rows: 12,751. Positives: train 10,707, validation 2,370.
- **passed**

## Summary

| Task | (a) gap vs threshold | Verdict |
|---|---|---|
| O1 | +0.1829 vs 0.0176 | passed |
| O2 | +0.0879 vs 0.0099 | passed |
