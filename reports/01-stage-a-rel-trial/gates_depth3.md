# Gates at the chosen depth, with the cohort-preserving shuffle (2026-12-22)

Successor to `reports/feasibility.md` (depth 2, global shuffle), which is kept unchanged. Validation split only; no test label read, no test metric computed. Decisions applied (user, 2026-12-22): run on this Mac; cohort-preserving shuffle is the primary shuffle, the original (global) shuffle a sensitivity row; G3 thresholds unchanged; depth chosen from edge-type coverage only (`reports/coverage.md`: depth 3); batch 512 and fanout 10 per layer frozen.

Cohort shuffle: within each FK, parent endpoints are permuted only among edge rows with the same edge timestamp, so every parent keeps, at every time t, the same number of incoming edges with timestamp <= t (tested on the real graph: `tests/test_leakage_real.py`, `tests/test_controls.py`). On the 200-seed leakage sample its subgraphs have exactly the real graph's size (7,081 vs 7,081 nodes for study-outcome), while 64.6% to 98.3% of endpoints change per FK.

## G2 at depth 3 (3 epochs, seed 0, real edges, fanout [10, 10, 10], batch 512)

| Task | Model | Load + build (s) | Seconds per epoch | Batches | Peak RSS (GB) | Parameters (total / graph layers) |
|---|---|---|---|---|---|---|
| study-adverse | rgat | 6.8 | 35.12 | 85 | 12.90 | 214,213 / 147,780 |
| study-adverse | rgcn | 6.8 | 25.53 | 85 | 12.86 | 202,693 / 136,260 |
| study-adverse | share | 6.7 | 33.87 | 85 | 12.65 | 203,077 / 136,644 |
| study-outcome | rgat | 6.6 | 11.34 | 24 | 12.96 | 214,213 / 147,780 |
| study-outcome | rgcn | 6.5 | 8.16 | 24 | 12.48 | 202,693 / 136,260 |
| study-outcome | share | 6.5 | 10.88 | 24 | 12.49 | 203,077 / 136,644 |
| eligibilities-adult (timing only) | share | 8.7 | 26.74 | 459 | 8.40 | 189,253 / 136,644 |
| site-success (timing only) | share | 6.8 | 74.30 | 296 | 12.20 | 203,077 / 136,644 |

Peak RSS 12.96 GB (< 18 required); upper-bound time per fit 29.4 min (<= 90 required). **G2 at depth 3: PASS.**
G3 fits at depth 3: peak RSS up to 18.04 GB, up to 67.5 s per epoch, 8 to 22 epochs run.

## Time ESTIMATE for the design proposed in the addendum draft

Per task: SHARE, RGCN, RGAT (real); SHARE cohort shuffle, no edges, global shuffle; GAT and GraphSAGE (real, exploratory). 8 configurations x 2 tasks x 3 seeds = 48 fits, one at a time. Upper bound = 50 epochs; typical = the mean number of epochs run by the depth-3 G3 fits of the same task and mode (real-mode mean for models without G3 fits).

| Task | Model | Mode | s / epoch | Fit, upper (min) | Fit, typical (min) |
|---|---|---|---|---|---|
| study-outcome | share | real | 10.9 | 9.2 | 2.2 |
| study-outcome | rgcn | real | 8.2 | 6.9 | 1.7 |
| study-outcome | rgat | real | 11.3 | 9.6 | 2.3 |
| study-outcome | share | shuffled_cohort | 11.0 | 9.2 | 1.8 |
| study-outcome | share | none | 0.1 | 0.2 | 0.1 |
| study-outcome | share | shuffled_global | 36.1 | 30.2 | 4.9 |
| study-outcome | gat | real | 8.2 (est.: RGCN's time) | 6.9 | 1.7 |
| study-outcome | sage | real | 8.2 (est.: RGCN's time) | 6.9 | 1.7 |
| study-adverse | share | real | 33.9 | 28.3 | 6.5 |
| study-adverse | rgcn | real | 25.5 | 21.4 | 4.9 |
| study-adverse | rgat | real | 35.1 | 29.4 | 6.7 |
| study-adverse | share | shuffled_cohort | 33.7 | 28.2 | 8.7 |
| study-adverse | share | none | 0.4 | 0.5 | 0.3 |
| study-adverse | share | shuffled_global | 67.6 | 56.4 | 18.1 |
| study-adverse | gat | real | 25.5 (est.: RGCN's time) | 21.4 | 4.9 |
| study-adverse | sage | real | 25.5 (est.: RGCN's time) | 21.4 | 4.9 |

**ESTIMATE for 48 fits: 14.3 h upper bound, 3.6 h typical.**

## G3 (graph matters), validation only, thresholds unchanged

PASS if (a) the real-edge mean beats the shuffled-edge mean in the metric's good direction by more than 2 x the larger of the two seed SDs, and (b) LightGBM + neighbour aggregates is not within 2 x the real-edge seed SD of the real-edge SHARE mean. The primary G3 uses the cohort shuffle; the same rule with the global shuffle is shown as a sensitivity row. SHARE, seeds 0, 1, 2, fresh process each. SD = sample SD (ddof 1). LightGBM: Phase 5, seed 0, one fit (its features do not depend on depth).

### Depth 2, study-outcome (roc_auc, higher is better)

| Arm | Seed 0 | Seed 1 | Seed 2 | Mean | SD |
|---|---|---|---|---|---|
| SHARE, real edges | 0.6555 | 0.6683 | 0.6599 | 0.6612 | 0.0065 |
| SHARE, cohort shuffle (primary) | 0.6304 | 0.6341 | 0.6374 | 0.6339 | 0.0035 |
| SHARE, global shuffle (sensitivity) | 0.6338 | 0.6314 | 0.6203 | 0.6285 | 0.0072 |
| SHARE, no edges | 0.6311 | 0.6287 | 0.6262 | 0.6287 | 0.0024 |
| LightGBM snapshot | 0.6576 | | | 0.6576 | (one fit) |
| LightGBM snapshot + neighbour aggregates | 0.6478 | | | 0.6478 | (one fit) |

- G3 (primary, cohort shuffle): (a) real - shuffle = +0.0273 vs threshold 0.0130: met; (b) |LightGBM+agg - real| = 0.0134 vs threshold 0.0130: met. **PASS.**
- G3 (sensitivity, global shuffle): (a) real - shuffle = +0.0328 vs threshold 0.0144: met; (b) |LightGBM+agg - real| = 0.0134 vs threshold 0.0130: met. **PASS.**
- Direction of (b): LightGBM + aggregates is worse than real-edge SHARE.
- Margin: (b) is met by 0.0004, less than a quarter of its threshold; LightGBM is one early-stopped fit on the same validation split.

### Depth 2, study-adverse (nmae, lower is better)

| Arm | Seed 0 | Seed 1 | Seed 2 | Mean | SD |
|---|---|---|---|---|---|
| SHARE, real edges | 0.1501 | 0.1511 | 0.1510 | 0.1507 | 0.0005 |
| SHARE, cohort shuffle (primary) | 0.1541 | 0.1577 | 0.1539 | 0.1552 | 0.0021 |
| SHARE, global shuffle (sensitivity) | 0.1544 | 0.1542 | 0.1543 | 0.1543 | 0.0001 |
| SHARE, no edges | 0.1556 | 0.1558 | 0.1557 | 0.1557 | 0.0001 |
| LightGBM snapshot | 0.1306 | | | 0.1306 | (one fit) |
| LightGBM snapshot + neighbour aggregates | 0.1212 | | | 0.1212 | (one fit) |

- G3 (primary, cohort shuffle): (a) real - shuffle = +0.0045 vs threshold 0.0043: met; (b) |LightGBM+agg - real| = 0.0295 vs threshold 0.0010: met. **PASS.**
- G3 (sensitivity, global shuffle): (a) real - shuffle = +0.0036 vs threshold 0.0010: met; (b) |LightGBM+agg - real| = 0.0295 vs threshold 0.0010: met. **PASS.**
- Direction of (b): LightGBM + aggregates is better than real-edge SHARE.

### Depth 3, study-outcome (roc_auc, higher is better)

| Arm | Seed 0 | Seed 1 | Seed 2 | Mean | SD |
|---|---|---|---|---|---|
| SHARE, real edges | 0.6655 | 0.6669 | 0.6680 | 0.6668 | 0.0013 |
| SHARE, cohort shuffle (primary) | 0.6355 | 0.6341 | 0.6265 | 0.6320 | 0.0048 |
| SHARE, global shuffle (sensitivity) | 0.6247 | 0.6305 | 0.6195 | 0.6249 | 0.0055 |
| SHARE, no edges | 0.6316 | 0.6276 | 0.6286 | 0.6293 | 0.0021 |
| LightGBM snapshot | 0.6576 | | | 0.6576 | (one fit) |
| LightGBM snapshot + neighbour aggregates | 0.6478 | | | 0.6478 | (one fit) |

- G3 (primary, cohort shuffle): (a) real - shuffle = +0.0347 vs threshold 0.0097: met; (b) |LightGBM+agg - real| = 0.0190 vs threshold 0.0025: met. **PASS.**
- G3 (sensitivity, global shuffle): (a) real - shuffle = +0.0419 vs threshold 0.0110: met; (b) |LightGBM+agg - real| = 0.0190 vs threshold 0.0025: met. **PASS.**
- Direction of (b): LightGBM + aggregates is worse than real-edge SHARE.

### Depth 3, study-adverse (nmae, lower is better)

| Arm | Seed 0 | Seed 1 | Seed 2 | Mean | SD |
|---|---|---|---|---|---|
| SHARE, real edges | 0.1500 | 0.1502 | 0.1493 | 0.1499 | 0.0005 |
| SHARE, cohort shuffle (primary) | 0.1544 | 0.1540 | 0.1535 | 0.1540 | 0.0005 |
| SHARE, global shuffle (sensitivity) | 0.1542 | 0.1550 | 0.1549 | 0.1547 | 0.0005 |
| SHARE, no edges | 0.1558 | 0.1559 | 0.1558 | 0.1558 | 0.0001 |
| LightGBM snapshot | 0.1306 | | | 0.1306 | (one fit) |
| LightGBM snapshot + neighbour aggregates | 0.1212 | | | 0.1212 | (one fit) |

- G3 (primary, cohort shuffle): (a) real - shuffle = +0.0041 vs threshold 0.0009: met; (b) |LightGBM+agg - real| = 0.0286 vs threshold 0.0009: met. **PASS.**
- G3 (sensitivity, global shuffle): (a) real - shuffle = +0.0048 vs threshold 0.0009: met; (b) |LightGBM+agg - real| = 0.0286 vs threshold 0.0009: met. **PASS.**
- Direction of (b): LightGBM + aggregates is better than real-edge SHARE.

## Caveats recorded (G3 stands as written; user decision 2026-12-22)

1. Global shuffle (sensitivity row): it does not keep the number of neighbours visible at the seed time (on validation seeds about twice the real graph's, `reports/shuffle_visibility.md`), so real vs global shuffle mixes edge identity with neighbourhood size. The cohort shuffle keeps visible f2p degrees exactly and is the primary control.
2. study-adverse: both LightGBM baselines (NMAE 0.1306 snapshot, 0.1212 with aggregates) are better than every SHARE arm on validation at both depths. Criterion (b) is met because the gap is large, but in the flat baseline's favour; the rule is not re-ruled. The addendum states that this will be reported as a result.
3. study-outcome, depth 2: criterion (b) was met by a narrow margin (0.0134 vs 0.0130) against one LightGBM fit.
4. Memory: G2 is measured on real-edge fits and passes. The global-shuffle fits at depth 3 (sensitivity row) peaked at 18.04 GB, above G2's 18 GB figure and below the 20 GB stop rule (the trainer raises MemoryError above 20 GB). All other depth-3 G3 fits peaked at or below 13.25 GB. The global shuffle shows about twice as many neighbours per seed (caveat 1), which is why it uses more memory. In Phase 8 a global-shuffle fit that crosses 20 GB stops and is reported, not retried with other settings.

## Verdict at the chosen depth (3), primary cohort shuffle

- study-outcome: **G3 PASS**
- study-adverse: **G3 PASS**
- G2 at depth 3: **PASS**

Machine at report time: free disk 204 GiB; RAM 24 GiB, 18.3 available; load 5.02, 5.84, 5.88. Git commits of the fits: feasibility ['3730a6e9105b2c4f8ba233bb8ea03dbf97145727']; G3 depth 3 ['3730a6e9105b2c4f8ba233bb8ea03dbf97145727']; G3 depth 2 cohort ['3730a6e9105b2c4f8ba233bb8ea03dbf97145727'].
