# Tabular baselines, validation split, seed 0 (Phase 5, 2026-12-22)

No test data used. Labels: RelBench task tables (train for fitting, val for early stopping and the reported metric). Metric: the task's official RelBench metric, computed by `task.evaluate` with the validation table passed explicitly.

| Task | Baseline | Metric (direction) | Validation | Best iteration | Features | Train rows | Val rows | Seconds |
|---|---|---|---|---|---|---|---|---|
| study-outcome | LightGBM snapshot | roc_auc (higher is better) | 0.6576 | 15 | 18 | 11,994 | 960 | 0.3 |
| study-outcome | LightGBM snapshot + neighbour aggregates | roc_auc (higher is better) | 0.6478 | 16 | 46 | 11,994 | 960 | 0.3 |
| study-adverse | LightGBM snapshot | nmae (lower is better) | 0.1306 | 1267 | 18 | 43,335 | 3,596 | 5.3 |
| study-adverse | LightGBM snapshot + neighbour aggregates | nmae (lower is better) | 0.1212 | 1054 | 46 | 43,335 | 3,596 | 4.5 |

## Fixed LightGBM settings (no tuning)

- Parameters: `{"learning_rate": 0.05, "num_leaves": 31, "min_data_in_leaf": 20, "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 1.0, "max_cat_to_onehot": 4, "seed": 0, "deterministic": true, "force_row_wise": true, "num_threads": 8, "verbose": -1}`
- Objective / early-stopping metric: binary + auc for binary classification, regression_l1 + l1 for regression (the fixed losses of Phase 3).
- Tree cap 2000; early stopping after 50 rounds without improvement on validation. The reported number is at the best iteration on that same validation split, so it is an early-stopped validation score, not a held-out one.

## Features

- Snapshot: the `studies` row (numeric columns raw, categorical codes from the Phase 2 encoder vocabulary as LightGBM categoricals, age of the row at the seed time).
- Aggregates: for each of the 10 edge types into `studies`, over neighbours eligible at the seed time (same rule as the sampler): count, and mean and std of every numeric neighbour column. One hop only. Exact (prefix sums), checked against brute force in `tests/test_baselines.py`.

## Problem found and fixed

The first run ended with exit code 139 (segmentation fault) and no Python traceback. Cause: LightGBM training segfaults on this Mac when torch is imported before LightGBM (OpenMP runtime clash; Temporal-SHARE's `l1_models.py` imports LightGBM first for the same reason). Reproduced with a 100-row LightGBM fit after `import spatial.features` (exit 139). Fix: `src/spatial/__init__.py` imports LightGBM before anything imports torch. After the fix the same check exits 0 and this script ran to completion. No baseline result existed before the fix.
