"""Phase 5: LightGBM baselines, validation only, seed 0. Writes reports/01-stage-a-rel-trial/baselines.md and runs/phase5_baselines.json."""
import sys, time, json; sys.path.insert(0, "src")
import numpy as np
from spatial.data import STAGE_A_TASKS, load_dataset, load_task, seed_arrays, evaluate_split, official_metric, METRIC_DIRECTION
from spatial.graph import build_graph
from spatial.features import build_features
from spatial import baselines as B

ds = load_dataset(); tasks = {n: load_task(ds, n) for n in STAGE_A_TASKS}
db = tasks[STAGE_A_TASKS[0]].get_db(); g = build_graph(db); feats = build_features(db, ds.val_timestamp)
rows = []
for tn, task in tasks.items():
    agg = B.NeighbourAggregator(g, feats, task.entity_table)
    ids_tr, t_tr, df_tr = seed_arrays(g, task, "train"); ids_va, t_va, df_va = seed_arrays(g, task, "val")
    y_tr = df_tr[task.target_col].to_numpy(dtype=float); y_va = df_va[task.target_col].to_numpy(dtype=float)
    for name, with_agg in (("LightGBM snapshot", False), ("LightGBM snapshot + neighbour aggregates", True)):
        t0 = time.time()
        X_tr = B.design_matrix(g, feats, task.entity_table, ids_tr, t_tr, with_agg, agg)
        X_va = B.design_matrix(g, feats, task.entity_table, ids_va, t_va, with_agg, agg)
        bst = B.fit_lightgbm(task.task_type.value, X_tr, y_tr, X_va, y_va)
        pred = bst.predict(X_va, num_iteration=bst.best_iteration)
        m = evaluate_split(task, pred, "val")
        rows.append(dict(task=tn, baseline=name, metric=official_metric(task), val=m[official_metric(task)],
                         best_iteration=bst.best_iteration, n_features=X_tr.shape[1], n_train=len(y_tr), n_val=len(y_va),
                         seconds=round(time.time() - t0, 1)))
        print(rows[-1], flush=True)
json.dump(dict(rows=rows, params=B.LGB_PARAMS, cap=B.NUM_BOOST_ROUND, es=B.EARLY_STOPPING_ROUNDS), open("runs/phase5_baselines.json", "w"), indent=1)
L = ["# Tabular baselines, validation split, seed 0 (Phase 5, 2026-12-22)\n",
     "No test data used. Labels: RelBench task tables (train for fitting, val for early stopping and the reported metric). Metric: the task's official RelBench metric, computed by `task.evaluate` with the validation table passed explicitly.\n",
     "| Task | Baseline | Metric (direction) | Validation | Best iteration | Features | Train rows | Val rows | Seconds |", "|---|---|---|---|---|---|---|---|---|"]
for r in rows:
    L.append(f"| {r['task']} | {r['baseline']} | {r['metric']} ({METRIC_DIRECTION[r['metric']]} is better) | {r['val']:.4f} | {r['best_iteration']} | {r['n_features']} | {r['n_train']:,} | {r['n_val']:,} | {r['seconds']} |")
L += ["\n## Fixed LightGBM settings (no tuning)\n",
      f"- Parameters: `{json.dumps(B.LGB_PARAMS)}`",
      f"- Objective / early-stopping metric: binary + auc for binary classification, regression_l1 + l1 for regression (the fixed losses of Phase 3).",
      f"- Tree cap {B.NUM_BOOST_ROUND}; early stopping after {B.EARLY_STOPPING_ROUNDS} rounds without improvement on validation. The reported number is at the best iteration on that same validation split, so it is an early-stopped validation score, not a held-out one.",
      "\n## Features\n",
      "- Snapshot: the `studies` row (numeric columns raw, categorical codes from the Phase 2 encoder vocabulary as LightGBM categoricals, age of the row at the seed time).",
      "- Aggregates: for each of the 10 edge types into `studies`, over neighbours eligible at the seed time (same rule as the sampler): count, and mean and std of every numeric neighbour column. One hop only. Exact (prefix sums), checked against brute force in `tests/test_baselines.py`."]
open("reports/01-stage-a-rel-trial/baselines.md", "w").write("\n".join(L) + "\n")
