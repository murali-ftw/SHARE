"""One AdventureWorks LightGBM fit, VALIDATION ONLY (Stage A section 10 baselines; never loads torch).

    PYTHONPATH=src .venv/bin/python scripts/04-adventureworks/aw_lgbm.py --task D --model lgbm_snapshot_agg --seed 0 --out runs/aw/x.json

Snapshot = the seed row's features at the sampler time; + aggregates = one hop over every edge type into the
seed table (all visible relations), count / mean / std of each numeric column over neighbours visible at t,
exactly spatial.baselines.NeighbourAggregator (Stage A's function; no two-hop variant). No test path.
"""
import argparse
import json
import sys
import time
from pathlib import Path

from spatial import aw_data
from spatial import baselines as B
from spatial.data import evaluate_split, labels, official_metric, seed_arrays
from spatial.features import build_features
from spatial.graph import build_graph

assert "torch" not in sys.modules


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=list(aw_data.AW_TASKS))
    ap.add_argument("--model", default="lgbm_snapshot_agg", choices=["lgbm_snapshot", "lgbm_snapshot_agg"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    t0 = time.time()
    ds = aw_data.load_dataset()
    task = aw_data.load_task(ds, a.task)
    db = task.get_db()
    g = build_graph(db)
    feats = build_features(db, ds.val_timestamp)
    with_agg = a.model == "lgbm_snapshot_agg"
    agg = B.NeighbourAggregator(g, feats, task.entity_table) if with_agg else None
    ids_tr, t_tr, df_tr = seed_arrays(g, task, "train")
    ids_va, t_va, df_va = seed_arrays(g, task, "val")
    X_tr = B.design_matrix(g, feats, task.entity_table, ids_tr, t_tr, with_agg, agg)
    X_va = B.design_matrix(g, feats, task.entity_table, ids_va, t_va, with_agg, agg)
    bst = B.fit_lightgbm(task.task_type.value, X_tr, labels(task, df_tr), X_va, labels(task, df_va), seed=a.seed)
    metric = official_metric(task)
    p_va = bst.predict(X_va, num_iteration=bst.best_iteration)
    rec = dict(dataset="adventureworks", task=a.task, model=a.model, mode="tabular", seed=a.seed, metric=metric,
               best_iteration=bst.best_iteration, n_features=int(X_tr.shape[1]),
               val_metric=evaluate_split(task, p_va, "val")[metric], seconds_total=round(time.time() - t0, 2),
               settings=dict(params=dict(B.LGB_PARAMS, seed=a.seed), num_boost_round=B.NUM_BOOST_ROUND,
                             early_stopping_rounds=B.EARLY_STOPPING_ROUNDS, with_aggregates=with_agg))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rec, indent=1, default=float))
    print(json.dumps({k: rec[k] for k in ("task", "model", "seed", "val_metric", "best_iteration", "n_features", "seconds_total")}))


if __name__ == "__main__":
    main()
