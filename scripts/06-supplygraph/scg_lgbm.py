"""One SCG LightGBM fit (as scripts/04-adventureworks/aw_lgbm.py; never loads torch). Called by run_scg.py.

Own features = the seed node's 12 lag features (and its age, always 0 here). + aggregates = count, mean and SD of each
feature over the same-day neighbours, for each of the 8 directed edge types (spatial.baselines, unedited). T3-T5 are
fitted on the standardised train target; predictions are rescaled before NMAE is computed.
"""
import sys
import time

import numpy as np

from spatial import baselines as B
from spatial import lock, scg_data
from spatial.data import evaluate_split, evaluate_test_split, labels, official_metric, seed_arrays, test_seed_arrays
from spatial.features import build_features

assert "torch" not in sys.modules


def fit(task_name, model, seed, with_test=False, pred_path=None) -> dict:
    if with_test:
        lock.check_unlocked(spec=scg_data.SCG_LOCK)  # before any data is read
    t0 = time.time()
    ds = scg_data.load_dataset(upto_test=with_test)
    task = scg_data.load_task(ds, task_name)
    db = task.get_db()
    g = scg_data.build_graph(db)
    feats = build_features(db, ds.val_timestamp)
    with_agg = model == "lgbm_snapshot_agg"
    agg = B.NeighbourAggregator(g, feats, task.entity_table) if with_agg else None
    regression = task.task_type.value == "regression"
    target = (lambda df: task.standardise(labels(task, df))) if regression else (lambda df: labels(task, df))
    ids_tr, t_tr, df_tr = seed_arrays(g, task, "train")
    ids_va, t_va, df_va = seed_arrays(g, task, "val")
    X_tr = B.design_matrix(g, feats, task.entity_table, ids_tr, t_tr, with_agg, agg)
    X_va = B.design_matrix(g, feats, task.entity_table, ids_va, t_va, with_agg, agg)
    bst = B.fit_lightgbm(task.task_type.value, X_tr, target(df_tr), X_va, target(df_va), seed=seed)

    def predict(X):
        p = bst.predict(X, num_iteration=bst.best_iteration)
        return task.rescale(p) if regression else p

    metric = official_metric(task)
    p_va = predict(X_va)
    rec = dict(dataset="supplygraph", task=task_name, model=model, mode="tabular", seed=seed, metric=metric,
               best_iteration=bst.best_iteration, n_features=int(X_tr.shape[1]),
               val_metric=evaluate_split(task, p_va, "val")[metric],
               target_mean=task.target_mean, target_std=task.target_std,
               settings=dict(params=dict(B.LGB_PARAMS, seed=seed), num_boost_round=B.NUM_BOOST_ROUND,
                             early_stopping_rounds=B.EARLY_STOPPING_ROUNDS, with_aggregates=with_agg))
    arrs = dict(val_ids=ids_va, val_t=t_va, val_pred=p_va)
    if with_test:
        ids_te, t_te, _ = test_seed_arrays(g, task, spec=scg_data.SCG_LOCK)
        p_te = predict(B.design_matrix(g, feats, task.entity_table, ids_te, t_te, with_agg, agg))
        rec["test_metric"] = evaluate_test_split(task, p_te, spec=scg_data.SCG_LOCK)[metric]
        rec["addendum_sha256"] = lock.check_unlocked(spec=scg_data.SCG_LOCK)
        rec["test_lock"] = scg_data.SCG_LOCK.lockfile
        arrs.update(test_ids=ids_te, test_t=t_te, test_pred=p_te)
    if pred_path is not None:
        np.savez(pred_path, **arrs)
        rec["predictions_file"] = str(pred_path)
    rec["seconds_total"] = round(time.time() - t0, 2)
    return rec
