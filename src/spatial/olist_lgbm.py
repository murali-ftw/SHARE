"""Olist LightGBM arms (never loads torch).

    PYTHONPATH=src .venv/bin/python -m spatial.olist_lgbm --task O2 --model lgbm_snapshot_history --seed 0 --out runs/olist/x.json

- lgbm_snapshot: the order row's features at its purchase time.
- lgbm_snapshot_agg: + one-hop aggregates over every edge type into orders (spatial.baselines.NeighbourAggregator).
- lgbm_snapshot_history: + History below. Each arm contains the one before it.

Validation only from the command line. fit(..., with_test=True) checks OLIST_LOCK before any data is read.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import baselines as B
from . import lock, olist_data, olist_pin
from .data import evaluate_split, evaluate_test_split, labels, official_metric, seed_arrays, test_seed_arrays
from .features import build_features
from .graph import build_graph, to_seconds

MODELS = ("lgbm_snapshot", "lgbm_snapshot_agg", "lgbm_snapshot_history")


class AsOf:
    """Count and mean of (entity, time, value) events with time <= t."""

    def __init__(self, entity: np.ndarray, time_s: np.ndarray, value: np.ndarray, n_entities: int):
        self.t0 = int(time_s.min()) if len(time_s) else 0
        key = (entity.astype(np.int64) << 32) | (time_s - self.t0)
        order = np.argsort(key, kind="stable")
        self.key = key[order]
        self.start = np.searchsorted(self.key, np.arange(n_entities, dtype=np.int64) << 32)
        self.cum = np.r_[0.0, np.cumsum(value[order])]

    def __call__(self, entity: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        lo = self.start[entity]
        q = (entity.astype(np.int64) << 32) | np.maximum(t - self.t0, 0)
        hi = np.where(t < self.t0, lo, np.searchsorted(self.key, q, side="right"))
        n = hi - lo
        with np.errstate(invalid="ignore"):
            return n.astype(float), np.where(n > 0, (self.cum[hi] - self.cum[lo]) / n, np.nan)


class History:
    """Seller and product history of an order at its purchase time t. Per seller (and per product) of the order:
      review_count, review_mean: reviews of other orders containing that seller, answered at or before t;
      late_rate: share delivered after the estimate, among other orders containing it delivered at or before t.
    An order with several sellers (products) gets the plain mean over them, skipping those with no history for the two
    means; with no items everything but n_sellers / n_products is missing. An order's own review and delivery come
    after its purchase (checked here), so they never count. A delivery is known from its date; the final
    order_status is not used, because it has no timestamp."""

    def __init__(self, raw: olist_data.Raw):
        o, n = raw.orders, len(raw.orders)
        bought = to_seconds(o.purchase)
        r = raw.reviews[raw.review_kept].dropna(subset="score")
        d = np.nonzero(o.delivered.notna().to_numpy())[0]
        late = (o.delivered > o.estimated).to_numpy()[d].astype(float)
        events = {"review": (r.order.to_numpy(), to_seconds(r.answered), r.score.to_numpy()),
                  "late": (d, to_seconds(o.delivered.iloc[d]), late)}
        for k, (order, t, _) in events.items():
            if (t <= bought[order]).any():
                raise ValueError(f"{k}: event at or before its own order's purchase")
        self.links, self.asof = {}, {}
        for kind in ("seller", "product"):
            ent = raw.items[["order", kind]].drop_duplicates().sort_values(["order", kind])
            eo, e = ent["order"].to_numpy(), ent[kind].to_numpy()
            ptr = np.searchsorted(eo, np.arange(n + 1))
            self.links[kind] = (ptr, e)
            for k, (order, t, v) in events.items():
                rows, pos = _expand(ptr, order)
                self.asof[kind, k] = AsOf(e[pos], t[rows], v[rows], int(e.max()) + 1)

    def __call__(self, ids: np.ndarray, t: np.ndarray) -> pd.DataFrame:
        out = {}
        for kind, (ptr, e) in self.links.items():
            rows, pos = _expand(ptr, ids)
            avg = lambda v: pd.Series(v).groupby(rows).mean().reindex(range(len(ids))).to_numpy()  # skips missing
            count, mean = self.asof[kind, "review"](e[pos], t[rows])
            _, rate = self.asof[kind, "late"](e[pos], t[rows])
            out.update({f"n_{kind}s": (ptr[ids + 1] - ptr[ids]).astype(float), f"{kind}.review_count": avg(count),
                        f"{kind}.review_mean": avg(mean), f"{kind}.late_rate": avg(rate)})
        return pd.DataFrame(out)


def _expand(ptr: np.ndarray, ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(row in ids, position in the CSR values) of every link of ids."""
    n = ptr[ids + 1] - ptr[ids]
    rows = np.repeat(np.arange(len(ids)), n)
    return rows, ptr[ids][rows] + np.arange(len(rows)) - np.repeat(np.cumsum(n) - n, n)


def make_design(model: str, g, feats, raw):
    """-> function (ids, t) -> feature frame of the arm."""
    if model not in MODELS:
        raise ValueError(model)
    agg = None if model == "lgbm_snapshot" else B.NeighbourAggregator(g, feats, "orders")
    hist = History(raw) if model == "lgbm_snapshot_history" else None

    def design(ids, t):
        X = B.design_matrix(g, feats, "orders", ids, t, agg is not None, agg)
        return X if hist is None else pd.concat([X, hist(ids, t)], axis=1)
    return design


def fit(task_name: str, model: str, seed: int, with_test: bool = False, pred_path=None) -> dict:
    spec = olist_data.OLIST_LOCK
    if with_test:
        lock.check_unlocked(spec=spec)  # before any data is read
    t0 = time.time()
    olist_pin.check()
    ds = olist_data.load_dataset()
    task = olist_data.load_task(ds, task_name)
    db = task.get_db()
    g = build_graph(db)
    design = make_design(model, g, build_features(db, ds.val_timestamp), olist_data.get_raw())
    ids_tr, t_tr, df_tr = seed_arrays(g, task, "train")
    ids_va, t_va, df_va = seed_arrays(g, task, "val")
    X_tr, X_va = design(ids_tr, t_tr), design(ids_va, t_va)
    bst = B.fit_lightgbm(task.task_type.value, X_tr, labels(task, df_tr), X_va, labels(task, df_va), seed=seed)
    metric = official_metric(task)
    p_va = bst.predict(X_va, num_iteration=bst.best_iteration)
    rec = dict(dataset="olist", task=task_name, model=model, mode="tabular", seed=seed, metric=metric,
               best_iteration=bst.best_iteration, n_features=int(X_tr.shape[1]),
               val_metric=evaluate_split(task, p_va, "val")[metric],
               settings=dict(params=dict(B.LGB_PARAMS, seed=seed), num_boost_round=B.NUM_BOOST_ROUND,
                             early_stopping_rounds=B.EARLY_STOPPING_ROUNDS))
    arrs = dict(val_ids=ids_va, val_t=t_va, val_pred=p_va)
    if with_test:
        ids_te, t_te, _ = test_seed_arrays(g, task, spec=spec)
        p_te = bst.predict(design(ids_te, t_te), num_iteration=bst.best_iteration)
        rec["test_metric"] = evaluate_test_split(task, p_te, spec=spec)[metric]
        rec["addendum_sha256"] = lock.check_unlocked(spec=spec)
        rec["test_lock"] = spec.lockfile
        arrs.update(test_ids=ids_te, test_t=t_te, test_pred=p_te)
    if pred_path is not None:
        np.savez(pred_path, **arrs)
        rec["predictions_file"] = str(pred_path)
    rec["seconds_total"] = round(time.time() - t0, 2)
    return rec


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=olist_data.OLIST_TASKS)
    ap.add_argument("--model", required=True, choices=MODELS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    rec = fit(a.task, a.model, a.seed)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rec, indent=1, default=float))
    print(json.dumps({k: rec[k] for k in ("task", "model", "seed", "val_metric", "best_iteration", "n_features")}))


if __name__ == "__main__":
    main()
