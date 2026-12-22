"""Tabular baselines (Phase 5): LightGBM on snapshot features, and on snapshot features plus
neighbour aggregates. Same as-of rule as the graph models.

Snapshot features of a seed (entity e, time t): the entity row's numeric columns (raw,
missing left as NaN), its categorical columns (the encoder's codes, passed to LightGBM as
categorical), and its age at t (years / 10) if its table has a time column.

Neighbour aggregates: for every edge type INTO the entity's table (one-hop neighbours; for
`studies` these are the 10 child tables), over the incoming edges eligible at t (edge time
<= t and neighbour time <= t, exactly the sampler's rule, on the same CSR index):
count, and the mean and population std of each numeric column of the neighbour table
(missing values skipped; NaN when no value). Computed exactly with prefix sums, no sampling.

LightGBM parameters are fixed in LGB_PARAMS and are the same for every task; the only
task-dependent choice is the objective, which follows the fixed loss (binary cross-entropy
for binary classification, L1 for regression). Early stopping on the validation split.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .features import TableFeatures, age_feature
from .graph import TemporalHeteroGraph

LGB_PARAMS = dict(
    learning_rate=0.05, num_leaves=31, min_data_in_leaf=20, feature_fraction=0.8,
    bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, max_cat_to_onehot=4,
    seed=0, deterministic=True, force_row_wise=True, num_threads=8, verbose=-1,
)
NUM_BOOST_ROUND = 2000  # tree cap
EARLY_STOPPING_ROUNDS = 50
OBJECTIVE = {"binary_classification": ("binary", "auc"), "regression": ("regression_l1", "l1")}


def snapshot_features(graph: TemporalHeteroGraph, feats: dict[str, TableFeatures], table: str,
                      ids: np.ndarray, t: np.ndarray) -> pd.DataFrame:
    tf = feats[table]
    assert (graph.node_time[table][ids] <= t).all(), "entity row later than seed time"
    cols = {f"{table}.{c}": tf.raw_num[ids, i] for i, c in enumerate(tf.num_cols)}
    for i, c in enumerate(tf.cat_cols):
        cols[f"{table}.{c}"] = pd.Categorical(tf.x_cat[ids, i], categories=range(len(tf.vocab[c]) + 2))
    if tf.has_time:
        cols[f"{table}.age"] = age_feature(graph.node_time[table][ids], t)
    return pd.DataFrame(cols)


class NeighbourAggregator:
    """Exact as-of aggregates over one-hop incoming neighbours, by edge type."""

    def __init__(self, graph: TemporalHeteroGraph, feats: dict[str, TableFeatures], table: str):
        self.g, self.table = graph, table
        self.parts = []
        for et in graph.in_types(table):
            raw = feats[et[0]].raw_num[graph.edge_src[et][graph.perm[et]]]  # CSR order
            ok = np.isfinite(raw)
            v = np.where(ok, raw, 0.0)
            z = lambda a: np.vstack([np.zeros((1, a.shape[1])), np.cumsum(a, 0)])
            self.parts.append((et, feats[et[0]].num_cols, z(ok.astype(float)), z(v), z(v * v)))

    def __call__(self, ids: np.ndarray, t: np.ndarray) -> pd.DataFrame:
        g, cols = self.g, {}
        for et, names, c_ok, c_v, c_v2 in self.parts:
            q = (ids.astype(np.int64) << 32) | (t - g.t0).astype(np.int64)
            hi = np.searchsorted(g.key[et], q, side="right")
            lo = g.indptr[et][ids]
            tag = f"{et[0]}.{et[1]}"
            cols[f"{tag}.count"] = (hi - lo).astype(float)
            n = c_ok[hi] - c_ok[lo]
            s = c_v[hi] - c_v[lo]
            s2 = c_v2[hi] - c_v2[lo]
            with np.errstate(invalid="ignore", divide="ignore"):
                mean = np.where(n > 0, s / n, np.nan)
                var = np.where(n > 0, s2 / n - mean ** 2, np.nan)
            std = np.sqrt(np.clip(var, 0, None))
            for j, c in enumerate(names):
                cols[f"{tag}.{c}.mean"] = mean[:, j]
                cols[f"{tag}.{c}.std"] = std[:, j]
        return pd.DataFrame(cols)


def design_matrix(graph, feats, table, ids, t, with_aggregates: bool, agg: NeighbourAggregator | None = None):
    X = snapshot_features(graph, feats, table, ids, t)
    if with_aggregates:
        X = pd.concat([X, agg(ids, t)], axis=1)
    return X


def fit_lightgbm(task_type: str, X_tr, y_tr, X_va, y_va, seed: int = 0):
    from . import assert_not_loaded

    assert_not_loaded("torch", "fit_lightgbm")
    import lightgbm as lgb

    obj, metric = OBJECTIVE[task_type]
    params = dict(LGB_PARAMS, objective=obj, metric=metric, seed=seed)
    dtr = lgb.Dataset(X_tr, y_tr, free_raw_data=False)
    dva = lgb.Dataset(X_va, y_va, reference=dtr, free_raw_data=False)
    booster = lgb.train(params, dtr, num_boost_round=NUM_BOOST_ROUND, valid_sets=[dva],
                        callbacks=[lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False)])
    return booster
