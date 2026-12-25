"""LightGBM arms: the engineered history equals a brute-force count over the raw rows, and never uses an event after t.
No model is fitted on an Olist label."""
import copy
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from spatial import lock, olist_data as D, olist_lgbm as L
from spatial.graph import to_seconds


def visible_orders(raw):
    return np.nonzero((raw.orders.purchase < D.TEST_START).to_numpy())[0]


def brute(raw, i):
    """History of order i from the raw rows, written without the module's index."""
    t, o, it, rv = raw.orders.purchase[i], raw.orders, raw.items, raw.reviews[raw.review_kept]
    out = {}
    for kind in ("seller", "product"):
        ents = it[kind][it.order == i].unique()
        counts, means, rates = [], [], []
        for e in ents:
            others = np.setdiff1d(it.order[it[kind] == e], [i])
            r = rv[rv.order.isin(others) & (rv.answered <= t)]
            d = o.loc[others]
            d = d[d.delivered <= t]
            counts.append(len(r))
            means.append(r.score.mean())
            rates.append((d.delivered > d.estimated).mean() if len(d) else np.nan)
        avg = lambda v: pd.Series(v, dtype=float).mean()
        out.update({f"n_{kind}s": len(ents), f"{kind}.review_count": avg(counts), f"{kind}.review_mean": avg(means),
                    f"{kind}.late_rate": avg(rates)})
    return out


def test_history_equals_brute_force(ctx):
    raw, rng = ctx.raw, np.random.default_rng(0)
    pool = visible_orders(raw)
    n_ent = raw.items.groupby("order")[["seller", "product"]].nunique()
    multi = np.intersect1d(n_ent.index[(n_ent > 1).any(axis=1)], pool)
    empty = np.setdiff1d(pool, n_ent.index)
    ids = np.concatenate([rng.choice(pool, 150, replace=False), rng.choice(multi, 40, replace=False), empty[:5]])
    got = L.History(raw)(ids, to_seconds(raw.orders.purchase)[ids])
    want = pd.DataFrame([brute(raw, i) for i in ids])
    pd.testing.assert_frame_equal(got, want.astype(float), check_exact=False, rtol=1e-9)
    assert got["seller.review_mean"].notna().sum() > 100 and got["product.late_rate"].notna().sum() > 50


@pytest.mark.parametrize("seed", range(3))
def test_history_ignores_everything_after_t(ctx, seed):
    """Scramble every review and delivery dated after a random cut T (values, and times moved within the future):
    features of all orders bought by T must not change, and those of later orders must."""
    raw, rng = ctx.raw, np.random.default_rng(seed)
    ids = visible_orders(raw)
    t = to_seconds(raw.orders.purchase)
    cut = int(rng.choice(t[ids][len(ids) // 4:]))
    T = pd.Timestamp(cut, unit="s")
    alt = copy.copy(raw)
    alt.orders, alt.reviews = raw.orders.copy(), raw.reviews.copy()
    late = (alt.orders.delivered > T).to_numpy()
    alt.orders.loc[late, "delivered"] += pd.to_timedelta(rng.integers(0, 60, late.sum()), unit="D")
    fut = ((alt.reviews.answered > T) & alt.reviews.score.notna()).to_numpy() & raw.review_kept
    alt.reviews.loc[fut, "answered"] += pd.to_timedelta(rng.integers(0, 60, fut.sum()), unit="D")
    alt.reviews.loc[fut, "score"] = rng.integers(1, 6, fut.sum()).astype(float)
    assert late.sum() > 100 and fut.sum() > 100
    before = ids[t[ids] <= cut]
    a, b = L.History(raw), L.History(alt)
    pd.testing.assert_frame_equal(a(before, t[before]), b(before, t[before]))
    after = ids[t[ids] > cut]
    if len(after) > 1000:
        assert not a(after, t[after]).equals(b(after, t[after]))


def test_event_at_t_counts_and_one_second_later_does_not():
    f = L.AsOf(np.array([0, 0, 1]), np.array([100, 200, 50]), np.array([1.0, 5.0, 3.0]), 3)
    n, m = f(np.array([0, 0, 0, 0, 1, 2]), np.array([99, 100, 199, 200, 49, 500]))
    assert n.tolist() == [0, 1, 1, 2, 0, 0]
    np.testing.assert_equal(m, [np.nan, 1, 1, 3, np.nan, np.nan])


def test_arms(ctx):
    ids = visible_orders(ctx.raw)
    t = ctx.g.node_time["orders"][ids]
    X = {m: L.make_design(m, ctx.g, ctx.feats, ctx.raw)(ids, t) for m in L.MODELS}
    assert list(X["lgbm_snapshot"]) == ["orders.estimated_delivery_days", "orders.age"]
    assert [X[m].shape[1] for m in L.MODELS] == [2, 16, 24]
    for small, large in zip(L.MODELS, L.MODELS[1:]):  # each arm contains the one before it
        pd.testing.assert_frame_equal(X[large][list(X[small])], X[small])
    pd.testing.assert_frame_equal(X["lgbm_snapshot_history"].iloc[:, 16:], L.History(ctx.raw)(ids, t))
    assert (X["lgbm_snapshot_agg"]["reviews.f2p_order_id.count"] == 0).all()  # own reviews are never visible


SMOKE = """
import sys
import numpy as np
from spatial import olist_lgbm as L, baselines as B
rng = np.random.default_rng(0)
L.labels = lambda task, df: rng.integers(0, 2, len(df)).astype("float32")   # coin flips, not the task's label
L.evaluate_split = lambda task, p, split: {"roc_auc": float(np.isfinite(p).all())}
B.NUM_BOOST_ROUND = 3
for m in L.MODELS:
    r = L.fit("O2", m, 0)
    assert r["val_metric"] == 1.0 and "test_metric" not in r
assert "torch" not in sys.modules
"""


def test_fit_path_runs_on_random_labels():
    """The whole validation path of the three arms, in a process without torch, on random labels."""
    r = subprocess.run([sys.executable, "-W", "ignore", "-c", SMOKE], capture_output=True, text=True,
                       env={**os.environ, "PYTHONPATH": str(lock.REPO / "src")})
    assert r.returncode == 0, r.stderr
