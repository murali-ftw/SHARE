"""Toy relational database for model tests: 5 tables, 4 FKs (8 directed edge types)."""
import numpy as np
import pandas as pd
from relbench.base import Database, Table

from spatial.features import build_features
from spatial.graph import build_graph, to_seconds
from spatial.sampling import TemporalNeighborSampler, collate

VAL = pd.Timestamp("2010-01-01")


def toy_db(seed=0):
    r = np.random.default_rng(seed)
    day = lambda n: pd.Timestamp("2001-01-01") + pd.to_timedelta(r.integers(0, 3000, n), unit="D")
    P = pd.DataFrame({"p_id": range(20), "kind": r.choice(["a", "b", "c"], 20), "size": r.normal(size=20)})
    S = pd.DataFrame({"s_id": range(60), "st": day(60), "x1": r.normal(size=60), "x2": r.normal(size=60),
                      "c": r.choice(["u", "v", "w", "z"], 60)})
    C1 = pd.DataFrame({"c1_id": range(300), "s": r.integers(0, 60, 300), "p": r.integers(0, 20, 300),
                       "v": r.normal(size=300), "t": day(300)})
    C2 = pd.DataFrame({"c2_id": range(150), "s": r.integers(0, 60, 150), "g": r.choice(["q", "r"], 150), "t": day(150)})
    C3 = pd.DataFrame({"c3_id": range(400), "c1": r.integers(0, 300, 400), "w": r.normal(size=400), "t": day(400)})
    return Database({
        "P": Table(P, {}, "p_id", None),
        "S": Table(S, {}, "s_id", "st"),
        "C1": Table(C1, {"s": "S", "p": "P"}, "c1_id", "t"),
        "C2": Table(C2, {"s": "S"}, "c2_id", "t"),
        "C3": Table(C3, {"c1": "C1"}, "c3_id", "t"),
    })


def toy_setup(seed=0):
    db = toy_db(seed)
    g = build_graph(db)
    feats = build_features(db, VAL)
    return db, g, feats


def toy_batch(g, feats, n_seeds=32, fanouts=(5, 5), seed=0, seed_type="S"):
    t = int(to_seconds([pd.Timestamp("2015-01-01")])[0])
    ids = np.arange(min(n_seeds, g.num_nodes[seed_type]))
    sub = TemporalNeighborSampler(g, list(fanouts)).sample(seed_type, ids, np.full(len(ids), t), np.random.default_rng(seed))
    return collate(sub, feats, g), sub
