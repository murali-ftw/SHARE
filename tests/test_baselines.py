import numpy as np
import pandas as pd

from spatial.baselines import NeighbourAggregator, snapshot_features
from spatial.graph import to_seconds
from toy import toy_setup


def test_aggregates_match_brute_force():
    _, g, feats = toy_setup()
    agg = NeighbourAggregator(g, feats, "C1")  # C1 has incoming edges from C3 (numeric w) and from S, P (reverse)
    ids = np.arange(g.num_nodes["C1"])
    t = np.full(len(ids), int(to_seconds([pd.Timestamp("2005-06-01")])[0]))
    ok = g.node_time["C1"][ids] <= t
    ids, t = ids[ok], t[ok]
    A = agg(ids, t)
    for et in g.in_types("C1"):
        tag = f"{et[0]}.{et[1]}"
        src, dst, et_time = g.edge_src[et], g.edge_dst[et], g.edge_time[et]
        for k, (i, ti) in enumerate(zip(ids, t)):
            sel = (dst == i) & (et_time <= ti) & (g.node_time[et[0]][src] <= ti)
            assert A[f"{tag}.count"].iloc[k] == sel.sum()
            for j, c in enumerate(feats[et[0]].num_cols):
                v = feats[et[0]].raw_num[src[sel], j]
                v = v[np.isfinite(v)]
                m = A[f"{tag}.{c}.mean"].iloc[k]
                s = A[f"{tag}.{c}.std"].iloc[k]
                if len(v) == 0:
                    assert np.isnan(m)
                else:
                    assert np.isclose(m, v.mean()) and np.isclose(s, v.std(), atol=1e-6)


def test_snapshot_refuses_future_entity_row():
    _, g, feats = toy_setup()
    t0 = np.array([g.t0])
    late = np.argmax(g.node_time["S"])
    try:
        snapshot_features(g, feats, "S", np.array([late]), t0)
        raise AssertionError("expected refusal")
    except AssertionError as e:
        assert "later than seed time" in str(e)
