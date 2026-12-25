"""Day-cohort shuffle (spatial.olist_data.shuffle_graph) and the reach measure of olist_shuffle_check.py. Structure only."""
import importlib.util

import numpy as np
import pytest

from spatial import controls, lock, olist_data as D
from spatial.sampling import TemporalNeighborSampler

_spec = importlib.util.spec_from_file_location("olist_shuffle_check", lock.REPO / "scripts/07-olist/olist_shuffle_check.py")
C = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(C)


@pytest.fixture(scope="module", params=["day cohort", "global"])
def shuffled(request, ctx):
    return request.param, *D.shuffle_graph(ctx.g, 0, cohort=request.param == "day cohort")


def test_equal_timestamp_cohorts_are_refused(ctx):
    """Why the wrapper exists: Stage A's cohort shuffle is below its own floor on Olist."""
    with pytest.raises(AssertionError, match="floor 50"):
        D._SHUFFLE(ctx.g, 0, cohort=True)


def test_floor_times_and_degrees(ctx, shuffled):
    kind, g2, stats = shuffled
    g = ctx.g
    assert len(stats) == 9 and all(s["pct_endpoint_changed"] >= 50 for s in stats)
    for et in controls.forward_types(g):
        rev = controls.reverse_of(et)
        assert (g2.edge_src[et] == g.edge_src[et]).all() and (g2.edge_time[et] == g.edge_time[et]).all()
        assert (g2.edge_src[rev] == g2.edge_dst[et]).all() and (g2.edge_dst[rev] == g2.edge_src[et]).all()
        day = g.edge_time[et] // D.DAY_S if kind == "day cohort" else 0 * g.edge_time[et]
        pair = lambda dst: np.sort((day - day.min()) * g.num_nodes[et[2]] + dst)
        assert (pair(g.edge_dst[et]) == pair(g2.edge_dst[et])).all()  # every parent keeps its edges per day (in total)


def test_floor_is_enforced(ctx):
    with pytest.raises(AssertionError, match="floor"):
        D.shuffle_graph(ctx.g, 0, min_pct_changed=99.9, cohort=True)


def test_no_later_row_and_no_own_review_after_the_shuffle(ctx, shuffled):
    _, g2, _ = shuffled
    ids = np.random.default_rng(1).choice(np.nonzero(g2.node_time["orders"] < D.TEST_START.timestamp())[0], 3000, replace=False)
    sub = TemporalNeighborSampler(g2, [3, 3, 3, 2, 2]).sample("orders", ids, g2.node_time["orders"][ids], np.random.default_rng(0))
    for nt, gid in sub.node_gid.items():
        assert g2.static[nt] or (g2.node_time[nt][gid] <= sub.seed_time[sub.node_seed[nt]]).all()
    own = ctx.g.edge_dst[("reviews", "f2p_order_id", "orders")]
    assert (own[sub.node_gid["reviews"]] != ids[sub.node_seed["reviews"]]).all()


def test_installed_for_graph_fits(monkeypatch):
    from spatial import data
    for k in ("load_dataset", "load_task", "STAGE_A_TASKS", "TIMING_ONLY_TASKS"):
        monkeypatch.setattr(data, k, getattr(data, k))
    for k in ("shuffle_graph", "graph_for_mode"):
        monkeypatch.setattr(controls, k, getattr(controls, k))
    import sys
    for m in ("spatial.train", "spatial.runner"):
        for k in ("load_dataset", "load_task", "STAGE_A_TASKS"):
            if m in sys.modules and hasattr(sys.modules[m], k):
                monkeypatch.setattr(sys.modules[m], k, getattr(sys.modules[m], k))
    D.install()
    assert controls.shuffle_graph is D.shuffle_graph and data.load_task is D.load_task
    assert controls.graph_for_mode is D.graph_for_mode


def test_own_edges_kept(ctx):
    """Sensitivity arm: own item and payment edges real in both directions, everything else as in the primary shuffle."""
    g, (primary, _), (kept, stats) = ctx.g, D.shuffle_graph(ctx.g, 3, cohort=True), D.graph_for_mode(ctx.g, D.OWN_KEPT, 3)
    own = {e for et in D.OWN_RELATIONS for e in (et, controls.reverse_of(et))}
    assert len(own) == 4 and own < set(g.edge_types)
    for et in g.edge_types:
        want = g if et in own else primary
        for part in ("edge_src", "edge_dst", "edge_time", "perm", "indptr"):
            assert np.array_equal(getattr(kept, part)[et], getattr(want, part)[et]), (part, et)
    assert sorted(s["pct_endpoint_changed"] >= 50 for s in stats) == [False] * 2 + [True] * 7
    for mode in ("real", "none"):
        assert D.graph_for_mode(g, mode, 0) == (g, None)
    with pytest.raises(ValueError):
        D.graph_for_mode(g, "own", 0)


def _walk(g, x, t, target):
    """Plain breadth-first search over the rows visible at t, at most C.DEPTH hops."""
    front, found = {("orders", x)}, False
    seen = set(front)
    for _ in range(C.DEPTH):
        new = set()
        for nt, i in front:
            for et in g.in_types(nt):
                e = g.perm[et][g.indptr[et][i]:g.indptr[et][i + 1]]
                src = g.edge_src[et][e]
                ok = np.maximum(g.edge_time[et][e], g.node_time[et[0]][src]) <= t
                new |= {(et[0], int(s)) for s in src[ok]}
        front = new - seen
        seen |= front
        found |= any(nt == target and i != x and (target != "orders" or g.node_time[nt][i] < t) for nt, i in front)
        if found:
            break
    return found


@pytest.mark.parametrize("which", ["real", "day cohort"])
def test_first_visible_equals_a_plain_search(ctx, which):
    g = ctx.g if which == "real" else D.shuffle_graph(ctx.g, 0, cohort=True)[0]
    t = g.node_time["orders"]
    early = np.argsort(t)[:4000]  # early orders: small neighbourhoods and both outcomes occur
    ids = np.random.default_rng(0).choice(early, 60, replace=False)
    for target in ("orders", "reviews"):
        got = C.first_visible(g, target)[ids] <= t[ids]
        assert got.tolist() == [_walk(g, i, t[i], target) for i in ids] and 0 < got.sum() < len(ids)
