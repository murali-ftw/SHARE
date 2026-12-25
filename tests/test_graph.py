"""Leakage tests on a mini graph with known future rows (Phase 2.4)."""
import numpy as np
import pandas as pd
import pytest
from relbench.base import Database, Table

from spatial.graph import build_graph, to_seconds
from spatial.sampling import TemporalNeighborSampler

D = lambda s: pd.Timestamp(s)


def mini_db():
    # A: static parent. B: timed parent. C: child of A and B. E: child of C (3-level chain).
    A = pd.DataFrame({"a_id": [0, 1]})
    B = pd.DataFrame({"b_id": [10, 11, 12], "bt": [D("2001-01-01"), D("2005-01-01"), D("2001-06-01")]})
    C = pd.DataFrame({
        "c_id": [100, 101, 102, 103, 104],
        "a": [0, 0, 0, 1, 1],
        "b": [10, 10, 11, 12, 10],
        "ct": [D("2001-02-01"), D("2006-01-01"), D("2001-03-01"), D("2001-07-01"), D("2003-01-01")],
    })
    E = pd.DataFrame({"e_id": [1000, 1001, 1002], "c": [100, 100, 102],
                      "et": [D("2001-04-01"), D("2007-01-01"), D("2001-05-01")]})
    return Database({
        "A": Table(A, {}, "a_id", None),
        "B": Table(B, {}, "b_id", "bt"),
        "C": Table(C, {"a": "A", "b": "B"}, "c_id", "ct"),
        "E": Table(E, {"c": "C"}, "e_id", "et"),
    })


def reference_reachable(g, seed_type, seed, t, hops):
    """Brute force: every (edge type, edge id) and node usable within `hops` of the seed."""
    nodes = {(seed_type, seed)}
    frontier = {(seed_type, seed)}
    edges = set()
    for _ in range(hops):
        new = set()
        for et in g.edge_types:
            src, dst, etime = g.edge_src[et], g.edge_dst[et], g.edge_time[et]
            for e in range(len(src)):
                if (et[2], int(dst[e])) in frontier and etime[e] <= t and g.node_time[et[0]][src[e]] <= t:
                    edges.add((et, e))
                    new.add((et[0], int(src[e])))
        nodes |= new
        frontier = new
    return nodes, edges


def all_seeds(g):
    for nt in g.node_types:
        for i in range(g.num_nodes[nt]):
            for ts in ["2001-02-15", "2001-06-15", "2002-01-01", "2010-01-01"]:
                t = int(to_seconds([D(ts)])[0])
                if g.node_time[nt][i] <= t:
                    yield nt, i, t


def test_mini_graph_shape():
    g = build_graph(mini_db())
    assert len(g.edge_types) == 6  # 3 FKs x 2 directions
    assert g.static == {"A": True, "B": False, "C": False, "E": False}
    assert (g.node_time["A"] == g.t0).all()


@pytest.mark.parametrize("fanout", [100, 1])
def test_no_future_rows_within_two_hops(fanout):
    g = build_graph(mini_db())
    s = TemporalNeighborSampler(g, [fanout, fanout])
    seen_types = set()
    for nt, i, t in all_seeds(g):
        ref_nodes, ref_edges = reference_reachable(g, nt, i, t, 2)
        sub = s.sample(nt, [i], [t], np.random.default_rng(0))
        got_nodes = {(k, int(x)) for k, v in sub.node_gid.items() for x in v}
        got_edges = {(et, int(e)) for et, v in sub.edge_eid.items() for e in v}
        for k, v in sub.node_gid.items():
            assert (g.node_time[k][v] <= t).all(), (k, nt, i, t)
        for et, v in sub.edge_eid.items():
            assert (g.edge_time[et][v] <= t).all(), (et, nt, i, t)
            seen_types.add(et)
        assert got_nodes <= ref_nodes and got_edges <= ref_edges
        if fanout == 100:  # fanout above every degree: sampling must be exact
            assert got_nodes == ref_nodes and got_edges == ref_edges
    # every edge type, forward and reverse, was exercised
    assert seen_types == set(g.edge_types)


def test_known_future_rows_are_blocked():
    g = build_graph(mini_db())
    s = TemporalNeighborSampler(g, [100, 100])
    t = int(to_seconds([D("2002-01-01")])[0])
    # Seed B row 10 (b_id 10): C rows 100 and 104 (2003, future) and 101 (2006, future).
    sub = s.sample("B", [0], [t], np.random.default_rng(0))
    c_ids = set(g.node_index["C"][sub.node_gid["C"]])
    assert c_ids == {100}
    # Seed A row 0: C rows 100, 102 (C 101 future); hop 2 from C 102 must not reach B 11 (2005).
    sub = s.sample("A", [0], [t], np.random.default_rng(0))
    assert set(g.node_index["C"][sub.node_gid["C"]]) == {100, 102}
    assert 11 not in set(g.node_index["B"][sub.node_gid["B"]])
    # Seed C 100: hop 2 via A must not reach C 101 (future); E 1001 (future) is not reached.
    sub = s.sample("C", [0], [t], np.random.default_rng(0))
    assert 101 not in set(g.node_index["C"][sub.node_gid["C"]])
    assert set(g.node_index["E"][sub.node_gid["E"]]) == {1000}


def test_sampler_without_replacement_and_seeded():
    rng = np.random.default_rng(1)
    n = 40
    C = pd.DataFrame({"c_id": range(n), "a": [0] * n, "ct": [D("2001-01-01")] * n})
    db = Database({"A": Table(pd.DataFrame({"a_id": [0]}), {}, "a_id", None),
                   "C": Table(C, {"a": "A"}, "c_id", "ct")})
    g = build_graph(db)
    s = TemporalNeighborSampler(g, [7])
    t = int(to_seconds([D("2002-01-01")])[0])
    hits = np.zeros(n)
    for r in range(2000):
        sub = s.sample("A", [0], [t], rng)
        ids = sub.node_gid["C"]
        assert len(ids) == 7 and len(set(ids)) == 7
        hits[ids] += 1
    # uniform: each node picked with probability 7/40
    assert np.abs(hits / 2000 - 7 / 40).max() < 0.04
    a = s.sample("A", [0], [t], np.random.default_rng(5)).node_gid["C"]
    b = s.sample("A", [0], [t], np.random.default_rng(5)).node_gid["C"]
    assert (a == b).all()
