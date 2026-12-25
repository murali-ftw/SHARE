"""Phase 4 control tests on toy and mini graphs. The real-graph shuffle checks are in
test_leakage_real.py (they need the loaded database)."""
import numpy as np
import pytest

from spatial.controls import forward_types, reverse_of, shuffle_graph
from spatial.ports import load_hades, load_tshare_l2
from spatial.sampling import TemporalNeighborSampler
from test_graph import all_seeds, mini_db, reference_reachable
from spatial.graph import build_graph
from toy import toy_setup


def check_shuffle(g, g2, stats, min_pct=50.0):
    for et in g.edge_types:
        assert g.num_edges(et) == g2.num_edges(et)  # per-relation counts
        for side, arr, arr2, nt in (("dst", g.edge_dst, g2.edge_dst, et[2]), ("src", g.edge_src, g2.edge_src, et[0])):
            assert np.array_equal(np.bincount(arr[et], minlength=g.num_nodes[nt]),
                                  np.bincount(arr2[et], minlength=g.num_nodes[nt])), (et, side)
        assert np.array_equal(g.edge_time[et], g2.edge_time[et])
    for et in forward_types(g):
        assert np.array_equal(g.edge_src[et], g2.edge_src[et])  # child endpoint stays on the edge row
        rv = reverse_of(et)
        assert np.array_equal(g2.edge_dst[et], g2.edge_src[rv]) and np.array_equal(g2.edge_src[et], g2.edge_dst[rv])
        changed = (g.edge_dst[et] != g2.edge_dst[et]).mean() * 100
        assert changed >= min_pct, (et, changed)
    assert all(s["degree_distribution_identical"] for s in stats)


def test_toy_shuffle_preserves_degrees_counts_and_changes_half():
    _, g, _ = toy_setup()
    g2, stats = shuffle_graph(g, run_seed=0)
    check_shuffle(g, g2, stats)
    g3, _ = shuffle_graph(g, run_seed=0)
    assert all(np.array_equal(g2.edge_dst[et], g3.edge_dst[et]) for et in g.edge_types)  # seeded
    g4, _ = shuffle_graph(g, run_seed=1)
    assert any(not np.array_equal(g2.edge_dst[et], g4.edge_dst[et]) for et in g.edge_types)


def test_shuffle_assertion_fires():
    _, gc = load_hades()
    with pytest.raises(AssertionError):
        gc.assert_shuffle_is_real([dict(relation=0, degree_distribution_identical=True, pct_endpoint_changed=10.0)])
    with pytest.raises(AssertionError):
        gc.assert_shuffle_is_real([dict(relation=0, degree_distribution_identical=False, pct_endpoint_changed=90.0)])


def test_ported_permutation_matches_between_sources():
    _, gc = load_hades()
    l2 = load_tshare_l2()
    r = [np.random.default_rng(0).integers(0, 9, 100), np.random.default_rng(1).integers(0, 4, 50)]
    a, _ = gc.permute_relations(r, 7)
    b, _ = l2.permute_relations(r, 7, cohort=None)
    assert all(np.array_equal(x, y) for x, y in zip(a, b))


@pytest.mark.parametrize("run_seed", [0, 1, 2])
def test_shuffled_mini_graph_has_no_future_rows(run_seed):
    """Leakage test of Phase 2 repeated on the shuffled graph. The mini graph is too small to
    move 50% of every relation's endpoints, so the 50% floor is not applied here (it is applied
    on the toy and the real graph)."""
    g = build_graph(mini_db())
    g2, _ = shuffle_graph(g, run_seed, min_pct_changed=0.0)
    s = TemporalNeighborSampler(g2, [100, 100])
    for nt, i, t in all_seeds(g2):
        ref_nodes, ref_edges = reference_reachable(g2, nt, i, t, 2)
        sub = s.sample(nt, [i], [t], np.random.default_rng(0))
        got_nodes = {(k, int(x)) for k, v in sub.node_gid.items() for x in v}
        got_edges = {(et, int(e)) for et, v in sub.edge_eid.items() for e in v}
        assert got_nodes == ref_nodes and got_edges == ref_edges
        for k, v in sub.node_gid.items():
            assert (g2.node_time[k][v] <= t).all()
        for et, v in sub.edge_eid.items():
            assert (g2.edge_time[et][v] <= t).all()


def test_cohort_permute_equals_ported_cohort_option():
    from spatial.controls import cohort_permute
    l2 = load_tshare_l2()
    r = np.random.default_rng(3)
    rels = [r.integers(0, 15, 300), r.integers(0, 6, 300)]
    coh = r.integers(0, 12, 300)
    a, _ = l2.permute_relations(rels, 11, cohort=coh)
    b, _ = cohort_permute(rels, [coh, coh], 11)
    assert all(np.array_equal(x, y) for x, y in zip(a, b))


def visible_counts(g, et, dst, t):
    from spatial.sampling import TemporalNeighborSampler
    return TemporalNeighborSampler(g, [1])._eligible_count(et, dst, t)


def check_cohort(g, g2, n_probe=3000, seed=0):
    """Per (edge timestamp, parent) counts identical, so every parent sees the same number of
    incoming f2p edges at every seed time t."""
    rng = np.random.default_rng(seed)
    for et in forward_types(g):
        k = lambda d: np.sort((g.edge_time[et] - g.t0) * (g.num_nodes[et[2]] + 1) + d[et])
        assert np.array_equal(k(g.edge_dst), k(g2.edge_dst)), et
        dst = rng.integers(0, g.num_nodes[et[2]], n_probe)
        t = rng.integers(g.t0, int(g.edge_time[et].max()) + 1, n_probe)
        assert np.array_equal(visible_counts(g, et, dst, t), visible_counts(g2, et, dst, t)), et


def test_toy_cohort_shuffle_preserves_visible_degrees():
    _, g, _ = toy_setup()
    g2, stats = shuffle_graph(g, run_seed=0, cohort=True, min_pct_changed=0.0)  # toy dates are mostly unique
    check_shuffle(g, g2, stats, min_pct=0.0)
    check_cohort(g, g2)
