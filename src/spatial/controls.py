"""Edge controls (Phase 3). Any model can run in any mode.

- "real":     the graph as built.
- "none":     no edges. Seeds are sampled with no hops and the model gets no edges, so
              every layer is the self-loop path ReLU(W0 h).
- "shuffled_cohort" (PRIMARY shuffle, user decision 2026-12-22): as "shuffled_global", but the
              permutation is drawn only within cohorts of edge rows with the same edge timestamp
              (the child row's time). For every parent, the number of incoming edges with
              timestamp <= t is then identical to the real graph's for every t, so the
              neighbourhood size visible at any seed time is preserved for f2p edges. This is
              the `cohort` option of the ported Temporal-SHARE `permute_relations`, computed by
              `cohort_permute` (vectorised; identical output to the port, tested).
- "shuffled_global" (sensitivity row; the Phase 3 shuffle, called "shuffled" in the first
              G3 records): per-relation permutation of edge endpoints, done ONCE per run seed on the full
              graph before any sampling. A relation here is one foreign key: the column of
              parent endpoints over that FK's edge rows is permuted (ported
              `permute_relations` from HADES_v4 graph_control.py, unedited). The child endpoint
              and the edge timestamp (the child row's time) stay on the edge row. The reverse
              type of the FK is rebuilt from the permuted forward type, so both directions
              stay mirror images. Every parent keeps its degree, every child keeps its single
              parent per FK, and every relation keeps its edge count. The ported
              `assert_shuffle_is_real` requires >= 50% of endpoints changed per relation.
              The time mask is applied by the sampler as for the real graph.
"""
from __future__ import annotations

import dataclasses

import numpy as np

from .graph import TemporalHeteroGraph
from .ports import load_hades

MODES = ("real", "shuffled_cohort", "shuffled_global", "none")
SHUFFLE_SEED_BASE = 2026  # shuffle seed = SHUFFLE_SEED_BASE + run seed


def forward_types(g: TemporalHeteroGraph):
    return [et for et in g.edge_types if et[1].startswith("f2p_")]


def reverse_of(et):
    return (et[2], "rev_" + et[1], et[0])


def cohort_permute(rel_list, cohort_list, seed: int):
    """Same result as the ported Temporal-SHARE `permute_relations(rel_list, seed, cohort)`
    when every relation has its own cohort array: one Generator; for each relation in order,
    for each cohort value in ascending order, `rng.permutation` of that cohort's rows (rows
    in ascending index order). Vectorised grouping instead of one full scan per cohort.
    -> (shuffled arrays, stats with the port's fields plus `cohort_degrees_identical`)."""
    rng = np.random.default_rng(seed)
    out, stats = [], []
    for j, (r, c) in enumerate(zip(rel_list, cohort_list)):
        r, c = np.asarray(r), np.asarray(c)
        order = np.argsort(c, kind="stable")
        cs = c[order]
        starts = np.r_[0, np.nonzero(cs[1:] != cs[:-1])[0] + 1, len(cs)]
        pi = np.arange(len(r))
        for a, b in zip(starts[:-1], starts[1:]):
            idx = order[a:b]
            pi[idx] = idx[rng.permutation(b - a)]
        sh = r[pi]
        n_ent = int(max(r.max(), sh.max())) + 1
        deg_b, deg_a = np.bincount(r, minlength=n_ent), np.bincount(sh, minlength=n_ent)
        # every (cohort, parent) pair occurs equally often before and after
        ck = (c.astype(np.int64) - c.min()) * n_ent
        same_cohort = np.array_equal(np.sort(ck + r), np.sort(ck + sh))
        stats.append(dict(relation=j, n_edges=int(len(r)), n_entities=int((deg_b > 0).sum()),
                          edges_endpoint_changed=int((sh != r).sum()),
                          pct_endpoint_changed=round(100.0 * float((sh != r).mean()), 4),
                          degree_distribution_identical=bool(np.array_equal(deg_b, deg_a)),
                          cohort_degrees_identical=bool(same_cohort), n_cohorts=int(len(starts) - 1),
                          expected_pct_unchanged_if_random=round(100.0 * float((deg_b.astype(float) ** 2).sum() / len(r) ** 2), 4)))
        out.append(sh)
    return out, stats


def shuffle_graph(g: TemporalHeteroGraph, run_seed: int, min_pct_changed: float = 50.0, cohort: bool = False):
    """-> (shuffled graph, per-relation stats). Raises AssertionError if the shuffle is not real.
    cohort=True: permute within groups of equal edge timestamp (mode "shuffled_cohort")."""
    _, gc = load_hades()
    fwd = forward_types(g)
    if cohort:
        shuffled, stats = cohort_permute([g.edge_dst[et] for et in fwd], [g.edge_time[et] for et in fwd],
                                         SHUFFLE_SEED_BASE + run_seed)
        assert all(s["cohort_degrees_identical"] for s in stats), "cohort shuffle changed a cohort's degrees"
    else:
        shuffled, stats = gc.permute_relations([g.edge_dst[et] for et in fwd], SHUFFLE_SEED_BASE + run_seed)
    gc.assert_shuffle_is_real(stats, min_pct_changed=min_pct_changed)
    esrc, edst = dict(g.edge_src), dict(g.edge_dst)
    for et, new_parent, st in zip(fwd, shuffled, stats):
        new_parent = np.asarray(new_parent, dtype=np.int64)
        edst[et] = new_parent
        esrc[reverse_of(et)] = new_parent
        st["relation"] = f"{et[0]}.{et[1][4:]} -> {et[2]}"
    g2 = dataclasses.replace(g, edge_src=esrc, edge_dst=edst, indptr={}, perm={}, key={})
    return g2.finalize(), stats


def graph_for_mode(g: TemporalHeteroGraph, mode: str, run_seed: int):
    if mode not in MODES:
        raise ValueError(mode)
    if mode == "shuffled_cohort":
        return shuffle_graph(g, run_seed, cohort=True)
    if mode == "shuffled_global":
        return shuffle_graph(g, run_seed)
    return g, None


def fanouts_for_mode(mode: str, fanouts: list[int]) -> list[int]:
    return [] if mode == "none" else list(fanouts)
