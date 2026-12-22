"""Edge controls (Phase 3). Any model can run in any mode.

- "real":     the graph as built.
- "none":     no edges. Seeds are sampled with no hops and the model gets no edges, so
              every layer is the self-loop path ReLU(W0 h).
- "shuffled": per-relation permutation of edge endpoints, done ONCE per run seed on the full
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

MODES = ("real", "shuffled", "none")
SHUFFLE_SEED_BASE = 2026  # shuffle seed = SHUFFLE_SEED_BASE + run seed


def forward_types(g: TemporalHeteroGraph):
    return [et for et in g.edge_types if et[1].startswith("f2p_")]


def reverse_of(et):
    return (et[2], "rev_" + et[1], et[0])


def shuffle_graph(g: TemporalHeteroGraph, run_seed: int, min_pct_changed: float = 50.0):
    """-> (shuffled graph, per-relation stats). Raises AssertionError if the shuffle is not real."""
    _, gc = load_hades()
    fwd = forward_types(g)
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
    if mode == "shuffled":
        return shuffle_graph(g, run_seed)
    return g, None


def fanouts_for_mode(mode: str, fanouts: list[int]) -> list[int]:
    return [] if mode == "none" else list(fanouts)
