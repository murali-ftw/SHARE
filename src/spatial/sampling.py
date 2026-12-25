"""Seeded temporal neighbour sampler with a fixed fanout per hop (Phase 2).

For a seed (node, time t) only edges with edge time <= t whose source node has time <= t
are eligible, at every hop (the limit is always the seed's t, never an intermediate node's
time). At each hop and for each incoming edge type of a frontier node, up to ``fanout``
eligible edges are drawn uniformly without replacement (Floyd's algorithm, vectorised);
if fewer are eligible, all are taken.

Sampling is disjoint per seed and not deduplicated: the result is a tree of depth
len(fanouts) per seed. Messages flow along sampled edges from the sampled neighbour (src)
to the node it was sampled for (dst).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .features import TableFeatures, age_feature
from .graph import EdgeType, TemporalHeteroGraph

PLACEHOLDER_FANOUT = [10, 10]  # feasibility placeholder only (prompt, Phase 2.3)


@dataclass
class Subgraph:
    seed_type: str
    seed_time: np.ndarray  # int64 seconds, one per seed
    node_gid: dict[str, np.ndarray]  # global node id per local node
    node_seed: dict[str, np.ndarray]  # index of the seed each local node belongs to
    node_hop: dict[str, np.ndarray]
    edge_src: dict[EdgeType, np.ndarray]  # local index into node arrays of et[0]
    edge_dst: dict[EdgeType, np.ndarray]  # local index into node arrays of et[2]
    edge_eid: dict[EdgeType, np.ndarray]  # global edge id within et

    @property
    def seed_local(self) -> np.ndarray:
        # Seeds are the first len(seed_time) nodes of the seed type, in seed order.
        return np.arange(len(self.seed_time))


def _floyd(n: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """For each row with n_i > k, k distinct uniform offsets in [0, n_i)."""
    q = len(n)
    S = np.full((q, k), -1, dtype=np.int64)
    for i in range(k):
        j = n - k + i
        t = np.floor(rng.random(q) * (j + 1)).astype(np.int64)
        t = np.minimum(t, j)
        dup = (S[:, :i] == t[:, None]).any(axis=1)
        S[:, i] = np.where(dup, j, t)
    return S


class TemporalNeighborSampler:
    def __init__(self, graph: TemporalHeteroGraph, fanouts: list[int]):
        self.g = graph
        self.fanouts = list(fanouts)

    def _eligible_count(self, et: EdgeType, dst: np.ndarray, t: np.ndarray) -> np.ndarray:
        g = self.g
        q = (dst.astype(np.int64) << 32) | (t - g.t0).astype(np.int64)
        hi = np.searchsorted(g.key[et], q, side="right")
        return hi - g.indptr[et][dst]

    def sample(self, seed_type: str, seed_nodes, seed_times, rng: np.random.Generator) -> Subgraph:
        g = self.g
        seed_nodes = np.asarray(seed_nodes, dtype=np.int64)
        seed_times = np.asarray(seed_times, dtype=np.int64)
        assert (seed_times >= g.t0).all(), "seed time before the database start"
        gid = {nt: [] for nt in g.node_types}
        sid = {nt: [] for nt in g.node_types}
        hop = {nt: [] for nt in g.node_types}
        count = {nt: 0 for nt in g.node_types}
        es = {et: [] for et in g.edge_types}
        ed = {et: [] for et in g.edge_types}
        ee = {et: [] for et in g.edge_types}

        def add(nt, ids, seeds, h):
            start = count[nt]
            gid[nt].append(ids)
            sid[nt].append(seeds)
            hop[nt].append(np.full(len(ids), h, dtype=np.int64))
            count[nt] += len(ids)
            return np.arange(start, start + len(ids), dtype=np.int64)

        frontier = {seed_type: (seed_nodes, np.arange(len(seed_nodes)), add(seed_type, seed_nodes, np.arange(len(seed_nodes)), 0))}
        for h, k in enumerate(self.fanouts, start=1):
            nxt: dict[str, list] = {}
            for dst_type, (dst_gid, dst_seed, dst_local) in frontier.items():
                if len(dst_gid) == 0:
                    continue
                t = seed_times[dst_seed]
                for et in g.in_types(dst_type):
                    n = self._eligible_count(et, dst_gid, t)
                    take = np.minimum(n, k)
                    rows = np.repeat(np.arange(len(dst_gid)), take)
                    if len(rows) == 0:
                        continue
                    # Offsets within the eligible prefix: rows with n <= k take 0..n-1;
                    # rows with n > k get k distinct uniform offsets.
                    pos = np.concatenate([[0], np.cumsum(take)])
                    offs = np.arange(len(rows), dtype=np.int64) - pos[rows]
                    big_rows = np.nonzero(n > k)[0]
                    if len(big_rows):
                        S = _floyd(n[big_rows], k, rng)
                        S.sort(axis=1)
                        idx = (pos[big_rows][:, None] + np.arange(k)[None, :]).ravel()
                        offs[idx] = S.ravel()
                    p = g.indptr[et][dst_gid[rows]] + offs
                    eid = g.perm[et][p]
                    src_gid = g.edge_src[et][eid]
                    src_seed = dst_seed[rows]
                    src_local = add(et[0], src_gid, src_seed, h)
                    es[et].append(src_local)
                    ed[et].append(dst_local[rows])
                    ee[et].append(eid)
                    nxt.setdefault(et[0], []).append((src_gid, src_seed, src_local))
            frontier = {nt: tuple(np.concatenate(parts) for parts in zip(*v)) for nt, v in nxt.items()}

        cat = lambda d: {key: (np.concatenate(v) if v else np.zeros(0, dtype=np.int64)) for key, v in d.items()}
        return Subgraph(seed_type, seed_times, cat(gid), cat(sid), cat(hop), cat(es), cat(ed), cat(ee))


@dataclass
class Batch:
    seed_type: str
    num_seeds: int
    x_num: dict[str, torch.Tensor]
    x_cat: dict[str, torch.Tensor]
    edge_index: dict[EdgeType, torch.Tensor]  # [2, E] (src local, dst local)

    def to(self, device) -> "Batch":
        """The same batch on `device` (on the CPU the tensors themselves, not copies)."""
        mv = lambda d: {k: v.to(device) for k, v in d.items()}
        return Batch(self.seed_type, self.num_seeds, mv(self.x_num), mv(self.x_cat), mv(self.edge_index))


def collate(sub: Subgraph, feats: dict[str, TableFeatures], graph: TemporalHeteroGraph) -> Batch:
    x_num, x_cat = {}, {}
    for nt, ids in sub.node_gid.items():
        if len(ids) == 0:
            continue
        tf = feats[nt]
        xn = tf.x_num[ids]
        if tf.has_time:
            age = age_feature(graph.node_time[nt][ids], sub.seed_time[sub.node_seed[nt]])
            xn = np.concatenate([xn, age[:, None]], axis=1)
        x_num[nt] = torch.from_numpy(np.ascontiguousarray(xn, dtype=np.float32))
        x_cat[nt] = torch.from_numpy(np.ascontiguousarray(tf.x_cat[ids]))
    ei = {}
    for et in sub.edge_src:
        if len(sub.edge_src[et]):
            ei[et] = torch.from_numpy(np.stack([sub.edge_src[et], sub.edge_dst[et]]))
    return Batch(sub.seed_type, len(sub.seed_time), x_num, x_cat, ei)
