"""Heterogeneous temporal graph built from a RelBench Database (Phase 2).

- One node type per table; node id = row position in the table's DataFrame.
- One directed edge type per FK (child -> parent, name ``f2p_<col>``) and its reverse
  (parent -> child, ``rev_f2p_<col>``). Edge k of an FK is the k-th child row with a
  non-null FK that resolves to an existing parent; the forward and reverse types share
  the same edge ids and the same edge timestamp.
- Timestamps are int64 seconds since the Unix epoch. A node's time is its row's time
  column; rows of tables without a time column ("static") get the earliest time in the
  database. An edge's time is the child row's time.
- For sampling, each edge type is indexed by destination (CSR). Within a destination the
  incoming edges are sorted by ``filter_time = max(edge time, source node time)``, so the
  edges usable at seed time t form a prefix found by binary search.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

EdgeType = tuple[str, str, str]


def to_seconds(ts) -> np.ndarray:
    """pandas/numpy datetimes -> int64 seconds since epoch."""
    a = pd.to_datetime(pd.Series(ts)).to_numpy(dtype="datetime64[s]")
    return a.astype(np.int64)


@dataclass
class TemporalHeteroGraph:
    node_types: list[str]
    num_nodes: dict[str, int]
    node_time: dict[str, np.ndarray]
    static: dict[str, bool]
    edge_types: list[EdgeType]
    edge_src: dict[EdgeType, np.ndarray]
    edge_dst: dict[EdgeType, np.ndarray]
    edge_time: dict[EdgeType, np.ndarray]
    fkey_of: dict[EdgeType, tuple[str, str, str]]  # edge type -> (child, col, parent)
    t0: int
    node_index: dict[str, pd.Index] = field(default_factory=dict)  # pkey value -> node id
    # CSR by destination, filled by finalize():
    indptr: dict[EdgeType, np.ndarray] = field(default_factory=dict)
    perm: dict[EdgeType, np.ndarray] = field(default_factory=dict)
    key: dict[EdgeType, np.ndarray] = field(default_factory=dict)
    dropped_fk_rows: dict[tuple[str, str], int] = field(default_factory=dict)

    def in_types(self, dst_type: str) -> list[EdgeType]:
        return [et for et in self.edge_types if et[2] == dst_type]

    def finalize(self) -> "TemporalHeteroGraph":
        for et in self.edge_types:
            src, dst = self.edge_src[et], self.edge_dst[et]
            ft = np.maximum(self.edge_time[et], self.node_time[et[0]][src]) - self.t0
            assert ft.min(initial=0) >= 0 and ft.max(initial=0) < 2**32
            order = np.lexsort((ft, dst))
            n_dst = self.num_nodes[et[2]]
            counts = np.bincount(dst, minlength=n_dst)
            indptr = np.zeros(n_dst + 1, dtype=np.int64)
            np.cumsum(counts, out=indptr[1:])
            self.indptr[et] = indptr
            self.perm[et] = order.astype(np.int64)
            self.key[et] = (dst[order].astype(np.int64) << 32) | ft[order].astype(np.int64)
        return self

    def num_edges(self, et: EdgeType) -> int:
        return len(self.edge_src[et])


def build_graph(db) -> TemporalHeteroGraph:
    tables = db.table_dict
    names = sorted(tables)
    times = [to_seconds(tables[n].df[tables[n].time_col]) for n in names if tables[n].time_col]
    t0 = int(min(t.min() for t in times))
    node_time, static, num_nodes, node_index = {}, {}, {}, {}
    for n in names:
        t = tables[n]
        num_nodes[n] = len(t.df)
        static[n] = t.time_col is None
        if static[n]:
            node_time[n] = np.full(len(t.df), t0, dtype=np.int64)
        else:
            nt = to_seconds(t.df[t.time_col])
            if (nt < t0).any():
                raise ValueError(f"{n}: time before t0")
            node_time[n] = nt
        if t.pkey_col is not None:
            idx = pd.Index(t.df[t.pkey_col].to_numpy())
            if not idx.is_unique:
                raise ValueError(f"{n}.{t.pkey_col} is not unique")
            node_index[n] = idx
    ets, esrc, edst, etime, fkey_of, dropped = [], {}, {}, {}, {}, {}
    for child in names:
        t = tables[child]
        for col, parent in sorted(t.fkey_col_to_pkey_table.items()):
            vals = t.df[col]
            ok = vals.notna().to_numpy().copy()
            pidx = np.full(len(vals), -1, dtype=np.int64)
            pidx[ok] = node_index[parent].get_indexer(vals[ok].to_numpy())
            ok &= pidx >= 0
            dropped[(child, col)] = int(len(vals) - ok.sum())
            c = np.nonzero(ok)[0].astype(np.int64)
            p = pidx[ok]
            et_time = node_time[child][c]
            fwd = (child, f"f2p_{col}", parent)
            rev = (parent, f"rev_f2p_{col}", child)
            for et, s, d in ((fwd, c, p), (rev, p, c)):
                ets.append(et)
                esrc[et], edst[et], etime[et] = s, d, et_time
                fkey_of[et] = (child, col, parent)
    g = TemporalHeteroGraph(
        node_types=names, num_nodes=num_nodes, node_time=node_time, static=static,
        edge_types=ets, edge_src=esrc, edge_dst=edst, edge_time=etime, fkey_of=fkey_of,
        t0=t0, node_index=node_index, dropped_fk_rows=dropped,
    )
    return g.finalize()
