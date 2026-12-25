"""Full-neighbourhood path for SCG graph fits: no sampling, every seed sees its whole same-day graph.

A batch of seeds (product, day) becomes a block-diagonal graph with one block per distinct day in the batch: that
day's 40 nodes and all 9,840 directed edges. Seeds of the same day share a block. FullDaySampler returns the same
Subgraph object as spatial.sampling.TemporalNeighborSampler, so collate, the models and the training loop of
spatial.train are used unedited (same optimiser, early stopping, seeds, 20 GB memory stop).

`installed()` swaps the SCG loaders, graph builder, shuffle and sampler into spatial.train and spatial.controls for
the duration of a fit and restores the originals after it. For T3-T5 it also gives the loss the standardised train
target and turns predictions back into original units before any metric is computed.
"""
from __future__ import annotations

import contextlib

import numpy as np

import spatial.train as T  # imports torch; refuses to load next to LightGBM

from . import aw_layers, controls, scg_data
from .sampling import Subgraph
from .scg_data import NODE

DEPTH = 3  # AW's depth
LAYER = "edgewise"  # AW's layer implementation (spatial.aw_layers)
FULL = "full_same_day"


class FullDaySampler:
    """Constructor and sample() signature of TemporalNeighborSampler. fanouts [] (mode "none") gives seeds only."""

    def __init__(self, graph: scg_data.SCGGraph, fanouts: list):
        if any(f != FULL for f in fanouts):
            raise ValueError(f"SCG uses the full same-day graph, not a fanout: {fanouts}")
        self.g, self.use_edges = graph, len(fanouts) > 0

    def sample(self, seed_type: str, seed_nodes, seed_times, rng=None) -> Subgraph:
        g, P = self.g, self.g.n_products
        seeds = np.asarray(seed_nodes, dtype=np.int64)
        times = np.asarray(seed_times, dtype=np.int64)
        assert seed_type == NODE and len(np.unique(seeds)) == len(seeds), "seeds must be distinct product-days"
        assert (g.node_time[NODE][seeds] == times).all(), "a seed's sampler time must be its own day"
        empty = np.zeros(0, dtype=np.int64)
        n = len(seeds)
        if not self.use_edges:
            none = {et: empty for et in g.edge_types}
            return Subgraph(NODE, times, {NODE: seeds}, {NODE: np.arange(n)}, {NODE: np.zeros(n, dtype=np.int64)},
                            none, dict(none), dict(none))
        days, first, block = np.unique(seeds // P, return_index=True, return_inverse=True)
        # local ids: seeds first, in seed order (GraphModel reads the first num_seeds rows), then the other nodes
        local = np.full(len(days) * P, -1, dtype=np.int64)
        local[block * P + seeds % P] = np.arange(n)
        rest = np.nonzero(local < 0)[0]
        local[rest] = n + np.arange(len(rest))
        gid = np.concatenate([seeds, days[rest // P] * P + rest % P])
        owner = np.concatenate([np.arange(n), first[rest // P]])  # any seed of the node's day: same sampler time
        hop = np.concatenate([np.zeros(n, dtype=np.int64), np.ones(len(rest), dtype=np.int64)])
        base = (np.arange(len(days), dtype=np.int64) * P)[:, None]
        es, ed, ee = {}, {}, {}
        for fam, (a, b) in g.pairs.items():
            s, d = local[(base + a[None, :]).ravel()], local[(base + b[None, :]).ravel()]
            eid = (days[:, None] * len(a) + np.arange(len(a))[None, :]).ravel()
            fwd, rev = scg_data.edge_types(fam)
            es[fwd], ed[fwd], ee[fwd] = s, d, eid
            es[rev], ed[rev], ee[rev] = d, s, eid
        return Subgraph(NODE, times, {NODE: gid}, {NODE: owner}, {NODE: hop}, es, ed, ee)


@contextlib.contextmanager
def installed(task_name: str, upto_test: bool = False):
    from .ports import load_tshare_l2
    task = scg_data.load_task(scg_data.load_dataset(upto_test=upto_test), task_name)
    regression = task.task_type.value == "regression"
    raw_labels, raw_predict = T.labels, T.predict

    def labels(t, df):  # spatial.train uses this for the training target only
        y = raw_labels(t, df)
        return t.standardise(y).astype(np.float32) if regression else y

    def predict(*a, **k):
        p = raw_predict(*a, **k)
        return task.rescale(p) if regression else p

    swaps = [(T, "load_dataset", lambda: scg_data.load_dataset(upto_test=upto_test)),
             (T, "load_task", scg_data.load_task), (T, "STAGE_A_TASKS", scg_data.SCG_TASKS),
             (T, "TIMING_ONLY_TASKS", ()), (T, "build_graph", scg_data.build_graph),
             (T, "TemporalNeighborSampler", FullDaySampler), (T, "labels", labels), (T, "predict", predict),
             (T, "TEST_LOCKS", (scg_data.SCG_LOCK,)), (controls, "shuffle_graph", scg_data.shuffle_graph)]
    saved = [(m, k, getattr(m, k)) for m, k, _ in swaps]
    layers = load_tshare_l2().LAYERS
    saved_layers = dict(layers)
    try:
        for m, k, v in swaps:
            setattr(m, k, v)
        aw_layers.install(LAYER)
        yield task
    finally:
        for m, k, v in saved:
            setattr(m, k, v)
        layers.update(saved_layers)


def settings() -> dict:
    """The frozen settings at depth 3; the fanout entry records that nothing is sampled."""
    return dict(T.depth_settings(DEPTH), fanouts=[FULL] * DEPTH)


def fit(task_name: str, kind: str, mode: str, seed: int, with_test: bool = False, max_epochs: int | None = None,
        pred_path=None, log=print) -> dict:
    with installed(task_name, upto_test=with_test) as task:
        rec = T.fit(task_name, kind, mode, seed, settings=settings(), with_test=with_test, max_epochs=max_epochs,
                    test_lock=scg_data.SCG_LOCK if with_test else None, pred_path=pred_path, log=log)
    rec.update(dataset="supplygraph", layer_impl=LAYER, neighbourhood=FULL,
               target_mean=task.target_mean, target_std=task.target_std)
    return rec
