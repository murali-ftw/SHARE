"""spatial.scg_full: the full same-day graph path, its swaps, and one tiny end-to-end fit on validation."""
import numpy as np
import pytest
import torch

import spatial.train as T
from spatial import controls, scg_data as S, scg_full as F
from spatial.data import seed_arrays
from spatial.features import build_features
from spatial.models import build
from spatial.ports import load_tshare_l2
from spatial.sampling import collate


@pytest.fixture(scope="module")
def ctx():
    db = S.get_database()
    t = S.load_task(S.load_dataset(), "T1")
    return db, S.build_graph(db), t, build_features(db, t.val_timestamp)


def _sub(g, t, n=60, split="val", fan=(F.FULL,) * 3):
    ids, times, _ = seed_arrays(g, t, split)
    pick = np.random.default_rng(1).choice(len(ids), n, replace=False)
    return ids[pick], F.FullDaySampler(g, list(fan)).sample(S.NODE, ids[pick], times[pick])


def test_batch_is_every_node_and_edge_of_the_seed_days(ctx):
    _, g, t, _ = ctx
    seeds, sub = _sub(g, t)
    gid, days = sub.node_gid[S.NODE], np.unique(seeds // 40)
    assert np.array_equal(gid[:len(seeds)], seeds)
    assert sorted(gid) == sorted((days[:, None] * 40 + np.arange(40)).ravel())
    assert sum(len(v) for v in sub.edge_src.values()) == 9840 * len(days)
    for et in g.edge_types:
        e = sub.edge_eid[et]
        assert np.array_equal(gid[sub.edge_src[et]], g.edge_src[et][e]) and np.array_equal(gid[sub.edge_dst[et]], g.edge_dst[et][e])
        assert np.array_equal(np.sort(e), np.nonzero(np.isin(g.edge_dst[et] // 40, days))[0])


def test_nothing_later_than_the_seed_day(ctx):
    _, g, t, _ = ctx
    for split in ("train", "val"):
        _, sub = _sub(g, t, split=split)
        when, node_t = sub.seed_time[sub.node_seed[S.NODE]], g.node_time[S.NODE][sub.node_gid[S.NODE]]
        assert np.array_equal(node_t, when)
        for et in g.edge_types:
            assert np.array_equal(node_t[sub.edge_src[et]], node_t[sub.edge_dst[et]])
            assert (g.edge_time[et][sub.edge_eid[et]] <= when[sub.edge_dst[et]]).all()


def test_no_edge_mode_and_refusals(ctx):
    _, g, t, _ = ctx
    seeds, sub = _sub(g, t, fan=())
    assert np.array_equal(sub.node_gid[S.NODE], seeds) and not any(len(v) for v in sub.edge_src.values())
    with pytest.raises(ValueError):
        F.FullDaySampler(g, [10, 10, 10])
    ids, times, _ = seed_arrays(g, t, "val")
    with pytest.raises(AssertionError):
        F.FullDaySampler(g, [F.FULL]).sample(S.NODE, ids[[0, 0]], times[[0, 0]])


def test_seed_output_does_not_depend_on_the_batch(ctx):
    """Block-diagonal: a seed scored alone and inside a mixed batch gives the same value."""
    _, g, t, feats = ctx
    ids, times, _ = seed_arrays(g, t, "val")
    smp = F.FullDaySampler(g, [F.FULL] * 3)
    torch.manual_seed(0)
    m = build("share", feats, g.edge_types, hidden=64, n_layers=3, n_bases=10)
    torch.nn.init.normal_(m.head.weight)
    pick = np.array([5, 700, 6, 1301])
    with torch.no_grad():
        together = m(collate(smp.sample(S.NODE, ids[pick], times[pick]), feats, g))
        alone = torch.cat([m(collate(smp.sample(S.NODE, ids[[i]], times[[i]]), feats, g)) for i in pick])
    assert together.std() > 0 and torch.allclose(together, alone, atol=1e-4, rtol=1e-4)


def test_swaps_are_undone_and_targets_scaled():
    names = ("load_dataset", "load_task", "build_graph", "TemporalNeighborSampler", "labels", "predict", "TEST_LOCKS",
             "STAGE_A_TASKS", "TIMING_ONLY_TASKS")
    before, sh, layers = [getattr(T, n) for n in names], controls.shuffle_graph, dict(load_tshare_l2().LAYERS)
    with pytest.raises(RuntimeError):
        with F.installed("T3") as t:
            assert T.TemporalNeighborSampler is F.FullDaySampler and controls.shuffle_graph is S.shuffle_graph
            z = T.labels(t, t.get_table("train").df)
            assert abs(float(z.mean())) < 1e-4 and float(z.std()) == pytest.approx(1, abs=1e-3)
            raise RuntimeError
    assert all(a is getattr(T, n) for a, n in zip(before, names))
    assert controls.shuffle_graph is sh and load_tshare_l2().LAYERS == layers


@pytest.mark.skipif((T.REPO / S.SCG_LOCK.lockfile).exists(), reason="SCG lock present")
def test_fit_with_test_is_refused():
    with pytest.raises(PermissionError):
        F.fit("T1", "share", "real", 0, with_test=True)


def test_end_to_end_fit_on_validation(tmp_path):
    """One seed, one epoch, real training loop, regression task: metric recomputed from predictions in original units."""
    rec = F.fit("T3", "share", "real", 0, max_epochs=1, pred_path=tmp_path / "p.npz", log=lambda s: None)
    z = np.load(tmp_path / "p.npz")
    y = S.load_task(S.load_dataset(), "T3").get_table("val").df.label.to_numpy()
    assert len(z["val_pred"]) == 1760 and "test_pred" not in z and "test_metric" not in rec
    assert rec["val_metric"] == pytest.approx(np.abs(y - z["val_pred"]).mean() / y.mean())
    assert rec["epochs_run"] == 1 and rec["metric"] == "nmae" and rec["peak_rss_gb"] < 20
    s = rec["settings"]
    assert (s["hidden"], s["n_layers"], s["batch_size"], s["lr"]) == (64, 3, 512, 1e-3)
