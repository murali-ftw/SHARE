"""Planted-graph control: data injection into train.fit, LOCK_planted, and the shared relation feature map."""
import subprocess
import types
from pathlib import Path

import numpy as np
import pytest
import torch

from spatial import lock, planted, train
from spatial.features import build_features
from spatial.graph import build_graph
from spatial.models import build
from spatial.models.encoder import FeatureEncoder
from spatial.sampling import TemporalNeighborSampler, collate
from toy import toy_batch, toy_setup

REPO = Path(__file__).resolve().parents[1]
SMALL = planted.Cell(R=3, skew="heavy", regime="distinct", n_nodes=60, total_rows=900)


@pytest.fixture(scope="module")
def small():
    ds, task = planted.make(SMALL)
    db = task.get_db()
    return ds, task, db, build_graph(db), build_features(db, ds.val_timestamp)


def _encoder_at(commit: str):
    """FeatureEncoder class as it was at `commit` (before the shared-map option)."""
    src = subprocess.run(["git", "-C", str(REPO), "show", f"{commit}:src/spatial/models/encoder.py"],
                         capture_output=True, text=True, check=True).stdout
    src = src.replace("from ..features import TableFeatures", "from spatial.features import TableFeatures")
    mod = types.ModuleType("old_encoder")
    exec(compile(src, "old_encoder", "exec"), mod.__dict__)
    return mod.FeatureEncoder


def test_default_encoder_is_bit_identical_to_x():
    _, g, feats = toy_setup()
    batch, _ = toy_batch(g, feats)
    torch.manual_seed(3)
    old = _encoder_at("5ccdb95")(feats, 64)
    torch.manual_seed(3)
    new = FeatureEncoder(feats, 64)
    so, sn = old.state_dict(), new.state_dict()
    assert list(so) == list(sn)
    assert all(torch.equal(so[k], sn[k]) for k in so)
    ho, hn = old(batch.x_num, batch.x_cat), new(batch.x_num, batch.x_cat)
    assert all(torch.equal(ho[k], hn[k]) for k in ho)
    after_new = torch.get_rng_state()
    torch.manual_seed(3)
    _encoder_at("5ccdb95")(feats, 64)
    assert torch.equal(after_new, torch.get_rng_state())  # same random-number consumption


def test_flag_false_passes_no_encoder_argument(small):
    assert train.encoder_kwargs(dict(train.SETTINGS), small[1]) == {}
    assert train.encoder_kwargs(dict(train.SETTINGS, shared_relation_feature_map=False), small[1]) == {}


def test_shared_map_shares_relation_tables_only(small):
    ds, task, db, g, feats = small
    kw = train.encoder_kwargs(dict(train.SETTINGS, shared_relation_feature_map=True), task)
    enc = FeatureEncoder(feats, 64, **kw)
    assert enc.key["nodes"] == "nodes"
    assert {enc.key[f"rel_{r}"] for r in range(1, SMALL.R + 1)} == {"__shared_relations"}
    assert sorted(enc.lin) == ["__shared_relations", "nodes"]
    own = FeatureEncoder(feats, 64)
    n = lambda m: sum(p.numel() for p in m.parameters())
    rel = own.lin["rel_1"].weight.numel() + own.bias["rel_1"].numel()
    assert n(own) - n(enc) == (SMALL.R - 1) * rel
    # identical inputs in two relation tables give identical encodings
    x = torch.randn(5, feats["rel_1"].num_dim)
    out = enc({"rel_1": x, "rel_2": x}, {"rel_1": torch.zeros(5, 0, dtype=torch.long),
                                         "rel_2": torch.zeros(5, 0, dtype=torch.long)})
    assert torch.equal(out["rel_1"], out["rel_2"])
    out = own({"rel_1": x, "rel_2": x}, {"rel_1": torch.zeros(5, 0, dtype=torch.long),
                                         "rel_2": torch.zeros(5, 0, dtype=torch.long)})
    assert not torch.equal(out["rel_1"], out["rel_2"])


@pytest.mark.parametrize("kind", ["share", "rgcn", "rgat", "gat", "sage"])
def test_shared_map_builds_and_runs_for_every_model(small, kind):
    ds, task, db, g, feats = small
    kw = train.encoder_kwargs(dict(train.SETTINGS, shared_relation_feature_map=True), task)
    m = build(kind, feats, g.edge_types, n_bases=10, **kw)
    sampler = TemporalNeighborSampler(g, [10, 10])
    ids, t, _ = train.seed_arrays(g, task, "train")
    b = collate(sampler.sample("nodes", ids[:16], t[:16], np.random.default_rng(0)), feats, g)
    assert m(b).shape == (16,)
    assert len(m.encoder.lin) == 2


def test_shared_map_layout_mismatch_raises():
    _, g, feats = toy_setup()
    with pytest.raises(ValueError, match="feature layout"):
        FeatureEncoder(feats, 64, shared_feature_group=lambda n: "all")


@pytest.fixture
def no_planted_lock(tmp_path, monkeypatch):
    """lock.PLANTED points at files that do not exist, whatever the real prereg/ holds, and generating a test table
    fails the test: so nothing here can open one, even once the owner has written the real prereg/LOCK_planted."""
    absent = lock.LockSpec(str(tmp_path / "addendum_planted.md"), str(tmp_path / "LOCK_planted"))
    monkeypatch.setattr(lock, "PLANTED", absent)
    monkeypatch.setattr(train, "PLANTED_TEST_LOCKS", (absent,))
    get_table = planted.PlantedTask.get_table

    def guarded(self, split, *a, **kw):
        if split == "test":
            pytest.fail("a planted test table was opened")
        return get_table(self, split, *a, **kw)

    monkeypatch.setattr(planted.PlantedTask, "get_table", guarded)


def test_planted_test_split_goes_through_lock_planted(no_planted_lock):
    ds, task = planted.make(SMALL)
    with pytest.raises(lock.TestSplitLocked, match="LOCK_planted|addendum_planted"):
        task.get_table("test")
    with pytest.raises(lock.TestSplitLocked, match="LOCK_planted|addendum_planted"):
        task.evaluate(np.zeros(SMALL.n_nodes))
    with pytest.raises(lock.TestSplitLocked, match="LOCK_planted|addendum_planted"):
        lock.test_table(task, spec=lock.PLANTED)
    assert task.get_table("val").df.shape[0] == SMALL.n_nodes


@pytest.mark.parametrize("test_lock", [None, lock.STAGE_A, lock.SWEEP])
def test_fit_on_planted_data_refuses_other_locks(no_planted_lock, test_lock):
    ds, task = planted.make(SMALL)
    with pytest.raises(train.TestEvaluationDisabled):
        train.fit(task.name, "share", "real", 0, with_test=True, test_lock=test_lock, data=(ds, task))


def test_fit_on_planted_data_with_planted_lock_needs_the_lock(no_planted_lock):
    ds, task = planted.make(SMALL)
    with pytest.raises(lock.TestSplitLocked):
        train.fit(task.name, "share", "real", 0, with_test=True, test_lock=lock.PLANTED, data=(ds, task))


def test_rel_trial_fit_refuses_the_planted_lock():
    with pytest.raises(train.TestEvaluationDisabled):
        train.fit("study-outcome", "share", "real", 0, with_test=True, test_lock=lock.PLANTED)


def test_task_name_must_match_data(small):
    ds, task = planted.make(SMALL)
    with pytest.raises(ValueError, match="data holds task"):
        train.fit("study-outcome", "share", "real", 0, data=(ds, task))


def test_validation_fit_on_planted_data_runs_and_is_deterministic(small):
    ds, task = planted.make(SMALL)
    S = dict(train.depth_settings(2), shared_relation_feature_map=True)
    a = train.fit(task.name, "share", "real", 0, max_epochs=2, settings=S, data=(ds, task), log=lambda s: None)
    b = train.fit(task.name, "share", "real", 0, max_epochs=2, settings=S, data=(ds, task), log=lambda s: None)
    assert a["data"]["name"] == task.name and "test_metric" not in a
    assert [e["val"] for e in a["epochs"]] == [e["val"] for e in b["epochs"]]


def test_cell_name_round_trip():
    c = planted.Cell(30, "heavy", "distinct", 2)
    assert planted.cell_from_name(planted.make(c)[1].name) == c


def _planted_at(commit: str):
    src = subprocess.run(["git", "-C", str(REPO), "show", f"{commit}:src/spatial/planted.py"],
                         capture_output=True, text=True, check=True).stdout
    import sys

    mod = types.ModuleType("old_planted")
    sys.modules["old_planted"] = mod  # dataclasses look the module up
    try:
        exec(compile(src, "old_planted", "exec"), mod.__dict__)
    finally:
        del sys.modules["old_planted"]
    return mod


def test_nodes_have_no_per_node_features():
    ds, task = planted.make(SMALL)
    nodes = ds.make_db().table_dict["nodes"].df
    assert list(nodes.columns) == ["node_id", "time", "const"]
    assert (nodes["const"] == 1.0).all()
    feats = build_features(ds.make_db(), ds.val_timestamp)
    assert feats["nodes"].num_cols == ["const"] and feats["nodes"].num_dim == 3  # value, indicator, age


def test_relation_rows_and_target_unchanged_by_the_node_feature_fix():
    if subprocess.run(["git", "-C", str(REPO), "cat-file", "-e", "5b2dfb2"], capture_output=True).returncode != 0:
        pytest.skip("commit 5b2dfb2 is in the SHARE repository history, not in SHARE4")
    old = _planted_at("5b2dfb2").PlantedWorld(SMALL)
    new = planted.PlantedWorld(SMALL)
    for (a, b, c), (d, e, f) in zip(old.rel, new.rel):
        assert np.array_equal(a, d) and np.array_equal(b, e) and np.array_equal(c, f)
    assert np.array_equal(old.u, new.u) and np.array_equal(old.s, new.s)
    assert np.array_equal(old.target(800.0), new.target(800.0))


# ---- mechanism summaries (SHARE and RGAT) ----------------------------------------------------------------------
@pytest.mark.parametrize("kind", train.MECH_KINDS)
def test_mechanism_summaries_do_not_change_the_fit(tmp_path, kind):
    data = planted.make(SMALL)
    S = dict(train.depth_settings(2), shared_relation_feature_map=True, eval_batch_size=16)  # 60 seeds: 4 batches
    runs = {}
    for name, mech in (("off", None), ("on", tmp_path / "m.npz")):
        rec = train.fit(data[1].name, kind, "real", 0, max_epochs=4, settings=S, data=data, log=lambda s: None,
                        pred_path=tmp_path / f"{name}.npz", mech_path=mech)
        assert rec["deterministic_algorithms"]
        runs[name] = rec, np.load(tmp_path / f"{name}.npz")["val_pred"]
    (off, p_off), (on, p_on) = runs["off"], runs["on"]
    assert [(e["val"], e["train_loss"]) for e in off["epochs"]] == [(e["val"], e["train_loss"]) for e in on["epochs"]]
    assert off["best_epoch"] == on["best_epoch"] and off["val_metric"] == on["val_metric"]
    assert np.array_equal(p_off, p_on)
    assert set(on) - set(off) == {"mechanism_file"}
    z = np.load(tmp_path / "m.npz")
    R = 2 * SMALL.R
    assert len(z["relations"]) == R and z["attention_mean"].shape == z["edge_count"].shape == (2, R)
    # the weights into a node sum to 1, so mean x count over relations is the number of nodes with an incoming edge
    total = np.nansum(z["attention_mean"] * z["edge_count"], axis=1)
    assert np.allclose(total, np.round(total), atol=1e-3) and (total > 0).all()
    if kind == "share":
        assert z["basis_coef"].shape == (2, R, 10)
    else:
        assert "basis_coef" not in z.files


def test_attention_is_accumulated_over_every_batch_and_the_hooks_are_removed(small):
    ds, task, db, g, feats = small
    torch.manual_seed(0)
    m = build("rgat", feats, g.edge_types, n_bases=10)
    sampler = TemporalNeighborSampler(g, [10, 10])
    ids, t, _ = train.seed_arrays(g, task, "train")
    rng = np.random.default_rng(0)
    batches = [collate(sampler.sample("nodes", ids[i:i + 16], t[i:i + 16], rng), feats, g) for i in (0, 16, 32)]
    n = len(g.edge_types)
    total, count = np.zeros((2, n)), np.zeros((2, n))
    with torch.no_grad():
        plain = [m(b) for b in batches]
        for b in batches:
            m(b)
            rel = m.flatten(b)[3].numpy()
            for i, layer in enumerate(m.layers):
                np.add.at(total[i], rel, layer.alpha.numpy().astype(float))
                np.add.at(count[i], rel, 1)
        with train.RelationAttention(m, n) as att:
            hooked = [m(b) for b in batches]
        assert all(torch.equal(a, b) for a, b in zip(plain, hooked))
        assert np.array_equal(att.count, count) and np.allclose(att.total, total)
        assert np.allclose(att.mean()[count > 0], (total / np.maximum(count, 1))[count > 0])
        m(batches[0])
    assert np.array_equal(att.count, count)


def test_mechanism_summaries_refuse_other_models(tmp_path):
    data = planted.make(SMALL)
    with pytest.raises(ValueError, match="mechanism summaries"):
        train.fit(data[1].name, "gat", "real", 0, data=data, mech_path=tmp_path / "m.npz")
