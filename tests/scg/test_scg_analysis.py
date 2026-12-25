"""spatial.scg_analysis on synthetic numbers only. No SCG label is read."""
import json
import subprocess
import sys

import numpy as np
import pytest

from spatial import analysis as SA
from spatial import lock, scg_data
from spatial import scg_analysis as A

P, DAYS = 40, 54
PRODUCTS = np.tile(np.arange(P), DAYS)  # row order of the SCG tables: day-major


def synthetic(metric, better=(), worse=(), noise=0.02, seed=0):
    """Every arm has the same error size, except those in `better` / `worse`."""
    rng = np.random.default_rng(seed)
    n = P * DAYS
    y = (rng.random(n) < 0.4).astype(float) if metric == "roc_auc" else rng.gamma(2.0, 300.0, n)
    preds = {}
    common = rng.normal(size=n)
    for i, arm in enumerate(A.ARMS):
        k = 0.4 if arm in better else 2.5 if arm in worse else 1.0
        preds[arm] = {}
        for s in A.SEEDS:
            e = common + noise * np.random.default_rng([i, s]).normal(size=n)
            preds[arm][s] = y + k * e * (1.0 if metric == "roc_auc" else 100.0)
    return y, preds


def test_bootstrap_draws_whole_products():
    y = np.random.default_rng(0).random(P * DAYS)
    idx, redraws = A.cluster_indices(y, PRODUCTS, False, n_boot=200)
    assert idx.shape == (200, P * DAYS) and redraws == 0
    want = np.random.default_rng(20261225)
    for row in idx:
        times = np.bincount(row, minlength=P * DAYS).reshape(DAYS, P)
        assert (times == times[0]).all()  # every day of a product is drawn equally often
        assert np.array_equal(times[0], np.bincount(want.integers(0, P, size=P), minlength=P))
    assert len({tuple(r) for r in idx}) == 200


def test_bootstrap_unit_is_the_product_not_the_row():
    """An effect that is constant within a product: 40 independent values, so the product bootstrap SD is about
    sqrt(54) times the row bootstrap SD."""
    effect = np.random.default_rng(1).normal(size=P)[PRODUCTS]
    by_product = effect[A.cluster_indices(effect, PRODUCTS, False)[0]].mean(1).std()
    by_row = effect[SA.bootstrap_indices(effect, False, 2000, 1)[0]].mean(1).std()
    assert by_product == pytest.approx(effect.std() / np.sqrt(P), rel=0.1)
    assert by_product / by_row == pytest.approx(np.sqrt(DAYS), rel=0.15)


def test_single_class_resamples_redrawn_and_bad_clusters_refused():
    y = (PRODUCTS < 2).astype(float)  # positives in two products only
    idx, redraws = A.cluster_indices(y, PRODUCTS, True, n_boot=300)
    assert redraws > 0 and all(0 < y[r].sum() < len(r) for r in idx)
    with pytest.raises(ValueError):
        A.cluster_indices(y[:-1], PRODUCTS[:-1], True)
    with pytest.raises(ValueError):
        A.cluster_indices(y, PRODUCTS[:-1], True)


@pytest.mark.parametrize("task,metric", [("T1", "roc_auc"), ("T3", "nmae")])
def test_labels_on_known_structure(task, metric):
    y, preds = synthetic(metric, better=[("share", "real")], worse=[("share", "none")])
    saved = SA.bootstrap_indices
    r = A.analyse(task, y, PRODUCTS, preds, n_boot=300)
    assert SA.bootstrap_indices is saved
    assert [(c["number"], c["A"], c["B"]) for c in r["primary"]] == list(A.COMPARISONS)
    lab = {c["number"]: c["labels"] for c in r["primary"]}
    for n in (1, 2, 3, 4, 5):  # SHARE is the better arm; for NMAE this also checks the sign
        assert lab[n][0] == "difference, in A's favour", (n, lab[n])
    assert "equivalent" in lab[6]  # RGAT and RGCN differ by seed noise only
    assert r["delta"] == 0.01 and r["n_clusters"] == 40 and r["boot_seed"] == 20261225
    assert all(c["seeds"] == list(range(10)) for c in r["primary"])
    assert not any("shuffled_global" in c["arm_a"] + c["arm_b"] for c in r["exploratory"])


def test_label_rules():
    def s(mean, half, p):
        return dict(mean=mean, point=mean, ci90=[mean - half, mean + half], p_holm=p)
    f = lambda a, b: SA.labels_for(a, b, A.DELTA["T5"])
    assert f(s(0.05, 0.01, 0.01), s(0.05, 0.01, 0.01)) == ["difference, in A's favour"]
    assert f(s(-0.05, 0.01, 0.01), s(-0.05, 0.01, 0.01)) == ["difference, in B's favour"]
    assert f(s(0.05, 0.01, 0.01), s(0.05, 0.01, 0.06)) == ["no detectable difference"]  # needs both p-values
    assert f(s(0.0, 0.009, 0.9), s(0.0, 0.009, 0.9)) == ["equivalent"]
    assert f(s(0.0, 0.009, 0.9), s(0.0, 0.010, 0.9)) == ["no detectable difference"]  # strictly inside
    assert set(A.DELTA.values()) == {0.01} and set(A.DELTA) == set(scg_data.SCG_TASKS)


def test_holm_within_task_separately_for_each_p():
    y, preds = synthetic("nmae", noise=0.5)
    r = A.analyse("T4", y, PRODUCTS, preds, n_boot=200)
    for k in ("seed", "boot"):
        assert [c[k]["p_holm"] for c in r["primary"]] == pytest.approx(SA.holm([c[k]["p"] for c in r["primary"]]))


def test_nmae_uses_the_mean_actual_and_metrics_are_checked():
    y, preds = synthetic("nmae")
    arm = ("share", "real")
    v = np.abs(y - preds[arm][3]).mean() / y.mean()
    assert scg_data.nmae(y, preds[arm][3]) == pytest.approx(v)
    r = A.analyse("T5", y, PRODUCTS, preds, record_metrics={arm: {3: v}}, n_boot=20)
    assert r["arms"]["SHARE"]["per_seed"][3] == pytest.approx(v)
    with pytest.raises(ValueError):
        A.analyse("T5", y, PRODUCTS, preds, record_metrics={arm: {3: v + 0.01}}, n_boot=20)
    del preds[arm][9]
    with pytest.raises(A.RecordError):
        A.analyse("T5", y, PRODUCTS, preds, n_boot=20)


def test_records_and_render(tmp_path):
    y, preds = synthetic("nmae")
    ids = np.arange(len(y))
    for arm in A.ARMS:
        for s in A.SEEDS:
            stem = tmp_path / A.fit_key("T3", arm, s)
            np.savez(stem.with_suffix(".npz"), test_ids=ids, test_pred=preds[arm][s])
            stem.with_suffix(".json").write_text(json.dumps(dict(
                task="T3", model=arm[0], mode=arm[1], seed=s, stage="main", layer_impl="edgewise",
                neighbourhood="full_same_day", code_commit="c", addendum_sha256="d", test_lock="prereg/LOCK_scg",
                test_metric=scg_data.nmae(y, preds[arm][s]), predictions_file=str(stem.with_suffix(".npz")))))
    recs = A.load_records(tmp_path, "T3")
    assert len(recs) == 90
    got, recm, _ = A.collect(recs)
    r = A.analyse("T3", y, PRODUCTS, got, record_metrics=recm, n_boot=50)
    txt = A.render(dict(meta={}, tasks=[r]))
    assert "SupplyGraph" in txt and "40 clusters" in txt and "Stage A" not in txt and "cohort" not in txt
    p = tmp_path / "T3__share__real__s0.json"
    good = json.loads(p.read_text())
    for change in (dict(stage="gate"), dict(code_commit="other"), dict(neighbourhood=None)):
        p.write_text(json.dumps(dict(good, **change)))
        with pytest.raises(A.RecordError):
            A.load_records(tmp_path, "T3")


@pytest.mark.skipif((lock.REPO / "prereg/LOCK_scg").exists(), reason="SCG lock present")
def test_main_refused_without_lock(tmp_path):
    with pytest.raises(lock.TestSplitLocked):
        A.main(["--runs", str(tmp_path), "--md", str(tmp_path / "x.md"), "--json", str(tmp_path / "x.json")])
    assert not list(tmp_path.iterdir())


def test_imports_neither_torch_nor_lightgbm():
    code = "import sys, spatial.scg_analysis; assert 'torch' not in sys.modules and 'lightgbm' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True, cwd=str(lock.REPO / "src"))
