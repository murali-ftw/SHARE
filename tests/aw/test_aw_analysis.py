"""spatial.aw_analysis on synthetic records and on the validation gate records only. No test label is read."""
import json
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

from spatial import analysis as SA
from spatial import aw_analysis as AA
from spatial import lock

ROOT = Path(__file__).resolve().parents[2]
GATE = ROOT / "runs" / "aw" / "gate"


def synthetic(n=600, seed=0):
    """y and per-arm predictions with known structure: SHARE strong, RGCN = RGAT (tiny noise), no-edges random-ish."""
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.1).astype(float)
    z = rng.normal(size=n)
    preds = {}
    for i, (arm, seeds) in enumerate(AA.expected_arms().items()):
        preds[arm] = {}
        for s in seeds:
            r = np.random.default_rng(1000 * (i + 1) + s)
            strength = {("share", "real"): 2.0, ("share", "none"): 0.3, ("share", "shuffled_cohort"): 0.6}.get(arm, 1.0)
            base = strength * y + z * 0.5
            if arm in (("rgcn", "real"), ("rgat", "real")):
                base = 1.0 * y + z * 0.5 + 1e-4 * r.normal(size=n)
            else:
                base = base + r.normal(size=n)
            preds[arm][s] = base
    return y, preds


@pytest.fixture(scope="module")
def result():
    y, preds = synthetic()
    return AA.analyse("A", y, preds), y, preds


def test_six_comparisons_in_order(result):
    res, _, _ = result
    names = [(c["number"], c["A"], c["B"]) for c in res["primary"]]
    assert names == [(1, "SHARE", "RGCN"), (2, "SHARE", "RGAT"), (3, "SHARE", "SHARE, cohort shuffle"),
                     (4, "SHARE", "SHARE, no edges"), (5, "SHARE", "LightGBM snapshot + aggregates"),
                     (6, "RGAT", "RGCN")]
    assert names == list(AA.COMPARISONS)
    assert res["delta"] == 0.01 and res["metric"] == "roc_auc" and res["n_boot"] == 2000
    assert res["boot_seed"] == 20261222
    for c in res["primary"]:
        assert c["seeds"] == list(range(10))


def test_seed_interval_is_paired_t(result):
    res, y, preds = result
    c = res["primary"][0]
    d = np.array([SA.auc(y, preds[("share", "real")][s]) - SA.auc(y, preds[("rgcn", "real")][s]) for s in range(10)])
    h = stats.t.ppf(0.975, 9) * d.std(ddof=1) / np.sqrt(10)
    assert np.allclose(c["seed"]["ci95"], [d.mean() - h, d.mean() + h])
    assert np.isclose(c["seed"]["p"], stats.ttest_1samp(d, 0).pvalue)


def test_holm_within_task(result):
    res, _, _ = result
    for k in ("seed", "boot"):
        raw = [c[k]["p"] for c in res["primary"]]
        adj = [c[k]["p_holm"] for c in res["primary"]]
        assert adj == SA.holm(raw)
        assert all(a >= r for a, r in zip(adj, raw))


def test_labels(result):
    res, _, _ = result
    lab = {c["number"]: c["labels"] for c in res["primary"]}
    assert lab[4] == ["difference, in A's favour"]          # SHARE strong vs weak no-edges arm
    assert lab[6] == ["equivalent"]                         # RGAT = RGCN up to 1e-4 noise
    for v in lab.values():
        assert set(v) <= {"difference, in A's favour", "difference, in B's favour", "equivalent",
                          "no detectable difference"}


def test_bootstrap_deterministic_and_seeded():
    y, preds = synthetic(n=300, seed=3)
    a = AA.analyse("A", y, preds, n_boot=200)
    b = AA.analyse("A", y, preds, n_boot=200)
    assert [c["boot"] for c in a["primary"]] == [c["boot"] for c in b["primary"]]
    idx, _ = SA.bootstrap_indices(y, True, 200, 20261222)
    rng = np.random.default_rng(20261222)
    first = rng.integers(0, len(y), size=len(y))
    assert np.array_equal(idx[0], first) or y[first].min() == y[first].max()


def test_exploratory_unlabelled(result):
    res, _, _ = result
    pairs = {(c["A"], c["B"]) for c in res["exploratory"]}
    assert ("SHARE", "SHARE, global shuffle") in pairs and ("SHARE", "LightGBM snapshot") in pairs
    assert all("labels" not in c for c in res["exploratory"])


def test_missing_seed_refused():
    y, preds = synthetic(n=200)
    del preds[("rgcn", "real")][9]
    with pytest.raises(AA.RecordError, match="RGCN"):
        AA.analyse("A", y, preds, n_boot=50)


def _write_records(d: Path, y, preds, **over):
    for arm, by in preds.items():
        for s, p in by.items():
            k = AA.fit_key("A", arm, s)
            np.savez(d / f"{k}.npz", test_ids=np.arange(len(y)), test_pred=p)
            r = dict(task="A", model=arm[0], mode=arm[1], seed=s, key=k, code_commit="Y" * 40, addendum_sha256="h",
                     test_lock="prereg/LOCK_aw", predictions_file=str(d / f"{k}.npz"),
                     test_metric=SA.auc(y, p))
            if arm[1] != "tabular":
                r["layer_impl"] = "edgewise"
            r.update(over.get(k, {}))
            (d / f"{k}.json").write_text(json.dumps(r))


def test_synthetic_records_end_to_end(tmp_path):
    y, preds = synthetic(n=300, seed=5)
    _write_records(tmp_path, y, preds)
    recs = AA.load_records(tmp_path, "A")
    assert len(recs) == 95
    assert sum(r["mode"] != "tabular" for r in recs) == 75
    p2, recm, ids = AA.collect(recs)
    res = AA.analyse("A", y, p2, record_metrics=recm, n_boot=100)
    assert len(res["primary"]) == 6
    md = AA.render(dict(meta=dict(code_commit="Y", git_commit="H", addendum_sha256="h"), tasks=[res]))
    assert md.startswith("# AdventureWorks results, task A") and "prereg/addendum_aw.md section 9" in md


def test_record_checks(tmp_path):
    y, preds = synthetic(n=200, seed=6)
    k = AA.fit_key("A", ("rgat", "real"), 4)
    _write_records(tmp_path, y, preds, **{k: dict(code_commit="Z" * 40)})
    with pytest.raises(AA.RecordError, match="code_commit"):
        AA.load_records(tmp_path, "A")
    _write_records(tmp_path, y, preds, **{k: dict(layer_impl="ported")})
    with pytest.raises(AA.RecordError, match="layer_impl"):
        AA.load_records(tmp_path, "A")
    _write_records(tmp_path, y, preds, **{k: dict(test_metric=0.1)})
    p2, recm, _ = AA.collect(AA.load_records(tmp_path, "A"))
    with pytest.raises(ValueError, match="record test metric"):
        AA.analyse("A", y, p2, record_metrics=recm, n_boot=50)
    _write_records(tmp_path, y, preds)
    (tmp_path / f"{k}.json").unlink()
    with pytest.raises(AA.RecordError, match="missing record"):
        AA.load_records(tmp_path, "A")


@pytest.mark.skipif((ROOT / "prereg/LOCK_aw").exists(), reason="AW lock present")
def test_main_refused_without_aw_lock(tmp_path):
    with pytest.raises(lock.TestSplitLocked):
        AA.main(["--runs", str(tmp_path / "none"), "--md", str(tmp_path / "r.md"), "--json", str(tmp_path / "r.json")])
    assert not (tmp_path / "r.md").exists()


@pytest.mark.skipif(not (GATE / "A_share_real_s0.json").exists(), reason="gate records not present")
def test_on_validation_gate_records():
    """Seed-level part on the validation gate records (3 seeds): reproduces gates.md (A: +0.0239)."""
    recs = []
    for t in "ADRP":
        for m in ("real", "shuffled_cohort"):
            for s in range(3):
                r = json.loads((GATE / f"{t}_share_{m}_s{s}.json").read_text())
                assert "test_metric" not in r
                recs.append(r)
    out = AA.seed_comparisons(recs, "A", "val_metric")
    assert [c["number"] for c in out] == [3]
    c = out[0]
    assert c["seeds"] == [0, 1, 2] and c["A"] == "SHARE" and c["B"] == "SHARE, cohort shuffle"
    assert round(c["seed"]["mean"], 4) == 0.0239
    assert c["seed"]["p_holm"] == c["seed"]["p"]  # one comparison: Holm leaves it unchanged
