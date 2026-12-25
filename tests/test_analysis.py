"""Section 12 analysis on SYNTHETIC records only (no rel-trial data, no test labels).
Known-answer cases: an obvious difference (both directions), no difference, an equivalent pair,
single-class bootstrap resamples, Holm, and the metric definitions."""
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import stats
from sklearn.metrics import roc_auc_score

from spatial import analysis as A

SEEDS = range(10)


def test_auc_matches_sklearn_with_ties():
    rng = np.random.default_rng(0)
    for _ in range(20):
        y = rng.integers(0, 2, 300)
        p = np.round(rng.normal(size=300), 1)  # many ties
        assert math.isclose(A.auc(y, p), roc_auc_score(y, p), rel_tol=0, abs_tol=1e-12)
    with pytest.raises(ValueError):
        A.auc(np.ones(5), np.arange(5.0))


def test_nmae_matches_relbench():
    from relbench.metrics import make_nmae

    rng = np.random.default_rng(1)
    y, p = rng.normal(size=500), rng.normal(size=500)
    assert math.isclose(A.make_metric("nmae", 3.7)(y, p), make_nmae(lambda: 3.7)(y, p), rel_tol=1e-12)


def test_seed_stats_matches_paired_t():
    rng = np.random.default_rng(2)
    a, b = rng.normal(0.70, 0.01, 10), rng.normal(0.69, 0.01, 10)
    s = A.seed_stats(a - b)
    assert math.isclose(s["p"], stats.ttest_rel(a, b).pvalue, rel_tol=1e-10)
    se = np.std(a - b, ddof=1) / math.sqrt(10)
    assert math.isclose(s["ci95"][1] - s["mean"], 2.2621571627 * se, rel_tol=1e-8)  # t(0.975, 9)
    assert math.isclose(s["ci90"][1] - s["mean"], 1.8331129327 * se, rel_tol=1e-8)  # t(0.95, 9)
    z = A.seed_stats(np.zeros(10))
    assert z["p"] == 1.0 and z["ci95"] == [0.0, 0.0]


def test_holm_known_values():
    adj = A.holm([0.01, 0.04, 0.03, 0.005, 0.5, 0.2])
    assert np.allclose(adj, [0.05, 0.12, 0.12, 0.03, 0.5, 0.4])
    assert A.holm([0.9, 0.9]) == [1.0, 1.0]


def test_boot_p_formula():
    b = A.boot_stats(np.full(2000, 0.3), 0.3)
    assert math.isclose(b["p"], 2 / 2001) and b["ci95"] == [0.3, 0.3]
    assert A.boot_stats(np.zeros(2000), 0.0)["p"] == 1.0


def test_single_class_resamples_are_redrawn_from_the_same_generator():
    y = np.array([0.0, 0.0, 1.0])  # P(single class) = (2/3)^3 + (1/3)^3 = 1/3 per draw
    idx, redraws = A.bootstrap_indices(y, binary=True, n_boot=200, seed=A.BOOT_SEED)
    assert redraws > 0 and len(idx) == 200
    assert all(0 < y[i].sum() < 3 for i in idx)
    rng, kept, skipped = np.random.default_rng(A.BOOT_SEED), [], 0  # replay the rule by hand
    while len(kept) < 200:
        i = rng.integers(0, 3, size=3)
        if y[i].min() == y[i].max():
            skipped += 1
            continue
        kept.append(i)
    assert np.array_equal(np.stack(kept), idx) and skipped == redraws
    _, none = A.bootstrap_indices(y, binary=False, n_boot=200)
    assert none == 0


def synth_regression(n=400, seed=0):
    """Six comparisons with known answers on an nmae task (lower is better; sign = -1)."""
    rng = np.random.default_rng(seed)
    y = rng.normal(10, 3, n)
    base = {s: y + rng.normal(0, 1.0, n) for s in SEEDS}
    preds = {
        ("good", "x"): base,
        ("bad", "x"): {s: y + rng.normal(0, 3.0, n) for s in SEEDS},       # much worse
        ("twin", "x"): {s: base[s] + rng.normal(0, 1e-5, n) for s in SEEDS},  # equivalent to good
        ("noisy1", "x"): {s: y + rng.normal(0, 1.0, n) + rng.normal(0, 0.6) for s in SEEDS},
        ("noisy2", "x"): {s: y + rng.normal(0, 1.0, n) + rng.normal(0, 0.6) for s in SEEDS},
    }
    primary = ((1, ("good", "x"), ("bad", "x")),     # obvious difference, A better
               (2, ("bad", "x"), ("good", "x")),     # obvious difference, B better
               (3, ("good", "x"), ("twin", "x")),    # equivalent
               (4, ("noisy1", "x"), ("noisy2", "x")),  # no difference, wide intervals
               (5, ("good", "x"), ("twin", "x")),
               (6, ("noisy2", "x"), ("noisy1", "x")))
    return y, preds, primary


def test_known_answers_regression():
    y, preds, primary = synth_regression()
    r = A.analyse_task("synthetic", "nmae", y, preds, delta=0.002, nmae_std=3.0, primary=primary, exploratory=[])
    lab = {c["number"]: c["labels"] for c in r["primary"]}
    assert lab[1] == ["difference, in A's favour"]
    assert lab[2] == ["difference, in B's favour"]
    assert lab[3] == lab[5] == ["equivalent"]
    assert lab[4] == lab[6] == ["no detectable difference"]
    c1 = r["primary"][0]
    assert c1["seed"]["mean"] > 0 and c1["boot"]["point"] > 0 and c1["boot"]["ci95"][0] > 0  # sign convention
    for key in ("seed", "boot"):  # Holm applied to the six, separately per method
        ps = [c[key]["p"] for c in r["primary"]]
        assert [c[key]["p_holm"] for c in r["primary"]] == A.holm(ps)
    assert r["single_class_redraws"] == 0 and r["n_boot"] == 2000


def test_bootstrap_uses_same_indices_across_arms_and_seeds():
    """With B = A shifted by a constant on every entity, every resample sees the same shift:
    the bootstrap distribution of an nmae difference collapses only if indices are shared."""
    rng = np.random.default_rng(5)
    y = rng.normal(size=300)
    a = {s: y + 0.5 for s in SEEDS}  # error exactly 0.5 everywhere
    b = {s: y + 0.7 for s in SEEDS}  # error exactly 0.7 everywhere
    r = A.analyse_task("t", "nmae", y, {("a", "x"): a, ("b", "x"): b}, 0.002, nmae_std=1.0,
                       primary=tuple((k, ("a", "x"), ("b", "x")) for k in range(1, 7)), exploratory=[])
    bo = r["primary"][0]["boot"]
    assert np.allclose(bo["ci95"], [0.2, 0.2]) and np.allclose(bo["ci90"], [0.2, 0.2])


def test_known_answers_binary_with_single_class_resamples():
    """Tiny, unbalanced binary test set: single-class resamples occur and are redrawn."""
    y = np.array([1, 0, 0, 0, 0, 0], float)
    good = {s: np.array([0.9, 0.1, 0.2, 0.15, 0.05, 0.3]) for s in SEEDS}
    bad = {s: np.array([0.1, 0.9, 0.8, 0.85, 0.95, 0.7]) for s in SEEDS}
    r = A.analyse_task("t", "roc_auc", y, {("g", "x"): good, ("b", "x"): bad}, 0.01,
                       primary=tuple((k, ("g", "x"), ("b", "x")) for k in range(1, 7)), exploratory=[])
    assert r["single_class_redraws"] > 0
    c = r["primary"][0]
    assert c["boot"]["point"] == 1.0 and c["seed"]["mean"] == 1.0  # AUC 1 vs 0
    assert c["labels"] == ["difference, in A's favour"]


def test_record_metric_mismatch_and_length_checks():
    y, preds, primary = synth_regression(n=100)
    ok = {arm: {s: A.make_metric("nmae", 3.0)(y, p) for s, p in by.items()} for arm, by in preds.items()}
    A.analyse_task("t", "nmae", y, preds, 0.002, nmae_std=3.0, primary=primary, exploratory=[], record_metrics=ok,
                   n_boot=50)
    bad = {arm: dict(by) for arm, by in ok.items()}
    bad[("good", "x")][0] += 1e-3
    with pytest.raises(ValueError, match="record test metric"):
        A.analyse_task("t", "nmae", y, preds, 0.002, nmae_std=3.0, primary=primary, exploratory=[],
                       record_metrics=bad, n_boot=50)
    preds[("bad", "x")][3] = preds[("bad", "x")][3][:-1]
    with pytest.raises(ValueError, match="predictions for"):
        A.analyse_task("t", "nmae", y, preds, 0.002, nmae_std=3.0, primary=primary, exploratory=[], n_boot=50)


def test_full_design_render_and_json(tmp_path):
    """All ten arms with the real arm names (global shuffle: seeds 0-4): six primary rows in order,
    exploratory rows unlabelled, and the output serialises."""
    rng = np.random.default_rng(7)
    y = rng.integers(0, 2, 200).astype(float)
    preds = {arm: {s: np.clip(y * 0.3 + rng.normal(0.35, 0.3, 200), 0, 1)
                   for s in (range(5) if arm == ("share", "shuffled_global") else SEEDS)} for arm in A.ARM_NAMES}
    r = A.analyse_task("study-outcome", "roc_auc", y, preds, A.DELTA["study-outcome"], n_boot=100)
    assert [c["number"] for c in r["primary"]] == [1, 2, 3, 4, 5, 6]
    assert r["primary"][4]["B"] == "LightGBM snapshot + aggregates"
    g = [c for c in r["exploratory"] if c["B"] == "SHARE, global shuffle"]
    assert g and g[0]["seeds"] == [0, 1, 2, 3, 4]
    assert all("labels" not in c for c in r["exploratory"])
    out = dict(meta=dict(code_commit="x", git_commit="h", addendum_sha256="s"), tasks=[r], fits=[])
    md = A.render(out)
    assert md.count("| 1 | SHARE vs RGCN |") == 1 and "Exploratory comparisons" in md
    json.loads(json.dumps(out, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))


def test_analysis_imports_neither_torch_nor_lightgbm():
    src = Path(A.__file__).resolve().parents[1]
    code = ("import sys; sys.path.insert(0, %r); import spatial.analysis; "
            "assert 'torch' not in sys.modules and 'lightgbm' not in sys.modules") % str(src)
    subprocess.run([sys.executable, "-c", code], check=True)


def test_main_refuses_without_lock(tmp_path):
    """From a copy of src/ with no prereg/, whatever the real one holds."""
    shutil.copytree(Path(A.__file__).resolve().parents[1], tmp_path / "src", ignore=shutil.ignore_patterns("__pycache__"))
    r = subprocess.run([sys.executable, "-m", "spatial.analysis", "--md", "/nonexistent/x.md", "--json",
                        "/nonexistent/x.json"], capture_output=True, text=True, cwd=tmp_path,
                       env={"PYTHONPATH": str(tmp_path / "src"), "PATH": "/usr/bin:/bin"})
    assert r.returncode != 0 and "TestSplitLocked" in r.stderr
