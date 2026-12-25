"""Runner fit paths on real rel-trial data, WITHOUT test data. Slow (loads the data).

The test-split paths of the fit functions can only run once the lock is in place. To exercise them
now, each check runs in a fresh process in which spatial.lock's two entry points are replaced:
`test_table` returns the VALIDATION table and `check_unlocked` returns a dummy digest. No test label
is read. The "test" numbers below are therefore validation numbers, which lets the check compare
them with the validation metric computed by the normal path.

Fresh processes also keep LightGBM and torch apart (they crash in one process on this machine).
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

PATCH = """
import sys, json
sys.path.insert(0, {src!r})
from spatial import lock
lock.test_table = lambda task, root=None, spec=None: task._unguarded_get_table("val")
lock.check_unlocked = lambda root=None, spec=None: "validation-stand-in"
"""


def run(code, tmp_path):
    r = subprocess.run([sys.executable, "-c", PATCH.format(src=str(REPO / "src")) + code],
                       capture_output=True, text=True, cwd=str(tmp_path), timeout=900)
    assert r.returncode == 0, r.stderr[-3000:]
    return json.loads(r.stdout.strip().splitlines()[-1])


def test_lgbm_fit_path(tmp_path):
    code = f"""
from spatial.runner import Fit, fit_lgbm
import numpy as np
rec = fit_lgbm(Fit("study-outcome", "lgbm_snapshot", "tabular", 0), __import__("pathlib").Path({str(tmp_path / "p.npz")!r}))
z = np.load(rec["predictions_file"])
assert "torch" not in sys.modules
print(json.dumps(dict(val=rec["val_metric"], test=rec["test_metric"], it=rec["best_iteration"],
                      n_val=len(z["val_pred"]), n_test=len(z["test_pred"]), same=bool(np.allclose(z["val_pred"], z["test_pred"])))))
"""
    out = run(code, tmp_path)
    assert abs(out["val"] - 0.6576) < 5e-4 and out["it"] == 15  # Phase 5, seed 0 (reports/baselines.md)
    assert out["test"] == out["val"] and out["same"] and out["n_val"] == out["n_test"] == 960


def test_graph_fit_refuses_test_evaluation():
    """Since 2026-12-23 train.fit refuses with_test=True, until the sweep runner's prereg/LOCK_sweep check
    exists, even though Stage A's prereg/LOCK is in place. It refuses before any data is loaded. (Before,
    this test exercised the Stage A graph test path with the lock patched to return the validation table;
    that path ran in Stage A and is recorded in the Stage A records.)"""
    import pytest
    sys.path.insert(0, str(REPO / "src"))
    from spatial import train
    for task in ("study-outcome", "study-adverse"):
        with pytest.raises(train.TestEvaluationDisabled):
            train.fit(task, "share", "real", 0, max_epochs=1, settings=train.depth_settings(3), with_test=True,
                      log=lambda s: None)
    import inspect
    assert inspect.signature(train.fit).parameters["with_test"].default is False


def test_test_helpers_refuse_without_lock(tmp_path):
    """The real helpers, from a copy of src/ with no prereg/ (whatever the real one holds), must refuse."""
    shutil.copytree(REPO / "src", tmp_path / "src", ignore=shutil.ignore_patterns("__pycache__"))
    code = """
import sys; sys.path.insert(0, %r)
from spatial import lock
from spatial.data import load_dataset, load_task, test_seed_arrays, evaluate_test_split
task = load_task(load_dataset(), "study-outcome")
for f in (lambda: test_seed_arrays(None, task), lambda: evaluate_test_split(task, [0.5])):
    try:
        f(); raise SystemExit("not refused")
    except lock.TestSplitLocked:
        pass
print("ok")
""" % str(tmp_path / "src")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=600)
    assert r.returncode == 0 and r.stdout.strip().endswith("ok"), r.stderr[-2000:]
