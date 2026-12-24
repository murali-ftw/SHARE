"""run_aw.py: design, --tasks filter, hardware record, and the start rule with the AW lock.
No fit runs here and no test row is read: without prereg/LOCK_aw every path is refused before data is loaded."""
import hashlib
import importlib.util
import subprocess
from pathlib import Path

import pytest

from spatial import aw_data, lock
from spatial.runner import RunRefused, preflight

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("run_aw", ROOT / "scripts/04-adventureworks/run_aw.py")
R = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(R)


def test_design_counts():
    fits = R.design(["D", "A", "R", "P"])
    assert len(fits) == 4 * 95
    for t in "DARP":
        ft = [f for f in fits if f["task"] == t]
        assert sum(f["kind"] == "graph" for f in ft) == 75
        assert sum(f["kind"] == "lgbm" for f in ft) == 20
    assert len({R.key(f) for f in fits}) == len(fits)


def test_tasks_filter():
    assert R.TASK_ORDER == ("A",)
    assert R.parse_tasks("a") == ["A"]
    assert R.parse_tasks(None) == ["A"]
    assert {f["task"] for f in R.design(R.parse_tasks("A"))} == {"A"}
    for bad in ("X", "A,A", ",", "D", "A,R", "P"):  # D, R, P failed the gate
        with pytest.raises(SystemExit):
            R.parse_tasks(bad)


def test_fanouts_are_the_decided_ones():
    assert R.FANOUT == {"D": [10, 10, 10], "A": [10, 10, 10], "R": [5, 3, 3], "P": [10, 10, 10]}
    assert R.LAYER == "edgewise" and R.DEPTH == 3


def test_hardware_record():
    h = R.hardware()
    for k in ("device", "platform", "cpu", "torch", "gpu"):
        assert k in h
    assert h["device"] == "cpu"


def test_list_runs_without_lock(capsys):
    assert R.main(["--list", "--tasks", "A"]) == 0
    assert "A__share__real__s0" in capsys.readouterr().out


@pytest.mark.skipif((ROOT / "prereg/LOCK_aw").exists(), reason="AW lock present")
def test_run_refused_without_aw_lock(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "OUT", tmp_path / "main")
    assert R.main(["--tasks", "A"]) == R.EXIT_REFUSED
    assert not (tmp_path / "main").exists()


@pytest.mark.skipif((ROOT / "prereg/LOCK_aw").exists(), reason="AW lock present")
def test_fit_process_refused_without_aw_lock(tmp_path):
    with pytest.raises((RunRefused, lock.TestSplitLocked)):
        R.fit_one(dict(task="A", kind="lgbm", model="lgbm_snapshot", mode="tabular", seed=0), tmp_path / "x.json")
    assert not (tmp_path / "x.json").exists()


def _git(root, *a):
    subprocess.run(["git", "-C", str(root), *a], check=True, capture_output=True)


def _repo(tmp_path, token=None):
    r = tmp_path / "repo"
    (r / "prereg").mkdir(parents=True)
    _git(r, "init", "-q")
    _git(r, "config", "user.email", "t@t")
    _git(r, "config", "user.name", "t")
    (r / "code.py").write_text("x = 1\n")
    _git(r, "add", ".")
    _git(r, "commit", "-qm", "code")
    y = subprocess.run(["git", "-C", str(r), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    (r / "prereg/addendum_aw.md").write_text(f"draft\n\nCode commit: {y}\n")
    _git(r, "add", ".")
    _git(r, "commit", "-qm", "addendum")
    digest = hashlib.sha256((r / "prereg/addendum_aw.md").read_bytes()).hexdigest()
    (r / "prereg/LOCK_aw").write_text((token or digest) + "\n")
    _git(r, "add", ".")
    _git(r, "commit", "-qm", "lock")
    return r, y


def test_start_rule_with_aw_lock(tmp_path):
    r, y = _repo(tmp_path)
    assert preflight(r, spec=aw_data.AW_LOCK)["code_commit"] == y
    # Stage A's lock file does not open the AW run
    with pytest.raises(lock.TestSplitLocked):
        preflight(r, spec=lock.STAGE_A)
    # dirty tree
    (r / "scratch.txt").write_text("x")
    with pytest.raises(RunRefused):
        preflight(r, spec=aw_data.AW_LOCK)
    (r / "scratch.txt").unlink()
    # change outside prereg/ after Y
    (r / "code.py").write_text("x = 2\n")
    _git(r, "commit", "-qam", "code change")
    with pytest.raises(RunRefused):
        preflight(r, spec=aw_data.AW_LOCK)


def test_start_rule_wrong_token(tmp_path):
    r, _ = _repo(tmp_path, token="0" * 64)
    with pytest.raises(lock.TestSplitLocked):
        preflight(r, spec=aw_data.AW_LOCK)
