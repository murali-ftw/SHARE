"""run_scg.py: design, gate rule, start rule and data pin; one LightGBM fit on validation in its own process."""
import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from spatial import lock, scg_data, scg_pin
from spatial.runner import RunRefused, preflight

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/06-supplygraph/run_scg.py"
_spec = importlib.util.spec_from_file_location("run_scg", SCRIPT)
R = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(R)
unlocked = pytest.mark.skipif((ROOT / "prereg/LOCK_scg").exists(), reason="SCG lock present")


def _all_tasks_in_plan(monkeypatch):
    """No task excluded, so a test does not depend on the real gate outcome. The runner copies both names at import."""
    none_excluded = {}
    monkeypatch.setattr(scg_data, "GATE_EXCLUDED", none_excluded)
    monkeypatch.setattr(R, "EXCLUDED", none_excluded)
    monkeypatch.setattr(R, "TASK_ORDER", ("T1", "T2", "T3", "T4", "T5"))


def test_design_counts(monkeypatch):
    _all_tasks_in_plan(monkeypatch)
    gate, main = R.design(R.TASK_ORDER, "gate"), R.design(R.TASK_ORDER, "main")
    assert len(gate) == 150 and sum(f["kind"] == "graph" for f in gate) == 100
    assert {(f["model"], f["mode"]) for f in gate} == {("share", "real"), ("share", "none"), ("lgbm_snapshot_agg", "tabular")}
    assert ("share", "shuffled_cohort") in {(f["model"], f["mode"]) for f in main}
    assert len(main) == 5 * 90 and sum(f["kind"] == "graph" for f in main) == 5 * 70
    for fits in (gate, main):
        assert len({R.key(f) for f in fits}) == len(fits)
        assert not any(f["mode"] == "shuffled_global" for f in fits)


def test_tasks_filter(monkeypatch):
    _all_tasks_in_plan(monkeypatch)
    assert R.parse_tasks(None) == ["T1", "T2", "T3", "T4", "T5"] and R.parse_tasks("t2,T4") == ["T2", "T4"]
    for bad in ("X", "T1,T1", ","):
        with pytest.raises(SystemExit):
            R.parse_tasks(bad)


def test_excluded_tasks_leave_the_main_run_only(monkeypatch):
    monkeypatch.setitem(R.EXCLUDED, "T2", "reason")
    monkeypatch.setattr(R, "TASK_ORDER", ("T1", "T3", "T4", "T5"))
    assert R.parse_tasks("T2", "gate") == ["T2"] and len(R.parse_tasks(None, "gate")) == 5
    with pytest.raises(SystemExit, match="reason"):
        R.parse_tasks("T2")


def test_gate_report_text(tmp_path, monkeypatch, capsys):
    """Synthetic records: the report holds the rule, the reason and one verdict per task."""
    monkeypatch.setitem(R.OUT, "gate", tmp_path)
    monkeypatch.setattr(R, "GATE_REPORT", tmp_path / "gates.md")
    assert R.gate_report(["T3"]) == 1  # not finished
    base = {("share", "real"): 0.5, ("share", "none"): 0.8, ("lgbm_snapshot_agg", "tabular"): 0.4}
    for f in R.design(["T3"], "gate"):
        rec = dict(f, settings=dict(R.FROZEN), neighbourhood="full_same_day", layer_impl="edgewise",
                   val_metric=base[(f["model"], f["mode"])] + 0.001 * f["seed"])
        (tmp_path / f"{R.key(f)}.json").write_text(json.dumps(rec))
    assert R.gate_report(["T3"]) == 0
    txt = (tmp_path / "gates.md").read_text()
    assert "88% of product pairs" in txt and "no edges by more than 2 x the larger" in txt
    assert "| T3 | nmae | 0.5045" in txt and txt.rstrip().endswith("| usable |")


def test_gate_verdict():
    v = lambda *a, **k: R.gate_verdict(*a, **k)
    up, lo = [0.80, 0.81, 0.82], [0.70, 0.71, 0.72]
    assert v(up, lo, [0.9], "roc_auc", 2160)["usable"]
    assert "seed noise" in v(up, [0.80, 0.80, 0.81], [0.9], "roc_auc", 2160)["label"]
    assert "ties" in v(up, lo, [0.811], "roc_auc", 2160)["label"]
    assert "2,000" in v(up, lo, [0.9], "roc_auc", 1999)["label"]
    assert v(lo, up, [0.5], "nmae", 2160)["usable"] and not v(up, lo, [0.9], "nmae", 2160)["usable"]  # lower is better


def test_stale_record_refused():
    f = R.design(["T1"], "gate")[1]
    rec = dict(f, settings=dict(R.FROZEN), neighbourhood="full_same_day", layer_impl="edgewise")
    R.check_record(f, rec)
    for bad in (dict(rec, seed=99), dict(rec, neighbourhood=None), dict(rec, settings=dict(R.FROZEN, max_epochs=1))):
        with pytest.raises(SystemExit):
            R.check_record(f, bad)


@unlocked
def test_main_refused_without_lock(tmp_path, monkeypatch):
    _all_tasks_in_plan(monkeypatch)
    monkeypatch.setitem(R.OUT, "main", tmp_path / "main")
    assert R.main(["--tasks", "T1"]) == R.EXIT_REFUSED and not (tmp_path / "main").exists()
    for kind, model, mode in (("lgbm", "lgbm_snapshot", "tabular"), ("graph", "share", "real")):
        with pytest.raises((RunRefused, lock.TestSplitLocked)):
            R.fit_one(dict(task="T1", kind=kind, model=model, mode=mode, seed=0, stage="main"), tmp_path / "x.json")
    assert not (tmp_path / "x.json").exists()


def test_main_refuses_task_that_failed_the_real_gate(tmp_path, monkeypatch):
    """Real GATE_EXCLUDED: main stops at the task filter, before the run starts, the lock is checked or data is read."""
    assert R.EXCLUDED is scg_data.GATE_EXCLUDED and "T1" in R.EXCLUDED and "T1" not in R.TASK_ORDER

    def reached(*a, **k):
        raise AssertionError("main went past the task filter")
    monkeypatch.setitem(R.OUT, "main", tmp_path / "main")
    for obj, name in ((R, "run"), (R, "fit_one"), (lock, "check_unlocked"), (lock, "test_table"),
                      (scg_data, "read_series"), (scg_data, "get_database"), (scg_data.SCGTask, "get_table")):
        monkeypatch.setattr(obj, name, reached)
    with pytest.raises(SystemExit, match=r"not in the plan \(admissibility gate\): T1: "):
        R.main(["--tasks", "T1"])
    assert not (tmp_path / "main").exists()


def _git(root, *a):
    return subprocess.run(["git", "-C", str(root), *a], check=True, capture_output=True, text=True).stdout.strip()


def _repo(tmp_path, token=None):
    r = tmp_path / "repo"
    (r / "prereg").mkdir(parents=True)
    _git(r, "init", "-q")
    _git(r, "config", "user.email", "t@t")
    _git(r, "config", "user.name", "t")
    (r / "code.py").write_text("x = 1\n")
    _git(r, "add", ".")
    _git(r, "commit", "-qm", "code")
    y = _git(r, "rev-parse", "HEAD")
    add = r / "prereg/addendum_scg.md"
    add.write_text(f"draft\n\nCode commit: {y}\n")
    (r / "prereg/LOCK_scg").write_text((token or hashlib.sha256(add.read_bytes()).hexdigest()) + "\n")
    _git(r, "add", ".")
    _git(r, "commit", "-qm", "lock")
    return r, y


def test_start_rule(tmp_path):
    r, y = _repo(tmp_path)
    assert preflight(r, spec=scg_data.SCG_LOCK)["code_commit"] == y
    with pytest.raises(lock.TestSplitLocked):  # another experiment's lock does not open SCG
        preflight(r, spec=lock.STAGE_A)
    (r / "scratch.txt").write_text("x")
    with pytest.raises(RunRefused):
        preflight(r, spec=scg_data.SCG_LOCK)
    (r / "scratch.txt").unlink()
    (r / "code.py").write_text("x = 2\n")
    _git(r, "commit", "-qam", "code change")
    with pytest.raises(RunRefused):
        preflight(r, spec=scg_data.SCG_LOCK)


def test_start_rule_wrong_token(tmp_path):
    r, _ = _repo(tmp_path, token="0" * 64)
    with pytest.raises(lock.TestSplitLocked):
        preflight(r, spec=scg_data.SCG_LOCK)


def test_data_pin(tmp_path):
    assert R.check_data() == len(scg_pin.pinned_files(scg_data.data_dir()))
    d = tmp_path / "raw"
    shutil.copytree(scg_data.data_dir(), d)
    assert R.check_data(d) > 0
    f = d / scg_data.HOMO / "Edges" / "Edges (Plant).csv"
    orig = f.read_bytes()
    f.write_bytes(orig[:-1] + b"9")
    with pytest.raises(RunRefused, match="differs"):
        R.check_data(d)
    f.unlink()
    with pytest.raises(RunRefused, match="missing"):
        R.check_data(d)
    f.write_bytes(orig)
    (d / "extra.csv").write_text("x\n")
    with pytest.raises(RunRefused, match="not in manifest"):
        R.check_data(d)


def test_gate_lgbm_fit_process(tmp_path):
    f = dict(task="T3", kind="lgbm", model="lgbm_snapshot_agg", mode="tabular", seed=0, stage="gate")
    out = tmp_path / "r.json"
    subprocess.run([sys.executable, "-W", "ignore", str(SCRIPT), "_fit", json.dumps(f), str(out)], check=True,
                   capture_output=True, timeout=300)
    rec = json.loads(out.read_text())
    assert rec["metric"] == "nmae" and "test_metric" not in rec and rec["n_features"] == 13 + 8 * (1 + 2 * 12)
    R.check_record(f, rec)
