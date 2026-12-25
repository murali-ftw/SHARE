"""run_olist.py: design, start rule with OLIST_LOCK and the data pin, gate rule. No fit runs and no test label is read."""
import ast
import hashlib
import importlib.util
import json
import subprocess
from collections import Counter

import pytest

from spatial import lock, olist_data as D, olist_pin
from spatial.aw_pin import DataMismatch
from spatial.runner import RunRefused, preflight

ROOT = lock.REPO
_spec = importlib.util.spec_from_file_location("run_olist", ROOT / "scripts/07-olist/run_olist.py")
R = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(R)
FAN = [5, 3, 3, 3, 3]
unlocked = pytest.mark.skipif((ROOT / D.OLIST_LOCK.lockfile).exists(), reason="Olist lock present")


@pytest.fixture
def configured(monkeypatch, tmp_path):
    monkeypatch.setattr(D, "FANOUTS", FAN)
    monkeypatch.setattr(D, "GATE_PASSED", ("O1", "O2"))
    monkeypatch.setattr(R, "OUT", {"gate": tmp_path / "gate", "main": tmp_path / "main"})
    monkeypatch.setattr(R, "GATE_REPORT", tmp_path / "gates.md")

    def no_process(*a, **k):
        raise AssertionError("a fit process was started")
    return no_process


def test_main_design():
    fits = R.design(["O1", "O2"], "main")
    assert len(fits) == 220 == len({R.key(f) for f in fits})
    n = Counter((f["model"], f["mode"]) for f in fits if f["task"] == "O1")
    five = {("share", m): n.pop(("share", m)) for m in ("shuffled_global", "shuffled_own_kept")}
    assert set(five.values()) == {5} and set(n.values()) == {10} and len(n) == 10
    assert sum(f["kind"] == "graph" for f in fits) == 160
    from spatial import olist_analysis
    assert {a: len(s) for a, s in olist_analysis.expected_arms().items()} == {**n, **five}


def test_gate_design():
    fits = R.design(["O2"], "gate")
    assert sorted(R.key(f) for f in fits) == sorted(
        ["O2__lgbm_snapshot_agg__tabular__s0"] + [f"O2__share__{m}__s{s}" for m in ("real", "shuffled_cohort") for s in range(3)])


def test_task_filter(monkeypatch):
    assert R.parse_tasks(None, "gate") == ["O1", "O2"]
    monkeypatch.setattr(D, "GATE_PASSED", None)
    with pytest.raises(SystemExit, match="run the gate first"):
        R.parse_tasks(None, "main")
    monkeypatch.setattr(D, "GATE_PASSED", ("O2",))
    assert R.parse_tasks(None, "main") == ["O2"]
    for bad in ("O1", "O2,O2", "X", ","):
        with pytest.raises(SystemExit):
            R.parse_tasks(bad, "main")
    monkeypatch.setattr(D, "GATE_PASSED", ())
    with pytest.raises(SystemExit):
        R.parse_tasks(None, "main")


# ---- lock, settings and pin
@unlocked
def test_main_refused_without_lock(configured, monkeypatch, tmp_path):
    monkeypatch.setattr(R.subprocess, "run", configured)
    monkeypatch.setattr(R, "preflight", lambda root, spec: lock.check_unlocked(root, spec))
    assert R.main(["--tasks", "O1"]) == R.AW.EXIT_REFUSED and not (tmp_path / "main").exists()


@unlocked
@pytest.mark.parametrize("kind,model,mode", [("lgbm", "lgbm_snapshot_history", "tabular"), ("graph", "share", "real")])
def test_fit_process_refused_without_lock(configured, tmp_path, kind, model, mode):
    f = dict(task="O1", kind=kind, model=model, mode=mode, seed=0, stage="main")
    with pytest.raises(lock.TestSplitLocked, match="olist"):
        R.fit_one(f, tmp_path / "x.json")
    assert not (tmp_path / "x.json").exists()


@pytest.mark.parametrize("stage", ["gate", "main"])
def test_refused_without_fanouts_or_with_changed_data(configured, monkeypatch, capsys, stage):
    monkeypatch.setattr(R.subprocess, "run", configured)
    monkeypatch.setattr(R, "preflight", lambda root, spec: {})
    monkeypatch.setattr(D, "FANOUTS", None)
    assert R.main(["--gate"] if stage == "gate" else []) == R.AW.EXIT_REFUSED
    assert "FANOUTS is not set" in capsys.readouterr().err
    monkeypatch.setattr(D, "FANOUTS", FAN)

    def changed():
        raise DataMismatch("sha256 differs: olist_orders_dataset.csv")
    monkeypatch.setattr(olist_pin, "check", changed)
    assert R.main(["--gate"] if stage == "gate" else []) == R.AW.EXIT_REFUSED
    assert "sha256 differs" in capsys.readouterr().err
    f = R.design(["O1"], stage)[0]
    with pytest.raises(RunRefused, match="sha256 differs"):
        R.fit_one(f, R.OUT[stage] / "x.json")


def test_only_the_main_run_asks_for_test(configured, monkeypatch, tmp_path):
    asked = {}
    monkeypatch.setattr(R, "check_start", lambda stage: {})
    monkeypatch.setattr(R.olist_lgbm, "fit", lambda *a, with_test, pred_path: asked.update({a[1]: with_test}) or {})
    for stage, model in (("gate", "lgbm_snapshot_agg"), ("main", "lgbm_snapshot_history")):
        R.fit_one(dict(task="O1", kind="lgbm", model=model, mode="tabular", seed=0, stage=stage), tmp_path / f"{stage}.json")
    assert asked == {"lgbm_snapshot_agg": False, "lgbm_snapshot_history": True}


def _git(root, *a):
    return subprocess.run(["git", "-C", str(root), "-c", "user.email=t@t", "-c", "user.name=t", *a], check=True,
                          capture_output=True, text=True).stdout.strip()


def _repo(root, name="olist", token=None):
    (root / "prereg").mkdir(parents=True)
    _git(root, "init", "-q")
    (root / "code.py").write_text("x = 1\n")
    _git(root, "add", ".")
    _git(root, "commit", "-qm", "code")
    y = _git(root, "rev-parse", "HEAD")
    add = root / f"prereg/addendum_{name}.md"
    add.write_text(f"draft\n\nCode commit: {y}\n")
    (root / f"prereg/LOCK_{name}").write_text((token or hashlib.sha256(add.read_bytes()).hexdigest()) + "\n")
    _git(root, "add", ".")
    _git(root, "commit", "-qm", "lock")
    return y


def test_start_rule(tmp_path):
    r = tmp_path / "r"
    y = _repo(r)
    assert preflight(r, spec=D.OLIST_LOCK)["code_commit"] == y
    (r / "scratch.txt").write_text("x")
    with pytest.raises(RunRefused, match="not clean"):
        preflight(r, spec=D.OLIST_LOCK)
    (r / "scratch.txt").unlink()
    (r / "code.py").write_text("x = 2\n")
    _git(r, "commit", "-qam", "code change")
    with pytest.raises(RunRefused, match="outside prereg"):
        preflight(r, spec=D.OLIST_LOCK)


@pytest.mark.parametrize("name,token", [("olist", "0" * 64), ("planted", None), ("aw", None), ("scg", None)])
def test_start_rule_wrong_or_other_lock(tmp_path, name, token):
    _repo(tmp_path / "r", name, token)
    with pytest.raises(lock.TestSplitLocked):
        preflight(tmp_path / "r", spec=D.OLIST_LOCK)


# ---- gate rule
POS = dict(train=5890, val=1000)


def test_gate_verdict():
    good = dict(real=[0.70, 0.71, 0.72], shuffled=[0.60, 0.61, 0.62])
    v = R.gate_verdict(**good, lgbm=0.71, n_test=12_507, positives=POS)
    assert v["passed"] and not v["b_met"]  # a tie with LightGBM no longer excludes a task
    assert v["gap_a"] == pytest.approx(0.10) and v["thr_a"] == pytest.approx(0.02)
    assert R.gate_verdict(**good, lgbm=0.90, n_test=12_507, positives=POS)["b_met"]
    noisy = R.gate_verdict([0.70, 0.71, 0.72], [0.55, 0.65, 0.75], 0.9, 12_507, POS)  # the larger SD counts
    assert not noisy["passed"] and "(a)" in noisy["label"]
    assert not R.gate_verdict([0.6, 0.61, 0.62], [0.7, 0.71, 0.72], 0.9, 12_507, POS)["passed"]
    assert "test rows" in R.gate_verdict(**good, lgbm=0.7, n_test=1999, positives=POS)["label"]
    assert "positives" in R.gate_verdict(**good, lgbm=0.7, n_test=2000, positives=dict(train=5890, val=149))["label"]


def test_gate_report_and_stale_records(configured):
    folder = R.OUT["gate"]
    folder.mkdir()
    val = {"real": 0.70, "shuffled_cohort": 0.60, "tabular": 0.70}
    counts = lambda t: (12_507, POS)
    fits = R.design(["O1"], "gate")
    assert R.gate_report(["O1"], counts) == 1 and not R.GATE_REPORT.exists()  # unfinished gate: no report
    for f in fits:
        rec = dict(f, val_metric=val[f["mode"]] + 0.001 * f["seed"], settings=dict(fanouts=FAN), device="cuda")
        (folder / f"{R.key(f)}.json").write_text(json.dumps(rec))
    assert R.gate_report(["O1"], counts) == 0
    txt = R.GATE_REPORT.read_text()
    assert "**passed**" in txt and "+0.1000, threshold 0.0020" in txt and "not gating" in txt and "not met" in txt and "ran on cuda" in txt
    p = folder / f"{R.key(fits[-1])}.json"
    p.write_text(json.dumps(dict(json.loads(p.read_text()), settings=dict(fanouts=[10, 10, 10]))))
    with pytest.raises(SystemExit, match="stale record"):
        R.gate_report(["O1"], counts)
    p.write_text(json.dumps(dict(json.loads(p.read_text()), settings=dict(fanouts=FAN), device="cpu")))
    with pytest.raises(SystemExit, match="different devices"):
        R.gate_report(["O1"], counts)


# ---- device
@pytest.mark.parametrize("args,device", [([], "cpu"), (["--device", "cuda"], "cuda")])
def test_device_reaches_every_fit_process_and_records_are_not_mixed(configured, monkeypatch, args, device):
    monkeypatch.setattr(R, "check_start", lambda stage: {})
    monkeypatch.setattr(R.AW, "free_disk_gb", lambda p: 1e3)
    seen = []

    def fake_run(cmd, **kw):
        f = json.loads(cmd[5])
        seen.append(cmd[7])
        rec = dict(f, settings=dict(fanouts=FAN), **(dict(device=cmd[7]) if f["kind"] == "graph" else {}))
        R.Path(cmd[6]).write_text(json.dumps(rec))
        return subprocess.CompletedProcess(cmd, 0)
    monkeypatch.setattr(R.subprocess, "run", fake_run)
    assert R.main(["--gate", *args]) == 0 and seen == [device] * 14
    assert R.main(["--gate", *args]) == 0 and len(seen) == 14  # finished fits are reused
    with pytest.raises(SystemExit, match="stale record.*device"):
        R.main(["--gate", "--device", "cpu" if device == "cuda" else "cuda"])


@pytest.mark.parametrize("kind,model,device,want", [("graph", "share", "cuda", ("cuda", 7)), ("graph", "share", "cpu", ("cpu", 7)),
                                                    ("lgbm", "lgbm_snapshot_agg", "cuda", ("cpu", None))])
def test_every_record_has_epochs_seconds_and_device(configured, monkeypatch, tmp_path, kind, model, device, want):
    from spatial import olist_fit
    monkeypatch.setattr(R, "check_start", lambda stage: {})
    monkeypatch.setattr(R.AW, "hardware", lambda torch=None: {})
    monkeypatch.setattr(olist_fit, "fit", lambda *a, device, **k: dict(epochs_run=7, device=device))
    monkeypatch.setattr(R.olist_lgbm, "fit", lambda *a, **k: dict(best_iteration=40))
    R.fit_one(dict(task="O1", kind=kind, model=model, mode="real", seed=0, stage="gate"), tmp_path / "x.json", device)
    rec = json.loads((tmp_path / "x.json").read_text())
    assert (rec["device"], rec["epochs_trained"]) == want and rec["wall_seconds"] >= 0
    assert rec["predictions_file"] == "x.npz"


def test_fanouts_are_set():
    assert D.FANOUTS == [10, 5, 3, 3, 3]


# ---- the timing probe is also run, on made-up data, in test_olist_device.py
def test_timing_probe_source():
    src = (ROOT / "scripts/07-olist/olist_timing.py").read_text()
    calls = [n for n in ast.walk(ast.parse(src)) if isinstance(n, ast.Call)]
    used = {ast.unparse(c.func).split(".")[-1] for c in calls}
    assert not used & {"item", "tolist", "evaluate", "evaluate_split", "official_metric", "roc_auc", "test_seed_arrays", "save", "savez"}
    prints = [ast.unparse(c) for c in calls if ast.unparse(c.func) == "print"]
    assert prints == ["print(json.dumps(one(a.task, json.loads(a.one))), flush=True)"]
