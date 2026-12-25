"""Sweep runner, sweep lock and sweep analysis (prereg/addendum_sweep_DRAFT.md). Throwaway git repos and
synthetic records only; no data, no test labels."""
import hashlib
import json
import subprocess
import types

import numpy as np
import pytest

from spatial import lock, sweep_analysis as SA, sweep_runner as SR
from spatial.runner import RunRefused


def git(root, *a):
    return subprocess.run(["git", "-C", str(root), *a], check=True, capture_output=True, text=True).stdout.strip()


def commit_all(root, msg):
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", msg)
    return git(root, "rev-parse", "HEAD")


def write_lock(root, addendum, lockfile):
    add = root / addendum
    (root / lockfile).write_text(hashlib.sha256(add.read_bytes()).hexdigest() + f"  {addendum}\n")


@pytest.fixture
def repo(tmp_path):
    """Code commit X, then Stage A's addendum and LOCK (valid), then the sweep addendum naming X."""
    git(tmp_path, "init", "-q")
    git(tmp_path, "config", "user.email", "t@t")
    git(tmp_path, "config", "user.name", "t")
    (tmp_path / ".gitignore").write_text("runs/\n")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "code.py").write_text("x = 1\n")
    (tmp_path / "prereg").mkdir()
    x = commit_all(tmp_path, "code")
    (tmp_path / "prereg" / "addendum.md").write_text("# Stage A\n\nCode commit: " + "0" * 40 + "\n")
    commit_all(tmp_path, "stage A addendum")
    write_lock(tmp_path, "prereg/addendum.md", "prereg/LOCK")
    (tmp_path / "prereg" / "addendum_sweep.md").write_text(f"# sweep\n\nCode commit: {x}\n")
    commit_all(tmp_path, "stage A lock and sweep addendum")
    return tmp_path, x


def lock_sweep(root):
    write_lock(root, "prereg/addendum_sweep.md", "prereg/LOCK_sweep")
    return commit_all(root, "sweep lock")


def never(*a, **k):
    pytest.fail("a fit ran although the sweep lock does not hold")


# ---- design ----
def test_design():
    for part, task in SR.PART_TASK.items():
        fits = SR.design(part)
        assert len(fits) == 50 and len({f.key for f in fits}) == 50
        assert {f.task for f in fits} == {task}
        assert {(f.arm, f.seed) for f in fits} == {(a, s) for a in SR.ARMS for s in range(10)}
        assert all(SR.SweepFit.from_key(f.key) == f for f in fits)
    assert SR.ARMS["B30"] == dict(n_bases=None, full_relation_weights=True)
    assert all(SR.ARMS[f"B{b}"] == dict(n_bases=b) for b in (1, 2, 4, 8))


def test_arm_settings():
    s = SR.arm_settings("B30")
    assert s["init_match_bases"] == 10 and s["n_layers"] == 3 and s["fanouts"] == [10, 10, 10]
    assert s["n_bases"] is None and s["full_relation_weights"] is True
    g = SR.gate_settings()
    assert g["n_bases"] == 10 and g["init_match_bases"] == 10 and "full_relation_weights" not in g


# ---- the sweep lock: Stage A's LOCK present, LOCK_sweep absent ----
def test_stage_a_lock_does_not_open_the_sweep(repo, tmp_path):
    root, x = repo
    assert lock.check_unlocked(root)  # Stage A's lock holds in this repo
    with pytest.raises(lock.TestSplitLocked, match="LOCK_sweep does not exist"):
        SR.sweep_preflight(root)
    out = root / "runs" / "sweep"
    with pytest.raises(lock.TestSplitLocked):
        SR.run_one(SR.SweepFit("study-outcome", "B1", 0), out, root, fitter=never)
    with pytest.raises(lock.TestSplitLocked):
        SR.run_part(1, out, root, spawn=never, log=lambda s: None)
    assert not out.exists() or not any(out.iterdir())  # no record, no prediction file, no metric written


def test_train_fit_refuses_test_without_the_sweep_lock(tmp_path, monkeypatch):
    """No data is loaded: both refusals happen at the top of fit."""
    from spatial import train
    with pytest.raises(train.TestEvaluationDisabled):
        train.fit("study-outcome", "share", "real", 0, with_test=True)                       # no lock named
    with pytest.raises(train.TestEvaluationDisabled):
        train.fit("study-outcome", "share", "real", 0, with_test=True, test_lock=lock.STAGE_A)  # Stage A's lock
    # a sweep lock whose files do not exist, whatever the real prereg/ holds
    absent = lock.LockSpec(str(tmp_path / "addendum_sweep.md"), str(tmp_path / "LOCK_sweep"))
    monkeypatch.setattr(lock, "SWEEP", absent)
    monkeypatch.setattr(train, "TEST_LOCKS", (absent,))
    monkeypatch.setattr(train, "load_dataset", lambda *a: pytest.fail("data loaded without the lock"))
    with pytest.raises(lock.TestSplitLocked):
        train.fit("study-outcome", "share", "real", 0, with_test=True, test_lock=lock.SWEEP)


def test_wrong_first_token_refused(repo):
    root, x = repo
    (root / "prereg" / "LOCK_sweep").write_text("0" * 64 + "  prereg/addendum_sweep.md\n")
    commit_all(root, "wrong lock")
    with pytest.raises(lock.TestSplitLocked, match="does not hold sha256"):
        SR.sweep_preflight(root)


def test_passes_when_locked(repo):
    root, x = repo
    head = lock_sweep(root)
    pre = SR.sweep_preflight(root)
    assert pre["code_commit"] == x and pre["git_commit"] == head
    assert pre["addendum_sha256"] == hashlib.sha256((root / "prereg" / "addendum_sweep.md").read_bytes()).hexdigest()


def test_dirty_tree_refused(repo):
    root, x = repo
    lock_sweep(root)
    (root / "notes.txt").write_text("untracked\n")
    with pytest.raises(RunRefused, match="not clean"):
        SR.sweep_preflight(root)
    (root / "notes.txt").unlink()
    (root / "src" / "code.py").write_text("x = 2\n")
    with pytest.raises(RunRefused, match="not clean"):
        SR.sweep_preflight(root)


def test_code_commit_not_an_ancestor_refused(repo):
    root, x = repo
    git(root, "checkout", "-q", "-b", "side", x)
    (root / "src" / "other.py").write_text("y = 1\n")
    other = commit_all(root, "side")
    git(root, "checkout", "-q", "-")
    add = root / "prereg" / "addendum_sweep.md"
    add.write_text(f"# sweep\n\nCode commit: {other}\n")
    commit_all(root, "pin a commit on another branch")
    lock_sweep(root)
    with pytest.raises(RunRefused, match="not an ancestor"):
        SR.sweep_preflight(root)


def test_change_outside_prereg_refused(repo):
    root, x = repo
    lock_sweep(root)
    (root / "src" / "code.py").write_text("x = 3\n")
    commit_all(root, "code change after the pin")
    with pytest.raises(RunRefused, match="outside prereg"):
        SR.sweep_preflight(root)


def test_run_one_stamps_record(repo):
    root, x = repo
    head = lock_sweep(root)
    out = root / "runs" / "sweep"
    rec = SR.run_one(SR.SweepFit("study-outcome", "B4", 3), out, root,
                     fitter=lambda f, p: dict(settings={"n_bases": 4}, arm=f.arm, test_metric=0.7))
    saved = json.loads((out / "study-outcome__share__B4__s3.json").read_text())
    assert saved == rec and saved["git_commit"] == head and saved["code_commit"] == x and saved["arm"] == "B4"


# ---- the loop: gate, order, checkpoint ----
class FakeSpawn:
    def __init__(self, out, gate_passed=True, fail_key=None):
        self.out, self.gate_passed, self.fail_key, self.calls = out, gate_passed, fail_key, []

    def __call__(self, args):
        self.calls.append(args)
        if args[0] in ("--gate",):
            pre = SR.sweep_preflight(self.root)
            (self.out / SR.GATE_FILE).write_text(json.dumps(dict(passed=self.gate_passed, differences=[] if self.gate_passed
                                                                 else ["epoch 0 val"], epochs_compared=13, **pre)))
            return types.SimpleNamespace(returncode=0, stderr="")
        key = args[1]
        if key == self.fail_key:
            return types.SimpleNamespace(returncode=1, stderr="boom")
        (self.out / f"{key}.json").write_text("{}")
        return types.SimpleNamespace(returncode=0, stderr="")


def test_part1_runs_gate_then_fits_and_resumes(repo):
    root, x = repo
    lock_sweep(root)
    out = root / "runs" / "sweep"
    sp = FakeSpawn(out)
    sp.root = root
    assert SR.run_part(1, out, root, spawn=sp, log=lambda s: None) == 0
    assert sp.calls[0][0] == "--gate" and len(sp.calls) == 51
    sp2 = FakeSpawn(out)
    sp2.root = root
    assert SR.run_part(1, out, root, spawn=sp2, log=lambda s: None) == 0 and sp2.calls == []  # gate kept, all done


def test_gate_failure_stops_part1(repo):
    root, x = repo
    lock_sweep(root)
    out = root / "runs" / "sweep"
    sp = FakeSpawn(out, gate_passed=False)
    sp.root = root
    assert SR.run_part(1, out, root, spawn=sp, log=lambda s: None) == SR.EXIT_GATE_FAILED
    assert len(sp.calls) == 1


def test_pre_lock_gate_result_not_accepted(repo):
    root, x = repo
    lock_sweep(root)
    out = root / "runs" / "sweep"
    out.mkdir(parents=True)
    (out / SR.GATE_FILE).write_text(json.dumps(dict(passed=True, code_commit=None, addendum_sha256=None,
                                                    differences=[], epochs_compared=13)))
    sp = FakeSpawn(out)
    sp.root = root
    SR.run_part(1, out, root, spawn=sp, log=lambda s: None)
    assert sp.calls[0][0] == "--gate"  # rerun under the lock


def test_part2_needs_part1(repo):
    root, x = repo
    lock_sweep(root)
    out = root / "runs" / "sweep"
    sp = FakeSpawn(out)
    sp.root = root
    assert SR.run_part(2, out, root, spawn=sp, log=lambda s: None) == SR.EXIT_ORDER and sp.calls == []


def test_failure_stops_and_is_logged(repo):
    root, x = repo
    lock_sweep(root)
    out = root / "runs" / "sweep"
    first = SR.design(1)[2].key
    sp = FakeSpawn(out, fail_key=first)
    sp.root = root
    assert SR.run_part(1, out, root, spawn=sp, log=lambda s: None) == 1
    lines = (out / "failures.jsonl").read_text().splitlines()
    assert json.loads(lines[-1])["fit"] == first


def test_checkpoint_pauses_at_twice_typical(repo):
    root, x = repo
    lock_sweep(root)
    out = root / "runs" / "sweep"
    t = [1000.0]
    sp = FakeSpawn(out)
    sp.root = root

    def spawn(args):
        r = sp(args)
        t[0] += 0.5 * 3600  # every fit takes half an hour on this fake clock
        return r
    assert SR.run_part(1, out, root, spawn=spawn, log=lambda s: None, now=lambda: t[0]) == SR.EXIT_CHECKPOINT
    n_done = len(list(out.glob("study-outcome__*.json")))
    assert n_done == 7  # 3.6 h limit: fits start while elapsed <= 3.6 h (gate counted in time)
    assert SR.run_part(1, out, root, spawn=spawn, log=lambda s: None, now=lambda: t[0], past_checkpoint=True) == 0
    assert json.loads((out / "part1_clock.json").read_text())["continued_past_checkpoint"]


def test_gate_compare_is_exact():
    a = dict(epochs_run=2, best_epoch=1, val_metric=0.5,
             epochs=[dict(val=0.4, train_loss=1.0, batches=3), dict(val=0.5, train_loss=0.9, batches=3)])
    assert SR.gate_compare(a, json.loads(json.dumps(a)))["passed"]
    b = json.loads(json.dumps(a))
    b["epochs"][1]["val"] = 0.5 + 1e-16 if 0.5 + 1e-16 != 0.5 else 0.5000000000000001
    r = SR.gate_compare(a, b)
    assert not r["passed"] and "epoch 1 val" in r["differences"][0]


# ---- Stage A reuse (section 6) ----
def stage_a_rec(seed, **over):
    s = dict(hidden=64, n_layers=3, n_bases=10, lr=1e-3, weight_decay=1e-4, clip=1.0, patience=4, max_epochs=50,
             batch_size=512, fanouts=[10, 10, 10], eval_batch_size=1024, torch_threads=8)
    r = dict(task="study-outcome", model="share", mode="real", seed=seed, settings=s, code_commit=SA.STAGE_A_CODE_COMMIT)
    for k, v in over.items():
        if k in s:
            s[k] = v
        else:
            r[k] = v
    return r


SWEEP_SETTINGS = dict(stage_a_rec(0)["settings"], n_bases=1, init_match_bases=10)


def test_reuse_matches_explicit_fields():
    recs = [stage_a_rec(s) for s in range(10)] + [stage_a_rec(0, mode="none"), stage_a_rec(1, n_bases=4)]
    m = SA.match_stage_a(recs, "study-outcome", SWEEP_SETTINGS)
    assert sorted(m) == list(range(10)) and all(r["mode"] == "real" and r["settings"]["n_bases"] == 10 for r in m.values())


@pytest.mark.parametrize("bad", [
    lambda recs: recs.pop(3),                                                     # missing seed
    lambda recs: recs.append(stage_a_rec(2)),                                     # duplicate
    lambda recs: recs.__setitem__(4, stage_a_rec(4, lr=2e-3)),                    # other setting differs
    lambda recs: recs.__setitem__(5, stage_a_rec(5, code_commit="f" * 40)),       # wrong commit -> missing
])
def test_reuse_refuses(bad):
    recs = [stage_a_rec(s) for s in range(10)]
    bad(recs)
    with pytest.raises(SA.ReuseRefused):
        SA.match_stage_a(recs, "study-outcome", SWEEP_SETTINGS)


# ---- curve shape (section 9) ----
@pytest.mark.parametrize("vals,expect", [
    ((0.700, 0.701, 0.702, 0.703, 0.704, 0.705), "flat"),
    ((0.68, 0.69, 0.70, 0.71, 0.715, 0.72), "rising"),
    ((0.72, 0.71, 0.70, 0.69, 0.69, 0.68), "falling"),
    ((0.68, 0.69, 0.71, 0.70, 0.695, 0.685), "peak"),
    ((0.68, 0.69, 0.71, 0.70, 0.705, 0.708), "plateau"),
])
def test_curve_shape(vals, expect):
    assert SA.curve_shape(dict(zip(SA.ORDER, vals)), 1.0, 0.01) == expect


def test_curve_shape_respects_sign():
    nmae = dict(zip(SA.ORDER, (0.150, 0.149, 0.148, 0.147, 0.146, 0.140)))  # lower is better: B = 30 best
    assert SA.curve_shape(nmae, -1.0, 0.002) == "rising"


# ---- end-to-end on synthetic records ----
def test_analyse_synthetic_regression():
    rng = np.random.default_rng(0)
    n = 400
    y = rng.normal(size=n)
    ids = np.arange(n)
    shift = {"B1": 0.8, "B2": 0.6, "B4": 0.4, "B8": 0.25, "B10": 0.2, "B30": 0.2}   # noise scale per arm
    preds, recs, stage = {}, [], {}
    for arm, sc in shift.items():
        for s in range(10):
            p = y + rng.normal(scale=sc, size=n)
            r = dict(arm=arm, seed=s, n_params={"total": 1000 * (1 + list(shift).index(arm))},
                     test_metric=float(np.abs(y - p).mean() / 1.0), predictions=p)
            (stage.__setitem__(s, r) if arm == "B10" else recs.append(r))
    res = SA.analyse("study-adverse", "nmae", y, recs, stage, lambda r: (ids, r["predictions"]), 1.0)
    labels = {c["number"]: c["labels"] for c in res["primary"]}
    assert "difference, in B's favour" in labels[3]                               # B = 1 clearly worse than B = 30
    assert res["curve_shape"] == "rising" and len(res["curve"]) == 6
    assert [c["B"] for c in res["curve"]] == [1, 2, 4, 8, 10, 30]
    md = SA.render(res, dict(code_commit="x", git_commit="h", addendum_sha256="d"), SA.cost_rows(
        [dict(r, seconds_total=1, epochs_run=1, peak_rss_gb=1) for r in recs],
        {s: dict(r, seconds_total=1, epochs_run=1, peak_rss_gb=1) for s, r in stage.items()}))
    assert "Disclosure" in md and "SHARE B = 10 (Stage A records)" in md
    svg = SA.svg_curve([(c["B"], c["mean"], *c["ci95"], f"B={c['B']}") for c in res["curve"]], "B", "nmae")
    assert svg.startswith("<svg") and svg.count("<circle") == 6


def test_analyse_refuses_mismatched_test_entities():
    y = np.zeros(10)
    recs = [dict(arm=a, seed=s, n_params={"total": 1}, test_metric=0.0, ids=np.arange(10))
            for a in ("B1", "B2", "B4", "B8", "B30") for s in range(10)]
    stage = {s: dict(arm="B10", seed=s, n_params={"total": 1}, test_metric=0.0, ids=np.arange(10)[::-1]) for s in range(10)}
    with pytest.raises(ValueError, match="test entities differ"):
        SA.analyse("study-adverse", "nmae", y, recs, stage, lambda r: (r["ids"], np.zeros(10)), 1.0)


def test_analysis_module_imports_neither_torch_nor_lightgbm():
    import sys
    code = "import sys; sys.path.insert(0, 'src'); import spatial.sweep_analysis, spatial.sweep_runner; " \
           "assert 'torch' not in sys.modules and 'lightgbm' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True, cwd=str(lock.REPO))
