"""Planted runner: plans, keys, and that it never asks for test evaluation."""
import inspect

from spatial import planted, planted_runner as P


def test_plans_have_the_expected_sizes():
    assert len(P.plan("gates1")) == 5 * 3 * 2
    assert len(P.plan("diag1")) == 2 * 4 * 2 * 2
    assert len(P.plan("timing1")) == 7


def test_keys_are_unique_and_cells_parse():
    for name in ("gates1", "diag1", "timing1"):
        fits = P.plan(name)
        assert len({P.key(*f) for f in fits}) == len(fits)
        for f in fits:
            c = planted.cell_from_name(f[0])
            assert c.R == P.R_GRID and c.gen_seed == 0


def test_graph_settings_are_depth_2_and_carry_the_flag():
    s = P.graph_settings(True)
    assert s["n_layers"] == 2 and s["fanouts"] == [10, 10] and s["shared_relation_feature_map"] is True
    assert P.graph_settings(False)["shared_relation_feature_map"] is False


def test_runner_never_requests_test_evaluation():
    src = inspect.getsource(P)
    assert "with_test=True" not in src and "test_seed_arrays" not in src and "evaluate_test" not in src


import json as _json

import pytest

from spatial import planted_gates as G


def test_new_plans():
    assert len(P.plan("gates2")) == 5 * 3 * 2 + 5 * 2
    assert sum(f[1] == "lgbm_snapshot" for f in P.plan("gates2")) == 10
    assert [f[1:4] for f in P.plan("timing_rgat")] == [("rgat", "real", s) for s in (0, 1, 2)]


def _fake_spawn(times, clock):
    def spawn(f, out_dir):
        clock[0] += times
        (out_dir / f"{P.key(*f)}.json").write_text(_json.dumps(dict(val_metric=0.5, peak_rss_gb=1.0)))
        return 0
    return spawn


def test_gate_rerun_waits_for_the_sweep(tmp_path):
    rc = P.run_batch("gates2", out_root=tmp_path, log=lambda s: None, sweep_done=lambda: False,
                     lock_present=lambda: False, spawn_fit=_fake_spawn(1, [0]))
    assert rc == P.EXIT_SWEEP_RUNNING and not list((tmp_path / "gates2").glob("*.json"))


def test_pause_when_lock_sweep_exists_and_sweep_incomplete(tmp_path):
    rc = P.run_batch("timing_rgat", out_root=tmp_path, log=lambda s: None, sweep_done=lambda: False,
                     lock_present=lambda: True, spawn_fit=_fake_spawn(1, [0]))
    assert rc == P.EXIT_LOCK_SWEEP and not list((tmp_path / "timing_rgat").glob("*.json"))


def test_checkpoint_at_twice_typical(tmp_path):
    clock = [0.0]
    per_fit = 1.5 * P.TYPICAL_HOURS["timing_rgat"] * 3600  # each fake fit takes 1.5 x the batch's typical time
    kw = dict(out_root=tmp_path, log=lambda s: None, sweep_done=lambda: True, lock_present=lambda: False,
              now=lambda: clock[0])
    rc = P.run_batch("timing_rgat", spawn_fit=_fake_spawn(per_fit, clock), **kw)
    assert rc == P.EXIT_CHECKPOINT  # before the 3rd fit, elapsed 3.0 x typical > 2 x typical
    assert len(list((tmp_path / "timing_rgat").glob("*.json"))) == 2
    assert P.run_batch("timing_rgat", spawn_fit=_fake_spawn(per_fit, clock), past_checkpoint=True, **kw) == 0


def test_sweep_complete_reads_the_done_markers(tmp_path):
    (tmp_path / "runs" / "sweep").mkdir(parents=True)
    (tmp_path / "runs" / "sweep_part1.log").write_text("...\nPART_1_DONE\n")
    assert not P.sweep_complete(tmp_path)
    (tmp_path / "runs" / "sweep_part2.log").write_text("PART_2_DONE\n")
    assert P.sweep_complete(tmp_path)


def _records(lgbm_null=0.788, lgbm_signal=0.88):
    R, O = {}, {}
    for c in G.SIGNAL + (G.NULL,):
        null = c == G.NULL
        vals = dict(real=0.788 if null else 0.67, shuffled_cohort=0.788 if null else 0.79, none=0.788 if null else 0.88)
        for mode, v in vals.items():
            for s in (0, 1):
                R[f"{c}__share__{mode}__s{s}__map1"] = dict(val_metric=v + 0.001 * s)
        for s in (0, 1):
            R[f"{c}__lgbm_snapshot__tabular__s{s}__map1"] = dict(val_metric=lgbm_null if null else lgbm_signal)
        O[c] = dict(oracle_val_nmae=0.788 if null else 0.56, row_oracle_val_nmae=0.788 if null else 0.56,
                    mean_val_nmae=0.788 if null else 0.89)
    return R, O


def test_gates_pass_and_null_tolerance_is_the_smallest_signal_delta():
    res = G.evaluate_gates(*_records())
    assert res["all_pass"]
    assert res["null_tolerance"] == pytest.approx(min(res["cells"][c]["delta"] for c in G.SIGNAL))
    assert res["cells"][G.NULL]["delta"] == res["null_tolerance"]


def test_g7_fails_when_lgbm_snapshot_beats_the_mean_by_more_than_delta():
    res = G.evaluate_gates(*_records(lgbm_signal=0.75))
    assert not res["all_pass"]
    assert all(not res["cells"][c]["gates"]["G7"] for c in G.SIGNAL)
    res = G.evaluate_gates(*_records(lgbm_null=0.70))
    assert not res["cells"][G.NULL]["gates"]["G7"]


# ---- --sweep-finished ------------------------------------------------------------------------------------------
def _batch(root, plan, **kw):
    """run_batch with an incomplete sweep and LOCK_sweep present -> (exit code, log lines, keys of the fits run)."""
    lines, ran = [], []
    fake = _fake_spawn(0, [0])

    def spawn(f, out_dir):
        ran.append(P.key(*f))
        return fake(f, out_dir)

    args = dict(out_root=root, log=lines.append, sweep_done=lambda: False, lock_present=lambda: True, spawn_fit=spawn)
    return P.run_batch(plan, **{**args, **kw}), lines, ran


def test_gates2_without_the_flag_still_waits_for_the_sweep(tmp_path):
    rc, lines, ran = _batch(tmp_path, "gates2")
    assert rc == P.EXIT_SWEEP_RUNNING == 7 and not ran and P.SWEEP_FINISHED_LINE not in lines


def test_gates2_with_the_flag_runs_every_fit_and_logs_it_once(tmp_path):
    rc, lines, ran = _batch(tmp_path, "gates2", sweep_finished=True)
    assert rc == 0 and ran == [P.key(*f) for f in P.plan("gates2")]
    assert P.SWEEP_FINISHED_LINE == "sweep finished: confirmed by the owner (--sweep-finished)"
    assert lines[0] == P.SWEEP_FINISHED_LINE and lines.count(P.SWEEP_FINISHED_LINE) == 1


def test_the_flag_does_not_change_a_plan_outside_after_sweep_plans(tmp_path):
    name = "timing1"
    assert name not in P.AFTER_SWEEP_PLANS
    out = {}
    for flag in (False, True):  # sweep complete: the flag may only add its log line
        out[flag] = _batch(tmp_path / str(flag), name, sweep_finished=flag, sweep_done=lambda: True, now=lambda: 0.0)
    assert out[False][0] == out[True][0] == 0
    assert out[False][2] == out[True][2] == [P.key(*f) for f in P.plan(name)]
    assert out[True][1] == [P.SWEEP_FINISHED_LINE] + out[False][1]
    records = [{p.name: p.read_text() for p in (tmp_path / str(flag) / name).iterdir()} for flag in (False, True)]
    assert records[0] == records[1]
    # sweep incomplete and LOCK_sweep present: paused without the flag, not with it
    assert _batch(tmp_path / "a", name)[0] == P.EXIT_LOCK_SWEEP
    assert _batch(tmp_path / "b", name, sweep_finished=True)[0] == 0


@pytest.mark.parametrize("name", ["gates2", "timing1"])
def test_dry_run_is_the_same_with_and_without_the_flag(tmp_path, name):
    a, b = [_batch(tmp_path, name, dry_run=True, sweep_finished=flag) for flag in (False, True)]
    assert a == b and a[0] == 0 and not a[2]


def test_the_flag_keeps_the_other_checks(tmp_path, monkeypatch):
    import shutil
    import types

    first = P.key(*P.plan("gates2")[0])
    (tmp_path / "device" / "gates2").mkdir(parents=True)
    (tmp_path / "device" / "gates2" / f"{first}.json").write_text(_json.dumps(dict(device="cpu")))
    assert _batch(tmp_path / "device", "gates2", sweep_finished=True, device="cuda")[0] == P.EXIT_DEVICE
    clock = iter([0.0] + [1e9] * 10)
    assert _batch(tmp_path / "time", "gates2", sweep_finished=True, now=lambda: next(clock))[0] == P.EXIT_CHECKPOINT

    def big(f, out_dir):
        (out_dir / f"{P.key(*f)}.json").write_text(_json.dumps(dict(val_metric=0.5, peak_rss_gb=P.MEMORY_STOP_GB + 1)))
        return 0

    assert _batch(tmp_path / "memory", "gates2", sweep_finished=True, spawn_fit=big)[0] == P.EXIT_MEMORY
    monkeypatch.setattr(shutil, "disk_usage", lambda p: types.SimpleNamespace(free=0))
    assert _batch(tmp_path / "disk", "gates2", sweep_finished=True)[0] == P.EXIT_DISK


@pytest.mark.parametrize("args, want", [([], False), (["--sweep-finished"], True)])
def test_the_flag_is_off_by_default_on_the_command_line(monkeypatch, args, want):
    seen = {}
    monkeypatch.setattr(P, "run_batch", lambda *a, **kw: seen.update(kw) or 0)
    assert P.main(["batch", "--plan", "gates2", *args]) == 0
    assert seen["sweep_finished"] is want


# ---- plan("full") ----------------------------------------------------------------------------------------------
import hashlib
import os
import re
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

from spatial import lock
from spatial import planted_analysis as A
from spatial import planted_main as M
from spatial.runner import EXIT_MEMORY_STOP, EXIT_REFUSED, RunRefused

REPO = Path(__file__).resolve().parents[1]


def test_full_plan_is_the_378_fit_design(tmp_path):
    fits = P.plan("full")
    assert len(fits) == len(set(fits)) == len({P.key(*f) for f in fits}) == 378
    assert Counter(f[0][-1] for f in fits) == {"0": 126, "1": 126, "2": 126}
    assert Counter(f[3] for f in fits) == {0: 189, 1: 189}
    assert set(Counter((f[0], f[4]) for f in fits).values()) == {18}  # 9 arms x 2 model seeds
    cells = {(f[0][:-3], f[4]) for f in fits}
    assert cells == {("R30_uniform_shared", True), ("R30_uniform_distinct", True), ("R30_heavy_shared", True),
                     ("R30_heavy_distinct", True), ("R30_heavy_null", True), ("R30_heavy_shared", False),
                     ("R30_heavy_distinct", False)}
    assert {(f[1], f[2]) for f in fits} == {
        ("share", "real"), ("share", "shuffled_cohort"), ("share", "none"), ("rgcn", "real"), ("rgat", "real"),
        ("gat", "real"), ("sage", "real"), ("lgbm_snapshot", "tabular"), ("lgbm_snapshot_agg", "tabular")}
    assert P.TYPICAL_HOURS["full"] == 2.5
    lines = []
    assert P.run_batch("full", dry_run=True, out_root=tmp_path, log=lines.append) == 0
    assert lines[0] == "full: 378 fits" and len(lines) == 379


# ---- the locked runner: throwaway git repos and made-up records --------------------------------------------------
def git(root, *a):
    return subprocess.run(["git", "-C", str(root), *a], check=True, capture_output=True, text=True).stdout.strip()


def commit_all(root, msg):
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", msg)
    return git(root, "rev-parse", "HEAD")


@pytest.fixture
def repo(tmp_path):
    """Code commit X, Stage A's lock (valid), the planted addendum naming X; no LOCK_planted yet."""
    root = tmp_path / "repo"
    (root / "src").mkdir(parents=True)
    (root / "prereg").mkdir()
    git(root, "init", "-q")
    git(root, "config", "user.email", "t@t")
    git(root, "config", "user.name", "t")
    (root / ".gitignore").write_text("runs/\nCOMMIT\n")
    (root / "src/code.py").write_text("x = 1\n")
    x = commit_all(root, "code")
    (root / "prereg/addendum.md").write_text(f"Code commit: {x}\n")
    (root / "prereg/LOCK").write_text(hashlib.sha256((root / "prereg/addendum.md").read_bytes()).hexdigest())
    (root / "prereg/addendum_planted.md").write_text(f"# planted\n\nCode commit: {x}\n")
    commit_all(root, "addenda")
    return root, x


def lock_planted(root):
    digest = hashlib.sha256((root / "prereg/addendum_planted.md").read_bytes()).hexdigest()
    (root / "prereg/LOCK_planted").write_text(digest + "\n")
    return commit_all(root, "lock")


def no_batch():
    return []


def fake_record(key, pre, device="cuda", **kw):
    fit = M.design()[key]
    return dict(M.describe(fit), device=P.fit_device(fit, device), code_commit=pre["code_commit"],
                addendum_sha256=pre["addendum_sha256"], **kw)


def start(root, spawn=None, **kw):
    """run_all in the throwaway repo -> (exit code, log lines, keys spawned)."""
    out, lines, ran = root / "runs/planted_main", [], []

    def write(key, out, device):
        (out / f"{key}.json").write_text(_json.dumps(fake_record(key, M.start_check(root), "cuda")))
        return 0

    def spawned(key, out, device):
        ran.append(key)
        assert device == P.fit_device(M.design()[key], kw.get("device", "cuda"))
        return (spawn or write)(key, out, device)

    args = dict(device="cuda", out=out, root=root, log=lines.append, running=no_batch)
    return M.run_all(**{**args, **kw}, spawn=spawned), lines, ran


@pytest.fixture
def three_fits(monkeypatch):
    """A design of three fits, so the loop tests stay fast."""
    full = M.design()
    some = {k: full[k] for k in list(full)[:3]}
    monkeypatch.setattr(M, "design", lambda: some)
    return list(some)


def test_refuses_without_the_planted_lock(repo):
    root, x = repo
    assert lock.check_unlocked(root)  # Stage A's lock holds, and does not open this run
    with pytest.raises(lock.TestSplitLocked, match="LOCK_planted does not exist"):
        start(root)
    with pytest.raises(lock.TestSplitLocked):
        M.run_one(next(iter(M.design())), root / "runs/planted_main", "cuda", root, running=no_batch,
                  fitters=dict(graph=lambda *a: pytest.fail("fit ran"), lgbm=lambda *a: pytest.fail("fit ran")))
    assert not (root / "runs").exists()


def test_version_rule(repo):
    root, x = repo
    head = lock_planted(root)
    assert M.start_check(root) == dict(git_commit=head, code_commit=x, addendum_sha256=hashlib.sha256(
        (root / "prereg/addendum_planted.md").read_bytes()).hexdigest())
    (root / "src/code.py").write_text("x = 2\n")
    with pytest.raises(RunRefused, match="dirty"):
        M.start_check(root)
    git(root, "checkout", "--", "src")
    (root / "notes.txt").write_text("untracked\n")
    with pytest.raises(RunRefused, match="not clean"):
        M.start_check(root)
    (root / "notes.txt").unlink()
    (root / "COMMIT").write_text(f"{head}\nclean\n")
    (root / ".git").rename(root / "git_elsewhere")
    with pytest.raises(RunRefused, match="COMMIT file is not enough"):
        M.start_check(root)


def test_code_change_after_the_pin_is_refused(repo):
    root, x = repo
    lock_planted(root)
    (root / "src/code.py").write_text("x = 3\n")
    commit_all(root, "code change after the pin")
    with pytest.raises(RunRefused, match="outside prereg"):
        start(root)


def test_runs_everything_and_resumes(repo, three_fits):
    root, x = repo
    lock_planted(root)
    rc, lines, ran = start(root)
    assert rc == 0 and ran == three_fits and lines[-1] == "ALL_DONE"
    assert not (root / "runs/planted_main" / M.PID_FILE).exists()
    rc, lines, ran = start(root)
    assert rc == 0 and ran == []


@pytest.mark.parametrize("change, match", [(dict(code_commit="0" * 40), "code_commit"),
                                           (dict(addendum_sha256="0" * 64), "addendum_sha256"),
                                           (dict(device="cpu"), "devices are not mixed")])
def test_resume_refuses_records_of_another_run(repo, three_fits, change, match):
    root, x = repo
    lock_planted(root)
    assert start(root)[0] == 0
    p = root / "runs/planted_main" / f"{three_fits[0]}.json"
    p.write_text(_json.dumps({**_json.loads(p.read_text()), **change}))
    with pytest.raises(RunRefused, match=match):
        start(root, spawn=lambda *a: pytest.fail("a fit ran"))


def test_a_failed_fit_is_logged_the_run_goes_on_and_it_is_never_rerun(repo, three_fits):
    root, x = repo
    lock_planted(root)
    pre = M.start_check(root)

    def spawn(key, out, device):
        if key == three_fits[1]:
            (out / f"{key}.log").write_text("boom")
            return 1
        (out / f"{key}.json").write_text(_json.dumps(fake_record(key, pre)))
        return 0

    rc, lines, ran = start(root, spawn)
    assert rc == M.EXIT_FAILURES and ran == three_fits
    f = root / "runs/planted_main" / M.FAILURES_FILE
    entries = [_json.loads(s) for s in f.read_text().splitlines()]
    assert [(e["fit"], e["returncode"], e["log_tail"]) for e in entries] == [(three_fits[1], 1, "boom")]
    rc, lines, ran = start(root)
    assert rc == M.EXIT_FAILURES and ran == [] and any("NOT RERUN" in s and three_fits[1] in s for s in lines)
    M.reopen([three_fits[1]], f.parent, running=no_batch, log=lambda s: None)
    assert start(root)[::2] == (0, [three_fits[1]])
    assert [e["fit"] for e in M.read_failures(f.parent, M.REOPENED_FILE)] == [three_fits[1]]  # still on file


@pytest.mark.parametrize("rc, logged", [(EXIT_MEMORY_STOP, True), (EXIT_REFUSED, False)])
def test_memory_stop_and_refusal_stop_the_run(repo, three_fits, rc, logged):
    root, x = repo
    lock_planted(root)
    got, lines, ran = start(root, lambda *a: rc)
    assert got == rc and ran == three_fits[:1]
    assert (root / "runs/planted_main" / M.FAILURES_FILE).exists() is logged


def test_disk_and_checkpoint(repo, three_fits, monkeypatch):
    root, x = repo
    lock_planted(root)
    clock = [0.0]
    pre = M.start_check(root)

    def slow(key, out, device):
        clock[0] += 3 * 3600  # limit is 2 x 2.5 h
        (out / f"{key}.json").write_text(_json.dumps(fake_record(key, pre)))
        return 0

    rc, _, ran = start(root, slow, now=lambda: clock[0])
    assert rc == M.EXIT_CHECKPOINT and ran == three_fits[:2]
    assert start(root, slow, now=lambda: clock[0])[::2] == (M.EXIT_CHECKPOINT, [])  # the clock survives a restart
    monkeypatch.setattr(M, "free_disk_gb", lambda p: 29.0)
    assert start(root, slow, now=lambda: clock[0], past_checkpoint=True)[::2] == (M.EXIT_DISK, [])
    monkeypatch.setattr(M, "free_disk_gb", lambda p: 31.0)
    assert start(root, slow, now=lambda: clock[0], past_checkpoint=True)[::2] == (0, three_fits[2:])


def failure(key, **kw):
    return dict(dict(fit=key, returncode=1, reason="fit failed", time=100.0, log_tail="Traceback\nValueError: a | b\n"), **kw)


def write_failures(out, *entries):
    (out / M.FAILURES_FILE).write_text("".join(_json.dumps(e) + "\n" for e in entries))


def test_reopen_moves_the_line_and_appends_to_the_history(tmp_path):
    a, b, c = list(M.design())[:3]
    first, second, third = failure(a), failure(b, time=200.0), failure(c, time=300.0)
    write_failures(tmp_path, first, second, third)
    (tmp_path / f"{a}.log").write_text("log")
    M.reopen([b], tmp_path, running=no_batch, log=lambda s: None)
    assert M.read_failures(tmp_path) == [first, third]
    history = (tmp_path / M.REOPENED_FILE).read_text()
    (e,) = M.read_failures(tmp_path, M.REOPENED_FILE)
    stamp = e.pop("reopened_utc")
    assert e == second and re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\+00:00", stamp)
    M.reopen([a, c], tmp_path, running=no_batch, log=lambda s: None)
    assert M.read_failures(tmp_path) == []
    now = (tmp_path / M.REOPENED_FILE).read_text()
    assert now.startswith(history) and [e["fit"] for e in M.read_failures(tmp_path, M.REOPENED_FILE)] == [b, a, c]
    assert {p.name for p in tmp_path.iterdir()} == {M.FAILURES_FILE, M.REOPENED_FILE, f"{a}.log"}  # nothing else changed


def test_reopen_refuses_an_unknown_key_and_moves_nothing(tmp_path, capsys):
    a, b = list(M.design())[:2]
    write_failures(tmp_path, failure(a))
    before = (tmp_path / M.FAILURES_FILE).read_text()
    for keys in ([b], [a, b], ["nonsense"]):
        with pytest.raises(RunRefused, match="no failure on file"):
            M.reopen(keys, tmp_path, running=no_batch)
    with pytest.raises(RunRefused, match="no failure on file"):
        M.reopen([a], tmp_path / "absent", running=no_batch)
    assert (tmp_path / M.FAILURES_FILE).read_text() == before and not (tmp_path / M.REOPENED_FILE).exists()


def test_reopen_refuses_while_a_batch_is_running(tmp_path):
    a = next(iter(M.design()))
    write_failures(tmp_path, failure(a))
    before = (tmp_path / M.FAILURES_FILE).read_text()
    with pytest.raises(RunRefused, match="another batch is running"):
        M.reopen([a], tmp_path, running=lambda: ["pid 1: batch"])
    other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        (tmp_path / M.PID_FILE).write_text(_json.dumps(dict(pid=other.pid)))
        with pytest.raises(RunRefused, match=f"process {other.pid} holds"):
            M.reopen([a], tmp_path, running=no_batch)
        assert (tmp_path / M.PID_FILE).exists()
    finally:
        other.kill()
        other.wait()
    assert (tmp_path / M.FAILURES_FILE).read_text() == before and not (tmp_path / M.REOPENED_FILE).exists()


def test_reopen_on_the_command_line(tmp_path, monkeypatch, capsys):
    a, b, c = list(M.design())[:3]
    write_failures(tmp_path, failure(a), failure(b))
    monkeypatch.setattr(M.PidFile.__init__, "__defaults__", (no_batch,))
    monkeypatch.setattr(M.reopen, "__defaults__", (M.OUT, no_batch, print))
    assert M.main(["--out", str(tmp_path), "--reopen", c]) == EXIT_REFUSED and "REFUSED" in capsys.readouterr().err
    assert M.main(["--out", str(tmp_path), "--reopen", a, b]) == 0
    assert M.read_failures(tmp_path) == []


def test_pid_file_of_a_live_process_refuses_and_a_stale_one_does_not(repo, three_fits):
    root, x = repo
    lock_planted(root)
    pid_file = root / "runs/planted_main" / M.PID_FILE
    pid_file.parent.mkdir(parents=True)
    other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        text = _json.dumps(dict(pid=other.pid))
        pid_file.write_text(text)
        with pytest.raises(RunRefused, match=f"process {other.pid} holds"):
            start(root)
        assert pid_file.read_text() == text  # the other run's file is left alone
        pid_file.write_text(_json.dumps(dict(pid=other.pid, create_time=1.0)))  # a reused number: stale
        assert M._pid_alive(pid_file) is None
    finally:
        other.kill()
        other.wait()
    pid_file.write_text(text)
    assert start(root)[0] == 0


def test_process_scan_finds_a_running_batch(repo, three_fits):
    for argv, want in ((["py", "-m", "spatial.planted_main", "--device", "cuda"], True),
                       (["py", "-m", "spatial.planted_main", "--one", "k"], True),
                       (["py", "-m", "spatial.planted_runner", "batch", "--plan", "full"], True),
                       (["py", "-m", "spatial.planted_main", "--list"], False),
                       (["py", "-m", "spatial.planted_main", "--dry-run"], False),
                       (["py", "-m", "spatial.planted_runner", "gates"], False),
                       (["vim", "planted_main.py"], False), ([], False)):
        assert M._is_batch(argv) is want, argv
    root, x = repo
    lock_planted(root)
    other = subprocess.Popen([sys.executable, "-c", "import time; print('up', flush=True); time.sleep(60)", "-m",
                              "spatial.planted_runner", "batch"], stdout=subprocess.PIPE)
    try:
        other.stdout.readline()
        assert any(f"pid {other.pid}:" in s for s in M.other_batches())
        with pytest.raises(RunRefused, match="another batch is running"):
            start(root, running=M.other_batches)
        assert not (root / "runs/planted_main" / M.PID_FILE).exists()
    finally:
        other.kill()
        other.wait()


def test_the_parent_loads_neither_torch_nor_lightgbm(tmp_path):
    code = "import sys\nfrom spatial import planted_main as M, planted_analysis\n" \
           f"assert M.main(['--list']) == 0 and M.main(['--dry-run', '--out', {str(tmp_path / 'none')!r}]) == 0\n" \
           "assert not {'torch', 'lightgbm'} & set(sys.modules)\n"
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                       env=dict(os.environ, PYTHONPATH=str(REPO / "src")))
    assert r.returncode == 0, r.stderr[-2000:]
    assert "378 fits: 0 done, 0 failed, 378 to run" in r.stdout and not (tmp_path / "none").exists()


# The two fit functions end to end on a small cell. The lock's entry points are replaced in the fresh process, as in
# tests/test_runner_real.py: the "test" table is the VALIDATION table, so no test label exists or is read.
STAND_IN = """
import json, sys, time
from pathlib import Path
from spatial import lock, planted, planted_main as M
asked = []
def check(root=None, spec=None):
    asked.append(spec)
    return "stand-in"
def table(task, root=None, spec=None):
    check(spec=spec)
    return task._unguarded_get_table("val")
lock.check_unlocked, lock.test_table = check, table
planted.cell_from_name = lambda n: planted.Cell(R=3, skew="heavy", regime="distinct", n_nodes=300, total_rows=9000)
M.start_check = lambda root: dict(git_commit="1" * 40, code_commit="2" * 40, addendum_sha256="3" * 64)
if "lgbm" not in sys.argv[2]:
    from spatial import train
    train.SETTINGS["max_epochs"] = 2
M.run_one(sys.argv[2], Path(sys.argv[1]), "cpu", running=lambda: [])
assert asked and all(s == lock.PLANTED for s in asked)
"""


@pytest.mark.parametrize("model, mode", [("share", "real"), ("share", "none"), ("rgcn", "real"),
                                         ("lgbm_snapshot_agg", "tabular")])
def test_one_fit_end_to_end_with_a_stand_in_test_table(tmp_path, model, mode):
    key = P.key("R30_heavy_distinct_g1", model, mode, 1, True)
    r = subprocess.run([sys.executable, "-c", STAND_IN, str(tmp_path), key], capture_output=True, text=True,
                       env=dict(os.environ, PYTHONPATH=str(REPO / "src")))
    assert r.returncode == 0, r.stderr[-3000:]
    assert "test_metric" not in r.stdout + r.stderr
    rec = _json.loads((tmp_path / f"{key}.json").read_text())
    for k in ("val_metric", "test_metric", "device", "torch_version", "cuda_version", "git_commit", "code_commit",
              "addendum_sha256", "cell", "gen_seed", "arm", "model_seed", "shared_map", "epochs_run", "seconds_total",
              "peak_gpu_memory_gb", "peak_rss_gb", "tree_state"):
        assert k in rec, k
    assert (rec["cell_number"], rec["gen_seed"], rec["model_seed"], rec["shared_map"]) == (4, 1, 1, True)
    assert rec["git_commit"] == "1" * 40 and rec["test_lock"] == "prereg/LOCK_planted"
    assert np.load(tmp_path / f"{key}.npz")["test_pred"].shape == (300,)
    if model == "lgbm_snapshot_agg":
        assert rec["test_metric"] == rec["val_metric"]  # same table, no sampling: the test path scores as the val path
    assert (tmp_path / f"{key}.mech.npz").exists() is (model in M.MECH_MODELS)


# ---- the analysis: synthetic records only ----------------------------------------------------------------------
def records(level=None, jitter=0.0005):
    """All 378 records. level: {(cell number, arm): NMAE}, default 0.8; small variation by seed."""
    out = {}
    rng = np.random.default_rng(0)
    for k, f in M.design().items():
        d = M.describe(f)
        lgbm = f[1] in P.LGBM_MODELS
        v = (level or {}).get((d["cell_number"], d["arm"]), 0.8) + 0.05 * d["gen_seed"] + jitter * rng.standard_normal()
        out[k] = dict(d, metric="nmae", test_metric=v, val_metric=v - 0.01, tree_state="clean", git_commit="a" * 40,
                      code_commit="b" * 40, addendum_sha256="c" * 64,
                      torch_version="2.15.0" if lgbm else "2.15.0+cu132", versions=dict(torch="2.15.0"),
                      device="cpu" if lgbm else "cuda", cuda_version=None if lgbm else "13.2",
                      gpu_name=None if lgbm else "Fake GPU", seconds_total=30.0, peak_rss_gb=1.8,
                      epochs_run=None if lgbm else 2, peak_gpu_memory_gb=None if lgbm else 2.3,
                      **({} if lgbm else dict(n_params=dict(total=1000), epochs=[dict(seconds=1.0), dict(seconds=3.0)])))
    return out


def pick(comps, b, a="share"):
    return next(c for c in comps if (c["a"], c["b"]) == (a, b))


def test_labels_and_the_sign_for_nmae():
    noisy = records({(1, "rgcn"): 0.7, (1, "share_none"): 0.95, (1, "rgat"): 0.8})
    for k, r in noisy.items():  # LightGBM + aggregates: large spread over generator seeds, mean difference near 0
        if (r["cell_number"], r["arm"]) == (1, "lgbm_snapshot_agg"):
            r["test_metric"] += (-0.1, 0.0, 0.11)[r["gen_seed"]]
    p = A.analyse(noisy)["primary"][1]
    assert [(c["a"], c["b"]) for c in p] == list(A.PRIMARY) and len(p) == 5
    assert pick(p, "share_none")["labels"] == [A.DIFF_A] and pick(p, "share_none")["main"]["mean"] > 0.14  # lower NMAE wins
    assert pick(p, "rgcn")["labels"] == [A.DIFF_B] and pick(p, "rgcn")["main"]["mean"] < -0.09
    assert A.EQUIVALENT in pick(p, "rgat")["labels"]
    assert pick(p, "lgbm_snapshot_agg")["labels"] == [A.NO_DIFFERENCE]


def test_intervals_and_units():
    rec = records()
    d = {0: (0.01, 0.03), 1: (0.04, 0.06), 2: (0.02, 0.02)}  # share_none - share, per generator and model seed
    for r in rec.values():
        if r["cell_number"] == 2 and r["arm"] in ("share", "share_none"):
            r["test_metric"] = 0.6 + (d[r["gen_seed"]][r["model_seed"]] if r["arm"] == "share_none" else 0.0)
    c = pick(A.analyse(rec)["primary"][2], "share_none")
    x = np.array([0.02, 0.05, 0.02])
    m, se = x.mean(), x.std(ddof=1) / np.sqrt(3)
    assert c["main"]["n"] == 3 and c["sensitivity"]["n"] == 6
    assert c["main"]["ci95"] == pytest.approx([m - 4.302653 * se, m + 4.302653 * se], abs=1e-6)
    assert c["main"]["ci90"] == pytest.approx([m - 2.919986 * se, m + 2.919986 * se], abs=1e-6)
    y = np.array([v for g in d.values() for v in g])
    assert c["sensitivity"]["ci95"][1] == pytest.approx(y.mean() + 2.570582 * y.std(ddof=1) / np.sqrt(6), abs=1e-6)


def test_holm_on_a_known_vector_and_per_family():
    comps = [dict(delta=0.01, main=dict(p=p, mean=1.0, ci95=[0.5, 1.5], ci90=[0.6, 1.4]))
             for p in (0.01, 0.04, 0.03, 0.005)]
    assert [c["p_holm"] for c in A.label_family(comps)] == pytest.approx([0.03, 0.06, 0.06, 0.02])
    assert [c["labels"] for c in comps] == [[A.DIFF_A], [A.NO_DIFFERENCE], [A.NO_DIFFERENCE], [A.DIFF_A]]
    res = A.analyse(records())
    for fam, size in (("primary", 5), ("aware_blind", 6)):
        for comps in res[fam].values():
            assert len(comps) == size
            assert [c["p_holm"] for c in comps] == A.holm([c["main"]["p"] for c in comps])


def test_equivalence_checks_are_unadjusted_and_make_no_other_claim():
    res = A.analyse(records({(5, "rgcn"): 0.7, (6, "gat"): 0.95}))
    assert len(res["null_cell"]) == 8 and all(c["b"] == "share_none" for c in res["null_cell"])
    assert [len(v) for v in res["map_off"].values()] == [6, 6]
    checks = res["null_cell"] + res["map_off"][6] + res["map_off"][7]
    assert all("p_holm" not in c and c["labels"] in ([A.EQUIVALENT], [A.NOT_SHOWN]) for c in checks)
    assert [c["a"] for c in res["null_cell"] if c["labels"] == [A.NOT_SHOWN]] == ["rgcn"]
    assert {c["b"] for c in res["map_off"][6] if c["labels"] == [A.NOT_SHOWN]} == {"gat"}
    assert all(c["labels"] == [A.EQUIVALENT] for c in res["map_off"][7])


def test_equivalence_margin_is_strict():
    edge = dict(delta=0.03, main=dict(ci90=[-0.03, 0.01]))
    assert not A.is_equivalent(edge)
    assert A.is_equivalent(dict(delta=0.03, main=dict(ci90=[-0.0299, 0.01])))


def test_exploratory_section_has_no_labels_and_the_contrast_sign():
    res = A.analyse(records({(3, "share"): 0.7, (3, "rgcn"): 0.72, (1, "share"): 0.7, (1, "rgcn"): 0.65}))["exploratory"]
    for comps in res["gat_sage"].values():
        assert len(comps) == 15 and all("labels" not in c and "p_holm" not in c for c in comps)
    assert [[s["cell"] for s in c["sides"]] for c in res["contrasts"]] == [[3, 1], [4, 2], [1, 2], [3, 4]]
    heavy, uniform = res["contrasts"][0]["sides"]
    assert heavy["gaps"] == pytest.approx([0.02] * 3, abs=0.003) and uniform["gaps"] == pytest.approx([-0.05] * 3, abs=0.003)
    cost = {c["arm"]: c for c in res["costs"]}
    assert cost["share"]["seconds_per_epoch"] == 2.0 and cost["lgbm_snapshot"]["peak_gpu_gb"] is None


def test_contrasts_list_each_side_and_never_pair_seeds():
    rec = records(jitter=0.0)
    gap = {3: (0.01, 0.02, 0.06), 1: (-0.03, 0.00, 0.03)}  # SHARE's lead over RGCN per generator seed
    for r in rec.values():
        if r["cell_number"] in gap and r["arm"] == "rgcn":
            r["test_metric"] += gap[r["cell_number"]][r["gen_seed"]]
    res = A.analyse(rec)
    c = res["exploratory"]["contrasts"][0]
    assert set(c) == {"name", "sides"} and all(set(s) == {"cell", "gaps", "mean"} for s in c["sides"])  # no p, no interval
    for s in c["sides"]:
        assert s["gaps"] == pytest.approx(gap[s["cell"]]) and s["mean"] == pytest.approx(np.mean(gap[s["cell"]]))
    # another order of the seeds on one side changes neither mean
    for r in rec.values():
        if r["cell_number"] == 1 and r["arm"] == "rgcn":
            r["test_metric"] += gap[1][2 - r["gen_seed"]] - gap[1][r["gen_seed"]]
    again = A.analyse(rec)["exploratory"]["contrasts"][0]["sides"]
    assert [s["mean"] for s in again] == pytest.approx([s["mean"] for s in c["sides"]])
    part = A.render(res).split("### SHARE minus RGCN by skew")[1].split("###")[0]
    assert "(exploratory)" in part and "+0.0100 | +0.0200 | +0.0600 | +0.0300 |" in part
    assert "interval |" not in part and "| p |" not in part


def toy_mech(path, R=4, share=True, seed=0):
    """A small .mech.npz in the layout and (alphabetical) order that train.save_mechanism writes."""
    rng = np.random.default_rng(seed)
    names = [n for r in sorted(map(str, range(1, R + 1))) for n in (f"rel_{r}|f2p_node_id|nodes", f"nodes|rev_f2p_node_id|rel_{r}")]
    att = np.where(np.arange(2 * R) % 2 == 0, rng.uniform(0.01, 0.1, (2, 2 * R)), 1.0)
    att[0, 0] = np.nan  # an edge type that was never sampled
    np.savez(path, relations=np.array(names), attention_mean=att, edge_count=np.ones((2, 2 * R), int),
             **(dict(basis_coef=rng.standard_normal((2, 2 * R, 3))) if share else {}))


def parse(svg):
    import xml.etree.ElementTree as ET

    root = ET.fromstring(svg)
    return root, "{http://www.w3.org/2000/svg}"


def test_mechanism_figures_on_toy_files(tmp_path):
    for i, (k, f) in enumerate(M.design().items()):
        if f[1] in M.MECH_MODELS:
            toy_mech(tmp_path / f"{k}.mech.npz", share=f[1] == "share", seed=i)
    figures, missing = A.mechanism_figures(tmp_path)
    assert missing == [] and set(figures) == {A.ATTENTION_SVG, A.BASIS_SVG}
    root, ns = parse(figures[A.ATTENTION_SVG])
    assert len(root.findall(f".//{ns}polyline")) == 7 * 2 * 2 * 2  # cells x models x layers x directions
    assert len(root.findall(f".//{ns}circle")) == 7 * 2 * (4 * 4 - 1)  # one edge type of layer 1 has no edges
    root, ns = parse(figures[A.BASIS_SVG])
    cells = [r for r in root.iter(f"{ns}rect") if r.get("class") == "coef"]
    assert len(cells) == 7 * 2 * 8 * 3
    key = P.key("R30_uniform_shared_g0", "share", "real", 0, True)
    want = np.load(tmp_path / f"{key}.mech.npz")["basis_coef"][1, 0, 2]
    assert f"cell 1, layer 2, rel 1 to node, basis 3: {want:+.3f}" in {r[0].text for r in cells}
    assert all("Exploratory" in s and "planted weight" not in s for s in figures.values())


def test_edge_types_are_ordered_by_direction_and_number():
    names = ["rel_1|f|nodes", "nodes|r|rel_1", "rel_10|f|nodes", "nodes|r|rel_10", "rel_2|f|nodes", "nodes|r|rel_2"]
    assert A.edge_type_order(names) == [(True, 1, 0), (True, 2, 4), (True, 10, 2), (False, 1, 1), (False, 2, 5), (False, 10, 3)]


def test_diverging_colours():
    assert A.diverging(0) == "#efefef" and A.diverging(-1) == "#257de0" and A.diverging(1) == "#ec4647"


def test_missing_records_are_refused_by_name_and_nothing_is_written(tmp_path, capsys):
    rec = records()
    gone = [list(rec)[5], list(rec)[200]]
    (tmp_path / "runs").mkdir()
    (tmp_path / "reports").mkdir()
    for k, r in rec.items():
        if k not in gone:
            (tmp_path / "runs" / f"{k}.json").write_text(_json.dumps(r))
    args = ["--runs", str(tmp_path / "runs"), "--reports", str(tmp_path / "reports")]
    assert A.main(args) == 4
    err = capsys.readouterr().err
    assert "2 of 378 records are missing" in err and all(k in err for k in gone)
    assert not list((tmp_path / "reports").iterdir())
    for k in gone:
        (tmp_path / "runs" / f"{k}.json").write_text(_json.dumps(rec[k]))
    assert A.main(args) == 0
    text = (tmp_path / "reports/planted_results.md").read_text()
    for s in ("b" * 40, "c" * 64, "Fake GPU", "not bit-reproducible", "Cell 7: heavy rows, distinct, shared map off"):
        assert s in text
    saved = _json.loads((tmp_path / "reports/planted_results.json").read_text())
    # no .mech.npz files: the results are written all the same, the figures are not, and the report says so
    assert "Not drawn: 84 files are missing" in text and len(saved["mechanism_missing"]) == 84
    assert not list((tmp_path / "reports").glob("*.svg"))
    for k, f in M.design().items():
        if f[1] in M.MECH_MODELS:
            toy_mech(tmp_path / "runs" / f"{k}.mech.npz", share=f[1] == "share")
    assert A.main(args) == 0
    assert {p.name for p in (tmp_path / "reports").glob("*.svg")} == {A.ATTENTION_SVG, A.BASIS_SVG}
    assert A.BASIS_SVG in (tmp_path / "reports/planted_results.md").read_text()
    assert saved["meta"]["device"] == "cuda" and len(saved["arms"]) == 63


def analysis_run(tmp_path, without=()):
    """Folders with every synthetic record except `without`, and the analysis's arguments."""
    runs, reports = tmp_path / "runs", tmp_path / "reports"
    runs.mkdir()
    reports.mkdir()
    for k, r in records().items():
        if k not in without:
            (runs / f"{k}.json").write_text(_json.dumps(r))
    return runs, reports, ["--runs", str(runs), "--reports", str(reports)]


def test_report_lists_a_reopened_failure_and_its_rerun(tmp_path):
    key = list(M.design())[7]
    runs, reports, args = analysis_run(tmp_path)
    write_failures(runs, failure(key))
    M.reopen([key], runs, running=no_batch, log=lambda s: None)
    stamp = M.read_failures(runs, M.REOPENED_FILE)[0]["reopened_utc"]
    assert A.main(args) == 0
    text = (reports / "planted_results.md").read_text()
    assert "**Run status: complete.** 378 of 378 records" in text and "WARNING" not in text
    assert f"| `{key}` | fit failed (exit 1): ValueError: a \\| b | {stamp} | yes, from a rerun |" in text
    status = _json.loads((reports / "planted_results.json").read_text())["status"]
    assert status["complete"] and status["open"] == [] and [e["fit"] for e in status["failures"]] == [key]


def test_report_is_not_complete_with_an_open_failure(tmp_path, capsys):
    keys = list(M.design())
    opened, waiting = keys[7], keys[9]
    runs, reports, args = analysis_run(tmp_path, without=(opened, waiting))
    write_failures(runs, failure(opened), failure(waiting, time=200.0))
    M.reopen([waiting], runs, running=no_batch, log=lambda s: None)
    assert A.main(args) == 4
    err = capsys.readouterr().err
    assert "2 of 378 records are missing" in err and opened in err and waiting in err
    text = (reports / "planted_results.md").read_text()
    head = text.split("## ")[0]
    assert "**Run status: INCOMPLETE.** 376 of 378 records" in head and "Run status: complete" not in text
    assert "**WARNING: 1 failed fits are open**" in head and opened in head and waiting not in head
    assert text.count(f"| `{waiting}` |") == 1 and "NMAE" not in text  # listed as reopened; no result shown
    saved = _json.loads((reports / "planted_results.json").read_text())
    assert set(saved) == {"status"} and saved["status"]["complete"] is False and saved["status"]["open"] == [opened]


def test_a_fit_that_failed_again_after_a_reopen_is_open_and_both_failures_are_listed(tmp_path):
    key = list(M.design())[7]
    runs, reports, args = analysis_run(tmp_path, without=(key,))
    write_failures(runs, failure(key))
    M.reopen([key], runs, running=no_batch, log=lambda s: None)
    write_failures(runs, failure(key, time=500.0, reason="memory stop"))
    assert A.main(args) == 4
    text = (reports / "planted_results.md").read_text()
    assert "**WARNING: 1 failed fits are open**" in text and text.count(f"| `{key}` |") == 2


def test_report_says_when_no_fit_failed():
    assert "Failed fits: none on file." in A.render(A.analyse(records()))


@pytest.mark.parametrize("change, match", [
    (dict(code_commit="d" * 40), "disagree on code_commit"), (dict(addendum_sha256="d" * 64), "disagree on addendum"),
    (dict(device="cpu"), "disagree on device"), (dict(tree_state="dirty"), "code version"),
    (dict(git_commit="unknown"), "code version"), (dict(test_metric=None), "test_metric is None"),
    (dict(test_metric=float("nan")), "test_metric is nan"), (dict(gen_seed=2), "does not describe this fit")])
def test_bad_records_are_refused(change, match):
    rec = records()
    next(iter(rec.values())).update(change)
    with pytest.raises(A.RecordsRefused, match=match):
        A.analyse(rec)


def set_torch(rec, lgbm, value, field="torch_version"):
    """One value for every LightGBM record (or every graph record)."""
    for k, f in M.design().items():
        if (f[1] in P.LGBM_MODELS) == lgbm:
            rec[k][field] = value
    return rec


def test_one_torch_version_written_two_ways_is_accepted_and_the_header_shows_both():
    rec = records()
    assert {r["torch_version"] for r in rec.values()} == {"2.15.0", "2.15.0+cu132"}
    res = A.analyse(rec)
    assert (res["meta"]["torch_version_graph"], res["meta"]["torch_version_lgbm"]) == ("2.15.0+cu132", "2.15.0")
    head = A.render(res).split("## ")[0]
    assert "Graph fits on cuda (Fake GPU, CUDA 13.2), torch_version `2.15.0+cu132`" in head
    assert "LightGBM fits on the CPU, torch_version `2.15.0`." in head


@pytest.mark.parametrize("lgbm, value, field, match", [
    (True, "2.14.0", "torch_version", r"base torch_version: \['2.14.0', '2.15.0'\]"),
    (False, "2.14.0+cu132", "torch_version", r"base torch_version: \['2.14.0', '2.15.0'\]"),
    (True, None, "torch_version", "base torch_version"),
    (True, dict(torch="2.14.0"), "versions", r"versions.torch: \['2.14.0', '2.15.0'\]"),
    (True, None, "versions", "versions.torch")])
def test_another_torch_version_is_refused(lgbm, value, field, match):
    with pytest.raises(A.RecordsRefused, match=match):
        A.analyse(set_torch(records(), lgbm, value, field))


def test_two_builds_among_the_graph_fits_are_refused():
    rec = records()
    next(r for r in rec.values() if r["device"] == "cuda")["torch_version"] = "2.15.0+cpu"
    with pytest.raises(A.RecordsRefused, match="disagree on torch_version"):
        A.analyse(rec)


def test_header_names_the_analysis_commit_only_if_it_differs(tmp_path, monkeypatch):
    runs, reports, args = analysis_run(tmp_path)
    x, y = "b" * 40, "e" * 40  # x: the records' code commit

    def line(commit, state):
        monkeypatch.setattr(A, "code_version", lambda root: dict(git_commit=commit, tree_state=state))
        assert A.main(args) == 0
        found = [s for s in (reports / "planted_results.md").read_text().split("## ")[0].splitlines()
                 if s.startswith("Analysis commit")]
        assert len(found) <= 1
        return found[0] if found else None

    assert line(x, "clean") is None
    assert line(y, "clean") == f"Analysis commit: `{y}` (the records' code commit is `{x}`)."
    assert f"Analysis commit: `{y}`, **dirty tree" in line(f"{y}-dirty", "dirty")
    assert f"Analysis commit: `{x}`, **dirty tree" in line(f"{x}-dirty", "dirty")
    assert "tree state unknown" in line("unknown", "unknown")


def _deltas(text):
    line = next(s for s in text.splitlines() if s.startswith("**Fixed margins δ"))
    return {int(c): float(v) for c, v in re.findall(r"cell (\d)[^;]*?(0\.\d{4})", line)}


def test_deltas_match_the_draft_addendum():
    assert _deltas((REPO / "docs/synth/addendum_planted_DRAFT.md").read_text()) == A.DELTA


def test_deltas_match_the_locked_addendum():
    f = REPO / "prereg/addendum_planted.md"
    if not f.exists():
        pytest.skip("prereg/addendum_planted.md does not exist yet")
    assert _deltas(f.read_text()) == A.DELTA
