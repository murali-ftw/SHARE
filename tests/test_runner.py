"""Phase 8 runner: design, start conditions (lock, clean tree, pinned code commit), resumability,
records stamped with HEAD, and no torch/LightGBM in the parent process. Uses throwaway git repos."""
import hashlib
import json
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

from spatial import lock, runner
from spatial.runner import Fit, RunRefused


def git(root, *a):
    return subprocess.run(["git", "-C", str(root), *a], check=True, capture_output=True, text=True).stdout.strip()


def commit_all(root, msg):
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", msg)
    return git(root, "rev-parse", "HEAD")


def lock_addendum(root, code_commit, extra=""):
    add = root / "prereg" / "addendum.md"
    add.write_text(f"# addendum\n\nCode commit: {code_commit}\n{extra}")
    commit_all(root, "addendum")
    (root / "prereg" / "LOCK").write_text(hashlib.sha256(add.read_bytes()).hexdigest() + "  prereg/addendum.md\n")
    return commit_all(root, "lock")


@pytest.fixture
def repo(tmp_path):
    git(tmp_path, "init", "-q")
    git(tmp_path, "config", "user.email", "t@t")
    git(tmp_path, "config", "user.name", "t")
    (tmp_path / ".gitignore").write_text("runs/\n")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "code.py").write_text("x = 1\n")
    (tmp_path / "prereg").mkdir()
    (tmp_path / "prereg" / "addendum_DRAFT.md").write_text("draft\n")
    x = commit_all(tmp_path, "code")
    return tmp_path, x


def test_design_counts():
    fits = runner.design()
    assert len(fits) == len({f.key for f in fits})
    graph = [f for f in fits if not f.is_lgbm]
    lgbm = [f for f in fits if f.is_lgbm]
    assert len(graph) == 150 and len(lgbm) == 40
    c = Counter((f.task, f.model, f.mode) for f in fits)
    for t in runner.TASKS:
        for arm in runner.GRAPH_ARMS + runner.LGBM_ARMS:
            assert c[(t, *arm)] == 10
        assert c[(t, "share", "shuffled_global")] == 5
    assert {f.seed for f in fits if f.mode == "shuffled_global"} == {0, 1, 2, 3, 4}
    assert {f.seed for f in lgbm} == set(range(10))
    assert all(Fit.from_key(f.key) == f for f in fits)


def test_refuses_without_lock(repo):
    root, x = repo
    with pytest.raises(lock.TestSplitLocked):
        runner.preflight(root)
    with pytest.raises(lock.TestSplitLocked):
        runner.run_one(Fit("study-outcome", "share", "real", 0), root / "runs", root,
                       fitters=dict(graph=lambda *a: pytest.fail("fit ran without the lock")))


def test_passes_when_only_prereg_changed(repo):
    root, x = repo
    head = lock_addendum(root, x)
    pre = runner.preflight(root)
    assert pre["git_commit"] == head != x and pre["code_commit"] == x
    assert pre["addendum_sha256"] == hashlib.sha256((root / "prereg" / "addendum.md").read_bytes()).hexdigest()


def test_refuses_dirty_tree(repo):
    root, x = repo
    lock_addendum(root, x)
    (root / "src" / "code.py").write_text("x = 2\n")  # tracked change
    with pytest.raises(RunRefused, match="not clean"):
        runner.preflight(root)
    git(root, "checkout", "--", "src/code.py")
    (root / "notes.txt").write_text("untracked\n")  # untracked file
    with pytest.raises(RunRefused, match="not clean"):
        runner.preflight(root)
    (root / "notes.txt").unlink()
    (root / "runs").mkdir()
    (root / "runs" / "x.json").write_text("{}")  # ignored path: allowed
    runner.preflight(root)


def test_refuses_code_change_after_pin(repo):
    root, x = repo
    lock_addendum(root, x)
    (root / "src" / "code.py").write_text("x = 3\n")
    commit_all(root, "code change after the pin")
    with pytest.raises(RunRefused, match="outside prereg"):
        runner.preflight(root)


def test_refuses_bad_code_commit_line(repo):
    root, x = repo
    add = root / "prereg" / "addendum.md"
    add.write_text("# addendum without the line\n")
    commit_all(root, "addendum")
    (root / "prereg" / "LOCK").write_text(hashlib.sha256(add.read_bytes()).hexdigest())
    commit_all(root, "lock")
    with pytest.raises(RunRefused, match="exactly one line"):
        runner.preflight(root)


def test_refuses_pin_not_ancestor(repo):
    root, x = repo
    git(root, "checkout", "-q", "-b", "side")
    (root / "src" / "other.py").write_text("y = 1\n")
    side = commit_all(root, "side branch")
    git(root, "checkout", "-q", "-")
    lock_addendum(root, side)
    with pytest.raises(RunRefused, match="not an ancestor"):
        runner.preflight(root)


def test_run_one_stamps_head_and_writes_atomically(repo):
    root, x = repo
    head = lock_addendum(root, x)
    fit = Fit("study-adverse", "share", "real", 3)
    rec = runner.run_one(fit, root / "runs", root,
                         fitters=dict(graph=lambda f, p: dict(task=f.task, git_commit="stale", settings={"a": 1}),
                                      lgbm=lambda f, p: pytest.fail("wrong fitter")))
    saved = json.loads((root / "runs" / f"{fit.key}.json").read_text())
    assert saved["git_commit"] == rec["git_commit"] == head
    assert saved["code_commit"] == x and saved["fit_key"] == fit.key and len(saved["config_hash"]) == 16
    assert not list((root / "runs").glob(".*.tmp"))


def test_run_all_resumes_and_stops_on_failure(repo):
    root, x = repo
    lock_addendum(root, x)
    out = root / "runs"
    out.mkdir()
    fits = [Fit("study-outcome", "share", "real", s) for s in range(4)]
    (out / f"{fits[0].key}.json").write_text("{}")  # already done: must be skipped
    calls = []

    class R:
        def __init__(self, rc, err=""):
            self.returncode, self.stderr = rc, err

    def spawn(f, o):
        calls.append(f.key)
        if f.seed == 2:
            return R(1, "Traceback: boom")
        (o / f"{f.key}.json").write_text("{}")
        return R(0)

    assert runner.run_all(out, root, fits, spawn=spawn, log=lambda s: None) == 1
    assert calls == [fits[1].key, fits[2].key]  # skipped 0, stopped at 2, never reached 3
    fail = json.loads((out / "failures.jsonl").read_text().splitlines()[-1])
    assert fail["fit"] == fits[2].key and "boom" in fail["stderr_tail"]
    calls.clear()

    def spawn_ok(f, o):
        calls.append(f.key)
        (o / f"{f.key}.json").write_text("{}")
        return R(0)

    assert runner.run_all(out, root, fits, spawn=spawn_ok, log=lambda s: None) == 0
    assert calls == [fits[2].key, fits[3].key]  # resumed: the failed fit is retried, done fits skipped


def test_run_all_refuses_before_spawning(repo):
    root, x = repo
    assert_called = []
    with pytest.raises(lock.TestSplitLocked):
        runner.run_all(root / "runs", root, [Fit("study-outcome", "share", "real", 0)],
                       spawn=lambda f, o: assert_called.append(f), log=lambda s: None)
    assert not assert_called


def test_parent_imports_neither_torch_nor_lightgbm():
    src = Path(runner.__file__).resolve().parents[1]
    code = ("import sys; sys.path.insert(0, %r); import spatial.runner as r; r.design(); "
            "assert 'torch' not in sys.modules and 'lightgbm' not in sys.modules") % str(src)
    subprocess.run([sys.executable, "-c", code], check=True)


def test_cli_refuses_without_lock(tmp_path):
    """The CLI from a copy of src/ with no prereg/ (so whatever the real one holds): it must refuse, not run."""
    shutil.copytree(runner.REPO / "src", tmp_path / "src", ignore=shutil.ignore_patterns("__pycache__"))
    r = subprocess.run([sys.executable, "-m", "spatial.runner", "--out", "/nonexistent/never"],
                       capture_output=True, text=True, cwd=tmp_path,
                       env={"PYTHONPATH": str(tmp_path / "src"), "PATH": "/usr/bin:/bin"})
    assert r.returncode == runner.EXIT_REFUSED and "REFUSED" in r.stderr
