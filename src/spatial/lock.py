"""Test-split lock (Phase 6). There is no flag, argument or environment variable that bypasses it.

Test labels can be read, and test metrics computed, only through `test_table` and
`evaluate_test` below, and only when all of these hold:
  1. prereg/addendum.md exists, is tracked by git, and has no uncommitted changes;
  2. prereg/LOCK exists and its first token is the sha256 of prereg/addendum.md.

`guard_task` also closes RelBench's own paths to the test split on a task object:
`task.get_table("test")` and `task.evaluate(pred)` with no target table (which RelBench
resolves to the test table) both go through the same check.
"""
from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


class TestSplitLocked(PermissionError):
    pass


def _git(root: Path, *args) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True)


def check_unlocked(root: Path = REPO) -> str:
    """Return the addendum's sha256 if the lock conditions hold; raise TestSplitLocked otherwise."""
    root = Path(root)
    add, lock = root / "prereg" / "addendum.md", root / "prereg" / "LOCK"
    if not add.is_file():
        raise TestSplitLocked("test split locked: prereg/addendum.md does not exist")
    if not lock.is_file():
        raise TestSplitLocked("test split locked: prereg/LOCK does not exist")
    digest = hashlib.sha256(add.read_bytes()).hexdigest()
    words = lock.read_text().split()
    if not words or words[0].lower() != digest:
        raise TestSplitLocked(f"test split locked: prereg/LOCK does not hold sha256(addendum.md) = {digest}")
    if _git(root, "ls-files", "--error-unmatch", "prereg/addendum.md").returncode != 0:
        raise TestSplitLocked("test split locked: prereg/addendum.md is not committed to git")
    if _git(root, "diff", "--quiet", "HEAD", "--", "prereg/addendum.md").returncode != 0:
        raise TestSplitLocked("test split locked: prereg/addendum.md has uncommitted changes")
    return digest


def test_table(task, root: Path = REPO):
    check_unlocked(root)
    return task._unguarded_get_table("test", mask_input_cols=False) if hasattr(task, "_unguarded_get_table") \
        else task.get_table("test", mask_input_cols=False)


def evaluate_test(task, pred, root: Path = REPO) -> dict:
    table = test_table(task, root)
    return task._unguarded_evaluate(pred, target_table=table) if hasattr(task, "_unguarded_evaluate") \
        else task.evaluate(pred, target_table=table)


def guard_task(task, root: Path = REPO):
    """Make the task object's own test paths go through the lock."""
    if hasattr(task, "_unguarded_get_table"):
        return task
    get_table, evaluate = task.get_table, task.evaluate
    task._unguarded_get_table, task._unguarded_evaluate = get_table, evaluate

    def guarded_get_table(split, *a, **kw):
        if split == "test":
            check_unlocked(root)
        return get_table(split, *a, **kw)

    def guarded_evaluate(pred, target_table=None, metrics=None):
        if target_table is None:
            check_unlocked(root)
            target_table = get_table("test", mask_input_cols=False)
        return evaluate(pred, target_table=target_table, metrics=metrics)

    task.get_table, task.evaluate = guarded_get_table, guarded_evaluate
    return task
