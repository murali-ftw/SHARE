"""Test-split lock (Phase 6). There is no flag, argument or environment variable that bypasses it.

Test labels can be read, and test metrics computed, only through `test_table` and
`evaluate_test` below, and only when all of these hold:
  1. prereg/addendum.md exists, is tracked by git, and has no uncommitted changes;
  2. prereg/LOCK exists and its first token is the sha256 of prereg/addendum.md.

Each experiment has its own lock (`LockSpec`): Stage A uses prereg/addendum.md and prereg/LOCK
(the default everywhere, unchanged); the basis-count sweep uses prereg/addendum_sweep.md and
prereg/LOCK_sweep (`SWEEP`); the planted-graph control uses prereg/addendum_planted.md and
prereg/LOCK_planted (`PLANTED`); synth2 uses prereg/addendum_synth2.md and prereg/LOCK_synth2 (`SYNTH2`). A lock
opens the test split only for code that names that lock: Stage A's LOCK does not open the sweep's test reads. A task
with a `required_lock` (synth2) is refused under every other lock, even a valid one.

`guard_task` also closes RelBench's own paths to the test split on a task object:
`task.get_table("test")` and `task.evaluate(pred)` with no target table (which RelBench
resolves to the test table) both go through the same check.
"""
from __future__ import annotations

import hashlib
import subprocess
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


class TestSplitLocked(PermissionError):
    pass


@dataclass(frozen=True)
class LockSpec:
    addendum: str   # path relative to the repository root
    lockfile: str


STAGE_A = LockSpec("prereg/addendum.md", "prereg/LOCK")
SWEEP = LockSpec("prereg/addendum_sweep.md", "prereg/LOCK_sweep")
PLANTED = LockSpec("prereg/addendum_planted.md", "prereg/LOCK_planted")  # planted-graph positive control
SYNTH2 = LockSpec("prereg/addendum_synth2.md", "prereg/LOCK_synth2")  # docs/synth2/spec.md


def _git(root: Path, *args) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True)


def check_unlocked(root: Path = REPO, spec: LockSpec = STAGE_A) -> str:
    """Return the addendum's sha256 if the lock conditions hold for `spec`; raise TestSplitLocked otherwise."""
    root = Path(root)
    add, lock = root / spec.addendum, root / spec.lockfile
    if not add.is_file():
        raise TestSplitLocked(f"test split locked: {spec.addendum} does not exist")
    if not lock.is_file():
        raise TestSplitLocked(f"test split locked: {spec.lockfile} does not exist")
    digest = hashlib.sha256(add.read_bytes()).hexdigest()
    words = lock.read_text().split()
    if not words or words[0].lower() != digest:
        raise TestSplitLocked(f"test split locked: {spec.lockfile} does not hold sha256({Path(spec.addendum).name}) = {digest}")
    if _git(root, "ls-files", "--error-unmatch", spec.addendum).returncode != 0:
        raise TestSplitLocked(f"test split locked: {spec.addendum} is not committed to git")
    if _git(root, "diff", "--quiet", "HEAD", "--", spec.addendum).returncode != 0:
        raise TestSplitLocked(f"test split locked: {spec.addendum} has uncommitted changes")
    return digest


def test_table(task, root: Path = REPO, spec: LockSpec = STAGE_A):
    required = getattr(task, "required_lock", None)
    if required is not None and spec != required:
        raise TestSplitLocked(f"test split locked: {task.name} opens only with {required.lockfile}, not {spec.lockfile}")
    check_unlocked(root, spec)
    return task._unguarded_get_table("test", mask_input_cols=False) if hasattr(task, "_unguarded_get_table") \
        else task.get_table("test", mask_input_cols=False)


def evaluate_test(task, pred, root: Path = REPO, spec: LockSpec = STAGE_A) -> dict:
    table = test_table(task, root, spec)
    return task._unguarded_evaluate(pred, target_table=table) if hasattr(task, "_unguarded_evaluate") \
        else task.evaluate(pred, target_table=table)


def guard_task(task, root: Path = REPO, spec: LockSpec = STAGE_A):
    """Make the task object's own test paths go through the lock `spec` (Stage A's by default)."""
    if hasattr(task, "_unguarded_get_table"):
        return task
    get_table, evaluate = task.get_table, task.evaluate
    task._unguarded_get_table, task._unguarded_evaluate = get_table, evaluate

    def guarded_get_table(split, *a, **kw):
        if split == "test":
            check_unlocked(root, spec)
        return get_table(split, *a, **kw)

    def guarded_evaluate(pred, target_table=None, metrics=None):
        if target_table is None:
            check_unlocked(root, spec)
            target_table = get_table("test", mask_input_cols=False)
        return evaluate(pred, target_table=target_table, metrics=metrics)

    task.get_table, task.evaluate = guarded_get_table, guarded_evaluate
    return task
