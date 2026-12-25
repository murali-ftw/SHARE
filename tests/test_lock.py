"""Phase 6: the test lock refuses test labels and test metrics unless the addendum is
committed and its sha256 is in prereg/LOCK."""
import hashlib
import subprocess

import numpy as np
import pandas as pd
import pytest

from spatial import lock
from spatial.data import evaluate_split, seed_arrays


class FakeTask:
    """Mimics RelBench's EntityTask.evaluate default (target_table=None -> TEST table)."""
    target_col = "y"

    def __init__(self):
        self.reads = []

    def get_table(self, split, mask_input_cols=None):
        self.reads.append(split)
        class T: pass
        t = T(); t.df = pd.DataFrame({"y": [0.0, 1.0]}); return t

    def evaluate(self, pred, target_table=None, metrics=None):
        if target_table is None:
            target_table = self.get_table("test", mask_input_cols=False)
        return {"mae": float(np.abs(target_table.df["y"].to_numpy() - pred).mean())}


def git(root, *a):
    subprocess.run(["git", "-C", str(root), *a], check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path):
    git(tmp_path, "init", "-q")
    git(tmp_path, "config", "user.email", "t@t"); git(tmp_path, "config", "user.name", "t")
    (tmp_path / "prereg").mkdir()
    return tmp_path


def test_locked_without_files(repo):
    with pytest.raises(lock.TestSplitLocked, match="addendum.md does not exist"):
        lock.check_unlocked(repo)
    t = lock.guard_task(FakeTask(), repo)
    with pytest.raises(lock.TestSplitLocked):
        t.get_table("test")
    with pytest.raises(lock.TestSplitLocked):
        t.evaluate(np.zeros(2))  # RelBench's default target is the test table
    with pytest.raises(lock.TestSplitLocked):
        lock.evaluate_test(t, np.zeros(2), repo)
    assert "test" not in t.reads
    t.get_table("val")  # other splits stay open
    assert t.evaluate(np.zeros(2), target_table=t.get_table("val"))["mae"] == 0.5


def test_locked_until_every_condition_holds(repo):
    add = repo / "prereg" / "addendum.md"
    add.write_text("addendum v1\n")
    with pytest.raises(lock.TestSplitLocked, match="LOCK does not exist"):
        lock.check_unlocked(repo)
    (repo / "prereg" / "LOCK").write_text("0" * 64 + "\n")
    with pytest.raises(lock.TestSplitLocked, match="does not hold sha256"):
        lock.check_unlocked(repo)
    digest = hashlib.sha256(add.read_bytes()).hexdigest()
    (repo / "prereg" / "LOCK").write_text(digest + "\n")
    with pytest.raises(lock.TestSplitLocked, match="not committed"):
        lock.check_unlocked(repo)
    git(repo, "add", "prereg/addendum.md"); git(repo, "commit", "-qm", "addendum")
    assert lock.check_unlocked(repo) == digest
    t = lock.guard_task(FakeTask(), repo)
    assert lock.evaluate_test(t, np.zeros(2), repo)["mae"] == 0.5
    # editing the addendum after locking closes the lock again (hash and git checks)
    add.write_text("addendum v2\n")
    with pytest.raises(lock.TestSplitLocked):
        lock.check_unlocked(repo)


def test_this_repository_is_locked():
    """Stage A's lock was written in commit da09ef4. From then on this repository must hold a valid lock:
    prereg/LOCK exists, its first token is sha256(prereg/addendum.md), and the addendum is committed
    unchanged. This test fails if the lock file is missing or its hash does not match. (Before da09ef4 it
    asserted the opposite, that the test split was blocked; it began failing when the lock was written.)"""
    lock.check_unlocked()


def test_project_helpers_refuse_test_split():
    with pytest.raises(PermissionError):
        seed_arrays(None, None, "test")
    with pytest.raises(PermissionError):
        evaluate_split(None, None, "test")
