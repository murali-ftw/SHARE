"""The Olist test split is refused without OLIST_LOCK, with a wrong lock and with other studies' locks, in the task
object, the graph fits and the LightGBM fits. No test outcome is read. Also the data pin."""
import hashlib
import shutil
import subprocess

import numpy as np
import pytest

from spatial import lock, olist_data as D, olist_lgbm, olist_pin
from spatial.aw_pin import DataMismatch

ORIGINAL = lock.check_unlocked
OTHERS = {"addendum.md": "LOCK", "addendum_sweep.md": "LOCK_sweep", "addendum_planted.md": "LOCK_planted",
          "addendum_aw.md": "LOCK_aw", "addendum_scg.md": "LOCK_scg"}


def _repo(root, state):
    """A throwaway repository whose prereg/ is in `state`; every other study is validly locked in all of them."""
    git = lambda *a: subprocess.run(["git", "-C", str(root), *a], check=True, capture_output=True)
    pre = root / "prereg"
    pre.mkdir(parents=True)
    digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    for add, lk in OTHERS.items():
        (pre / add).write_text(f"{add}\n")
        (pre / lk).write_text(digest(pre / add) + "\n")
    if state != "no addendum":
        (pre / "addendum_olist.md").write_text("olist\n")
    token = {"wrong hash": "0" * 64, "other study's hash": digest(pre / "addendum_planted.md")}
    if state in token:
        (pre / "LOCK_olist").write_text(token[state] + "\n")
    if state == "valid":
        (pre / "LOCK_olist").write_text(digest(pre / "addendum_olist.md") + "\n")
    git("init", "-q")
    git("add", ".")
    git("-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "x")
    return root


CLOSED = ["no addendum", "no lock", "wrong hash", "other study's hash"]


@pytest.fixture(params=CLOSED)
def closed(request, tmp_path, monkeypatch):
    """spatial.lock looks at a throwaway repository in which only the Olist lock is not valid."""
    root = _repo(tmp_path / "r", request.param)
    monkeypatch.setattr(lock, "check_unlocked", lambda _root=None, spec=lock.STAGE_A: ORIGINAL(root, spec))
    for add, lk in OTHERS.items():
        lock.check_unlocked(spec=lock.LockSpec(f"prereg/{add}", f"prereg/{lk}"))  # the other studies are open
    return root


def test_lock_spec(tmp_path):
    assert D.OLIST_LOCK == lock.LockSpec("prereg/addendum_olist.md", "prereg/LOCK_olist")
    assert ORIGINAL(_repo(tmp_path / "r", "valid"), D.OLIST_LOCK)


@pytest.mark.parametrize("name", D.OLIST_TASKS)
def test_task_refuses(closed, name):
    task = D.load_task(D.load_dataset(), name)
    for call in (lambda: task.get_table("test"), lambda: task.get_table("test", mask_input_cols=False),
                 lambda: task.evaluate(np.zeros(3)), lambda: task._unguarded_get_table("test"),
                 lambda: task._unguarded_evaluate(np.zeros(3)), lambda: lock.test_table(task, spec=D.OLIST_LOCK),
                 lambda: lock.test_table(task, spec=lock.STAGE_A), lambda: D.read_raw(with_test=True)):
        with pytest.raises(lock.TestSplitLocked, match="olist"):
            call()


def _no_data(monkeypatch):
    def read(*a, **k):
        raise AssertionError("data was read before the lock was checked")
    monkeypatch.setattr(D, "read_raw", read)
    monkeypatch.setattr(olist_pin, "check", read)


def test_graph_fit_refuses(closed, monkeypatch):
    from spatial import olist_fit
    from spatial import train as T
    _no_data(monkeypatch)
    with pytest.raises(lock.TestSplitLocked, match="olist"):
        olist_fit.fit("O2", "share", "real", 0, [10, 10, 10], with_test=True)
    monkeypatch.setattr(T, "TEST_LOCKS", (D.OLIST_LOCK,))  # spatial.train's own check, as olist_fit sets it
    with pytest.raises(lock.TestSplitLocked, match="olist"):
        T.fit("O2", "share", "real", 0, with_test=True, test_lock=D.OLIST_LOCK)
    with pytest.raises(T.TestEvaluationDisabled):
        T.fit("O2", "share", "real", 0, with_test=True, test_lock=lock.SWEEP)


@pytest.mark.parametrize("model", olist_lgbm.MODELS)
def test_lgbm_fit_refuses(closed, monkeypatch, model):
    _no_data(monkeypatch)
    with pytest.raises(lock.TestSplitLocked, match="olist"):
        olist_lgbm.fit("O1", model, 0, with_test=True)


@pytest.mark.skipif((lock.REPO / D.OLIST_LOCK.lockfile).exists(), reason="Olist lock present")
def test_this_repository_is_locked():
    assert not D.lock_open()
    with pytest.raises(lock.TestSplitLocked):
        D.load_task(D.load_dataset(), "O1").get_table("test")


def test_test_outcomes_are_not_loaded_while_locked(ctx):
    test = (ctx.raw.orders.purchase >= D.TEST_START).to_numpy()
    assert not ctx.raw.with_test and ctx.raw.orders.delivered[test].isna().all()
    assert not ctx.raw.orders.is_delivered[test].any()
    withheld = test[ctx.raw.reviews.order]
    assert (ctx.raw.reviews.score.isna() == withheld).all() and withheld.sum() == 12_775


def test_data_pin(ctx, tmp_path):
    assert olist_pin.check() == 9
    d = tmp_path / "d"
    shutil.copytree(D.data_dir(), d)
    assert olist_pin.check(d) == 9
    (d / "extra.csv").write_text("x\n")
    with pytest.raises(DataMismatch, match="not in manifest: extra.csv"):
        olist_pin.check(d)
    (d / "extra.csv").unlink()
    with open(d / "olist_orders_dataset.csv", "a") as f:
        f.write("\n")
    with pytest.raises(DataMismatch, match="sha256 differs: olist_orders_dataset.csv"):
        olist_pin.check(d)
    (d / "olist_orders_dataset.csv").unlink()
    with pytest.raises(DataMismatch, match="missing olist_orders_dataset.csv"):
        olist_pin.check(d)
    with pytest.raises(DataMismatch, match="manifest missing"):
        olist_pin.check(d, tmp_path / "none")
