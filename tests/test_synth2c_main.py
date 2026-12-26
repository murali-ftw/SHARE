"""The locked runner of synth2c, its size rule and the lock of T3's fresh seeds: toy data and throwaway repositories only. No
test label is generated or read."""
import hashlib
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from spatial import lock, synth2
from spatial import synth2b_main as MB
from spatial import synth2b_runner as B
from spatial import synth2c_main as M
from spatial.planted_main import FAILURES_FILE, PID_FILE, read_failures
from spatial.runner import EXIT_MEMORY_STOP, EXIT_REFUSED, RunRefused
from test_planted_runner import commit_all, failure, git, no_batch

REPO = Path(__file__).resolve().parents[1]
ENV = dict(os.environ, PYTHONPATH=str(REPO / "src"))
ARMS = ("share", "share_shuffled_cohort", "rgat", "rgat_matched", "share_large")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ---- the lock of the fresh seeds -------------------------------------------------------------------------------
def test_t3_seeds_from_10_need_the_synth2c_lock_and_nothing_else_moved():
    need = lambda c, g: synth2.required_lock(synth2.Cell(c, g))
    assert all(need("T3", g) == M.LOCK for g in range(10, 20)) and M.LOCK == lock.LockSpec("prereg/addendum_synth2c.md", "prereg/LOCK_synth2c")
    assert all(need("T3", g) == MB.LOCK for g in range(10))
    for c in synth2.CELLS:
        if c != "T3":
            assert {need(c, g) for g in range(20)} == {MB.LOCK if c in synth2.SYNTH2B_CELLS else lock.SYNTH2}, c


@pytest.mark.parametrize("g, own, other", [(10, M.LOCK, MB.LOCK), (19, M.LOCK, MB.LOCK), (0, MB.LOCK, M.LOCK), (9, MB.LOCK, M.LOCK)])
def test_the_other_lock_is_refused_even_when_valid(monkeypatch, g, own, other):
    """Every lock counts as valid here, and the test table is a stand-in: only the task's own lock may reach it."""
    checked = []
    monkeypatch.setattr(lock, "check_unlocked", lambda root=None, spec=None: checked.append(spec) or "stand-in")
    _, task = synth2.make(synth2.Cell("T3", g, R=3, n_nodes=50, total_rows=600))
    task._unguarded_get_table = lambda *a, **k: "stand-in table"
    with pytest.raises(lock.TestSplitLocked, match=f"opens only with {own.lockfile}, not {other.lockfile}"):
        lock.test_table(task, spec=other)
    assert checked == [] and lock.test_table(task, spec=own) == "stand-in table" and checked == [own]


def test_the_tasks_own_test_paths_ask_for_the_synth2c_lock(monkeypatch):
    def closed(root=None, spec=None):
        raise lock.TestSplitLocked(spec.lockfile)

    monkeypatch.setattr(lock, "check_unlocked", closed)
    _, task = synth2.make(synth2.Cell("T3", 10, R=3, n_nodes=50, total_rows=600))
    for path in (lambda: task.get_table("test"), lambda: task.evaluate(np.zeros(50))):
        with pytest.raises(lock.TestSplitLocked, match="LOCK_synth2c"):
            path()


# ---- design and hidden sizes -----------------------------------------------------------------------------------
def test_the_design_is_100_fits_on_the_fresh_seeds():
    fits = list(M.design().values())
    assert len(fits) == len(set(fits)) == len(M.design()) == 100
    assert Counter(f[0] for f in fits) == {f"T3_g{g}": 10 for g in range(10, 20)}
    assert Counter(f[1] for f in fits) == {a: 20 for a in ARMS} and tuple(M.ARMS) == ARMS and Counter(f[2] for f in fits) == {0: 50, 1: 50}
    gens = [int(f[0].split("_g")[1]) for f in fits]
    assert gens == sorted(gens) and not set(gens) & set(B.FULL_GEN_SEEDS)
    assert M.ARMS == {"share": ("share", "real"), "share_shuffled_cohort": ("share", "shuffled_cohort"), "rgat": ("rgat", "real"),
                      "rgat_matched": ("rgat", "real"), "share_large": ("share", "real")}
    assert M.DELTA == 0.0269 and M.TYPICAL_HOURS == 1.0 and M.P.CHECKPOINT_FACTOR == 2
    for bad in (("T3_g9", "share", 0), ("T3_g20", "share", 0), ("T3p_g10", "share", 0), ("T3_g10", "rgcn", 0)):
        with pytest.raises(ValueError, match="not in the synth2c design"):
            M.describe(bad)


def test_the_rule_takes_the_closest_count_and_the_smaller_size_if_two_are_equally_close():
    assert M.closest({16: 10, 17: 20, 18: 30}, 21) == 17 and M.closest({16: 10, 17: 20, 18: 30}, 1000) == 18
    assert M.closest({18: 30, 17: 20, 16: 10}, 25) == 17 and M.closest({17: 20, 16: 10}, 15) == 16
    table = {63: dict(share=90, rgat=99), 64: dict(share=100, rgat=140), 65: dict(share=139, rgat=101), 66: dict(share=141, rgat=150)}
    assert M.hidden_sizes(table) == dict(share=64, share_shuffled_cohort=64, rgat=64, rgat_matched=63, share_large=65)


def test_the_sizes_command_prints_the_table_the_rule_uses(capsys):
    import torch

    table = M.size_table()
    assert list(table) == list(range(16, 129))
    old = json.loads((REPO / "reports/synth2b_results.json").read_text())["exploratory"]["costs"] \
        if (REPO / "reports/synth2b_results.json").exists() else []
    full_size = {c["arm"]: c["parameters"] for c in old if c["arm"] in ("share", "rgat")} or dict(share=[94369], rgat=[124833])
    assert {k: [n] for k, n in table[64].items()} == full_size == dict(share=[94369], rgat=[124833])  # the real fits' counts
    torch.manual_seed(3)
    before = torch.get_rng_state()
    assert M.main(["sizes"]) == 0 and torch.equal(before, torch.get_rng_state())
    text = capsys.readouterr().out
    rows = [[int(x.replace(",", "")) for x in s.strip("| ").split(" | ")] for s in text.splitlines() if s.startswith("| ") and s[2].isdigit()]
    assert rows == [[h, c["share"], c["rgat"]] for h, c in table.items()]
    sizes = M.hidden_sizes(table)
    for arm, i, target in (("rgat_matched", 2, 94369), ("share_large", 1, 124833)):  # recomputed from what was printed
        gap = min(abs(r[i] - target) for r in rows)
        assert sizes[arm] == min(r[0] for r in rows if abs(r[i] - target) == gap)
        assert f"{arm}: hidden {sizes[arm]}, " in text
    assert {sizes[a] for a in ARMS[:3]} == {64}


# ---- start conditions ------------------------------------------------------------------------------------------
@pytest.fixture
def repo(tmp_path):
    """Code commit X; every other study's lock is valid; the synth2c addendum names X; no LOCK_synth2c yet."""
    root = tmp_path / "repo"
    (root / "src").mkdir(parents=True)
    (root / "prereg").mkdir()
    git(root, "init", "-q")
    git(root, "config", "user.email", "t@t")
    git(root, "config", "user.name", "t")
    (root / ".gitignore").write_text("runs/\n")
    (root / "src/code.py").write_text("x = 1\n")
    x = commit_all(root, "code")
    for name in ("", "_planted", "_synth2", "_synth2b", "_synth2c"):
        p = root / f"prereg/addendum{name}.md"
        p.write_text(f"# addendum{name}\n\n- Code commit X is on the next line:\n\nCode commit: {x}\n")
        if name != "_synth2c":
            (root / f"prereg/LOCK{name}").write_text(f"{sha(p)}  prereg/addendum{name}.md\n")
    commit_all(root, "addenda")
    return root, x


def put_lock(root, text=None):
    (root / "prereg/LOCK_synth2c").write_text(text or f"{sha(root / 'prereg/addendum_synth2c.md')}  prereg/addendum_synth2c.md\n")
    return commit_all(root, "lock")


def start(root, spawn=None, **kw):
    out, lines, ran = root / "runs/synth2c_main", [], []

    def write(key, out, device):
        (out / f"{key}.json").write_text(json.dumps(dict(M.describe(M.design()[key]), device=device, layer_impl=M.LAYER_IMPL, **M.start_check(root))))
        return 0

    def spawned(key, out, device):
        ran.append(key)
        return (spawn or write)(key, out, device)

    return M.run_all(**{**dict(device="cuda", out=out, root=root, log=lines.append, running=no_batch), **kw}, spawn=spawned), lines, ran


def test_only_the_synth2c_lock_starts_the_run(repo):
    root, x = repo
    assert lock.check_unlocked(root, MB.LOCK) and lock.check_unlocked(root, lock.SYNTH2)
    with pytest.raises(lock.TestSplitLocked, match="LOCK_synth2c does not exist"):
        start(root)
    assert not (root / "runs").exists()
    head = put_lock(root)
    assert M.start_check(root) == dict(git_commit=head, code_commit=x, addendum_sha256=sha(root / "prereg/addendum_synth2c.md"))


@pytest.mark.parametrize("text", ["0" * 64 + "  prereg/addendum_synth2c.md\n", "hash", "right hash, no path", "right hash, other path"])
def test_a_wrong_lock_file_is_refused(repo, text):
    root, _ = repo
    digest = sha(root / "prereg/addendum_synth2c.md")
    put_lock(root, {"right hash, no path": digest, "right hash, other path": f"{digest}  prereg/addendum_synth2b.md"}.get(text, text))
    with pytest.raises(lock.TestSplitLocked):
        start(root)


def test_an_addendum_changed_after_the_lock_is_refused(repo):
    root, _ = repo
    put_lock(root)
    with open(root / "prereg/addendum_synth2c.md", "a") as fh:
        fh.write("one more line\n")
    commit_all(root, "edit")
    with pytest.raises(lock.TestSplitLocked, match="does not hold sha256"):
        start(root)


@pytest.mark.parametrize("edit, found", [(lambda t, x: t + f"Code commit: {x}\n", 2), (lambda t, x: t + "Code commit: [SET]\n", 2),
                                         (lambda t, x: t.replace(f"Code commit: {x}", f"  Code commit: {x}"), 0),
                                         (lambda t, x: t.replace(x, "[SET]"), 1)])
def test_the_code_commit_line_must_occur_exactly_once(repo, edit, found):
    root, x = repo
    p = root / "prereg/addendum_synth2c.md"
    p.write_text(edit(p.read_text(), x))
    put_lock(root)
    with pytest.raises(RunRefused, match=rf"exactly one line .*found {found} "):
        start(root)


def test_a_code_commit_that_is_not_an_ancestor_is_refused(repo):
    root, x = repo
    main = git(root, "rev-parse", "--abbrev-ref", "HEAD")
    git(root, "checkout", "-q", "-b", "side", x)
    (root / "src/code.py").write_text("x = 3\n")
    side = commit_all(root, "side")
    git(root, "checkout", "-q", main)
    p = root / "prereg/addendum_synth2c.md"
    p.write_text(p.read_text().replace(x, side))
    put_lock(root)
    with pytest.raises(RunRefused, match="not an ancestor"):
        start(root)


def test_dirty_trees_and_code_changes_after_the_pin_are_refused(repo):
    root, _ = repo
    put_lock(root)
    (root / "report.md").write_text("untracked\n")
    with pytest.raises(RunRefused, match="not clean"):
        start(root)
    (root / "report.md").unlink()
    (root / "src/code.py").write_text("x = 2\n")
    with pytest.raises(RunRefused, match="dirty"):
        start(root)
    commit_all(root, "code change after the pin")
    with pytest.raises(RunRefused, match="outside prereg"):
        start(root)


# ---- the loop --------------------------------------------------------------------------------------------------
@pytest.fixture
def three_fits(monkeypatch):
    full = M.design()
    some = {k: full[k] for k in list(full)[:3]}
    monkeypatch.setattr(M, "design", lambda: some)
    return list(some)


def test_runs_resumes_logs_a_failure_and_reopens(repo, three_fits):
    root, _ = repo
    put_lock(root)
    out = root / "runs/synth2c_main"
    a, b, c = three_fits

    def b_fails(key, out, device):
        if key == b:
            return 1
        (out / f"{key}.json").write_text(json.dumps(dict(device=device, layer_impl=M.LAYER_IMPL, **M.start_check(root))))
        return 0

    rc, lines, ran = start(root, b_fails)
    assert rc == M.EXIT_FAILURES and ran == [a, b, c] and [e["fit"] for e in read_failures(out)] == [b]
    rc, lines, ran = start(root)
    assert rc == M.EXIT_FAILURES and ran == [] and any("NOT RERUN" in s and b in s for s in lines)
    M.PM.reopen([b], out, running=no_batch, log=lines.append)
    rc, lines, ran = start(root)
    assert rc == 0 and ran == [b] and lines[-1] == "ALL_DONE" and not (out / PID_FILE).exists()
    rec = json.loads((out / f"{a}.json").read_text())
    for change, match in ((dict(addendum_sha256="0" * 64), "addendum_sha256"), (dict(code_commit="0" * 40), "code_commit"),
                          (dict(device="cpu"), "made on cpu"), (dict(layer_impl=None), "layer_impl None")):
        (out / f"{a}.json").write_text(json.dumps(dict(rec, **change)))
        with pytest.raises(RunRefused, match=match):
            start(root)


def test_stops_and_the_pause_rule(repo, three_fits, monkeypatch):
    root, _ = repo
    put_lock(root)
    assert start(root, lambda *a: EXIT_REFUSED)[0] == EXIT_REFUSED and not read_failures(root / "runs/synth2c_main")
    clock, t0 = root / "runs/synth2c_main/clock.json", 1e9
    clock.write_text(json.dumps(dict(started=t0, continued_past_checkpoint=[])))
    rc, lines, ran = start(root, now=lambda: t0 + 2.01 * 3600)  # counted from the first start
    assert rc == M.EXIT_CHECKPOINT and not ran and "2.0 h (2 x typical)" in lines[-1]
    monkeypatch.setattr(M, "free_disk_gb", lambda p: 1.0)
    assert start(root, now=lambda: t0 + 1.99 * 3600)[0] == M.EXIT_DISK
    monkeypatch.setattr(M, "free_disk_gb", lambda p: 1e3)
    rc, _, ran = start(root, lambda *a: EXIT_MEMORY_STOP, past_checkpoint=True)
    assert rc == EXIT_MEMORY_STOP and len(ran) == 1


def test_process_scan_and_command_line(tmp_path, monkeypatch, capsys):
    for argv, want in ((["py", "-m", "spatial.synth2c_main", "--device", "cuda"], True), (["py", "-m", "spatial.synth2c_main", "sizes"], False),
                       (["py", "-m", "spatial.synth2c_main", "--dry-run"], False), (["py", "-m", "spatial.synth2c_main", "--list"], False),
                       (["py", "-m", "spatial.synth2b_main", "--device", "cuda"], True), (["py", "-m", "spatial.synth2_main", "--device", "cuda"], True),
                       (["vim", "synth2c_main.py"], False), ([], False)):
        assert M._is_batch(argv) is want, argv
    monkeypatch.setattr(M, "other_batches", no_batch)
    a, b = list(M.design())[:2]
    (tmp_path / FAILURES_FILE).write_text(json.dumps(failure(a)) + "\n")
    assert M.main(["--out", str(tmp_path), "--reopen", b]) == EXIT_REFUSED and "REFUSED" in capsys.readouterr().err
    assert M.main(["--out", str(tmp_path), "--reopen", a]) == 0 and read_failures(tmp_path) == []
    with pytest.raises(SystemExit):  # no silent CPU run
        M.main([])


def test_the_parent_loads_neither_torch_nor_lightgbm(tmp_path):
    code = "import sys\nfrom spatial import synth2c_main as M, synth2c_analysis\n" \
           f"assert M.main(['--list']) == 0 and M.main(['--dry-run', '--out', {str(tmp_path / 'none')!r}]) == 0\n" \
           "assert not {'torch', 'lightgbm'} & set(sys.modules)\n"
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=ENV)
    assert r.returncode == 0, r.stderr[-2000:]
    assert "100 fits: 0 done, 0 failed, 100 to run" in r.stdout and not (tmp_path / "none").exists()


# Every arm end to end on a small graph in a fresh process. The lock's entry points are replaced: the "test" table is the
# VALIDATION table, so no test label exists or is read.
STAND_IN = """
import sys
from pathlib import Path
from spatial import lock, synth2, synth2b_layers as E, synth2c_main as M, train
asked, built = [], []
def check(root=None, spec=None):
    asked.append(spec)
    return "stand-in"
def table(task, root=None, spec=None):
    assert task.required_lock == M.LOCK
    check(spec=spec)
    return task._unguarded_get_table("val")
sizes = M.size_table()
lock.check_unlocked, lock.test_table, M.size_table = check, table, lambda: sizes
synth2.cell_from_name = lambda n: synth2.Cell("T3", int(n.split("_g")[1]), R=3, n_nodes=300, total_rows=9000)
train.SETTINGS["max_epochs"] = 2
n_params = train.n_params
train.n_params = lambda m, *a: (built.extend(m.layers) if not a else None, n_params(m, *a))[1]
M.start_check = lambda root: dict(git_commit="1" * 40, code_commit="2" * 40, addendum_sha256="3" * 64)
M.run_one(sys.argv[2], Path(sys.argv[1]), "cpu", running=lambda: [])
assert asked and all(s == M.LOCK for s in asked)
assert train.TEST_LOCKS == train.PLANTED_TEST_LOCKS == (M.LOCK,) and train.build is not E.build
_, arm, _ = M.design()[sys.argv[2]]
assert len(built) == 2 and {type(x) for x in built} == {E.EDGEWISE[M.ARMS[arm][0]]}, built
assert {x.dim for x in built} == {M.hidden_sizes(sizes)[arm]}
"""


@pytest.mark.parametrize("arm", ARMS)
def test_one_fit_end_to_end_with_a_stand_in_test_table(tmp_path, arm):
    key = f"T3_g11__{arm}__s1"
    r = subprocess.run([sys.executable, "-c", STAND_IN, str(tmp_path), key], capture_output=True, text=True, env=ENV)
    assert r.returncode == 0, r.stderr[-3000:]
    assert "test_metric" not in r.stdout + r.stderr
    rec = json.loads((tmp_path / f"{key}.json").read_text())
    assert {k: rec[k] for k in M.describe(M.design()[key])} == M.describe(("T3_g11", arm, 1)) and rec["seed"] == 1
    assert rec["test_lock"] == "prereg/LOCK_synth2c" and rec["layer_impl"] == M.LAYER_IMPL and rec["data"]["gen_seed"] == 11
    want = dict(hidden=M.hidden_sizes(M.size_table())[arm], n_layers=2, n_bases=10, lr=1e-3, weight_decay=1e-4, clip=1.0, patience=4,
                batch_size=512, fanouts=[10, 10], shared_relation_feature_map=True)
    assert {k: rec["settings"][k] for k in want} == want
    assert np.load(tmp_path / f"{key}.npz")["test_pred"].shape == (300,)
