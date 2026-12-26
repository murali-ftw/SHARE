"""The locked runner, the timing plan and the analysis of synth2b (T3, T3p): toy data, throwaway repositories and made-up
records only. No test label is generated or read."""
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from spatial import lock, synth2
from spatial import synth2_analysis as A2
from spatial import synth2_runner as P
from spatial import synth2b_analysis as A
from spatial import synth2b_main as M
from spatial import synth2b_runner as B
from spatial.planted_main import FAILURES_FILE, PID_FILE, REOPENED_FILE, read_failures
from spatial.runner import EXIT_MEMORY_STOP, EXIT_REFUSED, RunRefused
from test_planted_runner import commit_all, failure, git, no_batch, parse, toy_mech

REPO = Path(__file__).resolve().parents[1]
ENV = dict(os.environ, PYTHONPATH=str(REPO / "src"))
GRAPH = ("share", "rgcn", "rgat", "gat", "sage")
PIN = dict(code_commit="b" * 40, addendum_sha256="c" * 64)


# ---- design ----------------------------------------------------------------------------------------------------
def test_the_design_is_400_fits_on_the_two_kept_cells():
    fits = list(M.design().values())
    assert len(fits) == len(set(fits)) == 400 and all(f[4] is True for f in fits)
    assert Counter(f[0] for f in fits) == {f"{c}_g{g}": 20 for c in ("T3", "T3p") for g in range(10)}
    assert Counter(f[1:3] for f in fits) == {arm: 40 for arm in P.FULL_ARMS} and len(P.FULL_ARMS) == 10
    seeds = [int(f[0].split("_g")[1]) for f in fits]
    assert seeds == sorted(seeds)  # one generator seed after the other
    assert not {f[0].split("_g")[0] for f in fits} & {*B.DROPPED_AT_GATE, *B.DROPPED_BEFORE_GATE, *P.DROPPED_AT_GATE, *P.DROPPED_BEFORE_GATE}
    for c in ("T1", "T2", "V1", "C1", "C2"):
        with pytest.raises(ValueError, match="not a cell of the synth2b main design"):
            M.describe((f"{c}_g0", "share", "real", 0, True))
    assert set(B.DROPPED_AT_GATE) == {"T1", "T2"} and set(B.DROPPED_BEFORE_GATE) == {"V1"}


def test_delta_is_the_gate_tables_for_exactly_the_two_cells():
    assert B.FULL_CELLS == ("T3", "T3p") and B.DELTA == {"T3": 0.0269, "T3p": 0.0261}
    for c, none, row in (("T3", 0.8878, 0.6188), ("T3p", 0.8934, 0.6327)):
        assert round(0.10 * (none - row), 4) == B.DELTA[c]
    for x in B.DROPPED_AT_GATE.values():
        assert (x["none"] - x["real"]) / (x["none"] - x["row_oracle"]) == pytest.approx(x["G5"], abs=6e-4) and x["G5"] < 0.5


def test_constants_match_the_modules_that_import_torch():
    from spatial import synth2b_layers as E

    assert M.LAYER_IMPL == E.LAYER_IMPL and M.LAYER_IMPL.startswith("edgewise")
    assert all(synth2.required_lock(synth2.Cell(c)) == M.LOCK for c in B.FULL_CELLS) and M.LOCK != lock.SYNTH2


# ---- start conditions ------------------------------------------------------------------------------------------
@pytest.fixture
def repo(tmp_path):
    """Code commit X; every other study's lock is valid; the synth2b addendum names X; no LOCK_synth2b yet."""
    root = tmp_path / "repo"
    (root / "src").mkdir(parents=True)
    (root / "prereg").mkdir()
    git(root, "init", "-q")
    git(root, "config", "user.email", "t@t")
    git(root, "config", "user.name", "t")
    (root / ".gitignore").write_text("runs/\n")
    (root / "src/code.py").write_text("x = 1\n")
    x = commit_all(root, "code")
    for add, lck in (("addendum", "LOCK"), ("addendum_planted", "LOCK_planted"), ("addendum_synth2", "LOCK_synth2"), ("addendum_synth2b", None)):
        (root / f"prereg/{add}.md").write_text(f"# {add}\n\n- Code commit X is on the next line:\n\nCode commit: {x}\n")
        if lck:
            (root / "prereg" / lck).write_text(sha(root / f"prereg/{add}.md"))
    commit_all(root, "addenda")
    return root, x


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def lock_synth2b(root, text=None):
    (root / "prereg/LOCK_synth2b").write_text(text or f"{sha(root / 'prereg/addendum_synth2b.md')}  prereg/addendum_synth2b.md\n")
    return commit_all(root, "lock")


@pytest.fixture
def three_fits(monkeypatch):
    full = M.design()
    some = {k: full[k] for k in list(full)[:3]}
    monkeypatch.setattr(M, "design", lambda: some)
    return list(some)


def start(root, spawn=None, **kw):
    out, lines, ran = root / "runs/synth2b_main", [], []

    def write(key, out, device):
        (out / f"{key}.json").write_text(json.dumps(dict(M.describe(M.design()[key]), device=device, layer_impl=M.LAYER_IMPL, **M.start_check(root))))
        return 0

    def spawned(key, out, device):
        ran.append(key)
        return (spawn or write)(key, out, device)

    return M.run_all(**{**dict(device="cuda", out=out, root=root, log=lines.append, running=no_batch), **kw}, spawn=spawned), lines, ran


def test_only_the_synth2b_lock_starts_the_run(repo):
    root, x = repo
    assert lock.check_unlocked(root, lock.SYNTH2)
    with pytest.raises(lock.TestSplitLocked, match="LOCK_synth2b does not exist"):
        start(root)
    assert not (root / "runs").exists()
    head = lock_synth2b(root)
    assert M.start_check(root) == dict(git_commit=head, code_commit=x, addendum_sha256=sha(root / "prereg/addendum_synth2b.md"))


@pytest.mark.parametrize("text", ["0" * 64 + "  prereg/addendum_synth2b.md\n", "hash", "right hash, no path", "right hash, other path"])
def test_a_wrong_lock_file_is_refused(repo, text):
    root, _ = repo
    digest = sha(root / "prereg/addendum_synth2b.md")
    lock_synth2b(root, {"right hash, no path": digest, "right hash, other path": f"{digest}  prereg/addendum_synth2.md"}.get(text, text))
    with pytest.raises(lock.TestSplitLocked):
        start(root)


def test_an_addendum_changed_after_the_lock_is_refused(repo):
    root, _ = repo
    lock_synth2b(root)
    with open(root / "prereg/addendum_synth2b.md", "a") as fh:
        fh.write("one more line\n")
    commit_all(root, "edit")
    with pytest.raises(lock.TestSplitLocked, match="does not hold sha256"):
        start(root)


@pytest.mark.parametrize("edit, found", [(lambda t, x: t + f"Code commit: {x}\n", 2), (lambda t, x: t + "Code commit: [SET]\n", 2),
                                         (lambda t, x: t.replace(f"Code commit: {x}", f"  Code commit: {x}"), 0),
                                         (lambda t, x: t.replace(x, "[SET]"), 1)])
def test_the_code_commit_line_must_occur_exactly_once(repo, edit, found):
    root, x = repo
    p = root / "prereg/addendum_synth2b.md"
    p.write_text(edit(p.read_text(), x))
    lock_synth2b(root)
    with pytest.raises(RunRefused, match=rf"exactly one line .*found {found} "):
        start(root)


def test_a_code_commit_that_is_not_an_ancestor_is_refused(repo):
    root, x = repo
    main = git(root, "rev-parse", "--abbrev-ref", "HEAD")
    git(root, "checkout", "-q", "-b", "side", x)
    (root / "src/code.py").write_text("x = 3\n")
    side = commit_all(root, "side")
    git(root, "checkout", "-q", main)
    p = root / "prereg/addendum_synth2b.md"
    p.write_text(p.read_text().replace(x, side))
    lock_synth2b(root)
    with pytest.raises(RunRefused, match="not an ancestor"):
        start(root)


def test_dirty_trees_and_code_changes_after_the_pin_are_refused(repo):
    root, _ = repo
    lock_synth2b(root)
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


@pytest.mark.parametrize("bad", [{}, {"T3": 0.03}, {"T3": 0.03, "T3p": 0.0}, {"T3": 0.03, "T3p": 0.03, "T1": 0.03}])
def test_no_start_without_exactly_the_two_deltas(repo, monkeypatch, bad):
    lock_synth2b(repo[0])
    monkeypatch.setattr(B, "DELTA", bad)
    with pytest.raises(RunRefused, match="DELTA"):
        start(repo[0])


# ---- the loop --------------------------------------------------------------------------------------------------
def test_runs_resumes_logs_a_failure_and_reopens(repo, three_fits):
    root, _ = repo
    lock_synth2b(root)
    out = root / "runs/synth2b_main"
    a, b, c = three_fits

    def b_fails(key, out, device):
        (out / f"{key}.log").write_text("ValueError: toy")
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
    assert [e["fit"] for e in read_failures(out, REOPENED_FILE)] == [b]
    rec = json.loads((out / f"{a}.json").read_text())
    for change, match in ((dict(addendum_sha256="0" * 64), "addendum_sha256"), (dict(code_commit="0" * 40), "code_commit"),
                          (dict(device="cpu"), "made on cpu"), (dict(layer_impl=None), "layer_impl None")):
        (out / f"{a}.json").write_text(json.dumps(dict(rec, **change)))
        with pytest.raises(RunRefused, match=match):
            start(root)


def test_stops_and_the_pause_rule(repo, three_fits, monkeypatch):
    root, _ = repo
    lock_synth2b(root)
    assert start(root, lambda *a: EXIT_REFUSED)[0] == EXIT_REFUSED and not read_failures(root / "runs/synth2b_main")
    clock, t0 = root / "runs/synth2b_main/clock.json", 1e9
    clock.write_text(json.dumps(dict(started=t0, continued_past_checkpoint=[])))
    monkeypatch.setattr(M, "TYPICAL_HOURS", 1.5)  # pauses at 3 h, counted from the first start
    rc, lines, ran = start(root, now=lambda: t0 + 3.01 * 3600)
    assert rc == M.EXIT_CHECKPOINT and not ran and "3.0 h (2 x typical)" in lines[-1]
    monkeypatch.setattr(M, "free_disk_gb", lambda p: 1.0)
    assert start(root, now=lambda: t0 + 2.99 * 3600)[0] == M.EXIT_DISK
    monkeypatch.setattr(M, "free_disk_gb", lambda p: 1e3)
    rc, _, ran = start(root, lambda *a: EXIT_MEMORY_STOP, past_checkpoint=True)
    assert rc == EXIT_MEMORY_STOP and len(ran) == 1


def test_process_scan_knows_every_batch():
    for argv, want in ((["py", "-m", "spatial.synth2b_main", "--device", "cuda"], True),
                       (["py", "-m", "spatial.synth2b_main", "--plan", "timing", "--device", "cuda"], True),
                       (["py", "-m", "spatial.synth2b_runner", "batch", "--plan", "gates_vt"], True),
                       (["py", "-m", "spatial.synth2b_probe"], True), (["py", "-m", "spatial.synth2_main", "--device", "cuda"], True),
                       (["py", "-m", "spatial.planted_main", "--device", "cuda"], True), (["py", "-m", "spatial.synth2b_main", "--list"], False),
                       (["py", "-m", "spatial.synth2b_main", "--dry-run"], False), (["py", "-m", "spatial.synth2b_runner", "gates"], False),
                       (["vim", "synth2b_main.py"], False), ([], False)):
        assert M._is_batch(argv) is want, argv


def test_the_command_line(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(M, "other_batches", no_batch)
    a, b = list(M.design())[:2]
    (tmp_path / FAILURES_FILE).write_text(json.dumps(failure(a)) + "\n")
    assert M.main(["--out", str(tmp_path), "--reopen", b]) == EXIT_REFUSED and "REFUSED" in capsys.readouterr().err
    assert M.main(["--out", str(tmp_path), "--reopen", a]) == 0 and read_failures(tmp_path) == []
    for argv in ([], ["--plan", "timing"]):  # no silent CPU run
        with pytest.raises(SystemExit):
            M.main(argv)


def test_the_parent_loads_neither_torch_nor_lightgbm(tmp_path):
    code = "import sys\nfrom spatial import synth2b_main as M, synth2b_analysis\n" \
           f"assert M.main(['--list']) == 0 and M.main(['--dry-run', '--out', {str(tmp_path / 'none')!r}]) == 0\n" \
           "assert M.main(['--plan', 'timing', '--list']) == 0\nassert not {'torch', 'lightgbm'} & set(sys.modules)\n"
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=ENV)
    assert r.returncode == 0, r.stderr[-2000:]
    assert "400 fits: 0 done, 0 failed, 400 to run" in r.stdout and not (tmp_path / "none").exists()


# Fits end to end on a small cell in a fresh process. The lock's entry points are replaced: the "test" table is the
# VALIDATION table, so no test label exists or is read.
TOY = """
import sys
from pathlib import Path
from spatial import lock, synth2, synth2b_main as M
asked = []
def check(root=None, spec=None):
    asked.append(spec)
    return "stand-in"
def table(task, root=None, spec=None):
    check(spec=spec)
    return task._unguarded_get_table("val")
lock.check_unlocked, lock.test_table = check, table
synth2.cell_from_name = lambda n: synth2.Cell(n.split("_")[0], 0, R=3, n_nodes=300, total_rows=9000)
built = []
if "lgbm" not in sys.argv[2]:
    from spatial import synth2b_layers as E, train
    train.SETTINGS["max_epochs"] = 2
    n_params = train.n_params
    train.n_params = lambda m, *a: (built.extend(type(x) for x in m.layers) if not a else None, n_params(m, *a))[1]
"""
STAND_IN = TOY + """
M.start_check = lambda root: dict(git_commit="1" * 40, code_commit="2" * 40, addendum_sha256="3" * 64)
M.run_one(sys.argv[2], Path(sys.argv[1]), "cpu", running=lambda: [])
assert asked and all(s == M.LOCK for s in asked)
if built:
    assert train.TEST_LOCKS == train.PLANTED_TEST_LOCKS == (M.LOCK,) and train.build is not E.build
    kind = sys.argv[2].split("__")[1]
    assert len(built) == 2 and set(built) == {E.EDGEWISE[kind] if kind in E.EDGEWISE else E.l2.LAYERS[kind]}, built
"""


def child(code, *args):
    return subprocess.run([sys.executable, "-c", code, *map(str, args)], capture_output=True, text=True, env=ENV)


@pytest.mark.parametrize("cell, model, mode", [("T3", m, "real") for m in GRAPH] + [("T3p", "share", "shuffled_cohort"), ("T3p", "share", "none"),
                                               ("T3p", "lgbm_snapshot_agg", "tabular"), ("T3", P.RICH, "tabular")])
def test_one_fit_end_to_end_with_a_stand_in_test_table(tmp_path, cell, model, mode):
    key = P.key(f"{cell}_g1", model, mode, 1, True)
    r = child(STAND_IN, tmp_path, key)
    assert r.returncode == 0, r.stderr[-3000:]
    assert "test_metric" not in r.stdout + r.stderr
    rec = json.loads((tmp_path / f"{key}.json").read_text())
    assert (rec["cell_id"], rec["gen_seed"], rec["model_seed"], rec["arm"]) == (cell, 1, 1, M.ARM[(model, mode)])
    assert rec["test_lock"] == "prereg/LOCK_synth2b" and rec["layer_impl"] == (None if mode == "tabular" else M.LAYER_IMPL)
    assert np.load(tmp_path / f"{key}.npz")["test_pred"].shape == (300,)
    assert (tmp_path / f"{key}.mech.npz").exists() is (model in M.MECH_MODELS)
    if mode != "tabular":
        want = dict(hidden=64, n_layers=2, n_bases=10, lr=1e-3, weight_decay=1e-4, clip=1.0, patience=4, batch_size=512, fanouts=[10, 10])
        assert {k: rec["settings"][k] for k in want} == want


# ---- the timing plan -------------------------------------------------------------------------------------------
def test_the_timing_plan():
    fits = M.timing_plan()
    assert len(fits) == 9 and {f[1] for f in fits.values() if f[0] == "T3_g0"} == {*GRAPH, "lgbm_snapshot_agg", P.RICH}
    assert {f[:2] for f in fits.values() if f[0] != "T3_g0"} == {("T3p_g0", "lgbm_snapshot_agg"), ("T3p_g0", P.RICH)}
    assert all(f[2] in ("real", "tabular") for f in fits.values()) and M.TIMING_EPOCHS == 3


@pytest.mark.parametrize("model", ["share", "rgat", "gat", P.RICH])
def test_a_timing_fit_saves_seconds_and_no_metric(tmp_path, model):
    """No lock entry point is used, and no validation metric or loss is in the record, the output or a file."""
    key = next(k for k, f in M.timing_plan().items() if f[1] == model)
    r = child(TOY + """
from spatial import data
if built is not None and "lgbm" not in sys.argv[2]:
    def no_metric(*a, **k):
        raise AssertionError("a metric was computed")
    data.evaluate_split = train.evaluate_split = no_metric
rec = M.time_one(sys.argv[2], Path(sys.argv[1]), "cpu")
assert not asked
if built:
    kind = sys.argv[2].split("__")[1]
    assert set(built) == {E.EDGEWISE.get(kind, E.l2.LAYERS[kind])} and train.evaluate_split is no_metric
""", tmp_path, key)
    assert r.returncode == 0, r.stderr[-3000:]
    assert r.stdout == "" and not re.search(r"val|loss|nmae", r.stderr, re.I), r.stderr
    assert [p.name for p in tmp_path.iterdir()] == [f"{key}.json"]
    rec = json.loads((tmp_path / f"{key}.json").read_text())
    assert not [k for k in rec if re.search(r"val_|metric|loss|test|pred|best|epochs$", k)] and rec["seconds_total"] > 0 and rec["timing_only"]
    if model != P.RICH:
        assert len(rec["seconds_per_epoch"]) == len(rec["seconds_per_eval"]) == 3 and rec["layer_impl"] == M.LAYER_IMPL
        assert rec["n_params"]["total"] > 0


def timing_records():
    return {k: dict(device=P.fit_device(f, "cuda"), seconds_total=20.0, seconds_load_and_build=1.0, seconds_per_epoch=[9.0, 2.0, 2.0],
                    seconds_per_eval=[5.0, 0.5, 0.5], peak_gpu_memory_gb=None, n_params=None, n_features=None) for k, f in M.timing_plan().items()}


def test_the_timing_batch_and_the_projection(tmp_path):
    recs, ran, lines, gates = timing_records(), [], [], tmp_path / "gates"

    def spawn(k, out, device):
        ran.append((k, device))
        (out / f"{k}.json").write_text(json.dumps(recs[k]))
        return 0

    kw = dict(out=tmp_path / "t", spawn=spawn, log=lines.append, running=no_batch)
    assert M.run_timing("cuda", **kw) == 0 and [k for k, _ in ran] == list(recs) and Counter(d for _, d in ran) == {"cuda": 5, "cpu": 4}
    assert M.run_timing("cuda", **kw) == 0 and len(ran) == 9 and lines[-1] == "TIMING_DONE"
    assert M.run_timing("cpu", **kw) == P.EXIT_DEVICE
    assert M.run_timing("cuda", **dict(kw, out=tmp_path / "u", spawn=lambda *a: 1)) == 1
    p = M.project(recs, {P.key(*f): dict(wall_seconds=45.0) for f in B.gate_fits()})
    s = {(r["cell"], r["arm"]): r["seconds"] for r in p["rows"]}
    assert len(s) == 20 and s[("T3", "share")] == s[("T3p", "lgbm_snapshot")] == 50 and s[("T3", "lgbm_snapshot_rich")] == 25
    assert s[("T3", "rgcn")] == pytest.approx(5 + 1 + 10.6 * 2.5 + 0.5) and s[("T3p", "rgat")] == pytest.approx(5 + 1 + 16.4 * 2.5 + 1.0)
    assert p["hours"] == pytest.approx(20 * sum(s.values()) / 3600) and p["hours_at_the_cap"] > p["hours"]
    lines.clear()
    M.timing_report(tmp_path / "t", gates, log=lines.append)
    assert "no projection" in lines[-1]
    gates.mkdir()
    for f in B.gate_fits():
        (gates / f"{P.key(*f)}.json").write_text(json.dumps(dict(wall_seconds=45.0)))
    M.timing_report(tmp_path / "t", gates, log=lines.append)
    assert lines[-1].startswith("\nPROJECTION: ") and "pause at" in lines[-1]


# ---- the analysis: made-up records -----------------------------------------------------------------------------
def records(level=None, jitter=0.0005):
    """level: {(cell, arm): NMAE}. By default SHARE beats its controls and equals everything else."""
    out, rng = {}, np.random.default_rng(0)
    level = {**{(c, a): 0.95 for c in B.FULL_CELLS for a in ("share_shuffled", "share_none")}, **(level or {})}
    for k, f in M.design().items():
        d, lgbm = M.describe(f), f[1] in P.LGBM_MODELS
        v = level.get((d["cell_id"], d["arm"]), 0.8) + 0.01 * d["gen_seed"] + jitter * rng.standard_normal()
        out[k] = dict(d, **PIN, metric="nmae", test_metric=v, val_metric=v - 0.01, tree_state="clean", git_commit="a" * 40,
                      versions=dict(torch="2.15.0"), torch_version="2.15.0" if lgbm else "2.15.0+cu132", device="cpu" if lgbm else "cuda",
                      layer_impl=None if lgbm else M.LAYER_IMPL, cuda_version=None if lgbm else "13.2",
                      gpu_name=None if lgbm else "Fake GPU", seconds_total=30.0, peak_rss_gb=1.8, epochs_run=None if lgbm else 2,
                      peak_gpu_memory_gb=None if lgbm else 2.3,
                      **({} if lgbm else dict(n_params=dict(total=124833 if f[1] == "rgat" else 94369), epochs=[dict(seconds=1.0), dict(seconds=3.0)])))
    return out


def analyse(rec, **kw):
    return A.analyse(rec, PIN, **kw)


def test_ten_seeds_and_the_two_t_quantiles():
    rec, gap = records(jitter=0.0), np.random.default_rng(1).normal(0.02, 0.01, (10, 2))
    for r in rec.values():
        if (r["cell_id"], r["arm"]) == ("T3", "rgat"):
            r["test_metric"] += gap[r["gen_seed"], r["model_seed"]]
    c = A.pick(analyse(rec)["primary"]["T3"], "share", "rgat")
    x = gap.mean(axis=1)
    se = x.std(ddof=1) / np.sqrt(10)
    assert (c["main"]["n"], c["sensitivity"]["n"], c["delta"]) == (10, 20, 0.0269) and c["main"]["mean"] == pytest.approx(x.mean())
    assert c["main"]["ci95"] == pytest.approx([x.mean() - 2.262157 * se, x.mean() + 2.262157 * se], abs=1e-7)
    assert c["main"]["ci90"] == pytest.approx([x.mean() - 1.833113 * se, x.mean() + 1.833113 * se], abs=1e-7)


def test_families_holm_and_the_second_column():
    res = analyse(records(jitter=0.01))
    assert A.PRIMARY == A2.PRIMARY and ("share", "rgat") in A.PRIMARY and ("share", P.RICH) in A.PRIMARY
    for fam, pairs in (("primary", A.PRIMARY), ("aware_blind", A.AWARE_BLIND)):
        assert list(res[fam]) == ["T3", "T3p"] and len(pairs) == 6
        for comps in res[fam].values():
            assert [(c["a"], c["b"]) for c in comps] == list(pairs)
            assert [c["p_holm"] for c in comps] == A2.holm([c["main"]["p"] for c in comps])
        for same in zip(*res[fam].values()):
            assert [c["p_holm_cells"] for c in same] == A2.holm([c["main"]["p"] for c in same])
    plain = analyse(records(jitter=0.01))["primary"]["T3"]  # labels follow the in-cell column alone
    for c in plain:
        lo, hi = c["main"]["ci95"]
        assert any(s.startswith("difference") for s in c["labels"]) is bool(c["p_holm"] < 0.05 and (lo > 0 or hi < 0))


def named(res, cell):
    text = A.render(res).split("## Named contrast")[1].split("\n## ")[0]
    return text, text.split(f"- **{cell}:")[1].split("\n- **")[0]


@pytest.mark.parametrize("rgat, spread, label, words, use", [
    (0.90, 0, "difference, SHARE better", "RGAT has more parameters here; the result does not separate", True),
    (0.81, 0, "equivalent within delta", "not larger than δ", False),  # significant, inside delta
    (0.80, 0, "equivalent within delta", "SHARE does not beat RGAT", False),
    (0.70, 0, "difference, RGAT better", "SHARE does not beat RGAT", False),
    (0.80, 0.1, "no detectable difference", "SHARE does not beat RGAT", False)])
def test_every_outcome_against_rgat(rgat, spread, label, words, use):
    rec = records({("T3", "rgat"): rgat})
    for r in rec.values():
        if (r["cell_id"], r["arm"]) == ("T3", "rgat"):
            r["test_metric"] += spread * (-1) ** r["gen_seed"]
    res = analyse(rec)
    whole, part = named(res, "T3")
    assert f"SHARE vs RGAT: **{label}**" in part and words in part and res["uses_over_rgat"] == (["T3"] if use else [])
    assert ("no measurable advantage" in whole) is not use and ("capability, not general superiority" in part.replace("\n", " ")) is use
    assert "SHARE vs RGCN" in part and "rich aggregates" in part and "SHARE 94,369, RGAT 124,833" in whole
    assert not re.search(r"\b(tie|ties|tied)\b", A.render(res), re.I)


def test_no_claim_where_the_controls_fail():
    res = analyse(records({("T3", "rgat"): 0.9, ("T3", "share_shuffled"): 0.81}))  # a difference, but below delta
    assert res["controls_hold"] == {"T3": False, "T3p": True} and res["uses_over_rgat"] == []
    _, part = named(res, "T3")
    assert "no further claim" in part and "beat RGAT" not in part and "detects the planted signal" not in part
    assert "detects the planted signal in T3p" in named(res, "T3p")[1]


@pytest.mark.parametrize("change, match", [
    (dict(code_commit="d" * 40), "code_commit is d+, the lock has b+"), (dict(addendum_sha256="d" * 64), "addendum_sha256 is"),
    (dict(device="cpu"), "disagree on device"), (dict(layer_impl=None), "layer_impl is None"), (dict(layer_impl="dense"), "layer_impl is dense"),
    (dict(tree_state="dirty"), "code version"), (dict(test_metric=None), "test_metric is None"), (dict(gen_seed=2), "does not describe this fit"),
    (dict(torch_version="2.14.0"), "base torch_version")])
def test_bad_records_are_refused(change, match):
    rec = records()
    next(iter(rec.values())).update(change)
    with pytest.raises(A.RecordsRefused, match=match):
        analyse(rec)


def test_records_of_another_commit_are_refused_even_if_they_agree(monkeypatch):
    rec = records()
    for r in rec.values():
        r["code_commit"] = "d" * 40
    with pytest.raises(A.RecordsRefused, match="the lock has"):
        analyse(rec)
    monkeypatch.setattr(B, "DELTA", {"T3": 0.0269})
    with pytest.raises(A.RecordsRefused, match="DELTA"):
        analyse(records())


def test_the_reference_table(tmp_path):
    before = sha(REPO / "reports/synth2_results.json")
    ref = A.reference()
    d = json.loads((REPO / "reports/synth2_results.json").read_text())
    want = {(a["cell"], a["arm"]): a["mean"] for a in d["arms"]}
    assert ref["cells"]["C1"]["share"]["mean"] == want[("C1", "share")] and ref["cells"]["C1"]["rgat"]["mean"] == want[("C1", "rgat")]
    text = A.render(analyse(records(), ref=ref)).split("## Reference")[1].split("\n## ")[0]
    rows = [s for s in text.splitlines() if re.match(r"\| (C1|R0|T3|T3p) ", s)]
    assert [s.split()[1] for s in rows] == ["C1", "T3", "R0", "T3p"] and "| 0.7050 (0.0127) | 0.7052 (0.0121) | +0.0002 " in rows[0]
    assert "no trend was tested" in text and sha(REPO / "reports/synth2_results.json") == before
    missing = A.reference(tmp_path)
    assert "could not be read" in missing["why"]
    text = A.render(analyse(records(), ref=missing)).split("## Reference")[1].split("\n## ")[0]
    assert "The synth2 rows are empty:** synth2_results.json could not be read" in text and "| dense |  |  |  |  |  |" in text
    (tmp_path / "reports").mkdir(), (tmp_path / "prereg").mkdir()
    (tmp_path / "reports/synth2_results.json").write_text(json.dumps(d))
    (tmp_path / "prereg/LOCK_synth2").write_text("0" * 64)
    assert "not a complete result under" in A.reference(tmp_path)["why"]


def test_the_report_states_the_design_and_the_dropped_cells(monkeypatch):
    text = A.render(analyse(records()))
    for s in ("2 cells × 10 arms × 10 generator seeds × 2 model seeds = 400 fits", "Holm over the 6 of a cell", "with 9 df",
              "t = 2.262 for 95%, 1.833 for 90%", "20 paired fits (19 df)", "p (Holm, in cell) | p (Holm, across cells)", "post-hoc extension",
              "| T1 | 100 | G5 and G6 | 0.482 |", "| T2 | 300 | G5 | 0.227 |", "G2 0.0325", "therefore untested", "edgewise (spatial.synth2b_layers)",
              "(δ = 0.0269)", "(δ = 0.0261)"):
        assert s in text, s
    monkeypatch.setattr(B, "FULL_GEN_SEEDS", tuple(range(5)))  # the fallback design
    text = A.render(analyse(records()))
    assert "5 generator seeds × 2 model seeds = 200 fits" in text and "with 4 df (t = 2.776" in text


def test_main_needs_the_lock_and_writes_the_report(repo, tmp_path, monkeypatch, capsys):
    root, x = repo
    runs, reports = tmp_path / "runs", tmp_path / "reports"
    runs.mkdir(), reports.mkdir()
    args = ["--runs", str(runs), "--reports", str(reports)]
    with monkeypatch.context() as m:
        m.setattr(A, "load_records", lambda *a: pytest.fail("a record was read without a lock"))
        assert A.main(args, root) == 4 and "LOCK_synth2b does not exist" in capsys.readouterr().err
    lock_synth2b(root)
    pin = M.pinned(root)
    assert pin["code_commit"] == x
    rec, gone = {k: dict(r, **pin) for k, r in records().items()}, list(M.design())[7]
    for i, (k, r) in enumerate(rec.items()):
        if k != gone:
            (runs / f"{k}.json").write_text(json.dumps(r))
        if r["arm"] in ("share", "rgat"):
            toy_mech(runs / f"{k}.mech.npz", share=r["arm"] == "share", seed=i)
    assert A.main(args, root) == 4 and not list(reports.iterdir()) and gone in capsys.readouterr().err
    (runs / FAILURES_FILE).write_text(json.dumps(failure(gone)) + "\n")
    assert A.main(args, root) == 4
    text = (reports / "synth2b_results.md").read_text()
    assert "INCOMPLETE" in text and "399 of 400" in text and "NMAE" not in text
    M.PM.reopen([gone], runs, running=no_batch, log=lambda s: None)
    (runs / f"{gone}.json").write_text(json.dumps(rec[gone]))
    assert A.main(args, root) == 0
    text = (reports / "synth2b_results.md").read_text()
    assert "**Run status: complete.** 400 of 400" in text and f"| `{gone}` |" in text and "The synth2 rows are empty" in text
    assert {p.name for p in reports.iterdir()} == {"synth2b_results.md", "synth2b_results.json", A.ATTENTION_SVG, A.BASIS_SVG}
    tree, ns = parse((reports / A.ATTENTION_SVG).read_text())
    assert len(tree.findall(f".//{ns}polyline")) == 2 * 2 * 2 * 2  # cells x models x layers x directions
    parse((reports / A.BASIS_SVG).read_text())
