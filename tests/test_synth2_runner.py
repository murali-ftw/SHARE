"""Synth2 runner, gates, locked runner and analysis: toy data, throwaway repositories and made-up records only."""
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

from spatial import lock, planted_gates, synth2
from spatial import synth2_analysis as A
from spatial import synth2_gates as G
from spatial import synth2_main as M
from spatial import synth2_runner as P
from spatial.planted_main import FAILURES_FILE, PID_FILE, REOPENED_FILE, read_failures
from spatial.runner import EXIT_MEMORY_STOP, EXIT_REFUSED, RunRefused
from test_planted_runner import commit_all, failure, git, no_batch, parse, toy_mech

REPO = Path(__file__).resolve().parents[1]
DELTAS = {"R0": 0.03, "C1": 0.025, "N": 0.025}  # round numbers for the made-up records
REAL_CELLS, REAL_DELTA = P.FULL_CELLS, dict(P.DELTA)
ENV = dict(os.environ, PYTHONPATH=str(REPO / "src"))


@pytest.fixture(autouse=True)
def deltas(monkeypatch):
    monkeypatch.setattr(P, "DELTA", dict(DELTAS))


# ---- design ----------------------------------------------------------------------------------------------------
def test_full_plan_is_the_600_fit_design():
    fits = P.plan("full")
    assert len(fits) == len({P.key(*f) for f in fits}) == 600 == len(M.design())
    assert Counter(P.parse_cell(f[0]) for f in fits) == {(c, g): 20 for c in ("R0", "C1", "N") for g in range(10)}
    assert Counter(f[3] for f in fits) == {0: 300, 1: 300} and all(f[4] for f in fits)
    assert len(P.FULL_ARMS) == 10 and P.FULL_ARMS[-1] == ("lgbm_snapshot_rich", "tabular")
    assert [P.parse_cell(f[0])[1] for f in fits] == sorted(P.parse_cell(f[0])[1] for f in fits)  # seed by seed
    assert P.CELLS + synth2.SYNTH2B_CELLS == synth2.CELLS and set(A.TITLES) == set(P.GATE_CELLS) and set(M.ARM.values()) == set(A.NAMES)


def test_gate_plan_and_cell_names():
    fits = P.plan("gates")
    assert len(set(fits)) == len(fits) == 3 * 4 * 2 and {f[0] for f in fits} == {f"{c}_g0" for c in P.FULL_CELLS}
    assert P.parse_cell("C1_g0") == ("C1", 0) and P.parse_cell("N_g9") == ("N", 9)
    for name in ("C4_g0", "R30_heavy_null_g0"):
        with pytest.raises(ValueError, match="unknown cell"):
            P.parse_cell(name)
    d = M.describe(("C1_g3", "lgbm_snapshot_rich", "tabular", 1, True))
    assert d == dict(cell="C1_g3", cell_id="C1", gen_seed=3, arm="lgbm_snapshot_rich", model_seed=1, shared_map=True)


def test_the_runner_never_reaches_a_dropped_cell(tmp_path):
    assert P.CELLS + synth2.SYNTH2B_CELLS == synth2.CELLS and set(P.CELLS) - set(P.GATE_CELLS) == {"C4u", "C4h"}  # still in the generator
    assert set(P.DROPPED_BEFORE_GATE) == {"C3", "C4u", "C4h"} and set(P.DROPPED_AT_GATE) == {"C2"}
    reached = {f[0].rsplit("_g", 1)[0] for name in ("gates", "timing", "full") for f in P.plan(name)}
    assert reached == {"R0", "C1", "N"} == set(P.GATE_CELLS) - set(P.DROPPED_AT_GATE)
    assert set(P.GATE_CELLS) == {c.rsplit("_g", 1)[0] for c in G.SIGNAL + (G.NULL,)}  # the gate table keeps C2
    for c in (*P.DROPPED_BEFORE_GATE, *P.DROPPED_AT_GATE):
        for call in (P.parse_cell, P.oracles, lambda n: P.run_fit(n, "share", "real", 0, tmp_path / "f.json")):
            with pytest.raises(ValueError, match="dropped (before the gate|at the validation gate)"):
                call(f"{c}_g0")
    assert not list(tmp_path.iterdir())


def test_the_design_is_the_gate_result():
    """The values the owner took from the gate table, as they stand in the source."""
    assert REAL_CELLS == ("R0", "C1", "N") and REAL_DELTA == {"R0": 0.0279, "C1": 0.0238, "N": 0.0238}
    c2 = P.DROPPED_AT_GATE["C2"]
    assert (c2["none"] - c2["real"]) / (c2["none"] - c2["row_oracle"]) == pytest.approx(c2["G5"], abs=5e-4) and c2["G5"] < 0.5
    spec = (REPO / "docs/synth2/spec.md").read_text()
    part = spec.split("## Gate result, 2026-12-26")[1].split("\n## ")[0]
    for t in ("G5 0.488", "0.9075", "0.7764", "0.6390", "0.0279", "0.0238", "600 fits", "rests on C1 alone"):
        assert t in part, t
    assert "800 fits" not in spec


def test_report_lists_the_dropped_cells():
    line = "Dropped before the gate: C3 (design flaw), C4u, C4h (G1)."
    text = A.render(A.analyse(records()))
    assert line in text and line in (REPO / "docs/synth2/spec.md").read_text()
    for s in ("**dropped at the validation gate (G5 0.488)**", "no edges 0.9075, SHARE real 0.7764, row-oracle 0.6390", "needs ≥ 0.20", "| C4u | G1 | 0.185 | 0.000 |", "| C4h | G1 | 0.180 | 0.015 |", "| 0.114 | 0.029 |"):
        assert s in text, s


def test_batch_runs_resumes_and_does_not_mix_devices(tmp_path):
    ran = []

    def spawn(f, out, device):
        ran.append(P.key(*f))
        (out / f"{P.key(*f)}.json").write_text(json.dumps(dict(val_metric=0.5, device=P.fit_device(f, device))))
        return 0

    kw = dict(out_root=tmp_path, spawn_fit=spawn, log=lambda s: None)
    assert P.run_batch("gates", dry_run=True, **kw) == 0 and not ran and not (tmp_path / "gates").exists()
    assert P.run_batch("gates", device="cuda", **kw) == 0 and len(ran) == 24
    assert P.run_batch("gates", device="cuda", **kw) == 0 and len(ran) == 24
    assert P.run_batch("gates", device="cpu", **kw) == P.EXIT_DEVICE
    with pytest.raises(SystemExit):  # the full design runs only through the locked runner
        P.main(["batch", "--plan", "full"])


# ---- gates -----------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("seed", range(20))
def test_gates_are_planteds_not_redefined(seed, monkeypatch):
    """The same made-up numbers through planted_gates.evaluate_gates, with only its cell names replaced."""
    rng = np.random.default_rng(seed)
    R, O = {}, {}
    arms = [("share", m) for m in P.MODES] + [("lgbm_snapshot", "tabular")]
    for f in ((c, *arm, s, True) for c in G.SIGNAL + (G.NULL,) for arm in arms for s in (0, 1)):
        base = {"real": 0.66, "shuffled_cohort": 0.75, "none": 0.85, "tabular": 0.85}[f[2]]
        R[P.key(*f)] = dict(val_metric=base + rng.choice([0.002, 0.03]) * rng.standard_normal())
    for c in G.SIGNAL + (G.NULL,):
        o = 0.6 + 0.05 * rng.standard_normal()
        O[c] = dict(oracle_val_nmae=o, row_oracle_val_nmae=o + rng.choice([0.0, 0.019, 0.021]),
                    mean_val_nmae=o + rng.choice([0.0, 0.19, 0.21, 0.25]))
    monkeypatch.setattr(planted_gates, "SIGNAL", G.SIGNAL)
    monkeypatch.setattr(planted_gates, "NULL", G.NULL)
    mine = G.evaluate_gates(R, O)
    assert mine == planted_gates.evaluate_gates(R, O)
    assert {g for x in mine["cells"].values() for g in x["gates"]} == {f"G{i}" for i in range(1, 8)}


def test_the_spec_lists_every_gate_with_its_threshold():
    text = (REPO / "docs/synth2/spec.md").read_text()
    for s in ("mean-pred - oracle >= 0.20", "abs(oracle - mean-pred) < 0.005", "abs(row-oracle - oracle) <= 0.02",
              "shuffled - real > 2 x max(SD real, SD shuffled)", "none - real <= 2 x max(SD real, SD none) + 0.005",
              "(none - real) / (none - row-oracle) >= 0.5", "2.8 x sqrt(2) x SD real / sqrt(6) <= delta",
              "mean-pred - LGBM <= delta", "delta = 0.10 x (none - row-oracle)"):
        assert s in text, s


def test_oracles_on_a_toy_cell(monkeypatch):
    monkeypatch.setattr(synth2, "cell_from_name", lambda n: synth2.Cell(n.split("_")[0], 0, R=3, n_nodes=300, total_rows=9000))
    o, null = P.oracles("C1_g0"), P.oracles("N_g0")
    assert o["oracle_val_nmae"] < o["row_oracle_val_nmae"] < o["mean_val_nmae"] and o["rows_seen_share"] < 1
    assert null["oracle_val_nmae"] == null["row_oracle_val_nmae"] == pytest.approx(null["mean_val_nmae"], abs=0.01)


# ---- rich aggregates -------------------------------------------------------------------------------------------
def test_rich_aggregates_match_brute_force():
    from spatial.data import seed_arrays
    from spatial.features import build_features
    from spatial.graph import build_graph

    ds, task = synth2.make(synth2.Cell("C4h", 0, R=3, n_nodes=60, total_rows=900))
    db = task.get_db()
    g = build_graph(db)
    ids, t, df = seed_arrays(g, task, "train")
    X = P.RichAggregator(g, build_features(db, ds.val_timestamp), "nodes")(ids, t)
    assert X.shape[1] == 3 * (1 + 8 * 4) and X.columns.is_unique
    empty = 0
    for i in range(0, len(ids), 7):
        for r in (1, 2, 3):
            rows = db.table_dict[f"rel_{r}"].df
            rows = rows[(rows["node_id"] == ids[i]) & (rows["time"] <= df["timestamp"].iloc[i])]
            col = lambda stat: X.iloc[i][f"rel_{r}.f2p_node_id.x5.{stat}"]
            assert X.iloc[i][f"rel_{r}.f2p_node_id.count"] == len(rows)
            empty += len(rows) == 0
            v = rows["x5"].astype(float)
            want = dict(mean=v.mean(), std=v.std(ddof=0), max=v.max(), min=v.min())
            assert {s: col(s) for s in want} == pytest.approx(want, abs=1e-5, nan_ok=True)
    assert empty  # nodes without a row are covered


# ---- the locked runner -----------------------------------------------------------------------------------------
@pytest.fixture
def repo(tmp_path):
    """Code commit X; Stage A's and planted's locks are valid; the synth2 addendum names X; no LOCK_synth2 yet."""
    root = tmp_path / "repo"
    (root / "src").mkdir(parents=True)
    (root / "prereg").mkdir()
    git(root, "init", "-q")
    git(root, "config", "user.email", "t@t")
    git(root, "config", "user.name", "t")
    (root / ".gitignore").write_text("runs/\n")
    (root / "src/code.py").write_text("x = 1\n")
    x = commit_all(root, "code")
    for add, lck in (("addendum", "LOCK"), ("addendum_planted", "LOCK_planted"), ("addendum_synth2", None)):
        (root / f"prereg/{add}.md").write_text(f"# {add}\n\nCode commit: {x}\n")
        if lck:
            (root / "prereg" / lck).write_text(hashlib.sha256((root / f"prereg/{add}.md").read_bytes()).hexdigest())
    commit_all(root, "addenda")
    return root, x


def lock_synth2(root):
    (root / "prereg/LOCK_synth2").write_text(hashlib.sha256((root / "prereg/addendum_synth2.md").read_bytes()).hexdigest())
    return commit_all(root, "lock")


@pytest.fixture
def three_fits(monkeypatch):
    full = M.design()
    some = {k: full[k] for k in list(full)[:3]}
    monkeypatch.setattr(M, "design", lambda: some)
    return list(some)


def start(root, spawn=None, **kw):
    out, lines, ran = root / "runs/synth2_main", [], []

    def write(key, out, device):
        pre = M.start_check(root)
        (out / f"{key}.json").write_text(json.dumps(dict(M.describe(M.design()[key]), device=device, **pre)))
        return 0

    def spawned(key, out, device):
        ran.append(key)
        return (spawn or write)(key, out, device)

    return M.run_all(**{**dict(device="cuda", out=out, root=root, log=lines.append, running=no_batch), **kw}, spawn=spawned), lines, ran


def test_only_the_synth2_lock_starts_the_run(repo):
    root, x = repo
    assert lock.check_unlocked(root) and lock.check_unlocked(root, lock.PLANTED)
    with pytest.raises(lock.TestSplitLocked, match="LOCK_synth2 does not exist"):
        start(root)
    assert not (root / "runs").exists()
    head = lock_synth2(root)
    assert M.start_check(root)["git_commit"] == head and M.start_check(root)["code_commit"] == x


@pytest.mark.parametrize("bad", [{}, {"R0": 0.03}, dict(DELTAS, N=0.0)])
def test_no_start_without_every_delta(repo, monkeypatch, bad):
    lock_synth2(repo[0])
    monkeypatch.setattr(P, "DELTA", bad)
    with pytest.raises(RunRefused, match="DELTA"):
        start(repo[0])


def test_code_change_after_the_pin_and_dirty_tree_are_refused(repo):
    root, _ = repo
    lock_synth2(root)
    (root / "src/code.py").write_text("x = 2\n")
    with pytest.raises(RunRefused, match="dirty"):
        start(root)
    commit_all(root, "code change after the pin")
    with pytest.raises(RunRefused, match="outside prereg"):
        start(root)


def test_runs_resumes_logs_a_failure_and_reopens(repo, three_fits):
    root, _ = repo
    lock_synth2(root)
    out = root / "runs/synth2_main"
    a, b, c = three_fits

    def b_fails(key, out, device):
        (out / f"{key}.log").write_text("ValueError: toy")
        if key == b:
            return 1
        (out / f"{key}.json").write_text(json.dumps(dict(device=P.fit_device(M.design()[key], device), **M.start_check(root))))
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
    (out / f"{a}.json").write_text(json.dumps(dict(rec, addendum_sha256="0" * 64)))
    with pytest.raises(RunRefused, match="addendum_sha256"):
        start(root)


def test_stops_and_checkpoint(repo, three_fits, monkeypatch):
    root, _ = repo
    lock_synth2(root)
    assert start(root, lambda *a: EXIT_REFUSED)[0] == EXIT_REFUSED and not read_failures(root / "runs/synth2_main")
    assert start(root, now=lambda: time.time() + 1e6)[0] == M.EXIT_CHECKPOINT
    monkeypatch.setattr(M, "free_disk_gb", lambda p: 1.0)
    assert start(root, past_checkpoint=True)[0] == M.EXIT_DISK
    monkeypatch.setattr(M, "free_disk_gb", lambda p: 1e3)
    rc, _, ran = start(root, lambda *a: EXIT_MEMORY_STOP, past_checkpoint=True)
    assert rc == EXIT_MEMORY_STOP and len(ran) == 1


def test_process_scan_knows_both_studies():
    for argv, want in ((["py", "-m", "spatial.synth2_main", "--device", "cuda"], True),
                       (["py", "-m", "spatial.synth2_runner", "batch", "--plan", "gates"], True),
                       (["py", "-m", "spatial.planted_main", "--device", "cuda"], True),
                       (["py", "-m", "spatial.synth2_main", "--list"], False),
                       (["py", "-m", "spatial.synth2_main", "--dry-run"], False),
                       (["py", "-m", "spatial.synth2_runner", "gates"], False), (["vim", "synth2_main.py"], False), ([], False)):
        assert M._is_batch(argv) is want, argv


def test_reopen_on_the_command_line(tmp_path, monkeypatch, capsys):
    a, b = list(M.design())[:2]
    (tmp_path / FAILURES_FILE).write_text(json.dumps(failure(a)) + "\n")
    monkeypatch.setattr(M, "other_batches", no_batch)
    assert M.main(["--out", str(tmp_path), "--reopen", b]) == EXIT_REFUSED and "REFUSED" in capsys.readouterr().err
    assert M.main(["--out", str(tmp_path), "--reopen", a]) == 0 and read_failures(tmp_path) == []


def test_the_parent_loads_neither_torch_nor_lightgbm(tmp_path):
    code = "import sys\nfrom spatial import synth2_main as M, synth2_analysis, synth2_gates\n" \
           f"assert M.main(['--list']) == 0 and M.main(['--dry-run', '--out', {str(tmp_path / 'none')!r}]) == 0\n" \
           "assert not {'torch', 'lightgbm'} & set(sys.modules)\n"
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=ENV)
    assert r.returncode == 0, r.stderr[-2000:]
    assert re.search(r"\d+ fits: 0 done, 0 failed", r.stdout) and not (tmp_path / "none").exists()


# Fits end to end on a small cell in a fresh process. The lock's entry points are replaced: the "test" table is the
# VALIDATION table, so no test label exists or is read.
STAND_IN = """
import sys
from pathlib import Path
from spatial import lock, synth2, synth2_main as M
asked = []
def check(root=None, spec=None):
    asked.append(spec)
    return "stand-in"
def table(task, root=None, spec=None):
    check(spec=spec)
    return task._unguarded_get_table("val")
lock.check_unlocked, lock.test_table = check, table
synth2.cell_from_name = lambda n: synth2.Cell("R0", 1, R=3, n_nodes=300, total_rows=9000)
M.start_check = lambda root: dict(git_commit="1" * 40, code_commit="2" * 40, addendum_sha256="3" * 64)
graph = "lgbm" not in sys.argv[2]
if graph:
    from spatial import train
    train.SETTINGS["max_epochs"] = 2
M.run_one(sys.argv[2], Path(sys.argv[1]), "cpu", running=lambda: [])
assert asked and all(s == lock.SYNTH2 for s in asked)
assert not graph or train.TEST_LOCKS == train.PLANTED_TEST_LOCKS == (lock.SYNTH2,)
"""


@pytest.mark.parametrize("model, mode", [("share", "real"), ("rgcn", "real"), ("lgbm_snapshot", "tabular"),
                                         ("lgbm_snapshot_agg", "tabular"), ("lgbm_snapshot_rich", "tabular")])
def test_one_fit_end_to_end_with_a_stand_in_test_table(tmp_path, model, mode):
    key = P.key("R0_g1", model, mode, 1, True)
    r = subprocess.run([sys.executable, "-c", STAND_IN, str(tmp_path), key], capture_output=True, text=True, env=ENV)
    assert r.returncode == 0, r.stderr[-3000:]
    assert "test_metric" not in r.stdout + r.stderr
    rec = json.loads((tmp_path / f"{key}.json").read_text())
    assert (rec["cell_id"], rec["gen_seed"], rec["model_seed"], rec["arm"]) == ("R0", 1, 1, model)
    assert rec["test_lock"] == "prereg/LOCK_synth2" and rec["data"]["skew_ratio"] == 50
    assert np.load(tmp_path / f"{key}.npz")["test_pred"].shape == (300,)
    if mode == "tabular":
        assert rec["test_metric"] == rec["val_metric"]  # same table, no sampling
        assert rec["n_features"] == {"lgbm_snapshot": 2, "lgbm_snapshot_agg": 2 + 3 * 17, "lgbm_snapshot_rich": 2 + 3 * 33}[model]
    assert (tmp_path / f"{key}.mech.npz").exists() is (model in M.MECH_MODELS)


def test_a_validation_fit_writes_no_test_field(tmp_path, monkeypatch):
    monkeypatch.setattr(synth2, "cell_from_name", lambda n: synth2.Cell("C1", 0, R=3, n_nodes=60, total_rows=900))
    from spatial import train

    monkeypatch.setitem(train.SETTINGS, "max_epochs", 1)
    rec = P.run_fit("C1_g0", "share", "real", 0, tmp_path / "f.json")
    assert np.isfinite(rec["val_metric"]) and not any("test" in k for k in rec)
    assert not any("test" in k for k in np.load(tmp_path / "f.npz").files)


# ---- the analysis: made-up records -----------------------------------------------------------------------------
def records(level=None, jitter=0.0005):
    """level: {(cell, arm): NMAE}, default 0.8."""
    out, rng = {}, np.random.default_rng(0)
    for k, f in M.design().items():
        d, lgbm = M.describe(f), f[1] in P.LGBM_MODELS
        v = (level or {}).get((d["cell_id"], d["arm"]), 0.8) + 0.01 * d["gen_seed"] + jitter * rng.standard_normal()
        out[k] = dict(d, metric="nmae", test_metric=v, val_metric=v - 0.01, tree_state="clean", git_commit="a" * 40,
                      code_commit="b" * 40, addendum_sha256="c" * 64, versions=dict(torch="2.15.0"),
                      torch_version="2.15.0" if lgbm else "2.15.0+cu132", device="cpu" if lgbm else "cuda",
                      cuda_version=None if lgbm else "13.2", gpu_name=None if lgbm else "Fake GPU", seconds_total=30.0,
                      peak_rss_gb=1.8, epochs_run=None if lgbm else 2, peak_gpu_memory_gb=None if lgbm else 2.3,
                      **({} if lgbm else dict(n_params=dict(total=1000), epochs=[dict(seconds=1.0), dict(seconds=3.0)])))
    return out


def pick(comps, b, a="share"):
    return next(c for c in comps if (c["a"], c["b"]) == (a, b))


def test_ten_seeds_give_nine_degrees_of_freedom():
    rec, gap = records(jitter=0.0), np.random.default_rng(1).normal(0.02, 0.01, (10, 2))
    for r in rec.values():
        if (r["cell_id"], r["arm"]) == ("R0", "rgcn"):
            r["test_metric"] += gap[r["gen_seed"], r["model_seed"]]
    c = pick(A.analyse(rec)["primary"]["R0"], "rgcn")
    x = gap.mean(axis=1)
    se = x.std(ddof=1) / np.sqrt(10)
    assert (c["main"]["n"], c["sensitivity"]["n"]) == (10, 20)
    assert c["main"]["ci95"] == pytest.approx([x.mean() - 2.262157 * se, x.mean() + 2.262157 * se], abs=1e-7)
    assert c["main"]["ci90"] == pytest.approx([x.mean() - 1.833113 * se, x.mean() + 1.833113 * se], abs=1e-7)


def test_families_and_holm_across_cells():
    res = A.analyse(records(jitter=0.01))
    for fam, size in (("primary", 6), ("aware_blind", 6)):
        assert list(res[fam]) == ["R0", "C1"] and all(len(v) == size for v in res[fam].values())
        for comps in res[fam].values():
            assert [c["p_holm"] for c in comps] == A.holm([c["main"]["p"] for c in comps])
        for i in range(size):  # the same comparison over the two signal cells
            same = [v[i] for v in res[fam].values()]
            assert len({(c["a"], c["b"]) for c in same}) == 1
            assert [c["p_holm_cells"] for c in same] == A.holm([c["main"]["p"] for c in same])
    assert all([c["b"] for c in v] == ["share_shuffled", "share_none", "rgcn", "rgat", "lgbm_snapshot_agg", P.RICH]
               and all(c["labels"] for c in v) for v in res["primary"].values())
    assert len(res["null_cell"]) == 9 and all("p_holm" not in c for c in res["null_cell"])


def test_labels_never_use_the_across_cells_column():
    comp = lambda p: dict(a="share", b="rgcn", delta=0.01, main=dict(p=p, mean=1.0, ci95=[0.5, 1.5], ci90=[0.6, 1.4]))
    fam = A.holm_across_cells({c: A.label_family([comp(p)]) for c, p in (("C1", 0.03), ("C2", 0.04), ("R0", 0.9))})
    assert [fam[c][0]["p_holm_cells"] for c in fam] == pytest.approx([0.09, 0.09, 0.9])
    assert fam["C1"][0]["labels"] == [A.DIFF_A]


def test_the_use_of_share_needs_a_difference_beyond_delta():
    none = A.analyse(records({("C1", "rgcn"): 0.81, ("R0", "rgcn"): 0.7}))  # C1: significant, below delta 0.025
    assert A.DIFF_A in pick(none["primary"]["C1"], "rgcn")["labels"] and none["share_uses"] == []
    assert "SHARE has no use in these regimes" in A.render(none)
    some = A.analyse(records({("R0", "rgcn"): 0.85}))
    text = A.render(some)
    assert some["share_uses"] == ["R0"] and "has no use" not in text and "capability, not general superiority" in text


WORSE = {("C1", b): 0.9 for b in ("rgcn", "rgat", "gat", "sage")}


@pytest.mark.parametrize("level, outcome, words", [
    ({**WORSE, ("C1", P.RICH): 0.7}, "rich aggregates beat SHARE", "SHARE beat the graph baselines in a regime"),
    ({**WORSE, ("C1", P.RICH): 0.8}, "equivalent within delta", "SHARE beat the graph baselines in a regime"),
    ({**WORSE, ("C1", P.RICH): 0.81}, "equivalent within delta", "SHARE beat the graph baselines in a regime"),  # significant, inside delta
    ({**WORSE, ("C1", P.RICH): 0.8}, "no detectable difference", "SHARE beat the graph baselines in a regime"),
    ({**WORSE, ("C1", P.RICH): 0.9}, "SHARE beat rich aggregates",
     "SHARE beat the graph baselines and LightGBM with rich aggregates in a regime"),
    ({**WORSE, ("C1", "rgat"): 0.8, ("C1", P.RICH): 0.7}, "rich aggregates beat SHARE",
     "SHARE beat the graph baselines RGCN, GAT, GraphSAGE (not RGAT) in a regime")])
def test_every_use_is_printed_with_the_rich_result(level, outcome, words):
    rec = records(level)
    if outcome == A.NO_DIFFERENCE:  # a large spread over generator seeds, mean difference near 0
        for r in rec.values():
            if (r["cell_id"], r["arm"]) == ("C1", P.RICH):
                r["test_metric"] += 0.1 * (-1) ** r["gen_seed"]
    res = A.analyse(rec)
    assert res["share_uses"] == ["C1"]
    part = A.render(res).split("## Does SHARE have a use")[1].split("\n## ")[0]
    finding, rich = [s for s in part.splitlines() if s.lstrip().startswith("- ")]
    assert words in finding and f"rich aggregates: **{outcome}**" in rich
    c = pick(res["primary"]["C1"], P.RICH)
    assert (A.EQUIVALENT in c["labels"]) is (outcome == "equivalent within delta")
    assert not re.search(r"\b(tie|ties|tied)\b", A.render(res), re.I)
    assert A._f(c["main"]["mean"]) in rich and A._p(c["p_holm"]) in rich and "; ".join(c["labels"]) in rich


def test_report_states_the_real_seed_and_df_counts(monkeypatch):
    text = A.render(A.analyse(records()))
    for s in ("3 cells × 10 arms × 10 generator seeds × 2 model seeds = 600 fits", "Holm over the 6 of a cell", "generator seed (10)", "with 9 df",
              "t = 2.262 for 95%, 1.833 for 90%", "20 paired fits (19 df)", "| 10 generator seeds |", "| sensitivity, 20 fits |",
              "over the 20 fits", "p (Holm, in cell) | p (Holm, across cells)"):
        assert s in text or s in A.attention_note(), s
    assert not re.search(r"\b2 df|\b5 df|3 generator|6 fits|4\.303", text)
    monkeypatch.setattr(P, "FULL_GEN_SEEDS", tuple(range(5)))  # the fallback design
    text = A.render(A.analyse(records()))
    assert "5 generator seeds × 2 model seeds = 300 fits" in text and "with 4 df (t = 2.776" in text and "(9 df)" in text


@pytest.mark.parametrize("change, match", [
    (dict(code_commit="d" * 40), "disagree on code_commit"), (dict(addendum_sha256="d" * 64), "disagree on addendum"),
    (dict(device="cpu"), "disagree on device"), (dict(tree_state="dirty"), "code version"),
    (dict(test_metric=None), "test_metric is None"), (dict(gen_seed=2), "does not describe this fit"),
    (dict(torch_version="2.14.0"), "base torch_version")])
def test_bad_records_are_refused(change, match):
    rec = records()
    next(iter(rec.values())).update(change)
    with pytest.raises(A.RecordsRefused, match=match):
        A.analyse(rec)


def test_analysis_needs_every_delta(monkeypatch):
    rec = records()
    monkeypatch.setattr(P, "DELTA", {})
    with pytest.raises(A.RecordsRefused, match="DELTA"):
        A.analyse(rec)


def test_main_writes_the_report_figures_and_failures(tmp_path, capsys):
    runs, reports = tmp_path / "runs", tmp_path / "reports"
    runs.mkdir()
    reports.mkdir()
    args, rec, gone = ["--runs", str(runs), "--reports", str(reports)], records(), list(M.design())[7]
    for i, (k, r) in enumerate(rec.items()):
        if k != gone:
            (runs / f"{k}.json").write_text(json.dumps(r))
        if r["arm"] in ("share", "rgat"):
            toy_mech(runs / f"{k}.mech.npz", share=r["arm"] == "share", seed=i)
    assert A.main(args) == 4 and not list(reports.iterdir()) and gone in capsys.readouterr().err
    (runs / FAILURES_FILE).write_text(json.dumps(failure(gone)) + "\n")
    assert A.main(args) == 4
    text = (reports / "synth2_results.md").read_text()
    assert "INCOMPLETE" in text and "599 of 600" in text and "NMAE" not in text
    M.PM.reopen([gone], runs, running=no_batch, log=lambda s: None)
    (runs / f"{gone}.json").write_text(json.dumps(rec[gone]))
    assert A.main(args) == 0
    text = (reports / "synth2_results.md").read_text()
    assert "**Run status: complete.** 600 of 600" in text and f"| `{gone}` |" in text and "Planted" not in text
    assert {p.name for p in reports.iterdir()} == {"synth2_results.md", "synth2_results.json", A.ATTENTION_SVG, A.BASIS_SVG}
    root, ns = parse((reports / A.ATTENTION_SVG).read_text())
    assert len(root.findall(f".//{ns}polyline")) == 3 * 2 * 2 * 2  # cells x models x layers x directions
    assert "over the 20" in " ".join("".join(t.itertext()) for t in root.iter(f"{ns}text"))
    parse((reports / A.BASIS_SVG).read_text())
