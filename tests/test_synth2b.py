"""Synth2b (T1, T2): the generator addition, the validation gates and the GPU probe. Toy graphs and made-up records, and
full-size graphs on train and validation days only. No test label is generated or opened."""
import hashlib
import json
import os
import re
import subprocess
import sys
import types
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from spatial import lock, synth2, synth2_gates
from spatial import synth2_runner as P
from spatial import synth2b_gates as G
from spatial import synth2b_probe as probe
from spatial import synth2b_runner as B

REPO = Path(__file__).resolve().parents[1]
ENV = dict(os.environ, PYTHONPATH=str(REPO / "src"))
CODE_COMMIT = "0c7dc8f"  # the locked synth2 code
PAST_VAL = "a day after the validation day was computed"

# Closes every day after `last` in this process: signal, noise, row selection and tables. Also exec'd in subprocesses.
CLOSE = f"""
def close_days(synth2, last, put=setattr):
    W, T = synth2.Synth2World, synth2.Synth2Task
    def closed(f):
        def g(self, day):
            assert day <= last, "{PAST_VAL}"
            return f(self, day)
        return g
    for n in ("rows_until", "signal", "noise", "target"):
        put(W, n, closed(getattr(W, n)))
    make_table = T.make_table
    def tables(self, db, timestamps):
        assert all(ts <= synth2.BASE + last * synth2.DAY for ts in timestamps), "{PAST_VAL}"
        return make_table(self, db, timestamps)
    put(T, "make_table", tables)
"""
exec(CLOSE)


@pytest.fixture(autouse=True)
def no_day_after_validation(monkeypatch):
    close_days(synth2, synth2.T_VAL, monkeypatch.setattr)  # noqa: F821


# ---- generator -------------------------------------------------------------------------------------------------
def fingerprint(mod, cell_id, g) -> dict:
    """sha256 of every array of a full-size graph, of its targets on train and validation days, and of its tables."""
    ds = mod.Synth2Dataset(mod.Cell(cell_id, g))
    w = ds.world
    h = lambda *arrays: hashlib.sha256(b"".join(np.ascontiguousarray(a).tobytes() for a in arrays)).hexdigest()
    out = {n: h(getattr(w, n)) for n in ("n_rows", "u", "v", "w", "p", "q", "junk", "s", "offset", "row_rel", "row_node", "row_day")}
    out["rel"] = h(*(a for table in w.rel for a in table))
    out["scalars"] = (w.scale, int(w.noise_key), float(w.noise_sd))
    for d in mod.TRAIN_DAYS + (mod.T_VAL,):
        out[f"day {d}"] = h(w.signal(d), w.target(d))
    out["tables"] = h(*(t.df[c].to_numpy() for t in ds.make_db().table_dict.values() for c in t.df))
    return out


@pytest.fixture(scope="module")
def locked_synth2():
    """synth2.py as it stands in the locked code commit."""
    r = subprocess.run(["git", "-C", str(REPO), "show", f"{CODE_COMMIT}:src/spatial/synth2.py"], capture_output=True, text=True)
    if r.returncode != 0:
        pytest.skip(f"commit {CODE_COMMIT} is not in this checkout")
    mod = types.ModuleType("spatial.synth2_locked")
    mod.__package__ = "spatial"
    sys.modules[mod.__name__] = mod  # dataclasses look the module up
    exec(compile(r.stdout, "synth2_locked.py", "exec"), mod.__dict__)
    yield mod
    del sys.modules[mod.__name__]


@pytest.mark.parametrize("g", [0, 1])
@pytest.mark.parametrize("cell_id", ["R0", "C1", "N"])
def test_the_synth2_cells_are_bit_identical_to_the_locked_code(locked_synth2, cell_id, g):
    assert "T1" not in locked_synth2.CELLS and "T1" in synth2.CELLS
    close_days(locked_synth2, locked_synth2.T_VAL)  # noqa: F821
    old, new = fingerprint(locked_synth2, cell_id, g), fingerprint(synth2, cell_id, g)
    assert old == new and len(old) == 23
    assert locked_synth2.Synth2Task(locked_synth2.Synth2Dataset(locked_synth2.Cell(cell_id, g, R=3, n_nodes=60, total_rows=900))).describe() \
        == synth2.Synth2Task(synth2.Synth2Dataset(synth2.Cell(cell_id, g, R=3, n_nodes=60, total_rows=900))).describe()


def test_t1_and_t2_are_appended_and_no_key_moves(locked_synth2):
    assert synth2.CELLS == locked_synth2.CELLS + ("T1", "T2", "T3", "V1", "T3p") and synth2.KEY_ORDER == locked_synth2.KEY_ORDER + ("T1", "T2", "T3", "V1", "T3p")
    for c in locked_synth2.CELLS:
        assert synth2.rng_key(synth2.Cell(c, 3)) == locked_synth2.rng_key(locked_synth2.Cell(c, 3))


@pytest.mark.parametrize("cell_id, R, rows", [("T1", 100, 3000), ("T2", 300, 1000), ("T3", 60, 5000), ("T3p", 60, 5000)])
def test_t_cells_have_thin_relations_and_the_c1_scaffold(cell_id, R, rows):
    from spatial.graph import build_graph

    cell, c1 = synth2.Cell(cell_id), synth2.Cell("C1")
    assert (cell.R, cell.n_nodes, cell.total_rows, cell.skew) == (R, c1.n_nodes, c1.total_rows, c1.skew)
    ds, task = synth2.make(cell)
    assert ds.world.n_rows.tolist() == [rows] * R and ds.world.n_rows.sum() == 300_000
    assert B.RELATIONS[cell_id] == R and task.describe()["directed_edge_types"] == 2 * R
    assert len(build_graph(task.get_db()).edge_types) == 2 * R
    assert ds.world.signal(700).std(ddof=1) == pytest.approx(1.0) and ds.world.noise_sd == 1.0


@pytest.mark.parametrize("cell_id", ["T1", "T2", "T3"])
def test_t_cells_use_the_c1_rule_on_the_same_rows(cell_id, monkeypatch):
    monkeypatch.setattr(synth2, "rng_key", lambda cell: [1, 2, 3])
    t, c1 = (synth2.Synth2World(synth2.Cell(c, 0, R=7, n_nodes=60, total_rows=900)) for c in (cell_id, "C1"))
    assert t.scale == c1.scale and all(np.array_equal(t.target(d), c1.target(d)) for d in (100, 400, 700, 800))


@pytest.mark.parametrize("cell_id", ["T1", "T2", "T3", "V1", "T3p"])
def test_only_synth2bs_own_lock_opens_a_t_cell(cell_id, monkeypatch):
    """LOCK_synth2 is valid now; it must not open T1 or T2."""
    own = lock.LockSpec("prereg/addendum_synth2b.md", "prereg/LOCK_synth2b")
    assert synth2.required_lock(synth2.Cell(cell_id)) == own and synth2.required_lock(synth2.Cell("C1")) == lock.SYNTH2
    asked = []

    def check(root=None, spec=None):
        asked.append(spec)
        if spec == own:
            raise lock.TestSplitLocked("closed")
        return "0" * 64  # every other lock is valid

    monkeypatch.setattr(lock, "check_unlocked", check)
    _, task = synth2.make(synth2.Cell(cell_id, 0, R=3, n_nodes=60, total_rows=900))
    for read in (lambda: task.get_table("test"), lambda: task.evaluate(np.zeros(60)), lambda: lock.test_table(task, spec=own)):
        with pytest.raises(lock.TestSplitLocked, match="closed"):
            read()
    assert asked == [own] * 3
    for spec in (lock.SYNTH2, lock.PLANTED, lock.SWEEP, lock.STAGE_A):
        with pytest.raises(lock.TestSplitLocked, match="opens only with"):
            lock.test_table(task, spec=spec)


# ---- design ----------------------------------------------------------------------------------------------------
def test_full_plan_is_400_fits_and_only_listed(capsys):
    fits = B.plan("full")
    assert len(fits) == len({P.key(*f) for f in fits}) == 400 and B.FULL_ARMS == P.FULL_ARMS and len(B.FULL_ARMS) == 10
    assert Counter(f[0] for f in fits) == {f"{c}_g{g}": 20 for c in ("T3", "T3p") for g in range(10)}
    assert B.CELLS == tuple(c for c in synth2.SYNTH2B_CELLS if c != "V1") and B.DELTA == {"T3": 0.0269, "T3p": 0.0261}
    assert B.main(["batch", "--plan", "full", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "2 cells x 10 arms x 10 generator seeds x 2 model seeds = 400 fits" in out and "hours = sum over cells" in out
    for argv in (["batch", "--plan", "full", "--device", "cpu"], ["batch", "--plan", "gates"]):  # no run; no silent CPU
        with pytest.raises(SystemExit):
            B.main(argv)


def test_synth2s_design_is_untouched():
    assert P.FULL_CELLS == ("R0", "C1", "N") and P.DELTA == {"R0": 0.0279, "C1": 0.0238, "N": 0.0238}
    for c in ("T1_g0", "T2_g0", "T3_g0", "V1_g0", "T3p_g0", "C2_g0"):
        with pytest.raises(ValueError):
            P.parse_cell(c)


# ---- gates: SHARE and LightGBM snapshot only -------------------------------------------------------------------
def test_no_graph_baseline_in_the_gates(tmp_path, monkeypatch):
    fits = B.plan("gates")
    assert len(set(fits)) == len(fits) == 2 * 4 * 2 and {f[0] for f in fits} == {"T1_g0", "T2_g0"}
    assert {f[1:3] for f in fits} == {("share", "real"), ("share", "shuffled_cohort"), ("share", "none"), ("lgbm_snapshot", "tabular")}
    for name in ("fit_graph", "fit_lgbm"):
        monkeypatch.setattr(P, name, lambda *a, **k: pytest.fail("a fit started"))
    for model in ("rgcn", "rgat", "gat", "sage"):
        with pytest.raises(ValueError, match="not a gate fit"):
            B.run_fit("T1_g0", model, "real", 0, tmp_path / "f.json", "cpu")
        with pytest.raises(SystemExit):
            B.main(["fit", "--cell", "T1_g0", "--model", model, "--mode", "real", "--seed", "0", "--device", "cpu", "--out", "x"])
    with pytest.raises(ValueError, match="not a gate fit"):  # generator seed 0 only
        B.run_fit("T1_g1", "share", "real", 0, tmp_path / "f.json", "cpu")
    monkeypatch.setattr(B, "GATE_ARMS", B.GATE_ARMS + (("rgat", "real"),))
    with pytest.raises(AssertionError, match="only SHARE"):
        B.plan("gates")


def made_up(seed=0, cells=("T1_g0", "T2_g0", "T3_g0", "T3p_g0"), **level):
    rng = np.random.default_rng(seed)
    base = {"real": 0.66, "shuffled_cohort": 0.75, "none": 0.85, "tabular": 0.85, **level}
    arms = [("share", m) for m in P.MODES] + [("lgbm_snapshot", "tabular")]
    R = {P.key(c, *arm, s, True): dict(val_metric=base[arm[1]] + rng.choice([0.002, 0.03]) * rng.standard_normal(),
                                       git_commit="a" * 40, tree_state="clean", device="cpu", gpu_name=None)
         for c in cells for arm in arms for s in (0, 1)}
    O = {}
    for c in cells:
        o = 0.6 + 0.05 * rng.standard_normal()
        O[c] = dict(cell=c, oracle_val_nmae=o, row_oracle_val_nmae=o + rng.choice([0.0, 0.019, 0.021]),
                    mean_val_nmae=o + rng.choice([0.19, 0.21, 0.25]))
    return R, O


@pytest.mark.parametrize("seed", range(20))
def test_gates_are_synth2s_not_redefined(seed, monkeypatch):
    """The same numbers through synth2_gates, which also needs a null cell: a filler that touches no signal cell."""
    R, O = made_up(seed)
    Rn, On = made_up(seed, cells=("N_g0",))
    monkeypatch.setattr(synth2_gates, "SIGNAL", G.GATE_CELLS)
    want = synth2_gates.evaluate_gates({**R, **Rn}, {**O, **On})["cells"]
    assert G.evaluate_gates(R, O) == {c: want[c] for c in G.GATE_CELLS}
    assert all(set(x["gates"]) == set(G.GATES) for x in G.evaluate_gates(R, O).values())


def test_gate_report_file(tmp_path):
    R, O = made_up()
    for c, real in (("T1_g0", 0.65), ("T2_g0", 0.80)):  # T2 learns too little
        O[c].update(oracle_val_nmae=0.6, row_oracle_val_nmae=0.6, mean_val_nmae=0.85)
        for mode, v in (("real", real), ("shuffled_cohort", 0.84), ("none", 0.85)):
            for s in (0, 1):
                R[P.key(c, "share", mode, s, True)]["val_metric"] = v + 0.001 * s
    for s in (0, 1):
        for c in O:
            R[P.key(c, "lgbm_snapshot", "tabular", s, True)]["val_metric"] = 0.85
    (tmp_path / "gates").mkdir(), (tmp_path / "oracle").mkdir()
    for k, r in R.items():
        (tmp_path / "gates" / f"{k}.json").write_text(json.dumps(r))
    for c, o in O.items():
        (tmp_path / "oracle" / f"{c}.json").write_text(json.dumps(o))
    G.write_report(tmp_path / "gates", tmp_path / "oracle", tmp_path / "r.md")
    text = (tmp_path / "r.md").read_text()
    header = re.search(r'"(\| cell \| oracle .*?)"', (REPO / "src/spatial/synth2_gates.py").read_text()).group(1)
    assert header in text and "**T1_g0: passes every gate**" in text and "**T2_g0: DROPPED, fails G5**" in text
    assert G.evaluate_gates(R, O)["T1_g0"]["delta"] == pytest.approx(0.1 * (0.8505 - 0.6))
    with pytest.raises(ValueError, match="gate records missing: T1_g0__share__real__s0__map1"):
        G.evaluate_gates({k: r for k, r in R.items() if k != "T1_g0__share__real__s0__map1"}, O)
    with pytest.raises(AssertionError, match="graph baseline"):
        G.evaluate_gates({**R, "T1_g0__rgat__real__s0__map1": {}}, O)


def test_gate_batch_resumes_and_does_not_mix_devices(tmp_path):
    ran = []

    def spawn(f, out, device):
        ran.append(P.key(*f))
        (out / f"{P.key(*f)}.json").write_text(json.dumps(dict(val_metric=0.5, device=P.fit_device(f, device))))
        return 0

    kw = dict(out_root=tmp_path, spawn_fit=spawn, log=lambda s: None)
    assert B.run_gates("cuda", **kw) == 0 and len(ran) == 16
    assert B.run_gates("cuda", **kw) == 0 and len(ran) == 16
    assert B.run_gates("cpu", **kw) == P.EXIT_DEVICE
    assert B.run_gates("cuda", **dict(kw, out_root=tmp_path / "b", spawn_fit=lambda *a: 1)) == P.EXIT_FAILED


def test_oracles_are_synth2s(monkeypatch):
    c = synth2.Cell("C1", 0, R=3, n_nodes=300, total_rows=9000)
    monkeypatch.setattr(synth2, "cell_from_name", lambda n: c)
    assert B._oracles(c) == P.oracles("C1_g0")
    with pytest.raises(ValueError, match="not a gate cell"):
        B.oracles("C1_g0")


# ---- no day after validation is computed, end to end on a toy graph --------------------------------------------
TOY = CLOSE + """
import json, sys
from pathlib import Path
from spatial import lock, synth2
last, args = int(sys.argv[1]), sys.argv[2:]
synth2.cell_from_name = lambda n: synth2.Cell("T1", 0, R=5, n_nodes=300, total_rows=9000)
close_days(synth2, last)
def refuse(*a, **k):
    raise AssertionError("a test path was used")
lock.check_unlocked = lock.test_table = lock.evaluate_test = refuse
"""


def toy(last, code, *args):
    return subprocess.run([sys.executable, "-c", TOY + code, str(last), *map(str, args)], capture_output=True, text=True, env=ENV)


@pytest.mark.parametrize("model, mode", [("share", "real"), ("share", "shuffled_cohort"), ("share", "none"), ("lgbm_snapshot", "tabular")])
def test_a_gate_fit_never_reaches_the_test_day(tmp_path, model, mode):
    r = toy(synth2.T_VAL, """
from spatial import synth2b_runner as B
if args[0] == "share":
    from spatial import train
    train.SETTINGS["max_epochs"] = 1
B.run_fit("T1_g0", args[0], args[1], 0, Path(args[2]), "cpu")
""", model, mode, tmp_path / "f.json")
    assert r.returncode == 0, r.stderr[-3000:]
    rec = json.loads((tmp_path / "f.json").read_text())
    assert (rec.get("layer_impl") or "").startswith("edgewise") is (model == "share")
    assert np.isfinite(rec["val_metric"]) and rec["git_commit"] and not any("test" in k for k in rec)
    assert not any("test" in k for k in np.load(tmp_path / "f.npz").files)


def test_the_day_guard_works():
    r = toy(synth2.T_VAL, "synth2.Synth2World(synth2.cell_from_name('')).target(900)")
    assert r.returncode != 0 and PAST_VAL in r.stderr


# ---- the probe -------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("model", probe.MODELS)
def test_the_probe_uses_train_days_only_and_reports_no_label_number(model):
    r = toy(synth2.TRAIN_DAYS[0], """
from spatial import data, train
def no_metric(*a, **k):
    raise AssertionError("a metric was computed")
data.evaluate_split = train.evaluate_split = synth2.Synth2Task.evaluate = no_metric
from spatial.synth2b_probe import probe
print(json.dumps(probe("T1_g0", args[0], device="cpu")))
""", model)
    assert r.returncode == 0, r.stderr[-3000:]
    d = json.loads(r.stdout)  # the only output
    assert set(d) == {"cell", "model", "seconds_per_epoch", "seconds_per_eval", "peak_gpu_memory_gb", "n_params", "device"}
    assert len(d["seconds_per_epoch"]) == len(d["seconds_per_eval"]) == 2 and d["n_params"] > 0


def test_the_probe_sets_the_memory_fraction_first_and_never_falls_back():
    """torch.cuda's calls are recorded; the fraction call fails, as it does without a GPU."""
    r = toy(700, """
import torch
calls = []
def record(name, fail=False):
    def f(*a, **k):
        calls.append((name, a))
        if fail:
            raise RuntimeError("no GPU")
    return f
for n in ("is_available", "manual_seed", "manual_seed_all", "init", "max_memory_allocated", "get_device_name", "synchronize"):
    setattr(torch.cuda, n, record(n))
torch.cuda.set_per_process_memory_fraction = record("fraction", fail=True)
from spatial.devices import DeviceUnavailable
from spatial import synth2b_probe
try:
    synth2b_probe.main(["--one", "T2_g0", "share"])
except DeviceUnavailable:
    assert calls == [("fraction", (0.75,))], calls
    print("refused")
""")
    assert r.returncode == 0 and r.stdout == "refused\n", r.stderr[-3000:]


def test_the_probe_table_and_a_failed_arm(capsys):
    seen = []

    def spawn(cell, model):
        seen.append((cell, model))
        d = dict(cell=cell, model=model, seconds_per_epoch=[3.0, 2.0], seconds_per_eval=[0.5, 0.4], peak_gpu_memory_gb=4.5,
                 n_params=93169, device="Fake GPU")
        bad = (cell, model) == ("T2_g0", "rgat")
        return subprocess.CompletedProcess([], int(bad), "" if bad else f"noise\n{probe.MARK}{json.dumps(d)}\n")

    assert probe.main([], spawn=spawn) == 1
    assert seen == [("T2_g0", "share"), ("T2_g0", "rgat"), ("T1_g0", "share"), ("T1_g0", "rgat")]
    out = capsys.readouterr().out
    assert "| T1_g0 | share | 3.00, 2.00 | 0.50, 0.40 | 4.5 | 93,169 | Fake GPU |" in out and "FAILED (exit 1" in out and "noise" not in out


def test_the_parents_load_neither_torch_nor_lightgbm():
    code = "import sys\nfrom spatial import synth2b_runner as B, synth2b_gates, synth2b_probe\n" \
           "assert B.main(['batch', '--plan', 'gates', '--dry-run']) == 0\nassert not {'torch', 'lightgbm'} & set(sys.modules)\n"
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=ENV)
    assert r.returncode == 0 and "gates: 16 fits" in r.stdout, r.stderr[-2000:]
