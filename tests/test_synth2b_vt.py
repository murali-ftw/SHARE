"""Cells V1 (generator only: dropped before any fit) and T3p (R = 60 with the R0 rule), added after the T1/T2 gates.
Nothing else in the generator moves, and the T1, T2 and T3 rows of the gate table do not change. No test label."""
import json
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest
from test_synth2b import close_days, fingerprint, made_up, no_day_after_validation  # noqa: F401 (autouse fixture)
from test_synth2b_t3 import GATE_ARMS, contents, t1_fixture, write

from spatial import lock, synth2
from spatial import synth2_runner as P
from spatial import synth2b_gates as G
from spatial import synth2b_runner as B

REPO = Path(__file__).resolve().parents[1]
BASE_COMMIT = "35f227b"  # the commit that added T3
OWN = lock.LockSpec("prereg/addendum_synth2b.md", "prereg/LOCK_synth2b")


@pytest.fixture(scope="module")
def base():
    """synth2, synth2b_runner and synth2b_gates as they stand in BASE_COMMIT."""
    out = {}
    for name in ("synth2", "synth2b_runner", "synth2b_gates"):
        r = subprocess.run(["git", "-C", str(REPO), "show", f"{BASE_COMMIT}:src/spatial/{name}.py"], capture_output=True, text=True)
        if r.returncode != 0:
            pytest.skip(f"commit {BASE_COMMIT} is not in this checkout")
        mod = types.ModuleType(f"spatial.{name}_at_t3")
        mod.__package__, mod.__file__ = "spatial", str(REPO / "src" / "spatial" / f"{name}.py")
        sys.modules[mod.__name__] = mod
        text = r.stdout.replace("from .synth2b_runner import", "from .synth2b_runner_at_t3 import")
        exec(compile(text, f"{name}_at_t3.py", "exec"), mod.__dict__)
        out[name] = mod
    close_days(out["synth2"], out["synth2"].T_VAL)
    yield types.SimpleNamespace(**out)
    for mod in out.values():
        del sys.modules[mod.__name__]


# ---- generator -------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("g", [0, 1])
@pytest.mark.parametrize("cell_id", ["R0", "C1", "C2", "C4u", "C4h", "N", "T1", "T2", "T3"])
def test_every_earlier_cell_is_bit_identical(base, cell_id, g):
    assert base.synth2.CELLS + ("V1", "T3p") == synth2.CELLS and base.synth2.KEY_ORDER + ("V1", "T3p") == synth2.KEY_ORDER
    old, new = fingerprint(base.synth2, cell_id, g), fingerprint(synth2, cell_id, g)
    assert old == new and len(old) == 23


def test_v1_has_30_relations_at_20_to_1():
    cell = synth2.Cell("V1")
    ds, task = synth2.make(cell)
    n = ds.world.n_rows
    assert cell.R == len(n) == 30 and n.sum() == 300_000 and cell.skew == "heavy" and cell.skew_ratio == 20.0
    assert (n.min(), n.max()) == (3133, 62676) and n.max() / n.min() == pytest.approx(20, rel=0.01)
    assert synth2.rng_key(cell) == [20261226, 30, 10, 0] and task.required_lock == OWN


def test_v1_is_the_c1_rule_and_t3p_the_r0_rule_on_the_same_rows(monkeypatch):
    monkeypatch.setattr(synth2, "rng_key", lambda cell: [1, 2, 3])
    for new, old in (("V1", "C1"), ("T3p", "R0")):
        monkeypatch.setitem(synth2.SKEW, new, synth2.SKEW[old])
        a, b = (synth2.Synth2World(synth2.Cell(c, 0, R=7, n_nodes=60, total_rows=900)) for c in (new, old))
        assert a.scale == b.scale and all(np.array_equal(a.target(d), b.target(d)) for d in (100, 400, 700, 800))


def test_t3p_is_t3s_scaffold_with_the_plain_mean_of_every_row():
    cell, t3 = synth2.Cell("T3p"), synth2.Cell("T3")
    assert (cell.R, cell.skew, cell.n_nodes, cell.total_rows) == (t3.R, t3.skew, t3.n_nodes, t3.total_rows) == (60, "uniform", 2500, 300_000)
    ds, task = synth2.make(cell)
    w = ds.world
    assert w.n_rows.tolist() == [5000] * 60 and task.describe()["directed_edge_types"] == 120
    assert synth2.rng_key(cell) == [20261226, 60, 11, 0] and task.required_lock == OWN
    assert w.signal(700).std(ddof=1) == pytest.approx(1.0)
    before = w.signal(800)
    w.junk = ~w.junk  # no row is junk to this rule
    assert np.array_equal(w.signal(800), before)
    # every row counts: moving one visible row's value moves its node, and only its node
    node, rows = w.rows_until(800)
    w.p[rows[0]] += 1.0
    assert np.nonzero(w.signal(800) != before)[0].tolist() == [node[0]]


# ---- V1 is generator only --------------------------------------------------------------------------------------
def test_v1_is_in_no_plan_and_nothing_fits_it(monkeypatch, tmp_path):
    assert "V1" in synth2.CELLS and "V1" not in B.CELLS and set(B.DROPPED_BEFORE_GATE) == {"V1"}
    assert not [f for name in (*B.GATE_PLANS, "full") for f in B.plan(name) if f[0].startswith("V1")]
    for name in ("fit_graph", "fit_lgbm"):
        monkeypatch.setattr(P, name, lambda *a, **k: pytest.fail("a fit started"))
    for model, mode in B.GATE_ARMS:
        with pytest.raises(ValueError, match="not a gate fit"):
            B.run_fit("V1_g0", model, mode, 0, tmp_path / "f.json", "cpu")
    with pytest.raises(ValueError, match="not a gate cell"):
        B.oracles("V1_g0")
    with pytest.raises(SystemExit):
        B.main(["fit", "--cell", "V1_g0", "--model", "share", "--mode", "real", "--seed", "0", "--device", "cpu", "--out", "x"])


def test_v1s_recorded_numbers_are_the_generators():
    v, w = B.DROPPED_BEFORE_GATE["V1"], synth2.Synth2World(synth2.Cell("V1"))
    assert (v["rows_min"], v["rows_max"]) == (w.n_rows.min(), w.n_rows.max())
    visible = [np.bincount(node[day <= 800], minlength=2500) for node, day, _ in w.rel]
    k = int(w.n_rows.argmax())
    assert v["largest_rows_per_node"] == round(w.n_rows[k] / 2500, 1) and v["largest_rows_per_node_day_800"] == round(visible[k].mean(), 1)
    dropped = sum(np.maximum(x - 10, 0).sum() for x in visible) / sum(x.sum() for x in visible)
    assert v["visible_rows_dropped"] == round(dropped, 3)
    o = B._oracles(synth2.Cell("V1"))
    assert [round(o[f"{k}_val_nmae"], 4) for k in ("oracle", "row_oracle", "mean")] == [v["oracle"], v["row_oracle"], v["mean_pred"]]
    assert o["mean_val_nmae"] - o["oracle_val_nmae"] == pytest.approx(v["G1"], abs=5e-4) and v["G1"] >= 0.20
    assert o["row_oracle_val_nmae"] - o["oracle_val_nmae"] == pytest.approx(v["G2"], abs=1e-4) and v["G2"] > 0.02


# ---- T3p's plan and the gate table -----------------------------------------------------------------------------
def test_gates_vt_is_8_fits_of_t3p(monkeypatch):
    fits = B.plan("gates_vt")
    assert len(fits) == len(set(fits)) == 8 and {f[0] for f in fits} == {"T3p_g0"}
    assert {f[1:3] for f in fits} == GATE_ARMS and {f[3] for f in fits} == {0, 1} and all(f[4] is True for f in fits)
    assert not {f[1] for f in fits} & {"rgcn", "rgat", "gat", "sage"}
    monkeypatch.setattr(B, "GATE_ARMS", B.GATE_ARMS + (("rgcn", "real"),))
    with pytest.raises(AssertionError, match="only SHARE"):
        B.plan("gates_vt")


def test_the_t3p_batch_leaves_every_other_record_alone(tmp_path):
    R, _ = made_up()
    write(tmp_path / "gates", {k: r for k, r in R.items() if not k.startswith("T3p")})
    before, ran = contents(tmp_path), []

    def spawn(f, out, device):
        ran.append(P.key(*f))
        write(out, {P.key(*f): dict(val_metric=0.5, device=P.fit_device(f, device))})
        return 0

    kw = dict(out_root=tmp_path, spawn_fit=spawn, log=lambda s: None, name="gates_vt")
    assert len(before) == 24 and B.run_gates("cuda", **kw) == B.run_gates("cuda", **kw) == 0
    assert ran == [P.key(*f) for f in B.plan("gates_vt")]
    assert {k: v for k, v in contents(tmp_path).items() if k in before} == before


@pytest.mark.parametrize("seed", [None, *range(10)])
def test_the_t1_t2_and_t3_rows_do_not_change(base, seed):
    """The same records through the code before T3p and through this one: same numbers, same text."""
    R, O = t1_fixture() if seed is None else made_up(seed)
    old = base.synth2b_gates.evaluate_gates({k: r for k, r in R.items() if not k.startswith("T3p")}, {c: o for c, o in O.items() if c != "T3p_g0"})
    new = G.evaluate_gates(R, O)
    assert list(old) == ["T1_g0", "T2_g0", "T3_g0"] and list(new) == [*old, "T3p_g0"] and {c: new[c] for c in old} == old
    old_lines, new_lines = base.synth2b_gates.gate_report(old).splitlines(), G.gate_report(new).splitlines()
    assert [s for s in new_lines if "T3p_g0" not in s] == old_lines and len(new_lines) == len(old_lines) + 2


def test_the_report_has_four_rows_and_v1s_drop(tmp_path):
    R, O = t1_fixture()
    write(tmp_path / "gates", R), write(tmp_path / "oracle", O)
    printed = G.write_report(tmp_path / "gates", tmp_path / "oracle", tmp_path / "r.md")
    text = (tmp_path / "r.md").read_text()
    assert printed in text and len([s for s in text.splitlines() if s.startswith("| T")]) == 4 and "| V1" not in text
    assert "**V1_g0: DROPPED before any fit, fails G2** (G1 0.238 pass, G2 0.0325 FAIL;" in printed
    note = next(s for s in text.splitlines() if s.startswith("- Dropped before any fit:"))
    for t in ("3,133 to 62,676 rows per relation", "25.1 rows per node, 19.6 visible on day 800", "drops 12.4% of the visible rows at fanout 10",
              "C4u (G1 0.185)", "C4h (G1 0.180)"):
        assert t in note, t
    (tmp_path / "gates" / "T3p_g0__share__none__s1__map1.json").unlink()
    with pytest.raises(ValueError, match="gate records missing: T3p_g0__share__none__s1__map1$"):
        G.write_report(tmp_path / "gates", tmp_path / "oracle", tmp_path / "r.md")
    assert json.loads((tmp_path / "oracle" / "T1_g0.json").read_text()) == O["T1_g0"]
