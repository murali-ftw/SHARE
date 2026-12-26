"""Cell T3 (R = 60), added after the T1/T2 gates: nothing else in the generator moves, the T1 and T2 gate records are
never rewritten, and their rows of the gate table do not change. Made-up records and toy fits; no test label."""
import json
import subprocess
import sys
import types
from pathlib import Path

import pytest
from test_synth2b import close_days, fingerprint, made_up, no_day_after_validation  # noqa: F401 (autouse fixture)

from spatial import lock, synth2
from spatial import synth2_runner as P
from spatial import synth2b_gates as G
from spatial import synth2b_probe as probe
from spatial import synth2b_runner as B

REPO = Path(__file__).resolve().parents[1]
BASE_COMMIT = "165fd98"  # the code the T1 and T2 gates ran on
GATE_ARMS = {("share", "real"), ("share", "shuffled_cohort"), ("share", "none"), ("lgbm_snapshot", "tabular")}


def module_at_base(name, **replace):
    """spatial.<name> as it stands in BASE_COMMIT, under another module name."""
    r = subprocess.run(["git", "-C", str(REPO), "show", f"{BASE_COMMIT}:src/spatial/{name}.py"], capture_output=True, text=True)
    if r.returncode != 0:
        pytest.skip(f"commit {BASE_COMMIT} is not in this checkout")
    text = r.stdout
    for a, b in replace.items():
        assert f"from .{a} import" in text
        text = text.replace(f"from .{a} import", f"from .{b} import")
    mod = types.ModuleType(f"spatial.{name}_base")
    mod.__package__, mod.__file__ = "spatial", str(REPO / "src" / "spatial" / f"{name}.py")
    sys.modules[mod.__name__] = mod
    exec(compile(text, f"{name}_base.py", "exec"), mod.__dict__)
    return mod


@pytest.fixture(scope="module")
def base_synth2():
    mod = module_at_base("synth2")
    close_days(mod, mod.T_VAL)
    yield mod
    del sys.modules[mod.__name__]


@pytest.fixture(scope="module")
def base_gates():
    runner = module_at_base("synth2b_runner")
    gates = module_at_base("synth2b_gates", synth2b_runner="synth2b_runner_base")
    yield gates
    del sys.modules[runner.__name__], sys.modules[gates.__name__]


# ---- generator -------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("g", [0, 1])
@pytest.mark.parametrize("cell_id", ["R0", "C1", "C2", "C4u", "C4h", "N", "T1", "T2"])
def test_every_older_cell_is_bit_identical_to_the_gate_commit(base_synth2, cell_id, g):
    assert base_synth2.CELLS + ("T3", "V1", "T3p") == synth2.CELLS and base_synth2.KEY_ORDER + ("T3", "V1", "T3p") == synth2.KEY_ORDER
    old, new = fingerprint(base_synth2, cell_id, g), fingerprint(synth2, cell_id, g)
    assert old == new and len(old) == 23


def test_c3_is_still_retired_and_keeps_its_place(base_synth2):
    """C3 has no generator output to compare: both versions refuse to build it."""
    for mod in (base_synth2, synth2):
        assert mod.KEY_ORDER.index("C3") == 3
        with pytest.raises(ValueError, match="C3 is retired"):
            mod.Cell("C3")


def test_t3_scaffold_key_and_lock():
    cell = synth2.Cell("T3")
    ds, task = synth2.make(cell)
    assert cell.R == B.RELATIONS["T3"] == 60 and synth2.rng_key(cell) == [20261226, 60, 9, 0]
    assert ds.world.n_rows.tolist() == [5000] * 60 and task.describe()["directed_edge_types"] == 120
    own = lock.LockSpec("prereg/addendum_synth2b.md", "prereg/LOCK_synth2b")
    assert synth2.required_lock(cell) == task.required_lock == own


# ---- the plan and its records ----------------------------------------------------------------------------------
def test_gates_t3_is_8_fits_and_the_other_plans_did_not_move():
    fits = B.plan("gates_t3")
    assert len(fits) == len(set(fits)) == 8 and {f[0] for f in fits} == {"T3_g0"}
    assert {f[1:3] for f in fits} == GATE_ARMS and {f[3] for f in fits} == {0, 1} and all(f[4] is True for f in fits)
    assert not {f[1] for f in fits} & {"rgcn", "rgat", "gat", "sage"}
    assert {f[0] for f in B.plan("gates")} == {"T1_g0", "T2_g0"} and len(B.plan("gates")) == 16
    assert {f[0].split("_")[0] for f in B.plan("full")} == {"T3", "T3p"} and len(B.plan("full")) == 400
    assert probe.GATE_CELLS == ("T1_g0", "T2_g0")


def test_no_graph_baseline_in_gates_t3(monkeypatch, tmp_path):
    for name in ("fit_graph", "fit_lgbm"):
        monkeypatch.setattr(P, name, lambda *a, **k: pytest.fail("a fit started"))
    for model in B.FORBIDDEN_IN_GATES:
        with pytest.raises(ValueError, match="not a gate fit"):
            B.run_fit("T3_g0", model, "real", 0, tmp_path / "f.json", "cpu")
    monkeypatch.setattr(B, "GATE_ARMS", B.GATE_ARMS + (("rgat", "real"),))
    with pytest.raises(AssertionError, match="only SHARE"):
        B.plan("gates_t3")


def write(folder, records):
    folder.mkdir(parents=True, exist_ok=True)
    for k, r in records.items():
        (folder / f"{k}.json").write_text(json.dumps(r))


def contents(root):
    return {str(f.relative_to(root)): (f.read_bytes(), f.stat().st_mtime_ns) for f in Path(root).rglob("*") if f.is_file()}


def test_batch_never_replaces_a_record_without_the_flag(tmp_path, monkeypatch, capsys):
    """Through the command line: T1/T2 records and one finished T3 record are there before the T3 batch."""
    R, _ = made_up()
    done = "T3_g0__share__real__s0__map1"
    write(tmp_path / "gates", {k: dict(r, device="cuda") for k, r in R.items() if not k.startswith("T3") or k == done})
    before, ran = contents(tmp_path), []

    def spawn(f, out, device):
        ran.append(P.key(*f))
        write(out, {P.key(*f): dict(val_metric=0.5, device=P.fit_device(f, device))})
        return 0

    real = B.run_gates
    monkeypatch.setattr(B, "run_gates", lambda *a, **k: real(*a, **dict(k, out_root=tmp_path, spawn_fit=spawn)))
    batch = ["batch", "--plan", "gates_t3", "--device", "cuda"]
    keys = [P.key(*f) for f in B.plan("gates_t3")]
    # the LightGBM records of the made-up T1/T2 sets do not matter here: this plan never looks at them
    assert B.main(batch) == 0 and ran == [k for k in keys if k != done]
    assert f"{done} has a record: kept, not run" in capsys.readouterr().out
    assert {k: v for k, v in contents(tmp_path).items() if k in before} == before
    ran.clear()
    after = contents(tmp_path)
    assert B.main(batch) == 0 and ran == [] and contents(tmp_path) == after
    assert B.main(batch + ["--overwrite"]) == 0 and ran == keys
    now = contents(tmp_path)
    assert all(now[k] == v for k, v in before.items() if "/T3" not in k)
    ran.clear()
    with pytest.raises(SystemExit):  # T1 and T2: not even with the flag
        B.main(["batch", "--plan", "gates", "--device", "cuda", "--overwrite"])
    with pytest.raises(ValueError, match="never overwritten"):
        B.run_gates("cuda", name="gates", overwrite=True)
    assert ran == [] and contents(tmp_path) == now


def test_the_help_text_says_records_are_kept(capsys):
    with pytest.raises(SystemExit):
        B.main(["batch", "--help"])
    text = " ".join(capsys.readouterr().out.split())
    assert "A fit whose record exists is skipped and its record is kept; only --overwrite replaces it." in text


def test_oracle_writes_only_the_missing_record(tmp_path, monkeypatch):
    _, O = made_up(cells=("T1_g0", "T2_g0"))
    write(tmp_path / "oracle", O)
    before, asked = contents(tmp_path), []

    def oracles(c):
        asked.append(c)
        return dict(cell=c, oracle_val_nmae=0.6, row_oracle_val_nmae=0.6, mean_val_nmae=0.85)

    monkeypatch.setattr(B, "OUT", tmp_path)
    monkeypatch.setattr(B, "oracles", oracles)
    assert B.main(["oracle"]) == B.main(["oracle"]) == 0 and asked == ["T3_g0", "T3p_g0"]
    now = contents(tmp_path)
    assert set(now) - set(before) == {"oracle/T3_g0.json", "oracle/T3p_g0.json"} and all(now[k] == v for k, v in before.items())


# ---- the gate table --------------------------------------------------------------------------------------------
def t1_fixture():
    """T1's reported gate numbers. The two seeds are placed so that their mean and SD are the reported ones; the
    LightGBM value was not in the report's numbers and is set to the mean predictor's."""
    R, O = made_up()
    levels = {("share", "real"): (0.7301, 0.0193), ("share", "shuffled_cohort"): (0.8342, 0.002),
              ("share", "none"): (0.8557, 0.0), ("lgbm_snapshot", "tabular"): (0.8557, 0.0)}
    for arm, (mean, sd) in levels.items():
        for s, sign in ((0, -1), (1, 1)):
            R[P.key("T1_g0", *arm, s, True)]["val_metric"] = mean + sign * sd / 2**0.5
    O["T1_g0"].update(oracle_val_nmae=0.5951, row_oracle_val_nmae=0.5951, mean_val_nmae=0.8557)
    return R, O


def test_the_t1_row_has_the_reported_numbers():
    R, O = t1_fixture()
    x = G.evaluate_gates(R, O)["T1_g0"]
    assert (x["none"] - x["real"]) / x["gap"] == pytest.approx(0.482, abs=5e-4)
    assert x["real_sd"] == pytest.approx(0.0193) and x["delta"] == pytest.approx(0.02606)
    assert x["sdd"] == pytest.approx(2.8 * 2**0.5 * 0.0193 / 6**0.5)
    assert {k for k, v in x["gates"].items() if not v} == {"G5", "G6"}
    text = G.gate_report(G.evaluate_gates(R, O))
    assert "| T1_g0 | 0.5951 | 0.5951 | 0.8557 | 0.7301 (0.0193) | 0.8342 (0.0020) | 0.8557 | 0.8557 | 0.0261 | 0.0312 |" in text
    assert "**T1_g0: DROPPED, fails G5, G6** (G1 0.261, G2 0.000, G5 0.482)" in text


@pytest.mark.parametrize("seed", [None, *range(10)])
def test_the_t1_and_t2_rows_are_those_of_the_gate_commit(base_gates, seed):
    """The same T1/T2 records through the code the gates ran on and through this one, T3 added: same numbers, same text."""
    R, O = t1_fixture() if seed is None else made_up(seed)
    old = base_gates.evaluate_gates({k: r for k, r in R.items() if not k.startswith("T3")}, {c: O[c] for c in ("T1_g0", "T2_g0")})
    new = G.evaluate_gates(R, O)
    assert list(old) == ["T1_g0", "T2_g0"] and list(new) == ["T1_g0", "T2_g0", "T3_g0", "T3p_g0"]
    assert {c: new[c] for c in old} == old
    old_lines, new_lines = base_gates.gate_report(old).splitlines(), G.gate_report(new).splitlines()
    assert [s for s in new_lines if "T3_g0" not in s and "T3p_g0" not in s] == old_lines and len(new_lines) == len(old_lines) + 4


def test_the_report_file_has_three_rows_and_names_missing_t3_records(tmp_path):
    R, O = t1_fixture()
    for k, r in R.items():
        r["git_commit"] = ("b" if k.startswith("T3") else "a") * 40
    write(tmp_path / "gates", R), write(tmp_path / "oracle", O)
    before = contents(tmp_path)
    G.write_report(tmp_path / "gates", tmp_path / "oracle", tmp_path / "r.md")
    text = (tmp_path / "r.md").read_text()
    assert [s.split(" | ")[0] for s in text.splitlines() if s.startswith("| T")] == ["| T1_g0", "| T2_g0", "| T3_g0", "| T3p_g0"]
    assert f"T1_g0: {'a' * 40} (tree: clean)" in text and f"T3_g0: {'b' * 40} (tree: clean)" in text
    assert {k: v for k, v in contents(tmp_path).items() if k != "r.md"} == before
    with pytest.raises(ValueError, match="gate records missing: T3_g0__share__real__s1__map1$"):
        G.evaluate_gates({k: r for k, r in R.items() if k != "T3_g0__share__real__s1__map1"}, O)
