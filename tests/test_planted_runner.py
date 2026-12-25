"""Planted runner: plans, keys, and that it never asks for test evaluation."""
import inspect

from spatial import planted, planted_runner as P


def test_plans_have_the_expected_sizes():
    assert len(P.plan("gates1")) == 5 * 3 * 2
    assert len(P.plan("diag1")) == 2 * 4 * 2 * 2
    assert len(P.plan("timing1")) == 7


def test_keys_are_unique_and_cells_parse():
    for name in ("gates1", "diag1", "timing1"):
        fits = P.plan(name)
        assert len({P.key(*f) for f in fits}) == len(fits)
        for f in fits:
            c = planted.cell_from_name(f[0])
            assert c.R == P.R_GRID and c.gen_seed == 0


def test_graph_settings_are_depth_2_and_carry_the_flag():
    s = P.graph_settings(True)
    assert s["n_layers"] == 2 and s["fanouts"] == [10, 10] and s["shared_relation_feature_map"] is True
    assert P.graph_settings(False)["shared_relation_feature_map"] is False


def test_runner_never_requests_test_evaluation():
    src = inspect.getsource(P)
    assert "with_test=True" not in src and "test_seed_arrays" not in src and "evaluate_test" not in src


import json as _json

import pytest

from spatial import planted_gates as G


def test_new_plans():
    assert len(P.plan("gates2")) == 5 * 3 * 2 + 5 * 2
    assert sum(f[1] == "lgbm_snapshot" for f in P.plan("gates2")) == 10
    assert [f[1:4] for f in P.plan("timing_rgat")] == [("rgat", "real", s) for s in (0, 1, 2)]


def _fake_spawn(times, clock):
    def spawn(f, out_dir):
        clock[0] += times
        (out_dir / f"{P.key(*f)}.json").write_text(_json.dumps(dict(val_metric=0.5, peak_rss_gb=1.0)))
        return 0
    return spawn


def test_gate_rerun_waits_for_the_sweep(tmp_path):
    rc = P.run_batch("gates2", out_root=tmp_path, log=lambda s: None, sweep_done=lambda: False,
                     lock_present=lambda: False, spawn_fit=_fake_spawn(1, [0]))
    assert rc == P.EXIT_SWEEP_RUNNING and not list((tmp_path / "gates2").glob("*.json"))


def test_pause_when_lock_sweep_exists_and_sweep_incomplete(tmp_path):
    rc = P.run_batch("timing_rgat", out_root=tmp_path, log=lambda s: None, sweep_done=lambda: False,
                     lock_present=lambda: True, spawn_fit=_fake_spawn(1, [0]))
    assert rc == P.EXIT_LOCK_SWEEP and not list((tmp_path / "timing_rgat").glob("*.json"))


def test_checkpoint_at_twice_typical(tmp_path):
    clock = [0.0]
    per_fit = 1.5 * P.TYPICAL_HOURS["timing_rgat"] * 3600  # each fake fit takes 1.5 x the batch's typical time
    kw = dict(out_root=tmp_path, log=lambda s: None, sweep_done=lambda: True, lock_present=lambda: False,
              now=lambda: clock[0])
    rc = P.run_batch("timing_rgat", spawn_fit=_fake_spawn(per_fit, clock), **kw)
    assert rc == P.EXIT_CHECKPOINT  # before the 3rd fit, elapsed 3.0 x typical > 2 x typical
    assert len(list((tmp_path / "timing_rgat").glob("*.json"))) == 2
    assert P.run_batch("timing_rgat", spawn_fit=_fake_spawn(per_fit, clock), past_checkpoint=True, **kw) == 0


def test_sweep_complete_reads_the_done_markers(tmp_path):
    (tmp_path / "runs" / "sweep").mkdir(parents=True)
    (tmp_path / "runs" / "sweep_part1.log").write_text("...\nPART_1_DONE\n")
    assert not P.sweep_complete(tmp_path)
    (tmp_path / "runs" / "sweep_part2.log").write_text("PART_2_DONE\n")
    assert P.sweep_complete(tmp_path)


def _records(lgbm_null=0.788, lgbm_signal=0.88):
    R, O = {}, {}
    for c in G.SIGNAL + (G.NULL,):
        null = c == G.NULL
        vals = dict(real=0.788 if null else 0.67, shuffled_cohort=0.788 if null else 0.79, none=0.788 if null else 0.88)
        for mode, v in vals.items():
            for s in (0, 1):
                R[f"{c}__share__{mode}__s{s}__map1"] = dict(val_metric=v + 0.001 * s)
        for s in (0, 1):
            R[f"{c}__lgbm_snapshot__tabular__s{s}__map1"] = dict(val_metric=lgbm_null if null else lgbm_signal)
        O[c] = dict(oracle_val_nmae=0.788 if null else 0.56, row_oracle_val_nmae=0.788 if null else 0.56,
                    mean_val_nmae=0.788 if null else 0.89)
    return R, O


def test_gates_pass_and_null_tolerance_is_the_smallest_signal_delta():
    res = G.evaluate_gates(*_records())
    assert res["all_pass"]
    assert res["null_tolerance"] == pytest.approx(min(res["cells"][c]["delta"] for c in G.SIGNAL))
    assert res["cells"][G.NULL]["delta"] == res["null_tolerance"]


def test_g7_fails_when_lgbm_snapshot_beats_the_mean_by_more_than_delta():
    res = G.evaluate_gates(*_records(lgbm_signal=0.75))
    assert not res["all_pass"]
    assert all(not res["cells"][c]["gates"]["G7"] for c in G.SIGNAL)
    res = G.evaluate_gates(*_records(lgbm_null=0.70))
    assert not res["cells"][G.NULL]["gates"]["G7"]
