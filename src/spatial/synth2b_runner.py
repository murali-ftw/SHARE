"""Synth2b (T1: R = 100, T2: R = 300; the C1 rule with thin relations): design, oracles and the validation gates.
Follow-up to synth2, whose runner, constants and records are not changed. No test split anywhere here.

    python -m spatial.synth2b_runner oracle                                 # T1_g0 and T2_g0 -> runs/synth2b/oracle/
    python -m spatial.synth2b_runner batch --plan gates --device cuda [--dry-run] [--past-checkpoint]
    python -m spatial.synth2b_runner gates                                  # table -> reports/synth2b_gates.md (no fits)
    python -m spatial.synth2b_runner batch --plan full --dry-run            # the 400-fit design and its time formula

The gates fit SHARE (real, cohort-shuffled, no edges) and LightGBM snapshot, never RGCN, RGAT, GAT or GraphSAGE. The full
design is only listed here: the main run needs its own locked runner, addendum and lock. Seconds and memory of T1 and
T2: spatial.synth2b_probe. Fits reuse synth2_runner.fit_graph and fit_lgbm, so their settings are synth2's. SHARE runs with
the edge-wise layers of spatial.synth2b_layers (same function; the dense ones do not fit the GPU at R = 100 or 300).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from . import synth2_runner as P

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "runs" / "synth2b"
REPORT = REPO / "reports" / "synth2b_gates.md"
# ---- the design (400 fits)
CELLS = ("T1", "T2")  # = synth2.SYNTH2B_CELLS, which this module must not import (torch)
RELATIONS = {"T1": 100, "T2": 300}
DELTA: dict[str, float] = {}  # PLACEHOLDER: the owner sets one margin per kept cell from the gate table, before the lock
FULL_ARMS = P.FULL_ARMS
FULL_GEN_SEEDS, FULL_MODEL_SEEDS = tuple(range(10)), (0, 1)
GATE_ARMS = tuple(("share", m) for m in P.MODES) + (("lgbm_snapshot", "tabular"),)
FORBIDDEN_IN_GATES = ("rgcn", "rgat", "gat", "sage")
TYPICAL_GATE_HOURS = 1.0  # a guess until the probe has run; the gate batch pauses at twice this

TIME_FORMULA = """\
Time estimate (fill in from the probe and the gate records; nothing below is measured on T1 or T2 yet)
  hours = sum over cells c and arms a of 20 x seconds(c, a) / 3600        (20 = 10 generator x 2 model seeds)
  graph arm:     seconds(c, a) = setup(c) + E(a) x [epoch(c, a) + eval(c, a)] + eval(c, a)      (last term: test split)
    epoch, eval  SHARE real and shuffled, RGAT: the probe's second epoch and second eval
                 RGCN, GAT, GraphSAGE (not probed): SHARE's value x 0.72, 0.33, 0.31 (synth2 seconds per epoch)
                 SHARE no edges: seconds_train and seconds_val in its gate records
    setup        seconds_load_and_build in the gate records, plus about 5 s of process start (a guess)
    E            synth2's mean epochs: SHARE real 16.6, shuffled 20.8, no edges 8.1, RGCN 10.6, RGAT 16.4, GAT 14.8,
                 GraphSAGE 14.8; use E = 50 for an upper bound (the epoch cap)
  LightGBM arm:  snapshot: wall_seconds in its gate records
                 mean and rich aggregates (not probed): synth2's 9.0 s and 15.4 s x R / 30, a guess: the number of
                 columns grows with R (T2, rich: 9,902 columns), so time one fit of each before the main run"""


def cell_name(cell_id: str, g: int) -> str:
    return f"{cell_id}_g{g}"


GATE_CELLS = tuple(cell_name(c, 0) for c in CELLS)


def plan(name: str) -> list[tuple]:
    """(cell, model, mode, model seed, shared map). The map is on in every cell."""
    if name == "gates":
        fits = [(c, model, mode, s, True) for c in GATE_CELLS for model, mode in GATE_ARMS for s in FULL_MODEL_SEEDS]
        assert not {f[1] for f in fits} & set(FORBIDDEN_IN_GATES), "only SHARE and LightGBM snapshot run in the gates"
        return fits
    if name == "full":  # one generator seed after the other
        return [(cell_name(c, g), model, mode, s, True) for g in FULL_GEN_SEEDS for s in FULL_MODEL_SEEDS
                for c in CELLS for model, mode in FULL_ARMS]
    raise ValueError(name)


# ---- validation only -------------------------------------------------------------------------------------------
def oracles(cell: str, sampler_seed: int = 0) -> dict:
    """synth2_runner.oracles, copied because that one refuses every cell outside synth2's design (a test compares the
    two on a toy C1 graph)."""
    from . import synth2

    if cell not in GATE_CELLS:
        raise ValueError(f"{cell} is not a gate cell of synth2b {GATE_CELLS}")
    return dict(_oracles(synth2.cell_from_name(cell), sampler_seed), cell=cell)


def _oracles(c, sampler_seed: int = 0) -> dict:
    from . import synth2
    from .data import evaluate_split, labels, seed_arrays
    from .graph import build_graph
    from .sampling import TemporalNeighborSampler

    ds, task = synth2.make(c)
    w, g = ds.world, build_graph(task.get_db())
    y_tr, va = labels(task, task.get_table("train").df), task.get_table("val").df
    y_va, node = labels(task, va), va["node_id"].to_numpy()
    ev = lambda p: evaluate_split(task, np.asarray(p, dtype=float), "val")["nmae"]
    ids, t, _ = seed_arrays(g, task, "val")
    sub = TemporalNeighborSampler(g, [10]).sample("nodes", ids, t, np.random.default_rng(10_000 + sampler_seed))
    tables = [f"rel_{r + 1}" for r in range(c.R)]
    group = np.concatenate([sub.node_seed[n] for n in tables])
    rows = np.concatenate([sub.node_gid[n] + w.offset[r] for r, n in enumerate(tables)])  # gid = row_id = position
    signal = w.signal(synth2.T_VAL)[node]
    return dict(cell=c.name, data=task.describe(), nmae_std=task.nmae_std,
                target_sd_train_period=float(np.std(y_tr, ddof=1)), target_sd_val_period=float(np.std(y_va, ddof=1)),
                oracle_val_nmae=ev(signal), mean_val_nmae=ev(np.full(len(va), y_tr.mean())),
                row_oracle_val_nmae=ev(w.rule(group, rows, len(ids)) / w.scale),
                oracle_signal_share_val=float(np.var(signal) / np.var(y_va)),
                rows_seen_share=len(rows) / len(w.rows_until(synth2.T_VAL)[1]),
                rows_per_relation=dict(min=int(w.n_rows.min()), max=int(w.n_rows.max())))


def run_fit(cell: str, model: str, mode: str, seed: int, out: Path, device: str) -> dict:
    """One gate fit in this process; nothing outside the gate plan."""
    fit = (cell, model, mode, seed, True)
    if fit not in plan("gates"):
        raise ValueError(f"{P.key(*fit)} is not a gate fit of synth2b (SHARE and LightGBM snapshot, generator seed 0)")
    if device != P.fit_device(fit, device):
        raise ValueError(f"{model} runs on the CPU only")
    from .code_version import code_version

    t0, pred = time.time(), Path(out).with_suffix(".npz")
    if model in P.LGBM_MODELS:
        rec = P.fit_lgbm(cell, model, seed, pred)
    else:
        from .synth2b_layers import LAYER_IMPL, edgewise_layers

        with edgewise_layers():
            rec = dict(P.fit_graph(cell, model, mode, seed, True, pred, device), layer_impl=LAYER_IMPL)
    if "git_commit" not in rec:  # LightGBM; train.fit has already stored it for SHARE
        rec.update(code_version())
    rec.update(cell=cell, shared_map=True, wall_seconds=round(time.time() - t0, 2))
    P.write_json(out, rec)
    return rec


def spawn(fit: tuple, out_dir: Path, device: str) -> int:
    cell, model, mode, seed, _ = fit
    cmd = [sys.executable, "-m", "spatial.synth2b_runner", "fit", "--cell", cell, "--model", model, "--mode", mode,
           "--seed", str(seed), "--out", str(out_dir / f"{P.key(*fit)}.json"), "--device", P.fit_device(fit, device)]
    with open(out_dir / f"{P.key(*fit)}.log", "w") as log:
        return subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=dict(os.environ, PYTHONPATH=str(REPO / "src")),
                              cwd=str(REPO)).returncode


def show_plan(name: str, out_root: Path = OUT, log=print) -> int:
    fits = plan(name)
    for f in fits:
        log(f"  {'done  ' if (out_root / name / f'{P.key(*f)}.json').exists() else 'to run'} {P.key(*f)}")
    if name == "full":
        log(f"{len(CELLS)} cells x {len(FULL_ARMS)} arms x {len(FULL_GEN_SEEDS)} generator seeds x "
            f"{len(FULL_MODEL_SEEDS)} model seeds = {len(fits)} fits (before any cell is dropped at the gates)")
        log(TIME_FORMULA)
    else:
        log(f"{name}: {len(fits)} fits")
    return 0


def run_gates(device: str, log=print, spawn_fit=spawn, now=time.time, past_checkpoint=False, out_root: Path = OUT) -> int:
    """The gate batch: synth2_runner.run_batch on this module's plan. Resumes; stops at the first failed fit."""
    out_dir, fits = Path(out_root) / "gates", plan("gates")
    out_dir.mkdir(parents=True, exist_ok=True)
    log(f"gates: {len(fits)} fits")
    start, limit_h = now(), P.CHECKPOINT_FACTOR * TYPICAL_GATE_HOURS
    for i, f in enumerate(fits):
        k = P.key(*f)
        path = out_dir / f"{k}.json"
        if path.exists():
            made_on = json.loads(path.read_text())["device"]
            if made_on != P.fit_device(f, device):
                log(f"{k} was made on {made_on}, this batch asks for {P.fit_device(f, device)}: not mixing devices")
                return P.EXIT_DEVICE
            continue
        if now() - start > limit_h * 3600 and not past_checkpoint:
            log(f"CHECKPOINT: more than {limit_h:.1f} h (2 x typical); rerun with --past-checkpoint to continue")
            return P.EXIT_CHECKPOINT
        if shutil.disk_usage(REPO).free / 2**30 < 20:
            log("free disk below 20 GB: stop")
            return P.EXIT_DISK
        t = now()
        rc = spawn_fit(f, out_dir, device)
        if rc != 0:
            log(f"FAILED {k} (exit {rc}); see {out_dir / (k + '.log')}")
            return P.EXIT_FAILED
        rec = json.loads(path.read_text())
        log(f"[{i + 1}/{len(fits)}] {k} val={rec['val_metric']:.4f} {now() - t:.0f}s rss={rec.get('peak_rss_gb')}")
        if (rec.get("peak_rss_gb") or 0) > P.MEMORY_STOP_GB:
            log(f"peak memory above {P.MEMORY_STOP_GB:.0f} GB: stop")
            return P.EXIT_MEMORY
    log("GATES_DONE")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    f = sp.add_parser("fit", help="one gate fit; used by the batch")
    f.add_argument("--cell", required=True, choices=GATE_CELLS)
    f.add_argument("--model", required=True, choices=sorted({m for m, _ in GATE_ARMS}))
    f.add_argument("--mode", required=True, choices=sorted({m for _, m in GATE_ARMS}))
    f.add_argument("--seed", type=int, required=True, choices=FULL_MODEL_SEEDS)
    f.add_argument("--device", required=True, choices=P.DEVICES)
    f.add_argument("--out", required=True)
    sp.add_parser("oracle")
    b = sp.add_parser("batch")
    b.add_argument("--plan", required=True, choices=("gates", "full"))
    b.add_argument("--dry-run", action="store_true")
    b.add_argument("--past-checkpoint", action="store_true")
    b.add_argument("--device", choices=P.DEVICES, help="device of the SHARE fits (required to run)")
    sp.add_parser("gates")
    a = ap.parse_args(argv)
    if a.cmd == "fit":
        run_fit(a.cell, a.model, a.mode, a.seed, Path(a.out), a.device)
        return 0
    if a.cmd == "oracle":
        for c in GATE_CELLS:
            o = oracles(c)
            P.write_json(OUT / "oracle" / f"{c}.json", o)
            print(f"{c}: oracle {o['oracle_val_nmae']:.4f}, row-oracle {o['row_oracle_val_nmae']:.4f}, mean-pred "
                  f"{o['mean_val_nmae']:.4f}; wrote {OUT / 'oracle' / f'{c}.json'}")
        return 0
    if a.cmd == "gates":
        from .synth2b_gates import write_report

        print(write_report(OUT / "gates", OUT / "oracle", REPORT))
        return 0
    if a.dry_run:
        return show_plan(a.plan, OUT)
    if a.plan == "full":
        ap.error("the full design is only listed here (--dry-run): it needs its own addendum, lock and locked runner")
    if a.device is None:
        ap.error("give --device cuda (or cpu)")
    return run_gates(a.device, log=lambda s: print(s, flush=True), past_checkpoint=a.past_checkpoint)


if __name__ == "__main__":
    sys.exit(main())
