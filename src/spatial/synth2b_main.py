"""Locked runner of synth2b (prereg/addendum_synth2b.md): T3 and T3p, 400 fits. Mirrors synth2_main; the PID file,
failure log, --reopen and clock are planted_main's.

    PYTHONPATH=src python -m spatial.synth2b_main --plan timing --device cuda   # before the lock: seconds only
    PYTHONPATH=src python -m spatial.synth2b_main --device cuda                 # the main run: start or resume
    PYTHONPATH=src python -m spatial.synth2b_main --list | --dry-run            # the design / what is left, run nothing
    PYTHONPATH=src python -m spatial.synth2b_main --reopen KEY ...              # let the next run retry failed fits

Start conditions of the main run, checked by the parent and again by every fit process before any data is read: those
of synth2_main (real .git, clean tree, the lock holds the sha256 of the committed addendum, X is an ancestor of HEAD and
X..HEAD touches only prereg/) for prereg/LOCK_synth2b; the lock file reads "<sha256>  prereg/addendum_synth2b.md"; the
addendum has exactly one line starting with "Code commit:"; DELTA is set for exactly the cells of the design; no other
batch is alive. Every graph fit runs inside synth2b_layers.edgewise_layers(), as the gate fits did.

Records go to runs/synth2b_main/. Failures, exit codes and --reopen work as in planted_main. Logs and output never show
a test metric.

The timing plan needs no lock and never reaches the test split. It fits baselines that the gates left out, so it keeps
seconds, memory and parameter counts only: the validation metric of its graph fits is not computed, and no loss, metric
or prediction is printed or saved. Records go to runs/synth2b/timing/.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import psutil

from . import planted_main as PM
from . import synth2_main as M2
from . import synth2_runner as P
from . import synth2b_runner as B
from .code_version import code_version
from .lock import LockSpec, TestSplitLocked
from .planted_main import (EXIT_CHECKPOINT, EXIT_DISK, EXIT_FAILURES, FAILURES_FILE, MECH_MODELS, PidFile, _check_record,
                           _failed, _log, _own_pids, _started, refuse_if_running)
from .runner import EXIT_MEMORY_STOP, EXIT_REFUSED, MIN_FREE_DISK_GB, RunRefused, free_disk_gb, preflight

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "runs" / "synth2b_main"
TIMING_OUT = B.OUT / "timing"
LOCK = LockSpec("prereg/addendum_synth2b.md", "prereg/LOCK_synth2b")  # = synth2.required_lock of T3 and T3p (tested)
LAYER_IMPL = "edgewise (spatial.synth2b_layers)"  # = synth2b_layers.LAYER_IMPL, which this module must not import (torch)
ARM = M2.ARM
# The owner sets this from the timing plan, before the lock. The run pauses at CHECKPOINT_FACTOR (2) times this.
TYPICAL_HOURS = 3.0


def design() -> dict[str, tuple]:
    """{key: (cell, model, mode, model seed, shared map)}, one generator seed after the other."""
    return {P.key(*f): f for f in B.plan("full")}


def describe(fit: tuple) -> dict:
    """The design fields of a record."""
    cell, model, mode, seed, shared = fit
    cell_id, g = cell.rsplit("_g", 1)
    if cell_id not in B.FULL_CELLS:
        raise ValueError(f"{cell} is not a cell of the synth2b main design {B.FULL_CELLS}")
    return dict(cell=cell, cell_id=cell_id, gen_seed=int(g), arm=ARM[(model, mode)], model_seed=seed, shared_map=shared)


# ---- start conditions ------------------------------------------------------------------------------------------
def pinned(root: Path = REPO) -> dict:
    """Code commit X and addendum sha256 of a valid lock, or TestSplitLocked / RunRefused."""
    from . import lock

    digest = lock.check_unlocked(root, LOCK)
    words = (Path(root) / LOCK.lockfile).read_text().split()
    if words != [digest, LOCK.addendum]:
        raise TestSplitLocked(f"test split locked: {LOCK.lockfile} must read '<sha256>  {LOCK.addendum}'")
    lines = re.findall(r"^Code commit:.*$", (Path(root) / LOCK.addendum).read_text(), re.M)
    m = re.fullmatch(r"Code commit: ([0-9a-f]{40})\s*", lines[0]) if len(lines) == 1 else None
    if m is None:
        raise RunRefused(f"{LOCK.addendum} must contain exactly one line 'Code commit: <40-hex sha>' (found {len(lines)} "
                         "lines that start with 'Code commit:')")
    return dict(code_commit=m.group(1), addendum_sha256=digest)


def start_check(root: Path = REPO) -> dict:
    """HEAD, code commit X and addendum sha256, or RunRefused / TestSplitLocked."""
    if not (Path(root) / ".git").exists():
        raise RunRefused("the main run needs a real git clone: no .git here (a COMMIT file is not enough)")
    v = code_version(root)
    if v["tree_state"] != "clean":
        raise RunRefused(f"code version is {v['git_commit']} ({v['tree_state']}); the main run needs a clean commit")
    pin = pinned(root)
    pre = preflight(root, LOCK)
    assert pin == {k: pre[k] for k in pin}
    if set(B.DELTA) != set(B.FULL_CELLS) or not all(d > 0 for d in B.DELTA.values()):
        raise RunRefused("synth2b_runner.DELTA must hold a positive margin for exactly the cells of the design before any "
                         "test number exists")
    return pre


def _is_batch(argv: list[str]) -> bool:
    if M2._is_batch(argv):
        return True
    for i, (flag, mod) in enumerate(zip(argv, argv[1:])):
        rest = argv[i + 2:]
        if flag == "-m" and "--dry-run" not in rest and (
                (mod == "spatial.synth2b_main" and "--list" not in rest) or mod == "spatial.synth2b_probe"
                or (mod == "spatial.synth2b_runner" and "batch" in rest)):
            return True
    return False


def other_batches() -> list[str]:
    own = _own_pids()
    return [f"pid {p.pid}: {' '.join(p.info['cmdline'])}" for p in psutil.process_iter(["pid", "cmdline"])
            if p.pid not in own and _is_batch(p.info["cmdline"] or [])]


# ---- one fit (own process) -------------------------------------------------------------------------------------
def fit_graph(fit: tuple, out: Path, device: str) -> dict:
    from . import synth2, synth2b_layers, train

    # Only LOCK opens test evaluation in this process; train.py itself is not edited. train.fit reads
    # PLANTED_TEST_LOCKS when it is given data=, TEST_LOCKS otherwise.
    train.TEST_LOCKS = train.PLANTED_TEST_LOCKS = (LOCK,)
    cell, model, mode, seed, shared = fit
    data = synth2.make(synth2.cell_from_name(cell))
    k = P.key(*fit)
    with synth2b_layers.edgewise_layers():
        rec = train.fit(data[1].name, model, mode, seed, settings=P.graph_settings(shared), with_test=True, log=_log,
                        pred_path=out / f"{k}.npz", test_lock=LOCK, data=data, device=device,
                        mech_path=out / f"{k}.mech.npz" if model in MECH_MODELS else None)
    return dict(rec, layer_impl=synth2b_layers.LAYER_IMPL)


def fit_lgbm(fit: tuple, out: Path, device: str) -> dict:
    assert device == "cpu"
    return P.fit_lgbm(fit[0], fit[1], fit[3], out / f"{P.key(*fit)}.npz", test_lock=LOCK)


def run_one(key: str, out: Path = OUT, device: str = "cpu", root: Path = REPO, fitters=None, running=other_batches) -> dict:
    """Re-check every start condition, run one fit in this process, write its record atomically."""
    fit = design()[key]
    if device != P.fit_device(fit, device):
        raise ValueError(f"{key} runs on the CPU only")
    pre = start_check(root)
    out = Path(out)
    refuse_if_running(out, running)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    fitters = fitters or dict(graph=fit_graph, lgbm=fit_lgbm)
    rec = fitters["lgbm" if fit[1] in P.LGBM_MODELS else "graph"](fit, out, device)
    for k in ("epochs_run", "peak_gpu_memory_gb", "layer_impl"):  # LightGBM has none of them; CPU fits no GPU memory
        rec.setdefault(k, None)
    rec.update(describe(fit), **pre, tree_state="clean", fit_key=key, wall_seconds=round(time.time() - t0, 2))
    _write(out / f"{key}.json", rec)
    return rec


def _write(path: Path, rec: dict) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(rec, indent=1, default=float))
    os.replace(tmp, path)


# ---- the loop (parent) -----------------------------------------------------------------------------------------
def _spawn(key: str, out: Path, device: str, flag: str = "--one") -> int:
    cmd = [sys.executable, "-m", "spatial.synth2b_main", flag, key, "--out", str(out), "--device", device]
    with open(out / f"{key}.log", "w") as log:
        return subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=dict(os.environ, PYTHONPATH=str(REPO / "src")),
                              cwd=str(REPO)).returncode


def _check(rec: dict, key: str, fit: tuple, device: str, pre: dict) -> None:
    _check_record(rec, key, device, pre)
    if fit[1] not in P.LGBM_MODELS and rec.get("layer_impl") != LAYER_IMPL:
        raise RunRefused(f"the record of {key} has layer_impl {rec.get('layer_impl')}, this run uses {LAYER_IMPL}")


def run_all(device: str, out: Path = OUT, root: Path = REPO, spawn=_spawn, log=print, now=time.time,
            past_checkpoint: bool = False, running=other_batches) -> int:
    out = Path(out)
    pre = start_check(root)
    fits = design()
    dev = {k: P.fit_device(f, device) for k, f in fits.items()}
    out.mkdir(parents=True, exist_ok=True)
    with PidFile(out, running):
        have = {k for k in fits if (out / f"{k}.json").exists()}
        for k in have:
            _check(json.loads((out / f"{k}.json").read_text()), k, fits[k], dev[k], pre)
        earlier = [k for k in _failed(out) if k not in have]
        todo = [k for k in fits if k not in have and k not in earlier]
        log(f"code commit {pre['code_commit']}, addendum sha256 {pre['addendum_sha256']}, graph fits on {device} "
            f"({LAYER_IMPL}), LightGBM on cpu")
        log(f"{len(have)} of {len(fits)} fits have records; {len(todo)} to run")
        for k in earlier:
            log(f"NOT RERUN (failed before, see {FAILURES_FILE}; --reopen to retry): {k}")
        limit_h = P.CHECKPOINT_FACTOR * TYPICAL_HOURS
        started, spent, failed = _started(out, now(), past_checkpoint), [], len(set(earlier))
        for i, k in enumerate(todo):
            elapsed_h = (now() - started) / 3600
            if elapsed_h > limit_h and not past_checkpoint:
                log(f"PAUSE: elapsed {elapsed_h:.2f} h > {limit_h:.1f} h (2 x typical); report, then rerun with "
                    "--past-checkpoint to continue. No setting changes.")
                return EXIT_CHECKPOINT
            free = free_disk_gb(out)
            if free < MIN_FREE_DISK_GB:
                log(f"STOP: free disk {free:.1f} GB < {MIN_FREE_DISK_GB:.0f} GB")
                return EXIT_DISK
            t0 = now()
            rc = spawn(k, out, dev[k])
            spent.append(now() - t0)
            if rc == EXIT_REFUSED:
                log(f"STOP: a start condition failed or the device cannot be used; see {k}.log")
                return EXIT_REFUSED
            if rc != 0 or not (out / f"{k}.json").exists():
                why = "memory stop (host or GPU out of memory)" if rc == EXIT_MEMORY_STOP else "fit failed"
                tail = (out / f"{k}.log").read_text(errors="replace")[-4000:] if (out / f"{k}.log").exists() else ""
                with open(out / FAILURES_FILE, "a") as fh:
                    fh.write(json.dumps(dict(fit=k, returncode=rc, reason=why, time=now(), log_tail=tail)) + "\n")
                failed += 1
                log(f"FAILED {k}: {why} (exit {rc}); see {k}.log")
                if rc == EXIT_MEMORY_STOP:
                    return EXIT_MEMORY_STOP
                continue
            eta = sum(spent) / len(spent) * (len(todo) - i - 1) / 3600
            log(f"[{len(have) + i + 1}/{len(fits)}] {k} {spent[-1]:.0f} s; remaining about {eta:.1f} h")
        if failed:
            log(f"FINISHED WITH {failed} FAILED FITS; see {out / FAILURES_FILE}")
            return EXIT_FAILURES
        log("ALL_DONE")
        return 0


# ---- the timing plan: seconds only -----------------------------------------------------------------------------
TIMING_EPOCHS = 3  # cap; the first epoch includes warm-up, so the projection uses the later ones
TIMING_FIELDS = ("task", "model", "mode", "seed", "settings", "device", "gpu_name", "torch_version", "n_features",
                 "n_params", "seconds_load_and_build", "seconds_total", "peak_rss_gb", "peak_gpu_memory_gb")
# mean epochs per fit in synth2 (reports/synth2_results.md): R = 30, so a guess for R = 60
SYNTH2_EPOCHS = {"rgcn": 10.6, "rgat": 16.4, "gat": 14.8, "sage": 14.8}
PROCESS_START_S = 5.0  # a guess: imports and CUDA start, not in seconds_total


def timing_plan() -> dict[str, tuple]:
    graph = [("T3_g0", m, "real", 0, True) for m in ("share", "rgcn", "rgat", "gat", "sage")]
    lgbm = [(B.cell_name(c, 0), m, "tabular", 0, True) for c in B.FULL_CELLS for m in ("lgbm_snapshot_agg", P.RICH)]
    return {P.key(*f): f for f in graph + lgbm}


def time_one(key: str, out: Path = TIMING_OUT, device: str = "cpu") -> dict:
    """One timing fit in this process. Only TIMING_FIELDS and the seconds per epoch leave this function."""
    fit = timing_plan()[key]
    if device != P.fit_device(fit, device):
        raise ValueError(f"{key} runs on the CPU only")
    cell, model, mode, seed, shared = fit
    if model in P.LGBM_MODELS:
        rec, extra = P.fit_lgbm(cell, model, seed), {}
    else:
        from . import synth2, synth2b_layers, train

        data, real = synth2.make(synth2.cell_from_name(cell)), train.evaluate_split
        train.evaluate_split = lambda task, pred, split: {train.official_metric(task): 0.0}  # no metric is computed
        try:
            with synth2b_layers.edgewise_layers():
                rec = train.fit(data[1].name, model, mode, seed, max_epochs=TIMING_EPOCHS, settings=P.graph_settings(shared),
                                log=lambda s: None, data=data, device=device)
        finally:
            train.evaluate_split = real
        extra = dict(layer_impl=synth2b_layers.LAYER_IMPL, seconds_per_epoch=[e["seconds_train"] for e in rec["epochs"]],
                     seconds_per_eval=[e["seconds_val"] for e in rec["epochs"]])
    rec = {**{k: rec.get(k) for k in TIMING_FIELDS}, **extra, **code_version(), "cell": cell, "timing_only": True}
    _write(Path(out) / f"{key}.json", rec)
    return rec


def _read(folder: Path) -> dict[str, dict]:
    return {f.stem: json.loads(f.read_text()) for f in sorted(Path(folder).glob("*.json"))}


def project(timing: dict[str, dict], gates: dict[str, dict]) -> dict:
    """Seconds per fit and arm, and the hours of the full design. Reads seconds only."""
    n, rows = len(B.FULL_GEN_SEEDS) * len(B.FULL_MODEL_SEEDS), []
    for c in B.FULL_CELLS:
        for model, mode in B.FULL_ARMS:
            if model in P.LGBM_MODELS and model != "lgbm_snapshot":
                s = high = timing[P.key(B.cell_name(c, 0), model, mode, 0, True)]["seconds_total"] + PROCESS_START_S
                source = "timing"
            elif (model, mode) in B.GATE_ARMS:
                s = high = PROCESS_START_S + float(np.mean([gates[P.key(B.cell_name(c, 0), model, mode, m, True)]["wall_seconds"]
                                                            for m in B.FULL_MODEL_SEEDS]))
                source = "gate records"
            else:
                r = timing[P.key("T3_g0", model, mode, 0, True)]
                epoch, ev = (float(np.mean(r[k][1:] or r[k])) for k in ("seconds_per_epoch", "seconds_per_eval"))
                last = ev * (2 if model in MECH_MODELS else 1)  # the test split, and the mechanism pass of RGAT
                s, high = (PROCESS_START_S + r["seconds_load_and_build"] + e * (epoch + ev) + last for e in (SYNTH2_EPOCHS[model], 50))
                source = f"timing on T3, {SYNTH2_EPOCHS[model]} epochs"
            rows.append(dict(cell=c, arm=ARM[(model, mode)], seconds=s, high=high, source=source))
    return dict(rows=rows, hours=n * sum(r["seconds"] for r in rows) / 3600, hours_at_the_cap=n * sum(r["high"] for r in rows) / 3600)


def timing_report(out: Path = TIMING_OUT, gates: Path = B.OUT / "gates", log=print) -> None:
    T = {k: r for k, r in _read(out).items() if k in timing_plan()}
    pair = lambda r, k: ", ".join(f"{v:.2f}" for v in r.get(k) or []) or "-"
    log("| fit | seconds per epoch | seconds per eval | load and build | total seconds | peak GPU GB | parameters | features |")
    log("|---|---|---|---|---|---|---|---|")
    for k, r in T.items():
        log(f"| {k} | {pair(r, 'seconds_per_epoch')} | {pair(r, 'seconds_per_eval')} | {r['seconds_load_and_build'] or '-'} | "
            f"{r['seconds_total']} | {r['peak_gpu_memory_gb'] or '-'} | {(r['n_params'] or {}).get('total', '-')} | {r['n_features'] or '-'} |")
    try:
        p = project(T, _read(gates))
    except KeyError as e:
        log(f"no projection: the record {e} is missing (timing: {out}, gates: {gates})")
        return
    log("\n| cell | arm | seconds per fit | source |\n|---|---|---|---|")
    for r in p["rows"]:
        log(f"| {r['cell']} | {r['arm']} | {r['seconds']:.0f} | {r['source']} |")
    log(f"\nPROJECTION: {p['hours']:.1f} h for {len(design())} fits; {p['hours_at_the_cap']:.1f} h if RGCN, RGAT, GAT and GraphSAGE "
        f"all ran to the 50-epoch cap. TYPICAL_HOURS is {TYPICAL_HOURS} (pause at {P.CHECKPOINT_FACTOR * TYPICAL_HOURS:.1f} h).")


def run_timing(device: str, out: Path = TIMING_OUT, spawn=None, log=print, running=other_batches) -> int:
    """One fresh process per fit. A fit whose record exists is skipped; stops at the first failure."""
    out, fits = Path(out), timing_plan()
    spawn = spawn or (lambda k, o, d: _spawn(k, o, d, "--one-timing"))
    out.mkdir(parents=True, exist_ok=True)
    with PidFile(out, running):
        for i, (k, f) in enumerate(fits.items()):
            path, dev = out / f"{k}.json", P.fit_device(f, device)
            if path.exists():
                made_on = json.loads(path.read_text())["device"]
                if made_on != dev:
                    log(f"STOP: {k} was timed on {made_on}, this plan asks for {dev}")
                    return P.EXIT_DEVICE
                log(f"[{i + 1}/{len(fits)}] {k} has a record: kept, not run")
                continue
            rc = spawn(k, out, dev)
            if rc != 0 or not path.exists():
                log(f"FAILED {k} (exit {rc}); see {out / (k + '.log')}")
                return rc or EXIT_FAILURES
            log(f"[{i + 1}/{len(fits)}] {k} done")
    timing_report(out, log=log)
    log("TIMING_DONE")
    return 0


# ---- command line ----------------------------------------------------------------------------------------------
def _exit_code(run) -> int:
    """A fit process: 0, or the parent's reason to stop or to log a failure."""
    try:
        run()
    except Exception as e:  # by name: this module imports no torch
        traceback.print_exc()
        if isinstance(e, (TestSplitLocked, RunRefused)) or type(e).__name__ == "DeviceUnavailable":
            return EXIT_REFUSED
        if isinstance(e, MemoryError) or type(e).__name__ == "OutOfMemoryError":
            return EXIT_MEMORY_STOP
        return 1
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", choices=("full", "timing"), default="full",
                    help="full (default): the locked main run; timing: 9 short fits, seconds only, before the lock")
    ap.add_argument("--device", choices=P.DEVICES, help="device of the graph fits (required to run)")
    ap.add_argument("--out", help="output folder (default: runs/synth2b_main, or runs/synth2b/timing)")
    ap.add_argument("--list", action="store_true", help="print the plan and exit")
    ap.add_argument("--dry-run", action="store_true", help="print what is done and what is left, and exit")
    ap.add_argument("--past-checkpoint", action="store_true")
    ap.add_argument("--reopen", nargs="+", metavar="KEY", help="let the next run retry these failed fits, and exit")
    ap.add_argument("--one", help="run one fit (by key) in this process; used by the runner itself")
    ap.add_argument("--one-timing", help="run one timing fit in this process; used by the runner itself")
    a = ap.parse_args(argv)
    timing = a.plan == "timing" or a.one_timing is not None
    out, fits = Path(a.out or (TIMING_OUT if timing else OUT)), timing_plan() if timing else design()
    if a.list:
        print("\n".join(fits))
        return 0
    if a.dry_run:
        failed = _failed(out)
        state = {k: "done" if (out / f"{k}.json").exists() else "failed" if k in failed else "to run" for k in fits}
        for k, s in state.items():
            print(f"  {s:7s} {k}")
        n = list(state.values())
        print(f"{len(n)} fits: {n.count('done')} done, {n.count('failed')} failed, {n.count('to run')} to run")
        return 0
    if a.reopen and timing:
        ap.error("--reopen is for the main run")
    if a.device is None and not a.reopen:
        ap.error("give --device cuda (or cpu)")
    say = lambda s: print(s, flush=True)
    try:
        if a.reopen:
            PM.reopen(a.reopen, out, running=other_batches)
            return 0
        if a.one:
            return _exit_code(lambda: run_one(a.one, out, a.device))
        if a.one_timing:
            return _exit_code(lambda: time_one(a.one_timing, out, a.device))
        if timing:
            return run_timing(a.device, out, log=say)
        return run_all(a.device, out, log=say, past_checkpoint=a.past_checkpoint)
    except (TestSplitLocked, RunRefused) as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return EXIT_REFUSED


if __name__ == "__main__":
    sys.exit(main())
