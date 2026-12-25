"""Locked runner of synth2 (prereg/addendum_synth2.md). One process per fit, resumable. Copied from planted_main; the PID
file, failure log, --reopen, clock and record check are imported from it.

    PYTHONPATH=src python -m spatial.synth2_main --device cuda      # run or resume
    PYTHONPATH=src python -m spatial.synth2_main --list | --dry-run # print the design / what is left, run nothing
    PYTHONPATH=src python -m spatial.synth2_main --reopen KEY ...   # let the next run retry failed fits, run nothing

Start conditions, checked by the parent and again by every fit process before any data is read: those of planted_main
with lock.SYNTH2 (real .git, clean tree, prereg/LOCK_synth2 = sha256 of the committed addendum, X..HEAD touches only
prereg/), synth2_runner.DELTA set for every cell of the design, and no other planted or synth2 batch alive.

Records go to runs/synth2_main/. Failures, exit codes and --reopen work as in planted_main: a failed fit is logged,
the run goes on, and only the owner reopens it. Logs and output never show a test metric.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

import psutil

from . import planted_main as PM
from . import synth2_runner as P
from .code_version import code_version
from .planted_main import (EXIT_CHECKPOINT, EXIT_DISK, EXIT_FAILURES, FAILURES_FILE, MECH_MODELS, PidFile, _check_record,
                           _failed, _log, _own_pids, _started, refuse_if_running)
from .runner import EXIT_MEMORY_STOP, EXIT_REFUSED, MIN_FREE_DISK_GB, RunRefused, free_disk_gb, preflight

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "runs" / "synth2_main"
ARM = {**PM.ARM, (P.RICH, "tabular"): P.RICH}


def design() -> dict[str, tuple]:
    """{key: (cell, model, mode, model seed, shared map)}, one generator seed after the other."""
    return {P.key(*f): f for f in P.plan("full")}


def describe(fit: tuple) -> dict:
    """The design fields of a record."""
    cell, model, mode, seed, shared = fit
    cell_id, g = P.parse_cell(cell)
    return dict(cell=cell, cell_id=cell_id, gen_seed=g, arm=ARM[(model, mode)], model_seed=seed, shared_map=shared)


# ---- start conditions ------------------------------------------------------------------------------------------
def start_check(root: Path = REPO) -> dict:
    """HEAD, code commit X and addendum sha256, or RunRefused / TestSplitLocked."""
    from . import lock

    if not (Path(root) / ".git").exists():
        raise RunRefused("the main run needs a real git clone: no .git here (a COMMIT file is not enough)")
    v = code_version(root)
    if v["tree_state"] != "clean":
        raise RunRefused(f"code version is {v['git_commit']} ({v['tree_state']}); the main run needs a clean commit")
    pre = preflight(root, lock.SYNTH2)
    if set(P.DELTA) != set(P.FULL_CELLS) or not all(d > 0 for d in P.DELTA.values()):
        raise RunRefused("synth2_runner.DELTA must hold a positive margin for every cell of the design before any test "
                         "number exists")
    return pre


def _is_batch(argv: list[str]) -> bool:
    if PM._is_batch(argv):
        return True
    for i, (flag, mod) in enumerate(zip(argv, argv[1:])):
        rest = argv[i + 2:]
        if flag == "-m" and "--dry-run" not in rest and (
                (mod == "spatial.synth2_main" and "--list" not in rest) or (mod == "spatial.synth2_runner" and "batch" in rest)):
            return True
    return False


def other_batches() -> list[str]:
    own = _own_pids()
    return [f"pid {p.pid}: {' '.join(p.info['cmdline'])}" for p in psutil.process_iter(["pid", "cmdline"])
            if p.pid not in own and _is_batch(p.info["cmdline"] or [])]


# ---- one fit (own process) -------------------------------------------------------------------------------------
def fit_graph(fit: tuple, out: Path, device: str) -> dict:
    from . import lock, synth2, train

    # Only lock.SYNTH2 opens test evaluation in this process; train.py itself is not edited. train.fit reads
    # PLANTED_TEST_LOCKS when it is given data=, TEST_LOCKS otherwise.
    train.TEST_LOCKS = train.PLANTED_TEST_LOCKS = (lock.SYNTH2,)
    cell, model, mode, seed, shared = fit
    data = synth2.make(synth2.cell_from_name(cell))
    k = P.key(*fit)
    return train.fit(data[1].name, model, mode, seed, settings=P.graph_settings(shared), with_test=True, log=_log,
                     pred_path=out / f"{k}.npz", test_lock=lock.SYNTH2, data=data, device=device,
                     mech_path=out / f"{k}.mech.npz" if model in MECH_MODELS else None)


def fit_lgbm(fit: tuple, out: Path, device: str) -> dict:
    from . import lock

    assert device == "cpu"
    return P.fit_lgbm(fit[0], fit[1], fit[3], out / f"{P.key(*fit)}.npz", test_lock=lock.SYNTH2)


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
    for k in ("epochs_run", "peak_gpu_memory_gb"):  # LightGBM has no epochs; CPU fits have no GPU memory
        rec.setdefault(k, None)
    rec.update(describe(fit), **pre, tree_state="clean", fit_key=key, wall_seconds=round(time.time() - t0, 2))
    tmp = out / f".{key}.json.tmp"
    tmp.write_text(json.dumps(rec, indent=1, default=float))
    os.replace(tmp, out / f"{key}.json")
    return rec


# ---- the loop (parent) -----------------------------------------------------------------------------------------
def _spawn(key: str, out: Path, device: str) -> int:
    cmd = [sys.executable, "-m", "spatial.synth2_main", "--one", key, "--out", str(out), "--device", device]
    with open(out / f"{key}.log", "w") as log:
        return subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=dict(os.environ, PYTHONPATH=str(REPO / "src")),
                              cwd=str(REPO)).returncode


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
            _check_record(json.loads((out / f"{k}.json").read_text()), k, dev[k], pre)
        earlier = [k for k in _failed(out) if k not in have]
        todo = [k for k in fits if k not in have and k not in earlier]
        log(f"code commit {pre['code_commit']}, addendum sha256 {pre['addendum_sha256']}, graph fits on {device}, "
            "LightGBM on cpu")
        log(f"{len(have)} of {len(fits)} fits have records; {len(todo)} to run")
        for k in earlier:
            log(f"NOT RERUN (failed before, see {FAILURES_FILE}; --reopen to retry): {k}")
        limit_h = P.CHECKPOINT_FACTOR * P.TYPICAL_HOURS["full"]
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


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", choices=P.DEVICES, help="device of the graph fits (required to run)")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--list", action="store_true", help="print the design and exit")
    ap.add_argument("--dry-run", action="store_true", help="print what is done and what is left, and exit")
    ap.add_argument("--past-checkpoint", action="store_true")
    ap.add_argument("--reopen", nargs="+", metavar="KEY", help="let the next run retry these failed fits, and exit")
    ap.add_argument("--one", help="run one fit (by key) in this process; used by the runner itself")
    a = ap.parse_args(argv)
    out = Path(a.out)
    if a.list:
        print("\n".join(design()))
        return 0
    if a.dry_run:
        failed = _failed(out)
        state = {k: "done" if (out / f"{k}.json").exists() else "failed" if k in failed else "to run" for k in design()}
        for k, s in state.items():
            print(f"  {s:7s} {k}")
        n = list(state.values())
        print(f"{len(n)} fits: {n.count('done')} done, {n.count('failed')} failed, {n.count('to run')} to run")
        return 0
    if a.device is None and not a.reopen:
        ap.error("give --device cuda (or cpu)")
    from .lock import TestSplitLocked

    try:
        if a.reopen:
            PM.reopen(a.reopen, out, running=other_batches)
            return 0
        if a.one:
            try:
                run_one(a.one, out, a.device)
            except Exception as e:  # by name: this module imports no torch
                traceback.print_exc()
                if isinstance(e, (TestSplitLocked, RunRefused)) or type(e).__name__ == "DeviceUnavailable":
                    return EXIT_REFUSED
                if isinstance(e, MemoryError) or type(e).__name__ == "OutOfMemoryError":
                    return EXIT_MEMORY_STOP
                return 1
            return 0
        return run_all(a.device, out, log=lambda s: print(s, flush=True), past_checkpoint=a.past_checkpoint)
    except (TestSplitLocked, RunRefused) as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return EXIT_REFUSED


if __name__ == "__main__":
    sys.exit(main())
