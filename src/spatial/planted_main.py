"""Locked runner of the planted study (prereg/addendum_planted.md). 378 fits, one process per fit, resumable.

    PYTHONPATH=src python -m spatial.planted_main --device cuda      # run or resume
    PYTHONPATH=src python -m spatial.planted_main --list             # print the design, run nothing
    PYTHONPATH=src python -m spatial.planted_main --dry-run          # what is done and what is left, run nothing
    PYTHONPATH=src python -m spatial.planted_main --reopen KEY ...   # let the next run retry failed fits, run nothing

Start conditions, checked by the parent and again by every fit process before any data is read:
  1. the code version comes from a real .git with a clean tree (never a COMMIT file, "dirty" or "unknown");
  2. spatial.runner.preflight with lock.PLANTED: prereg/LOCK_planted holds the sha256 of the committed
     prereg/addendum_planted.md; clean tree; its `Code commit:` X is an ancestor of HEAD; X..HEAD touches only prereg/;
  3. no other planted_main or `planted_runner batch` process is alive (PID file in the output folder, process list).

Records go to runs/planted_main/: <key>.json, .log, .npz, and .mech.npz for SHARE and RGAT (exploratory summaries).
A record is reused only if its code commit, addendum sha256 and device match this run; otherwise the run is refused.
A failed fit is logged in failures.jsonl, the run goes on, and the exit code at the end is 1. It is never rerun
automatically: only the owner reopens it, and only with --reopen, never by editing failures.jsonl. --reopen moves the
fit's line to failures_reopened.jsonl (append-only) with a UTC timestamp, so the report still shows the failure; the
next run then retries the fit with the same configuration. Three things stop the run
instead: too little disk, a memory stop (host or GPU out of memory), and a refused start condition or unusable GPU
(not the fit's fault, so not logged as its failure). Logs and output never show a test metric.

This module imports neither torch nor LightGBM; a fit process imports only the one it needs.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import psutil

from . import planted_runner as P
from .code_version import code_version
from .runner import EXIT_MEMORY_STOP, EXIT_REFUSED, MIN_FREE_DISK_GB, RunRefused, free_disk_gb, preflight
from .runner import _peak_rss_gb, _versions

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "runs" / "planted_main"
EXIT_FAILURES, EXIT_DISK, EXIT_CHECKPOINT = 1, 2, 5
PID_FILE, CLOCK_FILE, FAILURES_FILE = "planted_main.pid", "clock.json", "failures.jsonl"
REOPENED_FILE = "failures_reopened.jsonl"
ARM = {("share", "real"): "share", ("share", "shuffled_cohort"): "share_shuffled", ("share", "none"): "share_none",
       ("rgcn", "real"): "rgcn", ("rgat", "real"): "rgat", ("gat", "real"): "gat", ("sage", "real"): "sage",
       ("lgbm_snapshot", "tabular"): "lgbm_snapshot", ("lgbm_snapshot_agg", "tabular"): "lgbm_snapshot_agg"}
MECH_MODELS = ("share", "rgat")


def design() -> dict[str, tuple]:
    """{key: (cell, model, mode, model seed, shared map)}, one generator seed after the other."""
    return {P.key(*f): f for f in P.plan("full")}


def describe(fit: tuple) -> dict:
    """The design fields of a record."""
    cell, model, mode, seed, shared = fit
    _, skew, regime, g = cell.split("_")
    number = {c: i for i, c in P.FULL_CELLS.items()}[(skew, regime, shared)]
    return dict(cell=cell, cell_number=number, gen_seed=int(g[1:]), arm=ARM[(model, mode)], model_seed=seed,
                shared_map=shared)


# ---- start conditions ------------------------------------------------------------------------------------------
def start_check(root: Path = REPO) -> dict:
    """HEAD, code commit X and addendum sha256, or RunRefused / TestSplitLocked."""
    from . import lock

    if not (Path(root) / ".git").exists():
        raise RunRefused("the main run needs a real git clone: no .git here (a COMMIT file is not enough)")
    v = code_version(root)
    if v["tree_state"] != "clean":
        raise RunRefused(f"code version is {v['git_commit']} ({v['tree_state']}); the main run needs a clean commit")
    return preflight(root, lock.PLANTED)


def _is_batch(argv: list[str]) -> bool:
    for flag, mod, rest in zip(argv, argv[1:], (argv[i + 2:] for i in range(len(argv)))):
        if flag == "-m" and "--dry-run" not in rest:
            if mod == "spatial.planted_main" and "--list" not in rest:
                return True
            if mod == "spatial.planted_runner" and "batch" in rest:
                return True
    return False


def _own_pids() -> set[int]:
    """This process and its ancestors (a fit's parent, or a wrapper such as caffeinate)."""
    me = psutil.Process()
    return {me.pid, *(p.pid for p in me.parents())}


def other_batches() -> list[str]:
    own, found = _own_pids(), []
    for p in psutil.process_iter(["pid", "cmdline"]):
        if p.pid not in own and _is_batch(p.info["cmdline"] or []):
            found.append(f"pid {p.pid}: {' '.join(p.info['cmdline'])}")
    return found


def _pid_alive(path: Path) -> int | None:
    """The live process, other than this one and its ancestors, that the PID file names; None if there is none.
    A start time that differs from the recorded one means the number was reused by an unrelated process."""
    try:
        d = json.loads(path.read_text())
        pid, started = int(d["pid"]), d.get("create_time")
    except FileNotFoundError:
        return None
    except (ValueError, KeyError, TypeError, AttributeError):
        raise RunRefused(f"{path} is not readable as a PID file; check that no batch is running, then remove it")
    try:
        p = psutil.Process(pid)
        same = started is None or abs(p.create_time() - started) < 2
        alive = same and p.is_running() and p.status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return None
    return pid if alive and pid not in _own_pids() else None


def refuse_if_running(out: Path, running=other_batches) -> None:
    pid = _pid_alive(Path(out) / PID_FILE)
    if pid is not None:
        raise RunRefused(f"another batch is running: process {pid} holds {Path(out) / PID_FILE}")
    others = running()
    if others:
        raise RunRefused("another batch is running: " + "; ".join(others))


class PidFile:
    """Held by the parent for the whole run."""

    def __init__(self, out: Path, running=other_batches):
        self.out, self.path, self.running = Path(out), Path(out) / PID_FILE, running

    def __enter__(self):
        refuse_if_running(self.out, self.running)
        self.path.unlink(missing_ok=True)  # left behind by a dead run
        try:
            with open(self.path, "x") as fh:
                json.dump(dict(pid=os.getpid(), create_time=psutil.Process().create_time()), fh)
        except FileExistsError:
            raise RunRefused(f"another batch has just started: {self.path}")
        try:  # of two runs started at the same moment, each now sees the other in the process list
            others = self.running()
            if others:
                raise RunRefused("another batch is running: " + "; ".join(others))
        except BaseException:
            self.path.unlink(missing_ok=True)
            raise
        return self

    def __exit__(self, *a):
        self.path.unlink(missing_ok=True)


# ---- one fit (own process) -------------------------------------------------------------------------------------
def _log(s):
    print(s, file=sys.stderr, flush=True)


def fit_graph(fit: tuple, out: Path, device: str) -> dict:
    from . import lock, planted
    from .train import fit as train_fit

    cell, model, mode, seed, shared = fit
    data = planted.make(planted.cell_from_name(cell))
    k = P.key(*fit)
    return train_fit(data[1].name, model, mode, seed, settings=P.graph_settings(shared), with_test=True, log=_log,
                     pred_path=out / f"{k}.npz", test_lock=lock.PLANTED, data=data, device=device,
                     mech_path=out / f"{k}.mech.npz" if model in MECH_MODELS else None)


def fit_lgbm(fit: tuple, out: Path, device: str) -> dict:
    """planted_runner.fit_lgbm plus the test evaluation, through the lock as runner.fit_lgbm. CPU only."""
    import numpy as np

    from . import baselines as B
    from . import lock, planted
    from .data import (evaluate_split, evaluate_test_split, labels, official_metric, seed_arrays, test_seed_arrays)
    from .features import build_features
    from .graph import build_graph

    assert device == "cpu"
    t0 = time.time()
    cell, model, mode, seed, _ = fit
    with_agg = model == "lgbm_snapshot_agg"
    ds, task = planted.make(planted.cell_from_name(cell))
    db = task.get_db()
    g = build_graph(db)
    feats = build_features(db, ds.val_timestamp)
    agg = B.NeighbourAggregator(g, feats, task.entity_table) if with_agg else None
    design_matrix = lambda ids, t: B.design_matrix(g, feats, task.entity_table, ids, t, with_agg, agg)
    ids_tr, t_tr, df_tr = seed_arrays(g, task, "train")
    ids_va, t_va, df_va = seed_arrays(g, task, "val")
    X_tr, X_va = design_matrix(ids_tr, t_tr), design_matrix(ids_va, t_va)
    bst = B.fit_lightgbm(task.task_type.value, X_tr, labels(task, df_tr), X_va, labels(task, df_va), seed=seed)
    metric = official_metric(task)
    p_va = bst.predict(X_va, num_iteration=bst.best_iteration)
    versions = _versions()
    rec = dict(task=task.name, model=model, mode=mode, seed=seed, metric=metric, data=task.describe(),
               device="cpu", memory_fraction=None, torch_version=versions["torch"], cuda_version=None, gpu_name=None,
               settings=dict(params=dict(B.LGB_PARAMS, seed=seed), num_boost_round=B.NUM_BOOST_ROUND,
                             early_stopping_rounds=B.EARLY_STOPPING_ROUNDS, with_aggregates=with_agg),
               versions=versions, best_iteration=bst.best_iteration, n_features=int(X_tr.shape[1]),
               val_metric=evaluate_split(task, p_va, "val")[metric])
    ids_te, t_te, _ = test_seed_arrays(g, task, spec=lock.PLANTED)
    p_te = bst.predict(design_matrix(ids_te, t_te), num_iteration=bst.best_iteration)
    rec["test_metric"] = evaluate_test_split(task, p_te, spec=lock.PLANTED)[metric]
    rec["addendum_sha256"] = lock.check_unlocked(spec=lock.PLANTED)
    rec["test_lock"] = lock.PLANTED.lockfile
    pred_path = out / f"{P.key(*fit)}.npz"
    np.savez(pred_path, val_ids=ids_va, val_t=t_va, val_pred=p_va, test_ids=ids_te, test_t=t_te, test_pred=p_te)
    rec.update(predictions_file=str(pred_path), seconds_total=round(time.time() - t0, 2),
               peak_rss_gb=round(_peak_rss_gb(), 3))
    return rec


def run_one(key: str, out: Path = OUT, device: str = "cpu", root: Path = REPO, fitters=None,
            running=other_batches) -> dict:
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
    cmd = [sys.executable, "-m", "spatial.planted_main", "--one", key, "--out", str(out), "--device", device]
    env = dict(os.environ, PYTHONPATH=str(REPO / "src"))
    with open(out / f"{key}.log", "w") as log:
        return subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=str(REPO)).returncode


def _check_record(rec: dict, key: str, device: str, pre: dict) -> None:
    for k in ("code_commit", "addendum_sha256"):
        if rec.get(k) != pre[k]:
            raise RunRefused(f"the record of {key} has {k} {rec.get(k)}, this run has {pre[k]}")
    if rec.get("device") != device:
        raise RunRefused(f"the record of {key} was made on {rec.get('device')}, this run would use {device}: "
                         "devices are not mixed in one output folder")


def read_failures(out: Path, name: str = FAILURES_FILE) -> list[dict]:
    p = Path(out) / name
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()] if p.exists() else []


def _failed(out: Path) -> list[str]:
    return [e["fit"] for e in read_failures(out)]


def reopen(keys: list[str], out: Path = OUT, running=other_batches, log=print) -> None:
    """Move the failure lines of `keys` to the history, with a UTC timestamp. All keys or none."""
    out, keys = Path(out), list(dict.fromkeys(keys))
    refuse_if_running(out, running)
    unknown = [k for k in keys if k not in _failed(out)]
    if unknown:
        raise RunRefused(f"no failure on file in {out / FAILURES_FILE} for: {', '.join(unknown)}")
    with PidFile(out, running):  # no batch can start while the files change
        entries = read_failures(out)
        stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
        moved = [dict(e, reopened_utc=stamp) for e in entries if e["fit"] in keys]
        with open(out / REOPENED_FILE, "a") as fh:  # history first: a crash here leaves the failure open, never lost
            fh.write("".join(json.dumps(e) + "\n" for e in moved))
            fh.flush()
            os.fsync(fh.fileno())
        tmp = out / f".{FAILURES_FILE}.tmp"
        tmp.write_text("".join(json.dumps(e) + "\n" for e in entries if e["fit"] not in keys))
        os.replace(tmp, out / FAILURES_FILE)
    for k in keys:
        log(f"reopened {k} at {stamp}; the next run retries it")


def _started(out: Path, now: float, past_checkpoint: bool) -> float:
    """Start of the whole run, kept across resumes."""
    p = out / CLOCK_FILE
    c = json.loads(p.read_text()) if p.exists() else dict(started=now, continued_past_checkpoint=[])
    if past_checkpoint:
        c["continued_past_checkpoint"].append(now)
    p.write_text(json.dumps(c))
    return c["started"]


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
        fits, failed = design(), _failed(out)
        state = {k: "done" if (out / f"{k}.json").exists() else "failed" if k in failed else "to run" for k in fits}
        for k, s in state.items():
            print(f"  {s:7s} {k}")
        n = list(state.values())
        print(f"{len(fits)} fits: {n.count('done')} done, {n.count('failed')} failed, {n.count('to run')} to run")
        return 0
    if a.reopen:
        try:
            reopen(a.reopen, out)
        except RunRefused as e:
            print(f"REFUSED: {e}", file=sys.stderr)
            return EXIT_REFUSED
        return 0
    if a.device is None:
        ap.error("give --device cuda (or cpu)")
    from .lock import TestSplitLocked

    try:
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
