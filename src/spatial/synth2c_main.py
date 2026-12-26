"""Locked runner of synth2c (prereg/addendum_synth2c.md): parameter-matched SHARE and RGAT on fresh graphs of cell T3,
generator seeds 10 to 19, 100 fits. Mirrors synth2b_main; the PID file, failure log, --reopen and clock are planted_main's.

    PYTHONPATH=src python -m spatial.synth2c_main sizes                  # parameter table and the two chosen hidden sizes
    PYTHONPATH=src python -m spatial.synth2c_main --device cuda          # the main run: start or resume
    PYTHONPATH=src python -m spatial.synth2c_main --list | --dry-run     # the design / what is left, run nothing
    PYTHONPATH=src python -m spatial.synth2c_main --reopen KEY ...       # let the next run retry failed fits

Hidden sizes: 64, except for two arms set by a closed rule over h = 16 to 128 (closest parameter count, the smaller h if
two are equally close): rgat_matched is RGAT with SHARE's count at 64, share_large is SHARE with RGAT's count at 64. The
counts come from instantiated models (size_table); every fit process applies the rule itself, nothing is typed in.

Start conditions, checked by the parent and again by every fit process before any data is read: those of synth2b_main
(real .git, clean tree, the lock file reads "<sha256>  prereg/addendum_synth2c.md" for the committed addendum, exactly one
line starting with "Code commit:", X is an ancestor of HEAD and X..HEAD touches only prereg/) for prereg/LOCK_synth2c; no
other batch is alive. synth2.required_lock closes the test split of these seeds to every other lock.

Every fit runs inside synth2b_layers.edgewise_layers(). Records go to runs/synth2c_main/. Logs and output never show a
test metric. No mechanism files are written.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import psutil

from . import planted_main as PM
from . import synth2_runner as P
from . import synth2b_main as MB
from . import synth2b_runner as B
from .code_version import code_version
from .lock import LockSpec, TestSplitLocked
from .planted_main import (EXIT_CHECKPOINT, EXIT_DISK, EXIT_FAILURES, FAILURES_FILE, PidFile, _check_record, _failed, _log,
                           _own_pids, _started, refuse_if_running)
from .runner import EXIT_MEMORY_STOP, EXIT_REFUSED, MIN_FREE_DISK_GB, RunRefused, free_disk_gb, preflight
from .synth2b_main import LAYER_IMPL, _exit_code, _write

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "runs" / "synth2c_main"
LOCK = LockSpec("prereg/addendum_synth2c.md", "prereg/LOCK_synth2c")  # = synth2.required_lock of T3, seeds >= 10 (tested)
CELL = "T3"
DELTA = B.DELTA[CELL]  # 0.0269, as in synth2b
GEN_SEEDS, MODEL_SEEDS = tuple(range(10, 20)), (0, 1)
ARMS = {"share": ("share", "real"), "share_shuffled_cohort": ("share", "shuffled_cohort"), "rgat": ("rgat", "real"),
        "rgat_matched": ("rgat", "real"), "share_large": ("share", "real")}  # arm: (model, mode)
BASE_HIDDEN = 64
SIZE_RANGE = range(16, 129)
TYPICAL_HOURS = 1.0  # the run pauses at CHECKPOINT_FACTOR (2) times this


# ---- hidden sizes ----------------------------------------------------------------------------------------------
def size_table() -> dict[int, dict[str, int]]:
    """{h: {"share": parameters, "rgat": parameters}}, counted on models built on the CPU exactly as train.fit builds them.
    A count depends on the tables' columns and the number of relations only, so a 50-node toy graph supplies the schema."""
    import torch

    from . import synth2, synth2b_layers, train
    from .features import build_features
    from .graph import build_graph
    from .models import n_params

    ds, task = synth2.make(synth2.Cell(CELL, 0, n_nodes=50, total_rows=1200))
    db = task.get_db()
    graph, feats = build_graph(db), build_features(db, ds.val_timestamp)
    S = dict(train.SETTINGS, **P.graph_settings(True))
    count = lambda kind, h: n_params(synth2b_layers.build(
        kind, feats, graph.edge_types, hidden=h, n_layers=S["n_layers"], n_bases=train.layer_n_bases(kind, S),
        init_match_bases=S.get("init_match_bases"), **train.encoder_kwargs(S, task)))
    with torch.random.fork_rng(devices=[]):  # the draws of these models leave the generator as it was
        return {h: {kind: count(kind, h) for kind in ("share", "rgat")} for h in SIZE_RANGE}


def closest(counts: dict[int, int], target: int) -> int:
    """The h whose count is closest to target; the smaller h if two are equally close."""
    return min(counts, key=lambda h: (abs(counts[h] - target), h))


def hidden_sizes(table: dict[int, dict[str, int]]) -> dict[str, int]:
    """{arm: hidden size} by the rule."""
    base, by = table[BASE_HIDDEN], lambda kind: {h: c[kind] for h, c in table.items()}
    chosen = dict(rgat_matched=closest(by("rgat"), base["share"]), share_large=closest(by("share"), base["rgat"]))
    return {arm: chosen.get(arm, BASE_HIDDEN) for arm in ARMS}


def print_sizes(log=print) -> int:
    table = size_table()
    sizes, base = hidden_sizes(table), table[BASE_HIDDEN]
    log(f"Parameters at R = {B.RELATIONS[CELL]}, depth 2, 10 bases, edge-wise layers\n")
    log("| hidden | SHARE | RGAT |\n|---|---|---|")
    for h, c in table.items():
        log(f"| {h} | {c['share']:,} | {c['rgat']:,} |")
    log("")
    for arm, kind, other in (("rgat_matched", "rgat", "share"), ("share_large", "share", "rgat")):
        n = table[sizes[arm]][kind]
        log(f"{arm}: hidden {sizes[arm]}, {n:,} parameters; target {base[other]:,} ({other} at hidden {BASE_HIDDEN}), "
            f"difference {n - base[other]:+,}")
    return 0


# ---- design ----------------------------------------------------------------------------------------------------
def design() -> dict[str, tuple]:
    """{key: (cell, arm, model seed)}, one generator seed after the other."""
    return {f"{CELL}_g{g}__{arm}__s{s}": (f"{CELL}_g{g}", arm, s) for g in GEN_SEEDS for s in MODEL_SEEDS for arm in ARMS}


def describe(fit: tuple) -> dict:
    """The design fields of a record."""
    cell, arm, seed = fit
    cell_id, g = cell.rsplit("_g", 1)
    if cell_id != CELL or int(g) not in GEN_SEEDS or arm not in ARMS:
        raise ValueError(f"{fit} is not in the synth2c design ({CELL}, generator seeds 10 to 19, arms {tuple(ARMS)})")
    model, mode = ARMS[arm]
    return dict(cell=cell, cell_id=cell_id, gen_seed=int(g), arm=arm, model=model, mode=mode, model_seed=seed, shared_map=True)


# ---- start conditions ------------------------------------------------------------------------------------------
def pinned(root: Path = REPO) -> dict:
    """Code commit X and addendum sha256 of a valid lock, or TestSplitLocked / RunRefused."""
    from . import lock

    digest = lock.check_unlocked(root, LOCK)
    if (Path(root) / LOCK.lockfile).read_text().split() != [digest, LOCK.addendum]:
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
    return pre


def _is_batch(argv: list[str]) -> bool:
    return MB._is_batch(argv) or any(
        flag == "-m" and mod == "spatial.synth2c_main" and not {"--dry-run", "--list", "sizes"} & set(argv[i + 2:])
        for i, (flag, mod) in enumerate(zip(argv, argv[1:])))


def other_batches() -> list[str]:
    own = _own_pids()
    return [f"pid {p.pid}: {' '.join(p.info['cmdline'])}" for p in psutil.process_iter(["pid", "cmdline"])
            if p.pid not in own and _is_batch(p.info["cmdline"] or [])]


# ---- one fit (own process) -------------------------------------------------------------------------------------
def fit_graph(fit: tuple, out: Path, device: str) -> dict:
    from . import synth2, synth2b_layers, train

    # Only LOCK opens test evaluation in this process; train.py itself is not edited.
    train.TEST_LOCKS = train.PLANTED_TEST_LOCKS = (LOCK,)
    cell, arm, seed = fit
    model, mode = ARMS[arm]
    hidden = hidden_sizes(size_table())[arm]
    data = synth2.make(synth2.cell_from_name(cell))
    with synth2b_layers.edgewise_layers():
        rec = train.fit(data[1].name, model, mode, seed, settings=dict(P.graph_settings(True), hidden=hidden), with_test=True,
                        log=_log, pred_path=out / f"{cell}__{arm}__s{seed}.npz", test_lock=LOCK, data=data, device=device)
    return dict(rec, layer_impl=synth2b_layers.LAYER_IMPL)


def run_one(key: str, out: Path = OUT, device: str = "cpu", root: Path = REPO, fitter=None, running=other_batches) -> dict:
    """Re-check every start condition, run one fit in this process, write its record atomically."""
    fit = design()[key]
    pre = start_check(root)
    out = Path(out)
    refuse_if_running(out, running)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rec = (fitter or fit_graph)(fit, out, device)
    rec.setdefault("peak_gpu_memory_gb", None)  # CPU fits
    rec.update(describe(fit), **pre, tree_state="clean", fit_key=key, wall_seconds=round(time.time() - t0, 2))
    _write(out / f"{key}.json", rec)
    return rec


# ---- the loop (parent) -----------------------------------------------------------------------------------------
def _spawn(key: str, out: Path, device: str) -> int:
    cmd = [sys.executable, "-m", "spatial.synth2c_main", "--one", key, "--out", str(out), "--device", device]
    with open(out / f"{key}.log", "w") as log:
        return subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=dict(os.environ, PYTHONPATH=str(REPO / "src")),
                              cwd=str(REPO)).returncode


def _check(rec: dict, key: str, device: str, pre: dict) -> None:
    _check_record(rec, key, device, pre)
    if rec.get("layer_impl") != LAYER_IMPL:
        raise RunRefused(f"the record of {key} has layer_impl {rec.get('layer_impl')}, this run uses {LAYER_IMPL}")


def run_all(device: str, out: Path = OUT, root: Path = REPO, spawn=_spawn, log=print, now=time.time,
            past_checkpoint: bool = False, running=other_batches) -> int:
    out = Path(out)
    pre = start_check(root)
    fits = design()
    out.mkdir(parents=True, exist_ok=True)
    with PidFile(out, running):
        have = {k for k in fits if (out / f"{k}.json").exists()}
        for k in have:
            _check(json.loads((out / f"{k}.json").read_text()), k, device, pre)
        earlier = [k for k in _failed(out) if k not in have]
        todo = [k for k in fits if k not in have and k not in earlier]
        log(f"code commit {pre['code_commit']}, addendum sha256 {pre['addendum_sha256']}, fits on {device} ({LAYER_IMPL})")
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
            rc = spawn(k, out, device)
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


# ---- command line ----------------------------------------------------------------------------------------------
def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", nargs="?", choices=("sizes",), help="sizes: print the parameter table and the chosen hidden "
                    "sizes, and exit (no lock, no fit); left out: the main run")
    ap.add_argument("--plan", choices=("full",), default="full", help="the only plan: the 100 locked fits")
    ap.add_argument("--device", choices=P.DEVICES, help="device of the fits (required to run)")
    ap.add_argument("--out", default=str(OUT), help="output folder (default: runs/synth2c_main)")
    ap.add_argument("--list", action="store_true", help="print the plan and exit")
    ap.add_argument("--dry-run", action="store_true", help="print what is done and what is left, and exit")
    ap.add_argument("--past-checkpoint", action="store_true")
    ap.add_argument("--reopen", nargs="+", metavar="KEY", help="let the next run retry these failed fits, and exit")
    ap.add_argument("--one", help="run one fit (by key) in this process; used by the runner itself")
    a = ap.parse_args(argv)
    out, fits = Path(a.out), design()
    if a.command == "sizes":
        return print_sizes()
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
    if a.device is None and not a.reopen:
        ap.error("give --device cuda (or cpu)")
    try:
        if a.reopen:
            PM.reopen(a.reopen, out, running=other_batches)
            return 0
        if a.one:
            return _exit_code(lambda: run_one(a.one, out, a.device))
        return run_all(a.device, out, log=lambda s: print(s, flush=True), past_checkpoint=a.past_checkpoint)
    except (TestSplitLocked, RunRefused) as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return EXIT_REFUSED


if __name__ == "__main__":
    sys.exit(main())
