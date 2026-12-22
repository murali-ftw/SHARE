"""Basis-count sweep runner (prereg/addendum_sweep.md). One fit per process, resumable, two parts.

    caffeinate -i .venv/bin/python -m spatial.sweep_runner --part 1     # study-outcome, 50 fits (gate first)
    caffeinate -i .venv/bin/python -m spatial.sweep_runner --part 2     # study-adverse, 50 fits
    .venv/bin/python -m spatial.sweep_runner --list                     # print the design, run nothing

Start conditions (checked by the parent and again by every fit process before any data is read), from
spatial.runner.preflight with the sweep's own lock (spatial.lock.SWEEP):
  1. prereg/LOCK_sweep's first token is the sha256 of the committed, unchanged prereg/addendum_sweep.md;
     Stage A's prereg/LOCK does NOT satisfy this;
  2. `git status --porcelain` is empty;
  3. the addendum's `Code commit:` X is an ancestor of HEAD and `git diff --name-only X..HEAD` lists only
     paths under prereg/.
Every record stores HEAD, X, the addendum sha256 and the arm.

Part 1 first runs the reproduction gate (addendum section 11): SHARE B = 10, study-outcome, seed 0, test
evaluation off, from this commit with the rescale setting; every epoch must equal the Stage A record exactly.
Part 2 starts only when Part 1 has all 50 records. A part pauses (exit 5) when its elapsed wall-clock time
exceeds twice its typical estimate (addendum section 13); `--past-checkpoint` continues after a report.

This module imports neither torch nor LightGBM.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import hashlib

from .runner import EXIT_MEMORY_STOP, EXIT_REFUSED, RunRefused, _git, free_disk_gb, preflight

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "runs" / "sweep"
STAGE_A_RUNS = REPO / "runs" / "stageA"

# ---- the design (addendum_sweep sections 5, 7, 12, 13) ----
PART_TASK = {1: "study-outcome", 2: "study-adverse"}
SEEDS = tuple(range(10))
DEPTH = 3
ARMS = {"B1": dict(n_bases=1), "B2": dict(n_bases=2), "B4": dict(n_bases=4), "B8": dict(n_bases=8),
        "B30": dict(n_bases=None, full_relation_weights=True)}
TYPICAL_HOURS = {1: 1.8, 2: 6.9}
CHECKPOINT_FACTOR = 2.0
MIN_FREE_DISK_GB = 20.0
EXIT_CHECKPOINT = 5
EXIT_GATE_FAILED = 6
EXIT_ORDER = 7
GATE_FILE = "gate_reproduction.json"
GATE_STAGE_A_RECORD = "study-outcome__share__real__s0.json"


def arm_settings(arm: str) -> dict:
    from .train import depth_settings

    return dict(depth_settings(DEPTH), init_match_bases=10, **ARMS[arm])


@dataclass(frozen=True)
class SweepFit:
    task: str
    arm: str
    seed: int

    @property
    def key(self) -> str:
        return f"{self.task}__share__{self.arm}__s{self.seed}"

    @classmethod
    def from_key(cls, key: str) -> "SweepFit":
        task, model, arm, s = key.split("__")
        assert model == "share" and arm in ARMS, key
        return cls(task, arm, int(s[1:]))


def design(part: int) -> list[SweepFit]:
    """Seed-major: all arms of seed 0 first."""
    return [SweepFit(PART_TASK[part], arm, s) for s in SEEDS for arm in ARMS]


def config_hash(fit: SweepFit, settings) -> str:
    cfg = dict(task=fit.task, model="share", mode="real", arm=fit.arm, seed=fit.seed, settings=settings)
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:16]


def gate_settings() -> dict:
    from .train import depth_settings

    return dict(depth_settings(DEPTH), init_match_bases=10, n_bases=10)


def sweep_preflight(root: Path = REPO) -> dict:
    from . import lock

    return preflight(root, lock.SWEEP)


# ---- one fit (own process) ----
def fit_sweep(fit: SweepFit, pred_path: Path) -> dict:
    from . import lock
    from .train import fit as train_fit

    rec = train_fit(fit.task, "share", "real", fit.seed, settings=arm_settings(fit.arm), with_test=True,
                    log=lambda s: print(s, file=sys.stderr, flush=True), pred_path=pred_path, test_lock=lock.SWEEP)
    rec["arm"] = fit.arm
    return rec


def run_one(fit: SweepFit, out: Path = OUT, root: Path = REPO, fitter=None) -> dict:
    """Re-check every start condition, run one fit, write its record atomically."""
    pre = sweep_preflight(root)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rec = (fitter or fit_sweep)(fit, out / f"{fit.key}.npz")
    rec.update(pre)
    rec["config_hash"] = config_hash(fit, rec.get("settings"))
    rec["fit_key"] = fit.key
    tmp = out / f".{fit.key}.json.tmp"
    tmp.write_text(json.dumps(rec, indent=1, default=float))
    os.replace(tmp, out / f"{fit.key}.json")
    return rec


# ---- reproduction gate (validation only; own process) ----
GATE_FIELDS = ("epochs_run", "best_epoch", "val_metric")


def gate_compare(stage_a: dict, refit: dict) -> dict:
    """Exact comparison; no tolerance."""
    diffs = [f for f in GATE_FIELDS if stage_a.get(f) != refit.get(f)]
    ea, eb = stage_a.get("epochs", []), refit.get("epochs", [])
    if len(ea) != len(eb):
        diffs.append("number of epoch entries")
    for i, (x, y) in enumerate(zip(ea, eb)):
        for k in ("val", "train_loss", "batches"):
            if x.get(k) != y.get(k):
                diffs.append(f"epoch {i} {k}: {x.get(k)!r} != {y.get(k)!r}")
    return dict(passed=not diffs, differences=diffs, epochs_compared=min(len(ea), len(eb)))


def run_gate(out: Path = OUT, root: Path = REPO, stage_a_runs: Path = STAGE_A_RUNS, require_lock: bool = True) -> dict:
    """require_lock=False only for the pre-lock run of the gate (validation only; written elsewhere). Part 1
    accepts only a gate result made under LOCK_sweep from the pinned commit."""
    from .train import fit as train_fit

    if require_lock:
        pre = sweep_preflight(root)
    else:
        st = _git(root, "status", "--porcelain").stdout.strip()
        pre = dict(git_commit=_git(root, "rev-parse", "HEAD").stdout.strip(), code_commit=None, addendum_sha256=None,
                   tree_clean=not st, lock="not required (pre-lock run)")
    stage_a = json.loads((Path(stage_a_runs) / GATE_STAGE_A_RECORD).read_text())
    settings = gate_settings()  # B = 10 with the rescale setting in place
    refit = train_fit("study-outcome", "share", "real", 0, settings=settings, with_test=False,
                      log=lambda s: print(s, file=sys.stderr, flush=True))
    assert not any("test" in k for k in refit), "gate fit holds a test field"
    res = dict(gate_compare(stage_a, refit), **pre, stage_a_record=GATE_STAGE_A_RECORD,
               stage_a_code_commit=stage_a.get("code_commit"), refit_settings=settings,
               refit_val_metric=refit.get("val_metric"), refit_epochs_run=refit.get("epochs_run"),
               refit_seconds=refit.get("seconds_total"), refit_peak_rss_gb=refit.get("peak_rss_gb"), time=time.time())
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / GATE_FILE).write_text(json.dumps(res, indent=1, default=float))
    return res


# ---- the loop (parent) ----
def _spawn(args: list[str]) -> subprocess.CompletedProcess:
    cmd = [sys.executable, "-m", "spatial.sweep_runner", *args]
    if shutil.which("caffeinate"):
        cmd = ["caffeinate", "-i", *cmd]
    env = dict(os.environ, PYTHONPATH=str(REPO / "src"))
    return subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=str(REPO))


def _clock(out: Path, part: int, now: float) -> dict:
    p = out / f"part{part}_clock.json"
    if p.exists():
        return json.loads(p.read_text())
    c = dict(part=part, started=now, continued_past_checkpoint=[])
    p.write_text(json.dumps(c))
    return c


def _fail(out: Path, key: str, r, why: str):
    with open(out / "failures.jsonl", "a") as fh:
        fh.write(json.dumps(dict(fit=key, returncode=r.returncode, reason=why, time=time.time(),
                                 stderr_tail=(r.stderr or "")[-4000:])) + "\n")


def run_part(part: int, out: Path = OUT, root: Path = REPO, spawn=_spawn, log=print, now=time.time,
             past_checkpoint: bool = False) -> int:
    out = Path(out)
    pre = sweep_preflight(root)
    out.mkdir(parents=True, exist_ok=True)
    if part == 2:
        missing = [f.key for f in design(1) if not (out / f"{f.key}.json").exists()]
        if missing:
            log(f"STOP: Part 2 starts only after Part 1 is complete ({len(missing)} Part 1 records missing)")
            return EXIT_ORDER
    clock = _clock(out, part, now())  # the part's wall clock starts before the gate, so the gate counts
    if part == 1:
        gp = out / GATE_FILE
        gate = json.loads(gp.read_text()) if gp.exists() else None
        if not gate or gate.get("code_commit") != pre["code_commit"] or gate.get("addendum_sha256") != pre["addendum_sha256"]:
            log("reproduction gate: running (B = 10, study-outcome, seed 0, validation only)")
            r = spawn(["--gate", "--out", str(out)])
            gate = json.loads(gp.read_text()) if gp.exists() else None
            if r.returncode != 0 or gate is None:
                _fail(out, "gate", r, "reproduction gate did not run")
                log("STOP: reproduction gate did not run; see failures.jsonl")
                return EXIT_GATE_FAILED
        if not gate["passed"]:
            log(f"STOP: reproduction gate FAILED: {gate['differences'][:5]}")
            return EXIT_GATE_FAILED
        log(f"reproduction gate: passed ({gate['epochs_compared']} epochs equal)")
    limit_h = CHECKPOINT_FACTOR * TYPICAL_HOURS[part]
    if past_checkpoint:
        clock["continued_past_checkpoint"].append(now())
        (out / f"part{part}_clock.json").write_text(json.dumps(clock))
    fits = design(part)
    todo = [f for f in fits if not (out / f"{f.key}.json").exists()]
    log(f"Part {part}: {len(fits) - len(todo)} of {len(fits)} fits have records; {len(todo)} to run")
    spent = []
    for i, f in enumerate(todo):
        elapsed_h = (now() - clock["started"]) / 3600
        if elapsed_h > limit_h and not past_checkpoint:
            log(f"PAUSE: Part {part} elapsed {elapsed_h:.2f} h > {limit_h:.1f} h (2 x typical); report and rerun "
                "with --past-checkpoint to continue. No setting, arm, seed or analysis changes.")
            return EXIT_CHECKPOINT
        if free_disk_gb(out) < MIN_FREE_DISK_GB:
            log(f"STOP: free disk {free_disk_gb(out):.1f} GB < {MIN_FREE_DISK_GB} GB")
            return 2
        t0 = now()
        r = spawn(["--one", f.key, "--out", str(out)])
        spent.append(now() - t0)
        if r.returncode != 0 or not (out / f"{f.key}.json").exists():
            why = {EXIT_MEMORY_STOP: "memory stop rule (> 20 GB)", EXIT_REFUSED: "start conditions failed"}.get(
                r.returncode, "fit failed")
            _fail(out, f.key, r, why)
            log(f"STOP: {f.key}: {why} (exit {r.returncode}); see {out / 'failures.jsonl'}")
            return 1
        done = len(fits) - len(todo) + i + 1
        eta = sum(spent) / len(spent) * (len(todo) - i - 1) / 3600
        log(f"[{done}/{len(fits)}] {f.key} done in {spent[-1]:.0f} s; remaining about {eta:.1f} h")
    log(f"PART_{part}_DONE")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", type=int, choices=[1, 2])
    ap.add_argument("--one")
    ap.add_argument("--gate", action="store_true")
    ap.add_argument("--gate-without-lock", action="store_true", help="pre-lock gate run (validation only)")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--past-checkpoint", action="store_true")
    a = ap.parse_args(argv)
    if a.list:
        for p in (1, 2):
            for f in design(p):
                print(p, f.key)
        return 0
    from .lock import TestSplitLocked

    try:
        if a.gate or a.gate_without_lock:
            res = run_gate(Path(a.out), require_lock=not a.gate_without_lock)
            print(json.dumps({k: res[k] for k in ("passed", "epochs_compared", "differences")}))
            return 0
        if a.one:
            try:
                run_one(SweepFit.from_key(a.one), Path(a.out))
            except MemoryError as e:
                print(f"MemoryError: {e}", file=sys.stderr)
                return EXIT_MEMORY_STOP
            return 0
        if a.part:
            return run_part(a.part, Path(a.out), log=lambda s: print(s, flush=True), past_checkpoint=a.past_checkpoint)
        ap.error("give --part 1 or --part 2")
    except (TestSplitLocked, RunRefused) as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return EXIT_REFUSED


if __name__ == "__main__":
    sys.exit(main())
