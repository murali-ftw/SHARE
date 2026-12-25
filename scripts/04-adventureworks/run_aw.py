"""AdventureWorks main-run runner (prereg/addendum_aw.md). One fit per process, resumable.

    PYTHONPATH=src caffeinate -i .venv/bin/python scripts/04-adventureworks/run_aw.py               # every task
    PYTHONPATH=src caffeinate -i .venv/bin/python scripts/04-adventureworks/run_aw.py --tasks A     # a subset
    PYTHONPATH=src .venv/bin/python scripts/04-adventureworks/run_aw.py --list [--tasks P]          # print the design

Start rule (checked by the parent, and again by every fit process before any data is read), from
spatial.runner.preflight with the AW lock (spatial.aw_data.AW_LOCK), the same rule as Stage A and the sweep:
  1. the first token of prereg/LOCK_aw is the sha256 of the committed, unchanged prereg/addendum_aw.md
     (Stage A's prereg/LOCK and the sweep's prereg/LOCK_sweep do NOT satisfy it);
  2. `git status --porcelain` is empty;
  3. the addendum's `Code commit:` Y is an ancestor of HEAD, and `git diff --name-only Y..HEAD` lists only prereg/;
  4. every file pinned in docs/04-adventureworks/data.sha256 (the .bak, every parquet under
     $SHARE2_DATA/adventureworks_bak incl. _foreign_keys.parquet, the label parquets) has its pinned sha256, and no
     unlisted parquet is present there (spatial.aw_pin.check; bytes only, nothing parsed).
The test split is opened only through the AW lock: graph fits call spatial.train.fit with test_lock=AW_LOCK
(train.TEST_LOCKS is set to (AW_LOCK,) in the fit process; train.py is not edited), LightGBM fits call
aw_lgbm.fit(with_test=True), which checks AW_LOCK before reading data; the AW task object itself refuses test
reads without it (aw_data.AWTask).

Tasks: only those that passed the admissibility gate (TASK_ORDER; now A). D, R and P did not pass it and are refused.

Design per task (docs/models.md sections 1, 7): 7 graph configurations x seeds 0-9 (SHARE, RGCN, RGAT, GAT,
GraphSAGE on real edges; SHARE cohort shuffle; SHARE no edges) + SHARE global shuffle seeds 0-4 = 75 graph fits;
LightGBM snapshot and snapshot + aggregates x seeds 0-9 = 20. Depth 3, batch 512, fanout per task (FANOUT),
edge-wise layer (spatial.aw_layers). Every record stores HEAD, Y, the addendum sha256 and a hardware record.

Stop rules (Stage A section 15): a failed fit (logged to runs/aw/main/failures.jsonl, never retried silently),
peak memory over 20 GB (train.fit raises), free disk under 30 GB. Device: CPU only.

This module imports neither torch nor LightGBM in the parent process.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from spatial import aw_data, aw_pin  # noqa: E402  (no torch)
from spatial.runner import RunRefused, preflight  # noqa: E402

OUT = ROOT / "runs" / "aw" / "main"
# Admissibility gate (docs/04-adventureworks/gates.md, validation only): only A is usable. A task that fails the gate
# leaves the plan and no test number is opened for it (docs/usecase.md section 2), so the runner refuses it.
TASK_ORDER = ("A",)
EXCLUDED = {"D": "gate not passed: criterion (b) fails, flat baseline ties SHARE (0.0002 apart; 2 x SD 0.0026); "
                 "real-vs-shuffle gap +0.0028 AUC",
            "R": "gate not passed: seed noise exceeds the gap (real - shuffle 0.0229 <= 2 x SD 0.1257; inconclusive, "
                 "not evidence of no signal)",
            "P": "gate not passed: seed noise exceeds the gap (real - shuffle 0.0571 <= 2 x SD 0.1660; inconclusive, "
                 "not evidence of no signal)"}
DEPTH = 3
FANOUT = {"D": [10, 10, 10], "A": [10, 10, 10], "R": [5, 3, 3], "P": [10, 10, 10]}  # decisions 2026-12-25
LAYER = "edgewise"
SEEDS = tuple(range(10))
GLOBAL_SHUFFLE_SEEDS = tuple(range(5))
GRAPH_CONFIGS = (("share", "real"), ("rgcn", "real"), ("rgat", "real"), ("gat", "real"), ("sage", "real"),
                 ("share", "shuffled_cohort"), ("share", "none"))
LGBM_MODELS = ("lgbm_snapshot", "lgbm_snapshot_agg")
MIN_FREE_DISK_GB = 30.0
EXIT_REFUSED, EXIT_FIT_FAILED, EXIT_DISK = 3, 4, 6


def design(tasks) -> list[dict]:
    fits = []
    for t in tasks:
        for s in SEEDS:
            for model, mode in GRAPH_CONFIGS:
                fits.append(dict(task=t, kind="graph", model=model, mode=mode, seed=s))
        for s in GLOBAL_SHUFFLE_SEEDS:
            fits.append(dict(task=t, kind="graph", model="share", mode="shuffled_global", seed=s))
        for s in SEEDS:
            for m in LGBM_MODELS:
                fits.append(dict(task=t, kind="lgbm", model=m, mode="tabular", seed=s))
    return fits


def key(f: dict) -> str:
    return f"{f['task']}__{f['model']}__{f['mode']}__s{f['seed']}"


def parse_tasks(s: str | None) -> list[str]:
    if not s:
        return list(TASK_ORDER)
    out = [x.strip().upper() for x in s.split(",") if x.strip()]
    gone = [x for x in out if x in EXCLUDED]
    if gone:
        raise SystemExit("not in the plan (admissibility gate): " + "; ".join(f"{x}: {EXCLUDED[x]}" for x in gone))
    bad = [x for x in out if x not in TASK_ORDER]
    if bad or not out or len(set(out)) != len(out):
        raise SystemExit(f"--tasks must be a comma list of distinct tasks from {','.join(TASK_ORDER)}; got {s!r}")
    return out


def hardware(torch_mod=None) -> dict:
    """Device, platform, CPU and GPU name, torch version. torch is imported only if the caller passes it."""
    from importlib.metadata import PackageNotFoundError, version
    cpu = platform.processor() or platform.machine()
    if sys.platform == "darwin":
        r = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True)
        cpu = r.stdout.strip() or cpu
    try:
        torch_version = version("torch")
    except PackageNotFoundError:
        torch_version = None
    rec = dict(device="cpu", platform=platform.platform(), machine=platform.machine(), cpu=cpu,
               cpu_count=os.cpu_count(), torch=torch_version, python=platform.python_version(), gpu=None)
    if torch_mod is not None:
        rec["torch_threads"] = torch_mod.get_num_threads()
        if torch_mod.cuda.is_available():
            rec["gpu"] = torch_mod.cuda.get_device_name(0)
        rec["mps_available"] = bool(getattr(torch_mod.backends, "mps", None) and torch_mod.backends.mps.is_available())
    return rec


def free_disk_gb(path: Path) -> float:
    return shutil.disk_usage(path).free / 2**30


# ---- one fit, in its own process ----
def check_data(root: Path | None = None, manifest: Path = aw_pin.MANIFEST) -> int:
    """Start rule 4: refuse unless the AW inputs match docs/04-adventureworks/data.sha256."""
    try:
        return aw_pin.check(root, manifest)
    except aw_pin.DataMismatch as e:
        raise RunRefused(str(e)) from None


def fit_one(f: dict, out: Path) -> None:
    pre = preflight(ROOT, spec=aw_data.AW_LOCK)  # again, before any data is read
    check_data()
    pred = out.with_suffix(".npz")
    if f["kind"] == "lgbm":
        spec = importlib.util.spec_from_file_location("aw_lgbm", ROOT / "scripts/04-adventureworks/aw_lgbm.py")
        L = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(L)
        rec = L.fit(f["task"], f["model"], f["seed"], with_test=True, pred_path=pred)
        rec["hardware"] = hardware()
    else:
        import spatial.train as T
        import torch
        from spatial import aw_layers
        aw_data.install()
        aw_layers.install(LAYER)
        T.TEST_LOCKS = (aw_data.AW_LOCK,)
        settings = dict(T.depth_settings(DEPTH), fanouts=list(FANOUT[f["task"]]))
        rec = T.fit(f["task"], f["model"], f["mode"], f["seed"], settings=settings, with_test=True,
                    test_lock=aw_data.AW_LOCK, pred_path=pred,
                    log=lambda s: print(s, file=sys.stderr, flush=True))
        rec["layer_impl"] = LAYER
        rec["visibility_offset_s"] = aw_data.TASKS[f["task"]][4]
        rec["hardware"] = hardware(torch)
        if rec["hardware"]["device"] != "cpu":
            raise RuntimeError("device must be CPU")
    rec.update(dataset="adventureworks", key=key(f), head=pre["git_commit"], code_commit=pre["code_commit"],
               addendum_sha256=pre["addendum_sha256"])
    out.write_text(json.dumps(rec, indent=1, default=float))


def run(tasks: list[str]) -> int:
    try:
        pre = preflight(ROOT, spec=aw_data.AW_LOCK)
        n_pinned = check_data()
    except (RunRefused, PermissionError) as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return EXIT_REFUSED
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"start: HEAD {pre['git_commit']}, Y {pre['code_commit']}, addendum {pre['addendum_sha256'][:12]}, "
          f"tasks {','.join(tasks)}, data {n_pinned} files match data.sha256", flush=True)
    for f in design(tasks):
        out = OUT / f"{key(f)}.json"
        if out.exists():
            continue
        if free_disk_gb(ROOT) < MIN_FREE_DISK_GB:
            print(f"STOP: free disk {free_disk_gb(ROOT):.1f} GB < {MIN_FREE_DISK_GB} GB", flush=True)
            return EXIT_DISK
        t0 = time.time()
        env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
        with open(out.with_suffix(".log"), "w") as log:
            r = subprocess.run([sys.executable, "-W", "ignore", __file__, "_fit", json.dumps(f), str(out)],
                               stdout=log, stderr=subprocess.STDOUT, env=env)
        print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {key(f)}: exit {r.returncode}, {time.time() - t0:.0f} s", flush=True)
        if r.returncode != 0 or not out.exists():
            with open(OUT / "failures.jsonl", "a") as fl:
                fl.write(json.dumps(dict(key=key(f), exit=r.returncode, log=str(out.with_suffix(".log")),
                                         time=time.strftime("%Y-%m-%dT%H:%M:%S"))) + "\n")
            print(f"STOP: fit failed, see {out.with_suffix('.log')} (not retried)", flush=True)
            return EXIT_FIT_FAILED
    print("done", flush=True)
    return 0


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "_fit":
        fit_one(json.loads(argv[1]), Path(argv[2]))
        return 0
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default=None, help="comma list of tasks in the plan (default: all of them, now A)")
    ap.add_argument("--list", action="store_true", help="print the design and run nothing")
    a = ap.parse_args(argv)
    tasks = parse_tasks(a.tasks)
    if a.list:
        fits = design(tasks)
        for f in fits:
            print(key(f))
        g = sum(f["kind"] == "graph" for f in fits)
        print(f"{len(fits)} fits: {g} graph, {len(fits) - g} LightGBM; fanouts "
              + ", ".join(f"{t} {FANOUT[t]}" for t in tasks), file=sys.stderr)
        return 0
    return run(tasks)


if __name__ == "__main__":
    sys.exit(main())
