"""SupplyGraph (SCG) runner, modelled on scripts/04-adventureworks/run_aw.py. One fit per process, resumable.

    PYTHONPATH=src caffeinate -i .venv/bin/python scripts/06-supplygraph/run_scg.py --gate       # validation only
    PYTHONPATH=src .venv/bin/python scripts/06-supplygraph/run_scg.py --gate-report              # verdicts -> gates.md
    PYTHONPATH=src caffeinate -i .venv/bin/python scripts/06-supplygraph/run_scg.py              # main run (needs the lock)
    ... [--tasks T1,T3] [--list]                                                                # subset / print the design

Gate (needs no lock; no test value is parsed): per task, SHARE on real edges, SHARE without edges and LightGBM +
neighbour aggregates, seeds 0-9 = 30 fits; 150 for T1-T5. Records: runs/scg/gate/. PASS (GATE_HEADER, written to
docs/06-supplygraph/gates.md): (a) real beats no edges by more than 2 x the larger of the two seed SDs (ddof 1);
(b) |LightGBM+agg mean - real mean| > 2 x the real-edge SD; and >= 2,000 test rows (from the split definition).
AW's gate used the shuffled arm in (a); SCG does not, because its graph is too dense for a shuffle to change much.

Main run: start rule as run_aw.py, checked by the parent and again by every fit process before any data is read:
spatial.runner.preflight with the SCG lock (prereg/addendum_scg.md + prereg/LOCK_scg; committed addendum, clean tree,
only prereg/ changed after `Code commit:`) and the data pin docs/06-supplygraph/data.sha256. Design per task: SHARE,
RGCN, RGAT, GAT, GraphSAGE on real edges, SHARE shuffled, SHARE without edges, LightGBM own features, LightGBM +
aggregates, seeds 0-9 = 90 fits. There is no global shuffle arm (spatial.scg_data.shuffle_graph). After the gate, list
the tasks that did not pass in spatial.scg_data.GATE_EXCLUDED before the addendum is locked.

Stop rules as AW: a failed fit (logged to failures.jsonl, never retried silently), peak memory over 20 GB, free disk
under 30 GB. CPU only. The parent imports neither torch nor LightGBM.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from spatial import scg_data, scg_pin  # noqa: E402  (no torch)
from spatial.runner import RunRefused, preflight  # noqa: E402


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_aw = _load("run_aw_for_scg", ROOT / "scripts/04-adventureworks/run_aw.py")
hardware, free_disk_gb = _aw.hardware, _aw.free_disk_gb
MIN_FREE_DISK_GB = _aw.MIN_FREE_DISK_GB
EXIT_REFUSED, EXIT_FIT_FAILED, EXIT_DISK = _aw.EXIT_REFUSED, _aw.EXIT_FIT_FAILED, _aw.EXIT_DISK

OUT = {"main": ROOT / "runs" / "scg" / "main", "gate": ROOT / "runs" / "scg" / "gate"}
GATE_REPORT = ROOT / "docs" / "06-supplygraph" / "gates.md"
EXCLUDED = scg_data.GATE_EXCLUDED  # main run only; the gate always covers all five
TASK_ORDER = tuple(t for t in scg_data.SCG_TASKS if t not in EXCLUDED)
SEEDS = tuple(range(10))
SHUFFLE = "shuffled_cohort"  # the mode name spatial.controls and spatial.analysis use; the one SCG shuffle
GATE_ARMS = (("lgbm", "lgbm_snapshot_agg", "tabular"), ("graph", "share", "real"), ("graph", "share", "none"))
MAIN_ARMS = (("graph", "share", "real"), ("graph", "rgcn", "real"), ("graph", "rgat", "real"),
             ("graph", "gat", "real"), ("graph", "sage", "real"), ("graph", "share", SHUFFLE),
             ("graph", "share", "none"), ("lgbm", "lgbm_snapshot", "tabular"), ("lgbm", "lgbm_snapshot_agg", "tabular"))
MIN_TEST_ROWS = 2000
GATE_HEADER = """# Admissibility gate (SupplyGraph, validation only)

Written by `scripts/06-supplygraph/run_scg.py`. Per task T1-T5: SHARE on real edges, SHARE with no edges, and LightGBM with
neighbour aggregates, seeds 0-9 (150 fits). Metric on validation: ROC-AUC for T1 and T2 (higher is better), NMAE = MAE /
mean actual value of the validation rows, in original units, for T3-T5 (lower is better). SD = sample SD over the ten seeds
(ddof 1). No test value is read.

## Rule

A task passes if both hold, and the test split has at least 2,000 rows (2,160 by the split definition):

- (a) SHARE on real edges beats SHARE with no edges by more than 2 x the larger of the two seed SDs. "Beats" means a higher
  AUC for T1 and T2 and a lower NMAE for T3-T5.
- (b) |LightGBM + aggregates mean - SHARE real mean| > 2 x the SD of SHARE real.

A task that does not pass leaves the plan and no test number is opened for it. If (a) fails, the result is inconclusive, not
evidence of no signal.

## Why the shuffled arm is not used in the gate

AdventureWorks compared real with shuffled edges in (a). On SCG, 88% of product pairs are linked in some family, so
shuffling barely changes the graph, and a small real-minus-shuffled gap would not show that the graph is unhelpful. The
shuffled arm is kept in the main run. Limit of the rule used here: passing (a) shows that same-day information from other
products helps SHARE, not that the specific supply-chain links matter.

## Results

"""
FROZEN = dict(hidden=64, n_layers=3, n_bases=10, lr=1e-3, weight_decay=1e-4, clip=1.0, patience=4, max_epochs=50,
              batch_size=512)


def design(tasks, stage: str) -> list[dict]:
    arms = GATE_ARMS if stage == "gate" else MAIN_ARMS
    return [dict(task=t, kind=k, model=m, mode=mode, seed=s, stage=stage)
            for t in tasks for s in SEEDS for k, m, mode in arms]


def key(f: dict) -> str:
    return f"{f['task']}__{f['model']}__{f['mode']}__s{f['seed']}"


def parse_tasks(s: str | None, stage: str = "main") -> list[str]:
    allowed = scg_data.SCG_TASKS if stage == "gate" else TASK_ORDER
    if not s:
        return list(allowed)
    out = [x.strip().upper() for x in s.split(",") if x.strip()]
    gone = [x for x in out if x in EXCLUDED and x not in allowed]
    if gone:
        raise SystemExit("not in the plan (admissibility gate): " + "; ".join(f"{x}: {EXCLUDED[x]}" for x in gone))
    if not out or len(set(out)) != len(out) or any(x not in allowed for x in out):
        raise SystemExit(f"--tasks must be a comma list of distinct tasks from {','.join(allowed)}; got {s!r}")
    return out


def check_data(root: Path | None = None, manifest: Path = scg_pin.MANIFEST) -> int:
    try:
        return scg_pin.check(root, manifest)
    except scg_pin.DataMismatch as e:
        raise RunRefused(str(e)) from None


def fit_one(f: dict, out: Path) -> None:
    main_run = f["stage"] != "gate"  # only the main run may open the test split, and only behind the lock
    pre = preflight(ROOT, spec=scg_data.SCG_LOCK) if main_run else None
    check_data()
    pred = out.with_suffix(".npz")
    if f["kind"] == "lgbm":
        L = _load("scg_lgbm", ROOT / "scripts/06-supplygraph/scg_lgbm.py")
        rec = L.fit(f["task"], f["model"], f["seed"], with_test=main_run, pred_path=pred)
        rec["hardware"] = hardware()
    else:
        from spatial import scg_full
        import torch
        rec = scg_full.fit(f["task"], f["model"], f["mode"], f["seed"], with_test=main_run, pred_path=pred,
                           log=lambda s: print(s, file=sys.stderr, flush=True))
        rec["hardware"] = hardware(torch)
    rec.update(key=key(f), stage=f["stage"])
    if pre:
        rec.update(head=pre["git_commit"], code_commit=pre["code_commit"], addendum_sha256=pre["addendum_sha256"])
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec, indent=1, default=float))
    tmp.rename(out)


def check_record(f: dict, rec: dict) -> None:
    """A stored record is reused only if it is this fit under the frozen settings."""
    want = {k: f[k] for k in ("task", "model", "mode", "seed", "stage")}
    bad = {k: rec.get(k) for k, v in want.items() if rec.get(k) != v}
    if f["kind"] == "graph":
        bad.update({k: rec["settings"].get(k) for k, v in FROZEN.items() if rec["settings"].get(k) != v})
        if (rec.get("neighbourhood"), rec.get("layer_impl")) != ("full_same_day", "edgewise"):
            bad["path"] = (rec.get("neighbourhood"), rec.get("layer_impl"))
    if bad:
        raise SystemExit(f"STOP: stale record {key(f)}: {bad}; move it away first")


def run(tasks: list[str], stage: str) -> int:
    try:
        pre = preflight(ROOT, spec=scg_data.SCG_LOCK) if stage == "main" else None
        n = check_data()
    except (RunRefused, PermissionError) as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return EXIT_REFUSED
    folder = OUT[stage]
    folder.mkdir(parents=True, exist_ok=True)
    print(f"start {stage}: tasks {','.join(tasks)}, {n} data files match data.sha256"
          + (f", HEAD {pre['git_commit']}, Y {pre['code_commit']}, addendum {pre['addendum_sha256'][:12]}" if pre else
             ", validation only"), flush=True)
    for f in design(tasks, stage):
        out = folder / f"{key(f)}.json"
        if out.exists():
            check_record(f, json.loads(out.read_text()))
            continue
        if free_disk_gb(ROOT) < MIN_FREE_DISK_GB:
            print(f"STOP: free disk under {MIN_FREE_DISK_GB} GB", flush=True)
            return EXIT_DISK
        t0 = time.time()
        with open(out.with_suffix(".log"), "w") as log:
            r = subprocess.run([sys.executable, "-W", "ignore", __file__, "_fit", json.dumps(f), str(out)], stdout=log,
                               stderr=subprocess.STDOUT, env={**os.environ, "PYTHONPATH": str(ROOT / "src")})
        print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {key(f)}: exit {r.returncode}, {time.time() - t0:.0f} s", flush=True)
        if r.returncode != 0 or not out.exists():
            with open(folder / "failures.jsonl", "a") as fl:
                fl.write(json.dumps(dict(key=key(f), exit=r.returncode, log=str(out.with_suffix(".log")),
                                         time=time.strftime("%Y-%m-%dT%H:%M:%S"))) + "\n")
            print(f"STOP: fit failed, see {out.with_suffix('.log')} (not retried)", flush=True)
            return EXIT_FIT_FAILED
    print("done", flush=True)
    return 0


def gate_verdict(real, no_edges, lgbm, metric: str, n_test: int) -> dict:
    """The rule in GATE_HEADER, with means over the seeds of each arm."""
    sign = 1 if metric == "roc_auc" else -1
    sd_real, sd_none = float(np.std(real, ddof=1)), float(np.std(no_edges, ddof=1))
    gap_a, thr_a = float(sign * (np.mean(real) - np.mean(no_edges))), 2 * max(sd_real, sd_none)
    gap_b, thr_b = float(abs(np.mean(lgbm) - np.mean(real))), 2 * sd_real
    a_ok, b_ok, rows_ok = gap_a > thr_a, gap_b > thr_b, n_test >= MIN_TEST_ROWS
    if a_ok and b_ok and rows_ok:
        label = "usable"
    elif not a_ok:
        label = "gate not passed: seed noise exceeds the gap (inconclusive, not evidence of no signal)"
    elif not b_ok:
        label = "gate not passed: criterion (b) fails, flat baseline ties SHARE"
    else:
        label = "gate not passed: fewer than 2,000 test rows"
    return dict(gap_a=gap_a, thr_a=thr_a, gap_b=gap_b, thr_b=thr_b, usable=a_ok and b_ok and rows_ok, label=label,
                lgbm_better=bool(sign * (np.mean(lgbm) - np.mean(real)) > 0))


def gate_report(tasks: list[str]) -> int:
    lines = ["| task | metric | SHARE real, mean (SD) | SHARE no edges, mean (SD) | LightGBM + agg, mean (SD) | "
             "(a) gap vs threshold | (b) gap vs threshold | verdict |", "|---|---|---|---|---|---|---|---|"]
    for t in tasks:
        vals = {}
        for f in design([t], "gate"):
            p = OUT["gate"] / f"{key(f)}.json"
            if not p.exists():
                print(f"missing record {p.name}: the gate has not finished", file=sys.stderr)
                return 1
            rec = json.loads(p.read_text())
            check_record(f, rec)
            vals.setdefault((f["model"], f["mode"]), []).append(rec["val_metric"])
        real, none, lg = vals[("share", "real")], vals[("share", "none")], vals[("lgbm_snapshot_agg", "tabular")]
        metric = scg_data.TASKS[t][1]
        first, last = scg_data.SPLIT_DAYS["test"]
        v = gate_verdict(real, none, lg, metric, (last - first) * scg_data.N_PRODUCTS)
        cell = lambda x: f"{np.mean(x):.4f} ({np.std(x, ddof=1):.4f})"
        lines.append(f"| {t} | {metric} | {cell(real)} | {cell(none)} | {cell(lg)} | {v['gap_a']:+.4f} vs {v['thr_a']:.4f} "
                     f"| {v['gap_b']:.4f} vs {v['thr_b']:.4f} (LightGBM {'better' if v['lgbm_better'] else 'worse'}) "
                     f"| {v['label']} |")
    txt = GATE_HEADER + "\n".join(lines) + "\n"
    GATE_REPORT.write_text(txt)
    print(txt)
    return 0


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "_fit":
        fit_one(json.loads(argv[1]), Path(argv[2]))
        return 0
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate", action="store_true", help="validation-only admissibility gate")
    ap.add_argument("--gate-report", action="store_true", help="apply the gate rule to the finished gate records")
    ap.add_argument("--tasks", default=None, help="comma list of tasks (default: all in the plan)")
    ap.add_argument("--list", action="store_true", help="print the design and run nothing")
    a = ap.parse_args(argv)
    stage = "gate" if a.gate or a.gate_report else "main"
    tasks = parse_tasks(a.tasks, stage)
    if a.gate_report:
        return gate_report(tasks)
    if a.list:
        fits = design(tasks, stage)
        for f in fits:
            print(key(f))
        g = sum(f["kind"] == "graph" for f in fits)
        print(f"{stage}: {len(fits)} fits: {g} graph, {len(fits) - g} LightGBM", file=sys.stderr)
        return 0
    return run(tasks, stage)


if __name__ == "__main__":
    sys.exit(main())
