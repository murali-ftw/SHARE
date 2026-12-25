"""Olist gate and main run (prereg/addendum_olist.md). One fit per process, resumable. Shared parts come from
scripts/04-adventureworks/run_aw.py, which is imported and not edited.

    PYTHONPATH=src caffeinate -i .venv/bin/python scripts/07-olist/run_olist.py --gate          # validation only, no lock
    PYTHONPATH=src .venv/bin/python scripts/07-olist/run_olist.py --gate-report                 # -> docs/07-olist/gates.md
    PYTHONPATH=src caffeinate -i .venv/bin/python scripts/07-olist/run_olist.py                 # main run, needs the lock
    ... [--tasks O1] [--list] [--device cuda]                                    # subset / print the design / GPU fits

Two values must be set in spatial.olist_data first, or the run is refused: FANOUTS (both stages) and GATE_PASSED (main).

Gate, per task: SHARE on real edges and with the day-cohort shuffle, seeds 0-2, and LightGBM + aggregates, seed 0.
Pass: (a) real - shuffle > 2 x the larger seed SD, at least 2,000 test rows (counted only) and at least 150 positives in
train and in validation. AW's criterion (b) is reported and does not gate.

Main run, per task: the 75 graph fits of AW, SHARE with the day-cohort shuffle but real order-item and order-payment
edges (sensitivity, seeds 0-4), and three LightGBM arms x seeds 0-9: 80 graph fits, 110 in all. Start rule as run_aw.py,
checked by the parent and by every fit process before data is read: OLIST_LOCK, clean tree, only prereg/ changed since
the code commit (spatial.runner.preflight), and the data pin. The gate checks the data pin only and never opens the test
split. Stop rules as AW: a failed fit (logged, never retried silently), over 20 GB memory, under 30 GB free disk.

--device cuda runs the graph fits on the GPU (spatial.olist_device); LightGBM always runs on the CPU. Give the same
device every time: a stored graph record made on another device stops the run.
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

from spatial import olist_data, olist_lgbm, olist_pin  # noqa: E402  (no torch, no LightGBM)
from spatial.aw_pin import DataMismatch  # noqa: E402
from spatial.runner import RunRefused, preflight  # noqa: E402

_spec = importlib.util.spec_from_file_location("run_aw_for_olist", ROOT / "scripts/04-adventureworks/run_aw.py")
AW = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(AW)
key = AW.key

OUT = {"gate": ROOT / "runs/olist/gate", "main": ROOT / "runs/olist/main"}
GATE_REPORT = ROOT / "docs/07-olist/gates.md"
GATE_SEEDS = (0, 1, 2)
MIN_TEST_ROWS, MIN_POSITIVES = 2000, 150


def design(tasks, stage: str) -> list[dict]:
    if stage == "gate":
        arms = [("lgbm", "lgbm_snapshot_agg", "tabular", (0,)), ("graph", "share", "real", GATE_SEEDS),
                ("graph", "share", "shuffled_cohort", GATE_SEEDS)]
    else:
        arms = ([("graph", *c, AW.SEEDS) for c in AW.GRAPH_CONFIGS]
                + [("graph", "share", m, AW.GLOBAL_SHUFFLE_SEEDS) for m in ("shuffled_global", olist_data.OWN_KEPT)]
                + [("lgbm", m, "tabular", AW.SEEDS) for m in olist_lgbm.MODELS])
    return [dict(task=t, kind=k, model=m, mode=mode, seed=s, stage=stage) for t in tasks for k, m, mode, seeds in arms
            for s in seeds]


def parse_tasks(s: str | None, stage: str) -> list[str]:
    allowed = olist_data.OLIST_TASKS if stage == "gate" else olist_data.GATE_PASSED
    if allowed is None:
        raise SystemExit("spatial.olist_data.GATE_PASSED is not set: run the gate first")
    out = list(allowed) if not s else [x.strip().upper() for x in s.split(",")]
    if not out or len(set(out)) != len(out) or not set(out) <= set(allowed):
        raise SystemExit(f"--tasks must be distinct tasks from {','.join(allowed) or '(none passed the gate)'}; got {s!r}")
    return out


def check_start(stage: str) -> dict:
    """Every start condition. The gate needs no lock because it never opens the test split."""
    pre = preflight(ROOT, spec=olist_data.OLIST_LOCK) if stage == "main" else {}
    if olist_data.FANOUTS is None:
        raise RunRefused("spatial.olist_data.FANOUTS is not set (addendum section 5)")
    try:
        olist_pin.check()
    except DataMismatch as e:
        raise RunRefused(str(e)) from None
    return pre


def fit_one(f: dict, out: Path, device: str = "cpu") -> None:
    t0 = time.time()
    pre = check_start(f["stage"])
    kw = dict(with_test=f["stage"] == "main", pred_path=out.with_suffix(".npz"))
    if f["kind"] == "lgbm":
        rec = olist_lgbm.fit(f["task"], f["model"], f["seed"], **kw)
        rec["hardware"] = AW.hardware()
    else:
        from spatial import olist_fit
        import torch
        rec = olist_fit.fit(f["task"], f["model"], f["mode"], f["seed"], olist_data.FANOUTS, device=device,
                            log=lambda s: print(s, file=sys.stderr, flush=True), **kw)
        rec["hardware"] = {**AW.hardware(torch), "device": device}
    rec.update(key=key(f), stage=f["stage"],
               predictions_file=kw["pred_path"].name,  # in the record's own folder, so that the folder can be moved
               device=device if f["kind"] == "graph" else "cpu",
               epochs_trained=rec.get("epochs_run"),  # None for LightGBM, which has trees (best_iteration), not epochs
               wall_seconds=round(time.time() - t0, 2))  # this process, from its start checks to the end of the fit
    if pre:
        rec.update(head=pre["git_commit"], code_commit=pre["code_commit"], addendum_sha256=pre["addendum_sha256"])
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec, indent=1, default=float))
    tmp.rename(out)


def check_record(f: dict, rec: dict, pre: dict, device: str | None = None) -> None:
    """A stored record is reused only if it is this fit, with the current fanouts, code commit and addendum, and (graph
    fits, if `device` is given) that device."""
    want = {**{k: f[k] for k in ("task", "model", "mode", "seed", "stage")},
            **{k: pre[k] for k in ("code_commit", "addendum_sha256") if k in pre}}
    bad = {k: rec.get(k) for k, v in want.items() if rec.get(k) != v}
    if f["kind"] == "graph" and rec["settings"]["fanouts"] != olist_data.FANOUTS:
        bad["fanouts"] = rec["settings"]["fanouts"]
    if f["kind"] == "graph" and device is not None and rec.get("device") != device:
        bad["device"] = rec.get("device")
    if bad:
        raise SystemExit(f"STOP: stale record {key(f)}: {bad}; move it away first")


def run(tasks: list[str], stage: str, device: str = "cpu") -> int:
    try:
        pre = check_start(stage)
    except (RunRefused, PermissionError) as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return AW.EXIT_REFUSED
    folder = OUT[stage]
    folder.mkdir(parents=True, exist_ok=True)
    print(f"start {stage}: tasks {','.join(tasks)}, fanouts {olist_data.FANOUTS}, graph fits on {device}, {pre or 'validation only'}", flush=True)
    for f in design(tasks, stage):
        out, log = folder / f"{key(f)}.json", folder / f"{key(f)}.log"
        if out.exists():
            check_record(f, json.loads(out.read_text()), pre, device)
            continue
        if AW.free_disk_gb(ROOT) < AW.MIN_FREE_DISK_GB:
            print(f"STOP: free disk under {AW.MIN_FREE_DISK_GB} GB", flush=True)
            return AW.EXIT_DISK
        t0 = time.time()
        with open(log, "w") as lf:
            r = subprocess.run([sys.executable, "-W", "ignore", __file__, "_fit", json.dumps(f), str(out), device],
                               stdout=lf, stderr=subprocess.STDOUT, env={**os.environ, "PYTHONPATH": str(ROOT / "src")})
        now = time.strftime("%Y-%m-%dT%H:%M:%S")
        print(f"{now} {key(f)}: exit {r.returncode}, {time.time() - t0:.0f} s", flush=True)
        if r.returncode != 0 or not out.exists():
            with open(folder / "failures.jsonl", "a") as fl:
                fl.write(json.dumps(dict(key=key(f), exit=r.returncode, log=str(log), time=now)) + "\n")
            print(f"STOP: fit failed, see {log} (not retried)", flush=True)
            return AW.EXIT_FIT_FAILED
    print("done", flush=True)
    return 0


# ---- gate report ----
def gate_verdict(real, shuffled, lgbm: float, n_test: int, positives: dict) -> dict:
    """ROC-AUC on validation. Only (a), the test row count and the positives decide; (b) is carried along."""
    sd_real, sd_shuffled = float(np.std(real, ddof=1)), float(np.std(shuffled, ddof=1))
    v = dict(gap_a=float(np.mean(real) - np.mean(shuffled)), thr_a=2 * max(sd_real, sd_shuffled),
             diff_b=float(lgbm - np.mean(real)), thr_b=2 * sd_real)
    v["b_met"] = abs(v["diff_b"]) > v["thr_b"]
    failed = []
    if not v["gap_a"] > v["thr_a"]:
        failed.append("(a) the gap does not exceed seed noise (inconclusive, not evidence of no signal)")
    if n_test < MIN_TEST_ROWS:
        failed.append(f"fewer than {MIN_TEST_ROWS:,} test rows")
    if min(positives.values()) < MIN_POSITIVES:
        failed.append(f"fewer than {MIN_POSITIVES} positives in train or validation")
    return dict(v, passed=not failed, label="passed" if not failed else "not passed: " + "; ".join(failed))


def gate_report(tasks: list[str], counts=None) -> int:
    """counts(task) -> (test rows, positives per split); the default reads train and validation labels only."""
    def from_data(name):
        t = olist_data.load_task(olist_data.load_dataset(), name)
        return t.n_rows("test"), {sp: int(t.get_table(sp).df.label.sum()) for sp in ("train", "val")}
    lines = ["# Admissibility gate (Olist, validation only)", "",
             "Written by `scripts/07-olist/run_olist.py --gate-report`. SHARE seeds 0, 1, 2 on real edges and with the "
             f"day-cohort shuffle, fanouts {olist_data.FANOUTS}; LightGBM + aggregates, seed 0. Metric: validation ROC-AUC. "
             "SD: sample SD over the seeds. No test label is read; test rows are only counted.", "",
             f"**Rule.** A task passes if (a) real - shuffle > 2 x the larger seed SD, it has at least {MIN_TEST_ROWS:,} test "
             f"rows, and at least {MIN_POSITIVES} positives in train and in validation. Criterion (b) of AdventureWorks, "
             "|LightGBM - real| > 2 x the real-edge SD, is reported and does not gate.", "",
             "The shuffle also hides some rows from a seed, including items on its own order; see [shuffle.md](shuffle.md).", ""]
    summary = []
    for t in tasks:
        vals, devices = {}, set()
        for f in design([t], "gate"):
            p = OUT["gate"] / f"{key(f)}.json"
            if not p.exists():
                print(f"missing record {p.name}: the gate has not finished", file=sys.stderr)
                return 1
            rec = json.loads(p.read_text())
            check_record(f, rec, {})
            vals.setdefault(f["mode"], []).append(rec["val_metric"])
            if f["kind"] == "graph":
                devices.add(rec["device"])
        if len(devices) != 1:
            raise SystemExit(f"STOP: gate fits of {t} ran on different devices: {sorted(devices)}")
        n_test, positives = (counts or from_data)(t)
        real, shuffled, lg = vals["real"], vals["shuffled_cohort"], vals["tabular"][0]
        v = gate_verdict(real, shuffled, lg, n_test, positives)
        row = lambda name, x: (f"| {name} | " + " | ".join(f"{a:.4f}" for a in x)
                               + f" | {np.mean(x):.4f} | {np.std(x, ddof=1):.4f} |")
        lines += [f"## {t}", "", f"Graph fits ran on {devices.pop()}.", "", "| Arm | Seed 0 | Seed 1 | Seed 2 | Mean | SD |", "|---|---|---|---|---|---|",
                  row("SHARE, real edges", real), row("SHARE, day-cohort shuffle", shuffled),
                  f"| LightGBM snapshot + aggregates | {lg:.4f} | | | {lg:.4f} | one fit |", "",
                  f"- (a) real - shuffle = {v['gap_a']:+.4f}, threshold {v['thr_a']:.4f}.",
                  f"- (b), not gating: LightGBM - real = {v['diff_b']:+.4f}, threshold {v['thr_b']:.4f}: "
                  f"{'met' if v['b_met'] else 'not met'}.",
                  f"- Test rows: {n_test:,}. Positives: train {positives['train']:,}, validation {positives['val']:,}.",
                  f"- **{v['label']}**", ""]
        summary.append(f"| {t} | {v['gap_a']:+.4f} vs {v['thr_a']:.4f} | {v['label']} |")
    lines += ["## Summary", "", "| Task | (a) gap vs threshold | Verdict |", "|---|---|---|", *summary, ""]
    GATE_REPORT.write_text("\n".join(lines))
    print("\n".join(lines))
    return 0


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "_fit":
        fit_one(json.loads(argv[1]), Path(argv[2]), argv[3])
        return 0
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate", action="store_true", help="validation-only admissibility gate")
    ap.add_argument("--gate-report", action="store_true", help="apply the gate rule to the finished gate records")
    ap.add_argument("--tasks", default=None, help="comma list of tasks (default: all of the stage)")
    ap.add_argument("--list", action="store_true", help="print the design and run nothing")
    ap.add_argument("--device", default="cpu", choices=("cpu", "cuda"), help="device of the graph fits")
    a = ap.parse_args(argv)
    stage = "gate" if a.gate or a.gate_report else "main"
    tasks = parse_tasks(a.tasks, stage)
    if a.gate_report:
        return gate_report(tasks)
    if a.list:
        fits = design(tasks, stage)
        print("\n".join(key(f) for f in fits))
        print(f"{stage}: {len(fits)} fits, {sum(f['kind'] == 'graph' for f in fits)} graph", file=sys.stderr)
        return 0
    return run(tasks, stage, a.device)


if __name__ == "__main__":
    sys.exit(main())
