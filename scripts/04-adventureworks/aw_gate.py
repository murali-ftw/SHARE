"""Admissibility gate for AdventureWorks (step 5), VALIDATION ONLY, Stage A G3 protocol
(prereg/addendum.md sections 8, 9, 14; reports/01-stage-a-rel-trial/gates_depth3.md):

- SHARE, seeds 0, 1, 2, each in a fresh process, depth 3, fanout [10, 10, 10], batch 512, full fits (at most 50
  epochs, patience 4), on real edges and on cohort-shuffled edges (permutation seed 2026 + run seed).
- LightGBM snapshot + neighbour aggregates, seed 0, one fit.
- PASS if (a) the real-edge mean beats the cohort-shuffle mean in the metric's good direction by more than
  2 x the larger of the two seed SDs (sample SD, ddof 1), and (b) LightGBM + aggregates is not within
  2 x the real-edge seed SD of the real-edge SHARE mean. Plus the 2,000-row minimum on the test split
  (row count only, docs/usecase.md section 2). A task that fails leaves the plan. Its label says which criterion
  failed (verdict()): (a) failing means seed noise exceeds the gap (inconclusive, not evidence of no signal); (a) met
  but (b) failing means the flat baseline ties SHARE. Labels only; the rule is unchanged.

    PYTHONPATH=src .venv/bin/python scripts/04-adventureworks/aw_gate.py run      # resumable: existing records are skipped
    PYTHONPATH=src .venv/bin/python scripts/04-adventureworks/aw_gate.py report   # writes docs/04-adventureworks/gates.md
"""
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "runs/aw/gate"
PY = sys.executable
ORDER = ("A", "D", "R", "P")
SEEDS = (0, 1, 2)
MODES = ("real", "shuffled_cohort")
DEPTH = 3
MIN_TEST_ROWS = 2000
# Per-task graph setting (fanout per hop, layer implementation). Stage A: [10, 10, 10]. Changed per task after the
# timing probes (docs/04-adventureworks/fanout.md; SHARE2 docs/decisions.md, deviation 7); chosen from timing and
# subgraph size only. "edgewise" = spatial.aw_layers (same function as the ported layer, per-edge messages).
# Final setting (Murali, 2026-12-25): edge-wise layer for every task; R fanout [5, 3, 3] (12 h cap), D, A, P [10, 10, 10].
# The earlier D and A records (ported layer) are kept in runs/aw/gate_ported/ and reported in an appendix.
SETTING = {"D": ([10, 10, 10], "edgewise"), "A": ([10, 10, 10], "edgewise"), "R": ([5, 3, 3], "edgewise"),
           "P": ([10, 10, 10], "edgewise")}
PORTED = ROOT / "runs/aw/gate_ported"


def check_record(task, out):
    """A finished record is reused only if it was fitted with this task's current setting."""
    r = json.loads(out.read_text())
    if "fanouts" not in r.get("settings", {}):  # LightGBM: no graph setting
        return
    f, layer = SETTING[task]
    got = (r["settings"]["fanouts"], r.get("layer_impl", "ported"))
    if list(got) != [f, layer]:
        sys.exit(f"STOP: {out.name} was fitted with {got}, current setting for {task} is {(f, layer)}; "
                 "move the stale record to runs/aw/gate_superseded/ first")


def rec_path(task, model, mode, seed):
    return RUNS / f"{task}_{model}_{mode}_s{seed}.json"


def run():
    RUNS.mkdir(parents=True, exist_ok=True)
    env = {**__import__("os").environ, "PYTHONPATH": str(ROOT / "src")}
    for task in ORDER:
        if SETTING[task] is None:
            print(f"{task}: no setting (fanout probes: STOP), skipped", flush=True)
            continue
        jobs = [("lgbm_snapshot_agg", "tabular", 0)] + [("share", m, s) for s in SEEDS for m in MODES]
        for model, mode, seed in jobs:
            out = rec_path(task, model, mode, seed)
            if out.exists():
                check_record(task, out)
                continue
            if model.startswith("lgbm"):
                cmd = [PY, "-W", "ignore", str(ROOT / "scripts/04-adventureworks/aw_lgbm.py"), "--task", task,
                       "--model", model, "--seed", str(seed), "--out", str(out)]
            else:
                f, layer = SETTING[task]
                cmd = [PY, "-W", "ignore", str(ROOT / "scripts/04-adventureworks/aw_fit.py"), "--task", task, "--model",
                       model, "--mode", mode, "--seed", str(seed), "--depth", str(DEPTH),
                       "--fanouts", ",".join(map(str, f)), "--layer", layer, "--out", str(out)]
            t0 = time.time()
            with open(out.with_suffix(".log"), "w") as log:
                r = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
            print(f"{time.strftime('%H:%M:%S')} {task} {model} {mode} s{seed}: exit {r.returncode}, "
                  f"{time.time() - t0:.0f} s", flush=True)
            if r.returncode != 0:
                print(f"STOP: fit failed, see {out.with_suffix('.log')}", flush=True)
                sys.exit(1)


def cohort_table(g, A):
    from spatial.controls import forward_types
    _, stats = A.shuffle_graph(g, run_seed=0, cohort=True)
    by_rel = {s["relation"]: s for s in stats}
    rows = []
    for et in forward_types(g):
        rel = f"{et[0]}.{et[1][4:]} -> {et[2]}"
        _, counts = np.unique(g.edge_time[et], return_counts=True)
        s = by_rel[rel]
        rows.append((rel, int(len(g.edge_time[et])), len(counts), int(counts.min()), int(np.median(counts)),
                     int(counts.max()), float(s["pct_endpoint_changed"]), bool(s["floor_exempt"]),
                     bool(s.get("cohort_degrees_identical", True))))
    return rows


def verdict(usable, a_ok, b_ok, gap_a, gap_b, metric):
    """Label for the gate outcome. Wording only; PASS = a_ok and b_ok and enough test rows (unchanged)."""
    if usable:
        return "usable"
    if not a_ok:
        return "gate not passed: seed noise exceeds the gap (inconclusive, not evidence of no signal)"
    if not b_ok:
        unit = " AUC" if metric == "roc_auc" else ""
        return (f"gate not passed: criterion (b) fails, flat baseline ties SHARE ({gap_b:.4f} apart); "
                f"real-vs-shuffle gap {gap_a:+.4f}{unit}")
    return "gate not passed: fewer than 2,000 test rows"


def report():
    sys.path.insert(0, str(ROOT / "src"))
    from spatial import aw_data as A
    from spatial.graph import build_graph
    ds = A.load_dataset()
    lines = ["# Admissibility gate (AdventureWorks step 5, validation only)", "",
             "Stage A G3 protocol (prereg/addendum.md; reports/01-stage-a-rel-trial/gates_depth3.md), unchanged except depth "
             "(3, see timing.md), the shuffle-floor exemption (see loader.md), the edge-wise layer (spatial/aw_layers.py, "
             "same function as the ported layer) and R's fanout [5, 3, 3] (fanout.md). SHARE seeds 0, 1, 2, fresh process "
             "each, full fits (at most 50 epochs, patience 4), depth 3, batch 512; fanout per task: "
             + ", ".join(f"{t} {SETTING[t][0]}" for t in ORDER) + ". LightGBM + neighbour "
             "aggregates: seed 0, one fit. SD = sample SD (ddof 1). No test label read and no test metric computed; test "
             "rows are counted only.", "",
             "PASS if (a) real - cohort shuffle (in the metric's good direction) > 2 x the larger seed SD, and (b) "
             "|LightGBM+agg - real| > 2 x the real-edge seed SD, and the test split has >= 2,000 rows. Otherwise the task "
             "leaves the plan. Labels: criterion (a) failing = seed noise exceeds the gap (inconclusive, not evidence of no "
             "signal); (a) met but (b) failing = the flat baseline ties SHARE. Criterion (b) is Stage A's G3 rule; on D it is "
             "the criterion that excluded the task.", ""]
    summary, per_seed = [], []
    for task in ORDER:
        t = A.load_task(ds, task)
        metric = t.metrics[0].__name__
        sign = 1 if metric == "roc_auc" else -1
        for m in MODES:
            for sd in SEEDS:
                check_record(task, rec_path(task, "share", m, sd))
        vals = {m: [json.loads(rec_path(task, "share", m, s).read_text())["val_metric"] for s in SEEDS] for m in MODES}
        ep = {m: [json.loads(rec_path(task, "share", m, s).read_text())["epochs_run"] for s in SEEDS] for m in MODES}
        sec = {m: [json.loads(rec_path(task, "share", m, s).read_text())["seconds_total"] for s in SEEDS] for m in MODES}
        rss = max(json.loads(rec_path(task, "share", m, s).read_text())["peak_rss_gb"] for s in SEEDS for m in MODES)
        lg = json.loads(rec_path(task, "lgbm_snapshot_agg", "tabular", 0).read_text())
        mr, ms = np.mean(vals["real"]), np.mean(vals["shuffled_cohort"])
        sr, ss = np.std(vals["real"], ddof=1), np.std(vals["shuffled_cohort"], ddof=1)
        gap_a, thr_a = sign * (mr - ms), 2 * max(sr, ss)
        gap_b, thr_b = abs(lg["val_metric"] - mr), 2 * sr
        n_test = t.n_rows("test")
        a_ok, b_ok, rows_ok = gap_a > thr_a, gap_b > thr_b, n_test >= MIN_TEST_ROWS
        usable = a_ok and b_ok and rows_ok
        better_lgbm = sign * (lg["val_metric"] - mr) > 0
        label = verdict(usable, a_ok, b_ok, gap_a, gap_b, metric)
        summary.append((task, metric, gap_a, thr_a, gap_b, thr_b, n_test, label, a_ok, b_ok))
        per_seed.append((task, metric, [sign * (r - c) for r, c in zip(vals["real"], vals["shuffled_cohort"])]))
        lines += [f"## Task {task} ({metric}, {'higher' if sign > 0 else 'lower'} is better; fanout {SETTING[task][0]}, "
                  f"{SETTING[task][1]} layer)", "",
                  "| Arm | Seed 0 | Seed 1 | Seed 2 | Mean | SD | epochs run | seconds per fit |", "|---|---|---|---|---|---|---|---|"]
        for m, lab in (("real", "SHARE, real edges"), ("shuffled_cohort", "SHARE, cohort shuffle")):
            v = vals[m]
            lines.append(f"| {lab} | {v[0]:.4f} | {v[1]:.4f} | {v[2]:.4f} | {np.mean(v):.4f} | {np.std(v, ddof=1):.4f} | "
                         f"{', '.join(map(str, ep[m]))} | {', '.join(f'{x:.0f}' for x in sec[m])} |")
        lines += [f"| LightGBM snapshot + neighbour aggregates | {lg['val_metric']:.4f} | | | {lg['val_metric']:.4f} | (one fit) | "
                  f"best iteration {lg['best_iteration']} | {lg['seconds_total']:.0f} |", "",
                  f"- (a) real - cohort shuffle = {gap_a:+.4f} vs threshold {thr_a:.4f}: {'met' if a_ok else 'NOT met'}.",
                  f"- (b) |LightGBM+agg - real| = {gap_b:.4f} vs threshold {thr_b:.4f}: {'met' if b_ok else 'NOT met'}. "
                  f"LightGBM + aggregates is {'better' if better_lgbm else 'worse'} than real-edge SHARE.",
                  f"- Test rows: {n_test:,} (minimum 2,000): {'met' if rows_ok else 'NOT met'}.",
                  f"- Peak RSS over the six SHARE fits: {rss:.2f} GB.",
                  f"- **{'USABLE' if usable else label}.**", ""]
    g = build_graph(A.get_database())
    rows = cohort_table(g, A)
    lines += ["## Cohort sizes per shuffled relation (cohort shuffle, run seed 0)", "",
              "A cohort is the set of edge rows of one relation with the same edge timestamp; parents are permuted only "
              "within a cohort. Relations whose child table is static have one cohort.", "",
              "| relation | edges | cohorts | min | median | max cohort size | % endpoints changed | floor exempt | cohort degrees identical |",
              "|---|---|---|---|---|---|---|---|---|"]
    lines += [f"| {r[0]} | {r[1]:,} | {r[2]:,} | {r[3]:,} | {r[4]:,} | {r[5]:,} | {r[6]:.1f} | {'yes' if r[7] else ''} | {r[8]} |" for r in rows]
    lines += ["", "## Summary", "", "| task | metric | (a) gap vs 2 x larger SD | (b) gap vs 2 x real SD | test rows | verdict |",
              "|---|---|---|---|---|---|"]
    lines += [f"| {t} | {m} | {ga:+.4f} vs {ta:.4f} | {gb:.4f} vs {tb:.4f} | {n:,} | {u} |"
              for t, m, ga, ta, gb, tb, n, u, _, _ in summary]
    lines += ["", "## Per-seed real minus cohort shuffle (descriptive, not used for any verdict)", "",
              "Same seed paired, in the metric's good direction (positive = real edges better; for NMAE, shuffle - real).", "",
              "| task | metric | seed 0 | seed 1 | seed 2 | mean |", "|---|---|---|---|---|---|"]
    lines += [f"| {t} | {m} | {d[0]:+.4f} | {d[1]:+.4f} | {d[2]:+.4f} | {np.mean(d):+.4f} |" for t, m, d in per_seed]
    lines += ["", "## Appendix: earlier D and A gate fits with the ported layer (superseded, not used)", "",
              "Fitted before the edge-wise layer (fanout [10, 10, 10], same protocol). Kept for the record; the gate "
              "verdicts above use only the edge-wise fits.", "",
              "| task | arm | seed 0 | seed 1 | seed 2 | mean | SD | epochs run |", "|---|---|---|---|---|---|---|---|"]
    for task in ("D", "A"):
        for m in MODES:
            ps = [PORTED / f"{task}_share_{m}_s{sd}.json" for sd in SEEDS]
            if not all(p.exists() for p in ps):
                continue
            rr = [json.loads(p.read_text()) for p in ps]
            v = [r["val_metric"] for r in rr]
            lines.append(f"| {task} | {m} | {v[0]:.4f} | {v[1]:.4f} | {v[2]:.4f} | {np.mean(v):.4f} | "
                         f"{np.std(v, ddof=1):.4f} | {', '.join(str(r['epochs_run']) for r in rr)} |")
    txt = "\n".join(lines) + "\n"
    (ROOT / "docs/04-adventureworks/gates.md").write_text(txt)
    print(txt)


if __name__ == "__main__":
    {"run": run, "report": report}[sys.argv[1]]()
