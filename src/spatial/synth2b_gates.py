"""Synth2b gate table (T1, T2, T3, T3p) from validation records. No fits. The signal-cell formulas and thresholds are those of
synth2_gates.py, copied and not redefined (tests/test_synth2b.py compares the two on the same numbers).

Difference in scope only: synth2b has no null cell, so G4 (null cells only) and the null branch of G1 have nothing to
test. delta = 0.10 x (mean SHARE no-edge - row-oracle), per cell. A cell that fails a gate is dropped, never re-tuned.
T1 and T2 ran first (plan gates); T3 was added after their result (plan gates_t3), then T3p (plan
gates_vt). One code path for all four. V1 was dropped before any fit and has a line, no row.
"""
from __future__ import annotations

import statistics as st
from pathlib import Path

import numpy as np

from .planted_gates import _vals, load
from .synth2_runner import DROPPED_BEFORE_GATE as SYNTH2_DROPPED
from .synth2_runner import key
from .synth2b_runner import DROPPED_BEFORE_GATE, FORBIDDEN_IN_GATES, GATE_CELLS, gate_fits

GATES = ("G1", "G2", "G3", "G5", "G6", "G7")


def evaluate_gates(R: dict, O: dict) -> dict:
    """R: key -> record; O: cell -> oracle result. {cell: numbers and pass/fail per gate}."""
    assert not {r.split("__")[1] for r in R} & set(FORBIDDEN_IN_GATES), "a graph baseline was fitted in the gates"
    missing = [key(*f) for f in gate_fits() if key(*f) not in R] + [f"oracle {c}" for c in GATE_CELLS if c not in O]
    if missing:
        raise ValueError(f"gate records missing: {', '.join(missing)}")
    m, sd = (lambda x: float(np.mean(x))), (lambda x: float(st.stdev(x)))
    cells = {}
    for c in GATE_CELLS:
        re, sh, no = _vals(R, c, "share", "real"), _vals(R, c, "share", "shuffled_cohort"), _vals(R, c, "share", "none")
        lg, o = _vals(R, c, "lgbm_snapshot", "tabular"), O[c]
        x = dict(oracle=o["oracle_val_nmae"], row_oracle=o["row_oracle_val_nmae"], mean_pred=o["mean_val_nmae"],
                 real=m(re), real_sd=sd(re), shuffled=m(sh), shuffled_sd=sd(sh), none=m(no), none_sd=sd(no),
                 lgbm_snapshot=m(lg), gap=m(no) - o["row_oracle_val_nmae"])
        x["delta"] = 0.10 * x["gap"]
        x["sdd"] = 2.8 * np.sqrt(2) * x["real_sd"] / np.sqrt(6)
        x["gates"] = dict(
            G1=x["mean_pred"] - x["oracle"] >= 0.20,
            G2=abs(x["row_oracle"] - x["oracle"]) <= 0.02,
            G3=x["shuffled"] - x["real"] > 2 * max(x["real_sd"], x["shuffled_sd"]),
            G5=(x["none"] - x["real"]) / x["gap"] >= 0.5,
            G6=x["sdd"] <= x["delta"],
            G7=x["mean_pred"] - x["lgbm_snapshot"] <= x["delta"])
        cells[c] = x
    return cells


def gate_report(cells: dict) -> str:
    """synth2_gates' table, then the kept and the dropped cells."""
    lines = ["| cell | oracle | row-oracle | mean-pred | SHARE real | shuffled | none | LGBM snapshot | delta | SDD | gates |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for c, x in cells.items():
        gates = ", ".join(f"{k} {'pass' if v else 'FAIL'}" for k, v in sorted(x["gates"].items()))
        lines.append(f"| {c} | {x['oracle']:.4f} | {x['row_oracle']:.4f} | {x['mean_pred']:.4f} | {x['real']:.4f} "
                     f"({x['real_sd']:.4f}) | {x['shuffled']:.4f} ({x['shuffled_sd']:.4f}) | {x['none']:.4f} | "
                     f"{x['lgbm_snapshot']:.4f} | {x['delta']:.4f} | {x['sdd']:.4f} | {gates} |")
    lines.append("")
    for c, x in cells.items():
        failed = [k for k, v in x["gates"].items() if not v]
        numbers = (f"G1 {x['mean_pred'] - x['oracle']:.3f}, G2 {abs(x['row_oracle'] - x['oracle']):.3f}, "
                   f"G5 {(x['none'] - x['real']) / x['gap']:.3f}")
        lines.append(f"- **{c}: {'DROPPED, fails ' + ', '.join(failed) if failed else 'passes every gate'}** ({numbers}).")
    return "\n".join(lines)


def dropped_line() -> str:
    """V1, from the constants set before any fit."""
    v = DROPPED_BEFORE_GATE["V1"]
    return (f"- **V1_g0: DROPPED before any fit, fails {v['reason']}** (G1 {v['G1']:.3f} pass, G2 {v['G2']:.4f} FAIL; signal-only: "
            f"oracle {v['oracle']:.4f}, row-oracle {v['row_oracle']:.4f}, mean-pred {v['mean_pred']:.4f}).")


def dropped_notes() -> str:
    v, c = DROPPED_BEFORE_GATE["V1"], SYNTH2_DROPPED
    return (f"V1 ({v['rule']}): {v['rows_min']:,} to {v['rows_max']:,} rows per relation; the largest relation has "
            f"{v['largest_rows_per_node']} rows per node, {v['largest_rows_per_node_day_800']} visible on day 800; the sampler drops "
            f"{100 * v['visible_rows_dropped']:.1f}% of the visible rows at fanout 10, so G2 fails. In synth2, C4u "
            f"(G1 {c['C4u']['G1']:.3f}) and C4h (G1 {c['C4h']['G1']:.3f}) were dropped before any fit too, both by G1. No constant was changed after a check")


def write_report(records_dir: Path, oracle_dir: Path, path: Path) -> str:
    R, O = load(records_dir, oracle_dir)
    table = gate_report(evaluate_gates(R, O)) + "\n" + dropped_line()
    values = lambda k: ", ".join(sorted({str(R[key(*f)].get(k)) for f in gate_fits()}))
    commits = lambda c: ", ".join(sorted({f"{r.get('git_commit')} (tree: {r.get('tree_state')})" for r in
                                          (R[key(*f)] for f in gate_fits() if f[0] == c)}))
    path.write_text(f"""# Synth2b gates (T1: R = 100, T2: R = 300, T3: R = 60, T3p: R = 60 with the R0 rule)

Validation NMAE, generator seed 0, model seeds 0 and 1 (SD across model seeds in brackets). Output of `python -m spatial.synth2b_runner gates`. No test label was read.

{table}

- T3 was added after the T1 and T2 gate results were known. V1 and T3p were declared after those results, while T3's gate fits were running; T3p is the last cell. The T1, T2 and T3 rows come from their original records.
- Dropped before any fit: {dropped_notes()}.
- Gates and thresholds are synth2's (`docs/synth2/spec.md`), unchanged. G4 applies to null cells only and synth2b has none.
- delta = 0.10 x (SHARE no edges - row-oracle), per cell.
- Fitted for the gates: SHARE real, cohort-shuffled and no edges, and LightGBM snapshot. No RGCN, RGAT, GAT or GraphSAGE.
- SHARE layers: {', '.join(sorted({str(R[key(*f)].get('layer_impl')) for f in gate_fits() if f[1] == 'share'}))}.
- A cell that fails a gate is dropped and reported here, never re-tuned.
- Code commit of the fits: {'; '.join(f'{c}: {commits(c)}' for c in GATE_CELLS)}.
- Devices: {values('device')}. GPU: {values('gpu_name')}.
""")
    return table
