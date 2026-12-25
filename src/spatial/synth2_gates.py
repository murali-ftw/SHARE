"""Synth2 gates G1 to G7 from validation records. Definitions and thresholds are those of planted_gates.py, copied and
not redefined (tests/test_synth2_runner.py compares the two on the same numbers); only the cell names differ. No fits.

Generator seed 0, model seeds 0 and 1. delta = 0.10 x (mean SHARE no-edge - row-oracle) for a signal cell; the null
cell's tolerance is the smallest delta among the signal cells. G6 keeps planted's sqrt(6) (3 generator x 2 model
seeds): the main run has more seeds, so this is the stricter reading.
"""
from __future__ import annotations

import statistics as st
from pathlib import Path

import numpy as np

from .planted_gates import _vals, load
from .synth2_runner import GATE_CELLS, NULL_CELL, cell_name, signal_cells

SIGNAL = tuple(cell_name(c, 0) for c in signal_cells(GATE_CELLS))
NULL = cell_name(NULL_CELL, 0)


def evaluate_gates(R: dict, O: dict) -> dict:
    """R: key -> record; O: cell -> oracle result. Returns per-cell numbers and pass/fail per gate."""
    m, sd = (lambda x: float(np.mean(x))), (lambda x: float(st.stdev(x)))
    cells = {}
    for c in SIGNAL + (NULL,):
        re, sh, no = _vals(R, c, "share", "real"), _vals(R, c, "share", "shuffled_cohort"), _vals(R, c, "share", "none")
        lg = _vals(R, c, "lgbm_snapshot", "tabular")
        o = O[c]
        cells[c] = dict(oracle=o["oracle_val_nmae"], row_oracle=o["row_oracle_val_nmae"], mean_pred=o["mean_val_nmae"],
                        real=m(re), real_sd=sd(re), shuffled=m(sh), shuffled_sd=sd(sh), none=m(no), none_sd=sd(no),
                        lgbm_snapshot=m(lg), gap=m(no) - o["row_oracle_val_nmae"])
    for c in SIGNAL:
        cells[c]["delta"] = 0.10 * cells[c]["gap"]
    tol = min(cells[c]["delta"] for c in SIGNAL)
    cells[NULL]["delta"] = tol
    for c, x in cells.items():
        g = {}
        if c == NULL:
            g["G1"] = abs(x["oracle"] - x["mean_pred"]) < 0.005
            g["G4"] = x["none"] - x["real"] <= 2 * max(x["real_sd"], x["none_sd"]) + 0.005
        else:
            g["G1"] = x["mean_pred"] - x["oracle"] >= 0.20
            g["G3"] = x["shuffled"] - x["real"] > 2 * max(x["real_sd"], x["shuffled_sd"])
            g["G5"] = (x["none"] - x["real"]) / x["gap"] >= 0.5
        g["G2"] = abs(x["row_oracle"] - x["oracle"]) <= 0.02
        x["sdd"] = 2.8 * np.sqrt(2) * x["real_sd"] / np.sqrt(6)
        g["G6"] = x["sdd"] <= x["delta"]
        g["G7"] = x["mean_pred"] - x["lgbm_snapshot"] <= x["delta"]
        x["gates"] = g
    return dict(cells=cells, null_tolerance=tol, all_pass=all(all(x["gates"].values()) for x in cells.values()))


def gate_report(records_dir: Path, oracle_dir: Path) -> str:
    res = evaluate_gates(*load(records_dir, oracle_dir))
    lines = ["| cell | oracle | row-oracle | mean-pred | SHARE real | shuffled | none | LGBM snapshot | delta | SDD | gates |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for c, x in res["cells"].items():
        gates = ", ".join(f"{k} {'pass' if v else 'FAIL'}" for k, v in sorted(x["gates"].items()))
        lines.append(f"| {c} | {x['oracle']:.4f} | {x['row_oracle']:.4f} | {x['mean_pred']:.4f} | {x['real']:.4f} "
                     f"({x['real_sd']:.4f}) | {x['shuffled']:.4f} ({x['shuffled_sd']:.4f}) | {x['none']:.4f} | "
                     f"{x['lgbm_snapshot']:.4f} | {x['delta']:.4f} | {x['sdd']:.4f} | {gates} |")
    failed = [c for c, x in res["cells"].items() if not all(x["gates"].values())]
    lines.append(f"\nNull-cell tolerance (smallest signal-cell delta): {res['null_tolerance']:.4f}. "
                 f"All gates pass: {res['all_pass']}." + (f" Cells that fail a gate: {', '.join(failed)}." if failed else ""))
    return "\n".join(lines)
