"""Planted gates G1 to G7 from validation records (reports/planted_gates.md has the definitions). No fits here.

Units: generator seed 0, model seeds 0 and 1. delta_cell = 0.10 x (mean SHARE no-edge - row-oracle) for a signal
cell; the null cell's tolerance is the smallest delta among the four signal cells (review decision 2026-12-23).
"""
from __future__ import annotations

import json
import statistics as st
from pathlib import Path

import numpy as np

SIGNAL = ("R30_uniform_shared_g0", "R30_uniform_distinct_g0", "R30_heavy_shared_g0", "R30_heavy_distinct_g0")
NULL = "R30_heavy_null_g0"


def _vals(R, cell, model, mode, seeds=(0, 1), shared=1):
    return [R[f"{cell}__{model}__{mode}__s{s}__map{shared}"]["val_metric"] for s in seeds]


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


def load(records_dir: Path, oracle_dir: Path):
    R = {f.stem: json.loads(f.read_text()) for f in Path(records_dir).glob("*.json")}
    O = {}
    for f in Path(oracle_dir).glob("*.json"):
        d = json.loads(f.read_text())
        O[d["cell"]] = d
    return R, O


def gate_report(records_dir: Path, oracle_dir: Path) -> str:
    res = evaluate_gates(*load(records_dir, oracle_dir))
    lines = ["| cell | oracle | row-oracle | mean-pred | SHARE real | shuffled | none | LGBM snapshot | delta | SDD | gates |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for c, x in res["cells"].items():
        gates = ", ".join(f"{k} {'pass' if v else 'FAIL'}" for k, v in sorted(x["gates"].items()))
        lines.append(f"| {c} | {x['oracle']:.4f} | {x['row_oracle']:.4f} | {x['mean_pred']:.4f} | {x['real']:.4f} "
                     f"({x['real_sd']:.4f}) | {x['shuffled']:.4f} ({x['shuffled_sd']:.4f}) | {x['none']:.4f} | "
                     f"{x['lgbm_snapshot']:.4f} | {x['delta']:.4f} | {x['sdd']:.4f} | {gates} |")
    lines.append(f"\nNull-cell tolerance (smallest signal-cell delta): {res['null_tolerance']:.4f}. "
                 f"All gates pass: {res['all_pass']}.")
    return "\n".join(lines)
