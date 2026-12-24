"""Equivalence deltas (step 6), VALIDATION ONLY, by the rule Murali fixed on 2026-12-25 before any test result:

- D, R, A (ROC-AUC): delta = 0.01, as in Stage A.
- P (NMAE): delta = 0.0133 x the mean validation NMAE of SHARE with real edges in the P gate (seeds 0, 1, 2),
  rounded to 4 decimals. Stage A: 0.002 against 0.1507 (0.002 / 0.1507 = 0.0133).
- Next to each delta: 2 x the validation seed SD (ddof 1) of SHARE real edges from the gate. Where 2 x SD > delta,
  equivalence cannot be demonstrated at that delta for that task; delta is not changed to fit the noise.

    PYTHONPATH=src python scripts/04-adventureworks/aw_deltas.py     # writes docs/04-adventureworks/deltas.md
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
GATE = ROOT / "runs/aw/gate"
TASKS = ("D", "R", "A", "P")
METRIC = {"D": "roc_auc", "R": "roc_auc", "A": "roc_auc", "P": "nmae"}
AUC_DELTA = 0.01
P_RATIO = 0.0133


def main():
    rows, deltas = [], {}
    for t in TASKS:
        recs = [json.loads((GATE / f"{t}_share_real_s{s}.json").read_text()) for s in (0, 1, 2)]
        assert all(r.get("layer_impl") == "edgewise" for r in recs), t
        v = np.array([r["val_metric"] for r in recs])
        mean, sd = float(v.mean()), float(v.std(ddof=1))
        delta = AUC_DELTA if METRIC[t] == "roc_auc" else round(P_RATIO * mean, 4)
        deltas[t] = delta
        rows.append((t, METRIC[t], mean, sd, 2 * sd, delta, 2 * sd > delta))
    lines = ["# Equivalence deltas (AdventureWorks step 6, validation only)", "",
             "Rule fixed by Murali on 2026-12-25, before any test result, from validation only (SHARE2 "
             "`docs/decisions.md`). Written by `scripts/04-adventureworks/aw_deltas.py` from the gate records "
             "(SHARE, real edges, seeds 0, 1, 2, edge-wise layer; see gates.md).", "",
             f"- D, R, A (ROC-AUC): delta = {AUC_DELTA}, as in Stage A.",
             f"- P (NMAE): delta = {P_RATIO} x the mean validation NMAE of SHARE with real edges in the P gate, rounded "
             "to 4 decimals. Stage A used 0.002 against a validation NMAE of 0.1507 (ratio 0.0133).",
             "- 2 x SD is twice the validation seed SD (ddof 1) of SHARE with real edges. Where it exceeds delta, "
             "equivalence cannot be demonstrated at that delta for that task. Delta is not changed to fit the noise.", "",
             "| task | metric | SHARE real, val mean | val seed SD | 2 x SD | delta | 2 x SD > delta |",
             "|---|---|---|---|---|---|---|"]
    for t, m, mean, sd, sd2, d, over in rows:
        lines.append(f"| {t} | {m} | {mean:.4f} | {sd:.4f} | {sd2:.4f} | {d:.4f} | {'yes' if over else 'no'} |")
    lines.append("")
    over = [r for r in rows if r[6]]
    for t, m, mean, sd, sd2, d, _ in over:
        lines.append(f"- **Task {t}: equivalence cannot be demonstrated at delta = {d:.4f}.** The validation seed noise "
                     f"alone (2 x SD = {sd2:.4f}) exceeds delta, so an 'equivalent' label is not expected to be reachable "
                     "for this task; 'no detectable difference' is never read as equivalence.")
    if not over:
        lines.append("- For every task, 2 x SD is at most delta.")
    lines += ["", "The seed SD comes from three gate seeds; the main run uses ten seeds and the entity bootstrap, so the "
              "final interval widths are not known until the test run.", ""]
    (ROOT / "docs/04-adventureworks/deltas.md").write_text("\n".join(lines))
    print("\n".join(lines))
    print(json.dumps(deltas))


if __name__ == "__main__":
    main()
