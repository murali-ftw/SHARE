# Equivalence deltas (AdventureWorks step 6, validation only)

Rule fixed by Murali on 2026-12-25, before any test result, from validation only (SHARE2 `docs/decisions.md`). Written by `scripts/04-adventureworks/aw_deltas.py` from the gate records (SHARE, real edges, seeds 0, 1, 2, edge-wise layer; see gates.md).

- D, R, A (ROC-AUC): delta = 0.01, as in Stage A.
- P (NMAE): delta = 0.0133 x the mean validation NMAE of SHARE with real edges in the P gate, rounded to 4 decimals. Stage A used 0.002 against a validation NMAE of 0.1507 (ratio 0.0133).
- 2 x SD is twice the validation seed SD (ddof 1) of SHARE with real edges. Where it exceeds delta, equivalence cannot be demonstrated at that delta for that task. Delta is not changed to fit the noise.

| task | metric | SHARE real, val mean | val seed SD | 2 x SD | delta | 2 x SD > delta |
|---|---|---|---|---|---|---|
| D | roc_auc | 0.8079 | 0.0013 | 0.0026 | 0.0100 | no |
| R | roc_auc | 0.7061 | 0.0628 | 0.1257 | 0.0100 | yes |
| A | roc_auc | 0.7250 | 0.0020 | 0.0040 | 0.0100 | no |
| P | nmae | 0.7705 | 0.0446 | 0.0892 | 0.0102 | yes |

- **Task R: equivalence cannot be demonstrated at delta = 0.0100.** The validation seed noise alone (2 x SD = 0.1257) exceeds delta, so an 'equivalent' label is not expected to be reachable for this task; 'no detectable difference' is never read as equivalence.
- **Task P: equivalence cannot be demonstrated at delta = 0.0102.** The validation seed noise alone (2 x SD = 0.0892) exceeds delta, so an 'equivalent' label is not expected to be reachable for this task; 'no detectable difference' is never read as equivalence.

The seed SD comes from three gate seeds; the main run uses ten seeds and the entity bootstrap, so the final interval widths are not known until the test run.
