# Phase 02: basis-count sweep

**Status:** finished and locked. 100 new fits plus 20 reused Stage A records ([sweep_run_notes.md](../../reports/02-basis-sweep/sweep_run_notes.md), [addendum_sweep.md](../../prereg/addendum_sweep.md) §7).

**Answer.** On study-outcome, SHARE with B = 1, 4 and 10 is labelled "equivalent" to free per-relation weights. On study-adverse, all three comparisons are labelled "no detectable difference", so the sweep is inconclusive there.

| Item | Where |
|---|---|
| Pre-registration | [prereg/addendum_sweep.md](../../prereg/addendum_sweep.md), locked by [prereg/LOCK_sweep](../../prereg/LOCK_sweep) |
| Tag | `sweep-locked` |
| Pinned code commit | `5ccdb9547aeed72adca5fd46f5ff5aba29ebd515` |
| Reports | [reports/02-basis-sweep](../../reports/02-basis-sweep/README.md) |
| Code | `spatial.sweep_runner`, `spatial.sweep_analysis` |

## Results (test split)

§ numbers below refer to [prereg/addendum_sweep.md](../../prereg/addendum_sweep.md).

**Question.** SHARE builds each relation's weight from B shared basis matrices, and Stage A fixed B = 10. How does the test metric depend on B? And how does SHARE compare with one free weight matrix per directed edge type? ([prereg/addendum_sweep.md](../../prereg/addendum_sweep.md) §1)

**Arms.**
- B = 1, 2, 4, 8 and 30 were fit new, 10 seeds each per task.
- B = 30 means 30 independent 64 × 64 matrices, one per directed edge type, with no basis.
- B = 10 reuses the 10 Stage A records per task.
- All other settings are as in Stage A.
- The results come from [sweep_results_study-outcome.md](../../reports/02-basis-sweep/sweep_results_study-outcome.md) and [sweep_results_study-adverse.md](../../reports/02-basis-sweep/sweep_results_study-adverse.md). The code commit is `5ccdb95` and the records were made at `74b6569`.

**Means per arm** (10 seeds each, 95% t-interval):

| Arm | Parameters (total) | study-outcome ROC-AUC | study-adverse NMAE |
|---|---|---|---|
| B = 1 | 91,675 | 0.7098 [0.7072, 0.7125] | 0.1441 [0.1429, 0.1453] |
| B = 2 | 104,053 | 0.7110 [0.7070, 0.7151] | 0.1440 [0.1426, 0.1455] |
| B = 4 | 128,809 | 0.7097 [0.7068, 0.7127] | 0.1446 [0.1425, 0.1467] |
| B = 8 | 178,321 | 0.7106 [0.7071, 0.7141] | 0.1423 [0.1412, 0.1435] |
| B = 10 (Stage A records) | 203,077 | 0.7126 [0.7070, 0.7182] | 0.1432 [0.1423, 0.1441] |
| B = 30 (free per relation) | 447,937 | 0.7132 [0.7105, 0.7159] | 0.1432 [0.1410, 0.1455] |

**Primary comparisons** (positive = A better; Holm across these three, per task):

| # | A vs B | study-outcome: seed [95%]; boot [95%] | Label | study-adverse: seed [95%]; boot [95%] | Label |
|---|---|---|---|---|---|
| 1 | B = 10 vs B = 30 | −0.0006 [−0.0062, +0.0051]; [−0.0057, +0.0049] | equivalent | +0.0001 [−0.0024, +0.0025]; [−0.0009, +0.0010] | no detectable difference |
| 2 | B = 4 vs B = 30 | −0.0035 [−0.0082, +0.0013]; [−0.0095, +0.0030] | equivalent | −0.0014 [−0.0045, +0.0018]; [−0.0020, −0.0007] | no detectable difference |
| 3 | B = 1 vs B = 30 | −0.0033 [−0.0072, +0.0005]; [−0.0108, +0.0043] | equivalent | −0.0009 [−0.0032, +0.0015]; [−0.0015, −0.0002] | no detectable difference |

On study-adverse, comparisons 2 and 3 have bootstrap Holm p-values of 0.0030 and 0.0300, in B = 30's favour. Their seed Holm p-values are both 1.0000. A "difference" needs both, so the label is "no detectable difference".

**Curve shape**, by the fixed descriptive rule of §9. It describes the seed means and is not a test.
- study-outcome: **flat** (max − min of the seed means is below δ).
- study-adverse: **plateau**.

**Figures.**
- study-outcome: [metric against B](../../reports/02-basis-sweep/sweep_study-outcome_by_B.svg) and [metric against parameters](../../reports/02-basis-sweep/sweep_study-outcome_by_params.svg).
- study-adverse: [metric against B](../../reports/02-basis-sweep/sweep_study-adverse_by_B.svg) and [metric against parameters](../../reports/02-basis-sweep/sweep_study-adverse_by_params.svg).

**Parameters.** B = 10 has 244,860 fewer parameters than B = 30, which is 64% of B = 30's graph-layer parameters (§10).

**Cost per arm** (mean over seeds; seconds per fit / epochs run / peak memory in GB):

| Arm | study-outcome | study-adverse |
|---|---|---|
| B = 1 | 132 / 11.8 / 10.85 | 443 / 12.8 / 11.30 |
| B = 2 | 123 / 11.0 / 10.94 | 474 / 13.8 / 11.37 |
| B = 4 | 127 / 11.3 / 10.88 | 498 / 14.5 / 11.19 |
| B = 8 | 126 / 11.2 / 10.98 | 513 / 14.9 / 11.36 |
| B = 10 (Stage A) | 127 / 11.5 / 14.44 | 482 / 14.1 / 14.97 |
| B = 30 | 122 / 10.8 / 10.78 | 438 / 12.7 / 11.63 |

**Disclosure (§5.1).** Every arm except B = 10 was rescaled at initialisation, so that each layer's overall variance of W_r matches B = 10. Per-relation starting scales still differ between the basis path and the free path. Every comparison with an arm other than B = 10 includes that difference.

**The pre-written reading ([addendum_sweep.md](../../prereg/addendum_sweep.md) §10), applied per task:**
- **study-outcome, comparison 1 "equivalent":** "Sharing at B = 10 costs no accuracy beyond ±δ on this task, with 64% fewer graph-layer parameters."
- **study-outcome, B = 1 "equivalent" to B = 30:** "B = 1 keeps one scalar gain per relation. Beyond that, 30 separate matrices add no detectable accuracy within ±δ on this task."
- **study-adverse, "no detectable difference" in all three:** "The sweep does not separate the arms on this task. No claim about the cost or benefit of sharing is made." For comparison 1 alone: "The sweep cannot say whether sharing at B = 10 costs accuracy on this task."
- **No rel-trial-wide statement.** §10 allows a statement about rel-trial only when both tasks give the same label. Here the labels differ, so no statement about rel-trial as a whole is made.

The run is logged in [sweep_run_notes.md](../../reports/02-basis-sweep/sweep_run_notes.md), including one fit that was refused before it started and then rerun unchanged.

**Departure from the addendum.** The Part 1 report was committed on a side branch before Part 2 ran, at the owner's request. §2 says reports are committed only after both parts finish. No setting, seed, arm, comparison or analysis choice changed ([sweep_run_notes.md](../../reports/02-basis-sweep/sweep_run_notes.md)).
