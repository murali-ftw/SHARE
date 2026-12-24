# Phase 01: Stage A on rel-trial

**Status:** finished and locked. 190 of 190 fits ([stageA_run_notes.md](../../reports/01-stage-a-rel-trial/stageA_run_notes.md)).

**Question.** On rel-trial, does SHARE differ from RGCN and RGAT when the data, features, sampler and training settings are identical? Each task gets its own answer ([addendum.md](../../prereg/addendum.md) §1).

**Answer.** No pre-registered comparison found a difference between SHARE and RGCN or RGAT. SHARE and RGAT are labelled "equivalent" on both tasks. SHARE and RGCN are labelled "no detectable difference" on both tasks.

| Item | Where |
|---|---|
| Pre-registration | [prereg/addendum.md](../../prereg/addendum.md), locked by [prereg/LOCK](../../prereg/LOCK) |
| Tag | `stageA-locked` |
| Pinned code commit | `c40d7719cd644e15b60002f5d4890dc0613ab11f` |
| Reports | [reports/01-stage-a-rel-trial](../../reports/01-stage-a-rel-trial/README.md) and [reports/common](../../reports/common/README.md) |
| Scripts | [scripts/01-stage-a-rel-trial](../../scripts/01-stage-a-rel-trial/README.md) and [scripts/common](../../scripts/common/README.md) |
| Dataset, tasks, models | [dataset.md](../dataset.md), [usecase.md](../usecase.md), [models.md](../models.md) |

## Results (test split)

These are copied from [stageA_results.md](../../reports/01-stage-a-rel-trial/stageA_results.md): code commit `c40d771`, 190 of 190 fits ([stageA_run_notes.md](../../reports/01-stage-a-rel-trial/stageA_run_notes.md)). Values are means over seeds with 95% t-intervals.

### study-outcome

(ROC-AUC, higher is better; 825 test rows)

| Arm | Seeds | Mean | 95% interval | SD |
|---|---|---|---|---|
| SHARE | 10 | 0.7126 | [0.7070, 0.7182] | 0.0078 |
| RGCN | 10 | 0.7066 | [0.7025, 0.7107] | 0.0058 |
| RGAT | 10 | 0.7098 | [0.7058, 0.7138] | 0.0056 |
| GAT | 10 | 0.7095 | [0.7045, 0.7146] | 0.0071 |
| GraphSAGE | 10 | 0.7026 | [0.6981, 0.7072] | 0.0064 |
| SHARE, no edges | 10 | 0.6927 | [0.6882, 0.6972] | 0.0063 |
| SHARE, cohort shuffle | 10 | 0.6837 | [0.6764, 0.6909] | 0.0101 |
| SHARE, global shuffle | 5 | 0.6702 | [0.6612, 0.6791] | 0.0072 |
| LightGBM snapshot | 10 | 0.7037 | [0.6995, 0.7079] | 0.0059 |
| LightGBM snapshot + aggregates | 10 | 0.7019 | [0.6974, 0.7064] | 0.0063 |

### study-adverse

(NMAE, lower is better; 3,098 test rows)

| Arm | Seeds | Mean | 95% interval | SD |
|---|---|---|---|---|
| SHARE | 10 | 0.1432 | [0.1423, 0.1441] | 0.0013 |
| RGCN | 10 | 0.1411 | [0.1397, 0.1426] | 0.0020 |
| RGAT | 10 | 0.1435 | [0.1425, 0.1445] | 0.0014 |
| GAT | 10 | 0.1426 | [0.1418, 0.1434] | 0.0011 |
| GraphSAGE | 10 | 0.1410 | [0.1400, 0.1421] | 0.0015 |
| SHARE, no edges | 10 | 0.1528 | [0.1523, 0.1532] | 0.0006 |
| SHARE, cohort shuffle | 10 | 0.1498 | [0.1490, 0.1506] | 0.0011 |
| SHARE, global shuffle | 5 | 0.1556 | [0.1533, 0.1579] | 0.0018 |
| LightGBM snapshot | 10 | 0.1280 | [0.1261, 0.1298] | 0.0026 |
| LightGBM snapshot + aggregates | 10 | 0.1214 | [0.1208, 0.1220] | 0.0008 |

### Pre-registered comparisons

(positive = A better). "Seed" is the paired seed estimate with its 95% interval. "Boot" is the bootstrap 95% interval.

| # | A vs B | study-outcome: seed [95%]; boot [95%] | Label | study-adverse: seed [95%]; boot [95%] | Label |
|---|---|---|---|---|---|
| 1 | SHARE vs RGCN | +0.0060 [+0.0008, +0.0112]; [+0.0001, +0.0122] | no detectable difference | −0.0020 [−0.0039, −0.0002]; [−0.0046, +0.0002] | no detectable difference |
| 2 | SHARE vs RGAT | +0.0028 [−0.0028, +0.0085]; [−0.0003, +0.0064] | equivalent | +0.0004 [−0.0008, +0.0015]; [−0.0004, +0.0012] | equivalent |
| 3 | SHARE vs SHARE, cohort shuffle | +0.0289 [+0.0212, +0.0367]; [+0.0105, +0.0484] | difference, in A's favour | +0.0067 [+0.0059, +0.0074]; [+0.0045, +0.0089] | difference, in A's favour |
| 4 | SHARE vs SHARE, no edges | +0.0200 [+0.0115, +0.0284]; [+0.0009, +0.0412] | no detectable difference | +0.0096 [+0.0086, +0.0106]; [+0.0073, +0.0119] | difference, in A's favour |
| 5 | SHARE vs LightGBM snapshot + aggregates | +0.0107 [+0.0049, +0.0165]; [−0.0102, +0.0331] | no detectable difference | −0.0218 [−0.0225, −0.0210]; [−0.0341, −0.0110] | difference, in B's favour |
| 6 | RGAT vs RGCN | +0.0032 [−0.0016, +0.0080]; [−0.0024, +0.0089] | equivalent | −0.0024 [−0.0041, −0.0007]; [−0.0054, +0.0003] | no detectable difference |

GAT and GraphSAGE were exploratory arms. They get intervals and unadjusted p-values but no label. Their comparisons are in [stageA_results.md](../../reports/01-stage-a-rel-trial/stageA_results.md) and in the [overview](../00-overview/README.md).

**Interim look.** At 112 of 190 fits, per-arm means and SDs of the test metric were shown to the study owner at their request. No setting, seed or analysis choice changed ([stageA_run_notes.md](../../reports/01-stage-a-rel-trial/stageA_run_notes.md)).

What these results do and do not support is in the [overview](../00-overview/README.md).
