# Feasibility, gates G2 and G3, test lock (Phase 6, 2026-12-22)

Validation split only. No test label was read and no test metric computed. CPU only; `torch.use_deterministic_algorithms(True)` was on in every fit (recorded per fit).

## Test lock

`src/spatial/lock.py`: test labels and test metrics are available only through `lock.test_table` / `lock.evaluate_test`, and only when `prereg/addendum.md` is committed with no uncommitted changes and `prereg/LOCK` holds its sha256. `lock.guard_task` (applied by `spatial.data.load_task`) routes RelBench's own `task.get_table("test")` and `task.evaluate(pred)` without a target table (which RelBench resolves to the test table) through the same check. There is no flag or variable that bypasses it. `tests/test_lock.py` (4 tests, pass) proves it raises with no files, with a wrong hash, with an uncommitted addendum, and after the addendum is edited; that it opens only when all conditions hold (in a throwaway git repository); and that this repository is locked now.

## Settings used for every fit

Batch size 512 (chosen here; RelBench's usual value; not tuned), fanout [10, 10] per hop and per incoming edge type (the Phase 2 placeholder), evaluation batch 1024, torch threads 8, AdamW lr 0.001, weight decay 0.0001, clip 1.0, patience 4, epoch cap 3, hidden 64, 2 layers, B = 10. Sampler seeded per fit (numpy Generator from the run seed); validation subgraphs re-sampled from the same Generator state every epoch. One fresh process per fit, one fit at a time.

## Feasibility measurement (3 epochs, seed 0, real edges)

| Task | Model | Load + build graph (s) | Seconds per epoch | of which train | Batches per epoch | Peak RSS (GB) | Parameters (total / graph layers) |
|---|---|---|---|---|---|---|---|
| study-adverse | rgat | 6.5 | 4.48 | 4.37 | 85 | 8.22 | 164,953 / 98,520 |
| study-adverse | rgcn | 6.5 | 3.61 | 3.51 | 85 | 8.41 | 157,273 / 90,840 |
| study-adverse | share | 6.5 | 4.32 | 4.23 | 85 | 8.34 | 157,529 / 91,096 |
| study-outcome | rgat | 6.3 | 1.36 | 1.32 | 24 | 7.95 | 164,953 / 98,520 |
| study-outcome | rgcn | 6.3 | 1.10 | 1.06 | 24 | 8.11 | 157,273 / 90,840 |
| study-outcome | share | 6.3 | 1.32 | 1.28 | 24 | 8.41 | 157,529 / 91,096 |
| eligibilities-adult (timing only) | share | 8.3 | 10.20 | 10.05 | 459 | 6.97 | 143,705 / 91,096 |
| site-success (timing only) | share | 6.6 | 8.00 | 7.69 | 296 | 7.36 | 157,529 / 91,096 |

Peak RSS is the process's resident memory sampled every 0.2 s with psutil, including the loaded database (about 5.5 GB on its own, Phase 2).
site-success and eligibilities-adult were timed at the user's request (SHARE, seed 0, 3 epochs) and are used for nothing else; their metric values are not recorded. The first eligibilities-adult attempt failed before training: `ValueError: could not convert string to float: 't'` (its labels are stored as 't'/'f'). `spatial.data.labels` now maps t/true/yes/1 to 1 and f/false/no/0 to 0 and raises on anything else; the rerun is the row above. The failed attempt's log was overwritten by the rerun (it was in runs/, not a report); the error is recorded here.

## Extrapolation (ESTIMATES)

Time per fit = seconds per epoch x 50 (upper bound, epoch cap) or x 20 (typical), plus 6 s load and build. Real-edge seconds per epoch are the 3-epoch measurements above. Shuffled and no-edge seconds per epoch for SHARE are measured in the G3 fits; for RGCN and RGAT they are ESTIMATED by scaling SHARE's mode ratio. GAT and GraphSAGE were not measured; they are ESTIMATED at RGCN's time.

| Task | Model | Mode | Seconds per epoch | Fit, upper bound (min) | Fit, typical (min) |
|---|---|---|---|---|---|
| study-outcome | share | real | 1.32 | 1.2 | 0.5 |
| study-outcome | share | shuffled | 2.01 | 1.8 | 0.8 |
| study-outcome | share | none | 0.09 | 0.2 | 0.1 |
| study-outcome | rgcn | real | 1.10 | 1.0 | 0.5 |
| study-outcome | rgcn | shuffled | 1.68 (est.) | 1.5 | 0.7 |
| study-outcome | rgcn | none | 0.08 (est.) | 0.2 | 0.1 |
| study-outcome | rgat | real | 1.36 | 1.2 | 0.6 |
| study-outcome | rgat | shuffled | 2.08 (est.) | 1.8 | 0.8 |
| study-outcome | rgat | none | 0.10 (est.) | 0.2 | 0.1 |
| study-adverse | share | real | 4.32 | 3.7 | 1.5 |
| study-adverse | share | shuffled | 5.87 | 5.0 | 2.1 |
| study-adverse | share | none | 0.32 | 0.4 | 0.2 |
| study-adverse | rgcn | real | 3.61 | 3.1 | 1.3 |
| study-adverse | rgcn | shuffled | 4.91 (est.) | 4.2 | 1.7 |
| study-adverse | rgcn | none | 0.27 (est.) | 0.3 | 0.2 |
| study-adverse | rgat | real | 4.48 | 3.8 | 1.6 |
| study-adverse | rgat | shuffled | 6.08 (est.) | 5.2 | 2.1 |
| study-adverse | rgat | none | 0.33 (est.) | 0.4 | 0.2 |

- **Mac-only cut design** (SHARE, RGCN, RGAT real; SHARE shuffled and no-edge; 2 tasks; 3 seeds = 30 fits), run one at a time: ESTIMATE 1.1 h upper bound, 0.5 h typical.
- **Larger design** (SHARE, RGCN, RGAT in all three modes; GAT and GraphSAGE real; 2 tasks; 3 seeds = 66 fits): ESTIMATE 2.2 h upper bound, 0.9 h typical.
- For reference, the G3 SHARE fits stopped after 7 to 20 epochs (early stopping, patience 4).

## Gate G2 (memory and time)

PASS needs peak RSS < 18 GB and upper-bound time per fit <= 1.5 h. Measured peak RSS 8.41 GB (max over the six Stage A feasibility fits); upper-bound time per fit 3.8 min (max over SHARE, RGCN, RGAT, real edges). **G2 PASS.**
Shuffled-edge fits are slower per epoch (larger subgraphs, see reports/shuffle_visibility.md); the slowest measured G3 fit had 5.88 s per epoch and peak RSS 9.82 GB, also inside the gate.

## Gate G3 (graph matters), validation only

SHARE, seeds 0, 1, 2, each in a fresh process; real vs shuffled vs no edges; plus the two Phase 5 LightGBM baselines (seed 0; LightGBM with `deterministic=True`, one fit). Spread = sample standard deviation over the 3 seeds (ddof 1).

Rule, fixed in the prompt before any result: PASS if (a) the real-edge mean beats the shuffled-edge mean, in the metric's good direction, by more than 2 x the larger of the two seed standard deviations; and (b) the LightGBM + aggregates value is not within 2 x the real-edge seed standard deviation of the real-edge SHARE mean.

### study-outcome (roc_auc, higher is better)

| Arm | Seed 0 | Seed 1 | Seed 2 | Mean | SD |
|---|---|---|---|---|---|
| SHARE, real edges | 0.6555 | 0.6683 | 0.6599 | 0.6612 | 0.0065 |
| SHARE, shuffled edges | 0.6338 | 0.6314 | 0.6203 | 0.6285 | 0.0072 |
| SHARE, no edges | 0.6311 | 0.6287 | 0.6262 | 0.6287 | 0.0024 |
| LightGBM snapshot | 0.6576 | | | 0.6576 | (one fit) |
| LightGBM snapshot + neighbour aggregates | 0.6478 | | | 0.6478 | (one fit) |

- (a) real minus shuffled, in the good direction: +0.0328; threshold 2 x max(SD) = 0.0144. **met.**
- (b) |LightGBM + aggregates - real-edge SHARE mean| = 0.0134; threshold 2 x SD(real) = 0.0130. **met.** Direction: LightGBM + aggregates is worse than real-edge SHARE on this metric.
- **G3 on study-outcome: PASS.**

What each result would mean for the study (one sentence each):
- (a) met: on this task, at these settings, SHARE scores better with the real edges than with the degree-preserving shuffle; because this shuffle also changes how many neighbours are visible at the seed time (reports/shuffle_visibility.md), the gap shows that the real graph carries usable signal, but does not by itself isolate edge identity from neighbourhood size.
- (b) met: the flat LightGBM + aggregates baseline is not within the seed noise of real-edge SHARE, and is worse than SHARE.
- Margin note: (b) is met by 0.0004, less than a quarter of its threshold; the LightGBM value is one early-stopped fit on the same validation split.

### study-adverse (nmae, lower is better)

| Arm | Seed 0 | Seed 1 | Seed 2 | Mean | SD |
|---|---|---|---|---|---|
| SHARE, real edges | 0.1501 | 0.1511 | 0.1510 | 0.1507 | 0.0005 |
| SHARE, shuffled edges | 0.1544 | 0.1542 | 0.1543 | 0.1543 | 0.0001 |
| SHARE, no edges | 0.1556 | 0.1558 | 0.1557 | 0.1557 | 0.0001 |
| LightGBM snapshot | 0.1306 | | | 0.1306 | (one fit) |
| LightGBM snapshot + neighbour aggregates | 0.1212 | | | 0.1212 | (one fit) |

- (a) real minus shuffled, in the good direction: +0.0036; threshold 2 x max(SD) = 0.0010. **met.**
- (b) |LightGBM + aggregates - real-edge SHARE mean| = 0.0295; threshold 2 x SD(real) = 0.0010. **met.** Direction: LightGBM + aggregates is better than real-edge SHARE on this metric.
  Note: (b) is met as written because the flat baseline is far from SHARE, but it is far on the better side. The rule's stated purpose ("the graph model is not simply matched by the flat baseline") does not cover a flat baseline that is better; this is reported, not re-ruled.
- **G3 on study-adverse: PASS.**

What each result would mean for the study (one sentence each):
- (a) met: on this task, at these settings, SHARE scores better with the real edges than with the degree-preserving shuffle; because this shuffle also changes how many neighbours are visible at the seed time (reports/shuffle_visibility.md), the gap shows that the real graph carries usable signal, but does not by itself isolate edge identity from neighbourhood size.
- (b) met: the flat LightGBM + aggregates baseline is not within the seed noise of real-edge SHARE, but it is better than SHARE, so the graph models are not ahead of the flat baseline here.

## Machine state at report time

- Free disk 209 GiB; RAM 24 GiB total, 14.5 GiB available; CPUs 14; load average 3.36, 4.10, 3.87.
- Git commit of the feasibility fits: ['ed738f5c094ae699866f28703e0a322073fde6a3-dirty']; of the G3 fits: ['ee7d98532ac7e9e85598b9c1bb1023f230ba7d64']. The six Stage A feasibility fits ran from uncommitted code (marked -dirty) that was committed as ee7d985 directly after them; the only later change before ee7d985 was the label mapping for eligibilities-adult and a loss-logging change (loss.item()).
