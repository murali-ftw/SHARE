# AdventureWorks benchmark: pre-registration addendum

Status: Pre-registration addendum for task A. Binding once committed as prereg/addendum_aw.md and hashed in prereg/LOCK_aw; not locked until LOCK_aw exists.

Drafted 2026-12-25 in the SHARE repository, modelled on `prereg/addendum_sweep.md`. AW code, docs and addendum live on `testing` (`src/spatial/aw_*.py`, `scripts/04-adventureworks/`, `docs/04-adventureworks/`, `prereg/addendum_aw*`); `origin/comparison` is the unrelated SHARE2 data-workspace history. Every number here comes from the training and validation splits, from fit timing and memory, or from row counts of the test split. No model metric has been computed on any AdventureWorks test split. Supporting documents are in `docs/04-adventureworks/`.

---

## 1. Question

Does a relation-aware graph encoder (SHARE, against RGCN and RGAT) add signal on AdventureWorks beyond (a) no edges, (b) cohort-shuffled edges and (c) LightGBM with one-hop neighbour aggregates? Each task gets its own answer; tasks are not pooled (`docs/04-adventureworks/usecase.md` section 1).

After the admissibility gate (§8), the question is asked on **task A only** (purchase-line rejection). Tasks D, R and P did not pass the gate on validation and leave the plan; no test number is opened for them. D: gate not passed: criterion (b) fails, flat baseline ties SHARE (0.0002 apart); real-vs-shuffle gap +0.0028 AUC. R and P: gate not passed: seed noise exceeds the gap (inconclusive, not evidence of no signal).

## 2. Code state and start rule

This is a new experiment. It does not change Stage A or the sweep: `prereg/addendum.md`, `prereg/LOCK`, `prereg/addendum_sweep.md`, `prereg/LOCK_sweep`, `runs/` and the phase 01-03 reports and scripts are read only.

Code commit: 531c0fd73ec9b9bfc940190a3bffe38ff6452d66

`run_aw.py` starts only when all of the following hold (the Stage A and sweep rule, `spatial.runner.preflight`, with the AW lock `spatial.aw_data.AW_LOCK`). The parent checks them, and every fit process checks them again before reading any data:
- the first whitespace-separated token of `prereg/LOCK_aw` is the sha256 of the committed bytes of `prereg/addendum_aw.md`, and that file has no uncommitted change;
- `git status --porcelain` is empty for the whole tree;
- the commit Y on the `Code commit:` line above is HEAD or an ancestor of HEAD;
- `git diff --name-only Y..HEAD` lists only paths under `prereg/`;
- every input file pinned in `docs/04-adventureworks/data.sha256` (§3) has its pinned sha256, and no unlisted parquet is present (`spatial.aw_pin.check`; bytes only).

Every record carries HEAD, Y, the addendum's sha256 and a hardware record (device, platform, CPU name, GPU name or none, torch version, torch threads).

**Test-split lock.** Stage A's lock and the sweep's lock are in place; neither opens AdventureWorks. Every AW test read goes through `prereg/LOCK_aw`:
- the AW task object refuses `get_table("test")` and `evaluate()` without a target table unless `LOCK_aw` holds (`spatial.aw_data.AWTask`);
- graph fits call `spatial.train.fit(with_test=True, test_lock=AW_LOCK)`; `run_aw.py` sets `train.TEST_LOCKS = (AW_LOCK,)` in the fit process (`train.py` is not edited);
- LightGBM fits (`aw_lgbm.fit(with_test=True)`) check `AW_LOCK` before reading data.

Tests (`tests/aw/test_run_aw.py`): without `LOCK_aw` the runner and a fit process are refused before any data is read; in a scratch repository a wrong token, a dirty tree and a change outside `prereg/` after Y are each refused, and Stage A's lock file does not open the AW run. `tests/aw/test_aw_pin.py`: a copy of the data with one byte changed (a table, `_foreign_keys.parquet`, `labels/A.parquet`, the .bak), a missing file or an extra parquet is refused, in the parent and in a fit process.

Commands, from the repository root on `testing`, with `SHARE2_DATA` pointing at the SHARE2 `data/` folder:
- `PYTHONPATH=src caffeinate -i .venv/bin/python scripts/04-adventureworks/run_aw.py` (all tasks in the plan; now A), or `--tasks A`.
- `--list` prints the design and runs nothing. D, R and P are refused with the gate reason.

Records go to `runs/aw/main/<task>__<model>__<mode>__s<seed>.json` with per-entity predictions (`.npz`) for the bootstrap. The §9 analysis is `src/spatial/aw_analysis.py` (in Y): `PYTHONPATH=src .venv/bin/python -m spatial.aw_analysis` writes `reports/04-adventureworks/aw_results.md` and `.json`. It checks `LOCK_aw` and the data pin before reading any record, requires all 95 records with one Y, one addendum sha256 and the edge-wise layer, and checks that the prediction entities are the test table's, in order.

## 3. Data, task, splits

- **Data:** the AdventureWorks OLTP export in SHARE2 (`data/adventureworks_bak/tables/`, 71 tables, plus `_foreign_keys.parquet`), from `data/bak/AdventureWorks2014.bak`. Labels in `data/labels/*.parquet`, frozen 2026-12-24; sha256 in `docs/04-adventureworks/labels.sha256` (A: `1eb29cde…`).
- **Data pin:** `docs/04-adventureworks/data.sha256` lists the sha256 of 77 files relative to `SHARE2_DATA`: the .bak, the 72 parquets under `adventureworks_bak/` and the 4 label parquets (the label hashes equal `labels.sha256`). `run_aw.py` refuses to start if any differs (§2).
- **Graph:** 27 node types, 496,576 nodes, 36 relations (72 directed edge types), 968,975 edges (`loader.md`, `dataset.md` section 6).
- **Task A:** `Purchasing.PurchaseOrderDetail`, label `RejectedQty > 0`, ROC-AUC. Seed time = the header's `OrderDate`.

| split | rule | rows | positives |
|---|---|---|---|
| train | ordered before 2013-09-01 | 1,677 | 169 |
| validation | 2013-09-01 to 2013-12-31 | 1,890 | 107 |
| test | ordered from 2014-01-01 | 5,278 | not used (see section 16) |

The train/validation cut was chosen from train and validation counts only (decisions, step 2): 2013-09-01 is the only monthly cut with at least 1,500 training rows; 150 positives in each of train and validation was not reachable (276 train+val positives in all).

- **Masks for A** (label-bearing, absent from every feature and edge; tested): `PurchaseOrderDetail.ReceivedQty`, `StockedQty`, `RejectedQty`, `PurchaseOrderHeader.Status`. Plus the leak-audit masks L01-L17 for other tasks (one union-masked database) and `ModifiedDate` dropped everywhere (`leak_audit.md`, `decisions.md`).

## 4. Visibility rule

The sampler sees a node or edge when max(edge time, source time) <= t, at every hop, with t = seed_time + visibility_offset_s. For A the offset is 0 (at or before, as in Stage A), so a seed sees its own parent edges (`Product`, `PurchaseOrderHeader`); the label-bearing columns of same-instant rows are masked. R and P (not run) had -1 s. `TransactionHistory` edges are timed at `TransactionDate` + 1 s. Tests: every A train and val seed has at least one visible hop-1 edge and sees its own parents (share 1.0000 each).

## 5. Encoder, graph model, sampler

As in Stage A (`prereg/addendum.md` sections 4 to 6) except where §13 lists a deviation: shared feature encoder (hidden 64), zero-initialised linear head, B = 10 bases for SHARE, RGCN and RGAT, depth 3, batch 512 (evaluation 1,024), **fanout [10, 10, 10] for A**, uniform sampling without replacement, one disjoint tree per seed. AdamW lr 1e-3, weight decay 1e-4, clip 1.0, patience 4, at most 50 epochs, unweighted loss, CPU only, deterministic algorithms, a fresh process per fit. Seeds: `torch.manual_seed(s)`, training rng s, validation rng 10,000 + s, test rng 20,000 + s.

Layer implementation: the edge-wise forward of `src/spatial/aw_layers.py` for SHARE, RGCN and RGAT (§13 item 3); GAT and GraphSAGE use the ported layers as they are.

## 6. Arms and fits (task A)

| | fits |
|---|---|
| SHARE, RGCN, RGAT, GAT, GraphSAGE on real edges; SHARE cohort shuffle; SHARE no edges: 7 x seeds 0-9 | 70 |
| SHARE global shuffle, seeds 0-4 (sensitivity) | 5 |
| **Graph fits** | **75** |
| LightGBM snapshot, LightGBM snapshot + one-hop aggregates over all visible relations into the seed table (Stage A's aggregator), x seeds 0-9 | 20 |

LightGBM aggregates: count, mean and SD of each numeric column over neighbours visible at t, one hop, no two-hop variant (defaults decided with Murali, 2026-12-24).

## 7. Reference baselines

Majority class / train positive rate for A (no learning), reported for context.

## 8. Admissibility gate (done, validation only; `docs/04-adventureworks/gates.md`)

Stage A G3 protocol: SHARE seeds 0, 1, 2, full fits, real edges vs cohort shuffle; LightGBM + aggregates seed 0. PASS if (a) real - shuffle > 2 x the larger seed SD, (b) |LightGBM+agg - real| > 2 x the real-edge SD, and at least 2,000 test rows (count only). All fits used the edge-wise layer and the fanouts in §13.

| task | fanout | (a) gap vs threshold | (b) gap vs threshold | test rows | verdict |
|---|---|---|---|---|---|
| A | [10,10,10] | +0.0239 vs 0.0133 | 0.0132 vs 0.0040 (LightGBM better) | 5,278 | **usable** |
| D | [10,10,10] | +0.0028 vs 0.0026 | 0.0002 vs 0.0026 | 16,089 | gate not passed: criterion (b) fails, flat baseline ties SHARE (0.0002 apart); real-vs-shuffle gap +0.0028 AUC |
| R | [5,3,3] | +0.0229 vs 0.1257 | 0.0258 vs 0.1257 | 15,128 | gate not passed: seed noise exceeds the gap (inconclusive, not evidence of no signal) |
| P | [10,10,10] | +0.0571 vs 0.1660 (NMAE) | 0.0506 vs 0.0892 | 2,128 | gate not passed: seed noise exceeds the gap (inconclusive, not evidence of no signal) |

Criterion (b) is Stage A's G3 rule, and on D it is the criterion that excluded the task.

Per-seed real minus cohort shuffle (descriptive, not used for any verdict; same seed paired, positive = real edges better; for P, NMAE shuffle - real):

| task | seed 0 | seed 1 | seed 2 | mean |
|---|---|---|---|---|
| A | +0.0237 | +0.0311 | +0.0170 | +0.0239 |
| D | +0.0017 | +0.0026 | +0.0039 | +0.0028 |
| R | -0.0180 | +0.0493 | +0.0375 | +0.0229 |
| P | +0.1609 | +0.0133 | -0.0028 | +0.0571 |

D, R and P are reported with these labels and their validation numbers; no test number is opened for them, and `run_aw.py` refuses them. The cohort shuffle exempts one relation from the 50% floor (§13 item 2).

## 9. Primary comparisons (task A, six, Holm within the task)

Positive means arm A is better: sign x (A - B), sign +1 for ROC-AUC.
1. SHARE vs RGCN
2. SHARE vs RGAT
3. SHARE (real) vs SHARE (cohort shuffle)
4. SHARE (real) vs SHARE (no edges)
5. SHARE vs LightGBM snapshot + aggregates
6. RGAT vs RGCN

Statistics as in Stage A section 12: paired seed intervals with t(0.975, 9) over seeds 0-9; paired entity bootstrap, 2,000 resamples, `numpy.random.default_rng(20261222)`; Holm over the six comparisons within the task, separately for the seed and bootstrap p-values, at 0.05; labels "difference" (both Holm-adjusted p < 0.05, same sign), "equivalent" (both 90% intervals strictly inside ±δ, unadjusted), otherwise "no detectable difference", never read as equivalence. Exploratory (unadjusted, unlabelled): GAT, GraphSAGE, global shuffle, LightGBM snapshot only.

## 10. Equivalence margin δ (step 6; `docs/04-adventureworks/deltas.md`)

Rule fixed by the study owner on 2026-12-25 before any test result, from validation only: δ = 0.01 ROC-AUC for D, R and A (as in Stage A); for P, δ = 0.0133 x the mean validation NMAE of SHARE real edges in the P gate, rounded to 4 decimals (Stage A: 0.002 against 0.1507). Twice the validation seed SD of SHARE real edges is shown next to δ:

| task | δ | 2 x val seed SD | equivalence demonstrable at δ (seed noise only) |
|---|---|---|---|
| A | 0.0100 | 0.0040 | yes |
| D | 0.0100 | 0.0026 | yes (task left the plan) |
| R | 0.0100 | 0.1257 | **no: equivalence cannot be demonstrated at this δ for R** |
| P | 0.0102 | 0.0892 | **no: equivalence cannot be demonstrated at this δ for P** |

The entity bootstrap on the A test set (5,278 rows, a few hundred positives) is likely wider than the seed interval. 'Equivalent' requires both intervals inside ±δ, so an equivalence claim on A is possible but not expected.

δ is not changed to fit the noise. The Stage A δ values have no derivation in the Stage A addendum; this rule is a decision, not a derivation.

## 11. Reading of the result (fixed before running)

Per comparison on task A only; no statement is made for "AdventureWorks" as a dataset.
- Comparison 3 or 4 "difference", real better: on A, the encoder uses edge structure beyond timing-matched shuffles / no edges.
- Comparison 5 "difference", LightGBM better: on A, one-hop aggregates beat the graph encoder (the validation gate already pointed this way: LightGBM 0.7382 vs SHARE 0.7250). LightGBM sees one hop, the graph models three.
- Comparisons 1, 2, 6: as in Stage A; "no detectable difference" makes no claim.
- With 5,278 test rows and about 6% validation positives, A is small; an underpowered result is reported as such.

Wording fixed before running. 'SHARE works' is not claimed unless comparisons 1 and 2 are both labelled 'difference' with SHARE better. If they are 'no detectable difference', the statement is: not detectably different from RGCN/RGAT; no equivalence claim. If both are 'equivalent', the statement is: matches at δ. Parameter counts (SHARE 137,904, RGCN 137,520, RGAT 165,168) are reported as context, not as a result.

## 12. Time budget (task A)

From the gate's edge-wise fits (mean 10 s per SHARE fit, 15.8 epochs) and the probes (`fanout.md`): **75 graph fits ≈ 0.2 h**; upper bound at 50 epochs per fit about 0.7 h (ESTIMATE: RGCN, RGAT, GAT and GraphSAGE were not timed and are costed as SHARE). 20 LightGBM fits: seconds each. Peak RSS in the A gate: 1.5 GB.

Projected main-run hours for the other tasks, had they passed (record only; 75 graph fits each, chosen fanout, edge-wise layer): D 2.3 h, R 4.6 h, P 5.6 h from gate fit times (probe projection: D 2.8, R 10.4, P 3.0 h).

## 13. Deviations from Stage A (for the owner to confirm before locking)

1. **Depth 3 instead of the coverage-rule depth.** The Stage A coverage rule gives depth 6 for A (and 6, 7, 5 for D, R, P): 80,000 or more sampled nodes per seed, beyond the 20 GB memory stop. Depth 3 is the Stage A section 16 freeze (`coverage.md`, `timing.md`).
2. **Shuffle floor exemption.** `Sales.SalesOrderHeader.ShipMethodID -> Purchasing.ShipMethod` cannot reach the 50% endpoint-change floor (two values; global 21.4%, cohort 4.0%). It is shuffled and reported but exempt from the floor; every other relation changes at least 56.8% (`loader.md`).
3. **Edge-wise layer (`src/spatial/aw_layers.py`), with tests.** The ported SHARE/RGCN/RGAT forward computes `einsum("nd,rde->rne")` for all 72 directed edge types and every sampled node; on P this needed about 23 GB per layer and swapped (116 s per batch, memory pressure critical). The edge-wise forward computes each edge's message for its own relation only: same parameters, initialisation and function. `tests/aw/test_aw_layers.py` checks identical state dicts and equal outputs and gradients (to 1e-5 / 1e-4) for SHARE, RGAT and RGCN on 72 relations, and the no-edge case. On A the edge-wise gate fits reproduce the ported ones to every printed digit; on D they differ slightly (float summation order). The ported file is not edited. Speed-up per batch at [10,10,10]: P 39x, R 3.7x, D 3.5x, A 2.8x.
4. **Per-task fanout.** Stage A uses [10, 10, 10]. Rule (owner, 2026-12-25): per task, the candidate among [10,10,10], [10,5,5], [5,5,5], [10,5,3], [5,3,3] with the most sampled nodes per seed whose projected 75-graph-fit time is within the cap, same fanout for every arm, from timing and subgraph size only. The cap was 10 h before the probes and was raised to 12 h after R's smallest candidate projected 10.4 h; R uses [5, 3, 3]. D, A and P keep [10, 10, 10]. A, the only task run, is unchanged from Stage A.
5. **δ rule** (§10), including a P margin scaled from Stage A's ratio.
6. **Visibility offset per task** (§4): R and P strictly before the cutoff (-1 s); D and A at or before (0), with same-instant label columns masked.
7. **Feature drops:** `ModifiedDate` dropped from every table; extra datetime columns dropped (the Stage A encoder refuses them); one union-masked database for all tasks.
8. **Holm within each task** (Stage A's rule, confirmed).

## 14. Stop rules

Peak memory over 20 GB; a failed fit (logged to `runs/aw/main/failures.jsonl`, never retried silently or with other settings); free disk under 30 GB; any credential request; an unexplained test failure. No setting changes after a test number exists.

## 15. Before locking (owner)

- Done: the §9 analysis (`src/spatial/aw_analysis.py`, reusing `spatial.analysis` unchanged, with tests on synthetic records and the validation gate records), the data pin (`data.sha256`, start rule in `run_aw.py`), and `Code commit:` re-pinned to the commit that holds them, Y = `531c0fd73ec9b9bfc940190a3bffe38ff6452d66` (§2). After Y only `prereg/` may change.
- Confirm the §13 deviations.
- Rename this file to `prereg/addendum_aw.md`, commit it, and write `prereg/LOCK_aw`.

## 16. Disclosure

- **Test statistics appeared in earlier drafts.** Test row counts, test label base rates and two AUCs computed on 2014 lines appeared in earlier versions of `labels_report.md`, `usecase.md` and `models.md` in the SHARE2 workspace. `git log -S` finds them introduced in commit `a3e2643` ("AdventureWorks: docs, import scripts, label tables", 2026-12-24) and still present in `726f48e` ("AdventureWorks: docs, labels, README.md"); they were removed in `2737f71` (step 2). All three commits are on `origin/comparison`. Strings checked: "3,056 positives", "287 positives", "190 positives", "AUC 0.74 on 2014", the test rows of the label tables (for example "| test | 5,278 | 287"), "0.202" and "zero share 0.453". For task A this means the test positive count (287) and so its base rate were visible before any choice below.
- **No model metric was computed on any test split** (graph, LightGBM or reference). The test split was opened only to count rows.
- **The task A train/val cut** (2013-09-01) was chosen from train+val counts only.
- **Choices made after those test numbers were visible** (all from train/val data, timing or structure, none from a test metric): the A cut; P's minimum-history rule and validation window; the L17 mask (`WorkOrderRouting.ModifiedDate`); dropping `ModifiedDate` everywhere; the per-task visibility offsets; depth 3; the shuffle-floor exemption; Holm within task; the edge-wise layer; the per-task fanout rule and the cap raise for R; the δ rule.
- **Choices made after validation numbers were visible:** the gate (§8) was run with the final fanouts and layer, and the δ rule (§10) uses the P gate's validation NMAE and shows validation SDs, as the rule specifies. The fanout and layer choices used timing and subgraph size only. The earlier ported-layer gate fits for D and A were seen before the edge-wise rerun; they are reported in the `gates.md` appendix and not used.
