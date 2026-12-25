# Progress before any AdventureWorks training

Each step adds what was done and its numbers. Only train and validation rows are used, and the test split is never opened. Test rows are reported as counts only.

## Step 1: leak scan (2026-12-24, done)

- **Script:** `scripts/leak_scan.py`, run as `venv312/bin/python scripts/leak_scan.py --write`. Results are in [leak_audit.md](leak_audit.md), section "Leak scan results".
- **Rows used:** train+val only. Work and purchase orders are before 2014-01-01; sales rows are before 2013-10-01.
- **Re-verification:** all 16 documented leaks hold on train+val rows. Examples:
  - L01 `ModifiedDate == EndDate` on 100.0% of 56,502 work orders;
  - L02: 93.5% / 46.3%;
  - L05: 64 orders with Status 3, all of their lines rejected;
  - L10: `ScrapReasonID` agrees with `ScrappedQty > 0` on 100%.
- **Screen:** one column at a time, over the visible columns of each task. Columns screened: D 84, A 100, R 76, P 129. Seeds (train / val): D 39,031 / 17,471; A 878 / 2,689; R 85,239 / 12,044; P 1,584 / 1,060.
- **New leak, L17:** `WorkOrderRouting.ModifiedDate` equals the masked `ActualEndDate` on 100% of 50,876 routing rows (AUC 0.921 for D). It is now masked ([usecase.md](usecase.md), [decisions.md](decisions.md)). `ModifiedDate` is now dropped in every table, pending Murali's review.
- **Rerun with the mask:** 0 visible columns flagged on every task.
- **Positive controls:** `WorkOrder.EndDate` and `WorkOrder.ModifiedDate` (AUC 1.000) and `PurchaseOrderDetail.RejectedQty` (1.000) are flagged as expected.
- **Strongest visible columns:**
  - D: routing count, AUC 0.807;
  - A: buyer `Person.ModifiedDate`, 0.731 (dropped by the `ModifiedDate` rule);
  - R: line count, 0.663;
  - P: last month's units, rho 0.873.

## Step 2: labels frozen (2026-12-24, done)

`scripts/build_labels.py` was edited and rerun. It rebuilt `data/labels/*.parquet`, [labels_report.md](labels_report.md) and [labels.sha256](labels.sha256). No test boundary moved, and test rows are counted only.

| task | train rows / pos / rate | val rows / pos / rate | test rows |
|---|---|---|---|
| D (unchanged) | 39,031 / 11,561 / 0.296 | 17,471 / 5,857 / 0.335 | 16,089 |
| A (cut 2013-09-01) | 1,677 / 169 / 0.101 | 1,890 / 107 / 0.057 | 5,278 |
| R (unchanged; label shift is a limitation) | 85,239 / 10,030 / 0.118 | 12,044 / 2,462 / 0.204 | 15,128 |
| P (history >= 3 months; val 2013-04 to 2013-09) | 1,176, zero share 0.305 | 1,056, zero share 0.413 | 2,128 |

- **A cannot meet the rule.** 150 positives in each of train and val is impossible with 276 train+val positives. The best feasible monthly cut is 2013-09-01, the only one with at least 1,500 train rows. Val has 107 positives.
- **P:** the minimum-history rule removed 144 train rows, 268 val rows and 0 test rows.
- **Test statistics removed from the docs:** test positives and rates, and two AUCs on 2014 lines, were taken out of [usecase.md](usecase.md) and [models.md](models.md).
- **Leak scan rerun on the frozen splits:** 0 visible columns flagged.

## Step 3: loader (2026-12-24, STOPPED)

**Stop rule hit: the `comparison` branches have unrelated histories.**

Checks:
- `git branch -a` in SHARE shows no local `comparison` branch, only `remotes/origin/comparison`.
- `git log --oneline -3 origin/comparison` gives `726f48e`, then `a3e2643`, the root commit.
- SHARE2 `comparison` is that same branch plus `1fdc875` and `2737f71` (steps 1 and 2). It is the same GitHub repo, `murali-ftw/SHARE`.
- `git merge-base testing origin/comparison` finds no merge-base. The root commits differ: `comparison` starts at `a3e2643`, `testing` at `65ef693`. The SHARE2 `comparison` branch has no merge-base with SHARE `testing` either.

Nothing was created in SHARE: no branch, no worktree, no file. Steps 4 to 7 were not run.

Ways forward, for Murali to choose:
1. **Branch afresh.** Create `comparison` from `testing` (for example under a new name, or after deleting the orphan remote branch) and copy the SHARE2 files into `docs/04-adventureworks/` and `scripts/04-adventureworks/`.
2. **Rebase.** Rebase the 4 SHARE2 commits onto `testing`.

Both rewrite or replace a pushed branch, so neither was done here.

Design issue found while preparing step 3; it needs a decision before the loader is written:
- **The sampler rule.** `spatial.sampling.TemporalNeighborSampler._eligible_count` admits an edge when `max(edge time, source node time) <= t`. An edge's time is its child row's time.
- **The effect for D and A.** With `t = seed_time - 1 s`, a seed whose own row is timed can see none of its own foreign-key parents. For D, the edge from `WorkOrder` to `Product` is timed at `StartDate`. For A, the edges from `PurchaseOrderDetail` to the header and to `Product` are timed at the header's `OrderDate`.
- **The result.** Task A's graph arms would see no edges at all, and D would see only edges from static tables.
- **R and P are not affected:** their target tables are static.
- **Options:**
  - keep "at or before" for a seed's own row;
  - time a seed's own outgoing foreign keys at `t0`;
  - give detail tables no time column.

## Resumed 2026-12-24 with changes A to C (see [decisions.md](decisions.md))

## Step 3: loader (done, then on `aw-comparison`, since merged into `testing`)

- **Branch.** On SHARE `testing`, only `docs/04-adventureworks/README.md` was changed (commit `eacbe60`, "docs: point AW to aw-comparison"). Then `aw-comparison` was created from `testing` in the worktree `/Users/muralik/Documents/Programs/SHARE-worktrees/aw-comparison`. `origin/comparison` is untouched.
- **Loader.** `src/spatial/aw_data.py`, commit `66d2dc3`. Nothing in `spatial.data`, `train`, `runner` or `analysis` was edited. Injection is by monkeypatching (`aw_data.install()`).
- **Graph:** 27 node types, 496,576 nodes, 36 relations (72 directed types), 968,975 edges. These equal `dataset.md` section 6.
- **Compound FK** `FK_SalesOrderDetail_SpecialOfferProduct_SpecialOfferIDProductID`, through a surrogate key. Surrogates: `SpecialOfferProduct`, `ProductVendor`, `WorkOrderRouting`. `PurchaseOrderDetailID` is unique, so it needs no surrogate.
- **Tests:** `tests/aw`, 33 passed. Visibility results (change B):
  - Every train and val seed of D, A, R and P has at least one visible hop-1 edge (share 1.0000).
  - Every D and A seed sees its own parent edges (share 1.0000): D `Product`; A `Product` and `PurchaseOrderHeader`.
  - No label-bearing column reaches a feature or edge.
  - R and P: no node or edge dated at or after the cutoff is sampled (200 seeds × train/val, depth 3).
- **Deviation 1 (shuffle floor).** `SalesOrderHeader.ShipMethodID -> ShipMethod` cannot reach Stage A's 50% shuffle floor (2 values; global shuffle 21.4%, cohort 4.0%). It is exempt from the floor and reported.

## Step 4: timing (done, validation only)

- **Deviation 2 (depth).** The coverage rule gives depth 6 (D), 6 (A), 7 (R) and 5 (P). Those depths are infeasible: 80,000 to more than 380,000 sampled nodes per seed. Depth 3 is used instead (the Stage A section 16 freeze). For Murali to confirm.
- **Timing fits:** SHARE, seed 0, real edges, 3 epochs, depth 3.

| task | s/epoch | peak RSS (GB) | 50-epoch fit (min) | 75 graph fits, upper bound (h) |
|---|---|---|---|---|
| D | 38.6 | 14.95 | 32.2 | 40.2 |
| A | 1.6 | 6.32 | 1.3 | 1.6 |
| R | 210.8 | 15.76 | 175.7 | 219.6 |
| P | 612.6 | 18.15 | 510.5 | 638.2 |

- **Upper bound for 300 graph fits: about 900 h** on this Mac. The typical time comes after step 5.
- **Write-ups:** `docs/04-adventureworks/coverage.md` and `timing.md` (commit `92b52b4`).

## Speed diagnosis and fanout probes (2026-12-25, Murali's instruction; stopped at R)

- Gate run stopped at about 00:35. Finished records kept: A and D (all 7 each), R LightGBM. R's one SHARE record (ported layer) moved to `runs/aw/gate_superseded/`.
- 24 probes, 10 training batches each, train seeds only: `scripts/04-adventureworks/aw_probe.py`, results in `docs/04-adventureworks/fanout.md` (commit `fed833c`).
- Cause: the ported layer's all-relation einsum (decision 7, 2026-12-25), with swapping on P. Fixed in `src/spatial/aw_layers.py` with tests (decision 8). `tests/aw`: 49 passed.
- Chosen fanouts: D, A, P [10, 10, 10]. **R: no candidate within 10 h (smallest, [5,3,3], projects 10.4 h). STOP before rerunning the gate, as instructed.** Projected main run without R: D 2.8 + A 0.2 + P 3.0 = 6.1 h for 225 graph fits; the LightGBM fits take seconds.

## Murali's decisions after the probes (2026-12-25), see decisions 10 to 12

- R fanout [5, 3, 3] (cap raised to 12 h after the probes); edge-wise layer for every task; delta rule for step 6.

## Step 5: admissibility gate (done, validation only; edge-wise layer)

| task | fanout | (a) real - shuffle vs 2 x larger SD | (b) abs(LightGBM+agg - real) vs 2 x real SD | test rows | verdict |
|---|---|---|---|---|---|
| A | [10,10,10] | +0.0239 vs 0.0133 | 0.0132 vs 0.0040 | 5,278 | usable |
| D | [10,10,10] | +0.0028 vs 0.0026 | 0.0002 vs 0.0026 | 16,089 | gate not passed: criterion (b) fails, flat baseline ties SHARE (0.0002 apart); real-vs-shuffle gap +0.0028 AUC |
| R | [5,3,3] | +0.0229 vs 0.1257 | 0.0258 vs 0.1257 | 15,128 | gate not passed: seed noise exceeds the gap (inconclusive, not evidence of no signal) |
| P | [10,10,10] | +0.0571 vs 0.1660 (NMAE) | 0.0506 vs 0.0892 | 2,128 | gate not passed: seed noise exceeds the gap (inconclusive, not evidence of no signal) |

- Not every task failed, so no STOP. D, R and P leave the plan (decision 13).
- Gate fit times (s per SHARE fit, mean): A 10, D 110, R 219, P 267. Peak RSS at most 11.9 GB (P).
- Ported-layer D and A records: appendix of `gates.md`, not used (decision 14).

## Step 6: deltas (done, validation only; rule = decision 12)

| task | delta | 2 x val seed SD (SHARE real) | equivalence demonstrable at delta |
|---|---|---|---|
| D | 0.01 | 0.0026 | yes (but D left the plan) |
| R | 0.01 | 0.1257 | no (and R left the plan) |
| A | 0.01 | 0.0040 | yes |
| P | 0.0102 (0.0133 x 0.7705) | 0.0892 | no (and P left the plan) |

## Pre-lock pass for task A (2026-12-25; Murali: lock task A only)

- **Location** (decision 15): AW code, docs and addendum live on `testing`; the `aw-comparison` branch and worktree were merged and removed. Root `README.md`, `docs/README.md`, `docs/00-overview/README.md`, `docs/usecase.md`, this folder's README, `loader.md`, `decisions.md` and the draft addendum were updated.
- **Gate labels** (decision 16): wording only, regenerated by `aw_gate.py report` (no fit rerun; diff of `gates.md` = labels plus a descriptive per-seed real-minus-shuffle table).
- **Data pin**: `docs/04-adventureworks/data.sha256`, 77 files (`spatial.aw_pin`); `run_aw.py` start rule 4 refuses a mismatch (`tests/aw/test_aw_pin.py`, tampered copies in a temp dir).
- **Analysis**: `src/spatial/aw_analysis.py` (Stage A statistics imported; no locked file edited), `tests/aw/test_aw_analysis.py` on synthetic records and the validation gate records.
- `run_aw.py --list`: 95 fits for A (75 graph, 20 LightGBM). No test split opened, no test metric computed, no `LOCK_aw`.
