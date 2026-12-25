# Decisions log

Each entry is dated. "Decided" items go into the AdventureWorks addendum before any lock. No model has been run.

## 2026-12-24

### Decided

Structural decisions (details and counts in [dataset.md](dataset.md) section 6 and [usecase.md](usecase.md) section 8):

1. **Derived edge `SalesOrderDetail` to `Product`** from `ProductID`: +1 relation, 121,317 edges.
2. **`Person` is folded into `Customer` and `Employee`.** Its columns become node features. This removes 2 relations (19,119 + 290 edges) and the `Person` node type (19,972 nodes).
3. **`Employee` stays a node.** The 12 purchase-order buyers do not overlap with the 17 `SalesPerson` ids.
4. **Both `BillTo` and `ShipTo` address relations stay.** The addendum notes they are near-collinear: 99 of 31,465 orders differ.
5. **Time rules:**
   - `TransactionDate < cutoff` on every `TransactionHistory` edge.
   - `PurchaseOrderHeader` and `PurchaseOrderDetail` rows on or after the cutoff are dropped (purchase dates run to 2014-09-22).
   - Offers are kept only if `StartDate <= cutoff`; an `EndDate` on or after the cutoff is open-ended.
   - `Product.SellStartDate` and `SellEndDate` are masked when on or after the cutoff.
6. **Resulting graph:** 27 node types, 496,576 nodes, 36 relations (72 directed types), 968,975 edges.

Further decisions:

7. **Missing values** are left to the Stage A encoder: numeric missing values get an indicator column, and categorical missing values get code 0. Only all-null and constant columns are dropped.
8. **Holm correction runs within each task**, not across tasks. This follows the Stage A rule in [models.md](models.md) section 6.
   - Change: [usecase.md](usecase.md) section 1 said "one family across all four tasks". It now says "within each task". This settles open item 4 in [models.md](models.md) section 9.
9. **(Superseded 2026-12-24, change B below.)** **Visibility is strictly before.** A row or edge is visible to a seed only if its time is earlier than the seed time. To build this, the sampler is given `seed_time - 1 second`, since the Stage A sampler is "at or before".
10. **Scrap check C** is validation-only and outside the Holm family.
11. **Where the AdventureWorks code goes:**
    - (Superseded 2026-12-24 by change A, then by decision 15: code on `testing`.) Branch `comparison` of the SHARE repo, branched from `testing` after the restructure.
    - Its own pinned code commit and its own start rule.
    - The locked Stage A files stay untouched.
    - The loader is injected by monkeypatching `data.load_dataset` and `data.load_task`.
    - A new module under `src/spatial/` holds the stand-in Database, Table and Task classes.

### Loader findings

Source: read-only report on the SHARE `spatial` package, 2026-12-24.

- **Compound keys are not supported.** The package handles neither compound foreign keys nor compound primary keys. Each FK maps one child column to one parent table.
- **One compound FK in the data.** `_foreign_keys.parquet` has 90 FKs and 91 column mappings. The compound one is `FK_SalesOrderDetail_SpecialOfferProduct_SpecialOfferIDProductID`. It links `Sales.SalesOrderDetail` (`ProductID`, `SpecialOfferID`) to `Sales.SpecialOfferProduct` (`ProductID`, `SpecialOfferID`). Checked in the file on 2026-12-24.
- **Entity tables need one unique key column.** `PurchaseOrderDetail` therefore needs a surrogate id.
- **Time columns are set per table**, not inferred:
  - `WorkOrder` must use `StartDate`.
  - Detail tables take their header's order date.
  - Tables without a time column are static and get `t0`, the earliest time in the database.
- **The admissibility gate must print cohort sizes.** The cohort shuffle permutes only within groups of equal edge timestamp.

### Open

1. Re-cut the task A boundaries from validation counts. (Rule set below, step 2.)
2. Task P: the minimum-history rule and the validation window. (Set below, step 2.)
3. Equivalence deltas for each task.
4. ~~Class reweighting~~: decided below (unweighted).
5. ~~LightGBM aggregates~~: decided below.
6. ~~Where the fits run~~: decided below.

## 2026-12-24 (later): defaults decided with Murali

1. **Loss is unweighted** for every task. There is no class reweighting, including for the rare-positive tasks (A, scrap check C).
2. **LightGBM aggregates:**
   - one hop over all visible relations into the target table;
   - the same aggregation function as Stage A (count, and mean and SD of each numeric column, over neighbours visible at the seed time);
   - no two-hop variant.
3. **Fits run on this Mac, on CPU only.**
4. **Holm within each task** (confirms item 8 above).
5. **(Superseded 2026-12-24, change B below.)** Strictly-before visibility, built by giving the sampler `seed_time - 1 second` (confirms item 9 above).

## 2026-12-24: leak scan (step 1)

1. **New mask, L17.** `WorkOrderRouting.ModifiedDate` equals the masked `ActualEndDate` on 100% of 50,876 train+val routing rows. It is masked for D and C, and added to [usecase.md](usecase.md) section 3. See [leak_audit.md](leak_audit.md).
2. **`ModifiedDate` is dropped from features in every table.** It is an audit timestamp and is never a time column. The Stage A encoder would refuse it in any case: `spatial.features.fit_table` raises on an extra datetime column. The scan showed no other `ModifiedDate` leak; this is a precaution. **Status: added by Claude during the scan, for Murali to review.**
3. **The scan is clean after L17.** No visible column passes the thresholds on D, R, A or P.

## 2026-12-24: labels frozen (step 2)

All rules are mechanical and were applied to train+val rows only. No test boundary moved, and no test label statistic was looked at.

1. **D: unchanged.** Train < 2013-07-01: 39,031 rows, rate 0.296. Val 2013-07 to 2013-12: 17,471 rows, 0.335. Test from 2014-01-01: 16,089 rows.
2. **R: unchanged.** Train monthly cutoffs 2012-01 to 2013-09: 85,239 rows, 0.118. Val cutoff 2013-12-01: 12,044 rows, 0.204. Test cutoff 2014-03-01: 15,128 rows.
   - Limitation: the label rate shifts from train to validation. This is reported, not corrected.
3. **A: train/val cut at 2013-09-01.**
   - The rule asks for at least 150 positives in each of train and val, and at least 1,500 train rows. The train+val rows hold only 276 positives, so 150 + 150 is impossible.
   - Best feasible cut: among monthly boundaries with at least 1,500 train rows, the one that maximises the smaller positive count. Only 2013-09-01 qualifies.
   - Train: 1,677 rows, 169 positives (0.101). Val 2013-09 to 2013-12: 1,890 rows, 107 positives (0.057). Test from 2014-01-01: 5,278 rows.
   - Val has fewer than 150 positives.
4. **P: minimum-history rule and validation window.**
   - Keep rows with `months_since_first_sale >= 3`.
   - Train: cutoffs 2012-06 to 2013-03, 1,176 rows, zero share 0.305.
   - Val: cutoffs 2013-04 to 2013-09, 1,056 rows, zero share 0.413.
   - Test: 2013-10 to 2014-05, 2,128 rows.
   - The rule removed 144 train and 268 val rows, and no test rows.
5. **Files rebuilt:** `data/labels/*.parquet`, [labels_report.md](labels_report.md) (which now gives test rows as counts only) and [labels.sha256](labels.sha256).
6. **Test statistics removed from the docs:** test positives, test rates and two AUCs computed on 2014 lines were taken out of [usecase.md](usecase.md) and [models.md](models.md).

## 2026-12-24: changes A to C (Murali), and the step 3 loader

1. **A. Branch.**
   - `origin/comparison` is left untouched, and nothing is force-pushed.
   - In SHARE, `aw-comparison` was created from `testing` (`eacbe60`), in the worktree `/Users/muralik/Documents/Programs/SHARE-worktrees/aw-comparison`.
   - Before that, on `testing`, only `docs/04-adventureworks/README.md` was changed: commit `eacbe60`, "docs: point AW to aw-comparison". It says code and runs live on `aw-comparison`, and that `comparison` holds the SHARE2 workspace history (unrelated; do not merge).
   - Every step and doc then said `aw-comparison` (superseded by decision 15: AW now lives on `testing`).
   - Not changed then, because the instruction allowed one file only: SHARE `README.md` line 31 and `docs/README.md` line 23 (fixed under decision 15).
2. **B. Visibility rule.** This replaces `seed_time - 1 second` for every task.
   - The stand-in Task has `visibility_offset_s`: R and P = −1 (strict, cutoff-seeded); D and A = 0 (at or before the seed's own event time, as in Stage A, so a seed sees its own edges).
   - The label tables' `seed_time` values are unchanged.
   - `TransactionHistory` edge time is `TransactionDate + 1 s`.
   - Tests check that no label-bearing column of D or A reaches any feature or edge, that every D and A seed sees its own parent edges, and that R and P see nothing dated at or after the cutoff.
   - `usecase.md` section 2, `models.md` sections 2, 8 and 9, and `dataset.md` section 3 were updated.
3. **C. Disclosure section** in the draft addendum (step 7).
4. **Loader decisions (step 3).** Details are in `docs/04-adventureworks/loader.md`.
   - **One database for all four tasks.** It drops the union of every task's masks.
   - **Extra datetime columns are dropped.** Every datetime column that is not a table's time column is removed, because the Stage A encoder refuses extra datetime columns. This also covers the `SellStartDate`/`SellEndDate` and offer `EndDate` rules.
   - **Also dropped:** non-key id columns, and all-null or constant columns.
   - **Routing time.** `WorkOrderRouting` is timed at its work order's `StartDate`, which equals `ScheduledStartDate` on 100% of rows (`dataset.md` section 2.2).
   - **No surrogate for `PurchaseOrderDetail`.** `PurchaseOrderDetailID` is unique on its own, so it needs no surrogate (this corrects "Loader findings" above). Surrogates were added for `SpecialOfferProduct`, `ProductVendor` and `WorkOrderRouting`.
   - **Node names** become `Schema_Table`, because torch module names cannot contain `.`.
   - **Encoder train rows:** rows before the task's first validation time (D 2013-07-01, A 2013-09-01, R 2013-12-01, P 2013-04-01).
   - **NMAE (P):** MAE divided by the population SD of the train labels.
5. **Deviation, for Murali to confirm: shuffle floor.**
   - Stage A requires at least 50% of endpoints to change in every relation. `SalesOrderHeader.ShipMethodID -> ShipMethod` cannot reach that: 2 values, global shuffle 21.4%, cohort shuffle 4.0%.
   - That one relation is exempt from the floor, still shuffled and reported. All other relations are at 56.8% or more under the cohort shuffle.
6. **Deviation, for Murali to confirm: depth.**
   - The Stage A coverage rule gives depth 6 for D, 6 for A, 7 for R and 5 for P.
   - At those depths a sampled tree has about 80,000 to 380,000 nodes per seed. A batch of 512 seeds would need roughly 40M to 200M nodes, so a single hidden-size tensor would exceed the 20 GB stop rule and the Mac's 24 GB of RAM.
   - Stage A section 16 freezes depth 3 for Stage B, and `models.md` says a deeper rule depth is a deviation that needs the addendum.
   - Timing and gate fits therefore use depth 3 (`docs/04-adventureworks/coverage.md`).

## 2026-12-25: speed diagnosis and fanout probes (Murali's instruction; commit `fed833c`, now on `testing`)

7. **Cause of the slow fits: the ported layer, not sampling.** The ported SHARE/RGCN/RGAT forward computes `einsum("nd,rde->rne")` for every one of the 72 directed edge types and every sampled node. On P ([10, 10, 10], about 2,150 nodes per seed, 1.1M per batch) that is about 23 GB per layer: swap grew 8.7 GB, memory pressure reached critical, 116 s per batch (forward 48 s, backward 68 s, sampling under 0.1 s). Sampling plus collate is 0-2% of batch time on every task. Full table: `docs/04-adventureworks/fanout.md`.
8. **Fix, new module `src/spatial/aw_layers.py` (the ported file is not edited).** Messages are computed per edge for its own relation only. Same parameters, initialisation and function; tests show equal outputs and gradients up to float rounding. Speed-up per batch at [10, 10, 10]: P 39x (2.98 s), R 3.7x, D 3.5x, A 2.8x. Used for every new AW graph fit (from the R/P gate on). D's and A's finished gate records were fitted with the ported layer and are kept (fanout unchanged). **For Murali to confirm.**
9. **Fanout rule (deviation from Stage A's [10, 10, 10], for Murali to confirm):** per task, the candidate among [10,10,10], [10,5,5], [5,5,5], [10,5,3], [5,3,3] with the most sampled nodes per seed whose projected 75-graph-fit time is at most 10 h; same fanout for every arm; depth 3; timing and subgraph size only. Typical epochs from the finished gate fits (epoch counts only): D 12.3, A 15.8, R 18.0 (one fit), P 14.4 (pooled; no P fit had finished).
   - D: [10, 10, 10], 2.8 h. A: [10, 10, 10], 0.2 h. P: [10, 10, 10], 3.0 h. Unchanged from Stage A.
   - **R: no candidate within 10 h.** [10,10,10] 28.2 h, [10,5,5] 14.5 h, [5,5,5] 14.5 h, [10,5,3] 12.6 h, [5,3,3] 10.4 h. Per the instruction, reported and stopped. R's typical-epoch figure rests on one gate fit.

## 2026-12-25 (later): decisions by Murali after the fanout probes

10. **R fanout [5, 3, 3]** for every arm of R. The selection cap was 10 h before the probes; it was raised to 12 h after R missed it by 0.4 h (the smallest candidate, [5, 3, 3], projects 10.4 h). Only timing was used, no validation metric. The pooled-epoch projection is not used. D, A and P stay at [10, 10, 10]. This supersedes the R STOP in item 9.
11. **Edge-wise layer for every task (item 8 confirmed in use).** The gate is rerun for D and A with the edge-wise layer; their ported-layer gate records are kept in `runs/aw/gate_ported/` and reported in a marked appendix of `gates.md`, not used.
12. **Step 6 delta rule**, fixed before any test result and from validation only:
    - D, R, A: delta = 0.01 ROC-AUC (as in Stage A).
    - P: delta = 0.0133 x the mean validation NMAE of SHARE with real edges in the P gate, rounded to 4 decimals (Stage A: 0.002 against 0.1507).
    - For each task, 2 x the validation seed SD of SHARE real edges is printed next to delta. Where 2 x SD exceeds delta, `deltas.md` and the addendum state that equivalence cannot be demonstrated at that delta for that task. Delta is not changed to fit the noise.
    - This replaces "open item 3" (equivalence deltas) above; the Stage A delta itself still has no derivation in its addendum, so this is a decision, not a derivation.

## 2026-12-25: gate outcome (step 5, validation only)

13. **Only task A passes the gate.** D, R and P did not pass and leave the plan (labels relabelled under decision 16); no test number is opened for them (usecase.md section 2). `run_aw.py` runs A only and refuses D, R and P. Details: `docs/04-adventureworks/gates.md`.
14. **Layer equivalence in practice.** A's edge-wise gate fits reproduce the ported-layer fits exactly (every seed, to 4 decimals). D's do not (real mean 0.8079 vs 0.8076): the same function with different float summation order gives slightly different training paths over 77 batches per epoch. The ported records are in the gates.md appendix and are not used.

## 2026-12-25: location, gate labels, data pin, analysis (Murali)

15. **Location.** AW code, docs and addendum live on `testing` (`src/spatial/aw_*.py`, `scripts/04-adventureworks/`, `docs/04-adventureworks/`, `prereg/addendum_aw*`); `origin/comparison` is the unrelated SHARE2 data-workspace history. The `aw-comparison` branch and worktree were merged into `testing` and no longer exist. Root `README.md`, `docs/README.md`, `docs/00-overview/README.md`, `docs/usecase.md`, this folder's README and the draft addendum were updated.
16. **Gate verdict labels (wording only; no rule or number changed).** D: "gate not passed: criterion (b) fails, flat baseline ties SHARE (0.0002 apart); real-vs-shuffle gap +0.0028 AUC". R and P: "gate not passed: seed noise exceeds the gap (inconclusive, not evidence of no signal)". Criterion (b) is Stage A's G3 rule; on D it is the criterion that excluded the task. `gates.md` adds a per-seed real-minus-shuffle table, descriptive only.
17. **Lock task A only.** The data are pinned in `data.sha256` (the .bak, 72 parquets under `adventureworks_bak/`, the 4 label parquets); `run_aw.py` refuses to start if any hash differs. The section 9 analysis is `src/spatial/aw_analysis.py` (Stage A statistics imported from `spatial.analysis`).
