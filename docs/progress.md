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
