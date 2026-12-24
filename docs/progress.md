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
