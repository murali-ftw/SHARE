# Leak audit (draft, 2026-12-24)

Rows L01 to L16 cover the leaks stated in [usecase.md](usecase.md), [dataset.md](dataset.md) or [labels_report.md](labels_report.md); L17 was found by `scripts/leak_scan.py`. No model has been run. "Rule applied" is the rule the docs state. The rules are planned and not yet built into a loader. "not in repo" means the docs give no rule or number.

| ID | task | leak | evidence | rule applied |
|---|---|---|---|---|
| L01 | D | `WorkOrder.ModifiedDate` copies the label date `EndDate` | equal on 100% of 72,591 rows | mask |
| L02 | D | latest `WorkOrderRouting.ActualEndDate` (and `ScheduledEndDate`) track `WorkOrder.EndDate` | equal on 93.4% of orders (`ScheduledEndDate` 46.5%) | mask (all routing time and cost columns; `LocationID`, `OperationSequence` kept) |
| L03 | D | `WorkOrderRouting.ActualCost` duplicates `PlannedCost` | equal on all 67,131 routing rows | mask (part of the routing cost mask) |
| L04 | D, P | `Production.ProductInventory` is one end-of-data snapshot | single snapshot, carries information from after the cutoff | excluded |
| L05 | A | `PurchaseOrderHeader.Status` = 3 ("rejected") flags the label | 86 orders, every line has `RejectedQty > 0` | mask |
| L06 | A | `StockedQty = ReceivedQty - RejectedQty` | holds on every purchase line | mask (`RejectedQty`, `ReceivedQty`, `StockedQty`) |
| L07 | A | quantities on other lines of the same purchase order | not in repo | mask (design decision) |
| L08 | A, P | purchase rows dated after the end of sales | purchase dates run to 2014-09-22, sales end 2014-06-30 | time rule (rows on or after the cutoff dropped) |
| L09 | C | `StockedQty = OrderQty - ScrappedQty` | holds on every work order | mask (`ScrappedQty`, `StockedQty`) |
| L10 | C | `ScrapReasonID` marks the positives | non-null on exactly the 729 positive rows | mask, and the edge to `ScrapReason` is excluded |
| L11 | R, P | `TransactionHistory` sales rows repeat the label source | 74,575 rows, all matching real sales orders, running to 2014-06-30 | time rule (`TransactionDate < cutoff`) |
| L12 | R, P | sales orders and lines dated inside the label window | not in repo (the R label is defined by orders in the 90 days after 2014-03-01) | time rule (drop on or after the cutoff) |
| L13 | P | `Product.SellEndDate` reveals the end of selling | runs 2012-05-29 to 2013-05-29 across 98 products | mask when on or after the cutoff (also `SellStartDate`) |
| L14 | P | future `SpecialOffer` rows and their end dates | not in repo | time rule (`StartDate <= cutoff`; later `EndDate` open-ended) |
| L15 | none yet | `TotalDue = SubTotal + TaxAmt + Freight`, `SubTotal` = sum of line totals | identity on every order | not in repo (no task targets an order's money) |
| L16 | none yet | constant or near-constant sales columns | `ShipDate - OrderDate` = 7 days on 31,456 of 31,465 orders; `SalesOrderHeader.Status` = 5 on every order | `Status`: excluded as a constant column ([decisions.md](decisions.md)); `ShipDate`: not in repo |
| L17 | D, C | `WorkOrderRouting.ModifiedDate` copies the masked `ActualEndDate` (found by the leak scan, 2026-12-24) | equal on 100% of 50,876 train+val routing rows; aggregated per order it scores AUC 0.921 for D, the same as `ActualEndDate` | mask |

Checked and clean (from [usecase.md](usecase.md)): `PurchaseOrderDetail.LineTotal = OrderQty * UnitPrice` and the header `SubTotal` do not involve `RejectedQty`. Work-order rows in `TransactionHistory` are dated at `StartDate`, not `EndDate`.

## Leak scan status

Run on 2026-12-24 with `scripts/leak_scan.py` (results below).
- **First pass:** documented masks only (`--doc-masks-only`). It flagged 2 visible D columns, both aggregates of `WorkOrderRouting.ModifiedDate`, as copies of the masked `ActualEndDate`. That is L17.
- **Fix:** the mask was added to [usecase.md](usecase.md) section 3 and to [decisions.md](decisions.md).
- **Second pass:** with the mask in place, no visible column is flagged on any task.

Limits of the screen:
- It looks at one column at a time and one hop of aggregation. It does not test combinations of columns.
- It can miss a leak in a column that is mostly null. The documented L02 `ActualEndDate` reaches only AUC 0.921 because 43% of train+val work orders have no routing. Copies of masked columns are therefore checked separately, by equality.
- All `ModifiedDate` columns are audit timestamps. Under the decision of 2026-12-24 in [decisions.md](decisions.md), they are dropped from features in every table.

## Leak scan results

Command: `venv312/bin/python scripts/leak_scan.py --write` (train+val rows only; test rows are dropped on load). Thresholds: AUC > 0.95 or < 0.05, |Spearman| > 0.95, equal to the label on >= 99% of rows (P: >= 90%, label or units), date within 1 day of the label date on >= 90% (D). Categorical and id columns: train target mean scored on val.

### (a) Re-verification of the documented leaks (train+val rows)

| ID | documented | measured |
|---|---|---|
| L01 | ModifiedDate == EndDate on 100% of 72,591 | 100.0% of 56,502 train+val work orders |
| L02 | latest ActualEndDate == EndDate 93.4%; ScheduledEndDate 46.5% | 93.5% / 46.3% of 32,426 train+val orders with routing (latest = max date) |
| L03 | ActualCost == PlannedCost on all 67,131 routing rows | 100.0% of 50,876 train+val routing rows |
| L04 | single end-of-data snapshot | 1,069 rows, 24 distinct ModifiedDate dates, 2008-03-31 to 2014-08-12 |
| L05 | Status 3 on 86 orders, all lines RejectedQty > 0 | 64 train+val orders with Status 3; 100.0% of their 104 lines rejected; lines with RejectedQty > 0 on non-Status-3 orders: 172 |
| L06 | StockedQty = ReceivedQty - RejectedQty on every line | 100.0% of 3,567 train+val lines |
| L07 | not in repo | 37.2% of 215 train+val rejected lines on multi-line orders have another rejected line on the same order |
| L08 | purchase dates to 2014-09-22, sales end 2014-06-30 | purchase OrderDate max 2014-09-22, sales OrderDate max 2014-06-30; 481 purchase headers after the end of sales (row count only) |
| L09 | StockedQty = OrderQty - ScrappedQty on every work order | 100.0% of 56,502 train+val work orders |
| L10 | ScrapReasonID non-null on exactly the 729 positives | non-null 539, ScrappedQty > 0 539, agreement 100.0% (train+val) |
| L11 | 74,575 sales rows, all matching real orders, to 2014-06-30 | 74,575 type-S rows overall, max 2014-06-30; train+val (< 2013-10-01): 16,642, 100.0% match a sales line |
| L12 | not in repo | definitional: the R label is computed from these rows; no measurement |
| L13 | SellEndDate 2012-05-29 to 2013-05-29 across 98 products | 2012-05-29 to 2013-05-29 across 98 products; SellStartDate 2008-04-30 to 2013-05-30 |
| L14 | not in repo | 16 offers, StartDate 2011-05-01 to 2014-03-31; 7 start after the first P cutoff 2012-06-01 |
| L15 | TotalDue = SubTotal + TaxAmt + Freight; SubTotal = sum of line totals | 100.0% / 100.0% of 13,583 train+val orders |
| L16 | ShipDate - OrderDate = 7 days on 31,456 of 31,465; Status 5 always | 13,583 of 13,583 train+val orders at 7 days; Status values [5] |

### (b) One-column screen

| task | seeds (train+val) | train | val | columns screened | visible | visible flagged | masked | masked flagged |
|---|---|---|---|---|---|---|---|---|
| D | 56,502 | 39,031 | 17,471 | 84 | 66 | 0 | 18 | 2 |
| A | 3,567 | 1,677 | 1,890 | 100 | 92 | 0 | 8 | 1 |
| R | 97,283 | 85,239 | 12,044 | 76 | 76 | 0 | 0 | 0 |
| P | 2,232 | 1,176 | 1,056 | 129 | 127 | 0 | 2 | 0 |

**D** (AUC). Flagged visible columns: none.
Masked columns flagged (positive controls): `WorkOrder.EndDate` (1.000, eq 1.00), `WorkOrder.ModifiedDate` (1.000, eq 1.00).
Strongest visible columns: `n(WorkOrderRouting+Location)` 0.807, `WorkOrder.ProductID` 0.781, `Product.Name` 0.781, `Product.ProductNumber` 0.781, `ProductSubcategory.Name` 0.753.

**A** (AUC). Flagged visible columns: none.
Masked columns flagged (positive controls): `PurchaseOrderDetail.RejectedQty` (1.000, eq 0.92).
Strongest visible columns: `Employee.Person.ModifiedDate` 0.731, `ProductVendor.UnitMeasureCode` 0.730, `n(other lines same order)` 0.290, `PurchaseOrderDetail.LineTotal` 0.704, `Employee.Person.FirstName` 0.695.

**R** (AUC). Flagged visible columns: none.
Masked columns flagged (positive controls): none.
Strongest visible columns: `n(SalesOrderDetail)` 0.663, `max(SalesOrderHeader.OnlineOrderFlag)` 0.338, `mean(SalesOrderHeader.OnlineOrderFlag)` 0.338, `Customer.ModifiedDate` 0.344, `SalesTerritory.ModifiedDate` 0.344.

**P** (Spearman rho). Flagged visible columns: none.
Masked columns flagged (positive controls): none.
Strongest visible columns: `units(last month)` 0.880, `max(SalesOrderDetail.ModifiedDate)` 0.648, `max(SalesOrderDetail.OrderDate)` 0.648, `mean(WorkOrder.DueDate)` 0.506, `mean(WorkOrder.StartDate)` 0.506.

