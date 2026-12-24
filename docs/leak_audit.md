# Leak audit (draft, 2026-12-24)

Rows cover only the leaks already stated in [usecase.md](usecase.md), [dataset.md](dataset.md) or [labels_report.md](labels_report.md). No model has been run. "Rule applied" is the rule the docs state. The rules are planned and not yet built into a loader. "not in repo" means the docs give no rule or number.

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

Checked and clean (from [usecase.md](usecase.md)): `PurchaseOrderDetail.LineTotal = OrderQty * UnitPrice` and the header `SubTotal` do not involve `RejectedQty`. Work-order rows in `TransactionHistory` are dated at `StartDate`, not `EndDate`.

## Leak scan status

Not yet run. The planned script is `scripts/leak_scan.py` (not yet written). It will scan every column within two hops of each task's target for an exact match with the label or its date columns, or for a single-column AUC above 0.95 ([usecase.md](usecase.md) section 2). Results will be added below.
