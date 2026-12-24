# AdventureWorks use cases (draft, nothing locked)

Status: draft written 2026-12-24. No model has been run on any task. Every number below was computed from the exported tables in `data/adventureworks_bak/tables/` (71 tables, 760,838 rows). Anything marked "not yet built" or "design decision" is not verified.

Purpose: test whether a relation-aware graph encoder (SHARE, RGCN, RGAT) adds signal beyond (a) no edges, (b) shuffled edges and (c) a tabular model with neighbour aggregates. The benchmark is a pure representation-learner benchmark with no use-case heads. Null and negative results are reported.

## 1. The task family

Four tasks, each its own Holm family (Holm correction within each task; see [decisions.md](decisions.md)). A fifth (scrap) is a validation-only check and is outside the Holm family.

| Id | Task | Target node | Label | Test rows |
|---|---|---|---|---|
| D | Work-order lateness | `Production.WorkOrder` | `EndDate > DueDate` | 16,089 (StartDate from 2014-01-01) |
| R | Customer repeat purchase | `Sales.Customer` | another order within 90 days of 2014-03-01 | 15,128 customers |
| A | Purchase-line rejection | `Purchasing.PurchaseOrderDetail` | `RejectedQty > 0` | 5,278 (ordered from 2014-01-01) |
| P | Product demand | `Production.Product` at a monthly cutoff | log units sold in the next calendar month | 2,128 (cutoffs 2013-10 to 2014-05) |
| C | Work-order scrap (validation only) | `Production.WorkOrder` | `ScrappedQty > 0` | 16,089 rows |

## 2. Rules that apply to every task

- **Temporal filtering.** Every event row and edge dated after the sampler time is hidden from that seed's graph. Static tables (products, locations, vendors, territories) stay. The visibility rule (decided 2026-12-24, [decisions.md](decisions.md)): the sampler sees a node or edge when max(edge time, source time) <= t, with t = seed_time + visibility_offset_s. R and P (cutoff-seeded): offset -1 s, so strictly before the cutoff. D and A (seeded at their own event time): offset 0, at or before, as in Stage A, so a seed sees its own edges; the label-bearing columns of same-instant rows are masked and tested. `TransactionHistory` edges are timed at `TransactionDate` + 1 s, so they are strictly earlier than the seed for every task.
- **Admissibility gate.** Real edges must beat cohort-shuffled edges by more than 2 times the larger seed SD on validation, with at least 2,000 test rows. If not, the task is reported as "no usable signal" and no test numbers are opened.
- **Required controls on every task:** no-edge baseline, shuffled-edge baseline, and LightGBM with neighbour aggregates. Candidates: SHARE, RGCN, RGAT, GAT, GraphSAGE.
- **Leak scan before any lock.** For each task, scan every column in every table within two hops for an exact match with the label or its date columns, or single-column AUC above 0.95. Two leaks below (`WorkOrder.ModifiedDate`, `PurchaseOrderHeader.Status`) were found by hand and would have been found by this scan.
- **Locking.** The test split stays locked until the addendum is committed and the lock file holds its sha256. The lock file is written by Murali. No setting changes after a test number exists.
- **Reporting.** All four family tasks are reported whatever the result. "No detectable difference" is never reported as equivalence.
- **Compound keys.** `SalesOrderDetail` links to `SpecialOfferProduct` through the pair (`ProductID`, `SpecialOfferID`). The product link for a sales line is the `ProductID` half of that key. The loader must handle this explicitly.
- **Twin tables.** Several tables are 1:1 twins (for example `Person`, `Password`, `EmailAddress` and `PersonPhone` each have 19,972 rows). They add no information and are left out unless a task lists them.

## 3. Task D: work-order lateness

### What is predicted
Whether a manufacturing order finishes after its due date. `DueDate` is always 11 days after `StartDate`, so "late" means a duration over 11 days. Overall 31.4% are late.

### Target nodes and split
`Production.WorkOrder`: 72,591 rows, 238 distinct products. The test window is orders with `StartDate` on or after 2014-01-01 (16,089 rows). The train/validation boundary is a design decision, to be chosen from validation-only counts.

### Why it is a fair test
- `ProductID` alone predicts lateness with 72.7% accuracy against a 68.6% majority baseline, so the label is not determined by the product.
- Within-product variance of duration is 20.7 against 28.1 overall, so product explains about a quarter of it. The rest depends on routing structure.

### Nodes required to predict the target
| Tier | Node type | Reached via | Why |
|---|---|---|---|
| Required | `Production.Product` | `WorkOrder.ProductID` | the item being built; the 13-table hub |
| Required | `Production.WorkOrderRouting` | `WorkOrderID` | which operations and in what order (structure only) |
| Required | `Production.Location` | `WorkOrderRouting.LocationID` | the work centre of each operation |
| Useful | `Production.ProductSubcategory`, `ProductCategory`, `ProductModel` | via `Product` | product grouping |
| Useful | `Production.BillOfMaterials` | `ProductAssemblyID`, `ComponentID` | how complex the assembly is |
| Optional | `Production.TransactionHistory` | `ProductID` | covers 43% of all work orders, and every work order started on or after 2013-07-31 has a row, so existence carries no information; its work-order rows are dated at `StartDate`, not `EndDate`, so it is not a leak |
| Excluded | `Production.ProductInventory` | `ProductID`, `LocationID` | single end-of-data snapshot, so it carries information from after the cutoff |
| Excluded | `Production.ScrapReason` | `WorkOrder.ScrapReasonID` | cut for consistency with the scrap task |

### Masks on the seed row and its neighbours
- `WorkOrder.EndDate` (the label) and `WorkOrder.ModifiedDate`, which equals `EndDate` on 100% of rows.
- `WorkOrderRouting` time and cost columns: `ScheduledStartDate`, `ScheduledEndDate`, `ActualStartDate`, `ActualEndDate`, `ActualResourceHrs`, `PlannedCost`, `ActualCost`, and `ModifiedDate` (equals `ActualEndDate` on 100% of train+val routing rows; found by `scripts/leak_scan.py`, leak L17). The latest routing `ActualEndDate` equals the work order's `EndDate` on 93.4% of orders, and `ScheduledEndDate` on 46.5%.
- Routing keeps `LocationID` and `OperationSequence` (structure, not label-derived).
- Design decision: a neighbouring work order of the same product is visible only if it ended before the seed's `StartDate`. Not yet implemented.

### Risks
The tabular model with product aggregates will be strong. A tie is the likely outcome.

## 4. Task R: customer repeat purchase

### What is predicted
Whether a customer places another order within 90 days of the cutoff. The positive rate is 0.118 on train and 0.204 on validation ([labels_report.md](labels_report.md)).

### Target nodes and split
`Sales.Customer` nodes with at least one order before 2014-03-01: 15,128 customers. Customers whose first order falls after the cut are excluded. Only the 2014-03-01 cutoff with a 90-day window is valid, because the data ends 2014-06-30 and later cutoffs or longer horizons are truncated.

Split (frozen 2026-12-24, step 2): train on monthly cutoffs 2012-01 to 2013-09, validate at 2013-12-01 (label window ends 2014-02-28), test at 2014-03-01. The label rate shifts from 0.118 (train) to 0.204 (val); this is a reported limitation.

### Why it is a fair test
- Stores reorder at 70.6% against 18.0% for individuals (store customers average 5.99 orders, individuals 1.50).
- The store flag alone reaches 81.5% accuracy against 79.8% for always predicting "no", so it is informative but does not explain the label.

### Nodes required to predict the target
| Tier | Node type | Reached via | Why |
|---|---|---|---|
| Required | `Sales.SalesOrderHeader` (before the cutoff only) | `CustomerID` | the order history: counts, recency, value |
| Required | `Sales.SalesOrderDetail` (before the cutoff only) | `SalesOrderID` | what was bought |
| Required | `Production.Product` | `SalesOrderDetail.ProductID` | product bought; the hub |
| Required | `Sales.Store` | `Customer.StoreID` | reseller or individual, and the store's rep |
| Required | `Sales.SalesTerritory` | `Customer.TerritoryID`, `SalesOrderHeader.TerritoryID` | region |
| Useful | `Sales.SalesPerson` | `Store.SalesPersonID`, `SalesOrderHeader.SalesPersonID` | the rep, for store customers |
| Useful | `Production.ProductSubcategory`, `ProductCategory`, `ProductModel` | via `Product` | product grouping |
| Useful | `Sales.SpecialOffer`, `SpecialOfferProduct` | `SalesOrderDetail` | which promotions the customer used |
| Folded | `Person.Person` | `Customer.PersonID` | columns become `Customer` features; not a separate node (section 8) |
| Useful | `Person.Address`, `StateProvince` | `BillToAddressID`, `ShipToAddressID` | location; the two addresses are equal on 99.7% of orders |
| Optional | `Purchasing.ShipMethod`, `Sales.CreditCard`, `CurrencyRate` | `SalesOrderHeader` | order attributes |

### Masks and filters
- Drop every `SalesOrderHeader`, `SalesOrderDetail` and dependent event row dated on or after 2014-03-01.
- Do not use any order dated inside the label window anywhere in the graph, including through shared products.

### Risks
The store flag must be in the tabular baseline. The target is a behaviour label, so the signal may mostly sit in the customer's own order count and recency.

## 5. Task A: purchase-line rejection

### What is predicted
Whether a supplier order line has at least one rejected unit (`RejectedQty > 0`). Overall about 6.4%.

### Target nodes and split
`Purchasing.PurchaseOrderDetail`: 8,845 lines on 4,012 headers, from 86 vendors. The test window is lines ordered from 2014-01-01: 5,278 lines. Only 3,567 lines (276 positives) fall before 2014, so training data is thin. The train/validation boundary is frozen at 2013-09-01 (step 2; [decisions.md](decisions.md)): train 1,677 lines (169 positives), val 1,890 (107).

### Why it is a fair test
- Vendor and product history are expected to carry signal, and also give a strong tabular baseline. (Two AUCs computed earlier on the 2014 test-window lines were removed on 2026-12-24 under the rule that no test statistic is used.)
- 22% of purchase lines are for products with a single listed vendor.

### Nodes required to predict the target
| Tier | Node type | Reached via | Why |
|---|---|---|---|
| Required | `Purchasing.PurchaseOrderHeader` | `PurchaseOrderID` | order date, buyer, ship method |
| Required | `Purchasing.Vendor` | `PurchaseOrderHeader.VendorID` | vendor quality history |
| Required | `Production.Product` | `PurchaseOrderDetail.ProductID` | product quality history; the hub |
| Useful | `Purchasing.ProductVendor` | `ProductID`, `BusinessEntityID` | vendor terms for the product (460 rows) |
| Useful | `HumanResources.Employee` | `PurchaseOrderHeader.EmployeeID` | the buyer; kept as a node (12 buyers, none of them a `SalesPerson`; one buyer has 401 orders) |
| Useful | `Purchasing.ShipMethod` | `PurchaseOrderHeader.ShipMethodID` | shipping method |
| Useful | `Production.ProductSubcategory`, `ProductCategory`, `ProductModel` | via `Product` | product grouping |
| Optional | Earlier `PurchaseOrderDetail` lines of the same vendor or product | via `Vendor`, `Product` | rejection history; only lines from orders before the seed's date |

### Masks on the seed row and its neighbours
- `RejectedQty` (the label), `ReceivedQty` and `StockedQty`, because `StockedQty = ReceivedQty - RejectedQty` on every row.
- `PurchaseOrderHeader.Status`: Status 3 ("rejected") covers 86 orders, and every line on them has `RejectedQty > 0`. Status counts overall: 4 (complete) 3,689, 1 (pending) 225, 3 (rejected) 86, 2 (approved) 12.
- Design decision: other lines on the same purchase order have their quantities masked too.
- Checked and clean: `LineTotal` equals `OrderQty * UnitPrice` on every row, and the header `SubTotal` is the sum of line totals. Neither involves the rejected quantity.

### Risks
Thin training data and strong vendor and product baselines. A tie is the likely outcome.

## 6. Task P: product demand

### What is predicted
Units sold of a product in the next calendar month after a monthly cutoff, on a log scale. 47.3% of rows are zero.

### Target nodes and split
`Production.Product` paired with a cutoff month (entity-at-time rows). 266 products have ever been sold. The 24 monthly cutoffs from 2012-06 to 2014-05 give 4,772 rows.

Split (frozen 2026-12-24, step 2; [decisions.md](decisions.md)): test cutoffs 2013-10 to 2014-05 = 2,128 rows (unchanged; clears the 2,000 gate). Only rows with at least 3 months since the product's first sale are kept. Train = cutoffs 2012-06 to 2013-03 (1,176 rows), validation = cutoffs 2013-04 to 2013-09 (1,056 rows). The rule removes 144 train and 268 validation rows and no test rows.

### Why it is a fair test
- The 3-month average of units sold correlates 0.764 with the label, and last month's units correlate 0.452. Edges must add something beyond history.
- The top 10% of rows carry 57.8% of units, so a log scale and a zero-share report are needed.

### Nodes required to predict the target
| Tier | Node type | Reached via | Why |
|---|---|---|---|
| Required | `Sales.SalesOrderDetail` (before the cutoff only) | `ProductID` | demand history |
| Required | `Sales.SalesOrderHeader` (before the cutoff only) | `SalesOrderID` | order date, territory, online or reseller |
| Required | `Sales.Customer`, `Store`, `SalesTerritory` | via the order header | who and where demand comes from |
| Useful | `Sales.SpecialOffer`, `SpecialOfferProduct` | `ProductID` | promotion calendar |
| Useful | `Production.ProductSubcategory`, `ProductCategory`, `ProductModel` | via `Product` | product grouping |
| Useful | `Production.WorkOrder` (before the cutoff only) | `ProductID` | supply side |
| Useful | `Purchasing.ProductVendor`, `PurchaseOrderDetail` (before the cutoff only) | `ProductID` | purchasing side |
| Useful | `Production.BillOfMaterials` | `ProductAssemblyID`, `ComponentID` | assembly and component links |
| Optional | `Production.TransactionHistory` | `ProductID` | starts 2013-07-31, so it covers part of the window only |
| Excluded | `Production.ProductInventory` | `ProductID` | end-of-data snapshot |

### Masks and filters
- Drop every sales line, work order and purchase event on or after the cutoff.
- Offers: keep only `SpecialOffer` rows with `StartDate <= cutoff`, and open-end any `EndDate` on or after the cutoff (decided).
- Mask `Product.SellStartDate` and `Product.SellEndDate` when on or after the cutoff. `SellEndDate` runs 2012-05-29 to 2013-05-29 across 98 products, so it would reveal the end of selling for training cutoffs before 2013-06. `BillOfMaterials.EndDate` falls in 2010 and is not an issue.
- `TransactionHistory` sales rows (74,575, all matching real sales orders, running to 2014-06-30) duplicate the label source, so `TransactionDate < cutoff` is mandatory.

### Risks
Heavy tails and a strong history baseline. Reporting on the log scale with the zero share is required.

## 7. Scrap check (validation only, not in the family)

- **Label:** `ScrappedQty > 0` on `Production.WorkOrder`. 729 of 72,591 orders overall (1.0%); the 2014 test window has 16,089 rows (test positives not reported).
- **Role:** run the shuffled-edge gate on validation only. Open the test split only if it passes. Until then it is outside the Holm family.
- **Masks if it passes:** `ScrappedQty`, `StockedQty` (equals `OrderQty - ScrappedQty`), and `ScrapReasonID` (non-null on exactly the 729 positive rows). The edge to `ScrapReason` is cut.
- **Nodes:** the same as task D (`Product`, `WorkOrderRouting`, `Location`, plus `BillOfMaterials`). Link `TransactionHistory` only after a leak check.
- **Baseline:** scrap concentrates by product (the two worst products scrap 19% and 17% of orders), so a tabular model on `ProductID` will be strong.

## 8. Structural decisions (decided 2026-12-24, to be written into the addendum)

1. **Derived edge `SalesOrderDetail` to `Product`** from the `ProductID` column (121,317 edges, +1 relation). Without it, `Customer` to `Product` (task R) and `Product` to `Customer` (task P) are 4 hops; with it they are 3. Depth 3 then reaches the key tables, not every table (for example `ProductSubcategory` from `Customer` is still 4 hops). Depth itself is chosen on validation only.
2. **Fold `Person` into `Customer` and `Employee`** (its columns become node features). This removes 2 relations (`Customer` to `Person` 19,119 edges, `Employee` to `Person` 290 edges) and the `Person` node type (19,972 nodes, 563 of them isolated). The `Person` columns go through the leak scan before use.
3. **Keep `Employee` as a node and do not fold it into `SalesPerson`.** The 12 purchase-order buyers have no overlap with the 17 `SalesPerson` ids, so folding would delete the buyer hub for task A.
4. **Keep both `BillTo` and `ShipTo` address relations**, and state in the addendum that 4 directed types are near-collinear (99 of 31,465 orders differ).
5. **Time rules.** `TransactionDate < cutoff` for every `TransactionHistory` edge in every task. Drop `PurchaseOrderHeader` and `PurchaseOrderDetail` rows on or after the cutoff (purchase dates run to 2014-09-22, past the 2014-06-30 end of sales). Offer and product date rules are in section 6.
6. **Task P split** is as in section 6.

Graph size after these decisions: 27 node types, 496,576 nodes, 36 relations (72 directed types), 968,975 edges (1,937,950 directed). Before them (the mechanical graph in `docs/dataset.md` sections 2 to 4): 28 types, 516,548 nodes, 37 relations, 867,067 edges.

## 9. Open items before any lock

1. Write the leak scan and run it for D, R, A and P.
2. ~~Task P split, minimum-history rule and validation window~~: frozen, see [decisions.md](decisions.md).
3. ~~Train/validation boundaries for D, R and A~~: frozen, see [decisions.md](decisions.md).
4. Decide the neighbour-visibility rules marked "design decision" above (neighbouring work orders in D, other lines of the same purchase order in A).
5. Write the AdventureWorks addendum, commit it, and have Murali write the lock file.
6. Loader: where it lives and what it must handle are now in [decisions.md](decisions.md).
