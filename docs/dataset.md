# AdventureWorks dataset audit (draft, corrected)

Status: written 2026-12-24 by `scripts/profile_dataset.py`. Every count comes from the parquet export in `data/adventureworks_bak/`. No model has been run. Items marked "decision pending" or "not yet implemented" are not done.

## 1. Dataset description

**What it is.** AdventureWorks2014 is Microsoft's sample OLTP database for a fictional bicycle manufacturer and retailer. It is synthetic. It covers sales (online customers and resellers), purchasing from vendors, production (work orders and bills of materials), people and employees. It reached us by restoring Microsoft's `AdventureWorks2014.bak` into a local SQL Server 2022 container and exporting each base table to parquet. The CTU relational server was unreachable from this network.

**Size as exported.**
- 71 tables in 6 schemas (Production 25, Sales 19, Person 13, HumanResources 6, Purchasing 5, dbo 3), 760,838 rows, 474 columns, 90 foreign keys (91 column mappings).
- The CTU page lists 71 tables, 754,248 rows and 486 columns. Rows are 0.9% above CTU's figure, inside the 1% tolerance. The 12 missing columns are geography, hierarchyid and xml types that the export skips.
- Skipped columns inside the chosen tables: Employee.OrganizationNode; Address.SpatialLocation; Person.AdditionalContactInfo, Demographics; ProductModel.CatalogDescription, Instructions; Store.Demographics.

**What we use.** 28 of the 71 tables, 516,548 rows (67.9% of all rows), selected for the four planned tasks in `docs/usecase.md` (D, R, A, P) plus the scrap check. The 8-table RelBench copy of AdventureWorks (3,864 rows) is too small and is not used.

**Time coverage.** Orders run from 2011-05-31 to 2014-06-30, so any cutoff after about 2014-03-01 has a truncated future. See section 5.2.

**Licence for the paper:** not yet verified.

## 2. Nodes

### 2.1 Chosen nodes, counts and missing values

28 node types, 516,548 nodes in total. "Null cells" counts empty values across all exported columns of the table.

| group | node | rows | cols | null_cells | pct | columns_with_nulls |
|---|---|---|---|---|---|---|
| Factory | Production.WorkOrder | 72,591 | 10 | 71,862 | 9.9% | 1: ScrapReasonID (71,862) |
| Factory | Production.WorkOrderRouting | 67,131 | 12 | 0 | 0.0% | 0: none |
| Factory | Production.TransactionHistory | 113,443 | 9 | 0 | 0.0% | 0: none |
| Factory | Production.Location | 14 | 5 | 0 | 0.0% | 0: none |
| Factory | Production.BillOfMaterials | 2,679 | 9 | 2,583 | 10.7% | 2: EndDate (2,480), ProductAssemblyID (103) |
| Product | Production.Product | 504 | 25 | 3,571 | 28.3% | 12: DiscontinuedDate (504), SellEndDate (406), SizeUnitMeasureCode (328), WeightUnitMeasureCode (299) (+8 more) |
| Product | Production.ProductSubcategory | 37 | 5 | 0 | 0.0% | 0: none |
| Product | Production.ProductCategory | 4 | 4 | 0 | 0.0% | 0: none |
| Product | Production.ProductModel | 128 | 4 | 0 | 0.0% | 0: none |
| Sales | Sales.SalesOrderHeader | 31,465 | 26 | 106,534 | 13.0% | 6: Comment (31,465), PurchaseOrderNumber (27,659), SalesPersonID (27,659), CurrencyRateID (17,489) (+2 more) |
| Sales | Sales.SalesOrderDetail | 121,317 | 11 | 60,398 | 4.5% | 1: CarrierTrackingNumber (60,398) |
| Sales | Sales.Customer | 19,820 | 7 | 19,185 | 13.8% | 2: StoreID (18,484), PersonID (701) |
| Sales | Sales.Store | 701 | 5 | 0 | 0.0% | 0: none |
| Sales | Sales.SalesTerritory | 10 | 10 | 0 | 0.0% | 0: none |
| Sales | Sales.SalesPerson | 17 | 9 | 6 | 3.9% | 2: TerritoryID (3), SalesQuota (3) |
| Sales | Sales.SpecialOffer | 16 | 11 | 12 | 6.8% | 1: MaxQty (12) |
| Sales | Sales.SpecialOfferProduct | 538 | 4 | 0 | 0.0% | 0: none |
| Sales | Sales.CreditCard | 19,118 | 6 | 0 | 0.0% | 0: none |
| Sales | Sales.CurrencyRate | 13,532 | 7 | 0 | 0.0% | 0: none |
| People and places | Person.Person | 19,972 | 11 | 47,381 | 21.6% | 3: Suffix (19,919), Title (18,963), MiddleName (8,499) |
| People and places | Person.Address | 19,614 | 8 | 19,252 | 12.3% | 1: AddressLine2 (19,252) |
| People and places | Person.StateProvince | 181 | 8 | 0 | 0.0% | 0: none |
| People and places | HumanResources.Employee | 290 | 15 | 1 | 0.0% | 1: OrganizationLevel (1) |
| Purchasing | Purchasing.PurchaseOrderHeader | 4,012 | 13 | 0 | 0.0% | 0: none |
| Purchasing | Purchasing.PurchaseOrderDetail | 8,845 | 11 | 0 | 0.0% | 0: none |
| Purchasing | Purchasing.Vendor | 104 | 8 | 98 | 11.8% | 1: PurchasingWebServiceURL (98) |
| Purchasing | Purchasing.ProductVendor | 460 | 11 | 305 | 6.0% | 1: OnOrderQty (305) |
| Purchasing | Purchasing.ShipMethod | 5 | 6 | 0 | 0.0% | 0: none |

Missing-value handling is not yet decided. Proposed: numeric NaN becomes 0 plus a missing-indicator column, categorical NaN becomes its own category. To be fixed in the addendum before any test number.

### 2.2 Prep per node

"Prep done" means what has actually been done so far, which is only the export. "Still required" is the plan from `docs/usecase.md` and the leak notes; none of it is implemented.

| node | time_role | prep_done | prep_still_required |
|---|---|---|---|
| Production.WorkOrder | event; seed time for D (StartDate) | Exported to parquet | Mask EndDate and ModifiedDate (D label; ModifiedDate = EndDate on 100% of rows). Scrap check: also mask ScrappedQty, StockedQty, ScrapReasonID. |
| Production.WorkOrderRouting | event; inherits its work order's StartDate | Exported to parquet | Mask ScheduledStartDate, ScheduledEndDate, ActualStartDate, ActualEndDate, ActualResourceHrs, PlannedCost, ActualCost. Keep LocationID and OperationSequence. |
| Production.TransactionHistory | event (TransactionDate) | Exported to parquet | Link to Product only (ReferenceOrderID is not linked). Keep rows with TransactionDate < seed time. Starts 2013-07-31, so report coverage by split. |
| Production.Location | static | Exported to parquet | None beyond the leak scan. |
| Production.BillOfMaterials | static | Exported to parquet | None beyond the leak scan. Top-level rows have no assembly (no edge). |
| Production.Product | static | Exported to parquet | Target node for P (paired with a cutoff month). Static attributes; log-transform heavy-tailed numerics. Mask SellStartDate and SellEndDate when on or after the seed cutoff (SellEndDate runs 2012-05-29 to 2013-05-29). |
| Production.ProductSubcategory | static | Exported to parquet | None. |
| Production.ProductCategory | static | Exported to parquet | None. |
| Production.ProductModel | static | Exported to parquet; skipped column(s): CatalogDescription, Instructions | None. |
| Sales.SalesOrderHeader | event (OrderDate) | Exported to parquet | Drop rows on or after the seed cutoff (R, P). Check ModifiedDate in the leak scan. |
| Sales.SalesOrderDetail | event; inherits its header's OrderDate | Exported to parquet | Drop lines on or after the cutoff. Add the derived direct edge to Product from ProductID (decided). |
| Sales.Customer | static | Exported to parquet | Target node for R. Static. Customers with no orders before the cutoff are excluded as seeds. |
| Sales.Store | static | Exported to parquet; skipped column(s): Demographics | None beyond the leak scan. |
| Sales.SalesTerritory | static | Exported to parquet | None. |
| Sales.SalesPerson | static | Exported to parquet | None. |
| Sales.SpecialOffer | static | Exported to parquet | Keep only offers with StartDate <= cutoff; open-end any EndDate on or after the cutoff (decided). |
| Sales.SpecialOfferProduct | static | Exported to parquet | None. |
| Sales.CreditCard | static | Exported to parquet | Check for identifier-like columns in the leak scan. |
| Sales.CurrencyRate | event (CurrencyRateDate) | Exported to parquet | Drop rows dated on or after the cutoff. |
| Person.Person | static | Exported to parquet; skipped column(s): AdditionalContactInfo, Demographics | Decided: folded into Customer and Employee features; not a separate node after folding. Its columns go through the leak scan. |
| Person.Address | static | Exported to parquet; skipped column(s): SpatialLocation | None. |
| Person.StateProvince | static | Exported to parquet | None. |
| HumanResources.Employee | static | Exported to parquet; skipped column(s): OrganizationNode | Decided: kept as a node (buyer hub for A: 12 buyers, none of them a SalesPerson). Person columns are folded in. |
| Purchasing.PurchaseOrderHeader | event (OrderDate) | Exported to parquet | Mask Status (Status 3 = rejected, all its lines have RejectedQty > 0). Header-level fields of the same order are visible only before the seed's order date. |
| Purchasing.PurchaseOrderDetail | event; inherits its header's OrderDate | Exported to parquet | Target node for A. Mask RejectedQty (label), ReceivedQty, StockedQty. Quantities on other lines of the same order are masked. |
| Purchasing.Vendor | static | Exported to parquet | None. |
| Purchasing.ProductVendor | static | Exported to parquet | None. |
| Purchasing.ShipMethod | static | Exported to parquet | None. |

## 3. Edges

Each foreign key between chosen tables becomes one relation (child to parent) plus its reverse. 37 relations, 867,067 edges, 1,734,134 directed edges (74 directed relation types).

A null child key means no edge. "Orphans" are child keys with no matching parent row. The compound key (`ProductID`, `SpecialOfferID`) on `SalesOrderDetail` is one relation.

| relation | key | edges | null_child_no_edge | orphans | parents_with_child | parents_ge2 | max_children | mean_children |
|---|---|---|---|---|---|---|---|---|
| SalesOrderDetail -> SalesOrderHeader | SalesOrderID | 121,317 | 0 | 0 | 31,465 of 31,465 | 21,209 | 72 | 3.86 |
| SalesOrderDetail -> SpecialOfferProduct | ProductID+SpecialOfferID | 121,317 | 0 | 0 | 484 of 538 | 446 | 4,633 | 250.65 |
| TransactionHistory -> Product | ProductID | 113,443 | 0 | 0 | 441 of 504 | 438 | 4,187 | 257.24 |
| WorkOrder -> Product | ProductID | 72,591 | 0 | 0 | 238 of 504 | 238 | 1,105 | 305.00 |
| WorkOrderRouting -> Location | LocationID | 67,131 | 0 | 0 | 7 of 14 | 7 | 30,107 | 9590.14 |
| WorkOrderRouting -> WorkOrder | WorkOrderID | 67,131 | 0 | 0 | 42,625 of 72,591 | 14,113 | 6 | 1.57 |
| SalesOrderHeader -> Address | BillToAddressID | 31,465 | 0 | 0 | 19,119 of 19,614 | 7,470 | 28 | 1.65 |
| SalesOrderHeader -> Address | ShipToAddressID | 31,465 | 0 | 0 | 19,119 of 19,614 | 7,470 | 28 | 1.65 |
| SalesOrderHeader -> Customer | CustomerID | 31,465 | 0 | 0 | 19,119 of 19,820 | 7,470 | 28 | 1.65 |
| SalesOrderHeader -> SalesTerritory | TerritoryID | 31,465 | 0 | 0 | 10 of 10 | 10 | 6,843 | 3146.50 |
| SalesOrderHeader -> ShipMethod | ShipMethodID | 31,465 | 0 | 0 | 2 of 5 | 2 | 27,659 | 15732.50 |
| SalesOrderHeader -> CreditCard | CreditCardID | 30,334 | 1,131 | 0 | 18,384 of 19,118 | 7,187 | 28 | 1.65 |
| Customer -> SalesTerritory | TerritoryID | 19,820 | 0 | 0 | 10 of 10 | 10 | 4,696 | 1982.00 |
| Address -> StateProvince | StateProvinceID | 19,614 | 0 | 0 | 74 of 181 | 68 | 4,564 | 265.05 |
| Customer -> Person | PersonID | 19,119 | 701 | 0 | 19,119 of 19,972 | 0 | 1 | 1.00 |
| SalesOrderHeader -> CurrencyRate | CurrencyRateID | 13,976 | 17,489 | 0 | 2,514 of 13,532 | 1,845 | 44 | 5.56 |
| PurchaseOrderDetail -> Product | ProductID | 8,845 | 0 | 0 | 265 of 504 | 213 | 130 | 33.38 |
| PurchaseOrderDetail -> PurchaseOrderHeader | PurchaseOrderID | 8,845 | 0 | 0 | 4,012 of 4,012 | 2,362 | 30 | 2.20 |
| PurchaseOrderHeader -> Employee | EmployeeID | 4,012 | 0 | 0 | 12 of 290 | 12 | 401 | 334.33 |
| PurchaseOrderHeader -> ShipMethod | ShipMethodID | 4,012 | 0 | 0 | 5 of 5 | 5 | 1,523 | 802.40 |
| PurchaseOrderHeader -> Vendor | VendorID | 4,012 | 0 | 0 | 86 of 104 | 82 | 51 | 46.65 |
| SalesOrderHeader -> SalesPerson | SalesPersonID | 3,806 | 27,659 | 0 | 17 of 17 | 17 | 473 | 223.88 |
| BillOfMaterials -> Product | ComponentID | 2,679 | 0 | 0 | 325 of 504 | 154 | 108 | 8.24 |
| BillOfMaterials -> Product | ProductAssemblyID | 2,576 | 103 | 0 | 238 of 504 | 224 | 18 | 10.82 |
| Customer -> Store | StoreID | 1,336 | 18,484 | 0 | 701 of 701 | 635 | 2 | 1.91 |
| Store -> SalesPerson | SalesPersonID | 701 | 0 | 0 | 13 of 17 | 13 | 80 | 53.92 |
| SpecialOfferProduct -> Product | ProductID | 538 | 0 | 0 | 295 of 504 | 147 | 5 | 1.82 |
| SpecialOfferProduct -> SpecialOffer | SpecialOfferID | 538 | 0 | 0 | 15 of 16 | 14 | 295 | 35.87 |
| ProductVendor -> Product | ProductID | 460 | 0 | 0 | 265 of 504 | 152 | 3 | 1.74 |
| ProductVendor -> Vendor | BusinessEntityID | 460 | 0 | 0 | 86 of 104 | 57 | 30 | 5.35 |
| Product -> ProductModel | ProductModelID | 295 | 209 | 0 | 119 of 128 | 37 | 12 | 2.48 |
| Product -> ProductSubcategory | ProductSubcategoryID | 295 | 209 | 0 | 37 of 37 | 28 | 43 | 7.97 |
| Employee -> Person | BusinessEntityID | 290 | 0 | 0 | 290 of 19,972 | 0 | 1 | 1.00 |
| StateProvince -> SalesTerritory | TerritoryID | 181 | 0 | 0 | 10 of 10 | 9 | 96 | 18.10 |
| ProductSubcategory -> ProductCategory | ProductCategoryID | 37 | 0 | 0 | 4 of 4 | 4 | 14 | 9.25 |
| SalesPerson -> Employee | BusinessEntityID | 17 | 0 | 0 | 17 of 290 | 0 | 1 | 1.00 |
| SalesPerson -> SalesTerritory | TerritoryID | 14 | 3 | 0 | 10 of 10 | 3 | 3 | 1.40 |

**Prep done:** edges were built from the export's foreign-key list and checked for orphans (the orphans column). Nothing else is implemented.

**Prep still required:**
- Add a derived direct `SalesOrderDetail` to `Product` edge from `ProductID` (121,317 edges; decided, so that depth 3 reaches products from customers and orders).
- Keep both `BillTo` and `ShipTo` address relations. They are 99.7% identical (99 of 31,465 orders differ), so 4 of the 74 directed types are near-collinear. State this in the addendum.
- `TransactionHistory` links to `Product` only. Edges are kept when `TransactionDate < seed_time`.
- Cut the `WorkOrder` to `ScrapReason` edge (that table is not a node).
- Twelve foreign keys from chosen tables point to tables that are not nodes (`BusinessEntity`, `UnitMeasure`, `CountryRegion`, `Currency`, `ScrapReason`). Those edges are dropped, so `Vendor` and `Store` get features from their own columns only.
- Apply the temporal rule to every event edge: drop it when its event is on or after the seed's cutoff.

## 4. Graph structure

### 4.1 Totals
- Nodes: 516,548 across 28 types.
- Edges: 867,067 (1,734,134 directed), over 37 relations.
- Weakly connected components: 12,612. The largest holds 503,676 nodes (97.5%). 12,872 nodes lie outside it.
- Isolated nodes (degree 0) by type are in the degree table below.

### 4.2 Degree by node type

| node | rows | isolated | mean_degree | median | max_degree |
|---|---|---|---|---|---|
| Production.WorkOrder | 72,591 | 0 | 1.9 | 2 | 7 |
| Production.WorkOrderRouting | 67,131 | 0 | 2.0 | 2 | 2 |
| Production.TransactionHistory | 113,443 | 0 | 1.0 | 1 | 1 |
| Production.Location | 14 | 7 | 4795.1 | 337 | 30,107 |
| Production.BillOfMaterials | 2,679 | 0 | 2.0 | 2 | 2 |
| Production.Product | 504 | 0 | 400.2 | 161 | 4,195 |
| Production.ProductSubcategory | 37 | 0 | 9.0 | 4 | 44 |
| Production.ProductCategory | 4 | 0 | 9.2 | 10 | 14 |
| Production.ProductModel | 128 | 9 | 2.3 | 1 | 12 |
| Sales.SalesOrderHeader | 31,465 | 0 | 10.4 | 9 | 79 |
| Sales.SalesOrderDetail | 121,317 | 0 | 2.0 | 2 | 2 |
| Sales.Customer | 19,820 | 0 | 3.6 | 3 | 30 |
| Sales.Store | 701 | 0 | 2.9 | 3 | 3 |
| Sales.SalesTerritory | 10 | 0 | 5148.0 | 4932 | 10,927 |
| Sales.SalesPerson | 17 | 0 | 266.9 | 229 | 551 |
| Sales.SpecialOffer | 16 | 1 | 33.6 | 7 | 295 |
| Sales.SpecialOfferProduct | 538 | 0 | 227.5 | 49 | 4,635 |
| Sales.CreditCard | 19,118 | 734 | 1.6 | 1 | 28 |
| Sales.CurrencyRate | 13,532 | 11,018 | 1.0 | 0 | 44 |
| Person.Person | 19,972 | 563 | 1.0 | 1 | 1 |
| Person.Address | 19,614 | 0 | 4.2 | 3 | 57 |
| Person.StateProvince | 181 | 0 | 109.4 | 1 | 4,565 |
| HumanResources.Employee | 290 | 0 | 14.9 | 1 | 402 |
| Purchasing.PurchaseOrderHeader | 4,012 | 0 | 5.2 | 5 | 33 |
| Purchasing.PurchaseOrderDetail | 8,845 | 0 | 2.0 | 2 | 2 |
| Purchasing.Vendor | 104 | 18 | 43.0 | 52 | 80 |
| Purchasing.ProductVendor | 460 | 0 | 2.0 | 2 | 2 |
| Purchasing.ShipMethod | 5 | 0 | 7095.4 | 1085 | 28,248 |

### 4.3 Co-parenting
- **`BillOfMaterials`** has two parents of the same type (`ComponentID` and `ProductAssemblyID`, both `Product`). 2,679 rows, 103 top-level rows with no assembly. 145 of 228 components are used in two or more assemblies (max 97). 223 of 238 assemblies have two or more components (max 15, mean 10.0).
- **`SalesOrderHeader`** has two address parents (`BillToAddressID`, `ShipToAddressID`), equal on 31,366 of 31,465 orders.
- **`ProductVendor`** (dual-sourcing): 460 rows over 265 products. 113 products have one vendor, 109 have two and 43 have three. 57 of 86 vendors supply two or more products (max 30).
- **`SpecialOfferProduct`:** 538 rows; 147 of 295 products sit under two or more offers (max 5).

### 4.4 Shared children and hubs
- `Product` has 13 child tables in the full database; 6 of them are nodes here (`WorkOrder`, `TransactionHistory`, `BillOfMaterials` through two foreign keys, `ProductVendor`, `PurchaseOrderDetail`, `SpecialOfferProduct`). The largest edge counts at the product hub are `TransactionHistory` (113,443) and `WorkOrder` (72,591). `SalesOrderDetail` (121,317 lines) reaches `Product` only through `SpecialOfferProduct`, unless the derived direct edge is added.
- Small lookups carry the largest fan-in: `Location` (30,107 routings on its top row), `ShipMethod` (27,659 orders), `SalesTerritory` (6,843 orders).
- Multi-line orders: 21,209 of 31,465 sales orders have two or more lines (max 72); 2,362 of 4,012 purchase orders have two or more lines.
- One-to-one leaf links (max one child per parent): `Customer` to `Person`, `Employee` to `Person`, `SalesPerson` to `Employee`. `Person` has no link to `Address` in this graph.

### 4.5 Hop distances that matter for depth
- Task R, `Customer` to `Product`: `Customer` to `SalesOrderHeader` to `SalesOrderDetail` to `SpecialOfferProduct` to `Product` is 4 hops without the derived edge, and 3 with it.
- Task P, `Product` to `Customer`: 4 hops without the derived edge (`Product`, `SpecialOfferProduct`, `SalesOrderDetail`, `SalesOrderHeader`, `Customer`), 3 with it.
- Task D: `WorkOrder` to `Product` to `ProductCategory` is 3 hops; `WorkOrder` to `WorkOrderRouting` to `Location` is 2.
- Task A: `PurchaseOrderDetail` to `PurchaseOrderHeader` to `Vendor` to `ProductVendor` is 3 hops.
- Stage A used depth 3 and fanout [10, 10, 10]. Depth for this dataset must be fixed in the addendum before any test number, chosen on validation only.

## 5. Other findings

### 5.1 Customer structure
- 19,820 customer rows. 19,119 have at least one order and 701 have none.
- 635 customers have both a person and a store; 701 have a store only; the rest are individuals. Of the 701 customers with no orders, 701 are store-only rows.

### 5.2 Date coverage of event tables

| node | column | min | max | nulls |
|---|---|---|---|---|
| Production.WorkOrder | StartDate | 2011-06-03 | 2014-06-02 | 0 |
| Production.TransactionHistory | TransactionDate | 2013-07-31 | 2014-08-03 | 0 |
| Sales.SalesOrderHeader | OrderDate | 2011-05-31 | 2014-06-30 | 0 |
| Sales.CurrencyRate | CurrencyRateDate | 2011-05-31 | 2014-05-31 | 0 |
| Purchasing.PurchaseOrderHeader | OrderDate | 2011-04-16 | 2014-09-22 | 0 |

Consequences: repeat-purchase windows after 2014-03-01 are truncated (the data ends 2014-06-30); `TransactionHistory` starts 2013-07-31.

### 5.3 Constant and leaking columns found (verified)
- `WorkOrder.ModifiedDate` equals `EndDate` on 100% of rows.
- Latest routing `ActualEndDate` equals `WorkOrder.EndDate` on 93.4% of orders; `ScheduledEndDate` on 46.5%.
- `PurchaseOrderHeader.Status` = 3 on 86 orders, every one of whose lines has `RejectedQty > 0`.
- `StockedQty = ReceivedQty - RejectedQty` on every purchase line; `StockedQty = OrderQty - ScrappedQty` on every work order.
- `TotalDue = SubTotal + TaxAmt + Freight`, and `SubTotal` is the sum of the order's line totals. Any target about an order's own money is computable from its lines.
- Constants: `ShipDate - OrderDate` is 7 days for 31,456 of 31,465 orders; `Status` is 5 on every sales order; `ActualCost = PlannedCost` on all 67,131 routing rows.

### 5.4 Corrections to earlier notes
- The path `Header -> Customer -> Person -> Address -> StateProvince` does not exist: `Person` has no foreign key to `Address` here. `Header -> Address -> StateProvince` is 2 hops.
- The 63,000-edge figure for the two address relations is the forward count only; directed it is 125,860.
- Store customers with orders are the 635 rows that carry both a person and a store, not the 701 store-only rows.

### 5.5 Reproduction
- Export: `scripts/run_bak_route.sh` (Microsoft `.bak` restored into a SQL Server 2022 container, exported by `scripts/export_adventureworks_from_bak.py`).
- This audit: `python scripts/profile_dataset.py` (needs pandas and pyarrow).

### 5.6 Open items
1. Leak scan across the chosen tables for D, R, A and P.
2. Decide the missing-value rule and the minimum-history rule for task P (the structural decisions are in section 6).
3. Build the label and split tables, including the task P test window that clears 2,000 rows.
4. Fix depth and fanout on validation only.
5. Verify the dataset licence for the paper.

## 6. Structural decisions (decided 2026-12-24, to be written into the addendum)

- **Derived edge `SalesOrderDetail` to `Product`** from `ProductID`: +1 relation, 121,317 edges.
- **`Person` is folded** into `Customer` and `Employee` features: removes 2 relations (19,119 + 290 edges) and the `Person` node type (19,972 nodes).
- **`Employee` stays a node.** The purchase-order buyers (12 employees) do not overlap with `SalesPerson`.
- **Both address relations stay**, with the near-collinearity noted.
- **Time rules:** `TransactionDate < cutoff` on every `TransactionHistory` edge; purchase rows on or after the cutoff are dropped (purchase dates run to 2014-09-22); offers with `StartDate > cutoff` are hidden and later `EndDate` values are open-ended; `Product.SellStartDate` and `SellEndDate` on or after the cutoff are masked.
- **Resulting graph:** 27 node types, 496,576 nodes, 36 relations (72 directed types), 968,975 edges (1,937,950 directed). Sections 2 to 4 above describe the mechanical graph before these decisions.
- **Task P split:** test cutoffs 2013-10 to 2014-05 (2,128 rows); train and validation use the 2,644 rows before; minimum-history rule and validation window still to be decided.
