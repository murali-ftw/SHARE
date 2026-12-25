# AdventureWorks loader (`src/spatial/aw_data.py`)

Status: written 2026-12-24 (then on branch `aw-comparison`, since merged into `testing`). It uses validation and training data only: no test label is read, and the test split is locked behind `prereg/addendum_aw.md` + `prereg/LOCK_aw`, neither of which exists. No file of the Stage A package (`spatial.data`, `train`, `runner`, `analysis`) is edited.

## How it plugs in

- **Stand-in objects.** `aw_data.Table`, `Database` and `AWTask` provide exactly what `spatial.graph.build_graph`, `spatial.features.build_features`, `spatial.data.seed_arrays` / `labels` / `evaluate_split` and `spatial.train.fit` read:
  - from each table: `table_dict[*].df`, `.pkey_col`, `.time_col`, `.fkey_col_to_pkey_table`;
  - from each task: `entity_table`, `entity_col`, `time_col`, `target_col`, `task_type.value`, `metrics[0].__name__` (`roc_auc` or `nmae`), `get_table(split)`, `evaluate(pred, target_table)`, `get_db()`;
  - from the dataset: `val_timestamp`.
- **Injection.** `aw_data.install()` monkeypatches `load_dataset`, `load_task` and `STAGE_A_TASKS` in `spatial.data` and in every spatial module already imported. `spatial.train` imported these names directly, so patching `spatial.data` alone would not reach it. The entry scripts in `scripts/04-adventureworks/` import `spatial.train` first, then call `install()`. `install()` also points `spatial.controls.shuffle_graph` at the AW wrapper (shuffle floor, below).
- **Data path.** `$SHARE2_DATA`, default `/Users/muralik/Documents/Programs/SHARE2/data`.
- **Node names.** `Schema.Table` becomes `Schema_Table`, because torch `ModuleDict` keys cannot contain `.`.

## Graph

27 node types, 496,576 nodes, 36 relations (72 directed types) and 968,975 edges. These equal `docs/dataset.md` section 6 and are tested.

- **Person folded.** `Person.Person` is not a node. Its columns (`PersonType`, `Title`, names, `EmailPromotion`) join `Sales_Customer` (via `PersonID`) and `HumanResources_Employee` (via `BusinessEntityID`) as features with the prefix `Person_`.
- **The compound FK.** `FK_SalesOrderDetail_SpecialOfferProduct_SpecialOfferIDProductID` joins `SalesOrderDetail` (`ProductID`, `SpecialOfferID`) to `SpecialOfferProduct`. It is the only multi-column FK among node tables in `_foreign_keys.parquet` (90 FKs, 91 column mappings). The loader asserts this.
  - It is mapped through the surrogate column `SalesOrderDetail.SpecialOfferProductKey`, which points to `SpecialOfferProduct._sop_key`.
  - All 121,317 sales lines match.
- **Derived edge.** `SalesOrderDetail.ProductID` to `Product`: 121,317 edges.
- **Surrogate keys** for tables with composite primary keys: `SpecialOfferProduct._sop_key`, `ProductVendor._pv_key`, `WorkOrderRouting._routing_key`.
  - `SalesOrderDetailID` and `PurchaseOrderDetailID` are unique on their own (121,317 and 8,845 rows), so they serve as keys and need no surrogate. (`docs/decisions.md` had said `PurchaseOrderDetail` needs one; the data show it does not.)
- **FK rows dropped:** only the documented null child keys (`docs/dataset.md` section 3). There are no orphans.
  - `SalesOrderHeader`: `SalesPersonID` 27,659, `CurrencyRateID` 17,489, `CreditCardID` 1,131.
  - `Customer.StoreID` 18,484.
  - `Product`: `ProductModelID` 209, `ProductSubcategoryID` 209.
  - `BillOfMaterials.ProductAssemblyID` 103.
  - `SalesPerson.TerritoryID` 3.

## Time columns and visibility

- **Edge time** is the child row's time. A static table's rows get t0, the earliest time in the database (2011-04-16).
- **Time columns** are set only on event tables, and never use `ModifiedDate` or `EndDate`:

  | Table | Time column |
  |---|---|
  | `SalesOrderHeader`, `PurchaseOrderHeader` | `OrderDate` |
  | `SalesOrderDetail`, `PurchaseOrderDetail` | `OrderDate`, taken from the header |
  | `WorkOrder` | `StartDate` |
  | `WorkOrderRouting` | its work order's `StartDate` (equal to `ScheduledStartDate` on 100% of rows) |
  | `SpecialOffer` | `StartDate` |
  | `TransactionHistory` | `EdgeTime = TransactionDate + 1 s` |
- **Sampler time.** The sampler gets t = `seed_time + visibility_offset_s`. A node or edge is visible if `max(edge time, source time) <= t`, as in Stage A.
  - **R and P: offset −1 s.** These tasks are seeded at a cutoff. Nothing dated at or after the cutoff is visible.
  - **D and A: offset 0.** At or before the seed's own event time, so a seed sees its own edges.
  - The label tables' `seed_time` values are unchanged.
- **The `+1 s` on `TransactionHistory`** makes its edges strictly earlier than the seed for every task. For D and A, a row dated on the seed's own day is not visible.

## Columns removed (the same database serves all four tasks)

Masks come from `docs/usecase.md` and `docs/leak_audit.md` (L01–L03, L05, L06, L09, L10, L17). Also removed:
- every datetime column that is not the table's time column, because the Stage A encoder refuses extra datetime columns (this also covers the `SellStartDate`/`SellEndDate` and offer `EndDate` rules);
- every `ModifiedDate` and `rowguid`;
- id columns that are neither a key nor an FK in this graph;
- all-null and constant columns.

| table | key | time column | rows | removed columns |
|---|---|---|---|---|
| `Production_WorkOrder` | `WorkOrderID` | `StartDate` | 72,591 | `DueDate`, `EndDate`, `ModifiedDate`, `ScrapReasonID`, `ScrappedQty`, `StockedQty` |
| `Production_WorkOrderRouting` | `_routing_key` | `StartDate` | 67,131 | `ActualCost`, `ActualEndDate`, `ActualResourceHrs`, `ActualStartDate`, `ModifiedDate`, `PlannedCost`, `ProductID`, `ScheduledEndDate`, `ScheduledStartDate` |
| `Production_TransactionHistory` | `TransactionID` | `EdgeTime` | 113,443 | `ModifiedDate`, `ReferenceOrderID`, `ReferenceOrderLineID` |
| `Production_Location` | `LocationID` | static (t0) | 14 | `ModifiedDate` |
| `Production_BillOfMaterials` | `BillOfMaterialsID` | static (t0) | 2,679 | `EndDate`, `ModifiedDate`, `StartDate` |
| `Production_Product` | `ProductID` | static (t0) | 504 | `DiscontinuedDate`, `ModifiedDate`, `SellEndDate`, `SellStartDate`, `SizeUnitMeasureCode`, `rowguid` |
| `Production_ProductSubcategory` | `ProductSubcategoryID` | static (t0) | 37 | `ModifiedDate`, `rowguid` |
| `Production_ProductCategory` | `ProductCategoryID` | static (t0) | 4 | `ModifiedDate`, `rowguid` |
| `Production_ProductModel` | `ProductModelID` | static (t0) | 128 | `ModifiedDate`, `rowguid` |
| `Sales_SalesOrderHeader` | `SalesOrderID` | `OrderDate` | 31,465 | `Comment`, `DueDate`, `ModifiedDate`, `ShipDate`, `Status`, `rowguid` |
| `Sales_SalesOrderDetail` | `SalesOrderDetailID` | `OrderDate` | 121,317 | `ModifiedDate`, `SpecialOfferID`, `rowguid` |
| `Sales_Customer` | `CustomerID` | static (t0) | 19,820 | `ModifiedDate`, `Person_NameStyle`, `rowguid` |
| `Sales_Store` | `BusinessEntityID` | static (t0) | 701 | `ModifiedDate`, `rowguid` |
| `Sales_SalesTerritory` | `TerritoryID` | static (t0) | 10 | `CostLastYear`, `CostYTD`, `ModifiedDate`, `rowguid` |
| `Sales_SalesPerson` | `BusinessEntityID` | static (t0) | 17 | `ModifiedDate`, `rowguid` |
| `Sales_SpecialOffer` | `SpecialOfferID` | `StartDate` | 16 | `EndDate`, `ModifiedDate`, `rowguid` |
| `Sales_SpecialOfferProduct` | `_sop_key` | static (t0) | 538 | `ModifiedDate`, `rowguid` |
| `Sales_CreditCard` | `CreditCardID` | static (t0) | 19,118 | `ModifiedDate` |
| `Sales_CurrencyRate` | `CurrencyRateID` | static (t0) | 13,532 | `CurrencyRateDate`, `FromCurrencyCode`, `ModifiedDate` |
| `Person_Address` | `AddressID` | static (t0) | 19,614 | `ModifiedDate`, `rowguid` |
| `Person_StateProvince` | `StateProvinceID` | static (t0) | 181 | `ModifiedDate`, `rowguid` |
| `HumanResources_Employee` | `BusinessEntityID` | static (t0) | 290 | `BirthDate`, `CurrentFlag`, `HireDate`, `LoginID`, `ModifiedDate`, `Person_NameStyle`, `rowguid` |
| `Purchasing_PurchaseOrderHeader` | `PurchaseOrderID` | `OrderDate` | 4,012 | `ModifiedDate`, `ShipDate`, `Status` |
| `Purchasing_PurchaseOrderDetail` | `PurchaseOrderDetailID` | `OrderDate` | 8,845 | `DueDate`, `ModifiedDate`, `ReceivedQty`, `RejectedQty`, `StockedQty` |
| `Purchasing_Vendor` | `BusinessEntityID` | static (t0) | 104 | `ModifiedDate` |
| `Purchasing_ProductVendor` | `_pv_key` | static (t0) | 460 | `LastReceiptDate`, `ModifiedDate` |
| `Purchasing_ShipMethod` | `ShipMethodID` | static (t0) | 5 | `ModifiedDate`, `rowguid` |

## Shuffle floor (deviation from Stage A, for Murali to confirm)

Stage A's `controls.shuffle_graph` requires at least 50% of endpoints to change in every relation. `SalesOrderHeader.ShipMethodID -> ShipMethod` cannot reach that under any permutation: it has 2 ship methods, on 27,659 and 3,806 orders. The global shuffle changes 21.4% of its endpoints and the cohort shuffle 4.0%.
- `aw_data.FLOOR_EXEMPT` exempts this one relation from the floor. It is still shuffled, and its share is reported.
- Every other relation changes at least 56.8% under the cohort shuffle.

## Tests (`tests/aw/test_aw_loader.py`; 33 passed, 2026-12-24)

Run with `PYTHONPATH=src /Users/muralik/Documents/Programs/SHARE/.venv/bin/python -m pytest tests/aw -q -s`. The tests check:
- graph counts;
- unique keys;
- dropped FK rows equal the documented ones;
- the compound FK's name and the derived edge;
- time columns;
- masked and label-bearing columns are absent from every table and from the features, there is no `ScrapReason` edge and no `ModifiedDate`;
- label tables match `docs/labels_report.md` (train/val rows and positives, test row counts);
- the test split is locked;
- sampled nodes and edges are at or before the sampler time, and strictly before the cutoff for R and P (200 seeds, depth 3, fanout 10, train and val);
- every D and A seed sees its own parents' edges;
- the share of seeds with at least one visible hop-1 edge;
- the cohort shuffle keeps visible in-degrees.

Printed results: every seed of every task and split has at least one visible hop-1 edge (share 1.0000), and the share of D and A seeds that see each of their own FK parents is 1.0000:
- D: `Product` via `ProductID`, 39,031 train and 17,471 val seeds;
- A: `Product` and `PurchaseOrderHeader`, 1,677 train and 1,890 val seeds.
