# Admissibility gate (AdventureWorks step 5, validation only)

Stage A G3 protocol (prereg/addendum.md; reports/01-stage-a-rel-trial/gates_depth3.md), unchanged except depth (3, see timing.md), the shuffle-floor exemption (see loader.md), the edge-wise layer (spatial/aw_layers.py, same function as the ported layer) and R's fanout [5, 3, 3] (fanout.md). SHARE seeds 0, 1, 2, fresh process each, full fits (at most 50 epochs, patience 4), depth 3, batch 512; fanout per task: A [10, 10, 10], D [10, 10, 10], R [5, 3, 3], P [10, 10, 10]. LightGBM + neighbour aggregates: seed 0, one fit. SD = sample SD (ddof 1). No test label read and no test metric computed; test rows are counted only.

PASS if (a) real - cohort shuffle (in the metric's good direction) > 2 x the larger seed SD, and (b) |LightGBM+agg - real| > 2 x the real-edge seed SD, and the test split has >= 2,000 rows. Otherwise the task leaves the plan. Labels: criterion (a) failing = seed noise exceeds the gap (inconclusive, not evidence of no signal); (a) met but (b) failing = the flat baseline ties SHARE. Criterion (b) is Stage A's G3 rule; on D it is the criterion that excluded the task.

## Task A (roc_auc, higher is better; fanout [10, 10, 10], edgewise layer)

| Arm | Seed 0 | Seed 1 | Seed 2 | Mean | SD | epochs run | seconds per fit |
|---|---|---|---|---|---|---|---|
| SHARE, real edges | 0.7272 | 0.7246 | 0.7232 | 0.7250 | 0.0020 | 14, 12, 12 | 9, 7, 7 |
| SHARE, cohort shuffle | 0.7034 | 0.6936 | 0.7062 | 0.7011 | 0.0066 | 15, 21, 21 | 9, 13, 13 |
| LightGBM snapshot + neighbour aggregates | 0.7382 | | | 0.7382 | (one fit) | best iteration 16 | 1 |

- (a) real - cohort shuffle = +0.0239 vs threshold 0.0133: met.
- (b) |LightGBM+agg - real| = 0.0132 vs threshold 0.0040: met. LightGBM + aggregates is better than real-edge SHARE.
- Test rows: 5,278 (minimum 2,000): met.
- Peak RSS over the six SHARE fits: 1.52 GB.
- **USABLE.**

## Task D (roc_auc, higher is better; fanout [10, 10, 10], edgewise layer)

| Arm | Seed 0 | Seed 1 | Seed 2 | Mean | SD | epochs run | seconds per fit |
|---|---|---|---|---|---|---|---|
| SHARE, real edges | 0.8067 | 0.8079 | 0.8092 | 0.8079 | 0.0013 | 7, 12, 12 | 72, 123, 123 |
| SHARE, cohort shuffle | 0.8050 | 0.8053 | 0.8053 | 0.8052 | 0.0002 | 11, 9, 13 | 116, 93, 134 |
| LightGBM snapshot + neighbour aggregates | 0.8082 | | | 0.8082 | (one fit) | best iteration 13 | 1 |

- (a) real - cohort shuffle = +0.0028 vs threshold 0.0026: met.
- (b) |LightGBM+agg - real| = 0.0002 vs threshold 0.0026: NOT met. LightGBM + aggregates is better than real-edge SHARE.
- Test rows: 16,089 (minimum 2,000): met.
- Peak RSS over the six SHARE fits: 2.44 GB.
- **gate not passed: criterion (b) fails, flat baseline ties SHARE (0.0002 apart); real-vs-shuffle gap +0.0028 AUC.**

## Task R (roc_auc, higher is better; fanout [5, 3, 3], edgewise layer)

| Arm | Seed 0 | Seed 1 | Seed 2 | Mean | SD | epochs run | seconds per fit |
|---|---|---|---|---|---|---|---|
| SHARE, real edges | 0.6387 | 0.7630 | 0.7167 | 0.7061 | 0.0628 | 8, 13, 8 | 202, 329, 202 |
| SHARE, cohort shuffle | 0.6567 | 0.7138 | 0.6791 | 0.6832 | 0.0288 | 7, 9, 7 | 178, 227, 177 |
| LightGBM snapshot + neighbour aggregates | 0.6804 | | | 0.6804 | (one fit) | best iteration 54 | 2 |

- (a) real - cohort shuffle = +0.0229 vs threshold 0.1257: NOT met.
- (b) |LightGBM+agg - real| = 0.0258 vs threshold 0.1257: NOT met. LightGBM + aggregates is worse than real-edge SHARE.
- Test rows: 15,128 (minimum 2,000): met.
- Peak RSS over the six SHARE fits: 1.91 GB.
- **gate not passed: seed noise exceeds the gap (inconclusive, not evidence of no signal).**

## Task P (nmae, lower is better; fanout [10, 10, 10], edgewise layer)

| Arm | Seed 0 | Seed 1 | Seed 2 | Mean | SD | epochs run | seconds per fit |
|---|---|---|---|---|---|---|---|
| SHARE, real edges | 0.7540 | 0.7365 | 0.8210 | 0.7705 | 0.0446 | 36, 40, 39 | 284, 309, 300 |
| SHARE, cohort shuffle | 0.9149 | 0.7498 | 0.8182 | 0.8277 | 0.0830 | 19, 36, 42 | 139, 262, 305 |
| LightGBM snapshot + neighbour aggregates | 0.7200 | | | 0.7200 | (one fit) | best iteration 172 | 2 |

- (a) real - cohort shuffle = +0.0571 vs threshold 0.1660: NOT met.
- (b) |LightGBM+agg - real| = 0.0506 vs threshold 0.0892: NOT met. LightGBM + aggregates is better than real-edge SHARE.
- Test rows: 2,128 (minimum 2,000): met.
- Peak RSS over the six SHARE fits: 11.90 GB.
- **gate not passed: seed noise exceeds the gap (inconclusive, not evidence of no signal).**

## Cohort sizes per shuffled relation (cohort shuffle, run seed 0)

A cohort is the set of edge rows of one relation with the same edge timestamp; parents are permuted only within a cohort. Relations whose child table is static have one cohort.

| relation | edges | cohorts | min | median | max cohort size | % endpoints changed | floor exempt | cohort degrees identical |
|---|---|---|---|---|---|---|---|---|
| Person_Address.StateProvinceID -> Person_StateProvince | 19,614 | 1 | 19,614 | 19,614 | 19,614 | 89.6 |  | True |
| Person_StateProvince.TerritoryID -> Sales_SalesTerritory | 181 | 1 | 181 | 181 | 181 | 71.3 |  | True |
| Production_BillOfMaterials.ComponentID -> Production_Product | 2,679 | 1 | 2,679 | 2,679 | 2,679 | 97.8 |  | True |
| Production_BillOfMaterials.ProductAssemblyID -> Production_Product | 2,576 | 1 | 2,576 | 2,576 | 2,576 | 99.5 |  | True |
| Production_Product.ProductModelID -> Production_ProductModel | 295 | 1 | 295 | 295 | 295 | 97.6 |  | True |
| Production_Product.ProductSubcategoryID -> Production_ProductSubcategory | 295 | 1 | 295 | 295 | 295 | 91.9 |  | True |
| Production_ProductSubcategory.ProductCategoryID -> Production_ProductCategory | 37 | 1 | 37 | 37 | 37 | 78.4 |  | True |
| Production_TransactionHistory.ProductID -> Production_Product | 113,443 | 365 | 26 | 266 | 3,944 | 98.8 |  | True |
| Production_WorkOrder.ProductID -> Production_Product | 72,591 | 1,093 | 27 | 55 | 246 | 98.5 |  | True |
| Production_WorkOrderRouting.LocationID -> Production_Location | 67,131 | 1,093 | 16 | 50 | 235 | 68.4 |  | True |
| Production_WorkOrderRouting.WorkOrderID -> Production_WorkOrder | 67,131 | 1,093 | 16 | 50 | 235 | 96.6 |  | True |
| Purchasing_ProductVendor.BusinessEntityID -> Purchasing_Vendor | 460 | 1 | 460 | 460 | 460 | 97.4 |  | True |
| Purchasing_ProductVendor.ProductID -> Production_Product | 460 | 1 | 460 | 460 | 460 | 99.3 |  | True |
| Purchasing_PurchaseOrderDetail.ProductID -> Production_Product | 8,845 | 300 | 2 | 32 | 71 | 96.2 |  | True |
| Purchasing_PurchaseOrderDetail.PurchaseOrderID -> Purchasing_PurchaseOrderHeader | 8,845 | 300 | 2 | 32 | 71 | 88.2 |  | True |
| Purchasing_PurchaseOrderHeader.EmployeeID -> HumanResources_Employee | 4,012 | 300 | 1 | 16 | 20 | 89.5 |  | True |
| Purchasing_PurchaseOrderHeader.ShipMethodID -> Purchasing_ShipMethod | 4,012 | 300 | 1 | 16 | 20 | 66.7 |  | True |
| Purchasing_PurchaseOrderHeader.VendorID -> Purchasing_Vendor | 4,012 | 300 | 1 | 16 | 20 | 93.0 |  | True |
| Sales_Customer.StoreID -> Sales_Store | 1,336 | 1 | 1,336 | 1,336 | 1,336 | 100.0 |  | True |
| Sales_Customer.TerritoryID -> Sales_SalesTerritory | 19,820 | 1 | 19,820 | 19,820 | 19,820 | 84.2 |  | True |
| Sales_SalesOrderDetail.ProductID -> Production_Product | 121,317 | 1,124 | 1 | 10 | 3,876 | 96.9 |  | True |
| Sales_SalesOrderDetail.SalesOrderID -> Sales_SalesOrderHeader | 121,317 | 1,124 | 1 | 10 | 3,876 | 97.8 |  | True |
| Sales_SalesOrderDetail.SpecialOfferProductKey -> Sales_SpecialOfferProduct | 121,317 | 1,124 | 1 | 10 | 3,876 | 97.0 |  | True |
| Sales_SalesOrderHeader.BillToAddressID -> Person_Address | 31,465 | 1,124 | 1 | 10 | 271 | 96.5 |  | True |
| Sales_SalesOrderHeader.CreditCardID -> Sales_CreditCard | 30,334 | 1,124 | 1 | 10 | 267 | 96.2 |  | True |
| Sales_SalesOrderHeader.CurrencyRateID -> Sales_CurrencyRate | 13,976 | 1,076 | 1 | 5 | 106 | 56.8 |  | True |
| Sales_SalesOrderHeader.CustomerID -> Sales_Customer | 31,465 | 1,124 | 1 | 10 | 271 | 96.5 |  | True |
| Sales_SalesOrderHeader.SalesPersonID -> Sales_SalesPerson | 3,806 | 40 | 2 | 90 | 186 | 89.6 |  | True |
| Sales_SalesOrderHeader.ShipMethodID -> Purchasing_ShipMethod | 31,465 | 1,124 | 1 | 10 | 271 | 4.0 | yes | True |
| Sales_SalesOrderHeader.ShipToAddressID -> Person_Address | 31,465 | 1,124 | 1 | 10 | 271 | 96.5 |  | True |
| Sales_SalesOrderHeader.TerritoryID -> Sales_SalesTerritory | 31,465 | 1,124 | 1 | 10 | 271 | 80.7 |  | True |
| Sales_SalesPerson.BusinessEntityID -> HumanResources_Employee | 17 | 1 | 17 | 17 | 17 | 100.0 |  | True |
| Sales_SalesPerson.TerritoryID -> Sales_SalesTerritory | 14 | 1 | 14 | 14 | 14 | 92.9 |  | True |
| Sales_SpecialOfferProduct.ProductID -> Production_Product | 538 | 1 | 538 | 538 | 538 | 99.8 |  | True |
| Sales_SpecialOfferProduct.SpecialOfferID -> Sales_SpecialOffer | 538 | 1 | 538 | 538 | 538 | 64.3 |  | True |
| Sales_Store.SalesPersonID -> Sales_SalesPerson | 701 | 1 | 701 | 701 | 701 | 92.0 |  | True |

## Summary

| task | metric | (a) gap vs 2 x larger SD | (b) gap vs 2 x real SD | test rows | verdict |
|---|---|---|---|---|---|
| A | roc_auc | +0.0239 vs 0.0133 | 0.0132 vs 0.0040 | 5,278 | usable |
| D | roc_auc | +0.0028 vs 0.0026 | 0.0002 vs 0.0026 | 16,089 | gate not passed: criterion (b) fails, flat baseline ties SHARE (0.0002 apart); real-vs-shuffle gap +0.0028 AUC |
| R | roc_auc | +0.0229 vs 0.1257 | 0.0258 vs 0.1257 | 15,128 | gate not passed: seed noise exceeds the gap (inconclusive, not evidence of no signal) |
| P | nmae | +0.0571 vs 0.1660 | 0.0506 vs 0.0892 | 2,128 | gate not passed: seed noise exceeds the gap (inconclusive, not evidence of no signal) |

## Per-seed real minus cohort shuffle (descriptive, not used for any verdict)

Same seed paired, in the metric's good direction (positive = real edges better; for NMAE, shuffle - real).

| task | metric | seed 0 | seed 1 | seed 2 | mean |
|---|---|---|---|---|---|
| A | roc_auc | +0.0237 | +0.0311 | +0.0170 | +0.0239 |
| D | roc_auc | +0.0017 | +0.0026 | +0.0039 | +0.0028 |
| R | roc_auc | -0.0180 | +0.0493 | +0.0375 | +0.0229 |
| P | nmae | +0.1609 | +0.0133 | -0.0028 | +0.0571 |

## Appendix: earlier D and A gate fits with the ported layer (superseded, not used)

Fitted before the edge-wise layer (fanout [10, 10, 10], same protocol). Kept for the record; the gate verdicts above use only the edge-wise fits.

| task | arm | seed 0 | seed 1 | seed 2 | mean | SD | epochs run |
|---|---|---|---|---|---|---|---|
| D | real | 0.8078 | 0.8070 | 0.8081 | 0.8076 | 0.0006 | 17, 21, 9 |
| D | shuffled_cohort | 0.8051 | 0.8075 | 0.8061 | 0.8062 | 0.0012 | 11, 7, 9 |
| A | real | 0.7272 | 0.7246 | 0.7232 | 0.7250 | 0.0020 | 14, 12, 12 |
| A | shuffled_cohort | 0.7034 | 0.6936 | 0.7062 | 0.7011 | 0.0066 | 15, 21, 21 |
