# Olist audit, task O2 (low review score)

Read-only audit, 2026-12-26. Script: `/tmp/olist_audit2/audit_o2.py` (pandas, CPU). No model was fitted. Label: 1 if the order's review score is <= 2, else 0. Prediction time: `order_purchase_timestamp`. Split cuts from [audit.md](audit.md).

**Test is closed.** Orders purchased on or after 2018-07-01 (12,824) were removed first. The reviews file was then read record by record: `order_id` was checked, and a test record was discarded before its `review_score` was accessed (12,775 review rows discarded). The script asserts that every row carrying a score was purchased before 2018-07-01 (latest: 2018-06-30 23:59:49). No figure below uses a test order.

`review_id` and the comment columns were not used.

## 1. Reviews per order

| Split | Orders | Orders with a review | Share | Review rows | Orders with more than one review |
|---|---|---|---|---|---|
| train | 66,638 | 66,059 | 99.13% | 66,560 | 497 |
| val | 19,979 | 19,863 | 99.42% | 19,889 | 26 |

All order statuses are included. Multi-review orders, counts:

| Split | Multi-review orders | Label 1, latest | Label 1, earliest | Label 1, minimum | Latest != earliest | Latest != minimum | Earliest != minimum | Any difference |
|---|---|---|---|---|---|---|---|---|
| train | 497 | 94 | 75 | 129 | 89 | 35 | 54 | 89 |
| val | 26 | 4 | 4 | 7 | 6 | 3 | 3 | 6 |

Ties on `review_creation_date` are broken by `review_answer_timestamp`:

| Rule | Split | Orders tied on creation date | Tied with differing labels | Still ambiguous after the tie-break |
|---|---|---|---|---|
| latest | train | 130 | 7 | 0 |
| latest | val | 13 | 2 | 0 |
| earliest | train | 130 | 7 | 0 |
| earliest | val | 13 | 2 | 0 |

## 2. Label rate per rule

| Rule | Split | Labelled orders | Positives | Label rate | >= 150 positives |
|---|---|---|---|---|---|
| latest | train | 66,059 | 10,707 | 16.208% | yes |
| latest | val | 19,863 | 2,370 | 11.932% | yes |
| earliest | train | 66,059 | 10,688 | 16.179% | yes |
| earliest | val | 19,863 | 2,370 | 11.932% | yes |
| minimum | train | 66,059 | 10,742 | 16.261% | yes |
| minimum | val | 19,863 | 2,373 | 11.947% | yes |

## 3. Review timing

Unit: review rows. Lag = `review_creation_date` minus purchase time; shares are cumulative. 99.90% of creation dates are stamped 00:00:00, so they carry day precision only.

| Split | Reviews | Within 7 days | Within 30 days | Within 90 days | Median lag, days | Created before purchase | Created on or after the split end | Answered on or after the split end |
|---|---|---|---|---|---|---|---|---|
| train | 66,560 | 17.47% | 95.45% | 99.99% | 12.3 | 2 | 3,420 (5.14%) | 4,156 (6.24%) |
| val | 19,889 | 31.36% | 97.95% | 100.00% | 9.2 | 6 | 1,848 (9.29%) | 2,503 (12.58%) |

Split ends: train 2018-04-01 00:00, validation 2018-07-01 00:00. Reviews created after the end have labels not known at the cut. "Answered" is added because the survey is sent at creation and filled in later. These rows stay in the counts above.

## 4. Leak scan, columns visible at purchase

Latest-review rule, train only (66,059 labelled orders). Unit: the table's own rows joined to the order label. Numeric and datetime columns are used directly on non-null rows. Categoricals use the target mean from the other 4 folds (folds by order, seed 0; unseen level = fold-train mean), with AUC averaged over the 5 folds; a null is its own level. The in-sample AUC is shown for reference only and is inflated for columns with many levels. Flags use the AUC column.

| Table | Column | Type | Rows | Non-null | AUC | In-sample | Flag |
|---|---|---|---|---|---|---|---|
| orders | `order_id` | categorical (66,059 levels) | 66,059 | 100.00% | 0.5000 | 1.0000 |  |
| orders | `customer_id` | categorical (66,059 levels) | 66,059 | 100.00% | 0.5000 | 1.0000 |  |
| orders | `order_purchase_timestamp` | datetime | 66,059 | 100.00% | 0.5570 |  |  |
| orders | `order_estimated_delivery_date` | datetime | 66,059 | 100.00% | 0.5596 |  |  |
| order_items | `order_id` | categorical (65,430 levels) | 74,624 | 100.00% | 0.5000 | 1.0000 |  |
| order_items | `order_item_id` | numeric | 74,624 | 100.00% | 0.5602 |  |  |
| order_items | `product_id` | categorical (22,837 levels) | 74,624 | 100.00% | 0.5570 | 0.8962 |  |
| order_items | `seller_id` | categorical (2,180 levels) | 74,624 | 100.00% | 0.5910 | 0.6835 |  |
| order_items | `price` | numeric | 74,624 | 100.00% | 0.5020 |  |  |
| order_items | `freight_value` | numeric | 74,624 | 100.00% | 0.5366 |  |  |
| order_payments | `order_id` | categorical (66,058 levels) | 69,298 | 100.00% | 0.5000 | 1.0000 |  |
| order_payments | `payment_sequential` | numeric | 69,298 | 100.00% | 0.5031 |  |  |
| order_payments | `payment_type` | categorical (4 levels) | 69,298 | 100.00% | 0.5050 | 0.5051 |  |
| order_payments | `payment_installments` | numeric | 69,298 | 100.00% | 0.5191 |  |  |
| order_payments | `payment_value` | numeric | 69,298 | 100.00% | 0.5431 |  |  |
| customers | `customer_id` | categorical (66,059 levels) | 66,059 | 100.00% | 0.5000 | 1.0000 |  |
| customers | `customer_unique_id` | categorical (63,931 levels) | 66,059 | 100.00% | 0.5238 | 0.9999 |  |
| customers | `customer_zip_code_prefix` | categorical (13,714 levels) | 66,059 | 100.00% | 0.5367 | 0.8291 |  |
| customers | `customer_city` | categorical (3,735 levels) | 66,059 | 100.00% | 0.5557 | 0.6630 |  |
| customers | `customer_state` | categorical (27 levels) | 66,059 | 100.00% | 0.5631 | 0.5663 |  |
| sellers | `seller_id` | categorical (2,180 levels) | 74,624 | 100.00% | 0.5910 | 0.6835 |  |
| sellers | `seller_zip_code_prefix` | categorical (1,689 levels) | 74,624 | 100.00% | 0.5879 | 0.6668 |  |
| sellers | `seller_city` | categorical (490 levels) | 74,624 | 100.00% | 0.5604 | 0.5932 |  |
| sellers | `seller_state` | categorical (23 levels) | 74,624 | 100.00% | 0.5196 | 0.5217 |  |
| products | `product_id` | categorical (22,837 levels) | 74,624 | 100.00% | 0.5570 | 0.8962 |  |
| products | `product_category_name` | categorical (73 levels) | 74,624 | 98.16% | 0.5488 | 0.5583 |  |
| products | `product_name_lenght` | numeric | 74,624 | 98.16% | 0.5006 |  |  |
| products | `product_description_lenght` | numeric | 74,624 | 98.16% | 0.4876 |  |  |
| products | `product_photos_qty` | numeric | 74,624 | 98.16% | 0.4758 |  |  |
| products | `product_weight_g` | numeric | 74,624 | 99.98% | 0.5078 |  |  |
| products | `product_length_cm` | numeric | 74,624 | 99.98% | 0.5047 |  |  |
| products | `product_height_cm` | numeric | 74,624 | 99.98% | 0.5093 |  |  |
| products | `product_width_cm` | numeric | 74,624 | 99.98% | 0.4993 |  |  |
| products | `product_category_name_english` | categorical (72 levels) | 74,624 | 98.16% | 0.5488 | 0.5583 |  |

Excluded as known only after purchase: `order_status` (final status), `order_approved_at`, `order_delivered_carrier_date`, `order_delivered_customer_date`, `shipping_limit_date` (listed as post-purchase in audit.md), and all review columns.

Included with a caveat: payment columns have no timestamp, so the data cannot show they are known at purchase. `order_estimated_delivery_date` is shown at purchase per the dataset description, which the file cannot verify.

## 5. Late delivery against O2 (NOT USABLE, information only)

The late flag is known only after delivery and is not a permitted feature. Train only, latest-review rule, delivered orders with a delivery date and a review.

| Late | Orders | O2 positives | O2 rate |
|---|---|---|---|
| yes | 5,760 | 3,401 | 59.05% |
| no | 58,070 | 5,550 | 9.56% |

Single-column AUC of the late flag: **0.6685**. Late orders hold 38.00% of the O2 positives in this population.

## 6. Strict visibility of earlier reviews

Counts distinct other orders that share the node and whose earliest review precedes this order's purchase time. The first block is the definition asked for. Because creation dates carry day precision only, it counts reviews created on the purchase day itself; the second block excludes them. The third uses the answer time, when the score actually exists. Orders without items count as zero.

| Definition | Shared node | Split | Orders | Orders with >= 1 | Share | Median count | Share, reviewed orders only | Median, reviewed orders only |
|---|---|---|---|---|---|---|---|---|
| Created before purchase | seller | train | 66,638 | 61,845 | 92.81% | 43 | 92.84% | 43 |
| Created before purchase | seller | val | 19,979 | 19,055 | 95.38% | 77 | 95.36% | 77 |
| Created before purchase | product | train | 66,638 | 40,298 | 60.47% | 1 | 60.49% | 1 |
| Created before purchase | product | val | 19,979 | 13,665 | 68.40% | 3 | 68.42% | 3 |
| Created before purchase | seller or product | train | 66,638 | 62,143 | 93.25% | 44 | 93.28% | 44 |
| Created before purchase | seller or product | val | 19,979 | 19,175 | 95.98% | 80 | 95.96% | 80 |
| Created on an earlier calendar day | seller | train | 66,638 | 61,687 | 92.57% | 43 | 92.60% | 43 |
| Created on an earlier calendar day | seller | val | 19,979 | 19,001 | 95.10% | 76 | 95.09% | 76 |
| Created on an earlier calendar day | product | train | 66,638 | 39,990 | 60.01% | 1 | 60.03% | 1 |
| Created on an earlier calendar day | product | val | 19,979 | 13,583 | 67.99% | 3 | 68.01% | 3 |
| Created on an earlier calendar day | seller or product | train | 66,638 | 61,995 | 93.03% | 43 | 93.06% | 43 |
| Created on an earlier calendar day | seller or product | val | 19,979 | 19,125 | 95.73% | 79 | 95.72% | 79 |
| Answered before purchase | seller | train | 66,638 | 61,519 | 92.32% | 42 | 92.35% | 42 |
| Answered before purchase | seller | val | 19,979 | 18,938 | 94.79% | 75 | 94.78% | 75 |
| Answered before purchase | product | train | 66,638 | 39,569 | 59.38% | 1 | 59.39% | 1 |
| Answered before purchase | product | val | 19,979 | 13,473 | 67.44% | 2 | 67.46% | 2 |
| Answered before purchase | seller or product | train | 66,638 | 61,835 | 92.79% | 42 | 92.82% | 42 |
| Answered before purchase | seller or product | val | 19,979 | 19,079 | 95.50% | 78 | 95.49% | 78 |

## 7. Facts for the addendum

- **train:** 66,638 orders, 66,059 with a review, 497 with more than one.
- **val:** 19,979 orders, 19,863 with a review, 26 with more than one.
- **Label rate, latest:** train 10,707 positives, 16.208%; val 2,370 positives, 11.932%.
- **Label rate, earliest:** train 10,688 positives, 16.179%; val 2,370 positives, 11.932%.
- **Label rate, minimum:** train 10,742 positives, 16.261%; val 2,373 positives, 11.947%.
- **Multi-review orders whose label depends on the rule:** train 89; val 6.
- **Reviews created / answered on or after the split end:** train 5.14% / 6.24%; val 9.29% / 12.58%.
- **Leak flags:** none. Furthest from 0.5: `sellers.seller_id` 0.5910; `order_items.seller_id` 0.5910; `sellers.seller_zip_code_prefix` 0.5879; `customers.customer_state` 0.5631.
- **Late flag against O2 (not usable):** AUC 0.6685.
- **Visibility, created before purchase (share with >= 1, median):** seller, train 92.81%, 43; seller, val 95.38%, 77; product, train 60.47%, 1; product, val 68.40%, 3; seller or product, train 93.25%, 44; seller or product, val 95.98%, 80.
- **Visibility, answered before purchase (share with >= 1, median):** seller, train 92.32%, 42; seller, val 94.79%, 75; product, train 59.38%, 1; product, val 67.44%, 2; seller or product, train 92.79%, 42; seller or product, val 95.50%, 78.
