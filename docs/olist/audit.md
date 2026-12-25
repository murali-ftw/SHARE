# Olist data audit

Read-only audit, 2026-12-26. Source: `data/olist/raw/` (9 CSVs). Script: `/tmp/olist_audit/audit.py` (pandas, CPU). No model was fitted.

**Closed columns.** From the reviews file only `order_id`, `review_creation_date` and `review_answer_timestamp` were parsed. `review_id`, `review_score` and the comment columns were not read, so nothing is reported for them.

**Test positives withheld.** The brief says "no test-split numbers" and also asks for test positives in item 6. The stricter rule was followed: the script never computes the late label on test orders. Test appears only as row counts.

## 1. Tables

| Table | Rows | Columns | Primary key | Duplicate keys |
|---|---|---|---|---|
| orders | 99,441 | 8 | `order_id` | 0 |
| customers | 99,441 | 5 | `customer_id` | 0 |
| order_items | 112,650 | 7 | `order_id` + `order_item_id` | 0 |
| order_payments | 103,886 | 5 | `order_id` + `payment_sequential` | 0 |
| order_reviews | 99,224 | 7 (3 read) | not determined (`review_id` closed) | n/a |
| products | 32,951 | 9 | `product_id` | 0 |
| sellers | 3,095 | 4 | `seller_id` | 0 |
| geolocation | 1,000,163 | 5 | none | no key; 261,831 exact duplicate rows |
| category_translation | 71 | 2 | `product_category_name` | 0 |

| Repeat check | Value |
|---|---|
| order_items: rows repeating an `order_id` | 13,984 |
| order_items: orders with more than one item | 9,803 |
| order_payments: orders with more than one payment row | 2,961 |
| order_reviews: distinct orders | 98,673 |
| order_reviews: orders with more than one review | 547 |
| order_reviews: rows repeating an `order_id` | 551 |
| customers: distinct `customer_unique_id` | 96,096 |
| customers: `customer_unique_id` with more than one `customer_id` | 2,997 |
| geolocation: distinct zip prefixes | 19,015 |

Null rate per column (columns with zero nulls are grouped):

| Table | Column(s) | Nulls | Rate |
|---|---|---|---|
| orders | `order_approved_at` | 160 | 0.1609% |
| orders | `order_delivered_carrier_date` | 1,783 | 1.7930% |
| orders | `order_delivered_customer_date` | 2,965 | 2.9817% |
| orders | `order_id`, `customer_id`, `order_status`, `order_purchase_timestamp`, `order_estimated_delivery_date` | 0 | 0% |
| customers | `customer_id`, `customer_unique_id`, `customer_zip_code_prefix`, `customer_city`, `customer_state` | 0 | 0% |
| order_items | `order_id`, `order_item_id`, `product_id`, `seller_id`, `shipping_limit_date`, `price`, `freight_value` | 0 | 0% |
| order_payments | `order_id`, `payment_sequential`, `payment_type`, `payment_installments`, `payment_value` | 0 | 0% |
| order_reviews | `order_id`, `review_creation_date`, `review_answer_timestamp` | 0 | 0% |
| products | `product_category_name` | 610 | 1.8512% |
| products | `product_name_lenght` | 610 | 1.8512% |
| products | `product_description_lenght` | 610 | 1.8512% |
| products | `product_photos_qty` | 610 | 1.8512% |
| products | `product_weight_g` | 2 | 0.0061% |
| products | `product_length_cm` | 2 | 0.0061% |
| products | `product_height_cm` | 2 | 0.0061% |
| products | `product_width_cm` | 2 | 0.0061% |
| products | `product_id` | 0 | 0% |
| sellers | `seller_id`, `seller_zip_code_prefix`, `seller_city`, `seller_state` | 0 | 0% |
| geolocation | `geolocation_zip_code_prefix`, `geolocation_lat`, `geolocation_lng`, `geolocation_city`, `geolocation_state` | 0 | 0% |
| category_translation | `product_category_name`, `product_category_name_english` | 0 | 0% |

## 2. Foreign keys

| Child column | Parent column | Child rows | Matched | Match rate | Orphans (non-null, no parent) | Null FK | Parents with no child |
|---|---|---|---|---|---|---|---|
| `order_items.order_id` | `orders.order_id` | 112,650 | 112,650 | 100.0000% | 0 | 0 | 775 |
| `order_items.product_id` | `products.product_id` | 112,650 | 112,650 | 100.0000% | 0 | 0 | 0 |
| `order_items.seller_id` | `sellers.seller_id` | 112,650 | 112,650 | 100.0000% | 0 | 0 | 0 |
| `order_payments.order_id` | `orders.order_id` | 103,886 | 103,886 | 100.0000% | 0 | 0 | 1 |
| `order_reviews.order_id` | `orders.order_id` | 99,224 | 99,224 | 100.0000% | 0 | 0 | 768 |
| `orders.customer_id` | `customers.customer_id` | 99,441 | 99,441 | 100.0000% | 0 | 0 | 0 |
| `products.product_category_name` | `category_translation.product_category_name` | 32,951 | 32,328 | 98.1093% | 13 | 610 | 0 |
| `customers.customer_zip_code_prefix` | `geolocation.geolocation_zip_code_prefix *` | 99,441 | 99,163 | 99.7204% | 278 | 0 | 4,178 |
| `sellers.seller_zip_code_prefix` | `geolocation.geolocation_zip_code_prefix *` | 3,095 | 3,088 | 99.7738% | 7 | 0 | 16,776 |

\* Zip prefix is not unique in geolocation, so this is a value match against the distinct prefixes, not a strict key.

**Relation count: 9 FK column pairs, 18 directed relation types with reverse edges.**

| Subset | FK pairs | Directed types |
|---|---|---|
| All | 9 | 18 |
| Without geolocation (strict keys only) | 7 | 14 |
| Without geolocation and category translation (core) | 6 | 12 |

`customers.customer_unique_id` has no parent table and is not counted. Promoting it to a node would add 1 pair (2 directed types).

## 3. Degrees

Zero-degree nodes are included. Ratio = max / median; "undef." where the median is 0. p90 and p99 use linear interpolation.

| Relation, direction | Edges | Min | Median | p90 | p99 | Max | Head:tail | Zero-degree nodes |
|---|---|---|---|---|---|---|---|---|
| order_items -> orders | 112,650 | 1 | 1 | 1 | 1 | 1 | 1.0 | 0 |
| orders -> order_items | 112,650 | 0 | 1 | 1 | 3 | 21 | 21.0 | 775 |
| order_items -> products | 112,650 | 1 | 1 | 1 | 1 | 1 | 1.0 | 0 |
| products -> order_items | 112,650 | 1 | 1 | 6 | 33 | 527 | 527.0 | 0 |
| order_items -> sellers | 112,650 | 1 | 1 | 1 | 1 | 1 | 1.0 | 0 |
| sellers -> order_items | 112,650 | 1 | 8 | 80 | 431.2 | 2,033 | 254.1 | 0 |
| order_payments -> orders | 103,886 | 1 | 1 | 1 | 1 | 1 | 1.0 | 0 |
| orders -> order_payments | 103,886 | 0 | 1 | 1 | 2 | 29 | 29.0 | 1 |
| order_reviews -> orders | 99,224 | 1 | 1 | 1 | 1 | 1 | 1.0 | 0 |
| orders -> order_reviews | 99,224 | 0 | 1 | 1 | 1 | 3 | 3.0 | 768 |
| orders -> customers | 99,441 | 1 | 1 | 1 | 1 | 1 | 1.0 | 0 |
| customers -> orders | 99,441 | 1 | 1 | 1 | 1 | 1 | 1.0 | 0 |
| products -> category_translation | 32,328 | 0 | 1 | 1 | 1 | 1 | 1.0 | 623 |
| category_translation -> products | 32,328 | 1 | 95 | 1,411 | 2,915.6 | 3,029 | 31.9 | 0 |
| customers -> geolocation | 99,163 | 0 | 1 | 1 | 1 | 1 | 1.0 | 278 |
| geolocation -> customers | 99,163 | 0 | 3 | 13 | 38 | 142 | 47.3 | 4,178 |
| sellers -> geolocation | 3,088 | 0 | 1 | 1 | 1 | 1 | 1.0 | 7 |
| geolocation -> sellers | 3,088 | 0 | 0 | 1 | 2 | 49 | undef. | 16,776 |
| customer_unique_id -> orders (not an FK) | 99,441 | 1 | 1 | 1 | 2 | 17 | 17.0 | 0 |

Relations with fewer than 100 edges: 0. Smallest: 3,088 edges (sellers to geolocation).

## 4. Time and split

`order_purchase_timestamp`: min 2016-09-04 21:15:19, max 2018-10-17 17:30:18.

| Month | Orders | Cumulative share |
|---|---|---|
| 2016-09 | 4 | 0.00% |
| 2016-10 | 324 | 0.33% |
| 2016-11 | 0 | 0.33% |
| 2016-12 | 1 | 0.33% |
| 2017-01 | 800 | 1.14% |
| 2017-02 | 1,780 | 2.93% |
| 2017-03 | 2,682 | 5.62% |
| 2017-04 | 2,404 | 8.04% |
| 2017-05 | 3,700 | 11.76% |
| 2017-06 | 3,245 | 15.02% |
| 2017-07 | 4,026 | 19.07% |
| 2017-08 | 4,331 | 23.43% |
| 2017-09 | 4,285 | 27.74% |
| 2017-10 | 4,631 | 32.39% |
| 2017-11 | 7,544 | 39.98% |
| 2017-12 | 5,673 | 45.69% |
| 2018-01 | 7,269 | 53.00% |
| 2018-02 | 6,728 | 59.76% |
| 2018-03 | 7,211 | 67.01% |
| 2018-04 | 6,939 | 73.99% |
| 2018-05 | 6,873 | 80.90% |
| 2018-06 | 6,167 | 87.10% |
| 2018-07 | 6,292 | 93.43% |
| 2018-08 | 6,512 | 99.98% |
| 2018-09 | 16 | 100.00% |
| 2018-10 | 4 | 100.00% |

| Status | Orders | Share |
|---|---|---|
| delivered | 96,478 | 97.020% |
| shipped | 1,107 | 1.113% |
| canceled | 625 | 0.629% |
| unavailable | 609 | 0.612% |
| invoiced | 314 | 0.316% |
| processing | 301 | 0.303% |
| created | 5 | 0.005% |
| approved | 2 | 0.002% |

Canceled: 625. Unavailable: 609. Together: 1,234 (1.241%).

**Proposed split.** Rule fixed on order counts only, before any label was computed: calendar-month boundaries closest to 70% and 85% of all orders.

| Split | Purchase date | First / last order | Orders | Share | Delivered with a delivery date |
|---|---|---|---|---|---|
| train | < 2018-04-01 | 2016-09-04 21:15:19 / 2018-03-31 23:54:10 | 66,638 | 67.01% | 64,320 |
| val | 2018-04-01 to 2018-06-30 | 2018-04-01 00:11:32 / 2018-06-30 23:59:49 | 19,979 | 20.09% | 19,643 |
| test | >= 2018-07-01 | 2018-07-01 00:25:07 / 2018-10-17 17:30:18 | 12,824 | 12.90% | 12,507 |

Delivered orders whose delivery falls on or after the end of their own split (outcome not yet known at the cut): train 3,852; val 1,701. They are not removed from the counts here.

Orders from 2018-09-01 on: 20; delivered with a delivery date: 0.

## 5. Temporal visibility

| Table | Column that dates the row | Note |
|---|---|---|
| orders | `order_purchase_timestamp` | the row; later columns fill in afterwards |
| order_items | none of its own | parent order purchase time is the proxy; `shipping_limit_date` is a deadline, not a creation time |
| order_payments | none | no timestamp; parent `order_approved_at` is the closest proxy |
| order_reviews | `review_creation_date` (survey sent), `review_answer_timestamp` (answered) | both on the review row |
| customers | none | earliest linked order is the proxy |
| products | none | static snapshot; earliest linked order is the proxy |
| sellers | none | static snapshot; earliest linked order is the proxy |
| geolocation | none | static |
| category_translation | none | static |

Timestamps relative to purchase, training-split orders only:

| Table | Column | Non-null rows | After purchase | Equal | Before | Median lag, days |
|---|---|---|---|---|---|---|
| orders | `order_approved_at` | 66,552 | 98.053% | 1.947% | 0.000% | 0.01 |
| orders | `order_delivered_carrier_date` | 65,198 | 100.000% | 0.000% | 0.000% | 2.50 |
| orders | `order_delivered_customer_date` | 64,326 | 100.000% | 0.000% | 0.000% | 11.64 |
| orders | `order_estimated_delivery_date` | 66,638 | 100.000% | 0.000% | 0.000% | 23.94 |
| order_items | `shipping_limit_date` | 75,331 | 100.000% | 0.000% | 0.000% | 6.01 |
| order_reviews | `review_creation_date` | 66,560 | 99.997% | 0.000% | 0.003% | 12.29 |
| order_reviews | `review_answer_timestamp` | 66,560 | 99.997% | 0.000% | 0.003% | 14.85 |

Known only after `order_purchase_timestamp`:

- orders: `order_approved_at`, `order_delivered_carrier_date`, `order_delivered_customer_date`, and `order_status` (the file holds the final status, with no history).
- order_items: `shipping_limit_date` (value lies after purchase; the file does not say when it was set).
- order_reviews: `review_creation_date`, `review_answer_timestamp`, and by extension every other column of the row.
- order_payments: no timestamp, so the data cannot show whether `payment_type`, `payment_installments`, `payment_value` and `payment_sequential` are known at purchase or only at approval.
- `order_estimated_delivery_date` has a future value but, per the dataset description, is shown to the customer at purchase. The file cannot verify this.

## 6. Leak scan, late delivery

Population: `order_status` = delivered with a non-null delivery date. Late = delivered timestamp > estimated date. Every estimate is stamped 00:00:00, so delivery during the estimated day itself counts as late.

| Split | Labelled orders | Late (positives) | Rate | >= 150 positives |
|---|---|---|---|---|
| train | 64,320 | 5,890 | 9.157% | yes |
| val | 19,643 | 1,000 | 5.091% | yes |
| test | 12,507 | withheld | withheld | not checked |

Single-column ROC-AUC, training split only. Rows are the table's own rows joined to the order label (item rows for sellers and products). Numeric and datetime columns are used directly on non-null rows. "AUC" for categoricals is the in-sample train target mean, as asked; "5-fold" is the same target mean computed out of fold within train (folds by order, seed 0), added because in-sample target means are inflated for columns with many levels. Flags use the in-sample AUC.

| Table | Column | Type | Rows | Non-null | AUC | 5-fold | Flag |
|---|---|---|---|---|---|---|---|
| orders | `order_id` | categorical (64,320 levels) | 64,320 | 100.00% | 1.0000 | 0.4940 | FLAG |
| orders | `customer_id` | categorical (64,320 levels) | 64,320 | 100.00% | 1.0000 | 0.4940 | FLAG |
| orders | `order_status` | categorical (1 levels) | 64,320 | 100.00% | 0.5000 | 0.4940 |  |
| orders | `order_purchase_timestamp` | datetime | 64,320 | 100.00% | 0.6669 |  |  |
| orders | `order_approved_at` | datetime | 64,320 | 99.98% | 0.6671 |  |  |
| orders | `order_delivered_carrier_date` | datetime | 64,320 | 100.00% | 0.6748 |  |  |
| orders | `order_delivered_customer_date` | datetime | 64,320 | 100.00% | 0.7259 |  |  |
| orders | `order_estimated_delivery_date` | datetime | 64,320 | 100.00% | 0.6674 |  |  |
| order_items | `order_id` | categorical (64,320 levels) | 73,443 | 100.00% | 1.0000 | 0.4934 | FLAG |
| order_items | `order_item_id` | numeric | 73,443 | 100.00% | 0.4892 |  |  |
| order_items | `product_id` | categorical (22,357 levels) | 73,443 | 100.00% | 0.9195 | 0.5635 |  |
| order_items | `seller_id` | categorical (2,078 levels) | 73,443 | 100.00% | 0.7221 | 0.6123 |  |
| order_items | `shipping_limit_date` | datetime | 73,443 | 100.00% | 0.6636 |  |  |
| order_items | `price` | numeric | 73,443 | 100.00% | 0.5315 |  |  |
| order_items | `freight_value` | numeric | 73,443 | 100.00% | 0.5975 |  |  |
| order_payments | `order_id` | categorical (64,319 levels) | 67,430 | 100.00% | 1.0000 | 0.4935 | FLAG |
| order_payments | `payment_sequential` | numeric | 67,430 | 100.00% | 0.4957 |  |  |
| order_payments | `payment_type` | categorical (4 levels) | 67,430 | 100.00% | 0.5101 | 0.5061 |  |
| order_payments | `payment_installments` | numeric | 67,430 | 100.00% | 0.5173 |  |  |
| order_payments | `payment_value` | numeric | 67,430 | 100.00% | 0.5384 |  |  |
| customers | `customer_id` | categorical (64,320 levels) | 64,320 | 100.00% | 1.0000 | 0.4940 | FLAG |
| customers | `customer_unique_id` | categorical (62,297 levels) | 64,320 | 100.00% | 0.9999 | 0.5059 | FLAG |
| customers | `customer_zip_code_prefix` | categorical (13,593 levels) | 64,320 | 100.00% | 0.8910 | 0.5808 |  |
| customers | `customer_city` | categorical (3,698 levels) | 64,320 | 100.00% | 0.7439 | 0.6301 |  |
| customers | `customer_state` | categorical (27 levels) | 64,320 | 100.00% | 0.6388 | 0.6355 |  |
| sellers | `seller_id` | categorical (2,078 levels) | 73,443 | 100.00% | 0.7221 | 0.6123 |  |
| sellers | `seller_zip_code_prefix` | categorical (1,616 levels) | 73,443 | 100.00% | 0.7016 | 0.6060 |  |
| sellers | `seller_city` | categorical (474 levels) | 73,443 | 100.00% | 0.6206 | 0.5846 |  |
| sellers | `seller_state` | categorical (22 levels) | 73,443 | 100.00% | 0.5399 | 0.5317 |  |
| products | `product_id` | categorical (22,357 levels) | 73,443 | 100.00% | 0.9195 | 0.5635 |  |
| products | `product_category_name` | categorical (73 levels) | 73,443 | 100.00% | 0.5510 | 0.5329 |  |
| products | `product_name_lenght` | numeric | 73,443 | 98.20% | 0.5090 |  |  |
| products | `product_description_lenght` | numeric | 73,443 | 98.20% | 0.4984 |  |  |
| products | `product_photos_qty` | numeric | 73,443 | 98.20% | 0.4894 |  |  |
| products | `product_weight_g` | numeric | 73,443 | 99.98% | 0.5202 |  |  |
| products | `product_length_cm` | numeric | 73,443 | 99.98% | 0.5123 |  |  |
| products | `product_height_cm` | numeric | 73,443 | 99.98% | 0.5087 |  |  |
| products | `product_width_cm` | numeric | 73,443 | 99.98% | 0.4994 |  |  |

`order_delivered_customer_date` and `order_estimated_delivery_date` together determine the label exactly, whatever their single-column AUC.

## 7. Shuffle visibility (structure only)

Denominator: all 99,441 orders (775 have no item row, so no seller or product path). Shuffle: within each relation type the far endpoint is permuted over the edges, degrees kept; mean of 5 seeds (0-4). All splits, no time filter in the shuffle.

| Shared node | Orders seeing an earlier order | Share, real | Median earlier orders seen | Share, shuffled | Of originally visible orders, still see some earlier order | Of original (order, earlier order) pairs, still linked | Edges unchanged |
|---|---|---|---|---|---|---|---|
| seller | 95,657 | 96.19% | 60 | 96.73% | 97.67% | 0.51% | 0.38% |
| product | 67,803 | 68.18% | 2 | 72.20% | 74.28% | 0.04% | 0.03% |
| customer (`customer_unique_id`) | 3,067 | 3.08% | 0 | 3.36% | 3.35% | 0.00% | 0.00% |
| **any of the three** | 95,952 | 96.49% | 61 | 97.90% | 98.74% | 0.55% |  |

- Via `customer_id` the count is 0: each `customer_id` has exactly one order. The customer path exists only through `customer_unique_id`.
- "2-hop" treats items as edges (order - seller, order - product). With order_items as nodes, order to another order through a seller or product takes 4 hops.

## 8. Memory probe

| Node type | Nodes |
|---|---|
| order_items | 112,650 |
| order_payments | 103,886 |
| order_reviews | 99,224 |
| orders | 99,441 |
| customers | 99,441 |
| products | 32,951 |
| sellers | 3,095 |
| geolocation (distinct zip prefixes) | 19,015 |
| category_translation | 71 |
| **Total** | 569,774 |

Directed edges with reverses: 1,550,160 over all 18 types; 1,345,658 without geolocation (14 types); 1,281,002 core (12 types).

Sampled subgraph per batch of 512 training orders, depth 2, fanout 10 per relation type per hop:

| Case | Nodes | Edges |
|---|---|---|
| Simulated on the 18-type graph, mean of 20 batches | 3,928 | 5,939 |
| Simulated, max of 20 batches | 3,969 | 6,051 |
| Bound for fanout 10 in total per node per hop, 512 x (1 + 10 + 100) | 56,832 | 56,320 |

GPU memory estimate = edges x 2 layers x bytes per edge-layer. Bytes per edge-layer are back-computed from the SCG probe in `docs/progress.md` (hidden 64, depth 3, 1.18 million edges). This is an extrapolation, not a measurement; the CUDA context (roughly 0.5 GB) and feature storage are extra.

| Encoder | Bytes per edge-layer | Simulated max batch | Bound, 56,320 edges |
|---|---|---|---|
| SHARE | 2,147 | 0.026 GB | 0.242 GB |
| RGCN | 1,384 | 0.017 GB | 0.156 GB |
| RGAT | 2,712 | 0.033 GB | 0.305 GB |

Node features at 64 floats for all 569,774 nodes: 0.15 GB if kept on the GPU.

## Facts for the addendum

- **Relation count:** 9 FK pairs, 18 directed types (14 without geolocation, 12 core). Relations under 100 edges: 0.
- **Skew (max / median, parent to child):** products -> order_items 527.0 (527 / 1); sellers -> order_items 254.1 (2,033 / 8); geolocation -> customers 47.3 (142 / 3); category_translation -> products 31.9 (3,029 / 95); orders -> order_payments 29.0 (29 / 1); orders -> order_items 21.0 (21 / 1).
- **Leak flags (in-sample AUC > 0.95 or < 0.05):** `orders.order_id` 1.0000 (5-fold 0.4940); `orders.customer_id` 1.0000 (5-fold 0.4940); `order_items.order_id` 1.0000 (5-fold 0.4934); `order_payments.order_id` 1.0000 (5-fold 0.4935); `customers.customer_id` 1.0000 (5-fold 0.4940); `customers.customer_unique_id` 0.9999 (5-fold 0.5059).
- **Label parts:** `order_delivered_customer_date` and `order_estimated_delivery_date` jointly define the label.
- **Post-purchase columns:** `order_status`, `order_approved_at`, `order_delivered_carrier_date`, `order_delivered_customer_date`, all review columns; `shipping_limit_date` and payment columns have no recorded time of entry.
- **Split cuts:** train < 2018-04-01, validation 2018-04-01 to 2018-06-30, test >= 2018-07-01. Orders: 66,638 / 19,979 / 12,824.
- **Late-delivery positives:** train 5,890 of 64,320 (9.16%); validation 1,000 of 19,643 (5.09%); test withheld (12,507 labelled orders).
- **Visibility:** 96.49% of orders see an earlier order through a shared seller, product or customer; 97.90% after the shuffle, with 0.55% of the original order pairs still linked.
