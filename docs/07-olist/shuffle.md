# Shuffle check (Olist, structure only)

Written by `scripts/07-olist/olist_shuffle_check.py`. No label and no model. Shuffles: `spatial.olist_data.shuffle_graph`, run seeds 0-4. The day-cohort shuffle permutes parents among edge rows of the same calendar day; "Own edges kept" is the day-cohort shuffle of the same run seed with the order-item and order-payment edges left real (sensitivity arm). The global shuffle permutes over all edge rows.

## Edges changed per relation

Minimum to maximum over the five run seeds. Floor: 50% in every shuffled relation, enforced in code.

| Relation | Day cohort | Own edges kept | Global |
|---|---|---|---|
| customers.customer_zip_code_prefix -> zip_prefixes | 100.0% | 100.0% | 100.0% |
| order_items.order_id -> orders | 99.2 to 99.3% | 0.0% | 100.0% |
| order_items.product_id -> products | 99.2% | 99.2% | 100.0% |
| order_items.seller_id -> sellers | 98.6% | 98.6% | 99.6% |
| orders.customer_id -> customers | 99.3 to 99.4% | 99.3 to 99.4% | 100.0% |
| payments.order_id -> orders | 99.2 to 99.3% | 0.0% | 100.0% |
| products.product_category_name -> categories | 94.8 to 94.9% | 94.8 to 94.9% | 94.8 to 95.0% |
| reviews.order_id -> orders | 99.2 to 99.3% | 99.2 to 99.3% | 100.0% |
| sellers.seller_zip_code_prefix -> zip_prefixes | 99.8 to 100.0% | 99.8 to 100.0% | 99.9 to 100.0% |

## What a seed can see

Share of seeds, train (66,549) and validation (19,960). Seeds are the orders of O1 or O2. Shuffled columns: mean over run seeds 0-4 (minimum to maximum).

| At least one | Split | Real | Day cohort | Own edges kept | Global |
|---|---|---|---|---|---|
| earlier order | train | 98.98% | 90.38% (90.30% to 90.48%) | 99.37% (99.36% to 99.38%) | 83.83% (83.73% to 83.91%) |
| earlier order | val | 99.99% | 97.90% (97.82% to 98.01%) | 100.00% (99.99% to 100.00%) | 99.03% (98.94% to 99.11%) |
| earlier visible review | train | 96.81% | 87.88% (87.78% to 87.94%) | 97.72% (97.66% to 97.77%) | 68.08% (67.84% to 68.39%) |
| earlier visible review | val | 99.79% | 97.62% (97.49% to 97.73%) | 99.93% (99.90% to 99.96%) | 99.52% (99.43% to 99.58%) |
| item directly on the order | train | 99.05% | 52.06% (51.96% to 52.12%) | 99.05% (99.05%) | 35.29% (35.12% to 35.44%) |
| item directly on the order | val | 99.84% | 52.18% (51.90% to 52.30%) | 99.84% (99.84%) | 78.60% (78.43% to 78.91%) |

- A seed sees a row if a path of at most 5 hops leads to it and every row on the path is visible at the seed's purchase time. No fanout limit, so a sampled tree can see less.
- An earlier order is another order placed strictly before the seed. Paths may go through sellers, products, categories and zip prefixes, so the real-graph share is not comparable with the 96.49% in `audit.md`, which used sellers, products and `customer_unique_id` over all orders.
- The last rows show the side effect of a shuffle: an item keeps its own time, so an order that receives an item dated later than its purchase cannot see it.
