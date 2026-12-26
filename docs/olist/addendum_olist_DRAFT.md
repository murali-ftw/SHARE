# Olist benchmark: pre-registration addendum (DRAFT, not locked)

Status: draft written 2026-12-26 in SHARE3, modelled on `prereg/addendum_aw.md` (SHARE, branch `testing`). Becomes binding only when copied to `prereg/addendum_olist.md` in the SHARE repository, committed, and its sha256 written to `prereg/LOCK_olist` by the owner. Until then the Olist test split stays closed in code. The two earlier [CHOOSE] items were decided on 2026-12-26 (gate criterion (b) dropped; engineered-history arm included). Items marked **[SET]** are filled from a probe or a commit before locking.

Every number below comes from the audits (`audit.md`, `audit_o2.md`: train and validation, row counts, structure), not from any model. **No model metric exists on any Olist split and no test label has been read.** Licence: CC BY-NC-SA 4.0 (Kaggle olistbr/brazilian-ecommerce); cite with attribution; raw files are not redistributed (`decisions.md` item 21).

---

## 1. Question

Does a relation-aware graph encoder (SHARE, against RGCN and RGAT) add signal on Olist beyond (a) no edges, (b) cohort-shuffled edges and (c) tabular models with neighbour aggregates? Each task is answered alone, not pooled. Study scope: spatial (graph) encoder only. A tie is a valid result. Olist has 18 directed relation types, far fewer than the synthetic study's 60: it supports the graph-versus-controls question and cannot test the many-relations condition.

## 2. Code state and start rule

As AW (§2 of `addendum_aw.md`): code lives in the SHARE repository, branch `testing`, `scripts/07-olist/` and `src/spatial/olist_*.py` (decisions item 22d); data in SHARE3 read through `OLIST_DATA`. A lock spec `OLIST_LOCK` = `prereg/addendum_olist.md` + `prereg/LOCK_olist`. Start only if: the lock hash matches the committed addendum, the tree is clean, code commit Y is an ancestor of HEAD and `git diff Y..HEAD` touches only `prereg/`, and the pinned input hashes match (`docs/07-olist/data.sha256` in the SHARE repository, 9 CSVs). Every test read (task object, graph fits, LightGBM fits) goes through `OLIST_LOCK`; tests prove a missing or wrong lock refuses all three.

Code commit: [SET]

## 3. Data, graph, tasks, splits

- **Graph (fixed 2026-12-26, before any gate; decisions item 22a):** 9 node types (orders, order items, products, sellers, payments, reviews, customers, product categories, zip prefixes), 9 FK pairs, **18 directed types**. Zip-prefix nodes are the distinct prefixes in geolocation; their static features are the mean latitude and longitude of that prefix's geolocation rows. Category nodes come from the translation table. Unmatched zips (278 customers, 7 sellers) and the 13 products without a translation stay unlinked. `customer_unique_id` is not a node. Key and ID columns are never features.
- **Time of rows:** order = purchase timestamp; item and payment = the order's purchase time (payments carry no timestamp of their own, so "known at purchase" cannot be verified from the file; stated, not hidden); review = `review_answer_timestamp` (creation dates are 99.9% midnight-stamped, so they are not used); customer, seller, product, category, zip = static. A review whose answer time is not after its own order's purchase time is dropped from the graph (count reported). An order never sees its own reviews.
- **Masks (absent from every feature and edge):** `order_status`, `order_approved_at`, `order_delivered_carrier_date`, `order_delivered_customer_date`, `shipping_limit_date`, all review columns except the score used as a neighbour feature once the review is visible. `order_estimated_delivery_date` stays (shown at purchase). No order's own outcome is visible to itself; other orders' reviews are visible from their answer time on.
- **Splits (cut before any label was computed; `audit.md` §4):** train before 2018-04-01; validation 2018-04-01 to 2018-06-30; test from 2018-07-01 (12,824 orders).
- **O1, late delivery:** delivered orders with a delivery date; label = delivered date > estimated date; ROC-AUC. Rows: train 64,320 (5,890 positives, 9.16%), validation 19,643 (1,000, 5.09%), test 12,507 delivered orders (positives not read).
- **O2, low review score:** orders with at least one review; label = score of the latest review (by creation date, ties by answer time) <= 2 (decision 2026-12-26; earliest and minimum rules go in a sensitivity table; the earliest-review rule differs from the latest-review rule on 89 train and 6 validation orders, the minimum-score rule on 35 and 3; the sensitivity table scores the same predictions against those labels and refits nothing); ROC-AUC. Rows: train 66,059 (10,707 positives, 16.21%), validation 19,863 (2,370, 11.93%), test rows 12,751 (count only).
- Seed time = `order_purchase_timestamp`; visibility offset 0 (rows at the seed's own instant are visible; label-bearing columns are masked or time-gated as above).

## 4. Disclosed label timing

3,852 train and 1,701 validation O1 orders were delivered after their own split ended; 5.14% (train) and 9.29% (validation) of O2 reviews were created, and 6.24% and 12.58% answered, after the split end. Their labels are kept (decision item 22b). Test labels are never used for training or selection.

## 5. Encoder, models, sampler

As AW §5: shared feature encoder, hidden 64, B = 10 bases for SHARE, RGCN, RGAT, AdamW lr 1e-3, wd 1e-4, clip 1.0, patience 4, at most 50 epochs, unweighted loss, a fresh process per fit, edge-wise layer. **Depth 5, fanouts [10, 5, 3, 3, 3] for every arm (set 2026-12-26 from the GPU timing probe: 12.2 to 12.6 s per epoch, 1.2 s per evaluation, 1.16 GB allocated; [5, 3, 3, 3, 3] gave the same time and memory, so the larger one was taken).** Reaching another order's review from a seed takes 5 hops (order, item, seller, item, order, review), so depth 5 is the full-visibility depth; a shallower depth is allowed only by the AW coverage rule and its choice is reported with the share of seeds that reach at least one earlier review. Same fanout for every arm. Device: graph fits on one GPU (`--device cuda`, `torch.cuda.set_per_process_memory_fraction(0.75)` is the first CUDA call in every process; GPU runs are not bit-reproducible), LightGBM on the CPU. Every graph arm uses the same device.

## 6. Arms and fits (per task that passes the gate)

SHARE, RGCN, RGAT, GAT, GraphSAGE on real edges; SHARE cohort shuffle; SHARE no edges; seeds 0-9 (70); SHARE global shuffle seeds 0-4 (5); SHARE day-cohort shuffle with the order-item and order-payment edges kept real (own-record edges), seeds 0-4 (5, sensitivity); **80 graph fits**. LightGBM snapshot; LightGBM snapshot + one-hop aggregates (count, mean, SD per numeric column, visible at t); seeds 0-9 (20). **LightGBM + engineered history** (decided 2026-12-26): the snapshot, plus the one-hop aggregates, plus strictly time-gated multi-hop features a practitioner would build, namely for the order's seller and each product, the count and mean of earlier visible review scores and the late-delivery rate of earlier delivered orders (events visible only after their answer or delivery time), seeds 0-9 (+10 fits per task). Without it, an O2 win over one-hop aggregates would only show that one hop cannot see seller history.

## 7. Admissibility gate (validation only, before any test read)

AW/Stage A G3 protocol per task: SHARE seeds 0, 1, 2 with real vs cohort-shuffled edges, LightGBM + aggregates seed 0; at least 2,000 test rows (count only); at least 150 positives in train and validation (met: §3). PASS (a): real - shuffle > 2 x the larger seed SD. **Criterion (b)** of AW (|LightGBM+agg - SHARE| > 2 x SD) removed AW's task D because a flat baseline tied SHARE, and it removes exactly the ties we call valid. Decided 2026-12-26: drop (b), keep (a), and report the (b) numbers without gating. This departs from AW and is fixed before any Olist model number exists. A failed task is dropped and reported with its numbers; thresholds are not changed after seeing them. **Shuffle (decided 2026-12-26):** Olist times are to the second, so a same-timestamp cohort shuffle changes only 0.5% of order-item edges and the 50% floor refuses it. The cohort shuffle therefore uses calendar-day cohorts, as AW's date-level cohorts did (86-100% of edges change; reported per relation). The global shuffle stays as the 5-seed sensitivity arm. The structural check on a global shuffle (96.5% of orders see an earlier order, 97.9% after shuffling, 0.55% of original links survive) is repeated for the day-cohort shuffle before the gate, and the visibility lost to it is stated in the report; the gate decides by metric. **Own items lost (measured, `docs/07-olist/shuffle.md`):** under the day-cohort shuffle only 52% of train and validation seeds still see their own order's items (real graph 99%, global shuffle 35% train / 79% validation), because an item keeps its own time and an order that receives an item dated later that day cannot see it. Price and freight therefore vanish for about half of the seeds, so a pass on criterion (a) can partly reflect missing order details and not the value of the real links, most of all for O1. The primary comparisons keep the full day-cohort shuffle (AW's definition); the sensitivity arm that keeps the own-item and own-payment edges real is reported next to it; and the comparison with LightGBM + aggregates (which holds the order's own items) exposes any win that comes from own items alone.

## 8. Primary comparisons, labels, margin

Per task, six, Holm within the task: SHARE vs RGCN; SHARE vs RGAT; SHARE vs SHARE cohort shuffle; SHARE vs SHARE no edges; SHARE vs LightGBM + aggregates (and vs engineered history if included, a seventh); RGAT vs RGCN. Paired seed interval t(0.975, 9) and entity bootstrap (2,000 resamples, rng 20261226), Holm at 0.05 for both, labels "difference" / "equivalent" / "no detectable difference" as AW §9. delta = 0.01 ROC-AUC (AW rule; 2 x validation seed SD shown beside it). Limits: orders sharing a seller are not independent, so the entity bootstrap is optimistic; a seller-clustered bootstrap (cluster = seller of the order's first item, lowest order_item_id; an order with no items is its own cluster: 629 train and 32 validation orders in O2, none in O1) is reported as a sensitivity row, not a label.

## 9. Predictions (written after the audits, before any model number)

- O1: structure is static (price, freight, seller, product, location) and outcomes of other orders are not visible; expected: tabular models competitive, graph vs shuffle small. No direction claimed for SHARE vs RGCN/RGAT.
- O2: earlier reviews of the same seller are visible to 93-96% of orders (median 43-80), seller_id alone has out-of-fold AUC 0.591; expected: real beats cohort shuffle and no edges; one-hop aggregates cannot reach seller history, so the engineered-history arm is the fair control. Opposite outcomes stated: if real does not beat shuffle, the graph adds nothing visible; if engineered history ties or beats the graph models, the graph's gain is feature engineering in disguise.
- "SHARE works" only if comparisons 1 and 2 are both "difference" with SHARE better; "matches RGCN/RGAT" only if "equivalent"; otherwise "no detectable difference", no claim.

## 10. Time budget

Nodes about 570k, edges about 0.7M, 64k to 66k training seeds per task. Probe (GPU machine): about 13.5 s per epoch with evaluation. **Gate fits (14, validation only, 2026-12-26):** SHARE real stopped after 6 to 13 epochs (83 to 179 s per fit), SHARE day-cohort shuffle after 5 to 12 epochs (37 to 86 s), LightGBM + aggregates about 1 s. **ESTIMATE for the main run:** 80 graph fits per task, from these epochs and from the planted study's time ratios between arms (RGCN about 0.4, RGAT about 1.1, GAT and GraphSAGE about 0.3 of SHARE): about 1.3 h for O1 and about 1.9 h for O2, plus the LightGBM arms on the CPU. Even at twice that, each task is far inside the 12 h cap per task fixed for the 75 graph fits of the draft. The worst case of 50 epochs per fit (about 15 h per task) was not seen in any gate fit (maximum 13 epochs). Arms other than SHARE real and shuffle were not timed at the gate. The runner pauses at its own checkpoint; no setting changes if the estimate is wrong.

## 11. Stop rules and reporting

As AW §14 (peak memory, failed fit logged and never silently retried, disk under 30 GB, credential request, unexplained test failure; no setting changes after a test number exists). Null and negative results are reported in full.

## 12. Disclosure

**Gate (validation only, 2026-12-26; the report is `docs/07-olist/gates.md`):** O1 SHARE real 0.7538 (SD 0.0023), day-cohort shuffle 0.5710 (SD 0.0088), gap +0.1829 against a threshold of 0.0176; LightGBM + aggregates 0.6688. O2 SHARE real 0.6256 (SD 0.0034), shuffle 0.5377 (SD 0.0050), gap +0.0879 against 0.0099; LightGBM + aggregates 0.6053. Test rows 12,507 (O1) and 12,751 (O2). Both tasks passed. The gate is an admissibility check, not a result: the size of the O1 gap is partly the loss of own-order items under the day-cohort shuffle (§7), and the strong tabular baseline (engineered history) was not part of the gate.

Seen before locking: the audits (counts, label rates on train and validation, leak scan, visibility), the validation late rate 5.09% and O2 rate 11.93%, test row counts (12,824 orders, 12,507 delivered). Not seen: any test label, any model metric. Choices made after seeing audit numbers: the 18-relation set, the label-timing rule, the O2 label rule, the review-time rule (all fixed by the owner on 2026-12-26 before any model ran). SCG and AW results were seen before this design.

## 13. Before locking (owner)

1. Fill the one remaining [SET], the code commit, once the commit that sets GATE_PASSED and adds `docs/07-olist/gates.md` exists.
2. Copy to `prereg/addendum_olist.md` in SHARE, commit, write `prereg/LOCK_olist`.
