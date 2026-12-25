# Subgraph and memory probe (Olist, train seeds only)

Written by `scripts/07-olist/olist_probe.py`. Seeds: orders purchased before 2018-04-01, drawn at random (rng seed 0). No label, no optimiser step, no fit, no validation or test seed. CPU, 8 torch threads.

Candidates are those of `prereg/addendum_aw.md` section 13 item 4. They have three hops; for depth 5 the last value is repeated.

| Depth | Fanout | Nodes per seed, mean | p99 | Max | Peak RSS, one batch of 512 (GB) | RSS before the batch (GB) | Seconds, one batch | Seeds that reach >= 1 earlier review |
|---|---|---|---|---|---|---|---|---|
| 3 | [10, 10, 10] | 48 | 132 | 400 | 0.82 | 0.67 | 0.11 | 0.0% |
| 3 | [10, 5, 5] | 38 | 107 | 255 | 0.79 | 0.67 | 0.07 | 0.0% |
| 3 | [5, 5, 5] | 38 | 105 | 141 | 0.78 | 0.67 | 0.07 | 0.0% |
| 3 | [10, 5, 3] | 33 | 87 | 189 | 0.77 | 0.67 | 0.07 | 0.0% |
| 3 | [5, 3, 3] | 32 | 85 | 105 | 0.77 | 0.66 | 0.07 | 0.0% |
| 5 | [10, 10, 10, 10, 10] | 782 | 2,760 | 11,576 | 4.13 | 0.67 | 1.25 | 95.9% |
| 5 | [10, 5, 5, 5, 5] | 398 | 1,445 | 4,477 | 2.41 | 0.67 | 0.65 | 95.3% |
| 5 | [5, 5, 5, 5, 5] | 396 | 1,418 | 2,448 | 2.41 | 0.67 | 0.65 | 95.3% |
| 5 | [10, 5, 3, 3, 3] | 261 | 885 | 2,261 | 1.82 | 0.67 | 0.44 | 94.1% |
| 5 | [5, 3, 3, 3, 3] | 259 | 868 | 1,221 | 1.82 | 0.67 | 0.44 | 93.9% |

- **Nodes and reach:** 4,096 seeds per row. Nodes count repeats, because the sampler builds a tree per seed and does not merge nodes.
- **Peak RSS:** the whole process, for sample + collate + forward + backward of an untrained SHARE model (edge-wise layer, hidden 64, B = 10). Other encoders were not measured.
- **Seconds:** the first batch of a process, so it includes warm-up. It is not a timing estimate for a fit.
- **Reach:** a review sits next to its order only, and an order's own reviews are never visible. The shortest path to another order's review is 5 hops (order, item, seller, item, order, review), so depths 3 and 4 give 0% by construction.
