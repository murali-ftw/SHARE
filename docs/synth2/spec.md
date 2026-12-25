# Synth2: where does SHARE's mechanism pay off? (spec, DRAFT, not locked)

Branch `synth2`, off `final` at c8151b4 + cc93ab4. Drafted 2026-12-26. Nothing here is pre-registered until the addendum is committed and `prereg/LOCK_synth2` holds its sha256 (owner writes both).

## Purpose

Capability demonstration, not a superiority claim. The planted study showed SHARE does not beat RGCN when the target is a per-relation mean. This study asks the converse: in regimes built to contain the mechanisms SHARE has (one shared attention vector scoring relation-transformed messages, softmax across all neighbours of all relations), does SHARE beat RGCN, RGAT and the blind models? Every cell is reported, including cells where SHARE loses or ties. Wording for any win: "SHARE beat X in a regime built to contain the mechanism it uses. This shows capability, not general superiority."

## Scaffold (identical to planted, frozen values)

2,500 nodes, 300,000 rows, R = 30 relations (60 directed types), DIM = 8, constant node feature, rows x = z[node, r] + N(0, I), times days 100-1000 on a 10-day grid, train seed times days 100-700 step 100, validation day 800, test day 900, window 100 days. Shared feature map ON in every cell (relation identity only through model weights). Directions u_r from the `shared` regime (K = 3 patterns). **New RNG key** (not 20261223), so generator seeds 0-9 are new graphs. `planted.py` is not edited.

Extra per-generator-seed draws (after all planted-style draws): relevance vector v (unit, R^8), junk vector w (unit, R^8). Row quantities for row j of relation r(j):
- p_j = u_{r(j)} . x_j (value), q_j = v . x_j (relevance), junk_j = 1 if w . x_j > c, with c the 0.45 quantile of w . x over all rows (55% junk).
- S_i(t): rows of node i with time <= t.

## Cells (7), all shared map on

| id | rows | signal y_sig(i, t) before scaling |
|---|---|---|
| R0 reference | heavy (50:1) | sum_r s_r mean_{j in S_ir} p_j (planted rule; replicates planted cell 3 on new graphs) |
| C1 needle | uniform | mean of p_j over the 2 rows of S_i with highest q_j (0 if fewer than 2 rows) |
| C2 noisy neighbours | uniform | sum_r s_r mean over non-junk rows of S_ir of p_j (0 if none) |
| C3 count-scaled | heavy | mean over ALL rows j of S_i of s_{r(j)} p_j (not per relation) |
| C4u soft attention | uniform | sum_{j in S_i} softmax_j(beta q_j) p_j, beta = 1.0 |
| C4h soft attention | heavy | same as C4u |
| N null | heavy | 0 (y = noise) |

s_r as in planted (equal term variance over train rows). Then y_sig is divided by its SD over the train seed times; noise N(0, (1 - RHO)/RHO), RHO = 0.5, so the oracle explains half the variance. Constants beta, 0.45, K = 2, RHO are fixed in the addendum before any test number and never tuned to results.

## Arms (10) and seeds

SHARE real / cohort-shuffled / no edges, RGCN, RGAT, GAT, GraphSAGE, LightGBM snapshot, LightGBM snapshot + mean aggregates, **LightGBM snapshot + rich aggregates** (decided 2026-12-26): per relation, count, mean, SD, max and min of each row feature, so a tabular model can approximate top-k and junk rules. CPU-cheap; answers the reviewer who says a tree model with a max feature solves the needle. Same settings as planted (hidden 64, depth 2, fanouts [10, 10], batch 512, AdamW 1e-3, wd 1e-4, clip 1.0, patience 4, max 50 epochs, L1, fresh process per fit). Generator seeds 0-9 x model seeds 0-1. 7 x 10 x 10 x 2 = **1,400 fits** (1,260 graph-model-side arms plus 140 more tabular fits, minutes). Fallback if time runs short: generator seeds 0-4 (700 fits); decided before the main run, never after a test number.

## Gates (validation only, before any test label; generator seed 0, model seeds 0-1)

As planted G1-G7: (1) oracle (y_sig) beats mean-pred; (2) SHARE no edges and LightGBM own-feature equal mean-pred (no node identity leak); (3) SHARE real beats cohort-shuffled; (4) smallest detectable difference below delta. A cell that fails is dropped and reported with its numbers. Never re-tuned (beta, thresholds, K are not touched after the gate). delta per signal cell = 0.10 x (SHARE no-edge - oracle); null uses the smallest signal delta.

Known limit to state in the report: in C1 and C4 a tabular model with max or top-k aggregates could solve the rule. The rich-aggregate arm (max, min, SD, count per relation) is included for that reason; it still cannot rank rows by the shared relevance vector, so it can only approximate C1 and C4.

## Predictions (both directions, fixed before test numbers)

- R0: RGCN better than SHARE (planted result replicates); SHARE ties RGAT.
- C3: SHARE and RGAT beat RGCN (RGCN's per-relation mean cannot weight by row count). Opposite outcome stated: if RGCN is equivalent, count-weighting is not what separates them.
- C1, C2, C4u: SHARE and RGAT beat RGCN; GAT and GraphSAGE fail (shared map hides relations). Opposite: if RGCN ties, attention is not what helps here.
- C4h: SHARE >= RGAT, with a larger gap than in C4u (thin relations starve RGAT's per-relation attention vectors). Opposite: RGAT >= SHARE.
- N: all arms equivalent to no edges.
- LightGBM + mean aggregates: expected to fail C1, C2 and C4; competitive in R0. Rich aggregates: expected to recover part of C1 and C2 (max and SD carry some of the needle and junk structure); no direction claimed for SHARE against it, and a tie or loss is reported as is.
- "A SHARE use" = SHARE beats RGCN in a cell, Holm p < 0.05, margin beyond delta. If no cell qualifies, the report says SHARE has no use in these regimes.

## Analysis (as planted)

Unit = generator seed (10): paired sign-corrected differences, 95% t(0.975, 9) = 2.262, 90% t(0.95, 9) = 1.833, Holm within families, labels "difference" / "equivalent" / "no detectable difference". Families: per cell, SHARE vs {shuffled, no edges, RGCN, RGAT, LightGBM+agg}; per cell, relation-aware vs blind pairs; null: equivalence only. Holm across cells is reported as a second column. Exploratory: mechanism figure (attention per relation, basis coefficients).
