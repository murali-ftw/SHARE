# Synth2: where does SHARE's mechanism pay off? (spec)

Branch `synth2`, off `final` at c8151b4 + cc93ab4. Drafted 2026-12-26. **Locked 2026-12-26:** code commit `0c7dc8f`, addendum `prereg/addendum_synth2.md` (commit `e018e29`), `prereg/LOCK_synth2` (commit `73e5219`). Main run finished (600 fits, no failures); results in `reports/synth2_results.md`. The gate result section near the end records which cells were dropped and why.

## Purpose

Capability demonstration, not a superiority claim. The planted study showed SHARE does not beat RGCN when the target is a per-relation mean. This study asks the converse: in regimes built to contain the mechanisms SHARE has (one shared attention vector scoring relation-transformed messages, softmax across all neighbours of all relations), does SHARE beat RGCN, RGAT and the blind models? Every cell is reported, including cells where SHARE does not win. Wording for any win: "SHARE beat X in a regime built to contain the mechanism it uses. This shows capability, not general superiority."

## Scaffold (identical to planted, frozen values)

2,500 nodes, 300,000 rows, R = 30 relations (60 directed types), DIM = 8, constant node feature, rows x = z[node, r] + N(0, I), times days 100-1000 on a 10-day grid, train seed times days 100-700 step 100, validation day 800, test day 900, window 100 days. Shared feature map ON in every cell (relation identity only through model weights). Directions u_r from the `shared` regime (K = 3 patterns). **New RNG key** (not 20261223), so generator seeds 0-9 are new graphs. `planted.py` is not edited.

Extra per-generator-seed draws (after all planted-style draws): relevance vector v (unit, R^8), junk vector w (unit, R^8). Row quantities for row j of relation r(j):
- p_j = u_{r(j)} . x_j (value), q_j = v . x_j (relevance), junk_j = 1 if w . x_j > c, with c the 0.45 quantile of w . x over all rows (55% junk).
- S_i(t): rows of node i with time <= t.

## Cells (3: R0, C1, N), all shared map on

Dropped before the gate: C3 (design flaw), C4u, C4h (G1). Dropped at the validation gate: C2 (G5 0.488). C2, C4u and C4h stay in the generator so that no RNG key moves; the main run has no fit on them.

| id | rows | signal y_sig(i, t) before scaling |
|---|---|---|
| R0 reference | heavy (50:1) | sum_r s_r mean_{j in S_ir} p_j (planted rule; replicates planted cell 3 on new graphs) |
| C1 needle | uniform | mean of p_j over the 2 rows of S_i with highest q_j (0 if fewer than 2 rows) |
| C2 noisy neighbours (dropped at the validation gate) | uniform | sum_r s_r mean over non-junk rows of S_ir of p_j (0 if none) |
| C4u soft attention (dropped before the gate) | uniform | sum_{j in S_i} softmax_j(beta q_j) p_j, beta = 1.0 |
| C4h soft attention (dropped before the gate) | heavy, 20:1 (not 50:1, see design review) | same as C4u |
| N null | heavy | 0 (y = noise) |

s_r as in planted (equal term variance over train rows). Then y_sig is divided by its SD **on train day 700 only** (design review: not pooled over train days);  noise N(0, (1 - RHO)/RHO), RHO = 0.5, so the oracle explains half the variance. Constants beta, 0.45, K = 2, RHO are fixed in the addendum before any test number and never tuned to results.

## Arms (10) and seeds

SHARE real / cohort-shuffled / no edges, RGCN, RGAT, GAT, GraphSAGE, LightGBM snapshot, LightGBM snapshot + mean aggregates, **LightGBM snapshot + rich aggregates** (decided 2026-12-26): per relation, count, mean, SD, max and min of each row feature, so a tabular model can approximate top-k and junk rules. CPU-cheap; answers the reviewer who says a tree model with a max feature solves the needle. Same settings as planted (hidden 64, depth 2, fanouts [10, 10], batch 512, AdamW 1e-3, wd 1e-4, clip 1.0, patience 4, max 50 epochs, L1, fresh process per fit). Generator seeds 0-9 x model seeds 0-1. 3 x 10 x 10 x 2 = **600 fits**, about 4 hours (from the planted run's seconds per fit; the rich arm is a guess). Fallback if time runs short: generator seeds 0-4 (300 fits, about 2 hours); decided before the main run, never after a test number.

## Gates (validation only, before any test label; generator seed 0, model seeds 0-1)

Copied from `planted_gates.py` with its thresholds; nothing is redefined. All numbers are validation NMAE. "real", "shuffled" and "none" are the SHARE arms and "LGBM" is LightGBM snapshot, each the mean over the 2 model seeds; SD is the sample SD over those 2 seeds. The row-oracle is y_sig computed on the rows the sampler draws (at most 10 per relation).

delta = 0.10 x (none - row-oracle) in a signal cell; the null cell uses the smallest signal-cell delta.

| gate | cells | passes if |
|---|---|---|
| G1 oracle | signal | mean-pred - oracle >= 0.20 |
| G1 oracle | null | abs(oracle - mean-pred) < 0.005 |
| G2 row-oracle | all | abs(row-oracle - oracle) <= 0.02 |
| G3 shuffle | signal | shuffled - real > 2 x max(SD real, SD shuffled) |
| G4 null | null | none - real <= 2 x max(SD real, SD none) + 0.005 |
| G5 learnability | signal | (none - real) / (none - row-oracle) >= 0.5 |
| G6 smallest detectable difference | all | 2.8 x sqrt(2) x SD real / sqrt(6) <= delta |
| G7 no node identity leak | all | mean-pred - LGBM <= delta |

G6 keeps planted's sqrt(6) (3 generator x 2 model seeds) although the main run has 10 x 2, so it is stricter than this design needs. A cell that fails is dropped and reported with its numbers. Never re-tuned (beta, thresholds, K are not touched after the gate).

Known limit to state in the report: in C1 a tabular model with max or top-k aggregates could solve the rule. The rich-aggregate arm (max, min, SD, count per relation) is included for that reason; it still cannot rank rows by the shared relevance vector, so it can only approximate C1.

## Predictions (both directions, fixed before test numbers)

- R0: RGCN better than SHARE (planted result replicates); SHARE equivalent to RGAT within delta.
- C1 (C2 prediction void: cell dropped at the gate; wording below written before the gate): SHARE and RGAT beat RGCN; GAT and GraphSAGE fail (shared map hides relations). Opposite: if SHARE and RGAT do not beat RGCN, attention is not what helps here.
- N: all arms equivalent to no edges.
- LightGBM + mean aggregates: expected to fail C1 and C2; competitive in R0. Rich aggregates: expected to recover part of C1 and C2 (max and SD carry some of the needle and junk structure); no direction claimed for SHARE against it, and any other outcome than a win is reported as is.
- "A SHARE use" = SHARE beats RGCN in a cell, Holm p < 0.05, margin beyond delta. If no cell qualifies, the report says SHARE has no use in these regimes. Next to every such finding the report prints SHARE vs LightGBM rich aggregates for that cell. Unless SHARE beat rich aggregates there, the claim is worded "SHARE beat the graph baselines"; a graph baseline that SHARE did not beat is named. The outcome against rich aggregates is one of four: "equivalent within delta" if the pair is labelled equivalent (also when it is labelled a difference as well), otherwise "SHARE beat rich aggregates", "rich aggregates beat SHARE", or "no detectable difference", which does not show that the two perform the same.

## Analysis (as planted)

Unit = generator seed (10): paired sign-corrected differences, 95% t(0.975, 9) = 2.262, 90% t(0.95, 9) = 1.833, Holm within families, labels "difference" / "equivalent" / "no detectable difference". Families: per cell, SHARE vs {shuffled, no edges, RGCN, RGAT, LightGBM + mean aggregates, LightGBM + rich aggregates} (six); per cell, relation-aware vs blind pairs; null: equivalence only. Holm across cells is reported as a second column. Exploratory: mechanism figure (attention per relation, basis coefficients).

## Design review, 2026-12-26 (before any gate; signal and simulated noise only, no labels, no fits)

Generator seed 0, validation day 800, planted_gates.py thresholds. G1 = mean-pred minus oracle NMAE (needs >= 0.20), G2 = loss from sampling at most 10 rows per relation (needs <= 0.02).

| cell | G1 | G2 |
|---|---|---|
| R0 | 0.346 | 0.001 |
| C1 | 0.277 | 0.000 |
| C2 | 0.350 | 0.000 |
| C3 | 0.114 | 0.029 |
| C4u | 0.135 | 0.000 |
| C4h | 0.143 | 0.022 |

Findings and the one revision (applied before any gate; nothing is changed after it):
1. **C3 dropped.** Its relation weights are the constant row shares n_r/N, which RGCN's free per-relation weights absorb: a linear map of the sampled per-relation means explains 80% of the signal against 77% for the true rule on the same sampled rows. By construction it cannot separate the models. Reported as a design flaw, not a result.
2. **Scale rule.** The oracle explained 50% of the variance pooled over train days but only 31-37% on day 800 in C3, C4u and C4h (early days have few rows, so the signal is larger there). The scale is now the SD of y_sig on train day 700 for every signal cell; the validation day stays out of the generator. R0 keeps planted's rule form but not its pooled calibration.
3. **C4h skew 20:1** instead of 50:1: at 50:1 the head relations hold about 28 rows per node and the fanout cap of 10 truncates them (G2 0.022). Tail relations stay thin (the last relation has 0.05 of the first's rows).
4. After this revision G1 and G2 are re-checked with the same signal-only script, once. A cell that still fails is dropped and reported with its numbers. No further change to a constant, a scale or a skew. Result: G1 / G2 = R0 0.267 / 0.001, C1 0.246 / 0.000, C2 0.274 / 0.000, C4u **0.185** / 0.000, C4h **0.180** / 0.015. C4u and C4h fail G1 and are dropped.
5. Runner: four new `synth2_*` files copied from the planted ones (import the study-independent parts), `train.TEST_LOCKS` set in the fit process as `run_aw.py` does, no edit to `train.py`; a Holm-across-cells column is new. The gate list G1-G7 is copied from `planted_gates.py` with its thresholds, not re-defined.

## Gate result, 2026-12-26

Validation NMAE, generator seed 0, model seeds 0-1. No test label was read.

Validation NMAE, generator seed 0, model seeds 0-1 (SD across model seeds in brackets). Output of `python -m spatial.synth2_runner gates`, 2026-12-26.

| cell | oracle | row-oracle | mean-pred | SHARE real | shuffled | none | LGBM snapshot | delta | SDD | gates |
|---|---|---|---|---|---|---|---|---|---|---|
| R0_g0 | 0.6231 | 0.6233 | 0.9025 | 0.6988 (0.0056) | 0.8750 (0.0227) | 0.9025 | 0.9027 | 0.0279 | 0.0091 | G1 pass, G2 pass, G3 pass, G5 pass, G6 pass, G7 pass |
| C1_g0 | 0.6036 | 0.6034 | 0.8419 | 0.7093 (0.0083) | 0.8343 (0.0107) | 0.8419 | 0.8419 | 0.0238 | 0.0134 | G1 pass, G2 pass, G3 pass, G5 pass, G6 pass, G7 pass |
| C2_g0 | 0.6391 | 0.6390 | 0.9113 | 0.7764 (0.0012) | 0.8770 (0.0054) | 0.9075 | 0.9076 | 0.0269 | 0.0020 | G1 pass, G2 pass, G3 pass, G5 FAIL, G6 pass, G7 pass |
| N_g0 | 0.7997 | 0.7997 | 0.7997 | 0.7997 (0.0000) | 0.7996 (0.0001) | 0.7997 | 0.7996 | 0.0238 | 0.0000 | G1 pass, G2 pass, G4 pass, G6 pass, G7 pass |


- **R0, C1 and N pass every gate.**
- **C2 is dropped at the validation gate (G5 0.488, needs >= 0.5).** none 0.9075, SHARE real 0.7764, row-oracle 0.6390. By the rule fixed before the gate it is dropped, not re-tuned.
- delta: R0 0.0279, C1 0.0238, N 0.0238 (the smallest signal-cell delta).
- The main run is 3 cells x 10 arms x 10 generator seeds x 2 model seeds = **600 fits**.
- The attention prediction now rests on C1 alone.

## Planned follow-up: synth2b, thin relations (committed 2026-12-26, before any synth2 gate or test number)

Whatever C1 and R0 show (C2 was dropped at the validation gate and has no test result) (win, equivalence, no detectable difference or loss), a second study runs afterwards: a "many thin relations" cell, where each relation has few rows and the relevance direction is shared across relations. It tests the one structural difference between SHARE and RGAT (one shared attention vector against one per relation). Rules fixed now:
- Own addendum (`prereg/addendum_synth2b.md`) and own lock (`prereg/LOCK_synth2b`), written and locked before its test split opens. Its generator seeds produce new graphs; no synth2 test number touches it.
- The cell definition (R, rows per relation, rule) is drafted after the synth2 main run, with its own signal-only gate check, and is not tuned to any synth2 model result beyond the fact that it exists. No change to C1, R0 or N once their test numbers exist.
- The report says it was added after seeing C1 and R0, that it is motivated by them, and lists every cell tried in the synth2 and synth2b studies, including dropped ones (C2, C3, C4u, C4h).
- Same wording as synth2: capability demonstration, not general superiority.
