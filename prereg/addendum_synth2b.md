# Synth2b study (thin relations): pre-registration addendum, DRAFT

Status: **DRAFT, not binding.** It becomes binding once the final text is committed as `prereg/addendum_synth2b.md` and its sha256 is written to `prereg/LOCK_synth2b` by the owner. Until then the test split of T3 and T3p stays closed in code (`synth2.required_lock`). Every open item is filled before the lock; nothing may be changed after a test number exists.

Drafted 2026-12-26 in SHARE4 (branch `synth2`), rewritten the same day after the gates. Written **after** the synth2 test numbers and after all synth2b gate numbers were seen (see §13). Every T-cell number so far is validation or signal-only.

---

## 1. Question

Study scope: this tests the spatial (graph) encoder only, and it is a capability demonstration, not a superiority claim. Synth2 found SHARE and RGAT equivalent within the margin in R0 and C1 (C1: SHARE minus RGAT +0.0002, 90% interval [-0.0066, +0.0070]). The only structural difference between them is that SHARE has one attention vector shared by all relations and RGAT has one per relation. With about 10,000 rows per relation (R = 30) RGAT has enough data to fit its per-relation vectors. This study asks: when each relation has half as many rows (R = 60, about 5,000 rows per relation, 300,000 rows in total), does SHARE's single pooled vector do better than RGAT's per-relation vectors? It asks this in two cells that differ only in the rule: T3 (the C1 rule: relation-specific selection among noisy neighbours) and T3p (a plain per-relation mean, no junk rows). A null result (no difference) is a valid result and means the shared attention vector has no measurable benefit in these regimes.

Wording for any win, fixed now: "SHARE beat X in a regime built to contain the mechanism it uses. This shows capability, not general superiority." For a win over RGAT it continues: "RGAT has more parameters here (counts in §4); the result does not separate the shared attention vector from the smaller parameter count."

## 2. Code state and start rule

- Code commit X (generator, gates, main runner, analysis, `DELTA`, the kept-cell list) is the commit named on the next line:

Code commit: b93ed4f8fc77a4e1961f4bbdb5c79bfbccf30ff6

- The run starts only if the git tree is clean, HEAD is X or a descendant of X, and `git diff --name-only X..HEAD` lists only paths under `prereg/`. The runner reads X from the line above (it occurs exactly once, at the start of a line) and writes `git_commit`, `code_commit` and this file's sha256 into every record. The main run is started from a real git clone of X on the GPU machine.
- `src/spatial/synth2.py` changed after the synth2 code commit `0c7dc8f` (cells T1, T2, T3, V1, T3p appended at positions 7 to 11 of the key order, per-cell `R`, row-count ratio and rule, `required_lock`). Tests show that R0, C1, C2, C4u, C4h and N, and then each later cell, generate bit-identical data (generator seeds 0 and 1) before and after each addition. A synth2 rerun, if one is ever needed, must start from `73e5219`.
- `planted.py`, the planted_* files and `train.py` are not edited. Synth2's locked runner, constants and records are not changed.
- Environment: `requirements.lock`; device, torch and CUDA versions are in every record.

## 3. Data: the generator (frozen at X)

`src/spatial/synth2.py`. The same scaffold, RNG key (20261226) and constants as synth2, with the cell index in the key (T3 key [20261226, 60, 9, g], T3p key [20261226, 60, 11, g]). Generator seeds 0 to 9 are new graphs. Both cells have uniform rows per relation, R = 60 relations (120 directed edge types), 5,000 rows per relation, 300,000 rows in total, 2,500 nodes, 8 features per row, shared feature map on, days and splits as in synth2.

| cell | rule | relations | rows per relation |
|---|---|---|---|
| C1 (synth2, reference) | C1: mean of p_j over the 2 rows of S_i(t) with the highest q_j; 55% junk rows | 30 | about 10,000 |
| T3 | the C1 rule, unchanged | 60 | 5,000 |
| T3p | plain mean: y_sig = sum_r s_r mean over all rows of S_ir of p_j (the R0 rule; no junk rows; s_r as in planted) | 60 | 5,000 |

For both: p_j = u_r(j) . x_j, q_j = v . x_j, y_sig divided by its SD on train day 700, noise N(0, (1 - RHO)/RHO) with RHO = 0.5.

**R = 60 was chosen by the study owner on 2026-12-26 after the T1 (R = 100) and T2 (R = 300) gates had failed, as a milder thinness, before any T3 or T3p model number. It was not tuned and no other R was tried after it.** Three noisy thin cells were therefore tried in total (R = 100, 300, 60); two were dropped at the gate.

Signal-only check (no model; validation day 800, generator seed 0): T3 oracle 0.6188, row-oracle 0.6188, mean-pred 0.8878, G1 0.269, G2 0.000. T3p oracle 0.6327, row-oracle 0.6327, mean-pred 0.8934, G1 0.261, G2 0.000.

**Cells tried and not in the main run:**
- T1 (R = 100, the C1 rule): dropped at the validation gate, G5 0.482 (< 0.5) and G6 (SDD 0.0312 > delta 0.0261). G1 0.261, G2 0.000.
- T2 (R = 300, the C1 rule): dropped at the validation gate, G5 0.227. G1 0.241, G2 0.000.
- V1 (variable thickness: the C1 rule, R = 30, row counts 20:1): dropped before any fit, G2 0.0325 (> 0.02). G1 0.238. Oracle 0.5978, row-oracle 0.6303, mean-pred 0.8362. Rows per relation 3,133 to 62,676; the largest relation has 25.1 rows per node (19.6 visible on day 800), so the sampler's fanout of 10 drops 12.4% of the visible rows. V1 stays in the generator, so no key moves. Variable thickness with noisy neighbours is **untested** for that reason.
- From synth2: C2 (G5 0.488), C3, C4u, C4h (dropped before the gate).

## 4. Design

**Arms (10 per cell),** as in synth2: SHARE real edges, SHARE cohort-shuffled edges, SHARE no edges, RGCN, RGAT, GAT, GraphSAGE, LightGBM snapshot, + mean aggregates, + rich aggregates (per relation: count, mean, SD, max, min of each row feature).

**Seeds.** Generator seeds 0 to 9 x model seeds 0, 1.

**Fits.** kept cells (2: T3, T3p) x 10 arms x 10 x 2 = **400**. Fallback if time runs short: generator seeds 0 to 4 (200 fits), decided before the main run starts and never after a test number.

**Models and settings:** as synth2 addendum §4 (hidden 64, depth 2, fanouts [10, 10], batch 512, AdamW lr 1e-3, weight decay 1e-4, clip 1.0, L1 loss, at most 50 epochs, patience 4, fresh process per fit, B = 10 bases for SHARE, RGCN and RGAT), with one change of implementation: **SHARE, RGCN and RGAT use edge-wise layers** (`src/spatial/synth2b_layers.py`) instead of the ported dense layers. The dense layer builds a [directed types, nodes, 64] tensor; on the GPU probe (2026-12-26, before any T-cell model number) it ran out of memory at 200 and 600 directed types (T2 training backward: one 6.22 GiB tensor on an 11.65 GiB card; T1 eval: 7.93 GiB). The edge-wise layers compute the same function from the bases per edge; a test shows outputs, gradients and attention weights equal to the dense layers within 1e-5 (float32) on small graphs. They differ from the dense layers by float rounding only. R0, C1 and N (synth2) used the dense layers; the R = 30 reference compares the same function under two implementations. Every synth2b gate fit used the edge-wise layers. GAT and GraphSAGE use one relation and are unchanged. **Parameter counts are not matched (they differ by design).** Measured at R = 100 and R = 300: SHARE 95,969 and 103,969, RGAT 146,913 and 257,313. At R = 60 the counts are SHARE 94,369 and RGAT 124,833 (measured in the `timing` plan, 2026-12-26), RGCN 94,113, GAT 18,241, GraphSAGE 17,985. They are reported in the results.

**Device.** One GPU (`--device cuda`, `torch.cuda.set_per_process_memory_fraction(0.75)` is the first CUDA call in every process); LightGBM on the CPU. GPU runs are not bit-reproducible.

## 5. Admissibility gates (validation, run: 2026-12-26)

Gates G1 to G7 as in synth2 (`spatial.synth2b_gates`), validation only, generator seed 0, model seeds 0 and 1. G4 applies to null cells only and synth2b has none. The gates fitted SHARE (real, shuffled, none) and LightGBM snapshot only. **No validation score of RGAT, RGCN, GAT or GraphSAGE exists, so no SHARE-versus-RGAT number exists before the test split opens.** The `timing` plan (before the lock) trains RGCN, RGAT, GAT, GraphSAGE and SHARE for 3 epochs on T3 generator seed 0 to measure seconds per epoch; for these graph arms no validation or test metric is computed, saved or printed. The two LightGBM aggregate arms compute a validation score for early stopping inside the fit; it is discarded and never printed or saved. A cell that fails a gate is dropped and reported, never re-tuned.

| cell | oracle | row-oracle | mean-pred | SHARE real | shuffled | none | LGBM snapshot | delta | SDD | gates |
|---|---|---|---|---|---|---|---|---|---|---|
| T1 | 0.5951 | 0.5951 | 0.8557 | 0.7301 (0.0193) | 0.8342 (0.0048) | 0.8557 | 0.8557 | 0.0261 | 0.0312 | G5 FAIL, G6 FAIL |
| T2 | 0.5912 | 0.5912 | 0.8326 | 0.7778 (0.0054) | 0.8171 (0.0081) | 0.8325 | 0.8324 | 0.0241 | 0.0088 | G5 FAIL |
| T3 | 0.6188 | 0.6188 | 0.8878 | 0.7270 (0.0031) | 0.8728 (0.0028) | 0.8878 | 0.8877 | 0.0269 | 0.0051 | all pass (G5 0.598) |
| T3p | 0.6327 | 0.6327 | 0.8934 | 0.7252 (0.0015) | 0.8444 (0.0009) | 0.8934 | 0.8934 | 0.0261 | 0.0024 | all pass (G5 0.645) |

delta for a cell = 0.10 x (SHARE no-edge - row-oracle) from this table, as in synth2. It is a constant fixed before the lock and never recomputed from test data: **T3 0.0269, T3p 0.0261**. The SD in brackets is over 2 model seeds, so the gate numbers are rough.

## 6. Comparisons

**Unit and intervals,** as synth2 §6: generator seed (10), model seeds averaged, paired sign-corrected NMAE differences (positive = first arm better), 95% interval with t(0.975, 9) = 2.262, 90% interval with t(0.95, 9) = 1.833, the 20-fit sensitivity row without a label.

**Named contrast (primary), per cell:** SHARE real vs RGAT.

**Family, per cell, Holm within the cell over six:** SHARE real vs SHARE cohort-shuffled; vs SHARE no edges; vs RGCN; vs RGAT; vs LightGBM + mean aggregates; vs LightGBM + rich aggregates. A Holm-across-cells column is printed; no label depends on it.

**Relation-aware vs relation-blind, per cell:** SHARE, RGCN, RGAT against GAT, GraphSAGE (six pairs), Holm within that family.

**Reference table (descriptive only).** SHARE-minus-RGAT and SHARE-minus-RGCN for R = 30 (C1, from the synth2 report) next to T3 (R = 60); and R0 (R = 30, heavy 50:1 row counts, so not the same design) next to T3p (R = 60, uniform). No trend test is registered. The cross-cell comparison of T3 and T3p (noisy against plain rule) is descriptive only.

**Labels,** as synth2 §6: "difference" (Holm-adjusted p < 0.05 and the 95% interval excludes 0), "equivalent within delta" (90% interval strictly inside +-delta of the cell), "no detectable difference" (neither). The word "tie" is not used.

**"SHARE has a use over RGAT" (defined now).** In a cell, SHARE vs RGAT is labelled "difference" with SHARE better and the mean difference exceeds the cell's delta. The report prints SHARE vs RGCN and vs LightGBM + rich aggregates for that cell next to it and states the parameter counts. If no cell qualifies, the report says that in these regimes the shared attention vector gives no measurable advantage over per-relation vectors.

## 7. Hypotheses (written after the gate numbers, before any T3 or T3p test number)

They were written **after** the synth2 test numbers and after the gate numbers above; they are not blind predictions. Both directions are stated; the test split decides.

- **H1, controls.** In both cells SHARE real beats cohort-shuffled and no edges by more than delta. If H1 fails in a cell, no further claim is made for that cell. There is **no thin null cell**; the synth2 null cell (R = 30) shows that the pipeline reports no signal when there is none, not that it does so at R = 60.
- **H2, main, T3 (shared vs per-relation attention).** **No direction is predicted** for SHARE against RGAT in T3. At R = 30 they were equivalent (C1, +0.0002); at R = 60 RGAT fits its per-relation vectors from half as many rows, which could favour SHARE, but nothing measured so far says it does. All three outcomes are reportable: SHARE better by more than delta, equivalent within delta, or RGAT better. The test split decides; the named contrast is two-sided.
- **H3, RGCN, T3.** SHARE beats RGCN in T3 (at R = 30 by +0.0874). Opposite: the margin shrinks to equivalence or reverses with thinner relations.
- **H4, plain rule, T3p.** RGCN beats SHARE in T3p, as in the planted cells and R0 (RGCN better by 0.063 to 0.091 NMAE): when the rule is a plain mean, attention only adds noise. SHARE and RGAT are equivalent. Opposite: with thin relations SHARE matches or beats RGCN.
- **H5, aggregates.** In T3 SHARE beats LightGBM + rich aggregates (at R = 30 by +0.0648); in T3p the aggregates are competitive (the plain mean is what they compute). Opposite: they win in T3 or lose in T3p.
- **H6, relation-aware vs blind.** SHARE, RGCN and RGAT beat GAT and GraphSAGE in both cells.

**What the study does not test:** multi-hop propagation (Olist, depth 5, is the real-data test), variable row counts together with noisy neighbours (V1 dropped, §3), a thin null cell, and any R other than 60 for the kept cells.

## 8. Claim ladder (wording fixed before the numbers)

1. Only if H1 holds in a cell: "The pipeline detects the planted signal in T3 (T3p)."
2. Differences are stated as "difference", "equivalent within delta" or "no detectable difference", per cell, with the cell's delta; not pooled across cells and not carried over to real data.
3. A win over RGAT is worded as in §1, including the parameter-count sentence. If SHARE does not beat RGAT, the report says so in those words.
4. The report states that three noisy thin cells were tried and two dropped, and that variable thickness with noisy neighbours is untested.

## 9. Exploratory (reported, never promoted)

GAT and GraphSAGE against every other arm; the mechanism figures from saved arrays (attention per relation, SHARE basis coefficients; read-only); the Holm-across-cells column; validation numbers, seconds per fit, peak memory, parameter counts; the reference table; the T3 against T3p contrast; the learnability curve of SHARE's gate G5 against R (0.598 at R = 60, 0.482 at 100, 0.227 at 300; two model seeds each).

## 10. Time budget (ESTIMATE from the timing plan)

Rough estimate from gate-fit seconds (SHARE real about 45 s, no edges about 6 s, LightGBM snapshot 2 to 3 s per fit): about 2.5 to 3 hours for 400 fits on one GPU. The `timing` plan of `synth2b_main` (2026-12-26; one fit each of the mean-aggregate and rich-aggregate arms on T3 and T3p, and RGCN, RGAT, GAT, GraphSAGE and SHARE on T3 for 3 epochs) projects **2.8 hours for the 400 fits**, and 4.1 hours if RGCN, RGAT, GAT and GraphSAGE all ran to the 50-epoch cap. Measured seconds per fit: LightGBM aggregates 25 to 29 (mean) and 56 to 64 (rich), RGCN, GAT and GraphSAGE about 15 to 16, RGAT 24, SHARE 32 to 51 (gate records); the epoch counts for the projection come from synth2. `TYPICAL_HOURS` is 3.0, and **the runner pauses at 6.0 hours** (twice that). A pause is a stop for the owner to look, not a failure.

## 11. Stop rules

As synth2 addendum §12 (free disk under 30 GB, out-of-memory, a refused start condition, an unusable GPU, a credential request: stop and tell the owner; other fit failures go to `failures.jsonl`, are reported in full and never rerun automatically). **Never start a second batch while one is running.** No setting changes after a test number exists.

## 12. Reporting

Null and negative results are reported in full: numbers and intervals, no claim beyond them. The report lists every cell tried in synth2 and synth2b, including dropped ones (C2, C3, C4u, C4h, T1, T2, V1).

## 13. Disclosure

- **Added after seeing the synth2 test results.** The thin-relation cells were chosen after the synth2 test numbers were known, in particular SHARE equivalent to RGAT in R0 and C1. This is a post-hoc extension, motivated by those numbers. It is not a pre-registered part of synth2.
- **Cells were added after earlier ones failed.** T1 (R = 100) and T2 (R = 300) were chosen on 2026-12-26 before any model number and failed the gates. T3 (R = 60) was then added as a milder thinness. V1 and T3p were declared while the T3 gate batch was running. The owner is unsure whether he had seen any T3 validation number (the `val=` lines or the gate table) before the V1 and T3p prompt was sent (about 16:07); this is stated as unsure, not as no. A reader should discount the kept cells accordingly: three noisy thin cells were tried and one passed.
- R = 60 was not tuned and no other R was tried after it. No constant, ratio or scale was changed to make a cell pass; V1 was dropped on its own signal-only numbers.
- `synth2.py` changed after `0c7dc8f` (§2). Expected cell lists and values in `tests/test_synth2.py`, `tests/test_synth2_runner.py` and the synth2b tests were extended; no assertion about R0, C1 or N was loosened.
- The gates fitted SHARE and LightGBM only; the hypotheses were written after the gate numbers.
- RGAT has more parameters than SHARE in these cells (§4).
- The dense layers ran out of memory on the GPU at 200 and 600 directed types (probe, before any T-cell model number); every synth2b fit uses edge-wise layers (§4). No setting other than that implementation changed.
- GPU runs are not bit-reproducible.
- Synthetic data is supporting evidence about what the encoders can represent. It is not evidence about real data, where SHARE has not beaten its controls (Stage A, AdventureWorks task A, Olist, SCG closed at the gate).

## 14. Before locking (owner)

1. Fill the code commit line with commit X (the last commit that touches anything outside `prereg/`). Every other open item is already filled.
2. The locked main runner and analysis for synth2b (`synth2b_main.py`, `synth2b_analysis.py`) exist, with `DELTA` = {T3 0.0269, T3p 0.0261} and the kept-cell list, and use the same edge-wise hook as the gate runner for SHARE, RGCN and RGAT; they are committed together; that commit is X.
3. Copy the final text to `prereg/addendum_synth2b.md`, commit it, then write `prereg/LOCK_synth2b` with the sha256 of the committed file. Both are the owner's.
4. Bring the commits to the GPU machine (git bundle) and start the main run only from a clean clone, with no other job on the GPU.
