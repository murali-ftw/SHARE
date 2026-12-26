# Synth2b study (thin relations): pre-registration addendum, DRAFT

Status: **DRAFT, not binding.** It becomes binding once the final text is committed as `prereg/addendum_synth2b.md` and its sha256 is written to `prereg/LOCK_synth2b` by the owner. Until then the T1 and T2 test split stays closed in code (`synth2.required_lock`). Items marked **[SET]** are filled after the gates and before the lock. Nothing marked [SET] may be filled after a test number exists.

Drafted 2026-12-26 in SHARE4 (branch `synth2`). Written **after** the synth2 test numbers were seen (see §13). Every T1 and T2 number so far is signal-only (no model).

---

## 1. Question

Study scope: this tests the spatial (graph) encoder only, and it is a capability demonstration, not a superiority claim. Synth2 found SHARE and RGAT equivalent within the margin in R0 and C1 (C1: SHARE minus RGAT +0.0002, 90% interval [-0.0066, +0.0070]). The only structural difference between them is that SHARE has one attention vector shared by all relations and RGAT has one per relation. With about 10,000 rows per relation (R = 30) RGAT has enough data to fit its per-relation vectors. This study asks: when each relation has few rows (R = 100 and R = 300, 300,000 rows in total), does SHARE's single pooled vector do better than RGAT's per-relation vectors, or do both lose equally because the shared basis weights W_r are starved as well? A tie is a valid result and means the shared attention vector has no measurable benefit in these regimes.

Wording for any win, fixed now: "SHARE beat X in a regime built to contain the mechanism it uses. This shows capability, not general superiority." For a win over RGAT it continues: "RGAT has more parameters here (counts in §4); the result does not separate the shared attention vector from the smaller parameter count."

## 2. Code state and start rule

- Code commit X (generator, probe, gates, main runner, analysis, `DELTA`, the kept-cell list) is the commit named on the next line **[SET]**:

Code commit: [SET]

- The run starts only if the git tree is clean, HEAD is X or a descendant of X, and `git diff --name-only X..HEAD` lists only paths under `prereg/`. The runner reads X from the line above (it occurs exactly once, at the start of a line) and writes `git_commit`, `code_commit` and this file's sha256 into every record. The main run is started from a real git clone of X on the GPU machine.
- `src/spatial/synth2.py` changed after the synth2 code commit `0c7dc8f` (T1 and T2 appended to the cell tables, `Cell.R` defaults per cell, `required_lock`). A test shows R0, C1 and N generate bit-identical data (generator seeds 0 and 1) before and after. A synth2 rerun, if one is ever needed, must start from `73e5219`.
- `planted.py`, the planted_* files and `train.py` are not edited. Synth2's locked runner, constants and records are not changed.
- Environment: `requirements.lock`; device, torch and CUDA versions are in every record.

## 3. Data: the generator (frozen at X)

`src/spatial/synth2.py`. The same scaffold, RNG key (20261226) and constants as synth2, with the cell index in the key; T1 and T2 are appended at positions 7 and 8 so no existing key moved (T1 key [20261226, 100, 7, g], T2 key [20261226, 300, 8, g]). Generator seeds 0 to 9 are new graphs. Both cells use the C1 rule unchanged: y_sig(i, t) is the mean of p_j over the 2 rows of S_i(t) with the highest q_j (0 if fewer than 2 rows), p_j = u_r(j) . x_j, q_j = v . x_j, 55% junk rows, y_sig divided by its SD on train day 700, noise N(0, (1 - RHO)/RHO) with RHO = 0.5, shared feature map on, uniform rows per relation. Only the number of relations changes:

| cell | relations R | directed edge types | rows per relation | rows per directed type |
|---|---|---|---|---|
| C1 (synth2, reference) | 30 | 60 | about 10,000 | about 5,000 |
| T1 | 100 | 200 | about 3,000 | about 1,500 |
| T2 | 300 | 600 | about 1,000 | about 500 |

Total rows 300,000, 2,500 nodes, 8 features per row, days and splits as in synth2.

**R = 100 and R = 300 were fixed before any T1 or T2 model number and before the feasibility probe**, and are not tuned. No other R was tried. The probe may drop a cell for infeasibility (time or memory) only, never for results.

Signal-only check (no model; validation day 800, generator seed 0): T1 oracle 0.5951, row-oracle 0.5951, mean-pred 0.8557, G1 0.261, G2 0.000. T2 oracle 0.5912, row-oracle 0.5912, mean-pred 0.8326, G1 0.241, G2 0.000.

**Cells tried and not in the main run:** [SET: none so far; list any cell dropped at the gate with its numbers].

## 4. Design

**Arms (10 per cell),** as in synth2: SHARE real edges, SHARE cohort-shuffled edges, SHARE no edges, RGCN, RGAT, GAT, GraphSAGE, LightGBM snapshot, + mean aggregates, + rich aggregates (per relation: count, mean, SD, max, min of each row feature; 9,902 columns on T2).

**Seeds.** Generator seeds 0 to 9 x model seeds 0, 1.

**Fits.** kept cells (2) x 10 arms x 10 x 2 = **400** [SET if a cell is dropped: 200]. Fallback if time runs short: generator seeds 0 to 4 (200 fits), decided before the main run starts and never after a test number.

**Models and settings:** as synth2 addendum §4 (hidden 64, depth 2, fanouts [10, 10], batch 512, AdamW lr 1e-3, weight decay 1e-4, clip 1.0, L1 loss, at most 50 epochs, patience 4, fresh process per fit, B = 10 bases for SHARE, RGCN and RGAT), with one change of implementation: **in T1 and T2, SHARE, RGCN and RGAT use edge-wise layers** (`src/spatial/synth2b_layers.py`) instead of the ported dense layers. The dense layer builds a [directed types, nodes, 64] tensor; on the GPU probe (2026-12-26, before any T1 or T2 model number) it ran out of memory on all four SHARE and RGAT runs (T2 training backward: one 6.22 GiB tensor on an 11.65 GiB card; T1 eval: 7.93 GiB). The edge-wise layers compute the same function from the bases per edge; a test shows outputs, gradients and attention weights equal to the dense layers within 1e-5 (float32) on small graphs with 60 and 200 types. They differ from the dense layers by float rounding only. R0, C1 and N (synth2) used the dense layers; the R = 30 reference column therefore compares the same function under two implementations. GAT and GraphSAGE use one relation and are unchanged. **Parameter counts are not matched (they differ by design)**: SHARE 95,969 and RGAT 146,913 on T1; SHARE 103,969 and RGAT 257,313 on T2 (RGAT's per-relation attention vectors grow with R). RGCN, GAT, GraphSAGE and the other counts: [SET from the probe]. They are reported in the results.

**Device.** One GPU (`--device cuda`, `torch.cuda.set_per_process_memory_fraction(0.75)` is the first CUDA call in every process); LightGBM on the CPU. GPU runs are not bit-reproducible.

## 5. Admissibility gates (validation; [SET])

Gates G1 to G7 as in synth2 (`spatial.synth2b_gates`), validation only, generator seed 0, model seeds 0 and 1. G4 applies to null cells only and synth2b has none. The gates fit SHARE (real, shuffled, none) and LightGBM snapshot only. **No RGAT, RGCN, GAT or GraphSAGE was fitted on a validation split, so no SHARE-versus-RGAT number exists before the test split opens.** A cell that fails a gate is dropped and reported, never re-tuned.

Result **[SET]**: table with oracle, row-oracle, mean-pred, SHARE real, shuffled, none, LGBM snapshot, delta, gates per cell.

delta for a cell = 0.10 x (SHARE no-edge - row-oracle) from this table, as in synth2. It is a constant fixed before the lock and never recomputed from test data: T1 **[SET]**, T2 **[SET]**.

## 6. Comparisons

**Unit and intervals,** as synth2 §6: generator seed (10), model seeds averaged, paired sign-corrected NMAE differences (positive = first arm better), 95% interval with t(0.975, 9) = 2.262, 90% interval with t(0.95, 9) = 1.833, the 20-fit sensitivity row without a label.

**Named contrast (primary), per cell:** SHARE real vs RGAT.

**Family, per cell, Holm within the cell over six:** SHARE real vs SHARE cohort-shuffled; vs SHARE no edges; vs RGCN; vs RGAT; vs LightGBM + mean aggregates; vs LightGBM + rich aggregates. A Holm-across-cells column is printed; no label depends on it.

**Relation-aware vs relation-blind, per cell:** SHARE, RGCN, RGAT against GAT, GraphSAGE (six pairs), Holm within that family.

**Reference column (descriptive only).** The SHARE-minus-RGAT difference and the SHARE-minus-RGCN difference are printed for R = 30 (C1, from the synth2 report), R = 100 and R = 300 in one table. The three points are not pooled and no trend test is registered; the table shows whether the difference moves with R. The C1 numbers are those of the synth2 report; no setting here depends on them.

**Labels,** as synth2 §6: "difference" (Holm-adjusted p < 0.05 and the 95% interval excludes 0), "equivalent within delta" (90% interval strictly inside +-delta of the cell), "no detectable difference" (neither). The word "tie" is not used.

**"SHARE has a use over RGAT" (defined now).** In a cell, SHARE vs RGAT is labelled "difference" with SHARE better and the mean difference exceeds the cell's delta. The report prints SHARE vs RGCN and vs LightGBM + rich aggregates for that cell next to it and states the parameter counts. If no cell qualifies, the report says that in these regimes the shared attention vector gives no measurable advantage over per-relation vectors.

## 7. Hypotheses (written before any T1 or T2 test number exists)

They were written **after** the synth2 test numbers and after the T1 and T2 signal-only numbers; they are not blind predictions. Both directions are stated; the test split decides. **[SET: add the gate-table numbers once known and say the hypotheses were written after them.]**

- **H1, controls.** In T1 and T2 SHARE real beats cohort-shuffled and no edges by more than delta. If H1 fails in a cell, no further claim is made for that cell. There is **no thin null cell**; the synth2 null cell (R = 30) shows the pipeline reports no signal when there is none, but not at R = 100 or 300.
- **H2, main (shared vs per-relation attention).** The SHARE-minus-RGAT difference grows with R: about 0 at R = 30 (observed), positive at R = 100, larger at R = 300, because RGAT's per-relation attention vectors are fitted from fewer rows. **Opposite stated:** if SHARE and RGAT stay equivalent at both R, the shared attention vector has no measurable benefit here. **Also possible:** RGAT is better than SHARE in T1 or T2 (per-relation vectors still help), which is reported as a difference in RGAT's favour.
- **H3, RGCN.** SHARE still beats RGCN in T1 and T2 (at R = 30 it did by +0.0874). Opposite: with thin relations the margin shrinks to equivalence or reverses, which would mean the attention gain in C1 depends on relations being data-rich.
- **H4, aggregates.** LightGBM + rich aggregates degrades with R (the aggregates become sparse per relation and the column count grows), so SHARE beats it by more than at R = 30 (+0.0648). Opposite: the aggregates stay close or win.
- **H5, relation-aware vs blind.** SHARE, RGCN and RGAT beat GAT and GraphSAGE in both cells (the shared feature map hides relation identity from the blind models).

**What the study does not test:** multi-hop propagation (Olist O2, depth 5, is the real-data test), a thin null cell, and any R other than 100 and 300.

## 8. Claim ladder (wording fixed before the numbers)

1. Only if H1 holds in a cell: "The pipeline detects the planted signal in T1 (T2)."
2. Differences are stated as "difference", "equivalent within delta" or "no detectable difference", per cell, with the cell's delta; not pooled across cells and not carried over to real data.
3. A win over RGAT is worded as in §1, including the parameter-count sentence. If SHARE does not beat RGAT, the report says so in those words.

## 9. Exploratory (reported, never promoted)

GAT and GraphSAGE against every other arm; the mechanism figures from saved arrays (attention per relation, SHARE basis coefficients; read-only); the Holm-across-cells column; validation numbers, seconds per fit, peak memory, parameter counts; the reference table across R.

## 10. Time budget (ESTIMATE, [SET] from the probe and gate records)

[SET: hours for 400 fits from `python -m spatial.synth2b_runner batch --plan full --dry-run`; the rich-aggregate arm (9,902 columns on T2) is timed once on the GPU machine before the main run.] The runner pauses at [SET] hours.

## 11. Stop rules

As synth2 addendum §12 (free disk under 30 GB, out-of-memory, a refused start condition, an unusable GPU, a credential request: stop and tell the owner; other fit failures go to `failures.jsonl`, are reported in full and never rerun automatically). **Never start a second batch while one is running.** No setting changes after a test number exists.

## 12. Reporting

Null and negative results are reported in full: numbers and intervals, no claim beyond them. The report lists every cell tried in synth2 and synth2b, including dropped ones (C2, C3, C4u, C4h and any T cell dropped).

## 13. Disclosure

- **Added after seeing the synth2 test results.** The T1 and T2 cells were chosen after the synth2 test numbers were known, in particular SHARE equivalent to RGAT in R0 and C1. This is a post-hoc extension, motivated by those numbers. It is not a pre-registered part of synth2.
- R = 100 and R = 300 were chosen by the study owner on 2026-12-26, before any T1 or T2 model number and before the probe. They were not tuned; no other R was tried.
- `synth2.py` changed after `0c7dc8f` (§2). Six expected values in `tests/test_synth2.py` and two in `tests/test_synth2_runner.py` that listed the old cell set were extended to include T1 and T2; no assertion about R0, C1 or N was loosened.
- The gates fitted SHARE and LightGBM only; the hypotheses were written after the signal-only numbers [SET: and after the gate numbers].
- RGAT has more parameters than SHARE in these cells (§4).
- The dense layers ran out of memory on the GPU at R = 100 and R = 300 (probe, before any T1 or T2 model number); T1 and T2 use edge-wise layers (§4). No setting other than that implementation changed.
- GPU runs are not bit-reproducible.
- Synthetic data is supporting evidence about what the encoders can represent. It is not evidence about real data, where SHARE has not beaten its controls (Stage A, AdventureWorks task A, SCG closed at the gate).

## 14. Before locking (owner)

1. The gates have run; fill every [SET] (gate table, delta per kept cell, probe numbers, time budget, the code commit line).
2. The locked main runner and analysis for synth2b exist; the main runner must use the same edge-wise hook as the gate runner for SHARE, RGCN and RGAT, or T1 and T2 run out of memory again (they do not yet: `synth2b_runner.py` only lists the 400-fit design) and are committed together with `DELTA` and the kept-cell list; that commit is X.
3. Copy the final text to `prereg/addendum_synth2b.md`, commit it, then write `prereg/LOCK_synth2b` with the sha256 of the committed file. Both are the owner's.
4. Bring the commits to the GPU machine (git bundle) and start the main run only from a clean clone, after the Olist run has finished.
