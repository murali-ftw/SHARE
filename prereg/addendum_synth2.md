# Synth2 study: pre-registration addendum

Status: **binding once this file is committed as `prereg/addendum_synth2.md` and its sha256 is written to `prereg/LOCK_synth2` by the owner.** Until then the synth2 test split stays closed in code (`spatial.lock.SYNTH2`). Full design, gate table and design review: `docs/synth2/spec.md` (committed in the code commit below).

Drafted 2026-12-26 in SHARE4 (branch `synth2`). Every number below comes from the **validation** split or from signal-only checks on simulated noise. No synth2 test label has been computed and no fit other than the 32 validation gate fits has been run.

---

## 1. Question

Study scope: this tests the spatial (graph) encoder only, and it is a capability demonstration, not a superiority claim. The planted study found that SHARE does not beat RGCN when the target is a per-relation mean. This study asks the converse: in a regime built to contain the mechanism SHARE has (one shared attention vector scoring relation-transformed messages, softmax across all neighbours of all relations), does SHARE beat RGCN, RGAT and the relation-blind models? Wording for any win, fixed now: "SHARE beat X in a regime built to contain the mechanism it uses. This shows capability, not general superiority." Cells where SHARE does not win are reported in full.

## 2. Code state and start rule

- Code commit X (generator, runner, gates, analysis, `DELTA`, `FULL_CELLS`) is the commit named on the next line:

Code commit: 0c7dc8fe7d9f92d498b2ace88cad0de7979eac50

- The run starts only if the git tree is clean, HEAD is X or a descendant of X, and `git diff --name-only X..HEAD` lists only paths under `prereg/`. The runner reads X from the line above (it occurs exactly once, at the start of a line) and writes `git_commit`, `code_commit` and this file's sha256 into every record. The main run is started from a real git clone of X on the GPU machine, so these checks run unchanged there. A record whose version is "unknown", "dirty" or from a `COMMIT` file is refused.
- `planted.py` and the planted_* files are not edited. `train.py` is not edited.
- Environment: `requirements.lock`; device, torch and CUDA versions are in every record.

## 3. Data: the generator (frozen at X)

`src/spatial/synth2.py`. Same scaffold as the planted study: 2,500 nodes, 300,000 relation rows, R = 30 relations (60 directed edge types), 8 features per row, nodes carry one constant column, rows x = z[node, r] + N(0, I), times on a 10-day grid from day 100 to 1000, train seed times days 100 to 700 every 100 days, validation seed time day 800, test seed time day 900, label window 100 days, shared feature map on in every cell. Relation directions u_r come from the planted `shared` regime (K = 3 patterns). **New RNG key 20261226**; the key includes the cell index and the generator seed, so the cell order is part of the key and is never changed. Generator seeds 0 to 9 are new graphs.

Extra draws per generator seed: a relevance vector v and a junk vector w (unit vectors in R^8). For row j of relation r(j): p_j = u_r(j) · x_j, q_j = v · x_j, junk_j = 1 if w · x_j exceeds the 0.45 quantile of w · x over all rows (55% junk). S_i(t) is the set of rows of node i with time <= t.

**Cells in the main run (3), all shared map on:**

| id | rows per relation | signal y_sig(i, t) before scaling |
|---|---|---|
| R0 reference | heavy (largest/smallest = 50) | sum_r s_r × mean of p_j over S_ir (the planted per-relation-mean rule, on new graphs) |
| C1 needle | uniform | mean of p_j over the 2 rows of S_i with the highest q_j (0 if fewer than 2 rows) |
| N null | heavy | 0 (y = noise) |

y_sig is divided by its SD on train day 700 only. Noise is N(0, (1 − RHO)/RHO) with RHO = 0.5, so the oracle explains half the variance. Constants (beta = 1.0, the 0.45 quantile, K = 2, RHO = 0.5) are fixed and were never tuned to a model result.

**Cells tried and not in the main run (all reported):** C3 (dropped before the gate: design flaw, its relation weights are constant row shares n_r/N that RGCN absorbs; signal-only G1 0.114, G2 0.029), C4u and C4h (soft attention; dropped before the gate: after the one allowed revision G1 0.185 and 0.180, needs >= 0.20; C4h G2 0.015), C2 (noisy neighbours; **dropped at the validation gate: G5 0.488, needs >= 0.5**; none 0.9075, SHARE real 0.7764, shuffled 0.8770, row-oracle 0.6390; it passed G1, G2, G3, G6 and G7). C2, C3, C4u and C4h stay in the generator so that no RNG key moves; the runner refuses to fit them.

## 4. Design

**Arms (10 per cell).** SHARE real edges, SHARE cohort-shuffled edges, SHARE no edges, RGCN, RGAT, GAT, GraphSAGE, LightGBM snapshot, LightGBM snapshot + mean aggregates, LightGBM snapshot + rich aggregates (per relation: count, mean, SD, max, min of each row feature). The shuffle and no-edge controls are SHARE only.

**Seeds.** Generator seeds 0 to 9 × model seeds 0, 1.

**Fits.** 3 cells × 10 arms × 10 × 2 = **600**. Fallback if time runs short: generator seeds 0 to 4 (300 fits); it is decided before the main run starts and never after a test number.

**Models and settings.** As in the planted addendum §5, unchanged: hidden 64, depth 2, fanouts [10, 10], batch 512, AdamW lr 1e-3, weight decay 1e-4, gradient clip 1.0, L1 loss, at most 50 epochs, patience 4, fresh process per fit. SHARE: W_r = sum_b a_rb V_b with B = 10, one attention vector, softmax across all incoming neighbours of all relations. RGCN: the same B = 10 bases, no attention, per-relation mean. RGAT: the same bases, per-relation attention vectors, softmax across relations. GAT and GraphSAGE: one weight matrix, relations collapsed. Parameter counts are not matched; they are reported.

**Device.** Graph fits on one GPU (`--device cuda`, `torch.cuda.set_per_process_memory_fraction(0.75)` is the first CUDA call in every process); LightGBM on the CPU. GPU runs are not bit-reproducible; a rerun gives slightly different numbers.

## 5. Admissibility gates (validation; done; the generator is not tuned to them)

Gates G1 to G7 are those of `spatial.planted_gates`, copied with their thresholds (listed in `docs/synth2/spec.md`). Result (generator seed 0, model seeds 0 and 1, GPU, 2026-12-26; validation NMAE; lower is better):

| cell | oracle | row-oracle | mean-pred | SHARE real | shuffled | none | LGBM snapshot | δ | gates |
|---|---|---|---|---|---|---|---|---|---|
| R0 | 0.6231 | 0.6233 | 0.9025 | 0.6988 | 0.8750 | 0.9025 | 0.9027 | 0.0279 | all pass |
| C1 | 0.6036 | 0.6034 | 0.8419 | 0.7093 | 0.8343 | 0.8419 | 0.8419 | 0.0238 | all pass |
| N | 0.7997 | 0.7997 | 0.7997 | 0.7997 | 0.7996 | 0.7997 | 0.7996 | 0.0238 | all pass |

δ for a signal cell = 0.10 × (SHARE no-edge − row-oracle); the null cell uses the smallest signal δ. The gates are read on one generator seed, so they say the cells are measurable, not what the main run will find.

## 6. Comparisons

**Unit and intervals.** The unit of replication is the generator seed (10). Per arm and cell, average the 2 model seeds, then take the paired difference per generator seed, sign-corrected so positive means the first arm is better (lower NMAE). 95% interval mean ± t(0.975, 9) × SD / √10 with t = 2.262; 90% interval for equivalence with t(0.95, 9) = 1.833. A sensitivity row on the 20 (generator × model seed) fits is reported beside it, without a label.

**Families, per signal cell (R0, C1), Holm within the cell over six:** SHARE real vs SHARE cohort-shuffled; vs SHARE no edges; vs RGCN; vs RGAT; vs LightGBM + mean aggregates; vs LightGBM + rich aggregates. A second Holm column across the two signal cells is printed; no label depends on it.

**Relation-aware vs relation-blind, per signal cell:** SHARE, RGCN, RGAT against GAT, GraphSAGE (six pairs), Holm within that family, reported as one named contrast.

**Null cell (N):** equivalence of every other arm to SHARE no edges within ±δ_N, unadjusted; no "difference" label.

**Fixed margins δ (constants from §5; never recomputed from test data):** R0 0.0279; C1 0.0238; N 0.0238.

**Labels.** "Difference" (direction given): Holm-adjusted p < 0.05 and the 95% interval excludes 0. "Equivalent within δ": the 90% interval lies strictly inside ±δ_cell. "No detectable difference": neither; this does not show that the two perform the same. The word "tie" is not used.

**"SHARE has a use" (defined now).** In a signal cell, SHARE vs RGCN is labelled "difference" with SHARE better and the mean difference exceeds δ. Next to every such finding the report prints SHARE vs LightGBM + rich aggregates for that cell. Unless SHARE beat the rich aggregates, the claim is worded "SHARE beat the graph baselines", and a graph baseline SHARE did not beat is named. If no cell qualifies, the report says SHARE has no use in these regimes.

## 7. Hypotheses (written before any test number exists)

They come from what each model can represent given the generator. **They were written after we had seen the validation numbers of the gate fits (§5) and the signal-only design-review numbers**, so they are not blind predictions. Both directions are stated; the test split decides.

- **H1, controls.** In R0 and C1 SHARE real beats cohort-shuffled and no edges by more than δ. In N every arm is equivalent to no edges within ±δ_N. If H1 fails, no further claim is made. Validation: real 0.6988 / 0.7093 against shuffled 0.8750 / 0.8343 and none 0.9025 / 0.8419.
- **H2, R0 (reference).** RGCN better than SHARE (the planted result on new graphs); SHARE equivalent to RGAT within δ. The opposite is possible: if SHARE is better than or equivalent to RGCN, the planted explanation (RGCN's per-relation mean matches the target form) is wrong.
- **H3, C1 (needle).** SHARE and RGAT beat RGCN, because the target is the mean of the two rows with the highest relevance q, which attention can score and a per-relation mean cannot. GAT and GraphSAGE fail (the shared map hides relation identity). **Opposite stated:** if SHARE and RGAT do not beat RGCN, attention is not what helps in this regime. Validation: SHARE real reaches 0.7093 against row-oracle 0.6034; it recovers 56% of the learnable gap (G5 0.556).
- **H4, aggregates.** LightGBM + mean aggregates is expected to fail C1 and be competitive in R0. LightGBM + rich aggregates is expected to recover part of C1 (max and SD carry some of the needle structure) but it cannot rank rows by the shared relevance vector; no direction is claimed for SHARE against it and any outcome other than a win is reported as is.
- **H5, blind vs aware, shared map.** SHARE, RGCN and RGAT beat GAT and GraphSAGE in R0 and C1 (as in the planted study).
- **H6, N.** Every arm equivalent to no edges.

**What the study does not test:** C2 (noisy neighbours) has no test result (dropped at the gate); the attention prediction therefore rests on C1 alone. Whether the shared attention vector helps over per-relation vectors (SHARE vs RGAT) is tested here only in R0 and C1; the cell built for that difference is planned in §9.

## 8. Claim ladder (wording fixed before the numbers)

1. Only if H1 holds: "The pipeline detects the planted signal in R0 and C1 and reports none in N."
2. Differences between encoders are stated as "difference", "equivalent within δ" or "no detectable difference", per cell, with the cell's δ. They are not pooled across cells, and the result is not carried over to real data.
3. A win is worded as in §1 and against the graph baselines as in §6. If SHARE does not beat RGCN or RGAT, the report says so in those words.

## 9. Planned follow-up (synth2b; not part of this lock)

After the synth2 main run, a "many thin relations" cell (shared relevance direction, few rows per relation) tests the one structural difference between SHARE and RGAT (one shared attention vector against one per relation). It gets its own addendum (`prereg/addendum_synth2b.md`) and lock (`prereg/LOCK_synth2b`) before its test split opens, on new graphs, and is labelled as added after seeing the synth2 results. No setting here changes because of it. Every cell tried in synth2 and synth2b is reported, including C2, C3, C4u and C4h.

## 10. Exploratory (reported, never promoted)

GAT and GraphSAGE against every other arm; the mechanism figures the analysis draws from saved arrays (attention per relation, SHARE basis coefficients; read-only, no effect on any fit); Holm-across-cells column; validation numbers, seconds per fit, peak memory, parameter counts.

## 11. Time budget (ESTIMATE)

About 4 hours on the GPU machine for 600 fits (from the planted run's seconds per fit: SHARE 32 to 37 s, RGAT 37 s, RGCN 12 s, GAT and GraphSAGE 11 s; the rich-aggregate arm is a guess); about 2 hours for the 300-fit fallback. The runner pauses at 10 hours.

## 12. Stop rules

As planted addendum §12: the run stops and the owner is told on free disk under 30 GB, a host or GPU out-of-memory error, a refused start condition (lock, clean tree, version, another batch running), an unusable GPU, or any request for a credential. Any other fit failure goes to `failures.jsonl`, the run continues, and the failure is reported in full; a failed fit is never rerun automatically or with different settings. The report is marked INCOMPLETE while any failed fit has no record. **Never start a second batch while one is running.** No setting changes after a test number exists. A bug found after that is fixed, reported, and every affected fit is rerun, with both shown.

## 13. Reporting

Null and negative results are reported in full: numbers and intervals, no claim beyond them.

## 14. Disclosure

- Design review before any gate (signal and simulated noise only; no labels, no fits): C3 dropped as a design flaw; the scale rule changed to the SD on train day 700; C4h skew set to 20:1; one revision allowed, after which C4u and C4h failed G1 and were dropped. Numbers in `docs/synth2/spec.md`.
- C2 was dropped at the validation gate by the rule fixed before it (G5 0.488), 0.012 short of the threshold, on one generator seed and two model seeds. It was not re-tuned or re-gated.
- The hypotheses in §7 were written after the gate numbers of §5 were seen.
- GPU runs are not bit-reproducible.
- Synthetic data is supporting evidence about what the encoders can represent. It is not evidence about real data, where SHARE has not beaten its controls (Stage A, AdventureWorks task A, SCG closed at the gate).

## 15. Before locking (owner)

1. Read §6 and §7 once more.
2. Copy is already at `prereg/addendum_synth2.md`: commit it, then write `prereg/LOCK_synth2` with the sha256 of the committed file. Both are the owner's.
3. Bring the commit to the GPU machine (git bundle), then start the main run only from a clean clone.
