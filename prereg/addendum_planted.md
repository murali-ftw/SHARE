# Planted-graph study: pre-registration addendum

Status: **binding once this file is committed as `prereg/addendum_planted.md` and its sha256 is written to `prereg/LOCK_planted` by the owner.** Until then the planted test split stays closed in code (`spatial.lock.PLANTED`). Copied from `docs/synth/addendum_planted_DRAFT.md` (committed in X) with three changes: this status line, the code-commit line in section 2, and the generator wording in section 3.

Drafted 2026-12-25 in SHARE4 (branch `final`). **This is a fresh draft.** The earlier planted draft (`prereg/addendum_planted.md` in the `planted` worktree, with predictions P1 to P5) was never committed and is not on disk, so nothing here is copied from it. Where the earlier overnight report summarises a rule (`reports/overnight_status.md`), that is said below.

Every number below comes from the **validation** split or from fit timing and memory. No planted test label has been computed. The earlier open items were settled on 2026-12-25; none is open now except setting X (section 2).

---

## 1. Question

Study scope: this tests the spatial (graph) encoder only. On planted graphs where the true rule is known:

1. Can the pipeline detect a graph effect when one exists, and report none when none exists? (Positive and null control.)
2. Does a relation-aware encoder (SHARE, RGCN, RGAT) differ from a relation-blind one (GAT, GraphSAGE)?
3. Do SHARE, RGCN and RGAT differ from each other, in either direction?

A tie is a valid result. Planted data is supporting evidence about what the encoders can represent. It is not evidence about real data, where SHARE has not beaten its controls (Stage A, AdventureWorks task A, SCG closed at the gate).

## 2. Code state and start rule

- Code commit X (the runner, the analysis and the generator) is the commit named on the next line:

Code commit: 263878e8af9f3298a90cdf1bf57ae9c29e8312c1

- The run starts only if the git tree is clean, HEAD is X or a descendant of X, and `git diff --name-only X..HEAD` lists only paths under `prereg/`. The runner reads X from the line above (it must occur exactly once, at the start of a line) and writes `git_commit`, `code_commit` and this file's sha256 into every record.
- The validation runs on the GPU machine had no `.git` and used a `COMMIT` file. **The main run does not:** it is started from a real git clone of the pinned commit on the GPU machine (made from a `git bundle`), so the lock, clean-tree and ancestor checks above run unchanged there. A record whose version is "unknown", "dirty" or from a `COMMIT` file is refused.
- Environment: `requirements.lock` (torch 2.15.0+cu132, Python 3.12.3 on the GPU machine). Device and CUDA versions are in every record.

## 3. Data: the generator (frozen)

Generator: `src/spatial/planted.py`, frozen at the code commit X of section 2. One synthetic database per cell and generator seed, built with RelBench's own classes.

- 2,500 nodes, 300,000 relation rows, R = 30 relations (60 directed edge types), 8 features per row. Nodes carry one constant column and nothing else.
- Relation rows: x = z[node, r] + noise, with z a latent vector per (node, relation).
- Target: y = sum over relations of s_r × (u_r · mean of the node's rows in relation r) + noise, with the noise set so that the oracle explains half the target variance.
- Regimes: `shared` (the u_r are mixtures of 3 common patterns), `distinct` (independent u_r), `null` (s_r = 0).
- Row counts per relation: `uniform`, or `heavy` (largest/smallest = 50).
- Times: rows on a 10-day grid from day 100 to day 1000. Training seed times are days 100 to 700 every 100 days, validation seed time day 800, test seed time day 900, label window 100 days. Every node is a seed at each time (2,500 per time; row counts to be verified by the check step).
- **Generator change log (one change):** on 2026-12-23 the per-node noise features were removed (found in review: they let tree models identify nodes). It was not made to pass a gate, and rows, directions, scales and targets are bit-identical to before. **After that change the generator is not changed again, whatever any result shows** (anti-tuning rule).

## 4. Design

**Cells (7).** Gates and fits use generator seeds 0, 1, 2 in the main run.

| # | Cell | Shared feature map |
|---|---|---|
| 1 | uniform, shared | on |
| 2 | uniform, distinct | on |
| 3 | heavy, shared | on |
| 4 | heavy, distinct | on |
| 5 | heavy, null | on |
| 6 | heavy, shared | **off** |
| 7 | heavy, distinct | **off** |

The shared feature map gives every table except the seed table one Linear, embedding set and bias. With it, a model cannot tell relations apart from the row features, so relation identity can only come from the model's own relation-specific weights. Cells 1 to 5 use it. Cells 6 and 7 use one map per table (the Stage A encoder), where table identity hands relation identity to every model, blind ones included.

**Arms (9 per cell).** SHARE real edges, SHARE cohort-shuffled edges, SHARE no edges, RGCN, RGAT, GAT, GraphSAGE, LightGBM snapshot, LightGBM snapshot + neighbour aggregates. The shuffle and no-edge controls are run for SHARE only.

**Seeds.** Generator seeds 0, 1, 2 × model seeds 0, 1.

**Fits.** 7 cells × 9 arms × 3 × 2 = **378**. LightGBM does not use the map, so its cell 6 and 7 fits repeat cells 3 and 4 with the same data. They stay in the count so the grid is complete (settled 2026-12-25: 378 fits).

## 5. Models and settings

Identical settings for every graph model (`spatial.train.SETTINGS`, depth 2): hidden 64; AdamW, learning rate 1e-3, weight decay 1e-4, gradient clip 1.0; L1 loss; at most 50 epochs, early stopping on validation with patience 4, best-validation checkpoint evaluated; batch 512; fanouts [10, 10]; fresh process per fit.

- **SHARE:** W_r = sum over b of a_rb V_b, B = 10; one relation-blind attention vector; softmax over all incoming neighbours across relations.
- **RGCN:** the **same B = 10 bases**; no attention; each relation's neighbours are averaged separately (1/|N_r(i)|), then summed over relations.
- **RGAT:** the same B = 10 bases; per-relation additive attention; softmax over all incoming neighbours across relations (ARGAT).
- **GAT:** one free weight matrix, one attention vector, relations collapsed. **GraphSAGE:** one free matrix, mean over all neighbours.
- Parameter counts are not matched. They are reported, not adjusted.

(Correction recorded 2026-12-25: an earlier note in the working conversation said RGCN has a full weight matrix per relation. It does not; `ports/tshare_l2.py`, `RGCNLayer`, builds W_r from the same bases.)

**Device and reproducibility.** Graph fits run on one GPU (`--device cuda`, `torch.cuda.set_per_process_memory_fraction(0.75)` as the first CUDA call in every process); LightGBM runs on the CPU. All graph arms use the same device. **GPU runs are not bit-reproducible** (`index_reduce` has no deterministic implementation; PyTorch warns of it at every fit). A rerun gives slightly different numbers. The records hold device, torch and CUDA versions.

## 6. Admissibility gates (validation; done; the generator is not tuned to them)

Gates G1 to G7 are defined in `reports/planted_gates.md` and `spatial.planted_gates`. Refit on the final generator (`gates2`, generator seed 0, model seeds 0, 1, GPU, 2026-12-25):

| cell | oracle | mean-pred | SHARE real | shuffled | none | LGBM snapshot | δ | gates |
|---|---|---|---|---|---|---|---|---|
| uniform shared | 0.5710 | 0.8663 | 0.6585 | 0.8080 | 0.8665 | 0.8665 | 0.0296 | all pass |
| uniform distinct | 0.5652 | 0.8746 | 0.6653 | 0.8099 | 0.8746 | 0.8746 | 0.0309 | all pass |
| heavy shared | 0.5701 | 0.9279 | 0.6660 | 0.8376 | 0.9278 | 0.9279 | 0.0357 | all pass |
| heavy distinct | 0.5542 | 0.8971 | 0.6624 | 0.8272 | 0.8972 | 0.8972 | 0.0342 | all pass |
| heavy null | 0.7882 | 0.7883 | 0.7880 | 0.7880 | 0.7883 | 0.7883 | 0.0296 | all pass |

(NMAE; lower is better. Thinnest margin: heavy distinct, smallest detectable difference 0.0207 against δ = 0.0342.) δ for a signal cell = 0.10 × (SHARE no-edge − row-oracle). **Null-cell rule:** the null cell uses the smallest δ among the four signal cells (0.0296 here; the rule, not the number, is what is pre-registered). G7 (no node identity): LightGBM with no edges equals predict-the-mean in every cell, so a model cannot read a node's target from its identity.

## 7. Comparisons

**Unit and intervals (settled 2026-12-25).** The unit of replication is the **generator seed** (3). Per arm and cell, average the 2 model seeds, then take the paired difference per generator seed, sign-corrected so positive means the first arm is better (lower NMAE). The interval is mean ± t(0.975, 2) × SD / √3, with t = 4.303. The 90% interval for equivalence uses t(0.95, 2) = 2.920. The 6-fit (generator × model seed) interval is reported beside it as a sensitivity row. The G6 smallest-detectable-difference check assumed 6 independent units, which is optimistic, because the two model seeds share one generated graph. The entity bootstrap of Stage A is **not used** here (the generator seed, not the test-node sample, is the source of replication). Both are changes from Stage A.

**Primary comparisons, per cell (test NMAE).**

Cells 1 to 4 (signal, shared map on), Holm within the cell over five:
1. SHARE real vs SHARE cohort-shuffled
2. SHARE real vs SHARE no edges
3. SHARE vs RGCN
4. SHARE vs RGAT
5. SHARE vs LightGBM snapshot + aggregates

Cell 5 (null): each of the eight other arms against SHARE no edges; the question is equivalence within ±δ_null, not difference.

Cells 6 and 7 (shared map off): relation-aware (SHARE, RGCN, RGAT) against relation-blind (GAT, GraphSAGE), six pairs per cell, equivalence within the cell's δ.

**Relation-aware vs relation-blind with the shared map (cells 1 to 4),** six pairs per cell: SHARE, RGCN, RGAT against GAT, GraphSAGE. Reported as one named contrast, labelled in the same way. Holm's step-down (family-wise level 0.05) is applied separately within each of these families: (a) the five primary comparisons of each signal cell (cells 1 to 4); (b) the six relation-aware vs relation-blind pairs of each of cells 1 to 4. Equivalence labels (null cell, cells 6 and 7, and wherever "equivalent" is reported) are per comparison and unadjusted, as in Stage A. The earlier draft's family sizes are not on disk and are not carried over.

**Fixed margins δ (constants, from the validation gate table in §6; never recomputed from test data):** cell 1 0.0296; cell 2 0.0309; cell 3 0.0357; cell 4 0.0342; cell 5 (null) 0.0296 (smallest signal δ); cell 6 as cell 3 (0.0357); cell 7 as cell 4 (0.0342). The same δ applies to all three generator seeds of a cell.

**Labels** (unchanged from Stage A and AdventureWorks):
- **Difference** (direction given): Holm-adjusted p < 0.05 and the 95% interval excludes 0.
- **Equivalent:** the 90% interval lies strictly inside ±δ_cell.
- **No detectable difference:** neither. The data cannot separate the arms. This is never read as equivalence.
- In the equivalence-only families (cell 5, and cells 6 and 7) there is no Holm family and no "difference" label. The labels are "equivalent" or "equivalence not shown".

## 8. Hypotheses (written before any test number exists)

All hypotheses come from what each model can represent given the generator. **They were written after we had seen the validation numbers of the gate, probe and diag2 fits**, so they are not blind predictions. They are fixed now, in both directions, and the test split decides them.

- **H1, positive and null control.** In cells 1 to 4, SHARE real beats cohort-shuffled and no-edges by more than δ. In cell 5 every arm is equivalent to no edges within ±δ_null. If H1 fails, no further planted claim is made.
- **H2, relation-aware vs relation-blind, shared map (cells 1 to 4).** Relation-blind models use one weight matrix for all relations, and with the shared map they cannot tell relations apart. Expected: SHARE, RGCN and RGAT beat GAT and GraphSAGE. Validation (diag2, distinct cells): blind models scored 0.87 to 0.89, at the no-edge level, against 0.59 to 0.67 for the aware models.
- **H3, relation-aware vs relation-blind, map off (cells 6, 7).** Table identity hands relation identity to blind models. Expected: equivalent. Validation: GAT 0.64, GraphSAGE 0.64, SHARE 0.64 (heavy distinct).
- **H4, SHARE vs RGCN.** The target is a sum of per-relation means. RGCN averages within each relation, which matches that form. SHARE's softmax runs across all relations at once, so a relation's weight depends on how many neighbours it has. Expected: RGCN better than SHARE in the signal cells. Validation (distinct cells, shared map): RGCN 0.597 / 0.589 against SHARE 0.665 / 0.662. **The opposite outcome is also stated:** if SHARE is better than or equivalent to RGCN, the aggregation-form explanation is wrong.
- **H5, SHARE vs RGAT.** Both use the same bases and an across-relation softmax. Expected: equivalent (Stage A found the same on rel-trial). A difference in either direction is possible and would be reported.
- **H6, SHARE vs LightGBM + aggregates.** The aggregates are one-hop per-relation means. Expected: LightGBM competitive. No direction is claimed.
- **H7, skew (exploratory, 3 generator seeds only).** The earlier idea that attention helps when relation row counts are skewed predicts SHARE − RGCN less negative in heavy cells than in uniform cells. Validation shows no sign of it (RGCN lead 0.068 uniform, 0.074 heavy). Reported, never promoted. Heavy and uniform cells are different generated graphs, so they are **not paired by seed number**: the report lists the three per-generator-seed gaps on each side and their means, with no p-value.

**What this study does not test:** the number of basis matrices (all three relation-aware models share B = 10; the Stage A sweep found it flat) and whether SHARE helps on real data.

## 9. Claim ladder (wording fixed before the numbers)

1. Only if H1 holds: "The pipeline detects planted relation signal and reports none where there is none."
2. Differences between encoders are stated as "difference", "equivalent" or "no detectable difference", per cell, with the cell's δ. They are not pooled across cells, and the planted result is not carried over to real data.
3. If SHARE does not beat RGCN or RGAT, the report says so in those words. No claim of the form "SHARE works" follows from planted data.

## 10. Exploratory (reported, never promoted)

- GAT and GraphSAGE against every other arm; skew (H7); regime (shared vs distinct) differences.
- **Mechanism figure (settled 2026-12-25: yes):** for SHARE and RGAT fits, per-relation attention summaries over the **validation** seeds, and for SHARE the relation-to-basis coefficients (60 directed edge types × 10 bases, per layer), saved after training. Read-only, no effect on any fit. It shows whether the learned relation weights recover the planted structure. Labelled exploratory. The saving code and a descriptive figure (mean attention per directed edge type, and the coefficient heatmap) are drawn by the analysis from the saved arrays, in the pinned commit, with a test. The figure is not compared with the planted weights.
- Validation numbers, seconds per epoch, peak memory, parameter counts.

## 11. Time budget (ESTIMATE)

On the GPU machine (probe, one cell, seed 0): SHARE 37 s, RGAT 41 s, RGCN 17 s, SHARE shuffled 72 s, GAT 11 s, GraphSAGE 8 s; peak GPU memory 2.34 GB (the cap is 8.73 GiB, 0.75 of the 11.65 GiB torch reports), host RAM 1.9 GB. Whole design: about 2 to 2.5 hours typical, about 5 hours upper bound. The same design took 7.4 hours typical and about 15 hours upper bound on the Mac CPU (`reports/planted_stop.md`).

## 12. Stop rules

**The run stops** (and the owner is told) on: free disk under 30 GB, a host or GPU out-of-memory error, a refused start condition (lock, clean tree, version, another batch running), an unusable GPU, and any request for a credential. **Any other fit failure** is written to `failures.jsonl`, the run continues, and the failure is reported in full. Fits run one per process and resume per fit (a record is reused only if its code commit and addendum sha256 match). A failed fit is never rerun automatically or with different settings. It may be rerun only by the owner, with the same configuration, after `planted_main --reopen <key>`, which moves the failure to the append-only `failures_reopened.jsonl`. The report lists every failure, whether it was reopened, and the result of the rerun, and it is marked INCOMPLETE while any failed fit has no record. **Never start a second batch while one is running** (see §14). No setting changes after a test number exists. A bug found after that is fixed, reported, and every affected fit is rerun, with both the record of the bug and the reruns shown.

## 13. Reporting

Null and negative results are reported in full: numbers and intervals, no claim beyond them.

## 14. Disclosure

- The gate, probe and diag2 validation numbers (§6, §8) were seen by the owner and by Claude before this draft. The hypotheses in §8 were written after that.
- On 2026-12-25 the diag2 batch was started twice by accident. One fit (`R30_uniform_distinct_g0__share__real__s1__map0`) hit a CUDA out-of-memory error because another process held 8.5 GB, and its record was rewritten. All of this is validation-only exploratory data and it does not touch the main run. The locked runner refuses to start while another batch is running (settled 2026-12-25).
- GPU runs are not bit-reproducible (§5).
- Planted data is a development control. HADES v1 and v2 are circular development sets and stay appendix-only.

## 15. Before locking (owner)

1. All earlier **[CHOOSE]** items were settled on 2026-12-25 (unit and intervals, families, 378 fits, mechanism figure, double-start guard); read §7 and §8 once more before locking.
2. The locked runner, analysis and tests are committed, `plan("full")` exists in `planted_runner` (today `TYPICAL_HOURS` names it but `plan()` does not define it), and X is set in §2.
3. Copy this file to `prereg/addendum_planted.md`, commit it, and write `prereg/LOCK_planted` with the sha256 of the committed file. Both are the owner's.
