# Stage A pre-registration addendum: DRAFT

Status: **draft for the study owner to edit.** It is not binding until it is copied to `prereg/addendum.md`, committed, and its sha256 written to `prereg/LOCK`. Code (`spatial.lock`) refuses every test-split read until then.

Drafted 2026-12-22 from the state of branch `testing`. Every number below is from the **validation** split. No test label has been read and no test metric computed.

No open **[CHOOSE]** items remain; every proposal in this draft reflects a decision by the owner (2026-12-22).

---

## 1. Question

On rel-trial, does SHARE (shared-basis, relation-blind attention) differ from RGCN and RGAT when the data, features, sampler and training settings are identical? Each task gets its own answer. Results are not pooled across tasks.

## 2. Data

- Dataset: RelBench **rel-trial**. It is loaded with `relbench.load_dataset("stanford-star/relbench-v1/rel-trial")` from RelBench **3.1.0**, Hub snapshot `21d7284df2a9621c71f21bc4a1a30b7e8effb8dd`. The prompt's "RelBench v1" is the dataset collection id; the installed package is 3.1.0 (`reports/schema.md`).
- Database: `ds.get_db()` with default arguments, so rows after the test timestamp are removed. The schema has 15 tables and 15 foreign keys, which give 30 directed edge types (each FK forward and reverse).
- Splits are RelBench's own: val_timestamp 2020-01-01, test_timestamp 2021-01-01.
- Licence: ClinicalTrials.gov terms of use (US Government data; attribution required). RelBench contributions are under CDLA-Permissive-2.0.
- Environment: `requirements.lock` (Python 3.11.15, torch 2.15.0, torch_geometric 2.8.1, lightgbm 4.7.0). CPU only, macOS, 24 GiB RAM, 14 CPUs, 8 torch threads.
- Code state (pinned): the code commit X is

Code commit: c40d7719cd644e15b60002f5d4890dc0613ab11f

  Phase 8 runs only when all of the following hold:
  - the git tree is clean: `git status --porcelain` is empty for the whole tree, so no tracked change and no untracked file; ignored paths such as `runs/` and `data/` are not counted;
  - HEAD is X or a descendant of X;
  - `git diff --name-only X..HEAD` lists only paths under `prereg/`.

  X contains both the runner (`src/spatial/runner.py`) and the analysis that produces the results from the runner's records (`src/spatial/analysis.py`, section 12). Neither can change after locking without breaking this rule.

  The runner:
  - reads X from the line above, which must appear exactly once in this file, starting at the beginning of a line, in the form `Code commit: <40-hex sha>`;
  - checks these conditions and the test lock before it starts, and again in every fit process before any data is read, and refuses otherwise;
  - writes HEAD (`git_commit`), X (`code_commit`) and this file's sha256 (`addendum_sha256`) into every record.

  The rule is tested in `tests/test_runner.py`. The analysis is tested on synthetic records only in `tests/test_analysis.py`: an obvious difference in each direction, no difference, an equivalent pair, and single-class bootstrap resamples. It reads test labels only through the lock.

## 3. Tasks and metrics

| Task | Type | Entity | Train / val / test rows | Official metric | Better |
|---|---|---|---|---|---|
| study-outcome | binary classification | studies | 11,994 / 960 / 825 | roc_auc | higher |
| study-adverse | regression | studies | 43,335 / 3,596 / 3,098 | nmae (MAE / train-label std) | lower |

Metrics are computed by `task.evaluate` with the target table passed explicitly. For binary labels stored as `'t'`/`'f'` strings, the code maps them to 1/0 and raises an error on any other value.

**Planned extension, not part of Stage A:** site-success and eligibilities-adult. In Stage A they were used only to time 3 epochs of SHARE (seed 0, validation, no metric recorded; `reports/feasibility.md`, `reports/gates_depth3.md`). Neither task has been gated (no G3), and no result on them is pre-registered here. Running them would need a new gate and a new addendum.

Depth-3 timings (SHARE, seed 0, fanout [10, 10, 10], batch 512):

| Task | Seconds per epoch | Batches per epoch | Peak RSS (GB) | One SHARE fit, 50-epoch upper bound |
|---|---|---|---|---|
| site-success | 74.3 | 296 | 12.20 | 61.9 min |
| eligibilities-adult | 26.7 | 459 | 8.40 | 22.2 min |

Cost note (ESTIMATE): the §11 design (75 graph fits per task) would take about 14.5 h typical and 55.0 h upper bound on site-success, and 5.2 h typical and 19.8 h upper bound on eligibilities-adult, on this Mac. These numbers scale study-adverse's per-configuration times by the ratio of SHARE's seconds per epoch (74.3 / 33.9 and 26.7 / 33.9). The scaling assumes the same epochs-to-stop and the same per-model time ratios as study-adverse, and neither has been measured on these tasks.

## 4. Feature encoder (identical for every model)

`spatial.features`, as specified in `reports/features.md`:
- The encoder is fit on train rows only: rows with a time before 2020-01-01, plus every row of the static tables.
- Numeric columns: standardised, clipped to ±10, with a missing indicator.
- String columns: treated as categorical if they have at most 5,000 distinct values and no more than half the non-null rows are distinct. Otherwise they count as text and are dropped.
- Categorical vocabulary: the top 100 values, with 0 = missing and 1 = other.
- Each timed table gets an age feature: (seed time − row time) in years / 10.
- No pretrained text encoder.
- Module: for each node type, Linear (no bias) + sum of categorical embeddings + bias. Hidden size 64.

## 5. Graph and sampler

- Nodes are table rows. Each FK gives a forward edge (child → parent, `f2p_<col>`) and a reverse edge (parent → child, `rev_f2p_<col>`).
- Edge time is the child row's time. Rows of static tables (conditions, facilities, interventions, sponsors) get the earliest time in the database.
- Temporal rule: an edge is visible to a seed at time t only if edge time ≤ t and source-node time ≤ t, at every hop, with t always the seed's time. Tests check this against a brute-force reference and the real graph (`tests/test_graph.py`, `tests/test_leakage_real.py`).
- Sampling: uniform without replacement among visible in-neighbours, using one disjoint tree per seed (no deduplication across seeds).
- **Depth: 3 layers = 3 sampled hops.** Depth was chosen from edge-type coverage only, never from validation accuracy. The rule: the smallest depth at which every edge type with at least one edge visible at the validation seed time is reachable from `studies` (`reports/coverage.md`).

  **Two coverage counts, two definitions.** Earlier reports give two different numbers for depth 2. Both are correct, because they count different things:

  | Count | Definition | Depth 2 | Depth 3 | Depth 4 | Where |
  |---|---|---|---|---|---|
  | Schema reachability (used by the depth rule) | Edge types reachable from `studies` within d hops in the schema graph, restricted to edge types with ≥ 1 edge visible anywhere in the graph at t = 2020-01-01 (edge time ≤ t and source time ≤ t, over all rows, not only the seeds' neighbourhoods) | 26 of 30 | 30 of 30 | 30 of 30 | `reports/coverage.md`, first two tables |
  | Sampled from validation seeds | Edge types with ≥ 1 edge in the subgraphs actually sampled for validation seeds (fanout 10 per hop; 200 seeds in `graph.md`, 500 seeds per task in `coverage.md`) | 16 of 30 | 20 of 30 | 20 of 30 | `reports/graph.md` (Phase 2, depth 2 only); `reports/coverage.md`, last table |

  The gap of 10 edge types comes from timing. No `outcomes`, `outcome_analyses`, `reported_event_totals` or `drop_withdrawals` row of a validation-seed study is dated at or before its seed time; those rows are dated later. So those tables have visible edges elsewhere in the graph but none in validation-seed subgraphs, at any depth. Under the second definition the rule ("smallest depth that reaches every edge type reached at any depth up to 4") also gives depth 3 (16 → 20 → 20). Both definitions therefore pick depth 3.

  **Order of the depth rule and the counts.**

  | When (IST, 2026-12-22) | What | Commit |
  |---|---|---|
  | Phase 2 | `reports/graph.md` records 16 of 30 edge types sampled at depth 2, and that the outcome-related tables carry no edges at validation seed times. **These coverage facts were known before the depth rule was written.** | 2152d56 |
  | 09:44 | The rule was written into `scripts/phase7_coverage.py` (docstring and code: `depth = min(d ... if need <= reachable(d))`), in the same shell command that first ran the script and wrote `reports/coverage.md` | none |
  | 09:45 | Rule, script and `reports/coverage.md` committed together | 3730a6e |
  | after 3730a6e | First depth-3 fits (G2 and G3, `runs/feasibility_d3`, `runs/g3_d3`); every record carries commit 3730a6e | 3730a6e |

  **No commit holds the rule before the counts it was applied to.** The order within 09:44 is shown only by the session log, not by git. One depth-3 fit exists from before 3730a6e: an RGAT probe on study-adverse (1 epoch, seed 0, `runs/probe/d3_rgat_sa.json`, commit b705b0b-dirty). It was run for memory and time, and it recorded a validation NMAE of 0.1585. By the session log it started at 09:44:49, 13 s after the command that wrote the rule and ran the coverage script. That number played no part in choosing the depth; the rule gives depth 3 from the counts alone.
- **Fanout: 10 per layer, i.e. [10, 10, 10]** (frozen).
- **Batch size: 512 training seeds** (frozen). The evaluation batch is 1,024 seeds and does not affect results.

## 6. Training settings (identical for every graph model; `spatial.train.SETTINGS` + `depth_settings(3)`)

- Optimiser and schedule: AdamW, lr 1e-3, weight decay 1e-4, gradient-norm clip 1.0.
- Loss: binary cross-entropy with logits (study-outcome) and L1 (study-adverse).
- Epochs: at most 50. Early stopping on the validation metric with patience 4. The checkpoint with the best validation metric is the one evaluated on test.
- Model shape: hidden 64, 3 layers, layer update ReLU(W0·h + aggregate), zero-initialised Linear(64, 1) head on the seed nodes.
- Determinism: CPU only, with `torch.use_deterministic_algorithms(True)` on.
- Seed handling, where s is the run seed:
  - `torch.manual_seed(s)` sets initialisation.
  - `numpy.random.default_rng(s)` sets the training-seed order and training neighbour sampling.
  - Validation subgraphs come from `default_rng(10_000 + s)`, reset at every evaluation, so every epoch is scored on the same subgraphs.
  - Test subgraphs come from `default_rng(20_000 + s)`.
  - Shuffled-edge controls use permutation seed 2026 + s.
- Each (task, model, mode, seed) runs in a fresh process.

## 7. Models

Primary:
- **SHARE**, B = 10 bases: shared basis, relation-blind attention.
- **RGCN**, B = 10 bases (basis decomposition).
- **RGAT**: additive attention with per-relation weights, softmax across all incoming relations (ARGAT).

Exploratory (user decision 2026-12-22):
- **GAT**: relation-blind, one weight matrix, one attention vector.
- **GraphSAGE**: mean aggregator, relation-blind.

All layers are ported from Temporal-SHARE `l2.py` at commit 7c7204f; hashes are in `PORTS.md`, and the port is checked against the HADES layer in `tests/test_models.py`. Parameter counts at depth 3 (total / graph layers): SHARE 203,077 / 136,644; RGCN 202,693 / 136,260; RGAT 214,213 / 147,780.

GAT and GraphSAGE smoke fits: validation only, seed 0, depth 3, fanout [10, 10, 10], batch 512, real edges, 3 epochs (`runs/smoke_d3/`). They ran at commit ec967ac, an ancestor of the pinned code commit X. Between the two, the trainer changed only by adding an optional per-entity prediction output and by routing test-split access through `spatial.data` helpers (commit 1338e3a), and the analysis module was added (commit c40d771); none of these paths runs in a validation-only fit. These were timing and run checks, not full fits; the metric is the best of 3 epochs.

| Task | Model | Validation metric (3 epochs) | Seconds per epoch (train + val) | Batches per epoch | Peak RSS (GB) | Parameters (total / graph layers) |
|---|---|---|---|---|---|---|
| study-outcome | GAT | roc_auc 0.6413 | 3.21 | 24 | 8.59 | 91,585 / 25,152 |
| study-outcome | GraphSAGE | roc_auc 0.6285 | 2.29 | 24 | 8.19 | 91,201 / 24,768 |
| study-adverse | GAT | nmae 0.1502 | 10.10 | 85 | 8.62 | 91,585 / 25,152 |
| study-adverse | GraphSAGE | nmae 0.1516 | 7.27 | 85 | 8.12 | 91,201 / 24,768 |

Both are relation-blind, so their graph layers have about 25,000 parameters against about 136,000 to 148,000 for SHARE, RGCN and RGAT (B = 10 bases over 30 relations). The encoder (66,368) and head (65) are the same for all five. Parameter counts are not matched across models; this is part of the fixed design and is reported, not adjusted.

## 8. Controls (run with SHARE only)

- **Cohort-preserving shuffle (primary shuffled-edge control):**
  - Within each FK, parent endpoints are permuted only among edge rows with the same edge timestamp. The reverse edges mirror the forward ones, and edge times stay on their rows.
  - Every parent therefore keeps, at every time t, the same number of incoming edges visible at t. Visible neighbourhood sizes are identical to the real graph's; this is tested.
  - Between 64.6% and 98.3% of endpoints change per FK.
- **Global shuffle (sensitivity row, not a primary comparison):** permutes parent endpoints across the whole FK. It is not degree-preserving at the seed time: on validation seeds it shows about twice as many visible neighbours (`reports/shuffle_visibility.md`).
- **No edges:** zero hops, so the model sees only the seed's own row (encoder + head).

## 9. Seeds

Seeds 0 to 9 (n = 10) for every arm: the five graph models, the cohort shuffle, no edges, and both LightGBM baselines. The exception is the global-shuffle sensitivity row, which uses seeds 0 to 4 (n = 5) because it is the most expensive arm and is not a primary comparison. Each graph fit runs in a fresh process. Comparisons pair results by seed number. The exploratory SHARE vs global-shuffle comparison uses SHARE seeds 0 to 4.

## 10. Tabular baselines (LightGBM; run in processes that never load torch)

- Parameters: learning_rate 0.05, num_leaves 31, min_data_in_leaf 20, feature_fraction 0.8, bagging_fraction 0.8, bagging_freq 1, lambda_l2 1.0, max_cat_to_onehot 4, deterministic true, force_row_wise true, num_threads 8.
- Objective and metric: binary/auc (study-outcome) and regression_l1/l1 (study-adverse).
- Trees: at most 2,000, with early stopping after 50 rounds on validation. Test is evaluated at the best validation iteration.
- **LightGBM snapshot:** the `studies` row's features at the seed time.
- **LightGBM snapshot + neighbour aggregates:** adds, for each of the 10 edge types into `studies`, the count and the mean and std of each numeric column over neighbours visible at the seed time (one hop, exact).
- **LightGBM seeds:** seeds 0 to 9, matching the graph arms, with LightGBM `seed` = run seed. Only the bagging and feature-fraction draws change between seeds. Comparison 5 is paired by seed like the others. Phase 5 used seed 0 only.
- Process separation: LightGBM and torch crash when loaded into the same process on this machine (two libomp copies, exit 139). The code refuses to load one when the other is already loaded. This is a constraint of the setup, not a choice.

## 11. Design and run budget

Per task:
- SHARE, RGCN, RGAT, GAT and GraphSAGE on real edges.
- SHARE with the cohort shuffle, the global shuffle and no edges.
- Two LightGBM baselines.

Fit counts:

| | Per task | Both tasks |
|---|---|---|
| Graph fits, 7 configurations × 10 seeds | 70 | 140 |
| Global-shuffle sensitivity, 5 seeds | 5 | 10 |
| **Graph fits, total** | **75** | **150** |
| LightGBM fits, 2 baselines × 10 seeds | 20 | 40 |

Time on this Mac, one fit at a time (**ESTIMATE**). These figures scale the per-configuration fit times in `reports/gates_depth3.md` by the new seed counts. Typical = the mean epochs-to-stop of the depth-3 G3 fits (3 seeds); upper bound = every fit runs all 50 epochs. GAT and GraphSAGE use their measured smoke-fit seconds per epoch and SHARE's real-edge mean epochs-to-stop.

| Task | Typical | Upper bound |
|---|---|---|
| study-outcome | 2.0 h | 9.2 h |
| study-adverse | 6.6 h | 25.1 h |
| **Both tasks** | **8.6 h** | **34.3 h** |

The 40 LightGBM fits take seconds each (at most 6.1 s in Phase 5) and are not counted. The global-shuffle study-adverse fits are the slowest (about 68 s per epoch) and the most memory-hungry (18.04 GB peak at depth 3). Typical times come from only 3 seeds per arm, so the realised time may differ.

study-outcome (825 test rows) is expected to be underpowered even with 10 seeds, because the entity bootstrap is limited by the number of test rows, not by the number of seeds (§12.5).

Disk: run records and per-entity predictions (needed for §12's bootstrap) for 190 fits come to well under 1 GB (ESTIMATE). Predictions are run outputs and are not committed.

## 12. Primary comparisons (six per task, not pooled)

Order, as reported:
1. SHARE vs RGCN
2. SHARE vs RGAT
3. SHARE (real edges) vs SHARE (cohort-preserving shuffle)
4. SHARE (real edges) vs SHARE (no edges)
5. SHARE vs LightGBM snapshot + neighbour aggregates
6. RGAT vs RGCN

All of these use depth 3, fanout [10, 10, 10] and batch 512, with seeds 0 to 9 in both arms.

**Sign convention.** sign = +1 for roc_auc and −1 for nmae. Every difference below is sign × (A − B), so a positive value always means A is better.

### 12.1 Seed interval

For each seed s, d_s = sign × (metric_A,s − metric_B,s) on the **test** metric, with n = 10 seeds.

The interval is the mean of d ± t(0.975, n − 1) × SD(d) / √n, with SD the sample SD (ddof 1). For n = 10, t(0.975, 9) = 2.262.

The two-sided p-value is from the paired t-test with n − 1 degrees of freedom.

### 12.2 Entity bootstrap interval

- **Resampling:** test entities (rows of the task's test table) are resampled with replacement, 2,000 times. Each task uses its own fresh generator, `numpy.random.default_rng(20261222)`, drawing one index array of length N per resample.
- **Pairing:** each resample uses the same entity indices in both arms, for every seed, and the same index sets for all six comparisons of a task.
- **Statistic:** for resample b, D_b = mean over seeds s of sign × (metric(A_s on resample b) − metric(B_s on resample b)). The metric is the official one, computed on the resampled rows. NMAE keeps its fixed train-label-std denominator.
- **Interval:** the 2.5th and 97.5th percentiles of D_1 … D_2000 (percentile interval, numpy's default linear interpolation). The point estimate is D on the full test table.
- **p-value:** two-sided, p = min(1, 2 × min(#{D_b ≤ 0} + 1, #{D_b ≥ 0} + 1) / 2,001).
- **Inputs:** each fit stores per-entity test predictions for this purpose. A resample in which roc_auc is undefined (only one class present) is redrawn with the next draw of the same RNG, and the number redrawn is reported.

### 12.3 Multiplicity (Holm)

Within each task, Holm's step-down procedure is applied across the six primary comparisons, at a family-wise level of 0.05. It is applied separately to the six seed-test p-values and to the six bootstrap p-values. The two tasks are separate families.

The report shows, for each comparison:
- both unadjusted 95% intervals;
- both unadjusted p-values;
- both Holm-adjusted p-values.

### 12.4 Labels

- **Difference (in A's or B's favour):** declared only if both Holm-adjusted p-values (§12.3) are below 0.05 and the seed mean and the bootstrap point estimate have the same sign; the sign gives the direction. A Holm-adjusted p below 0.05 implies p below 0.05 unadjusted, so both unadjusted 95% intervals then exclude 0, on the same side. A difference is never declared when either interval contains 0.
- **Equivalent:** both 90% intervals lie entirely within ±δ, strictly: lower end > −δ and upper end < +δ.
  - The seed interval at 90% is mean ± t(0.95, n − 1) × SD(d) / √n, which is 1.833 for n = 10.
  - The bootstrap interval at 90% is the 5th to 95th percentiles of D_1 … D_2000.
  - δ = 0.01 ROC-AUC for study-outcome and δ = 0.002 NMAE for study-adverse.
- **No detectable difference:** neither of the above. This label means the data cannot separate the arms. It does not mean they are the same.

"Equivalent" and "difference" can both apply when a difference is detected but is smaller than δ. Such a comparison is reported with both labels.

**Equivalence labels are unadjusted, per comparison.**
- A 90% interval inside ±δ is the two one-sided tests procedure at level 0.05. Equivalence is declared only if both one-sided tests reject (an intersection–union test), so each single comparison's equivalence claim already has error rate ≤ 0.05 without adjustment. Requiring the seed and the bootstrap interval both to lie inside ±δ makes each claim stricter still.
- Holm is reserved for difference claims, because the error this study controls family-wise is a false claim that two encoders differ.
- No family-wise control is applied to equivalence claims across the six comparisons. Each equivalence label is therefore a per-comparison statement and is reported as unadjusted.

### 12.5 Precision note for study-outcome (ESTIMATE, from validation)

**study-outcome is expected to be underpowered.** It has only 825 test rows. Differences between encoders of the size seen on validation may well get the label "no detectable difference", and that label is not evidence that the encoders are the same.

The basis for that statement: assuming the validation positive rate (58.4%) and an AUC near 0.667 (the depth-3 validation mean), the Hanley–McNeil standard error of one test AUC is about 0.019. For a paired AUC difference, the entity-bootstrap half-width is about z × 0.019 × √(2(1 − ρ)), where ρ is the correlation of the two arms' AUC sampling errors (not measured):

| ρ | 0.5 | 0.7 | 0.8 | 0.9 | 0.95 |
|---|---|---|---|---|---|
| 95% half-width (difference, z = 1.96) | 0.037 | 0.028 | 0.023 | 0.016 | 0.012 |
| 90% half-width (equivalence, z = 1.645) | 0.031 | 0.024 | 0.019 | 0.014 | 0.010 |

At ρ = 0.8, differences in test AUC smaller than about 0.02 are unlikely to be detected. "Equivalent" at δ = 0.01 needs a 90% half-width below 0.01, which needs ρ above about 0.95, so it is unlikely to be reached.

## 13. Exploratory (reported, never promoted to primary)

- GAT and GraphSAGE, against every other arm.
- Exploratory comparisons get the same seed interval, bootstrap interval and unadjusted p-values, computed from the same bootstrap index sets. They get no Holm adjustment and no label.
- SHARE vs the global shuffle (sensitivity row for comparison 3).
- SHARE vs LightGBM snapshot.
- Per-entity test predictions (used for §12.2).
- Validation-split numbers, seconds per epoch, peak memory, parameter counts.
- The site-success and eligibilities-adult timings.
- Any comparison not in section 12.

## 14. Known results on validation, to be reported (from the gates)

- **study-adverse:** on validation, the LightGBM baselines beat every graph model fit so far. The NMAEs were:

  | Arm | Validation NMAE |
  |---|---|
  | LightGBM snapshot | 0.1306 |
  | LightGBM snapshot + aggregates | 0.1212 |
  | SHARE, depth 3, real edges | 0.1499 (mean of 3 seeds) |
  | SHARE, depth 3, cohort shuffle | 0.1540 |
  | SHARE, depth 3, global shuffle | 0.1547 |
  | SHARE, depth 3, no edges | 0.1558 |
  | RGCN, depth 3 | 0.1523 |
  | RGAT, depth 3 | 0.1539 |
  | RGCN, depth 2 | 0.1514 |
  | RGAT, depth 2 | 0.1554 |
  | GAT, depth 3 | 0.1502 |
  | GraphSAGE, depth 3 | 0.1516 |

  The RGCN, RGAT, GAT and GraphSAGE rows are 3-epoch timing or smoke fits on seed 0. **This will be reported as a result**, whatever the test split shows.
- **G3 caveats** (G3 stands as written; user decision 2026-12-22; `reports/gates_depth3.md`):
  1. The global shuffle does not keep the number of neighbours visible at the seed time (about 2× on validation seeds). Real vs global shuffle therefore mixes edge identity with neighbourhood size. For that reason the cohort-preserving shuffle is the primary control and the global shuffle is a sensitivity row.
  2. On study-adverse, G3 criterion (b) holds because LightGBM + aggregates is much *better* than SHARE (gap 0.0286 vs threshold 0.0009 at depth 3), not worse. The rule was not re-ruled.

  Also recorded:
  - At depth 2 on study-outcome, criterion (b) held by a narrow margin (0.0134 vs 0.0130) against one LightGBM fit. At depth 3 the margin is 0.0190 vs 0.0025.
  - The global-shuffle fits at depth 3 peaked at 18.04 GB of memory: above G2's 18 GB figure (G2 is defined on real-edge fits and passes at 12.96 GB) and below the 20 GB stop rule.

## 15. Stop rules (Phase 8)

Phase 8 stops, reports and waits on any of these:
- free disk under 30 GB;
- peak memory over 20 GB (the trainer raises MemoryError between batches);
- a download failure;
- any request for a credential, token or login;
- a failing test or a fit error that cannot be explained.

Fits run one per process and are resumable: a fit whose record exists is skipped. A crashed fit may be rerun only with the same configuration. A fit that fails is logged and reported. It is never rerun with different settings, and it is not left out of the results without being reported.

No setting in this file changes after a test number exists. A bug found during Phase 8 is fixed, reported, and every affected fit is rerun from the failing check. The report shows both the record of the bug and the reruns.

## 16. Stage B hand-off

Stage A passes these to Stage B, per task:
- the test and validation metric of every arm and seed;
- the six primary comparisons with both intervals, unadjusted and Holm-adjusted p-values, and their labels;
- the exploratory rows;
- seconds per epoch, peak memory and parameter counts;
- the config hash and git commit of every fit.

Stage B settings are frozen from this file: encoder, sampler (depth 3, fanout 10 per layer, batch 512), training settings, model definitions, controls and LightGBM parameters. Any change needs a new, separately locked addendum that states the change and why.

## 17. Reporting

Null and negative results are reported in full, including results where SHARE is not different from, or worse than, RGCN, RGAT, its controls or LightGBM. The report gives numbers and intervals only. It makes no claim beyond what the intervals show.
