# Stage A pre-registration addendum: DRAFT

Status: **draft for the study owner to edit.** It is not binding until it is copied to `prereg/addendum.md`, committed, and its sha256 written to `prereg/LOCK`. Code (`spatial.lock`) refuses every test-split read until then.

Drafted 2026-12-22 from the state of branch `testing`. Every number below is from the **validation** split. No test label has been read and no test metric computed.

Items marked **[CHOOSE]** are proposals that need the owner's decision before locking.

---

## 1. Question

On rel-trial, does SHARE (shared-basis, relation-blind attention) differ from RGCN and RGAT when the data, features, sampler and training settings are identical? Each task gets its own answer. Results are not pooled across tasks.

## 2. Data

- Dataset: RelBench **rel-trial**. It is loaded with `relbench.load_dataset("stanford-star/relbench-v1/rel-trial")` from RelBench **3.1.0**, Hub snapshot `21d7284df2a9621c71f21bc4a1a30b7e8effb8dd`. The prompt's "RelBench v1" is the dataset collection id; the installed package is 3.1.0 (`reports/schema.md`).
- Database: `ds.get_db()` with default arguments, so rows after the test timestamp are removed. The schema has 15 tables and 15 foreign keys, which give 30 directed edge types (each FK forward and reverse).
- Splits are RelBench's own: val_timestamp 2020-01-01, test_timestamp 2021-01-01.
- Licence: ClinicalTrials.gov terms of use (US Government data; attribution required). RelBench contributions are under CDLA-Permissive-2.0.
- Environment: `requirements.lock` (Python 3.11.15, torch 2.15.0, torch_geometric 2.8.1, lightgbm 4.7.0). CPU only, macOS, 24 GiB RAM, 14 CPUs, 8 torch threads.

## 3. Tasks and metrics

| Task | Type | Entity | Train / val / test rows | Official metric | Better |
|---|---|---|---|---|---|
| study-outcome | binary classification | studies | 11,994 / 960 / 825 | roc_auc | higher |
| study-adverse | regression | studies | 43,335 / 3,596 / 3,098 | nmae (MAE / train-label std) | lower |

Metrics are computed by `task.evaluate` with the target table passed explicitly. For binary labels stored as `'t'`/`'f'` strings, the code maps them to 1/0 and raises an error on any other value.

**Planned extension, not part of Stage A:** site-success and eligibilities-adult. In Stage A they were used only to time 3 epochs of SHARE (seed 0, validation, no metric recorded; `reports/feasibility.md`, `reports/gates_depth3.md`). At depth 3, SHARE took 74.3 s per epoch on site-success and 26.7 s per epoch on eligibilities-adult. Neither task has been gated (no G3), and no result on them is pre-registered here. Running them would need a new gate and a new addendum.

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
- **Depth: 3 layers = 3 sampled hops.** Depth was chosen from edge-type coverage only, never from validation accuracy, using a rule fixed before the counts were computed: the smallest depth at which every edge type with at least one edge visible at the validation seed time is reachable from `studies`. Depth 2 reaches 26 of the 30 edge types, depth 3 all 30 (`reports/coverage.md`).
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

GAT and GraphSAGE have not yet been fit on rel-trial (no validation number and no timing). The first time they run will be in Phase 8.

## 8. Controls (run with SHARE only)

- **Cohort-preserving shuffle (primary shuffled-edge control):**
  - Within each FK, parent endpoints are permuted only among edge rows with the same edge timestamp. The reverse edges mirror the forward ones, and edge times stay on their rows.
  - Every parent therefore keeps, at every time t, the same number of incoming edges visible at t. Visible neighbourhood sizes are identical to the real graph's; this is tested.
  - Between 64.6% and 98.3% of endpoints change per FK.
- **Global shuffle (sensitivity row, not a primary comparison):** permutes parent endpoints across the whole FK. It is not degree-preserving at the seed time: on validation seeds it shows about twice as many visible neighbours (`reports/shuffle_visibility.md`).
- **No edges:** zero hops, so the model sees only the seed's own row (encoder + head).

## 9. Seeds

Seeds 0, 1 and 2, each in a fresh process. Comparisons pair results by seed number.

## 10. Tabular baselines (LightGBM; run in processes that never load torch)

- Parameters: learning_rate 0.05, num_leaves 31, min_data_in_leaf 20, feature_fraction 0.8, bagging_fraction 0.8, bagging_freq 1, lambda_l2 1.0, max_cat_to_onehot 4, deterministic true, force_row_wise true, num_threads 8.
- Objective and metric: binary/auc (study-outcome) and regression_l1/l1 (study-adverse).
- Trees: at most 2,000, with early stopping after 50 rounds on validation. Test is evaluated at the best validation iteration.
- **LightGBM snapshot:** the `studies` row's features at the seed time.
- **LightGBM snapshot + neighbour aggregates:** adds, for each of the 10 edge types into `studies`, the count and the mean and std of each numeric column over neighbours visible at the seed time (one hop, exact).
- **[CHOOSE] LightGBM seeds:** proposed: run seeds 0, 1 and 2 with LightGBM `seed` = run seed (only the bagging and feature-fraction draws change), so that comparison 5 is paired like the others. Phase 5 used seed 0 only.
- Process separation: LightGBM and torch crash when loaded into the same process on this machine (two libomp copies, exit 139). The code refuses to load one when the other is already loaded. This is a constraint of the setup, not a choice.

## 11. Design and run budget

Per task:
- SHARE, RGCN, RGAT, GAT and GraphSAGE on real edges.
- SHARE with the cohort shuffle, the global shuffle and no edges.
- Two LightGBM baselines.

That gives 8 graph configurations × 2 tasks × 3 seeds = 48 graph fits, plus 12 LightGBM fits.

ESTIMATE on this Mac, one fit at a time: 14.3 h upper bound (every fit runs all 50 epochs) and 3.6 h typical. The global-shuffle study-adverse fits take the most time (about 68 s per epoch). GAT and GraphSAGE times are estimated from RGCN's. Details are in `reports/gates_depth3.md`.

## 12. Primary comparisons (six per task, not pooled)

For each task and each comparison A vs B, compute the per-seed difference on the **test** metric:

d_s = sign × (metric_A,s − metric_B,s)

where sign is +1 for roc_auc and −1 for nmae. A positive d therefore always means A is better.

Statistic: the mean of d over the three seeds, with a 95% paired t-interval: mean ± t(0.975, df 2) × SD(d) / √3, where t = 4.303.

**Tie:** the 95% interval contains 0. Otherwise the comparison is reported as a difference in the direction of the interval. **[CHOOSE]** Optionally, also call a comparison a tie when the whole interval lies within ±δ of 0 for a stated δ. No δ is proposed here.

No multiplicity adjustment. The intervals are per comparison, and the report says so.

Order, as reported:
1. SHARE vs RGCN
2. SHARE vs RGAT
3. SHARE (real edges) vs SHARE (cohort-preserving shuffle)
4. SHARE (real edges) vs SHARE (no edges)
5. SHARE vs LightGBM snapshot + neighbour aggregates
6. RGAT vs RGCN

All of these use depth 3, fanout [10, 10, 10] and batch 512.

Three seeds give a t-interval with 2 degrees of freedom, which is wide. Many comparisons are expected to be ties.

## 13. Exploratory (reported, never promoted to primary)

- GAT and GraphSAGE, against every other arm.
- SHARE vs the global shuffle (sensitivity row for comparison 3).
- SHARE vs LightGBM snapshot.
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

  The RGCN and RGAT rows (both depths) are 3-epoch timing fits on seed 0. GAT and GraphSAGE have not been fit. **This will be reported as a result**, whatever the test split shows.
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
- the six primary comparisons with their intervals and tie labels;
- the exploratory rows;
- seconds per epoch, peak memory and parameter counts;
- the config hash and git commit of every fit.

Stage B settings are frozen from this file: encoder, sampler (depth 3, fanout 10 per layer, batch 512), training settings, model definitions, controls and LightGBM parameters. Any change needs a new, separately locked addendum that states the change and why.

## 17. Reporting

Null and negative results are reported in full, including results where SHARE is not different from, or worse than, RGCN, RGAT, its controls or LightGBM. The report gives numbers and intervals only. It makes no claim beyond what the intervals show.
