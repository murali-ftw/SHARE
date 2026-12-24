# Models for the AdventureWorks benchmark (draft, nothing locked)

Status: draft written 2026-12-24. No model has been run on AdventureWorks. Every setting marked "Stage A" is copied from the locked Stage A addendum (`prereg/addendum.md` in the SHARE repo, sha256 in `prereg/LOCK`), which says Stage B settings are frozen from it. Anything marked "pending" is not decided. Parameter counts for AdventureWorks are derived from a formula that reproduces all five Stage A counts exactly (section 4.3); the layer code in Temporal-SHARE `l2.py` is the authority, and the counts will be recomputed by the code before any lock.

Scope: the question is whether a relation-aware graph encoder adds signal beyond (a) no edges, (b) shuffled edges and (c) a tabular model with neighbour aggregates. This is a pure representation-learner benchmark: every model shares one input encoder and one linear head, and only the graph layers differ.

## 1. Arms

| Kind | Arm | Role |
|---|---|---|
| Primary graph model | SHARE (B = 10 bases) | the model under test |
| Primary graph model | RGCN (B = 10 bases) | relation-aware weights, no attention |
| Primary graph model | RGAT | relation-aware weights and per-relation attention |
| Exploratory graph model | GAT | relation-blind, attention |
| Exploratory graph model | GraphSAGE | relation-blind, mean aggregation |
| Control (SHARE only) | Cohort-preserving shuffle | edges kept, endpoints permuted within the same timestamp |
| Control (SHARE only) | Global shuffle (sensitivity, 5 seeds) | endpoints permuted across the whole foreign key |
| Control (SHARE only) | No edges | the seed's own row only |
| Tabular baseline | LightGBM snapshot | the seed row's features |
| Tabular baseline | LightGBM snapshot + neighbour aggregates | adds one-hop neighbour counts, means and standard deviations |
| Reference (no learning) | Train mean or majority class; for task P also last-month and 3-month average units | context for every number |

## 2. Shared components (identical for every graph model)

### 2.1 Input encoder (Stage A, section 4)
- Fit on training rows only: rows dated before the task's first validation cutoff, plus every row of the static tables.
- Numeric columns: standardised, clipped to ±10, with a missing indicator.
- String columns: categorical if there are at most 5,000 distinct values and no more than half the non-null rows are distinct, otherwise text and dropped. Vocabulary is the top 100 values, with 0 for missing and 1 for other.
- Each timed table gets an age feature: (seed time minus row time) in years, divided by 10.
- Per node type: Linear (no bias) plus the sum of categorical embeddings plus a bias, hidden size 64.
- No pretrained text encoder.
- The number of node types is 27 after the structural decisions in `docs/usecase.md` section 8, so the encoder has 27 separate input maps. Its parameter count depends on the feature dimensions and is not yet computed (rel-trial: 66,368).

### 2.2 Graph and sampler (Stage A, section 5)
- Nodes are table rows. Each foreign key gives a forward edge (child to parent) and a reverse edge. After the structural decisions there are 36 relations, so 72 directed edge types (including the derived `SalesOrderDetail` to `Product` relation).
- Edge time is the child row's time; static tables get the earliest time in the database.
- Temporal rule: as in Stage A, an edge is visible at sampler time t only if the edge time and the source node's time are at or before t, at every hop, with t the seed's sampler time. The visibility rule (decided 2026-12-24, [decisions.md](decisions.md)): the sampler sees a node or edge when max(edge time, source time) <= t, with t = seed_time + visibility_offset_s. R and P (cutoff-seeded): offset -1 s, so strictly before the cutoff. D and A (seeded at their own event time): offset 0, at or before, as in Stage A, so a seed sees its own edges; the label-bearing columns of same-instant rows are masked and tested. `TransactionHistory` edges are timed at `TransactionDate` + 1 s, so they are strictly earlier than the seed for every task.
- Sampling: uniform without replacement among visible in-neighbours, one disjoint tree per seed.
- Depth 3, fanout [10, 10, 10], batch 512 training seeds (evaluation batch 1,024). Stage A fixed these for Stage B. The depth rule in Stage A is a coverage rule (the smallest depth at which every edge type visible at validation seed time is reachable from the target table), never validation accuracy. It will be evaluated per task and reported; if it demands more than 3 for any task, that is a deviation and needs the addendum.

### 2.3 Layer update and head
- Layer: h_new = ReLU(W0 h + aggregate), where the aggregate differs by model (section 3). 3 layers, hidden 64.
- Head: zero-initialised Linear(64, 1) on the seed node (65 parameters).

### 2.4 Training (Stage A, section 6)

| Setting | Value |
|---|---|
| Optimiser | AdamW |
| Learning rate | 1e-3 |
| Weight decay | 1e-4 |
| Gradient-norm clip | 1.0 |
| Max epochs | 50 |
| Early stopping | validation metric, patience 4; the best-validation checkpoint is tested |
| Device and determinism | CPU only, `torch.use_deterministic_algorithms(True)` |
| Seeds | 0 to 9 for every arm (global shuffle: 0 to 4) |
| Seed handling | `torch.manual_seed(s)` for initialisation; `default_rng(s)` for seed order and training sampling; validation subgraphs `default_rng(10000 + s)`, reset at every evaluation; test subgraphs `default_rng(20000 + s)`; shuffle permutation seed `2026 + s` |
| Process | one fit per fresh process, resumable, records written with git commit and addendum sha256 |

Loss is unweighted: binary cross-entropy with logits for the classification tasks, L1 for regression, as in Stage A. No class reweighting is used even for the rare-positive tasks (pending decision if validation shows collapse).

## 3. The five graph models

The five form a ladder. Each step adds one ingredient, so each primary comparison asks what that ingredient buys.

| Model | Relation-specific weights | Attention | Aggregation over relations |
|---|---|---|---|
| GraphSAGE | no | no | mean over neighbours |
| GAT | no | one attention vector, shared | softmax over all incoming neighbours |
| RGCN | yes, from B shared bases | no | per-relation aggregate, summed |
| RGAT | yes, from B shared bases (same as RGCN, implied by its parameter count) | one attention vector per relation | softmax across all incoming neighbours of every relation |
| SHARE | yes, from B shared bases | one attention vector, shared across relations | softmax across all incoming neighbours of every relation |

### 3.1 SHARE
- Relation weight: W_r = sum over b of a_rb V_b. There are B = 10 shared basis matrices V_b (64 by 64) and a coefficient vector a_r of length B for each of the 72 relations.
- Attention: additive, one relation-blind vector of length 2H = 128, and the softmax runs over all incoming neighbours across all relations. "Joint cross-relation softmax" in this document means that.
- What it is meant to test: whether sharing weights across relations (helping thin relations) and letting neighbours from different relations compete for attention helps when relations differ greatly in size. This is a hypothesis; on rel-trial the SHARE vs RGAT comparison was equivalent and SHARE vs RGCN showed no detectable difference.

### 3.2 RGCN
- Same basis-decomposed relation weights as SHARE (B = 10), no attention. Aggregation operator as implemented in the ported layer.
- It isolates what attention adds on top of shared relation weights (comparison 1: SHARE vs RGCN).

### 3.3 RGAT
- The same basis-decomposed relation weights as RGCN (its parameter count equals RGCN's plus one 128-length vector per relation, which implies B = 10), with additive attention using one vector per relation, softmax across all incoming relations (ARGAT).
- It isolates whether the shared attention in SHARE costs or gains versus relation-specific attention (comparison 2). Comparison 6 (RGAT vs RGCN) isolates attention itself.

### 3.4 GAT and GraphSAGE (exploratory)
- Relation-blind: they cannot tell which relation a neighbour arrived through. GAT has one weight matrix and one attention vector; GraphSAGE uses a self matrix and a neighbour-mean matrix.
- They answer whether relation awareness matters at all. On rel-trial they matched or beat SHARE.
- Exploratory comparisons get the same intervals as the primary ones but no Holm adjustment and no label.

## 4. Configurations

### 4.1 Per-layer parameter formulas
H = 64 (hidden), B = 10 (bases), R = number of directed relation types. The terms reproduce the rel-trial graph-layer counts exactly (R = 30, 3 layers).

| Model | Parameters per layer | Terms |
|---|---|---|
| SHARE | 4,096 + 64 + 40,960 + 10 R + 128 | self matrix, bias, bases (B x 64 x 64), coefficients (R x B), attention vector |
| RGCN | 4,096 + 64 + 40,960 + 10 R | as SHARE without the attention vector |
| RGAT | RGCN + 128 R | one 128-length attention vector per relation |
| GAT | 4,096 + 4,096 + 64 + 128 | self matrix, neighbour matrix, bias, attention vector |
| GraphSAGE | 4,096 + 4,096 + 64 | self matrix, neighbour matrix, bias |

### 4.2 Check against Stage A (rel-trial, R = 30)

| Model | Formula x 3 layers | Stage A graph-layer count |
|---|---|---|
| SHARE | 45,548 x 3 = 136,644 | 136,644 |
| RGCN | 45,420 x 3 = 136,260 | 136,260 |
| RGAT | 49,260 x 3 = 147,780 | 147,780 |
| GAT | 8,384 x 3 = 25,152 | 25,152 |
| GraphSAGE | 8,256 x 3 = 24,768 | 24,768 |

### 4.3 AdventureWorks (R = 72, 3 layers)

| Model | Graph-layer parameters | Total |
|---|---|---|
| SHARE | 137,904 | graph layers + encoder + 65 |
| RGCN | 137,520 | graph layers + encoder + 65 |
| RGAT | 165,168 | graph layers + encoder + 65 |
| GAT | 25,152 | graph layers + encoder + 65 |
| GraphSAGE | 24,768 | graph layers + encoder + 65 |

Parameter counts are not matched across models. That is part of the fixed design and is reported, not adjusted. The encoder term is the same for all five and not yet computed.

Sharing ratio: 72 relations over 10 bases is 7.2 relations per basis, against 3 on rel-trial. A free-weights variant (B = 72) would need 294,912 weights per layer against 40,960 at B = 10. A basis sweep like the rel-trial one is not planned for AdventureWorks; B = 10 is carried over. On rel-trial the sweep found no effect of B on `study-outcome` (flat) and no separation on `study-adverse` (plateau). That result is tested on rel-trial only.

### 4.4 Per-task settings

| Task | Seed table | Seed time | Loss | Metric | Equivalence delta |
|---|---|---|---|---|---|
| D, work-order lateness | `WorkOrder` | `StartDate` | binary cross-entropy | ROC-AUC | pending |
| R, repeat purchase | `Customer` | cutoff 2014-03-01 (validation 2013-12-01 proposed) | binary cross-entropy | ROC-AUC | pending |
| A, purchase-line rejection | `PurchaseOrderDetail` | its header's `OrderDate` | binary cross-entropy | ROC-AUC | pending |
| P, product demand | `Product` at a monthly cutoff | the cutoff month start | L1 on log1p(units) | NMAE (MAE divided by train-label SD, on the log scale) | pending |

Deltas are set from validation noise before the lock, never from test. Test row counts are in `docs/labels_report.md`; test positives are not reported.

## 5. Controls and baselines

### 5.1 Controls (SHARE only, Stage A section 8)
- **Cohort-preserving shuffle (primary):** within each foreign key, parent endpoints are permuted only among edge rows with the same edge timestamp. Reverse edges mirror the forward ones. Every parent keeps the same number of visible incoming edges at every time; this is tested. Static-table edges all share the earliest timestamp, so for relations that are entirely static a cohort shuffle permutes across the whole relation. The share of endpoints changed per foreign key must be reported.
- **Global shuffle (sensitivity, not primary):** permutes endpoints across the whole foreign key. It does not preserve visible neighbourhood sizes at the seed time.
- **No edges:** zero hops, so the model sees the seed's own row through the encoder and head only.
- **Admissibility gate:** for a task to be tested, real edges must beat cohort-shuffled edges by more than twice the larger seed SD on validation, with at least 2,000 test rows. Otherwise the task is reported as "no usable signal" and the test split stays closed.

### 5.2 Tabular baselines (Stage A section 10; run in processes that never load torch)
- Parameters: learning_rate 0.05, num_leaves 31, min_data_in_leaf 20, feature_fraction 0.8, bagging_fraction 0.8, bagging_freq 1, lambda_l2 1.0, max_cat_to_onehot 4, deterministic, force_row_wise, 8 threads. Up to 2,000 trees, early stopping after 50 rounds on validation. Objective binary/AUC or regression_l1/L1 per task. Seeds 0 to 9, with LightGBM `seed` equal to the run seed.
- **Snapshot:** the seed row's features at the seed time.
- **Snapshot + neighbour aggregates:** adds, for each edge type into the target table (forward and reverse foreign keys), the count and the mean and standard deviation of each numeric column over neighbours visible at the seed time, one hop and exact. The exact edge-type list per task is pending.
- A two-hop aggregate variant is pending; without it the baseline sees one hop and the graph models see three, which should be stated whenever the two are compared.

### 5.3 Reference baselines (no learning)
Train mean for regression, majority class for classification. Task P also gets last-month units and the 3-month average (the 3-month average correlates 0.764 with the label). Task R's store-versus-individual flag is also reported (81.5% accuracy against 79.8% for "no repeat").

## 6. Comparisons and reporting (Stage A section 12)

Six primary comparisons per task, in this order:
1. SHARE vs RGCN
2. SHARE vs RGAT
3. SHARE (real edges) vs SHARE (cohort shuffle)
4. SHARE (real edges) vs SHARE (no edges)
5. SHARE vs LightGBM snapshot + neighbour aggregates
6. RGAT vs RGCN

- Sign convention: positive always means arm A is better.
- Seed interval: mean of the paired differences plus or minus t(0.975, 9) times SD over sqrt(10); paired t-test p-value.
- Entity bootstrap: 2,000 resamples of the test entities with `default_rng(20261222)`, same indices for every arm and comparison; percentile interval.
- Labels: "difference" (both Holm-adjusted p-values below 0.05 and the same sign), "equivalent" (both 90% intervals strictly inside plus or minus delta), otherwise "no detectable difference", which is never read as equivalence.
- Multiplicity: Holm across the six comparisons within a task, separately for the seed and bootstrap p-values; tasks are not pooled and no statement is made for the dataset unless every task gives the same label.
- Exploratory rows (GAT, GraphSAGE, global shuffle, snapshot-only LightGBM, any other comparison) get intervals and unadjusted p-values only.
- Null and negative results are reported in full.

## 7. Fit counts and compute

| | Per task | Four tasks |
|---|---|---|
| Graph fits (7 configurations x 10 seeds) | 70 | 280 |
| Global-shuffle sensitivity (5 seeds) | 5 | 20 |
| **Graph fits, total** | **75** | **300** |
| LightGBM fits (2 baselines x 10 seeds) | 20 | 80 |

- Time per fit on AdventureWorks has not been measured. For reference, rel-trial fits took about 122 to 132 s (`study-outcome`) and 438 to 513 s (`study-adverse`), with peak memory about 11 GB (13 to 18 GB for global-shuffle fits), on this 24 GB Mac.
- AdventureWorks has 496,576 nodes and 968,975 edges after the structural decisions, so the first step is a timing and memory run on one fit per task, validation only, before any estimate is stated.
- Stop rules (Stage A section 15): free disk under 30 GB, peak memory over 20 GB, a download failure, any request for a credential, or an unexplained test failure or fit error. A failed fit is never rerun with different settings.

## 8. Differences from Stage A

| Item | Stage A (rel-trial) | AdventureWorks |
|---|---|---|
| Directed relation types | 30 | 72 |
| Graph-layer parameters, SHARE | 136,644 | 137,904 |
| Graph-layer parameters, RGAT | 147,780 | 165,168 |
| Relations per basis (R / B) | 3 | 7.2 |
| Tasks | 2 | 4 (plus a validation-only scrap check) |
| Task types | one classification, one regression | three classification, one regression |
| Visibility rule | at or before the seed time | at or before t = seed_time + offset: offset -1 s for R and P, 0 for D and A; `TransactionHistory` at `TransactionDate` + 1 s |
| Environment | the SHARE repo `.venv` (Python 3.11, torch 2.15, PyG 2.8.1, LightGBM 4.7) | not decided; `SHARE2` holds data and docs only |

## 9. Open items

1. Plug the AdventureWorks loader into the `spatial` package, or fork it; decide where the code lives and which environment runs the fits.
2. Set equivalence deltas per task from validation noise.
3. ~~Visibility rule~~: decided 2026-12-24 (per-task offset), see `docs/decisions.md`; to be written into the addendum.
4. ~~Holm families~~: decided 2026-12-24, Holm within each task (the Stage A rule), see `docs/decisions.md`.
5. Specify the per-task edge-type lists for the LightGBM aggregates, and whether to add a two-hop variant.
6. Compute the encoder parameter count once features exist, and recompute all totals from the code.
7. Run one validation-only timing and memory fit per task before estimating total compute.
8. Decide whether any class reweighting is allowed for the rare-positive tasks (task A has 107 validation positives; decided 2026-12-24: unweighted, see `docs/decisions.md`).
