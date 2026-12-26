# share.md: spatial-encoder benchmark (SHARE), brief for other chats

Written and revised 2026-12-21. Owner: Murali. Status: planning. Nothing below has been downloaded or run yet. Every dataset fact comes from papers and web pages, not from files on his machine. Every time and cost figure is arithmetic from assumptions, not a measurement.

## 1. Objective

**Scope.** Test the spatial (graph) encoder only. No temporal-encoder comparison.

**Question.** Does a relation-aware graph encoder add predictive signal beyond (a) the same model with no edges, (b) the same model with degree-preserving shuffled edges, and (c) a tabular model given neighbour aggregates? And do the graph encoders differ from each other, in particular SHARE (shared-basis, relation-blind attention) against RGAT, RGCN, GAT and GraphSAGE, in either direction?

**Hypothesis (to be tested, not proved).** SHARE is at least as accurate as RGCN and RGAT on graphs with many relation types, at lower parameter cost when the number of relation types is well above the basis count B. A tie is a valid result and is reported as such.

**Design: discovery, then confirmation.**
- **Stage A (discovery): rel-trial.** Settle the primary comparisons and record the effect sizes. rel-f1 is used for the basis-count sweep.
- **Stage B (confirmation): SupplySim.** Run the same comparisons with settings fixed before any SupplySim result is seen. Stage B is confirmed only if its interval agrees with Stage A in direction and the shuffle gate passes there. If Stage A is a tie, Stage B tests robustness, not a win.
- **Domain applicability row: rel-salt** (SAP ERP sales orders). A tie is the expected and honest result there.

**Claim ladder (fixed in advance).**
- Stage A and Stage B both show SHARE ahead of RGCN and RGAT: "outperforms on many-relation graphs and on a simulated supply-chain network".
- Both are ties: "competitive, with no accuracy cost".
- Anything stronger, including "suitable for supply-chain modelling", needs real supply-chain data. SupplySim is synthetic and its real datasets are proprietary and unreleased.

**Rules.**
- Pure representation-learner benchmark. No use-case heads.
- Null and negative results are reported.
- Every design choice (datasets, tasks, features, comparisons, seeds, sampler settings) is pre-registered in a dated addendum and committed before any test-split result is seen.
- No per-model tuning. Identical settings for all models on a dataset.
- Failed checks and failed files are kept, not overwritten.
- The data are temporal (RelBench seed times, SupplySim transaction times). "Spatial only" means: no sequence encoder over history; every node gets a fixed as-of snapshot feature vector, the same for all models; the graph is built once with timestamps and masked to timestamp <= seed time; splits are chronological. No random splits.

**Paper framing.** Relational and heterogeneous graph encoders, with a simulated supply-chain confirmation. Not a supply-chain-only paper: no accepted public benchmark is a real multi-tier supply-chain node task. If the title needs the supply-chain claim, the primary dataset must change (see section 3, fallbacks).

## 2. Candidates to test

| Model | Definition |
|---|---|
| **SHARE** (full, B = 10) | W_r = sum_b a_rb V_b with B shared bases. e_ij = LeakyReLU(a^T [W_r h_i \|\| W_r h_j]) with one relation-blind attention vector. alpha_ij = softmax over ALL incoming neighbours, across relations. h_i' = sigma(W0 h_i + sum_r sum_{j in N_r(i)} alpha_ij W_r h_j). Port of HADES_v4 `ml/models/share.py`, commit f6a2200d09caf0d04bba3e284b5a5023d0c4ecba. No SHARE-lite. |
| **RGCN** | h_i' = sigma(W0 h_i + sum_r (1/\|N_r(i)\|) sum_j W_r h_j), same basis W_r. |
| **RGAT** (ARGAT variant) | Per-relation additive query/key attention, softmax across relations, same basis W_r. Differs from SHARE only in the scorer. WIRGAT not run. |
| **GAT** | Relation-blind: one shared W, one attention vector, relations collapsed. |
| **GraphSAGE** | Mean aggregator, relation-blind, no attention. Also the standard RelBench GNN baseline. |

**Parameter note.** Basis sharing saves parameters only when the number of directed relation types is much larger than B. In an earlier test with 6 directed types and B = 10, SHARE had 92,283 parameters against RGAT's 93,563, a 1.4% difference. A schema with at least about 20 directed types is needed for the sharing claim to mean anything.

**Controls (every model).** No edges (self-loop path only). Shuffled edges: per-relation permutation, degrees and relation counts preserved, at least 50% of endpoints changed, asserted. Ported from HADES_v4 `ml/models/graph_control.py`.

**Baselines.** LightGBM on the snapshot features alone. LightGBM on the snapshot features plus neighbour aggregates (per-relation means of neighbour features), which is what a flat graph reduces to.

**Not run:** SHARE-lite, SHARE ablations, SHARP, WIRGAT, any temporal encoder.

**Default settings (restated, and any change justified, in each dataset's addendum).** 2 layers, hidden 64, AdamW lr 1e-3, weight decay 1e-4, gradient clip 1.0, patience 4, epoch cap 50, zero-initialised last layer. Seeds averaged within each split, then 95% paired t-intervals. At most six pre-registered primary comparisons; everything else is exploratory.

**Reproducibility caution.** Fits with edges may not be bitwise reproducible across processes. MPS is non-deterministic for scatter-add (`index_add_`), and GPU scatter-add is also non-deterministic by default. Plan for multi-seed averaging and report it as a limitation. One fixed, simple feature encoder (numeric standardised, categorical hashed or embedded, timestamps as ages, text dropped) is pre-registered and used for every model.

## 3. Datasets

### Conditions for a dataset

1. **Supply-chain domain:** suppliers, parts, production, orders, shipments.
2. **Many relations:** at least about 20 directed relation types (10 or more foreign keys), roughly twice B = 10.
3. **Graph matters:** real edges clearly beat shuffled edges, and the tabular neighbour-aggregate baseline does not match the graph models.
4. **Power:** enough test labels and splits that the interval can exclude a real gap.
5. **Task:** a node-level task, or a pre-registered link task, with a chronological split.
6. **Public and citable,** with a usable licence.

The second wish ("viable to show SHARE beats RGCN and RGAT") is NOT a condition. A dataset is chosen because it can separate SHARE from RGCN and RGAT if a real difference exists, in either direction, not because it will favour SHARE. No public dataset ticks both the domain box and the many-relation box.

### Datasets by role

| Role | Dataset | Facts | Open points |
|---|---|---|---|
| **Stage A, primary** | **rel-trial** (RelBench v1) | 15 tables, 5,434,924 rows, 140 columns, 5 tasks. Domain: clinical trials, not supply chain. | Count foreign keys; does it fit in memory; real vs shuffled gate; choose tasks before running; verify the licence |
| **Basis-count sweep** | **rel-f1** (v1) | 9 tables, about 74K rows, 67 columns, 3 tasks; driver-task test sets are small (702, 726, 760 rows) | Noisy; report mean and spread over many seeds; not a ranking dataset |
| **Stage B, confirmation** | **SupplySim** (Stanford SNAP) | SS-std: 119 firms, 50 products, 71,646 transactions, 198 days; SS-shocks; SS-missing (20% of firms dropped at random). Two node types; each transaction is a three-node hyperedge (supplier, buyer, product); no named relation types; paper tasks are edge-level. AAAI 2025 extended paper, arXiv 2407.18772; code at github.com/snap-stanford/supply-chains (tgb branch) | Used only if all three hold: (1) the generator produces at least about 2,000 firms with structure preserved; (2) real edges beat shuffled edges on the shuffle gate; (3) the relational projection and link task are pre-registered before any run. The "50 products as 50 relations" projection is a design choice that must be fixed in advance. At 119 firms the test is probably underpowered: compute the smallest detectable difference and compare it with the Stage A effect. Otherwise appendix only |
| **Domain applicability row** | **rel-salt** (RelBench v2) | SAP sales orders; 4 tables, 31 columns, about 4.26M rows; 8 entity-classification tasks (MRR); start 2018-01-02, val 2020-02-01, test 2020-07-01; CC-BY-NC-SA-4.0 (non-commercial) | Few relations, so a tie is the expected result; its schema page labels the domain "Medical", which looks like an error; check the licence fits the paper's use |
| **Fallback primary (only if the title needs the domain claim)** | **ctu-adventureworks** (CTU / ReDeLEx) | Apparently about 67 tables and 670K rows; fictional vendor-sample database; CC BY-SA 4.0 | Unverified: whether it has vendor, purchasing and production tables; which tasks, splits and evaluator ReDeLEx provides; foreign-key count; the shuffle gate |
| **Optional, not in the core design** | rel-stack (7 tables, 4,247,264 rows); rel-ratebeer (13 tables, 13,787,005 rows) | | Count foreign keys, check tasks and licences |

**Not included:** rel-hm and rel-amazon (3 tables each, too few relations); rel-avito (20.7M rows, too large); SupplyGraph (40 nodes, too small); Northwind and classicmodels (probably too small, unchecked).

**Slice or full.** Keep the full database in the graph for all final runs. Never drop rows or nodes at random, because that deletes edges unevenly and changes the relation mix, which is what is under test. Use neighbour sampling with a fixed fanout, identical for every model, with the sampler seeded. A time-window slice is for development and pilots only; its numbers are never reported. The standard RelBench GNN baseline is believed to use neighbour sampling (from memory, unverified; check the RelBench code before citing). A slice or any sampling setting that is used in the final runs must be pre-registered, and the shuffle gate is run on the graph the models actually see.

**How to obtain**
- RelBench: `pip install relbench`; the data loader downloads, processes and splits the databases (MIT-licensed package; each dataset has its own data licence). API names are from memory.
- SupplySim: clone the repo and run the generator (steps not read).
- Downloads run on Murali's machine or the rented box; the cloud workspace's network is allowlisted.

**Which dataset is "accepted".** None on its own. Reviewers accept public, citable data with fixed splits and standard baselines. RelBench v1 is the strongest (NeurIPS 2024 benchmark, official evaluator, GraphSAGE and LightGBM baselines). RelBench v2 is newer (arXiv Feb 2026, ICLR 2026 DATA-FM workshop). SupplySim has an AAAI 2025 paper but a mismatched task type and a tiny graph.

## 4. Computing requirements

**Murali's machine.** MacBook Pro M4 Pro, 24 GB unified memory. CPU only, for determinism. Run long jobs under `caffeinate -i`. Aim for peak memory below about 18 GB. Check free disk (stop below 30 GB).

**External GPU.** Not possible. Apple silicon Macs do not support eGPUs (as far as known; not re-checked for 2026). A GPU is rented or borrowed, not attached.

**Proposed requirements for the rented or borrowed machine (estimates, to be confirmed by the feasibility run).**

| Resource | Proposed | Reason |
|---|---|---|
| GPU memory | one 16 to 24 GB card (L4 22 GiB or A10G 24 GiB) with neighbour sampling | The models are tiny (SHARE has about 92K parameters at hidden 64); the cost is the graph and its features, not arithmetic. Full-batch training could need far more; not known |
| Host RAM | at least 64 GiB | The graph and features load into host RAM first. A 2026 study that ran full-batch HeteroSAGE on rel-trial needed a high-RAM runtime. 16 GiB instances (g6.xlarge, g5.xlarge) are too small |
| Disk | tens of GB free | Dataset plus its processed copy |
| Candidate instances | g6e.2xlarge (L40S) or g5.4xlarge (A10G) on AWS, or Modal, RunPod, Lambda, Vast.ai | Prices and stock not checked. Earlier US-region figures: g6.xlarge about $0.80/h on-demand and $0.35 spot; g5.xlarge about $1.01/h and $0.51 to $0.65 spot; g6e.xlarge about $1.86/h and $0.87 spot (the 64 GiB options are not priced). Check before launch |

**Routes, in order of preference.**
1. Mac CPU with neighbour sampling, if the feasibility run shows rel-trial fits (peak below 18 GB, under 10 minutes per epoch).
2. A GPU machine at PSG Tech or another university (free; ask first).
3. A rented cloud GPU, driven from the Mac through its CLI or API. A spot instance is cheapest and can be interrupted.

**Rules for any remote run.**
- Resumable runner: each finished fit is written to disk, and completed fits are skipped on restart.
- Same code, seeds and sampler as the Mac pilot.
- Download datasets on the remote box, not through the Mac.
- AWS: new accounts default to 0 vCPUs for On-Demand G and VT instances; Spot is a separate bucket. Request the increase early, since approval can take days.
- Do not paste cloud credentials or keys into any chat. Keep them in the provider's CLI config or environment variables on the Mac.

## 5. Time taken, with and without the proposed requirements

**Nothing here is measured.** The fit counts are my proposed design. The only anchor for time is a 2026 study that ran full-batch HeteroSAGE on rel-trial in under an hour per configuration on a high-RAM runtime (a different model and machine). The feasibility run replaces these guesses with seconds per epoch and peak memory.

**Proposed fit counts (cut design).**

| Part | Design | Fits |
|---|---|---|
| Stage A, rel-trial | 2 tasks, 3 seeds; 5 models real-edge (30), shuffled controls for SHARE, RGCN, RGAT (18), no-edge controls for the same three (18) | about 66 |
| Basis sweep, rel-f1 | 4 basis counts, 3 tasks, 3 seeds | about 36 |
| Stage B, SupplySim | 5 models plus controls, 3 seeds | about 33 |
| Domain row, rel-salt | 2 tasks, same structure as Stage A | about 66 |
| Full grid for reference (5 tasks, all controls) | | about 165 per dataset for Stage A alone |

**Without the proposed requirements (Mac only).**

| Part | Time | Condition |
|---|---|---|
| Basis sweep, rel-f1 | feasible | needs under about 5 min per fit to finish in about 3 h |
| Stage B, SupplySim (published size) | feasible | same condition; if the generator scales to 2,000+ firms, unknown |
| Domain row, rel-salt | unknown, maybe | needs under about 4 min per fit to finish in about 4.5 h; with 4.26M rows I doubt it |
| Stage A, rel-trial | unknown, doubtful | memory is the open risk. If it fits and a fit takes 0.5 to 1 h: about 33 to 66 h, i.e. several nights under `caffeinate -i`. If it does not fit, it cannot run |

Murali has said he cannot spend 17.5 hours on one run block, so a single Mac session for Stage A is not realistic; it would need many resumable nights.

**With the proposed requirements (24 GB GPU, at least 64 GiB host RAM).**

| Part | Time | Cost |
|---|---|---|
| Stage A, rel-trial | about 33 to 66 compute-hours at 0.5 to 1 h per fit, which is roughly 1.4 to 2.8 days non-stop on one instance | about $30 to $125 at the earlier unchecked prices, plus quota wait of possibly days |
| Other parts | minutes per fit, so they can stay on the Mac | none |

**Sequencing.** Stage B cannot be finished before Stage A, because its settings and decision rule come from Stage A. A same-day Mac block is realistic for the feasibility run, the shuffle gates, the pilots and the basis sweep. rel-salt and Stage B are stretch goals until seconds per fit are measured. Pre-registration, the SupplySim projection, downloads and debugging come before any of these runs and usually take the first hours.

**Biggest levers on time and cost, in order:** (1) the number of fits (the cut design is 66 against 165); (2) whether full-batch fits or sampling is needed; (3) epochs, since most earlier fits hit the 50-epoch cap; (4) GPU speed, which matters least.

## 6. Next steps and cautions

1. Run the feasibility check on the Mac (rel-f1, rel-stack, rel-trial, then rel-salt): tables, foreign-key counts, directed edge types, nodes and edges, time-masking check, peak memory and seconds per epoch for one 2-layer width-64 mean-aggregation model. Write `spatial/feasibility.md`. "Fits" means peak below 18 GB and under 10 minutes per epoch.
2. From the result, choose a route in section 4, and decide the repo layout (new folder `spatial/` in the Temporal-SHARE repo, or a new repo; a new repo requires copying the model code and tests with the source commit and file hashes and passing all unit tests there before any run).
3. Write the pre-registration addendum before any run: datasets, tasks, one fixed feature encoder, sampler settings, seeds, caps, six primary comparisons, the Stage B decision rule and the claim ladder.
4. Run the shuffle gate on each dataset before ranking models on it. An earlier synthetic supply-chain world failed its own shuffle gate and was removed.
5. For SupplySim: read the generator README and config, check whether it scales, compute the smallest detectable difference.
6. Optional: planted supply-chain generator with many relation types and two regimes (one where relations share structure, one where each has its own pattern), passing the shuffle gate by construction.

**Cautions for any chat reading this.**
- The claim that shared bases or shared attention help on many-relation schemas is a hypothesis, not a result.
- Do not run any test split before the addendum is committed. Do not change model settings after seeing a test result.
- Do not choose a dataset because it will favour SHARE.
