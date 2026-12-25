# Stage A prompt for Claude Code (blank repo, rel-trial)

How to use: open Claude Code inside an EMPTY folder that you have made for this study (for example `Spatial-SHARE`), then paste everything below the line. It works in phases and stops at gates. It does not run the final comparisons until you say so in chat.

Things I could not verify while writing this: the RelBench API names, the rel-trial task names and metrics, and which file in your repos holds which model. The prompt tells Claude Code to read the installed package and your repos and report, not to trust my memory.

---

# TASK

You are building, from an empty repository, the code and evidence for **Stage A (discovery)** of a spatial-encoder benchmark: does SHARE (shared-basis, relation-blind attention) differ from RGCN and RGAT on a many-relation relational database, **rel-trial** (RelBench v1). Work through Phases 0 to 7 in order. **Stop and report at every STOP.** Phase 8 runs only after the user writes "GO STAGE A" in chat.

This is a pure representation-learner benchmark. No use-case heads. A null or negative result is a valid result and is reported as it is. Nothing in this prompt asks you to make SHARE look good.

## HARD RULES

1. **Test split is locked.** No test-split metric is computed, printed or stored until Phase 8. Develop and gate on the **validation** split only. Implement the lock in code (Phase 6) and do not bypass it.
2. **No tuning per model.** One set of settings, identical for all models, written down before Phase 8. Do not change a model setting after seeing any result; if something is broken, fix the bug, say so, and rerun from the failing check.
3. **Do not trust any API name in this prompt.** Read the installed package's source and docstrings. Report differences.
4. **CPU only**, `torch.device("cpu")`. Do not use MPS. Set seeds, use `torch.use_deterministic_algorithms(True)` where the ops allow it, and log where it is not possible.
5. **Do not touch other repos.** You may read `/Users/muralik/Documents/Programs/Temporal-SHARE` and `/Users/muralik/Documents/Programs/HADES_v4` read-only to copy code (Phase 3). Never write into them.
6. **Failed checks stay.** Do not delete or overwrite a failing report; add a dated successor next to it.
7. **Stop conditions, any time:** free disk under 30 GB; peak memory over 20 GB; a download failure; anything that asks for a credential, token or login; a test that fails and cannot be explained. Report and wait.
8. Commit to git after each phase with a plain message. Do not push. Never commit data, `.venv`, run outputs or credentials.
9. Run long jobs under `caffeinate -i`. Run each seed in a **fresh process** (earlier work saw cross-process noise on edge-using fits).
10. Make no claims about model quality in any report. Report numbers and what was checked.

## PHASE 0. Environment and repo skeleton

1. Check: macOS, `python3 --version` (use 3.10 to 3.12 per what RelBench and PyTorch support; verify), free disk (`df -h .`), RAM, CPU count. Print them. Stop if disk is under 30 GB.
2. `git init`. Create a virtual environment `.venv` (use `uv` if installed, else `python -m venv`).
3. Install: `relbench`, `torch` (CPU build for Mac), `torch_geometric`, `lightgbm`, `pandas`, `pyarrow`, `numpy`, `scipy`, `scikit-learn`, `pytest`, `psutil`, `tqdm`. If RelBench's own extras (for example `torch_frame`) are needed to load the dataset, install them and note why. Save `requirements.lock` from `pip freeze` and record Python and package versions in `reports/env.md`.
4. Create the layout:
```
README.md                 one paragraph: purpose, rules, how to run
.gitignore                data/, .venv/, runs/, __pycache__/, *.pt, *.parquet
requirements.lock
PORTS.md                  every copied file: source path, source commit, sha256
src/spatial/__init__.py
src/spatial/data.py       load rel-trial, schema report, task tables
src/spatial/features.py   ONE fixed feature encoder
src/spatial/graph.py      build heterograph with timestamps, time-mask, shuffle
src/spatial/sampling.py   neighbour sampler wrapper (fixed fanout, seeded)
src/spatial/models/       share.py rgcn.py rgat.py gat.py sage.py common.py
src/spatial/controls.py   no-edge and shuffled-edge controls
src/spatial/baselines.py  LightGBM snapshot and LightGBM + neighbour aggregates
src/spatial/train.py      one fit: model, task, seed -> JSON record
src/spatial/lock.py       test-split lock
src/spatial/runner.py     resumable runner (Phase 8)
tests/                    one test file per module
prereg/                   addendum drafts (Phase 7)
reports/                  all reports, dated
```
5. Commit: "Phase 0: skeleton and environment".

## PHASE 1. Import rel-trial and report the schema (no modelling yet)

1. Using the RelBench loader (find the correct call in the installed package), download and load `rel-trial`. Run it on this machine; downloads can take a while and may be large. Print the disk used by the cache.
2. Write `reports/schema.md` containing: every table with row count, columns and dtypes, primary key, time column (if any); every **foreign key** (child table, column, parent table); the total number of FKs; the number of **directed edge types** if each FK gets one forward and one reverse type (this should be 2 x number of FKs; also note tables linked by more than one FK, and any many-to-many link tables).
3. List all tasks the package provides for rel-trial: name, type (classification, regression, link prediction), entity table, target column, time column, official metric, and the number of rows in train, val and test (counts only, no test labels or metrics). Mark which are **node-level** (entity classification or regression) and which are link tasks.
4. Report the licence text or license field for the dataset exactly as the package or dataset page states it.
5. **GATE G1.** The study needs at least about 20 directed edge types (at least 10 FKs). If it has fewer, or if it has fewer than 2 node-level tasks, mark G1 FAILED in the report.
6. **STOP.** Report the schema numbers, the node-level task list and the G1 result. Wait for the user to choose **two node-level tasks** (the user decides, you do not). Use no test data.

## PHASE 2. One fixed feature encoder, the graph, and time masking

Only after the user has chosen the two tasks.

1. **Feature encoder (the same for every model; fixed, simple):** numeric columns standardised (mean and std from the train rows only); categorical columns embedded by a learned lookup on a fixed vocabulary (cap the vocabulary, map the rest to "other"); timestamp columns converted to ages relative to the seed time; text columns dropped; missing values imputed and flagged with an indicator. Write exactly what it does into `reports/features.md`. No pretrained text encoder.
2. **Graph:** one node type per table. One directed edge type per FK plus its reverse. Every node and every edge carries a timestamp (use the row's time column; rows with no time column get the earliest time in the database and are marked "static"; list which tables are static).
3. **Time masking:** for a seed (entity, timestamp t), only nodes and edges with timestamp <= t may be used, at every hop. Implement through the sampler (PyTorch Geometric's temporal neighbour sampling is one option; or write your own). Fixed fanout per hop, seeded sampler. For the feasibility step use fanout [10, 10] as a placeholder only.
4. **Leakage test (must pass):** write a test that builds a mini graph with a known future row and proves that no future row is reachable within 2 hops of a seed at time t, for every edge type, forward and reverse. Also test on a sample of 200 real seeds from the chosen tasks' validation tables: assert that every sampled node and edge has timestamp <= seed time.
5. **Snapshot features for the tabular baselines** use the same as-of rule (the entity's own row at time t, plus the aggregates of Phase 5).
6. Commit: "Phase 2: features, graph, time mask". Write `reports/graph.md` (nodes, edges, directed edge types, static tables, test results).

## PHASE 3. Models, controls and ports

Source of truth for already-validated code: inspect **both**
- `/Users/muralik/Documents/Programs/Temporal-SHARE/src/l2.py` and its tests (this repo's Layer 2 module, 43 unit tests passing at last report), and
- `/Users/muralik/Documents/Programs/HADES_v4/ml/models/share.py` and `ml/models/graph_control.py` at git commit `f6a2200d09caf0d04bba3e284b5a5023d0c4ecba` (use `git show <commit>:<path>`).

Report first (in `reports/ports.md`) which of the five models, the two controls and the shuffle code each source contains, and their interfaces. Then, for every piece that exists, **copy it verbatim** into `src/spatial/ports/` (no edits), record source path, commit and sha256 in `PORTS.md`, and write a thin adapter in `src/spatial/models/` that conforms to one interface. Copy and run the source's own unit tests; they must pass before you adapt anything. For any model that does not exist in a source, implement it from the spec below and write new tests.

**Spec (all models: 2 layers, hidden 64, same fixed encoder input, same readout head, zero-initialised last layer):**

- **SHARE (full, B = 10).** `W_r = sum_b a_rb V_b` with B = 10 shared bases (one coefficient vector `a_r` per directed relation type). Attention score `e_ij = LeakyReLU(a^T [W_r h_i || W_r h_j])` with **one relation-blind vector a**. `alpha_ij = softmax_j(e_ij)` over **all** incoming neighbours of i **across relations**. Update `h_i' = sigma(W0 h_i + sum_r sum_{j in N_r(i)} alpha_ij W_r h_j)`. No SHARE-lite.
- **RGCN.** `h_i' = sigma(W0 h_i + sum_r (1/|N_r(i)|) sum_{j in N_r(i)} W_r h_j)`, with the same basis decomposition of `W_r` (B = 10).
- **RGAT (ARGAT variant).** Per-relation additive query/key attention, softmax across relations, same basis `W_r` (B = 10). It differs from SHARE only in the scorer. Do not implement WIRGAT.
- **GAT.** Relation-blind: one shared `W`, one attention vector, relations collapsed into one edge set.
- **GraphSAGE.** Mean aggregator, relation-blind, no attention.

**Controls (any model can be run in either control mode):**
- **No-edge:** only the self-loop path (`W0 h_i`); edges are not used.
- **Shuffled-edge:** per-relation permutation of edge endpoints, degrees and per-relation counts preserved, at least 50% of endpoints changed (assert it). Shuffle **once per seed before sampling**, on the full graph, keeping timestamps attached to the edge rows. Run the leakage test again on the shuffled graph.

**Loss and head (fixed, to be restated in the addendum):** binary cross-entropy for binary classification, L1 for regression; use each task's official metric from the package for evaluation.

**Training settings (all models):** AdamW, lr 1e-3, weight decay 1e-4, gradient clip 1.0, patience 4 on the validation metric, epoch cap 50, batch size to be chosen in Phase 6 and then frozen.

## PHASE 4. Unit tests (all must pass; paste the pytest summary)

Write tests for: output shapes; SHARE parameter count vs RGAT vs RGCN (print all three and the directed edge type count); basis sharing (changing a basis changes more than one relation's output); attention softmax sums to 1 across relations for SHARE and per relation-group for RGAT; no-edge equals the self-loop-only path; shuffle preserves degrees and per-relation counts and changes at least 50% of endpoints; shuffled graph still passes the time-leakage test; determinism (same seed, same process, same output); gradient flows to all parameters; a tiny overfit test (a model can fit 32 samples). Commit: "Phase 4: models and tests".

## PHASE 5. Tabular baselines (validation only)

`src/spatial/baselines.py`:
1. **LightGBM on snapshot features:** the entity row's as-of features only.
2. **LightGBM on snapshot features plus neighbour aggregates:** for each relation type, aggregates over neighbours with timestamp <= t: count and the mean (and std) of each numeric neighbour feature. Same time rule as the graph.
Fixed LightGBM parameters (write them down; no tuning), early stopping on validation, a tree cap. Report the validation metric for both, on both chosen tasks, with seed 0. Do not use the test split.

## PHASE 6. Feasibility, shuffle gate, and the test lock

1. **Lock first.** Implement `src/spatial/lock.py` so that any code path that reads test labels or computes test metrics raises an error unless `prereg/LOCK` exists and contains the sha256 of `prereg/addendum.md`, and `prereg/addendum.md` is committed in git. Write a test that proves the error is raised without it. The runner must not have a flag that bypasses it.
2. **Feasibility measurement** on one chosen task, one seed, validation only, for **SHARE**, **RGCN**, **RGAT** (real edges): run 3 epochs under `caffeinate -i` with `psutil` sampling peak resident memory. Record: peak RSS (GB), seconds per epoch, batches per epoch, and the batch size and fanout used. Also record time to load and build the graph. Extrapolate: time per fit = seconds per epoch x 50 (upper bound) and x 20 (typical); then time for the **Mac-only cut design** (SHARE, RGCN, RGAT real-edge; shuffled and no-edge for SHARE only; 2 tasks; 3 seeds = about 30 fits) and for a larger design with controls for all three (about 66 fits). Label every extrapolation as an estimate.
3. **GATE G2 (memory and time).** PASS if peak RSS < 18 GB and the upper-bound time per fit is <= 1.5 hours. Otherwise FAIL: say so plainly; do not change the batch size or fanout to squeeze under the gate unless you report the change and the user approves it.
4. **GATE G3 (graph matters), validation only.** On each chosen task, with SHARE and seed 0..2 in fresh processes: real edges vs shuffled edges vs no edges, plus the two LightGBM baselines from Phase 5. Report the validation metric for each, the mean and spread over seeds. PASS if (a) the real-edge mean beats the shuffled-edge mean by more than 2 times the larger of the two seed standard deviations, in the metric's good direction, and (b) the LightGBM + aggregates baseline is not within 2 times the real-edge seed standard deviation of real-edge SHARE (that is, the graph model is not simply matched by the flat baseline). FAIL otherwise. These thresholds are fixed here, before any result, and are not to be adjusted. State what each result would mean for the study in one sentence each. **If G3 FAILS, the study cannot discriminate encoders on this task; say so, do not search for settings that make it pass.**
5. Write `reports/feasibility.md` with all numbers, the gates, the sampler settings, and the machine state. Commit: "Phase 6: feasibility and gates".
6. **STOP.** Report G1, G2, G3, the extrapolated times, and a recommendation: run on this Mac, or rent a machine with at least 64 GiB RAM and a 24 GB GPU. Wait.

## PHASE 7. Pre-registration addendum (draft only)

Write `prereg/addendum_DRAFT.md` for the user to edit and approve. It must fix, before any test result exists: dataset and version; the two tasks and their official metrics; the feature encoder; sampler (fanout, batch size, seed handling); all training settings; the model list (SHARE B=10, RGCN, RGAT; plus GAT and GraphSAGE as exploratory, if the user wants them); the controls; the seeds (default 0, 1, 2, each in a fresh process); the LightGBM baselines and parameters; at most **six primary comparisons**, per task and not pooled (proposed: SHARE vs RGCN; SHARE vs RGAT; SHARE vs its shuffled-edge control; SHARE vs its no-edge control; SHARE vs LightGBM + neighbour aggregates; RGAT vs RGCN), with the statistic (mean difference over seeds with a 95% paired t-interval) and what counts as a tie; everything else labelled exploratory; the stop rules; the Stage B hand-off (what Stage A numbers will be passed on, and that Stage B settings are frozen from this file); and a statement that null and negative results are reported.
**STOP.** The user edits it, copies it to `prereg/addendum.md`, commits it, and writes its sha256 into `prereg/LOCK`. Do not do this for them.

## PHASE 8. Main runs (only after the user writes "GO STAGE A" and the lock is in place)

1. Build `runner.py`: takes the design from the addendum; for each (task, model, mode, seed) writes one JSON record to `runs/` (config hash, git commit, seed, validation and test metrics, epochs, best epoch, seconds, peak RSS, versions); **skips fits whose record already exists** so it is resumable after a crash, sleep or spot interruption; runs each fit in a fresh process; logs failures instead of hiding them.
2. Run under `caffeinate -i`. Report progress as completed fits over total and the running estimate of remaining time.
3. After all fits: `reports/stageA_results.md` with, per task, the table of mean test metric and 95% interval per model and mode, and the six primary comparisons with their intervals, in the order in the addendum. Also report parameter counts and seconds per fit. Say which comparisons were ties. Do not add comparisons that are not in the addendum to the primary set; extras go under "exploratory".
4. Commit: "Phase 8: Stage A results". Do not write conclusions beyond what the intervals show.

## REPORTING FORMAT (every STOP)

- Phase, what was done, gate results (PASS/FAIL with the numbers).
- Files created, commit hash.
- Anything that differed from this prompt (API names, task names, source files), with the exact error or output.
- What you need from the user next.
