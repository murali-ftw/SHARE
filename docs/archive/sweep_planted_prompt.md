# Prompt for Claude Code: basis-count sweep and planted-graph positive control

Paste everything below into Claude Code, started in the SHARE repo (`/Users/muralik/Documents/Programs/SHARE`, branch `testing`).

---

You are extending a finished, pre-registered study. Read this whole prompt before you do anything. Work in phases. At every line that says **STOP**, stop, report in the format given, and wait for my reply. Do not start the next phase on your own.

## Context (what already exists, do not change it)

Stage A is finished. It compared SHARE, RGCN, RGAT, GAT and GraphSAGE, plus controls and LightGBM baselines, on rel-trial (tasks `study-outcome` ROC-AUC and `study-adverse` NMAE), 10 seeds, depth 3, fanout [10, 10, 10], B = 10 basis matrices. Its addendum is `prereg/addendum.md` with `prereg/LOCK`, code commit `c40d7719cd644e15b60002f5d4890dc0613ab11f`. Its records are in `runs/stageA/`, its reports in `reports/`. Result: SHARE is equivalent to RGAT on both tasks, not distinguishable from RGCN, and relation-blind GAT/GraphSAGE and tabular baselines match or beat it.

**Do not edit, move, rename or re-run anything from Stage A.** Do not touch `prereg/addendum.md`, `prereg/LOCK`, `runs/stageA/`, or the Stage A reports. New work goes in new files: `prereg/addendum_sweep.md`, `prereg/addendum_planted.md`, `prereg/LOCK_sweep`, `prereg/LOCK_planted`, `runs/sweep/`, `runs/planted/`, and new files in `reports/`.

## Why these two experiments

Stage A showed ties. Two questions are left.

1. **Basis-count sweep.** SHARE builds each relation's weight as W_r = sum_b a_rb V_b with B shared matrices. Stage A fixed B = 10, and RGCN and RGAT used the same shared basis, so SHARE saved nothing against them. The sweep varies B, including a model with a free weight matrix per relation. It asks whether sharing costs accuracy, saves parameters at equal accuracy, or acts as a regulariser.
2. **Planted-graph positive control.** A synthetic graph where I know the true rule, to check that this pipeline can detect a SHARE advantage when one exists and a per-relation advantage when that exists. It also tests a new hypothesis, formed after Stage A, that SHARE helps when the share of edges per relation is heavily skewed. That hypothesis is a hypothesis, not a finding.

## Rules that apply to everything below

- **Pre-registration first.** For each experiment, write a dated addendum and commit it before any test-split number exists. The test split stays blocked in code until the matching `LOCK_*` file holds the sha256 of the committed addendum. **I write the lock files, not you.** Reuse the Stage A lock mechanism: the first whitespace-separated token of the lock file is the sha256 of the committed addendum, the runner refuses unless the tree is clean, the code commit X named in the addendum's `Code commit:` line is an ancestor of HEAD, and the diff X..HEAD touches only `prereg/`. Build and commit the runner and analysis code before the addendum names X.
- **No per-model tuning, no setting changes after a test number exists.** Same training settings as Stage A (hidden 64, AdamW lr 1e-3, weight decay 1e-4, clip 1.0, patience 4, epoch cap 50, zero-initialised head, deterministic CPU, fresh process per fit) unless the addendum states and justifies a change.
- **Validation only before the lock.** Pilots, gates and smoke fits read validation metrics only. Never print, log or save a test metric before the lock. If I ask to see partial test results during a run, show only per-arm means and SDs, record the look in the run notes, and change nothing.
- **Null and negative results are reported.** No result is dropped. Failed fits are logged to `failures.jsonl`, never retried silently.
- **The analysis is fixed in the addendum before the run.** Reuse the Stage A analysis code (`spatial.analysis`) for paired seed intervals, paired entity bootstrap (2,000 resamples), Holm correction on both p-value types, and the labels "difference", "equivalent" (two one-sided tests, 90% intervals inside +-delta), "no detectable difference". Extend it; do not rewrite the logic that Stage A used.
- **Time budget.** Measure seconds per fit in smoke runs, then write a typical-case and an upper-bound budget into each addendum. If an upper bound exceeds 30 hours for any one part, stop and tell me.
- Keep the 5 existing tasks as they are. Add new ones with `TaskCreate` for each phase and mark them done as you go.

---

## Phase 0: check the repo state

1. Confirm the branch is `testing`, the tree is clean, and `prereg/LOCK` still matches the sha256 of `prereg/addendum.md`. Report any mismatch and stop.
2. Confirm that the Stage A records for SHARE at B = 10, both tasks, seeds 0 to 9, exist in `runs/stageA/`, and print which fields identify the settings (model, B, depth, fanout, seed, commit).
3. List the code that implements SHARE's basis (`W_r = sum_b a_rb V_b`) and tell me whether it already has a flag for the number of bases and whether any option gives a free matrix per directed edge type.

**STOP.** Report 1 to 3 in at most 15 lines.

## Phase 1: basis-count sweep, design and addendum draft

### Design (propose; I will approve before the lock)

- **Model:** SHARE only, as in Stage A (shared relation-blind attention vector, softmax over all incoming neighbours across relations). Everything fixed except B.
- **Arms:** B in {1, 2, 4, 8, 10, 30}.
  - B = 10: reuse the Stage A SHARE records. Do not refit. Verify the settings match exactly and say so in the addendum.
  - B = 30 means **a free weight matrix for each of the 30 directed edge types, with no coefficients**. Implement it as an explicit option (e.g. `full_relation_weights=True`), not as 30 learnable bases with a 30 x 30 coefficient matrix, which would be a different model. Print the parameter counts of the graph layers for every arm and check that B = 30 has 30 x 64 x 64 weights per layer.
- **Dataset and tasks, Part 1a:** rel-trial, tasks `study-outcome` and `study-adverse`, same splits, same sampler, same feature encoder, depth 3, 10 seeds (seeds 0 to 9, same as Stage A).
- **Fits to run:** 5 new arms x 2 tasks x 10 seeds = 100 fits.
- **Optional Part 1b (I decide at the next STOP, do not build it yet):** rel-f1 with tasks `driver-dnf` (ROC-AUC), `driver-top3` (ROC-AUC) and `driver-position` (MAE). Its test sets are small (702 to 760 rows), so it needs 20 seeds, its own schema and edge-type coverage report, and its own depth chosen by the same rule as Stage A (smallest number of hops that reaches every edge type with a visible edge at the validation seed time). Give me its count of foreign keys, directed edge types and the edge-type coverage table, and wait.
- **Primary comparisons per task (3, Holm-corrected within the task):**
  1. SHARE B = 10 vs SHARE B = 30 (is sharing free at the Stage A setting?).
  2. SHARE B = 4 vs SHARE B = 30.
  3. SHARE B = 1 vs SHARE B = 30.
  Use the Stage A analysis rules and the same equivalence margins (0.01 AUC for `study-outcome`, 0.002 NMAE for `study-adverse`).
- **Exploratory:** B = 2 and B = 8 vs B = 30, B = 1 vs B = 10, the full curve of metric against B and against parameter count, and a plain-language read of the curve shape (flat, plateau, peak, rising).
- **Pre-registered reading of the result.** Write, before running, what each pattern will be called. Example: "if B = 10 vs B = 30 is labelled equivalent on both tasks, the sweep supports: sharing at B = 10 costs no accuracy on rel-trial". Do not write the reading to favour SHARE. Include the case where B = 30 clearly beats B = 10, and the case where B = 1 matches everything.

### Work to do

1. Write `reports/sweep_feasibility.md`: parameter counts, memory and seconds per fit from 1-seed smoke fits on validation data for B = 1 and B = 30 on both tasks (these are the cheapest and most expensive arms). Estimate the typical and upper-bound time for all 100 fits.
2. Draft `prereg/addendum_sweep_DRAFT.md` with: question, arms, tasks, seeds, Stage A reuse rule, primary and exploratory comparisons, the reading of results, time budget, stop rules (peak memory above 20 GB, a failed fit, free disk below 20 GB), and the line `Code commit: <sha>` to be filled after the runner is committed.

**STOP.** Report: parameter counts per arm, smoke times and memory, the time estimate, the path of the draft, and the questions you want me to decide (including whether to build Part 1b). Do not build the runner until I answer.

## Phase 2: planted-graph generator, design and validation-only gates

### What it is

A synthetic relational database in the same format the Stage A pipeline already reads (tables, foreign keys, row time columns, a task table with train, validation and test splits cut by time). That way every model, sampler, control and analysis step runs unchanged. If the pipeline cannot read it unchanged, say so and stop.

### Schema

- One entity table `nodes` (the seed table; each row has a time and a few numeric features).
- R **relation tables** `rel_1 ... rel_R`, each a child table with one foreign key to `nodes`, a row time, and a numeric feature vector `x` of dimension 8. Each foreign key gives one forward and one reverse directed edge type, so the models see 2R directed edge types. Report **both R and 2R** everywhere, and compare B with 2R.
- Seed rows are the entities to predict; a task table gives (node, time, target).

### The planted rule

For node i at time t, the target is a regression value:

`y_i(t) = sum over r of s_r * ( u_r . mean of x_j over rows j of rel_r linked to i with time <= t ) + noise`

- `u_r` is a unit vector in dimension 8 for each relation.
- `s_r` scales each relation's term so that **every relation contributes the same variance to y**, whatever its number of rows. (Without this, rare relations would not matter and skew could not be tested.)
- Noise is Gaussian, with its variance set so that the oracle explains a fixed fraction of the variance (propose a value and justify it).
- **Regimes:**
  - **shared:** `u_r = sum_k c_rk v_k` with K = 3 latent patterns v_1..v_3 and random mixing coefficients c_rk, so that the relations are mixtures of a few shared patterns (the structure SHARE assumes; K < B = 10 so B = 10 can represent it).
  - **distinct:** each `u_r` drawn independently at random (the structure per-relation models assume).
- **Skew:** the number of rows in relation r (before time masking) is either **uniform** (equal across relations) or **heavy-tailed** (Zipf-like, with the largest relation about 50 times the smallest), with the total number of rows held the same across the two skew settings.
- **Null cell:** a cell where the relations carry no signal (`s_r = 0`), to check that nothing is found when nothing exists.

### Grid

R in {5, 10, 30, 60} x skew in {uniform, heavy-tailed} x regime in {shared, distinct} = 16 cells, plus 1 null cell. Propose the number of entity rows and the total relation rows so that the smallest test set is at least 2,000 rows and a fit takes seconds to a few minutes on the Mac. Same depth and fanout as Stage A, unless the validation edge-type coverage rule says otherwise (apply the Stage A rule and report it).

### Gates (validation data only; write `reports/planted_gates.md`)

For one or two representative cells, plus the null cell, report:
1. **Oracle:** validation NMAE of the true rule (this is the best possible), the no-edge model, and the tabular LightGBM with neighbour aggregates.
2. **Shuffle gate:** SHARE with real edges vs cohort-preserving shuffled edges. Real must beat shuffled by more than 2x the larger seed SD (5 seeds). If it fails in cells where the rule says signal exists, stop and tell me; the generator is broken.
3. **Null gate:** in the null cell, real and shuffled edges must be equivalent and no model may beat the no-edge model beyond seed noise.
4. **Learnability:** does SHARE reach within a stated fraction of the oracle in the largest cell? If no model gets close to the oracle anywhere, the experiment cannot detect anything. Say so.
5. **Check the statistics before the lock:** state the smallest difference in NMAE that the planned seeds and test size could detect, so we know in advance what the grid can and cannot show.

Do not print or save any test metric in this phase.

**STOP.** Report the generator summary (schema, rule, sizes), the gates table, any failures, and the smallest detectable difference. Wait for my approval of the generator. Do not change the generator after I approve it.

## Phase 3: planted-graph addendum draft

After I approve the generator, draft `prereg/addendum_planted_DRAFT.md` with:

- **Question.** In which regimes does SHARE differ from RGCN and RGAT, and does that difference depend on the number of relations and on skew?
- **Models:** SHARE, RGCN, RGAT, GAT, GraphSAGE, no-edge SHARE, cohort-shuffled SHARE, LightGBM with neighbour aggregates. Same code as Stage A, same parameter settings (B = 10).
- **Seeds and replication:** propose 5 independently generated graphs per cell x 2 model seeds (10 fits per model per cell). State the unit of the paired analysis (pair by generator seed and model seed) and the bootstrap unit (test entities).
- **Delta (equivalence margin):** define it as a fixed fraction (propose 10%) of the validation gap between the no-edge model's NMAE and the oracle's NMAE, computed on validation only and written into the addendum as a number per cell before the lock.
- **Primary comparisons (propose a small number, with Holm correction stated):**
  1. In each of the 16 cells, SHARE vs RGCN and SHARE vs RGAT (32 comparisons, Holm over all 32).
  2. Two contrasts on the difference (SHARE minus RGCN): the effect of heavy-tailed minus uniform skew (averaged over R = 30 and 60, within the shared regime), and the effect of R = 60 minus R = 5 (within the shared regime, uniform skew). State how their intervals are computed.
  3. Controls: in every cell with signal, SHARE vs cohort shuffle and vs no edges must show a difference, or the cell is marked "invalid" and excluded from the primary comparisons before any model comparison is read. Define this rule exactly.
  4. The null cell: SHARE vs RGCN and SHARE vs RGAT must be labelled "equivalent"; otherwise the pipeline has a false-positive problem and the report must say so.
- **Predictions, written before running, and each able to fail:**
  - Shared regime: SHARE equivalent to or better than RGCN and RGAT, with fewer parameters at large R.
  - Distinct regime: RGCN or RGAT equivalent to or better than SHARE.
  - The skew hypothesis: the advantage of SHARE over RGCN grows with skew and with R. Also write the alternative that I expect may be true, that the advantage grows with skew but not with R, and the alternative that nothing varies.
- **Reading of the result** for each pattern, written to be honest about a pipeline that cannot detect planted differences ("the Stage A tie is uninformative").
- **Time budget:** measured seconds per fit x number of fits, typical and upper bound.
- **Stop rules** as in Stage A, plus: any cell whose oracle gap is too small to detect a difference of delta is marked "uninformative" in advance.
- `Code commit: <sha>` line to be filled in after the runner is committed.

**STOP.** Report the path of the draft, the count of fits, the time estimate, and the list of choices I must approve. Do not build the runner.

## Phase 4: build and commit the runners and analysis

After I answer, apply my changes to both drafts. Then:

1. Build the sweep runner (`runs/sweep/`) and the planted runner (`runs/planted/`) on the Stage A runner pattern: one fresh process per fit, one JSON record per fit with model, arm, task, seed, commit, settings hash, validation and test metrics and timing, resumable (finished fits are skipped on restart), failures to `failures.jsonl`, the test split blocked until the matching lock matches.
2. Extend `spatial.analysis` for the new comparisons and write the report generators (`reports/sweepResults.md`, `reports/plantedResults.md`, with matching `.json`). Include the figures: metric against B and against parameter count with intervals for the sweep; the difference SHARE minus RGCN by cell for the planted grid.
3. Run all the tests, including the Stage A tests, and add tests for `full_relation_weights` (B = 30 has an independent matrix per edge type), for B = 1, and for the generator (the planted rule reproduces the target when evaluated with the true parameters; the oracle's validation score is as stated).
4. Commit the code. Put the commit sha in the `Code commit:` line of each draft, rename the drafts to `prereg/addendum_sweep.md` and `prereg/addendum_planted.md`, and commit them. **Do not write any lock file.**

**STOP.** Report both commit shas, both addendum sha256 values, the test results, and the exact commands I must run to write each lock file. Wait for me to write the locks and say "GO SWEEP" or "GO PLANTED".

## Phase 5: run (only after "GO SWEEP" or "GO PLANTED")

Run the part I name, from the committed runner, in the background with progress written to disk, so a closed laptop lid does not lose finished fits. After the run, generate the report from the fixed analysis code and write `reports/sweep_run_notes.md` or `reports/planted_run_notes.md` with: fits completed, failures, wall time against the estimate, peak memory, commits, addendum sha256, and any interim looks.

**STOP.** Report the summary and the paths. Do not interpret the results into a story. I will do that with you afterwards.

## Do not

- Do not change SHARE, RGCN or RGAT code except to add the free-per-relation-weights option and the settings flags the addendum needs, and show me the diff before committing.
- Do not use a test metric to choose a seed, B, a cell, a delta or an exclusion.
- Do not add models, cells or tasks that are not in the committed addendum. New ideas go in a new dated addendum.
- Do not paste credentials, tokens or keys anywhere.
