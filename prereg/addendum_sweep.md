# Basis-count sweep: pre-registration addendum

Status: **final text, committed as `prereg/addendum_sweep.md`.** It becomes binding when the study owner writes its sha256 into `prereg/LOCK_sweep`. Until then, the sweep runner and the sweep analysis refuse every test-split read.

Drafted 2026-12-23 on branch `testing`, after Stage A finished. Every number here comes from the validation split, from the Stage A records' timing and memory fields, or from parameter counting. No test metric of any sweep arm exists.

The owner's decisions of 2026-12-23 are written in: the initialisation rescale (§5.1), two parts under one lock (§7), the reproduction gate (§11), the separate lock `prereg/LOCK_sweep` (§2), and rel-f1 deferred (§14).

---

## 1. Question

SHARE builds each directed edge type's weight as W_r = Σ_b a_rb V_b, with B shared basis matrices. Stage A fixed B = 10. On rel-trial, the sweep asks how the test metric depends on B, and how a model with one free weight matrix per directed edge type compares. In particular: does sharing at B = 10 cost accuracy, save parameters at equal accuracy, or improve accuracy, against free per-relation weights?

Each task gets its own answer. Results are not pooled across tasks.

## 2. Code state

The sweep is a new experiment. It does not change Stage A: `prereg/addendum.md`, `prereg/LOCK`, `runs/stageA/` and the Stage A reports are read only, never written.

Code commit: 5ccdb9547aeed72adca5fd46f5ff5aba29ebd515

The sweep runner starts only when all of the following hold. This is the Stage A rule, applied to this file and `prereg/LOCK_sweep`:
- the first whitespace-separated token of `prereg/LOCK_sweep` is the sha256 of the committed bytes of this file, and this file has no uncommitted change;
- `git status --porcelain` is empty for the whole tree;
- the commit X named on the `Code commit:` line above is HEAD or an ancestor of HEAD;
- `git diff --name-only X..HEAD` lists only paths under `prereg/`.

Every record carries HEAD, X and this file's sha256.

X contains the sweep runner (`src/spatial/sweep_runner.py`), the sweep analysis (`src/spatial/sweep_analysis.py`, which calls the Stage A statistics in `src/spatial/analysis.py` unchanged), the settings `full_relation_weights` and `init_match_bases`, and the lock code. Neither the runner nor the analysis can change after locking without breaking this rule.

Commands, run from the repository root on branch `testing`:
- Part 1: `caffeinate -i .venv/bin/python -m spatial.sweep_runner --part 1`. This runs the §11 gate first, then 50 study-outcome fits into `runs/sweep/`.
- After Part 1: `.venv/bin/python -m spatial.sweep_analysis --task study-outcome`.
- Part 2: `caffeinate -i .venv/bin/python -m spatial.sweep_runner --part 2`.
- After Part 2: `.venv/bin/python -m spatial.sweep_analysis --task study-adverse`.

Reports are written to `reports/sweep_results_<task>.md` and `.json`, with two SVG figures per task. They are committed only after both parts have finished.

**Test-split lock (owner decision 4).** Stage A's lock is in place, so Stage A's check (`prereg/LOCK` against `prereg/addendum.md`) would let any code read the test split. The sweep code does not use it. Before any test label is read or any test metric is computed or written, the sweep runner checks `prereg/LOCK_sweep` against the sha256 of `prereg/addendum_sweep.md`. `train.fit` runs test evaluation only when called with `test_lock=lock.SWEEP`, and checks that lock before any data is loaded; without it, `with_test=True` raises.

The rules are tested in `tests/test_sweep.py`:
- with Stage A's `LOCK` present and no `LOCK_sweep`, the sweep runner computes and writes nothing;
- a wrong first token in `LOCK_sweep`, a dirty tree, an X that is not an ancestor of HEAD, and a change outside `prereg/` after X are each refused.

The study owner writes `LOCK_sweep`. Smoke fits and the reproduction gate run with test evaluation switched off.

## 3. Data, tasks, metrics, sampler, features

All are identical to Stage A (`prereg/addendum.md` §2 to §5):
- **Data:** rel-trial from RelBench 3.1.0, at the same Hub snapshot.
- **Tasks:** `study-outcome` (ROC-AUC) and `study-adverse` (NMAE with the train-label SD), using RelBench's splits.
- **Model input:** the same feature encoder and the same temporal sampler.
- **Shape:** depth 3, fanout [10, 10, 10], batch 512.

There are 30 directed edge types (15 foreign keys, each forward and reverse).

## 4. Training settings

Identical to Stage A (§6): hidden 64, AdamW, lr 1e-3, weight decay 1e-4, gradient-norm clip 1.0, patience 4, at most 50 epochs, zero-initialised head, CPU only with deterministic algorithms, and a fresh process per fit. Seed handling is the same: `torch.manual_seed(s)`, training rng s, validation rng 10,000 + s, test rng 20,000 + s.

The only setting that varies is the relation-weight form (§5).

## 5. Arms (SHARE only, real edges)

SHARE is as in Stage A: a shared, relation-blind attention vector, with softmax over all incoming neighbours across relations.

| Arm | Setting | Relation weights per layer | Graph-layer parameters per layer | Model total (3 layers) |
|---|---|---|---|---|
| B = 1 | `n_bases=1` | 1 × 64 × 64 bases + 30 × 1 coefficients = 4,126 | 8,414 | 91,675 |
| B = 2 | `n_bases=2` | 8,192 + 60 = 8,252 | 12,540 | 104,053 |
| B = 4 | `n_bases=4` | 16,384 + 120 = 16,504 | 20,792 | 128,809 |
| B = 8 | `n_bases=8` | 32,768 + 240 = 33,008 | 37,296 | 178,321 |
| B = 10 (Stage A, reused) | `n_bases=10` | 40,960 + 300 = 41,260 | 45,548 | 203,077 |
| B = 30 (free per relation) | `full_relation_weights=True, n_bases=None` | 30 × 64 × 64 = 122,880, no coefficients | 127,168 | 447,937 |

- **Where the other parameters are:** every graph layer also has the self-loop W0 with bias (4,160) and the shared attention vectors (128). The model also has the feature encoder (66,368) and the head (65), the same in every arm.
- **Arm B = 30 is not 30 learnable bases with a 30 × 30 coefficient matrix.** It is the ported `SHARELayer` with `n_bases=None`: one independent [64, 64] matrix per directed edge type. It is reached through the setting `full_relation_weights=True` (`spatial.train.layer_n_bases`), and the ported layer is not edited.
- **Checks:** the parameter counts above are asserted in `tests/test_models.py::test_sweep_parameter_counts_at_30_relations`. Independence of the 30 matrices is tested in `test_free_relation_weights_are_independent`, and B = 1 in `test_one_basis`.

### 5.1 Initialisation (owner decision 1)

The ported Xavier-uniform initialisation does not start the arms at the same weight scale. Measured variance of the effective W_r with the standard initialisation (seed 0 on the rel-trial graph, layers 1 / 2 / 3):

| Arm | Before the rescale | Ratio to B = 10 (about) |
|---|---|---|
| B = 1 | 2.40e-5 / 3.29e-5 / 2.41e-5 | 0.13 |
| B = 2 | 7.06e-5 / 6.17e-5 / 5.24e-5 | 0.30 |
| B = 4 | 9.06e-5 / 1.08e-4 / 1.03e-4 | 0.47 |
| B = 8 | 1.71e-4 / 1.70e-4 / 2.06e-4 | 0.87 |
| B = 10 | 2.22e-4 / 2.07e-4 / 2.14e-4 | 1 |
| B = 30 (free) | 3.33e-4 / 3.33e-4 / 3.32e-4 | 1.56 |

On the basis path the expected variance is B × 2/(30 + B) × 2/(4,096 + 64B); on the free path it is 2/(4,096 + 1,920).

**Rule.** Every arm except B = 10 is rescaled after the standard initialisation (setting `init_match_bases=10`, `spatial.models.common.match_relation_init`; the ported layer is not edited):
- In each layer, the relation weights (the bases on the basis path, W_r on the free path) are multiplied by one factor, so that the variance over all entries of that layer's effective W_r equals the variance of the same layer of the B = 10 model built from the same seed.
- The B = 10 reference is built inside `torch.random.fork_rng`, from the RNG state at the start of the model's construction. Random-number consumption is therefore unchanged, and no other parameter changes.
- B = 10 is not rescaled. The setting is a no-op there, bit for bit, so the Stage A B = 10 records stay reusable.

**Result.** After the rescale, every arm's per-layer variance equals B = 10's to within a relative 1.4e-7 (seeds 0, 1, 2; the owner's tolerance was 5%). The factors are about 2.5 to 3.1 at B = 1, 1.8 to 2.0 at B = 2, 1.25 to 1.57 at B = 4, 1.02 to 1.16 at B = 8, and 0.79 to 0.82 at B = 30. This is tested in `tests/test_models.py::test_init_variance_matched_to_b10` and `test_init_match_is_a_no_op_at_b10`.

**Disclosure.** Only the variance over all entries of W_r is matched, layer by layer. Per-relation starting scales still differ between the paths:
- On the basis path, each relation's scale depends on its coefficient row. At B = 10, the per-relation variance in layer 1 ranges about 3-fold across the 30 relations, and more at small B (B = 1 ranges over two orders of magnitude, because each W_r is a_r × V).
- On the free path, all 30 relations start at nearly the same scale.

The initial distribution of weights across relations therefore still differs between arms, and the comparisons include that difference.

## 6. Reuse of the Stage A B = 10 records

The B = 10 arm is not refit. Its 20 records (2 tasks × seeds 0 to 9) are taken from `runs/stageA/` and matched by **explicit fields, never by `config_hash`**, because the hash includes the seed. A record is used only if:
- `task` ∈ {study-outcome, study-adverse}, `model` = "share", `mode` = "real", `seed` ∈ 0 to 9;
- `settings.n_bases` = 10, `settings.n_layers` = 3, `settings.fanouts` = [10, 10, 10];
- `code_commit` = `c40d7719cd644e15b60002f5d4890dc0613ab11f`;
- every other key of `settings` equals the sweep's settings, except that `full_relation_weights` and `init_match_bases` are absent from the Stage A records. Both are no-ops at B = 10: `full_relation_weights` is false there, and the `init_match_bases` rescale is skipped at B = 10 (tested bit for bit).

Exactly one record must match for each (task, seed), and its per-entity prediction file must exist. The analysis also requires the test entity ids to be identical across the six arms of a task. If any check fails, the analysis refuses.

The reused records come from Stage A's code commit and the new arms from X. The diff between `c40d7719` and X is listed in the run notes. The gate in §11 checks that X, with the rescale code in place, reproduces the Stage A B = 10 fit exactly.

## 7. Fits

| | Per task | Both tasks |
|---|---|---|
| New arms (B = 1, 2, 4, 8, 30) × seeds 0 to 9 | 50 | **100** |
| Reused (B = 10) | 10 | 20 |

**Two parts, one addendum, one lock (owner decision 2).**
- **Part 1:** study-outcome, 50 fits. It runs first.
- **Part 2:** study-adverse, 50 fits.
- Both run from the same commit X, under the same `LOCK_sweep`.
- After Part 1 finishes, its report is produced with the fixed analysis code only. Nothing changes between the parts: no setting, seed, arm, comparison or analysis choice.
- Holm is applied per task (§8), so splitting the run does not change the analysis.

## 8. Primary comparisons (three per task)

A positive difference means A is better: sign × (A − B), with sign +1 for ROC-AUC and −1 for NMAE.

1. SHARE B = 10 vs SHARE B = 30: is sharing free at the Stage A setting?
2. SHARE B = 4 vs SHARE B = 30
3. SHARE B = 1 vs SHARE B = 30

The statistics are those of Stage A §12, using the same code (`spatial.analysis`), extended only to accept these arms. That means:
- paired seed intervals with t(0.975, 9), seeds 0 to 9 in both arms;
- a paired entity bootstrap with 2,000 resamples and a fresh `numpy.random.default_rng(20261222)` per task, giving the same index sets as Stage A;
- Holm's procedure within each task across these three comparisons, applied separately to the seed and the bootstrap p-values, at 0.05;
- the labels "difference" (both Holm-adjusted p < 0.05 with signs agreeing), "equivalent" (both 90% intervals strictly inside ±δ, unadjusted, as in Stage A §12.4) and "no detectable difference";
- δ = 0.01 ROC-AUC for study-outcome and δ = 0.002 NMAE for study-adverse.

As in Stage A §12.5, study-outcome (825 test rows) is expected to be underpowered.

## 9. Exploratory (reported, never labelled, never promoted)

- B = 2 vs B = 30, B = 8 vs B = 30, and B = 1 vs B = 10, each with unadjusted seed and bootstrap intervals.
- The curve of the test metric (seed mean and 95% t-interval) against B, and against the total parameter count, for each task.
- **Curve shape**, described by a rule fixed here. Let m_B be the sign-adjusted seed mean, with higher better.
  - **flat:** max − min of m_B over all six arms is below δ.
  - **rising:** not flat, and B = 30 has the highest m_B.
  - **falling:** not flat, and B = 1 has the highest m_B.
  - **peak:** not flat, the highest m_B is at B ∈ {2, 4, 8, 10}, and both B = 1 and B = 30 are at least δ below it.
  - **plateau:** not flat, the highest m_B is at B ∈ {2, 4, 8, 10}, and at least one end is within δ of it.

  The shape is a description of seed means, not a test.

## 10. Reading of the result (fixed before running)

Each statement is made per task. A statement is made for "rel-trial" only when both tasks give the same label. Parameter savings are counted from §5: B = 10 has 244,860 fewer parameters than B = 30, which is 64% of B = 30's graph-layer parameters.

| Comparison 1 (B = 10 vs B = 30) | Reading |
|---|---|
| equivalent | Sharing at B = 10 costs no accuracy beyond ±δ on this task, with 64% fewer graph-layer parameters. |
| difference, B = 30 better | Sharing at B = 10 costs accuracy on this task against free per-relation weights. Stage A's RGCN and RGAT used the same shared basis, so all of Stage A's encoders were compared at a setting that loses accuracy against free weights on this task. |
| difference, B = 10 better | Sharing at B = 10 gives better accuracy than free weights on this task. That fits a regularising effect, but the sweep does not identify the mechanism. |
| no detectable difference | The sweep cannot say whether sharing at B = 10 costs accuracy on this task. |

| Comparisons 2 and 3 (B = 4, B = 1 vs B = 30) | Reading |
|---|---|
| B = 1 equivalent to B = 30 | B = 1 keeps one scalar gain per relation. Beyond that, 30 separate matrices add no detectable accuracy within ±δ on this task. |
| B = 30 better than B = 1 (difference) and B = 10 equivalent to B = 30 | Some relation-specific structure matters on this task, and B = 10 is enough to capture it. |
| B = 30 better than both B = 10 and B = 4 (difference) | Free per-relation weights beat sharing on this task, at both B = 10 and B = 4. |
| B = 1 better than B = 30 (difference) | Fewer relation parameters give better accuracy on this task. |
| no detectable difference everywhere | The sweep does not separate the arms on this task. No claim about the cost or benefit of sharing is made. |
| Any pattern not listed | Report the three labels and the curve shape as observed. No further reading is made. |

- **Standing disclosure:** every difference that involves an arm other than B = 10 is reported together with the §5.1 disclosure: per-relation starting scales still differ between the basis path and the free path.
- **No reading favours SHARE by default.** "No detectable difference" is never reported as equivalence.

## 11. Reproduction gate before the run (owner decision 3; validation only)

Refit Stage A SHARE B = 10, seed 0, on study-outcome, with the sweep code and the rescale code in place (settings: depth 3, `n_bases=10`, `init_match_bases=10`), and with test evaluation off. It must match the stored Stage A record **exactly**: the validation metric at every epoch, the training loss at every epoch, the number of epochs, the best epoch and the best validation metric. If anything differs, the difference is reported and the sweep stops. The tolerance is not loosened.

Result (2026-12-23, code `be47ee5`): **pass**. All 13 epochs' validation metrics and training losses are identical, as are the epoch count (13), the best epoch (8), the best validation metric (0.6654738450404084) and the parameter count (203,077). The only settings difference is `init_match_bases` (absent in Stage A, 10 in the refit). Details are in `reports/sweep_feasibility.md`.

Rerun from X (2026-12-23, HEAD = X = `5ccdb95`, `--gate-without-lock`, test evaluation off): **pass**. All 13 epochs are exactly equal, and so are the epoch count (13), the best epoch and the best validation metric (0.6654738450404084). The fit took 141 s and peaked at 12.39 GB. The only untracked file at the time was this addendum, still a draft in `prereg/`; the code was X exactly. The result is in `runs/sweep_pregate/gate_reproduction.json` (a run output, not committed).

`spatial.sweep_runner --part 1` runs the gate once more under `LOCK_sweep` before the first fit. Part 1 accepts only a gate result made under the locked addendum from X; this pre-lock result is not accepted. If that run differs in any way, Part 1 stops.

## 12. Time budget

Measured in validation-only smoke fits (seed 0; `reports/sweep_feasibility.md`).
- **Cost per epoch:** about 10.7 s for study-outcome and 34.5 to 34.9 s for study-adverse. It does not depend on B within about 1%.
- **Peak memory:** smoke fits (test evaluation off) peaked at 11.6 GB, and Stage A SHARE fits with test evaluation on peaked at 16.6 GB. Budget for up to about 17 GB. The 20 GB stop rule is unchanged. The difference is unexplained. It is not test evaluation: in every Stage A SHARE record the peak was reached during the training epochs, before test evaluation ran. Resident memory also varies between runs of identical computation: the reproduction fit (§11) peaked at 9.63 GB, against 11.56 GB for the same Stage A fit.
- **Typical:** smoke seconds per epoch × the Stage A SHARE mean epochs-to-stop (11.5 and 14.1), plus about 7 s of load per fit.
- **Upper bound:** every fit runs all 50 epochs, at the slowest single epoch measured (12.0 s and 37.1 s).

| Part | Task | Fits | Typical | Upper bound |
|---|---|---|---|---|
| 1 | study-outcome | 50 | 1.8 h | 8.4 h |
| 2 | study-adverse | 50 | 6.9 h | 25.8 h |
| | **Both** | **100** | **8.7 h** | **34.3 h** |

Each part's upper bound is under 30 h. The owner accepted the provisional 31.6 h as a worst case; the measured upper bound is 34.3 h, because it uses the slowest single epoch rather than the slowest fit's mean.

Disk: the records and per-entity prediction files for 100 fits come to well under 1 GB (ESTIMATE).

## 13. Stop rules

The run stops, reports and waits on any of these:
- peak memory over 20 GB;
- a failed fit, which is logged to `runs/sweep/failures.jsonl` and never retried silently;
- free disk under 20 GB;
- a download failure;
- any request for a credential;
- a failing test that cannot be explained.

**Elapsed-time checkpoint.** If a part's elapsed wall-clock time exceeds twice its typical estimate (3.6 h for Part 1, 13.8 h for Part 2), the run pauses and reports. No setting, arm, seed or analysis is changed.

Fits are resumable, and no setting changes after a test number exists. If the owner asks for partial test results during the run, only per-arm means and SDs are shown, the look is recorded in `reports/sweep_run_notes.md`, and nothing is changed.

## 14. rel-f1

Part 1b (rel-f1) is not part of this addendum. It is deferred to a separate dated addendum.
