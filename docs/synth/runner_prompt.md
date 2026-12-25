# Prompt for Claude Code: locked runner and analysis for the planted study

Paste everything below into Claude Code, started in SHARE4 (`/Users/muralik/Documents/Programs/SHARE4`, branch `final`).

---

You are building the locked runner and the analysis for a pre-registered study. Read this whole prompt first. Then read, in this order: `docs/synth/addendum_planted_DRAFT.md` (the design; it is the spec), `docs/synth/decisions.md`, `src/spatial/lock.py`, `src/spatial/runner.py` (`preflight`, `RunRefused`), `src/spatial/sweep_runner.py` and `src/spatial/sweep_analysis.py` (the pattern to follow), `src/spatial/analysis.py`, `src/spatial/planted_runner.py`, `src/spatial/train.py`, `src/spatial/code_version.py`, `src/spatial/devices.py`, `tests/test_runner.py`, `tests/test_sweep.py`.

## Rules (all of them are binding)

- **Do not commit, push, stash, create branches, worktrees or folders, or move or rename anything.** I run every git command. Leave the tree uncommitted and tell me which files changed.
- New files only the ones named below. Edit existing files only where a task below says so, and keep each edit minimal. **Do not edit** the generator (`planted.py`), the models, `train.SETTINGS`, the gate code (`planted_gates.py`), anything in `prereg/`, `reports/planted_gates.md`, or the Stage A files.
- **Never write a `LOCK*` file.** They are mine.
- **No test label and no test metric is read, printed or saved while you work.** Tests use toy data and synthetic records only. No network, no downloads, no SSH, no GPU. CPU only.
- No setting of any fit changes: hidden 64, depth 2, fanouts [10, 10], batch 512, AdamW, patience 4, at most 50 epochs, and the rest of `SETTINGS`.
- If something here conflicts with the existing code, **stop and ask**. Do not pick a different route.

## Task 1: `plan("full")` in `planted_runner.py`

Define `plan("full")` as the 378-fit design (addendum section 4): cells 1 to 7, generator seeds 0, 1, 2, model seeds 0, 1, nine arms per cell (SHARE real, SHARE `shuffled_cohort`, SHARE `none`, RGCN, RGAT, GAT, GraphSAGE, `lgbm_snapshot`, `lgbm_snapshot_agg`). Cells 1 to 5 use the shared map, cells 6 and 7 are the heavy shared and heavy distinct cells without it. Use the existing `cell_name`, `key` and tuple format. Assert 378, no duplicates, 126 per generator seed. Set `TYPICAL_HOURS["full"]` to 2.5 (GPU estimate, addendum section 11). `--dry-run` must print the count. Add a test.

## Task 2: the locked runner, new file `src/spatial/planted_main.py`

Model it on `sweep_runner.py`. Command: `PYTHONPATH=src python -m spatial.planted_main --device cuda` (also `--list` and `--dry-run`, which touch no data).

- **Start conditions**, checked by the parent and again in every fit process before any data is read: `runner.preflight(spec=lock.PLANTED)` (the lock holds the sha256 of the committed `prereg/addendum_planted.md`; clean tree; the `Code commit:` X is an ancestor of HEAD; `git diff X..HEAD` touches only `prereg/`).
- **Version rule.** Refuse to start if `code_version()` returns "unknown", "dirty", or a version read from a `COMMIT` file. The main run needs a real `.git`.
- **One batch at a time.** Refuse to start when another `planted_main` or `planted_runner batch` process is alive (use a PID file in the output folder, checked with a liveness test, plus a scan of the process list). Add a test with a fake PID file.
- **Test evaluation.** Graph fits go through `train.fit(..., with_test=True, test_lock=lock.PLANTED, data=...)`. LightGBM fits get test evaluation through the lock the same way `runner.py` does it for Stage A (never an unguarded path). Every record stores `val_metric`, `test_metric`, device, torch and CUDA versions, `git_commit`, `code_commit`, `addendum_sha256`, cell, generator seed, arm, model seed, `shared_map`, epochs, seconds, peak GPU and host memory.
- **Devices.** Graph arms on the given device with the memory-fraction call as the first CUDA call (use `devices.py` as `planted_runner` does). LightGBM on the CPU. Refuse to mix devices in one output folder.
- **Output** to `runs/planted_main/` (one JSON, one log, one `.npz` per fit). Resumable: skip a fit whose record exists, but only if its `code_commit` and `addendum_sha256` match; otherwise refuse.
- **Failures** go to `failures.jsonl` and the runner continues. Never rerun a failed fit automatically or with different settings. Exit non-zero at the end if any failed.
- **Stops and pauses**, as the sweep runner: free disk under 30 GB, peak memory stop, pause (distinct exit code) when elapsed time exceeds 2 × `TYPICAL_HOURS["full"]`, resume with `--past-checkpoint`.
- The parent imports neither torch nor LightGBM.

## Task 3: mechanism summaries (SHARE and RGAT fits only)

After training, on the **validation** seeds only, write `<key>.mech.npz` next to the record:
- per layer, the mean attention weight per directed edge type (60 types), accumulated over all validation batches, not just the last one (the layers keep only the last batch's `alpha`; use forward hooks in a helper, and do not edit the layer math);
- for SHARE, the relation-to-basis coefficient matrix per layer (60 × 10).

It must not change training or any metric. Add a test on a toy graph, on CPU with deterministic algorithms: with and without saving, the fit gives identical per-epoch validation metrics and identical best epoch. The default path of `train.fit` stays bit-identical when the option is off.

## Task 4: analysis, new file `src/spatial/planted_analysis.py`

Spec: addendum sections 7 to 10. Reads only the records (their `test_metric` and `val_metric`) and the δ table; it reads no label, task or generator.
- δ constants: cell 1 0.0296, cell 2 0.0309, cell 3 0.0357, cell 4 0.0342, cell 5 0.0296, cell 6 0.0357, cell 7 0.0342. Put them in one dict, and add a test that fails if they differ from the table in `prereg/addendum_planted.md` once that file exists (skip while it does not).
- Unit: generator seed. Per cell and arm, average the 2 model seeds, then paired differences over the 3 generator seeds, sign-corrected so positive means the first arm is better (NMAE: lower is better). 95% interval: mean ± t(0.975, 2) × SD / √3; 90% interval for equivalence: t(0.95, 2); two-sided paired t-test p-values. Sensitivity row: the 6 paired (generator × model seed) differences, 5 degrees of freedom.
- Comparison lists, Holm families, labels ("difference", "equivalent", "no detectable difference"), the null-cell and map-off equivalence checks and the relation-aware vs relation-blind pairs exactly as in addendum section 7. Equivalence is unadjusted. "No detectable difference" is never worded as equivalence.
- Exploratory section: GAT and GraphSAGE against every arm; the skew contrast (SHARE − RGCN, heavy minus uniform cells, matched regime); regime contrast; validation numbers; seconds; memory; parameter counts. No labels, no Holm.
- Output: `reports/planted_results.md` (tables: per cell and arm mean and SD, then each comparison with both intervals, p-values, adjusted p-values and label) and `reports/planted_results.json`. State in the header which commit, addendum sha256 and device the records come from, and that GPU runs are not bit-reproducible.
- Tests on synthetic records only: an obvious difference in each direction, no difference, an equivalent pair, the sign for NMAE, Holm on a known vector, missing-record handling (the analysis must refuse and name the missing keys).

## Task 5: finish

Run the full test suite on the CPU: `PYTHONPATH=src .venv/bin/python -m pytest -q` (or the venv the repo uses). Add one line to `docs/synth/progress.md`, step 8, saying what exists now. Do not touch other docs.

## Report format (at most 25 lines)

1. Files added and files changed, one line each, with what changed.
2. The exact commands: `--list`, `--dry-run`, the real run, the analysis.
3. Test counts (passed, failed, skipped) and any skip with its reason.
4. Anything that conflicted with this prompt, or that you decided on your own. Say it plainly.
5. Confirm: no test label read, no LOCK written, nothing committed, no file in `prereg/` touched.
