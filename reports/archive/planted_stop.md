# Planted-graph control: Part B stop report (B8)

Date 2026-12-23. Branch `planted` (worktree SHARE-worktrees/planted), based on X = 5ccdb95. Validation only:
no planted test label was computed; prereg/LOCK_planted does not exist. Stop point B8: nothing further runs
until Murali reviews the draft addendum.

## Done

- **B1** `train.fit(..., data=(dataset, task))`; default still loads rel-trial. Planted test tables open only
  under `lock.PLANTED` (prereg/addendum_planted.md + prereg/LOCK_planted): `fit` refuses test_lock None,
  LOCK or LOCK_sweep on planted data and refuses LOCK_planted on rel-trial; the planted task's own
  `get_table("test")` and table-less `evaluate` go through LOCK_planted. B = 10 reproduction gate rerun on this
  code: passed, 13 epochs exactly equal, val 0.6654738450404084, 145 s, 11.79 GB.
- **B2** encoder flag `shared_relation_feature_map` (default False: no argument passed, encoder bit-identical
  to X: same state dict, outputs and RNG consumption, tested against X's encoder source). True: all tables but
  the entity table share one Linear, embeddings and bias. All five graph models; LightGBM unaffected.
- **B3/B4** `spatial.planted_runner`: graph fits (depth 2), LightGBM snapshot and snapshot + aggregates,
  oracle and row-oracle, batch plans with fresh process per fit, LOCK_sweep / disk / memory stops.
- **B5** gates G1 to G6 all pass (reports/planted_gates.md); diagnostic and target SDs reported there.
- **B6** generator-change log: no change.
- **B7** draft `prereg/addendum_planted.md` (uncommitted, in this worktree).

## Time estimate for the full design (378 fits: 7 cells x 9 arms x 3 generator seeds x 2 model seeds)

From the 69 validation-only fits (mean wall seconds per fit, signal cells): SHARE real 149, SHARE shuffled 209,
SHARE no-edge 6, RGCN 50, RGAT 207 (one fit only), GAT 40, GraphSAGE 27, LightGBM 8 and 9. One unit of a signal
cell = about 705 s; 6 signal cell-configurations x 6 units = 7.1 h. Null cell: SHARE fits stop after 5
epochs (30 s); assuming the same for the other arms, about 0.3 h. **Typical about 7.4 h; upper bound 15 h**
(2x, as for the sweep; RGAT's time rests on one fit). Peak memory 14.1 GB (limit 20). Test evaluation adds one
prediction pass per fit (seconds).

## Open decisions for Murali

1. Null-cell delta is degenerate (0.00001); P4 needs another delta (proposal: 0.0334).
2. Node features f0..f2 act as node identifiers for tree models (LightGBM snapshot 0.750 vs predict-the-mean
   0.897); keep, or drop before the lock.
3. The locked planted runner (preflight with the four conditions, with_test under LOCK_planted, analysis) is
   not written yet; it follows spatial.sweep_runner / sweep_analysis once the addendum is approved.
4. The relation-aware vs relation-blind contrast (P1) appears only with the shared map (planted_gates.md).

## Diff on the branch (listed, not shown; `git diff 5ccdb95..planted`)

- src/spatial/lock.py: PLANTED LockSpec; `guard_task(..., spec=STAGE_A)`.
- src/spatial/train.py: `data=` argument, PLANTED_TEST_LOCKS, `encoder_kwargs`.
- src/spatial/models/encoder.py, common.py: `shared_feature_group` option (default path unchanged).
- src/spatial/planted.py: generator (Phase 2 draft) + task name, `describe`, LOCK_planted guard, `cell_from_name`.
- src/spatial/planted_runner.py: new.
- tests/test_planted.py (18 tests), tests/test_planted_runner.py (4 tests): new.
- reports/planted_gates.md, reports/planted_stop.md: new.
