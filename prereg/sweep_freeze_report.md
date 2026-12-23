# Sweep freeze report (Part A, 2026-12-23 02:50 IST)

This report is kept in `prereg/` because only paths under `prereg/` may change on `testing` after the code commit X. It does not change `prereg/addendum_sweep.md` or its sha256.

## State

- **Code commit X:** `5ccdb9547aeed72adca5fd46f5ff5aba29ebd515`, pinned on the `Code commit:` line of `prereg/addendum_sweep.md`.
- **Addendum:** `prereg/addendum_sweep.md`, committed in `de10e0f`. Its sha256 is `e6120e417f794e0c9d6e80fda82ad4b696cd11c9b4f27c6c4df6cd1ff0bc235b`.
- **Lock:** `prereg/LOCK_sweep` does not exist. The runner refuses with `REFUSED: test split locked: prereg/LOCK_sweep does not exist` (exit 4) and writes nothing.
- **Descendant rule:** `git diff --name-only X..HEAD` lists only paths under `prereg/`, and the tree is clean.
- **Worktrees:** the `planted` and `relsalt` branches are created from X, in separate worktrees under `/Users/muralik/Documents/Programs/SHARE-worktrees/`. `src/spatial/planted.py` was moved into the `planted` worktree. Nothing from those branches lands on `testing` until the sweep is finished.

`git log --oneline -8` before this report's own commit:

```
de10e0f Sweep pre-registration addendum (pins code commit 5ccdb95)
5ccdb95 Sweep runner, sweep analysis and the LOCK_sweep check
45ff3cf train.fit refuses with_test=True until the sweep LOCK_sweep check exists
92470d6 Sweep feasibility report (validation-only smoke fits, reproduction gate)
be47ee5 Sweep: full_relation_weights setting and post-init variance match to B = 10
8742536 Fix test_this_repository_is_locked: require the Stage A lock to hold
1980e20 Add sweep and planted-graph prompt (documentation only)
50904d5 Phase 8: Stage A results
```

## Addendum changes in this round (draft, then final)

- **§5.1:** the rescale multiplies the bases on the basis path and W_r on the free path (already stated; kept).
- **§10:** both "initialisation option (a)" references are replaced by one standing disclosure.
  - Row "B = 1 equivalent to B = 30" is reworded: beyond a per-relation scalar gain, 30 separate matrices add no detectable accuracy within ±δ. The Stage A sentence is deleted.
  - Row "difference, B = 30 better" gains "on this task".
  - A new final row: "Any pattern not listed".
- **§12:** the memory budget:
  - smoke fits peaked at 11.6 GB, Stage A fits at 16.6 GB; the budget is about 17 GB, and the 20 GB rule is unchanged;
  - the difference is stated as unexplained. It is not test evaluation, because every Stage A peak was reached during training epochs. Identical computation also varies (9.63 GB vs 11.56 GB).
- **§13:** a pause when a part's elapsed time exceeds twice its typical estimate (3.6 h / 13.8 h).
- **§2:** X is filled in. The section describes what X contains, gives the run and analysis commands, and states the `test_lock` rule in `train.fit` and the refusal tests.
- **§11:** the result of the gate rerun from X is added. Part 1 reruns the gate under `LOCK_sweep` and accepts only a result made under the locked addendum.
- **Header:** the status line now says final text, binding once the owner writes `LOCK_sweep`.

## Reproduction gate from X (validation only)

Command: `spatial.sweep_runner --gate-without-lock --out runs/sweep_pregate`, run at HEAD = X.

The gate refit SHARE B = 10, seed 0, study-outcome, with `init_match_bases=10` and test evaluation off, and compared it with Stage A's record (code `c40d7719`). **It passed.** All 13 epochs' validation metrics, training losses and batch counts are exactly equal, as are the epoch count (13), the best epoch and the best validation metric (0.6654738450404084). The refit took 141 s and peaked at 12.39 GB.

## Tests

The full suite, run at `de10e0f`: **131 passed, 3 skipped**. The 3 skips are Stage A tests that apply only before Stage A's lock.

`tests/test_sweep.py` (31 tests) covers:
- with Stage A's `LOCK` present and no `LOCK_sweep`, the runner computes and writes nothing;
- each refusal: a wrong `LOCK_sweep` token, a dirty tree, X not an ancestor of HEAD, a change outside `prereg/`;
- the gate rules: exact match, failure stops Part 1, a pre-lock gate result is not accepted;
- Part 2 waits for Part 1;
- a failed fit stops the run and is logged;
- the pause at twice the typical time;
- reuse of the Stage A B = 10 records by explicit fields;
- the curve-shape rule;
- the analysis on synthetic records.

## Commands for the study owner

Run them from `/Users/muralik/Documents/Programs/SHARE` on branch `testing`.

1. Compute the sha256 of the committed addendum. Both lines must print `e6120e417f794e0c9d6e80fda82ad4b696cd11c9b4f27c6c4df6cd1ff0bc235b`:

   ```
   git show HEAD:prereg/addendum_sweep.md | shasum -a 256
   shasum -a 256 prereg/addendum_sweep.md
   ```

   Then write the lock and commit it. The runner needs a clean tree, so the lock must be committed:

   ```
   echo "$(git show HEAD:prereg/addendum_sweep.md | shasum -a 256 | cut -d' ' -f1)  prereg/addendum_sweep.md" > prereg/LOCK_sweep
   git add prereg/LOCK_sweep && git commit -m "Lock sweep addendum (sha256 in prereg/LOCK_sweep)"
   ```

2. Start Part 1 (study-outcome, 50 fits; the gate runs first), in the background, with progress on disk:

   ```
   PYTHONPATH=src nohup caffeinate -i .venv/bin/python -m spatial.sweep_runner --part 1 > runs/sweep_part1.log 2>&1 &
   tail -f runs/sweep_part1.log
   ```

   Records go to `runs/sweep/`. The run is resumable: rerunning the same command skips finished fits. It ends with `PART_1_DONE`.

   After Part 1: `.venv/bin/python -m spatial.sweep_analysis --task study-outcome`. Then Part 2:

   ```
   PYTHONPATH=src nohup caffeinate -i .venv/bin/python -m spatial.sweep_runner --part 2 > runs/sweep_part2.log 2>&1 &
   ```
