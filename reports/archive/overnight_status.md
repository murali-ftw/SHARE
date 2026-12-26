# Overnight status, 2026-12-23

Order run: A, then C, then B, without pauses. No genuine stop occurred. `prereg/LOCK_sweep` never appeared
(checked before every heavy step), peak memory stayed at or below 14.1 GB, free disk stayed above 200 GB,
no fit failed, and no test label or test metric was computed or saved anywhere.

This file is committed on branch `planted`, not on `testing`: any commit on `testing` outside `prereg/`
would break the sweep runner's start rule (`git diff X..HEAD` may touch only prereg/).

## What finished

| Part | Branch | Commits | Wall time (from commit times; approximate) |
|---|---|---|---|
| A: sweep code, addendum, freeze report | `testing` | 92470d6, 45ff3cf, 5ccdb95 (= X, pinned code commit), de10e0f (addendum), daf0982 (freeze report) | finished 02:47 (work from the consolidated message, about 02:20 to 02:47) |
| C: rel-salt data facts (read-only, training rows only) | `relsalt` | 7930747 | about 02:47 to 02:53 (most of the checks had run earlier) |
| B: planted control, through the B8 stop | `planted` | 9b5c7ba (B1, B2), 5b2dfb2 (B3 to B8), this file | 02:53 to about 04:50 (gate and diagnostic fits 03:05 to 04:41) |

- Sweep addendum sha256: `e6120e417f794e0c9d6e80fda82ad4b696cd11c9b4f27c6c4df6cd1ff0bc235b`.
- Part A reports: reports/sweep_feasibility.md and prereg/sweep_freeze_report.md on `testing`.
- Part C report: reports/relsalt_stage12.md on `relsalt`.
- Part B reports: reports/planted_gates.md and reports/planted_stop.md on `planted`. All six planted gates pass;
  no generator change. Draft prereg/addendum_planted.md is uncommitted in the planted worktree.

## What stopped, and why

- Part B stopped at its planned stop point B8: the full planted design (378 fits, about 7.4 h typical,
  15 h upper bound) waits for the addendum review and LOCK_planted. The locked planted runner and its analysis
  are not written yet.
- Part C judgement call: the upstream SAP SALT repository is gated (HTTP 401, login required). I did not log in
  or ask for a credential; the licence question (upstream CC BY-NC-SA 4.0 vs RelBench CDLA-Permissive-2.0, no
  licence in the rel-salt README) is reported unresolved.

## What Murali must do next

1. On `testing` (repo root), write and commit the sweep lock with the A7 commands:
   ```
   git show HEAD:prereg/addendum_sweep.md | shasum -a 256     # expect e6120e41...235b
   echo "$(git show HEAD:prereg/addendum_sweep.md | shasum -a 256 | cut -d' ' -f1)  prereg/addendum_sweep.md" > prereg/LOCK_sweep && git add prereg/LOCK_sweep && git commit -m "Lock sweep addendum (sha256 in prereg/LOCK_sweep)"
   ```
2. Start sweep Part 1: `PYTHONPATH=src nohup caffeinate -i .venv/bin/python -m spatial.sweep_runner --part 1 > runs/sweep_part1.log 2>&1 &`
   (after Part 1, Part 2: `PYTHONPATH=src nohup caffeinate -i .venv/bin/python -m spatial.sweep_runner --part 2 > runs/sweep_part2.log 2>&1 &`)
3. Review the draft planted addendum, /Users/muralik/Documents/Programs/SHARE-worktrees/planted/prereg/addendum_planted.md.
   Open decisions there and in reports/planted_stop.md: (a) the null-cell delta is degenerate (proposal 0.0334);
   (b) keep or drop node features f0..f2, which act as node identifiers for LightGBM; (c) the P1 contrast exists
   only with the shared relation feature map.
4. rel-salt: decide on the licence question and the gated upstream before any further rel-salt stage.

---

# Follow-up to the review (2026-12-23, morning)

`prereg/LOCK_sweep` did not exist during this work and no sweep process ran, so the heavy-work pause was not
in force; the only fits were the three RGAT timing fits (2e), each preceded by the lock check. Nothing committed
to `testing`; nothing pushed; no test label read; no credential used.

## 1. Copies

Copied to ~/Downloads (outside every repo), as they stood before the review changes: addendum_planted.md,
planted_gates.md, relsalt_stage12.md, overnight_status.md. The updated addendum and gates log are in the planted
worktree (below).

## 2. Planted generator fixes (branch `planted`, commit ea4efab; addendum still uncommitted)

- **(a)** Nodes carry one constant column `const` = 1.0 instead of f0..f2. The f0..f2 draw is kept and
  discarded, so relation rows, directions, scales and targets are bit-identical to before (tested against the
  generator at 5b2dfb2). Encoder input for nodes: const value, its missing indicator, age.
- **(b)** Gate G7 in every cell (spatial.planted_gates): mean_pred - LightGBM snapshot <= delta_cell. The
  generator change is logged in reports/planted_gates.md as "found in review (node identity via fixed
  features), not from model comparisons". For reference, the first run would have failed G7 in R30 heavy
  distinct (0.147 > 0.0334).
- **(c)** Null-cell tolerance = the smallest delta among the four signal cells (provisional 0.0296, from the
  first run; final from the rerun). P4: each of the 8 arms' 90% intervals (unit and bootstrap) vs no-edge
  strictly inside +/- that tolerance.
- **(d)** P5 added: cells 6 and 7 (shared map off), relation-aware (SHARE, RGCN, RGAT) vs relation-blind (GAT,
  GraphSAGE), 6 pairs per cell, stated prediction: tie (equivalent within the cell's delta), with the note that
  table identity hands relation identity to blind models. To keep one prediction per pair, P1 now covers cells 2
  and 4 only (the earlier draft also listed cell 7, whose SHARE vs GAT / GraphSAGE pairs are now in P5).
  Holm families: cells 1, 3: 3; cells 2, 4: 5; cell 5: 8; cells 6, 7: 9.
- **(e)** RGAT, three validation fits (R30 heavy distinct g0, seeds 0 to 2, fixed generator): 157, 151, 150 s,
  mean 153 s, 26 to 27 epochs, peak 10.3 GB. Full-design budget in the addendum §10: typical 6.8 h; pause rule
  at 2 x typical = 13.6 h (runner exit 6, resume with --past-checkpoint), as the sweep.
- **(f)** Not rerun. Plans `gates2` (30 SHARE fits + 10 LightGBM snapshot) and `diag2` (32 fits) refuse to start
  (exit 7) until the sweep shows PART_1_DONE and PART_2_DONE (in runs/sweep_part{1,2}.log or runs/sweep/*.log) or
  all 100 sweep records exist in runs/sweep/. Separately, any planted batch pauses (exit 3) while LOCK_sweep exists
  and the sweep is incomplete.
- Tests: full suite 162 passed, 3 skipped.

Note: the sweep runner prints PART_n_DONE to its stdout, i.e. runs/sweep_part1.log with the A7 start command,
not to a file inside runs/sweep/; the completion check reads both places.

## 3. rel-salt follow-up (from reports/relsalt_stage12.md; no new data work, no graph or sampler built)

**Against your expectation (6 FKs: item -> order; item -> customer in four roles; customer -> address):** the
foreign keys match exactly: 6 FKs, 12 directed edge types. Differences elsewhere:
1. `customer` and `address` have no time column (static; every row visible at every seed time).
2. Products are not a table: `PRODUCT` is a string column on items (145,463 distinct values in training rows,
   164,358 up to the test timestamp).
3. The order table has no customer key; customers attach to items only, in the four roles.
4. Of 1,788,887 addresses at most 139,607 are linked to a customer.
5. All eight tasks are multiclass with an empty metric list (RelBench 3.1.0 has no multiclass evaluator).
6. Each task keeps its own target column in its entity table; label time = entity creation time and sibling
   lines share the order's timestamp, so a time <= seed-time sampler admits the target (leak unless masked).
7. Licence: upstream CC BY-NC-SA 4.0 vs RelBench contributions CDLA-Permissive-2.0; upstream gated; no licence
   in the rel-salt README.

**Promoted columns** (>= 30 distinct, top share <= 50%, task targets excluded): salesdocumentitem.SALESDOCUMENTITEM
(line number), salesdocumentitem.PRODUCT, salesdocument.SALESORGANIZATION, address.COUNTRY.

**Nodes** (get_db(), rows up to the test timestamp): salesdocumentitem 1,916,685; salesdocument 411,966; customer
139,607; address 1,788,887; value nodes SALESDOCUMENTITEM 674, PRODUCT 164,358, SALESORGANIZATION 31, COUNTRY 240.
Total 4,257,145 entity nodes + 165,303 value nodes = 4,422,448.

**Edges per direction:** item -> order 1,916,685; item -> customer x 4 roles 1,916,685 each; customer -> address
139,607; item -> SALESDOCUMENTITEM 1,916,685; item -> PRODUCT 1,916,685; order -> SALESORGANIZATION 411,966;
address -> COUNTRY 1,788,887. 10 relations, 20 directed edge types, 15,757,255 edges per direction (31,514,510
directed). Largest / smallest relation 13.73.

**Order-id gap:** none in RelBench's rel-salt: items reference exactly 500,908 distinct order ids = the 500,908
order rows (ids 0 to 500,907, no null or dangling ids, every order has an item). The 501,131 figure most likely
comes from the upstream SAP/SALT files (about 223 ids would then be in items but not orders); not verified,
because SAP/SALT is gated and no login was used.

## What Murali must do next

1. Write and commit LOCK_sweep on `testing` and start sweep Part 1 (commands above; unchanged).
2. After both sweep parts finish: run `batch --plan gates2`, `batch --plan diag2`, then `gates --plan gates2`
   (I can do this on request); deltas, tolerance and the time budget in the addendum are then finalised.
3. Review the updated draft /Users/muralik/Documents/Programs/SHARE-worktrees/planted/prereg/addendum_planted.md
   (P1 scope change, P4, P5, §8, §10).
4. rel-salt: licence and gated-upstream decision; target masking rule before any graph is built.

rel-salt aborted by Murali on 2026-12-23; Stage 1-2 report kept at 7930747 on relsalt.
