# Progress before any SCG training

Each step adds what was done and its numbers. Only train and validation rows are used, and the test split is never opened. Test rows are reported as counts only.

## Step 1: data imported (2026-12-25, done)

- Source: the SCG repository at commit `28a7f9c4b99cb4ddbc4e54eb8d51ba879d569017` (see [dataset.md](dataset.md)).
- 31 CSV files, 1.5 MB, in `data/scg/raw/`, plus `README.md`, `LICENSE` and `SOURCE.txt`. File sizes match the GitHub listing.
- Checked from the files: 41 product nodes, 221 days, edge rows 1,647 / 188 / 52 / 3,046.
- No code from the repository was copied or run.

## Step 2: scaffolding (2026-12-25, done)

- `requirements.txt`, `.gitignore` and `docs/` (this file, [dataset.md](dataset.md), [usecase.md](usecase.md), [decisions.md](decisions.md)) written. Nothing is committed to git.

## Step 3: first inspection (2026-12-25, done, 41 series)

Read-only, no models, nothing written. Split by day: train 1-121, validation 122-166, test 167-221. The last day of each split is dropped because its label falls in the next one. No test-day values were analysed.

| Split | Rows | Rows with a t+1 label in the split |
|---|---|---|
| Train | 4,961 | 4,920 |
| Validation | 1,845 | 1,804 |
| Test | 2,255 | 2,214 |

| Task | Train positives | Validation positives | Lag-only validation score | Same as today |
|---|---|---|---|---|
| T1 factory issue | 2,899 (58.9%) | 960 (53.2%) | AUC 0.907 (0.807 on the 31 products with any issue) | label matches today's status on 82.0% |
| T2 fulfilment gap | 1,470 (29.9%) | 551 (30.5%) | AUC 0.760 (0.657 on the 31 active) | matches on 63.4% |
| T3 sales order | n/a | n/a | MAE 514.5, NMAE 0.754 | MAE 545.3, NMAE 0.800 |
| T4 production | n/a | n/a | MAE 430.2, NMAE 0.622 | MAE 439.8, NMAE 0.636 |
| T5 delivery | n/a | n/a | MAE 239.7, NMAE 0.357 | MAE 277.4, NMAE 0.414 |

- Lag-only models: the four series at t, t-1 and t-7, fitted on train days 8-120 with no tuning (logistic regression on log-scaled values for T1 and T2, ridge for T3-T5).
- All five tasks pass the criteria. No label is computable from the own row or from a one-hop neighbour count; the highest single-family neighbour AUC was 0.80 (T1, product sub-group).
- Ten products have no factory issue on any train or validation day.
- Data problems found are in [dataset.md](dataset.md) section 4b.

## Step 4: decisions (2026-12-25, done)

Murali decided: drop `POP001L12P.1` (40 products) and send all five tasks to the validation gate. See [decisions.md](decisions.md), items 8 and 9.

## Step 5: rerun of counts on 40 products (2026-12-25, done)

Same inspection with `POP001L12P.1` removed. Read-only, output printed only. Split rules as in step 3.

| Split | Days | Rows | Rows with a t+1 label |
|---|---|---|---|
| Train | 1-121 | 4,840 | 4,800 |
| Validation | 122-166 | 1,800 | 1,760 |
| Test | 167-221 | 2,200 | 2,160 |

| Task | Train positives | Validation positives | Lag-only validation score | Same as today |
|---|---|---|---|---|
| T1 factory issue | 2,786 (58.0%) | 922 (52.4%) | AUC 0.908 (0.784 on 29 active products) | n/a |
| T2 fulfilment gap | 1,415 (29.5%) | 530 (30.1%) | AUC 0.761 (0.653 on 30 active products) | n/a |
| T3 sales order | n/a | n/a | MAE 518.4, NMAE 0.756 | MAE 548.7, NMAE 0.801 |
| T4 production | n/a | n/a | MAE 431.3, NMAE 0.619 | MAE 438.8, NMAE 0.630 |
| T5 delivery | n/a | n/a | MAE 241.4, NMAE 0.357 | MAE 279.0, NMAE 0.413 |

- "Active" means at least one positive for that task in both train and validation. The models were not refitted on that subset, so these AUCs are not directly comparable with the 0.807 and 0.657 of step 3, which used products with any train factory issue for both tasks.
- All five tasks pass: positives at least 150 in train and validation for T1 and T2; 2,160 labelled test rows, above 2,000; leakage result carries over from step 3 (task definitions unchanged).

Edges after the rerun:

| Family | Raw rows | After dedup | With reverses | Distinct directed edges | Products with no edge |
|---|---|---|---|---|---|
| Product group | 188 | 182 | 364 | 358 | 0 |
| Product sub-group | 52 | 51 | 102 | 96 | 10 |
| Plant | 1,647 | 1,647 | 3,294 | 3,294 | 0 |
| Storage location | 3,046 | 3,046 | 6,092 | 6,092 | 0 |
| Total | 4,933 | 4,926 | 9,852 | 9,840 | n/a |

- Exact-row dedup leaves three pairs stored in both directions in each of the product group and sub-group families. They link `POP001L12P` with `POP002L09P`, `POP005L04P` and `POP015K`. Adding reverses would repeat 6 directed edges in each family, so dedup is applied again after adding reverses (decision 12).
- No sub-group edge: `SOP001L12P`, `POPF01L12P`, `AT5X5K`, `MASR025K`, `MAHS025K`, `ATPPCH5X5K`, `ATPA1K24P`, `MAPA1K24P`, `MAP1K25P`, `MAC1K25P`.

## Step 6: where the code lives (2026-12-25, decided)

Plan B (Murali): the SCG code lives in the SHARE repo on branch `testing`; SHARE3 holds data and docs only. Data is read from SHARE3 through the `SCG_DATA` variable.

## Step 7: SCG code built (2026-12-25, done)

Built by Claude Code in the SHARE repo, new files only: `src/spatial/` (`scg_data.py`, `scg_full.py`, `scg_pin.py`), `scripts/06-supplygraph/` (`run_scg.py`, `scg_lgbm.py`, `scg_probe.py`), `docs/06-supplygraph/data.sha256` (30 files), `tests/scg/` (3 files). No existing file edited. Tests: 31 new SCG tests pass; other existing tests 130 passed, 4 skipped; AW tests 75 passed, 3 skipped, 1 failed (the incident in [decisions.md](decisions.md), item 19).

Full-neighbourhood probe on train seeds, one epoch: SHARE 7.6 GB and 13.3 s, RGCN 4.9 GB and 4.2 s, RGAT 9.6 GB and 15.8 s. A 512-seed batch covers up to 4,800 nodes and 1.18 million edges.

Shuffle check: 88% of product pairs are linked in some family; after shuffling 86% of linked pairs are still linked; 81% of storage and 60% of plant edges unchanged; about 316 self-loops per day created.

## Step 8: fixes before the gate (2026-12-25, done)

Decisions 14-17 in [decisions.md](decisions.md): gate arms change from shuffled to no edges, shuffle without self-loops, product bootstrap, standardised T3-T5 targets, analysis module, and the guard on the AW test.

## Step 9: code committed, validation gate started (2026-12-25)

Code committed in the SHARE repo on branch `testing` as `b70a983` ("scg: loader, full-neighbourhood path, runner, analysis, tests (before gate)"): 14 files, including the one-line `skipif` guard in `tests/aw/test_aw_loader.py`. Working tree was clean afterwards. `docs/06-supplygraph/gates.md` in that commit is a placeholder that `--gate-report` overwrites.

Gate: 150 fits on validation only (SHARE real, SHARE no edges, LightGBM+agg; seeds 0-9; 5 tasks). No test labels are read. Estimate about 3 h, up to about 9.5 h if every SHARE fit runs 50 epochs. Resumable.

Run from the SHARE repo root (branch `testing`):

- `PYTHONPATH=src caffeinate -i .venv/bin/python scripts/06-supplygraph/run_scg.py --gate`
- `PYTHONPATH=src .venv/bin/python scripts/06-supplygraph/run_scg.py --gate-report`

Passing rule (decision 15): SHARE real beats SHARE no edges by more than 2 times the larger seed SD, and |LightGBM+agg - SHARE real| exceeds 2 times the SD of SHARE real. Failed tasks are reported "no usable signal".

## Step 10: gate result and closure (2026-12-25)

Gate finished 15:40 IST (150 fits, all exit 0). All five tasks fail rule (a): no gain from real edges over no edges (worse on T1, T3, T4, T5; T2 +0.0105 against a threshold of 0.0384). LightGBM with aggregates beats SHARE on all five. Verdict: no usable signal on any task. Murali closed SCG (decision 20). No test label opened, no main run, no addendum, no `LOCK_scg`.

Remaining SCG work: commit `docs/06-supplygraph/gates.md` in the SHARE repo; set all five tasks in `GATE_EXCLUDED` in `scg_data.py`; report the gate table in the appendix; email the authors about the licence only if SCG data appear in the paper.

Next study: synthetic planted-graph control in SHARE4 (see `SHARE4/docs/synth/`).
