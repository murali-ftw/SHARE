# SHARE4: synthetic (planted-graph) control

Purpose: a synthetic relational graph with a known rule, to test whether the pipeline can detect a SHARE advantage, a per-relation advantage, or nothing, when the truth is known. Supporting evidence only; real-data results (AdventureWorks, SupplyGraph) carry the claims. A tie or a loss is a valid result and is reported.

## Provenance

The code in this folder is a snapshot of the SHARE branch `planted`, commit `34cf765bffd377900a93f4ec746e5d71720e6616`, taken with `git archive` (nothing in SHARE was changed). It includes the Stage A files of that base, among them `prereg/LOCK` and `prereg/addendum.md`. Those are history, not new locks.

| What | Where |
|---|---|
| Generator (frozen) | `src/spatial/planted.py` |
| Gates G1 to G7 (validation only, all passed) | `src/spatial/planted_gates.py`, `reports/planted_gates.md` |
| Runner (graph fits, LightGBM, oracles, batch plans) | `src/spatial/planted_runner.py` |
| Stop report with the open decisions | `reports/archive/planted_stop.md` |
| Tests | `tests/test_planted.py`, `tests/test_planted_runner.py` |

Not in the snapshot, added later in this repository: `prereg/addendum_planted.md` and `prereg/LOCK_planted`, the locked runner (`planted_main`) and the analysis. The planted study is finished (378 fits); results in `reports/planted_results.md`. The follow-up study is in `docs/synth2/`.

## Design in one paragraph

Nodes have one constant feature. Each of R relations has rows with 8 features: x = z[node, r] + noise, where z is a latent vector per (node, relation). The target is a sum over relations of s_r times (u_r dot the mean of the node's rows in relation r), plus noise, so the oracle explains half the variance. Regimes: `shared` (the u_r are mixtures of 3 common patterns) and `distinct` (independent u_r). Row counts per relation are uniform or heavy-tailed. A null cell has s_r = 0. Full design: 7 cells x 9 arms x 3 generator seeds x 2 model seeds = 378 fits (see the stop report).

## Where it runs

Computation runs on the GPU machine (see `decisions.md`). Master copy of code, docs and locks stays on the Mac. Results are copied back to the Mac's `runs/`.
