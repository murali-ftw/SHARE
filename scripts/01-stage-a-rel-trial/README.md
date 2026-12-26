# scripts/01-stage-a-rel-trial

**Purpose.** Gate, baseline and report scripts for Stage A. Validation split only.

**Status.** Finished. Run from the repository root. The three `.sh` files `cd` two levels up from their folder (one line changed when they moved here, as on branch `testing`); nothing else in the scripts changed. They write to `reports/` at its top level.

| File | What it does |
|---|---|
| phase3_shuffle_visibility.py | Neighbours visible at seed time, real against shuffled graph |
| phase5_baselines.py | LightGBM baselines, seed 0 |
| phase6_feasibility.sh | Gate G2 fits: 3 epochs, seed 0 |
| phase6_g3.sh | Gate G3 fits: SHARE with real, shuffled and no edges |
| phase6_report.py | Writes [feasibility.md](../../reports/feasibility.md) |
| phase7_coverage.py | Edge-type coverage by depth; writes [coverage.md](../../reports/coverage.md) |
| phase7_depth_runs.sh | Gates at depth 3 with the cohort shuffle |
| phase7_gates_report.py | Writes [gates_depth3.md](../../reports/gates_depth3.md) |

The planted and synth2 studies have no scripts here: their code is in `src/spatial/` (`planted_*`, `synth2*`).
