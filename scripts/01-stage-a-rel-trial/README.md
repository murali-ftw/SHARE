# scripts/01-stage-a-rel-trial

**Purpose.** Gates, baselines and reports made on validation data before the Stage A lock. The locked Stage A run itself is `python -m spatial.runner` and `python -m spatial.analysis` in `src/`, not a script here.

**Status.** Finished. Run from the repository root. Rerunning a report script overwrites its file in `reports/01-stage-a-rel-trial/`.

| File | What it does |
|---|---|
| phase3_shuffle_visibility.py | Counts neighbours visible at the seed time, real against shuffled graph; writes shuffle_visibility.md |
| phase5_baselines.py | LightGBM baselines on validation, seed 0; writes baselines.md |
| phase6_feasibility.sh | 3-epoch timing fits, depth 2 |
| phase6_g3.sh | Gate G3 fits, depth 2 |
| phase6_report.py | Writes feasibility.md from the Phase 5 and 6 run records |
| phase7_coverage.py | Edge-type coverage by depth and the depth rule; writes coverage.md |
| phase7_depth_runs.sh | Gate fits at depth 3, and at depth 2 with the cohort shuffle |
| phase7_gates_report.py | Writes gates_depth3.md from the run records |
