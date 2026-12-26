# Path map

Files moved when this branch was arranged by phase. The locked addenda in `prereg/` and the commits before this change use the old paths. Report content did not change. Three `.sh` scripts changed one line (`cd` two levels up), as on branch `testing`.

| Old path | New path |
|---|---|
| reports/env.md | [reports/common/env.md](../reports/common/env.md) |
| reports/tests_phase4.md | [reports/common/tests_phase4.md](../reports/common/tests_phase4.md) |
| reports/stageA_run_notes.md | [reports/01-stage-a-rel-trial/stageA_run_notes.md](../reports/01-stage-a-rel-trial/stageA_run_notes.md) |
| reports/sweep_feasibility.md | [reports/02-basis-sweep/sweep_feasibility.md](../reports/02-basis-sweep/sweep_feasibility.md) |
| reports/overnight_status.md | [reports/archive/overnight_status.md](../reports/archive/overnight_status.md) |
| reports/planted_stop.md | [reports/archive/planted_stop.md](../reports/archive/planted_stop.md) |
| docs/share.md | [docs/archive/share.md](../docs/archive/share.md) |
| docs/stage_a_prompt.md | [docs/archive/stage_a_prompt.md](../docs/archive/stage_a_prompt.md) |
| docs/sweep_planted_prompt.md | [docs/archive/sweep_planted_prompt.md](../docs/archive/sweep_planted_prompt.md) |
| docs/synth/runner_prompt.md | [docs/archive/runner_prompt.md](../docs/archive/runner_prompt.md) |
| docs/synth/progress.md | [docs/archive/progress.md](../docs/archive/progress.md) |
| scripts/phase1_download.py | [scripts/common/phase1_download.py](../scripts/common/phase1_download.py) |
| scripts/phase1_schema.py | [scripts/common/phase1_schema.py](../scripts/common/phase1_schema.py) |
| scripts/phase2_report.py | [scripts/common/phase2_report.py](../scripts/common/phase2_report.py) |
| scripts/phase3_shuffle_visibility.py | [scripts/01-stage-a-rel-trial/phase3_shuffle_visibility.py](../scripts/01-stage-a-rel-trial/phase3_shuffle_visibility.py) |
| scripts/phase5_baselines.py | [scripts/01-stage-a-rel-trial/phase5_baselines.py](../scripts/01-stage-a-rel-trial/phase5_baselines.py) |
| scripts/phase6_feasibility.sh | [scripts/01-stage-a-rel-trial/phase6_feasibility.sh](../scripts/01-stage-a-rel-trial/phase6_feasibility.sh) |
| scripts/phase6_g3.sh | [scripts/01-stage-a-rel-trial/phase6_g3.sh](../scripts/01-stage-a-rel-trial/phase6_g3.sh) |
| scripts/phase6_report.py | [scripts/01-stage-a-rel-trial/phase6_report.py](../scripts/01-stage-a-rel-trial/phase6_report.py) |
| scripts/phase7_coverage.py | [scripts/01-stage-a-rel-trial/phase7_coverage.py](../scripts/01-stage-a-rel-trial/phase7_coverage.py) |
| scripts/phase7_depth_runs.sh | [scripts/01-stage-a-rel-trial/phase7_depth_runs.sh](../scripts/01-stage-a-rel-trial/phase7_depth_runs.sh) |
| scripts/phase7_gates_report.py | [scripts/01-stage-a-rel-trial/phase7_gates_report.py](../scripts/01-stage-a-rel-trial/phase7_gates_report.py) |

## Files kept in place

Code or tests read these by path, so they did not move. They are indexed by the README in each phase folder.

- `reports/`: baselines.md, coverage.md, feasibility.md, features.md, gates_depth3.md, graph.md, ports.md, schema.md, shuffle_visibility.md, stageA_results.*, planted_gates.md, planted_results.*, planted_mechanism_*.svg, synth2_*, synth2b_*, synth2c_*
- `docs/synth/`: addendum_planted_DRAFT.md, decisions.md
- `docs/synth2/`: spec.md

## Stale mentions

- Locked `prereg/addendum_planted.md` and the draft `docs/synth/addendum_planted_DRAFT.md` mention `reports/overnight_status.md` and `reports/planted_stop.md` under the old paths; see the table.
