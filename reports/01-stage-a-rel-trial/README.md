# reports/01-stage-a-rel-trial

**Purpose.** Evidence for Stage A: gates on validation data, then the locked test results.

**Status.** Finished, 190 of 190 fits. The reports are unchanged by the move into this folder, so paths written inside them are the old ones; [docs/path-map.md](../../docs/path-map.md) translates them.

| File | Split | Content |
|---|---|---|
| [stageA_results.md](stageA_results.md), [stageA_results.json](stageA_results.json) | test | Locked results: arms, primary and exploratory comparisons, cost |
| [stageA_run_notes.md](stageA_run_notes.md) | test | Run log and the interim look |
| [gates_depth3.md](gates_depth3.md) | validation | Gates G2 and G3 at the chosen depth |
| [coverage.md](coverage.md) | validation | Edge-type coverage and the depth rule |
| [feasibility.md](feasibility.md) | validation | Gates G2 and G3 at depth 2, and the test lock |
| [baselines.md](baselines.md) | validation | LightGBM baselines, seed 0 |
| [shuffle_visibility.md](shuffle_visibility.md) | train and validation | Neighbours visible under the global shuffle |
