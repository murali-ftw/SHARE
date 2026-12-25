# Progress (synthetic study)

| Step | Status | Date |
|---|---|---|
| 1. Copy branch `planted` (34cf765) into SHARE4 | done | 2026-12-25 |
| 2. Docs in `docs/synth/` | done | 2026-12-25 |
| 3. SSH key login to the GPU machine, `nvidia-smi` check | done | 2026-12-25 |
| 4. Add `--device` option, memory fraction, tests (commit 7fcdd26) | done, report not yet reviewed | 2026-12-25 |
| 5. Probe on the GPU machine (all six arms, one cell, one seed) | done: peak 2.34 GB, 8 to 72 s per fit | 2026-12-25 |
| 6. Settle open decisions 5 to 7, regenerate gates on the final generator | done: gates2 all pass; diag2 run; decisions 5, 7 settled | 2026-12-25 |
| 7. Write addendum, commit, `LOCK_planted` (Murali) | draft written (`addendum_planted_DRAFT.md`); owner review, commit, lock pending | 2026-12-25 |
| 8. Write the locked runner and analysis | built and tested on toy data, not committed: `plan("full")`, `planted_main.py` (runner), mechanism summaries in `train.fit`, `planted_analysis.py`; owner review pending | 2026-12-25 |
| 9. Main run on the GPU machine, results copied back | not started | |

No planted test label has been computed. No planted result exists.
