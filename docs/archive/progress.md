# Progress (synthetic study)

| Step | Status | Date |
|---|---|---|
| 1. Copy branch `planted` (34cf765) into SHARE4 | done | 2026-12-25 |
| 2. Docs in `docs/synth/` | done | 2026-12-25 |
| 3. SSH key login to the GPU machine, `nvidia-smi` check | done | 2026-12-25 |
| 4. Add `--device` option, memory fraction, tests (commit 7fcdd26) | done, report not yet reviewed | 2026-12-25 |
| 5. Probe on the GPU machine (all six arms, one cell, one seed) | done: peak 2.34 GB, 8 to 72 s per fit | 2026-12-25 |
| 6. Settle open decisions 5 to 7, regenerate gates on the final generator | done: gates2 all pass; diag2 run; decisions 5, 7 settled | 2026-12-25 |
| 7. Write addendum, commit, `LOCK_planted` (Murali) | done, locked at commit `f8fcdf1` | 2026-12-25 |
| 8. Write the locked runner and analysis | done; analysis fix `7fe4b42` (torch base-version check, `prereg/deviations.md`) | 2026-12-25 |
| 9. Main run on the GPU machine, results copied back | done: 378 fits, no failures; results `c8151b4` | 2026-12-25 |
| 10. Synth2 (branch `synth2`): spec, generator, gates (R0, C1, N pass; C2 fails G5), addendum `e018e29`, lock `73e5219`, main run (600 fits), analysis | done; see `docs/synth2/spec.md` and `reports/synth2_results.md` | 2026-12-26 |
| 11. Synth2b, thin relations (SHARE vs RGAT) | planned; cell definition not drafted | |
