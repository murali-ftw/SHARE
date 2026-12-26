# Stage A run notes

Hand-written. `reports/stageA_results.md` and `reports/stageA_results.json` are left exactly as `python -m spatial.analysis` wrote them.

## Run

- 190 of 190 fits completed: 150 graph fits and 40 LightGBM fits. No fit failed, `runs/stageA/failures.jsonl` was never written, and the runner exited with code 0.
- Each fit ran in its own process under `caffeinate -i` on CPU, with deterministic algorithms on.
- Wall clock: 2026-12-22 14:33 IST (first record) to 2026-12-23 00:18 IST (last record), about 9.75 h. The fits themselves took 9.62 h in total. The pre-registered estimate was 8.6 h typical and 34.3 h upper.
- Every record has code commit `c40d7719cd644e15b60002f5d4890dc0613ab11f`, HEAD `da09ef4c1b5882ef6d4ce0a5813b4bdde2aecdc2` and addendum sha256 `7c8faac3…f5d0`.
- Highest peak memory: 17.80 GB, in `study-outcome__share__shuffled_global__s4`, under the 20 GB stop rule. Free disk stayed at or above 203 GB.
- No graph fit reached the 50-epoch cap.
- The bootstrap needed no single-class redraws on either task.
- The analysis printed a Hugging Face Hub warning about unauthenticated requests while loading the cached dataset. No credential was used or asked for.

## Interim look

At 112 of 190 fits, on 2026-12-22 at about 20:50 IST, plain per-arm means and SDs of the test metric were computed from the finished records and shown to the user, at their request. That look had no intervals, no comparisons and no labels. It changed no setting, seed or analysis choice. Model settings and the analysis code had been fixed in the locked addendum and the pinned commit before the run began. The pre-registration does not mention interim looks, so the look is recorded here.
