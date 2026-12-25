# Deviations from the locked planted addendum

This file records every change made after `prereg/LOCK_planted` was written. The locked addendum (`prereg/addendum_planted.md`, sha256 `483898d428e599c1c9bd15013ace4d242d27a51253089dbc8ee7b92bb4f2d1ce`) is not edited.

## 1. Analysis: torch version check (2026-12-25)

- **What happened.** The main run finished: 378 of 378 records, 0 failures, all from code commit X = `263878e8af9f3298a90cdf1bf57ae9c29e8312c1`, HEAD `f8fcdf1`, clean tree. `python -m spatial.planted_analysis` then refused, before computing or writing any result: "records disagree on torch_version: ['2.15.0', '2.15.0+cu132']".
- **Cause.** Graph fits store `torch.__version__` (`2.15.0+cu132`, 294 records). LightGBM fits, which never load torch, store the package-metadata version (`2.15.0`, 84 records; 294 + 84 = 378). The `versions.torch` field is `2.15.0` in all 378 records. It is one installed torch, written two ways. The check compared the strings, not the versions.
- **Change.** In `src/spatial/planted_analysis.py` the consistency check compares the base torch version (without the `+local` build label) across all records, and keeps the graph and LightGBM strings separately in the report header. A different base version is still refused.
- **What did not change.** No fit, record, setting, interval, label, comparison, delta or family. No result had been computed or seen when the change was made. The analysis commit that holds the change is named in the report header; it is a descendant of X and differs from X in this file and its tests only.
- **Consequence for the start rule.** The runner's rule ("`git diff X..HEAD` touches only `prereg/`") would now refuse a new `planted_main` run from this checkout. No further run is planned. Any rerun would need a new, separately locked addendum.
