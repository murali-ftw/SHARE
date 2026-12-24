# Phase 03: planted-graph positive control

**Status:** not locked. No test result exists.

**Purpose.** A synthetic graph with a known rule. It checks whether this pipeline can detect a SHARE advantage, or a per-relation advantage, when one exists. Its comparison P5 compares relation-aware with relation-blind models.

**Where it is.** On the local branch `planted` (last commit `34cf765`). The branch is not on `origin`. Nothing from it has been merged into `testing`.

| On branch `planted` | Content |
|---|---|
| `src/spatial/planted.py`, `src/spatial/planted_gates.py`, `src/spatial/planted_runner.py` | Generator, gates, runner |
| `reports/planted_gates.md`, `reports/planted_stop.md` | Validation-only gate results and the stop report |
| `reports/overnight_status.md` | Work log |

**Before it can be locked:**
- The gate fits must be rerun on the revised generator.
- The addendum must be finished and committed. No branch in this repo holds `prereg/addendum_planted.md`; the draft was never committed.
- The study owner must write `prereg/LOCK_planted`.

The status above is from the README at the tag `pre-restructure` (section 10) and the files on branch `planted`.

**Claim allowed now:** none.
