# Phase 04: AdventureWorks

**Status:** drafts, nothing locked. No AdventureWorks result is reported here.

AW code, docs and addendum live on `testing` (`src/spatial/aw_*.py`, `scripts/04-adventureworks/`, `docs/04-adventureworks/`, `prereg/addendum_aw*`); `origin/comparison` is the unrelated SHARE2 data-workspace history. Do not merge `origin/comparison` into `testing` (no common history; root commit `a3e2643`).

The AW work was first done on a branch `aw-comparison` (worktree) and has since been merged into `testing`; that branch and worktree no longer exist.

**Claim allowed now:** none.

## Documents in this folder

Written here: `loader.md` (step 3), `coverage.md` and `timing.md` (step 4), `fanout.md` (speed diagnosis and fanout probes), `gates.md` (step 5), `deltas.md` (step 6). The draft addendum is `prereg/addendum_aw_DRAFT.md`. `data.sha256` pins the input data (the .bak, every exported parquet, the label parquets); `run_aw.py` refuses to start if any hash differs.

Copied from the SHARE2 workspace (`docs/`, commit `ded63b6`, 2026-12-25), unchanged: `usecase.md`, `dataset.md`, `models.md`, `decisions.md`, `leak_audit.md`, `labels_report.md`, `labels.sha256`, `progress.md`. Links in them to SHARE2 paths outside `docs/` (for example `scripts/leak_scan.py`, `data/labels/`) refer to the SHARE2 workspace, not this repository. SHARE2 remains the source; later SHARE2 edits are not reflected here.

Gate outcome (validation only; `gates.md`): only task A passes and stays in the plan. D: gate not passed: criterion (b) fails, flat baseline ties SHARE (0.0002 apart); real-vs-shuffle gap +0.0028 AUC. R and P: gate not passed: seed noise exceeds the gap (inconclusive, not evidence of no signal).
