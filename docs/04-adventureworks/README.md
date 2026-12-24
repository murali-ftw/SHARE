# Phase 04: AdventureWorks

**Status:** the AdventureWorks benchmark code and runs live on branch `aw-comparison` of this repository, not on `testing`. `aw-comparison` was branched from `testing`. Its documents are drafts with nothing locked. No AdventureWorks result is reported here.

Branch `comparison` (`origin/comparison`) holds the history of the SHARE2 data workspace: AdventureWorks import scripts, label tables and planning docs. That history is unrelated to `testing`, with root commit `a3e2643`. Do not merge it into `testing` or `aw-comparison`.

| Branch | Holds | Shares history with `testing` |
|---|---|---|
| `aw-comparison` | AW loader, tests, entry scripts, reports, draft addendum | yes (branched from `testing`) |
| `comparison` | SHARE2 data workspace history | no (unrelated; do not merge) |

To read it: `git switch aw-comparison`.

**Claim allowed now:** none.

## Documents in this folder (on `aw-comparison`)

Written here: `loader.md` (step 3), `coverage.md` and `timing.md` (step 4), `fanout.md` (speed diagnosis and fanout probes), `gates.md` (step 5), `deltas.md` (step 6). The draft addendum is `prereg/addendum_aw_DRAFT.md`.

Copied from the SHARE2 workspace (`docs/`, commit `ded63b6`, 2026-12-25), unchanged: `usecase.md`, `dataset.md`, `models.md`, `decisions.md`, `leak_audit.md`, `labels_report.md`, `labels.sha256`, `progress.md`. Links in them to SHARE2 paths outside `docs/` (for example `scripts/leak_scan.py`, `data/labels/`) refer to the SHARE2 workspace, not this repository. SHARE2 remains the source; later SHARE2 edits are not reflected here.

Gate outcome (validation only): only task A is usable; D, R and P are "no usable signal" and leave the plan.
