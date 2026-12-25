# Progress before any SCG training

Each step adds what was done and its numbers. Only train and validation rows are used, and the test split is never opened. Test rows are reported as counts only.

## Step 1: data imported (2026-12-25, done)

- Source: the SCG repository at commit `28a7f9c4b99cb4ddbc4e54eb8d51ba879d569017` (see [dataset.md](dataset.md)).
- 31 CSV files, 1.5 MB, in `data/scg/raw/`, plus `README.md`, `LICENSE` and `SOURCE.txt`. File sizes match the GitHub listing.
- Checked from the files: 41 product nodes, 221 days, edge rows 1,647 / 188 / 52 / 3,046.
- No code from the repository was copied or run.

## Step 2: scaffolding (2026-12-25, done)

- `requirements.txt`, `.gitignore` and `docs/` (this file, [dataset.md](dataset.md), [usecase.md](usecase.md), [decisions.md](decisions.md)) written. Nothing is committed to git.

## Step 3: inspection (not started)

Read-only inspection, no models: row counts, positives and base rates for T1 and T2 on train and validation only, leakage check, lag-only baseline on validation, graph facts. Output is printed, not stored, until Murali decides where results go.

## Step 4 onward (not started)

Freeze tasks, write the SCG addendum, Murali writes the lock, run, analyse.
