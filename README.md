# SHARE2: AdventureWorks data and labels

SHARE2 holds the AdventureWorks2014 data, the label tables and the planning documents for the SHARE spatial-encoder benchmark. It has no benchmark code. That code, and the runs, will live on branch `aw-comparison` of the SHARE repo (branched from `testing`; branch `comparison` holds this workspace's own history, which is unrelated to `testing`; do not merge it). The docs will move there into `docs/04-adventureworks/`.

**No model has been run.** `data/` is git-ignored (see [.gitignore](.gitignore)), so the export and label files are not under version control. [docs/labels.sha256](docs/labels.sha256) records the label file hashes.

## Run order

Run every step from the SHARE2 folder.

1. **Python environment** (Python 3.12, from the header of [requirements.txt](requirements.txt)):

       /opt/homebrew/opt/python@3.12/bin/python3.12 -m venv venv312
       source venv312/bin/activate && pip install -r requirements.txt

   Writes `venv312/`.

2. **Export through the Microsoft `.bak`.** Needs Docker Desktop with Rosetta emulation on. Manual steps are in [scripts/README_bak_route.md](scripts/README_bak_route.md).

       bash scripts/run_bak_route.sh

   - Downloads `data/bak/AdventureWorks2014.bak`.
   - Runs a throwaway SQL Server 2022 container, then deletes it.
   - Runs [scripts/export_adventureworks_from_bak.py](scripts/export_adventureworks_from_bak.py), which writes:
     - `data/adventureworks_bak/tables/<Schema>.<Table>.parquet`
     - `data/adventureworks_bak/_foreign_keys.parquet`
     - `data/adventureworks_bak/export_report.md`

   The CTU route, [scripts/import_adventureworks.py](scripts/import_adventureworks.py), writes to `data/adventureworks/`. It was not used because the CTU server was unreachable.

3. **Profile the dataset:**

       python3 -W ignore scripts/profile_dataset.py

   Reads `data/adventureworks_bak/` and overwrites [docs/dataset.md](docs/dataset.md). Rerunning it replaces the hand edits in that file, including the pointer in section 6 to [docs/decisions.md](docs/decisions.md).

4. **Build the labels:**

       python3 scripts/build_labels.py

   Writes `data/labels/{D,R,A,P}.parquet` and overwrites [docs/labels_report.md](docs/labels_report.md). Compare the outputs with [docs/labels.sha256](docs/labels.sha256).

## Docs map

- [docs/usecase.md](docs/usecase.md): the four tasks (D, R, A, P) and the scrap check C, with nodes, masks and risks for each.
- [docs/dataset.md](docs/dataset.md): dataset audit (generated). Nodes, edges, graph structure, date coverage, leaking columns.
- [docs/models.md](docs/models.md): arms, shared components, graph models, controls, comparisons and compute, against Stage A.
- [docs/labels_report.md](docs/labels_report.md): label and split tables per task, with row counts and label rates (generated, provisional).
- [docs/leak_audit.md](docs/leak_audit.md): known leaks per task with evidence and the rule applied; status of the leak scan.
- [docs/decisions.md](docs/decisions.md): dated log of decisions, loader findings and open items.
- [docs/labels.sha256](docs/labels.sha256): sha256 of the four label parquet files.
