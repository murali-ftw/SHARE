# scripts/common

**Purpose.** Scripts that load and describe the rel-trial data, graph and features. Stage A and the sweep both use that data.

**Status.** Finished. Run from the repository root. The scripts write to `reports/` at its top level, where the reports stay.

| File | What it does |
|---|---|
| phase1_download.py | Loads the dataset through RelBench and prints table sizes and task names |
| phase1_schema.py | Writes [schema.md](../../reports/schema.md) |
| phase2_report.py | Writes [graph.md](../../reports/graph.md) and [features.md](../../reports/features.md) |
