# scripts/common

**Purpose.** Scripts that load and describe the rel-trial data, graph and features. Stage A and the sweep both use that data unchanged ([prereg/addendum_sweep.md](../../prereg/addendum_sweep.md) §3).

**Status.** Finished. Run from the repository root.

| File | What it does |
|---|---|
| phase1_download.py | Loads the dataset through RelBench and prints table sizes and task names |
| phase1_schema.py | Writes [schema.md](../../reports/common/schema.md) |
| phase2_report.py | Writes [graph.md](../../reports/common/graph.md) and [features.md](../../reports/common/features.md) |
