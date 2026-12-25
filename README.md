# SHARE2: AdventureWorks data, labels and results

This workspace holds the AdventureWorks2014 data, the label tables, the planning documents and the stored results of the AdventureWorks run for the SHARE spatial-encoder benchmark. It has no benchmark code. The code and the locked pre-registration live in the SHARE repository on branch `testing`. This workspace is a separate git history (branch `comparison`) and is not merged with it.

## Results in short

Task A (purchase-line rejection), test split of 5,278 rows, ROC-AUC (higher is better). Means over 10 seeds; SHARE with globally shuffled edges uses 5 seeds.

| Model | Test ROC-AUC |
|---|---|
| SHARE | 0.7464 |
| RGCN | 0.7840 |
| RGAT | 0.7478 |
| SHARE, cohort-shuffled edges | 0.6940 |
| SHARE, no edges | 0.5827 |
| LightGBM with neighbour aggregates | 0.7435 |
| LightGBM, own features only | 0.7277 |

- **SHARE against RGCN:** a difference, in RGCN's favour (-0.038, both intervals clear of zero).
- **SHARE against RGAT:** no detectable difference. The seed interval is wider than the pre-set margin of 0.01, so equivalence is not shown.
- **Does the graph help?** Real edges beat cohort-shuffled edges (+0.052) and no edges (+0.164). The no-edge arm is weak, so the shuffle comparison is the cleaner one.
- **Simple baseline:** no detectable difference between SHARE and LightGBM with neighbour aggregates.
- **Attention:** RGCN, which has no attention, beat RGAT by 0.036.
- **Exploratory, unadjusted:** the relation-blind GraphSAGE (0.7992) and GAT (0.7729) scored above SHARE.

These results cover one task on one database. The report states numbers and intervals only. The wording of the conclusions was fixed in the addendum before the run.

## Task status

| Task | Status |
|---|---|
| A, purchase-line rejection | run; results in [results/aw/](results/aw/) |
| D, work-order lateness | left the plan at the validation gate: the flat baseline ties SHARE. Test split not opened |
| R, customer repeat purchase | left the plan at the validation gate: seed noise exceeds the gap (inconclusive). Test split not opened |
| P, product demand | left the plan at the validation gate: seed noise exceeds the gap (inconclusive). Test split not opened |

## Provenance of the run

| Item | Value |
|---|---|
| Run from | SHARE repository, branch `testing`, HEAD `d55ab582a3e0216f84b39321229f21829873a456` |
| Pinned code commit | `531c0fd73ec9b9bfc940190a3bffe38ff6452d66` |
| Addendum sha256 | `92815d19b35c82a68baf0b5968ea5bafa1f614d0bf103a986ce46ed01943fcf6` |
| Fits | 95 (75 graph, 20 LightGBM), all exited 0 |
| Data | 77 files checked against a pinned sha256 list before the run |

`results/aw/` holds the run records (`main/`, one JSON, log and predictions file per fit), `aw_results.md` and `aw_results.json`, and copies of `addendum_aw.md` and `LOCK_aw`.

## Reference

- [Use cases (tasks D, R, A, P and the scrap check C)](docs/usecase.md), [dataset audit](docs/dataset.md), [models and comparisons](docs/models.md)
- [Label tables](docs/labels_report.md), [leak audit](docs/leak_audit.md), [label hashes](docs/labels.sha256)
- [Decision log](docs/decisions.md), [progress](docs/progress.md)

## Layout

| Folder | Content |
|---|---|
| `data/` | AdventureWorks export and label tables. Git-ignored |
| `docs/` | Planning and audit documents |
| `scripts/` | Export, profiling, leak-scan and label-building scripts |
| `results/aw/` | Stored results of the AdventureWorks run |
| `venv312/` | Python 3.12 environment for the scripts |

## Reproduce

**Data and labels.** Run every step from this folder.

1. Environment (Python 3.12, from the header of [requirements.txt](requirements.txt)):

       /opt/homebrew/opt/python@3.12/bin/python3.12 -m venv venv312
       source venv312/bin/activate && pip install -r requirements.txt

2. Export through the Microsoft `.bak`. Needs Docker Desktop with Rosetta emulation on. Manual steps: [scripts/README_bak_route.md](scripts/README_bak_route.md).

       bash scripts/run_bak_route.sh

   This writes `data/bak/AdventureWorks2014.bak`, then `data/adventureworks_bak/tables/<Schema>.<Table>.parquet`, `_foreign_keys.parquet` and `export_report.md`.

3. Profile the dataset (overwrites [docs/dataset.md](docs/dataset.md)):

       python3 -W ignore scripts/profile_dataset.py

4. Build the labels (writes `data/labels/{D,R,A,P}.parquet`, overwrites [docs/labels_report.md](docs/labels_report.md)). Compare with [docs/labels.sha256](docs/labels.sha256):

       python3 scripts/build_labels.py

**The benchmark run.** It starts from the SHARE repository on `testing`, not from this folder. The loader reads the data from here through the `SHARE2_DATA` variable (default: this folder's `data/`). The run refuses to start if any pinned data file differs.

       cd /Users/muralik/Documents/Programs/SHARE
       PYTHONPATH=src .venv/bin/python scripts/04-adventureworks/run_aw.py --tasks A
