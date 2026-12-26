# SHARE3: SupplyGraph (SCG) and Olist data and documents

This workspace holds the SupplyGraph (SCG) and Olist data and the planning, audit and decision documents for those two studies in the SHARE spatial-encoder benchmark. The sections below cover SCG first, then Olist. It has no benchmark code. The SCG code lives in the SHARE repository on branch `testing`, and this workspace is a separate git history (branch `implementation`) that is not merged with it. SCG was closed at the validation gate on 2026-12-25. No test label was opened and no main run was made.

## Results in short

SCG is a small supply-chain graph of 40 products with 4 relation families. The study asked whether a relation-aware graph encoder adds signal beyond no edges, shuffled edges and a tabular model with neighbour aggregates. Before any test split could be used, each of five candidate tasks had to pass a validation gate (150 fits, seeds 0 to 9, validation only). All five failed.

| Task | Metric | SHARE, real edges | SHARE, no edges |
|---|---|---|---|
| T1 factory issue tomorrow | ROC-AUC, higher is better | 0.9177 | 0.9197 |
| T2 fulfilment gap tomorrow | ROC-AUC, higher is better | 0.8063 | 0.7958 |
| T3 next-day sales order | NMAE, lower is better | 0.685 | 0.632 |
| T4 next-day production | NMAE, lower is better | 0.765 | 0.635 |
| T5 next-day delivery | NMAE, lower is better | 0.508 | 0.381 |

- **Rule (a) failed everywhere:** real edges did not beat no edges by more than 2 times the larger seed SD. Real edges were worse on T1, T3, T4 and T5. On T2 they were better by +0.0105 against a threshold of 0.0384.
- **Tabular baseline:** LightGBM with neighbour aggregates beat SHARE on all five tasks.
- **Verdict:** no usable signal on any task. The study was closed (decision 20 in [docs/decisions.md](docs/decisions.md)). These are validation numbers only, and the SCG data are not used for any claim.
- **Limit:** SCG has 4 relation families, below the 20 directed types set for the basis question, so it could only address the graph-versus-controls question.

The gate report is in the SHARE repository at `docs/06-supplygraph/gates.md`.

## Task status

| Task | Status |
|---|---|
| T1 to T5 | all left the plan at the validation gate. Test labels never opened. No addendum and no `LOCK_scg` exist |

## Dataset and provenance

| Item | Value |
|---|---|
| Source | SCG repository `ciol-researchlab/SCG`, commit `28a7f9c4b99cb4ddbc4e54eb8d51ba879d569017` |
| Local copy | `data/scg/` (31 CSV files, 1.5 MB), with `README.md`, `LICENSE`, `SOURCE.txt` |
| Used | 40 products (`POP001L12P.1` dropped, decision 8), 221 days |
| Split by day | train 1 to 121, validation 122 to 166, test 167 to 221. The test split was never opened |

**Licence:** Zenodo says CC BY 4.0 and GitHub says LGPL-2.1. This is not resolved, and must be settled before any paper cites the data.

## Olist

The Brazilian e-commerce data (Kaggle olistbr/brazilian-ecommerce, CC BY-NC-SA 4.0; raw files are not redistributed and are git-ignored in `data/olist/raw/`). Two tasks, both ROC-AUC: O1 late delivery and O2 review score of 2 or less. The audits, the addendum drafts and the validation gate output are in `docs/olist/`; the locked addendum and the code are in the SHARE repository on `testing` (`prereg/addendum_olist.md`).

The test split was opened once, after the lock (220 fits). Test ROC-AUC for O1 and O2: SHARE 0.5068 and 0.5878; RGCN 0.5278 and 0.5804; RGAT 0.5181 and 0.5874; LightGBM snapshot 0.7132 and 0.4968. The "SHARE works" condition was met in neither task. The O1 time shift is unexplained; only post-hoc diagnostics exist.

| File | Content |
|---|---|
| [docs/olist/audit.md](docs/olist/audit.md), [audit_o2.md](docs/olist/audit_o2.md) | Read-only data audits (tables, label rates, leak checks) |
| [docs/olist/addendum_olist_DRAFT.md](docs/olist/addendum_olist_DRAFT.md), [addendum_olist.md](docs/olist/addendum_olist.md) | Draft and the text locked on `testing` |
| [docs/olist/gate_report_raw.txt](docs/olist/gate_report_raw.txt) | Raw validation gate output |

## Repositories and branches

| Folder on the Mac | Branch | Content |
|---|---|---|
| SHARE | `testing` | Benchmark code, locked pre-registrations, reports |
| SHARE2 | `comparison` | AdventureWorks data, labels and results |
| SHARE3 (this workspace) | `implementation` | SupplyGraph and Olist data and documents; no code to run the benchmark |
| SHARE4 | `synth2`, `final` | Synthetic studies |

The histories are separate and are not merged.

## Reference

- [Dataset audit](docs/dataset.md), [use cases (tasks T1 to T5)](docs/usecase.md)
- [Decision log](docs/decisions.md), [progress](docs/progress.md)

## Layout

| Folder | Content |
|---|---|
| `data/scg/` | SCG raw files. Git-ignored |
| `data/olist/` | Olist raw files. Git-ignored |
| `docs/` | Audit, use cases, decisions and progress; `docs/olist/` for Olist |
| `requirements.txt` | Packages for the inspection scripts |
| `venv/` | Python 3.12 environment. Git-ignored |

## Reproduce

Environment (Python 3.12, from the header of [requirements.txt](requirements.txt)):

    /opt/homebrew/opt/python@3.12/bin/python3.12 -m venv venv
    source venv/bin/activate && pip install -r requirements.txt

The gate run starts from the SHARE repository on `testing`, not from this folder. The loader reads the data from here through the `SCG_DATA` variable. SCG is closed, so the gate is only rerun to check the record.
