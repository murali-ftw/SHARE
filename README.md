# SHARE4: planted-graph control for a pre-registered comparison of relational graph encoders

This repository holds the synthetic study of the SHARE spatial-encoder benchmark. A generated relational graph with a known rule is used to ask whether the pipeline can detect planted relational signal, and whether SHARE, a graph encoder with shared relation weights, differs from RGCN and RGAT when the truth is known. It is supporting evidence only. Real-data results carry the claims, and a tie or a loss is reported as it is.

## Results in short

Test NMAE (lower is better), mean over 3 generator seeds, each averaged over 2 model seeds. 378 fits, all finished, no failures. The code and addendum were locked before any test number was computed.

| Model | Cell 1 uniform, shared | Cell 2 uniform, distinct | Cell 3 heavy, shared | Cell 4 heavy, distinct | Cell 5 heavy, null |
|---|---|---|---|---|---|
| SHARE | 0.6503 | 0.6689 | 0.6780 | 0.6763 | 0.7973 |
| RGCN | 0.5859 | 0.5934 | 0.5866 | 0.5929 | 0.7973 |
| RGAT | 0.6523 | 0.6729 | 0.6859 | 0.6892 | 0.7976 |
| GAT | 0.8436 | 0.8520 | 0.9194 | 0.9120 | 0.7972 |
| GraphSAGE | 0.8420 | 0.8513 | 0.9249 | 0.9124 | 0.7974 |
| SHARE, no edges | 0.8516 | 0.8574 | 0.9287 | 0.9152 | 0.7973 |
| LightGBM with neighbour aggregates | 0.6608 | 0.6636 | 0.6851 | 0.6742 | 0.7973 |

- **Does the pipeline detect the planted signal?** Yes. Real edges beat cohort-shuffled edges and no edges in cells 1 to 4. In the null cell, the eight other arms are all equivalent to SHARE without edges.
- **SHARE against RGCN:** a difference, in RGCN's favour, in cells 1 to 4 (-0.064, -0.076, -0.091, -0.083). With the shared feature map off (cells 6 and 7) the means show the same order (SHARE 0.682 and 0.657, RGCN 0.588 and 0.575), but that pair was not a pre-registered comparison. There, RGCN is ahead of GAT and GraphSAGE by 0.08 to 0.09 and equivalence is not shown.
- **SHARE against RGAT:** equivalent within the pre-set margin in cells 1 to 4.
- **SHARE against LightGBM with neighbour aggregates:** equivalent in cells 1 to 4.
- **SHARE against relation-blind GAT and GraphSAGE:** better by 0.18 to 0.25 with the shared map on. With the map off (cells 6 and 7), equivalent to GAT; GraphSAGE is nominally lower by 0.005 to 0.010, labelled equivalent.

These results cover generated data built with a per-relation-mean target, which RGCN computes directly. They show what the encoders can represent. They are not evidence about real data. Full tables, intervals and labels: [reports/planted_results.md](reports/planted_results.md).

## Study map

| Item | Status | Where |
|---|---|---|
| Stage A on rel-trial (history of the base snapshot) | finished, locked | `prereg/addendum.md`, `prereg/LOCK`, `reports/stageA_results.md` |
| Planted study, 7 cells, 378 fits | finished, locked | `prereg/addendum_planted.md`, `prereg/LOCK_planted`, [results](reports/planted_results.md) |
| Deviation after the lock: torch version check in the analysis | recorded | [prereg/deviations.md](prereg/deviations.md) |

## Reference

- [Study notes, decisions and progress](docs/synth/README.md), [decision log](docs/synth/decisions.md), [progress](docs/synth/progress.md)
- [Planted addendum](prereg/addendum_planted.md) and its [lock](prereg/LOCK_planted)
- [Gate report](reports/planted_gates.md) (validation only), [mechanism figures](reports/planted_mechanism_attention.svg)

## Layout

| Folder | Content |
|---|---|
| `docs/` | Plans and notes; `docs/synth/` for the planted study |
| `prereg/` | Locked pre-registration addenda and deviations. Locked files are never edited |
| `reports/` | Generated reports and figures |
| `scripts/` | Stage A phase scripts |
| `src/spatial/` | Data, graph, models, generator, runner, analysis |
| `tests/` | Unit and leakage tests |
| `runs/` | Run records, not in git |

## Reproduce

Environment: `python3.11 -m venv .venv && .venv/bin/pip install -r requirements.lock`, then `.venv/bin/python -m pytest tests`.

The main run used the GPU machine, from a clean clone at commit `f8fcdf1`:

    PYTHONPATH=src python -m spatial.planted_main --list
    PYTHONPATH=src python -m spatial.planted_main --device cuda

The runner refuses to start unless the tree is clean, the pinned code commit `263878e` is an ancestor of HEAD, and only `prereg/` changed since. The analysis commit `7fe4b42` changed code after the pin, so a rerun must start from `f8fcdf1`. GPU runs are not bit-reproducible: a rerun gives slightly different numbers. The analysis runs from this checkout:

    PYTHONPATH=src python -m spatial.planted_analysis

Graph layers are ported from earlier repositories; sources and hashes are in [PORTS.md](PORTS.md).
