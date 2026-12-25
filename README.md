# SHARE: a pre-registered comparison of relational graph encoders

This repository tests whether SHARE, a graph encoder with shared relation weights, differs from RGCN and RGAT when everything else is held fixed. The data is rel-trial, a clinical-trial database from RelBench, with two prediction tasks.

## Results in short

Test-split means over 10 seeds:

| Model | study-outcome (ROC-AUC, higher is better) | study-adverse (NMAE, lower is better) |
|---|---|---|
| SHARE | 0.7126 | 0.1432 |
| RGCN | 0.7066 | 0.1411 |
| RGAT | 0.7098 | 0.1435 |
| SHARE without edges | 0.6927 | 0.1528 |
| LightGBM with neighbour statistics | 0.7019 | 0.1214 |

- **SHARE against RGCN and RGAT:** no difference was found on either task. SHARE and RGAT are equivalent within the pre-set margin. For SHARE and RGCN, the data cannot tell.
- **Does the graph help?** Real links beat shuffled links on both tasks. Having links beat having none on study-adverse only.
- **Simple baseline:** LightGBM beat SHARE on study-adverse. On study-outcome, no difference was detected.
- **Sharing weights:** on study-outcome, SHARE with a single shared matrix was equivalent to separate weights for every relation. On study-adverse, the test was inconclusive.

These results cover one database and two tasks. Full numbers are on the [Stage A](docs/01-stage-a-rel-trial/README.md) and [sweep](docs/02-basis-sweep/README.md) pages, and the limits are in the [overview](docs/00-overview/README.md).

## Phase map

| Phase | Status | Docs |
|---|---|---|
| 01 Stage A on rel-trial | finished, locked | [docs](docs/01-stage-a-rel-trial/README.md) |
| 02 Basis-count sweep | finished, locked | [docs](docs/02-basis-sweep/README.md) |
| 03 Planted-graph control | not locked | [docs](docs/03-planted-control/README.md) |
| 04 AdventureWorks | on `testing`; draft addendum, not locked | [docs](docs/04-adventureworks/README.md) |
| 05 Not run | stopped before any fit | [docs](docs/05-not-run/README.md) |

## Reference

- [Dataset](docs/dataset.md), [tasks and statistics](docs/usecase.md), [models](docs/models.md)
- [Glossary](docs/glossary.md), [path map for moved files](docs/path-map.md), [all documentation](docs/README.md)

## Layout

| Folder | Content |
|---|---|
| `docs/` | Documentation by phase |
| `prereg/` | Locked pre-registration addenda. Never edited or moved |
| `reports/` | Generated and hand-written reports, by phase |
| `scripts/` | Gate and report scripts, by phase |
| `src/spatial/` | Data, graph, models, runners, analysis |
| `tests/` | Unit and leakage tests |
| `runs/` | Run records, not in git |

## Reproduce

Rerun each locked phase from its tag: `stageA-locked` or `sweep-locked`. The head of `testing` changes paths outside `prereg/`, so the locked runners' start rule refuses it. Commands are in [docs/reproducing.md](docs/reproducing.md).

The graph layers are ported from two earlier repositories; sources and hashes are in [PORTS.md](PORTS.md).
