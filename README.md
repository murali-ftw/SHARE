# SHARE: a pre-registered comparison of relational graph encoders

This repository tests whether SHARE, a graph encoder with shared relation weights, differs from RGCN and RGAT when everything else is held fixed. The data is rel-trial, a clinical-trial database from RelBench, with two prediction tasks.

**Main result.** No pre-registered comparison found a difference between SHARE and RGCN or RGAT on either task. On one task, study-adverse, a gradient-boosted tree baseline beat SHARE. The [overview](docs/00-overview/README.md) gives the findings and their limits.

## Phase map

| Phase | Status | Result | Docs |
|---|---|---|---|
| 01 Stage A on rel-trial | finished, locked | SHARE vs RGAT "equivalent"; SHARE vs RGCN "no detectable difference", on both tasks | [docs](docs/01-stage-a-rel-trial/README.md) |
| 02 Basis-count sweep | finished, locked | study-outcome: B = 1, 4 and 10 "equivalent" to free weights; study-adverse: inconclusive | [docs](docs/02-basis-sweep/README.md) |
| 03 Planted-graph control | not locked | none | [docs](docs/03-planted-control/README.md) |
| 04 AdventureWorks | on branch `comparison` | none here | [docs](docs/04-adventureworks/README.md) |
| 05 Not run | stopped before any fit | none | [docs](docs/05-not-run/README.md) |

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
