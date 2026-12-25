# Documentation

Start with the [overview](00-overview/README.md) for the findings and their limits.

## Reference

| Page | Content |
|---|---|
| [dataset.md](dataset.md) | rel-trial: tables, graph, splits, missing values |
| [usecase.md](usecase.md) | Tasks, metrics, gates, comparisons, statistics, allowed claims |
| [models.md](models.md) | Encoders, baselines, controls, parameter counts, training |
| [glossary.md](glossary.md) | Terms used in the reports |
| [reproducing.md](reproducing.md) | How to rerun each locked phase |
| [path-map.md](path-map.md) | Old path to new path for every moved file |

## Phase map

| Phase | Status | Docs | Reports | Scripts | Pre-registration |
|---|---|---|---|---|---|
| 01 Stage A | finished, locked | [docs](01-stage-a-rel-trial/README.md) | [reports](../reports/01-stage-a-rel-trial/README.md) | [scripts](../scripts/01-stage-a-rel-trial/README.md) | [addendum.md](../prereg/addendum.md) |
| 02 Basis sweep | finished, locked | [docs](02-basis-sweep/README.md) | [reports](../reports/02-basis-sweep/README.md) | [none; in src](../scripts/02-basis-sweep/README.md) | [addendum_sweep.md](../prereg/addendum_sweep.md) |
| 03 Planted control | not locked | [docs](03-planted-control/README.md) | [branch `planted`](../reports/03-planted-control/README.md) | [branch `planted`](../scripts/03-planted-control/README.md) | none committed |
| 04 AdventureWorks | on `testing`; draft, not locked | [docs](04-adventureworks/README.md) | none yet | [scripts](../scripts/04-adventureworks/) | [addendum_aw_DRAFT.md](../prereg/addendum_aw_DRAFT.md) (draft) |
| 05 Not run | stopped | [docs](05-not-run/README.md) | [branch `relsalt`](../reports/05-not-run/README.md) | [branch `relsalt`](../scripts/05-not-run/README.md) | none |
| Common | shared by 01 and 02 | [dataset.md](dataset.md) | [reports](../reports/common/README.md) | [scripts](../scripts/common/README.md) | |
