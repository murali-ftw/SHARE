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

## Synth2: where does SHARE's mechanism pay off?

A second synthetic study, built to contain the mechanisms SHARE has (one shared attention vector over relation-transformed messages, softmax across all neighbours). It is a capability demonstration, not a superiority claim. 600 fits (3 cells x 10 arms x 10 generator seeds x 2 model seeds), all finished, no failures, test split opened only after the lock. Test NMAE, lower is better, mean over 10 generator seeds.

| Model | R0 reference (heavy, per-relation mean) | C1 needle (top 2 rows by relevance) | N null |
|---|---|---|---|
| SHARE | 0.7085 | 0.7050 | 0.7973 |
| RGCN | 0.6453 | 0.7924 | 0.7970 |
| RGAT | 0.7221 | 0.7052 | 0.7975 |
| GAT | 0.8986 | 0.8548 | 0.7969 |
| SHARE, no edges | 0.9046 | 0.8581 | 0.7969 |
| LightGBM + rich aggregates | 0.7324 | 0.7698 | 0.7975 |

- **R0:** RGCN is better than SHARE by 0.063, as in the planted study; SHARE and RGAT are equivalent within the margin. Attention costs where the rule is a per-relation mean.
- **C1:** SHARE beats RGCN (+0.087), GAT and GraphSAGE (about +0.15) and LightGBM with rich aggregates (+0.065), all beyond the margin. SHARE and RGAT are equivalent (difference +0.0002). What pays off is attention over relation-transformed messages, not SHARE's one shared attention vector over RGAT's per-relation vectors.
- **N:** every arm is equivalent to no edges.
- **Cells dropped:** C3 (design flaw), C4u and C4h (failed G1 at the design review) and C2 (failed G5 at the validation gate, 0.488 against 0.5). None was re-tuned. The attention result therefore rests on C1 alone.
- Wording for a win: "SHARE beat X in a regime built to contain the mechanism it uses. This shows capability, not general superiority." Full tables, intervals and labels: [reports/synth2_results.md](reports/synth2_results.md).

## Study map

| Item | Status | Where |
|---|---|---|
| Stage A on rel-trial (history of the base snapshot) | finished, locked | `prereg/addendum.md`, `prereg/LOCK`, `reports/stageA_results.md` |
| Planted study, 7 cells, 378 fits | finished, locked | `prereg/addendum_planted.md`, `prereg/LOCK_planted`, [results](reports/planted_results.md) |
| Deviation after the lock: torch version check in the analysis | recorded | [prereg/deviations.md](prereg/deviations.md) |
| Synth2 study, 3 cells, 600 fits | finished, locked (addendum `e018e29`, lock `73e5219`, code `0c7dc8f`) | `prereg/addendum_synth2.md`, `prereg/LOCK_synth2`, [results](reports/synth2_results.md), [spec](docs/synth2/spec.md) |
| Synth2b, thin relations (SHARE vs RGAT) | planned, not started | [spec](docs/synth2/spec.md), last section |

## Reference

- [Study notes, decisions and progress](docs/synth/README.md), [decision log](docs/synth/decisions.md), [progress](docs/synth/progress.md)
- [Planted addendum](prereg/addendum_planted.md) and its [lock](prereg/LOCK_planted)
- [Synth2 addendum](prereg/addendum_synth2.md) and its [lock](prereg/LOCK_synth2)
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

The synth2 main run (branch `synth2`) used the GPU machine, from a clean clone at commit `73e5219` (code commit `0c7dc8f`):

    PYTHONPATH=src python -m spatial.synth2_main --list
    PYTHONPATH=src python -m spatial.synth2_main --device cuda
    PYTHONPATH=src python -m spatial.synth2_analysis

Graph layers are ported from earlier repositories; sources and hashes are in [PORTS.md](PORTS.md).
