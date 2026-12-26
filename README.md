# SHARE4: synthetic studies for a pre-registered comparison of relational graph encoders

This repository holds the synthetic studies of the SHARE spatial-encoder benchmark (planted study, synth2, synth2b, synth2c). A generated relational graph with a known rule is used to ask whether the pipeline can detect planted relational signal, and whether SHARE, a graph encoder with shared relation weights, differs from RGCN and RGAT when the truth is known. It is supporting evidence only. Real-data results carry the claims, and a tie or a loss is reported as it is.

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

## Synth2b: thin relations

Same mechanism, but 60 relations with 5,000 rows each, so relations are thin. T3 uses the C1 rule with noise; T3p uses the plain per-relation mean. 400 fits, all finished. Test NMAE (lower is better), mean over generator seeds. Gates G5 0.598 (T3) and 0.645 (T3p). Cells T1, T2 and V1 were dropped at the gates and not re-tuned.

| Model | T3 (C1 rule, thin, noisy) | T3p (plain mean, thin) |
|---|---|---|
| SHARE | 0.7203 | 0.7154 |
| RGAT | 0.7260 | 0.7210 |
| RGCN | 0.8109 | 0.6499 |
| GAT | 0.8548 | 0.8964 |
| GraphSAGE | 0.8574 | 0.8966 |
| SHARE, shuffled edges | 0.8534 | 0.8849 |
| SHARE, no edges | 0.8578 | 0.9001 |
| LightGBM + rich aggregates | 0.7710 | 0.7440 |

- SHARE beats RGCN in T3 (+0.091); RGCN beats SHARE in T3p (-0.066). SHARE beats the rich aggregates by 0.051 (T3) and 0.029 (T3p).
- SHARE against RGAT: +0.0058 and +0.0056, a difference but equivalent within the margin (0.0269, 0.0261). The "use over RGAT" rule was not met.
- Full tables: [reports/synth2b_results.md](reports/synth2b_results.md).

## Synth2c: parameter-matched RGAT

Cell T3 on fresh generator seeds 10 to 19, 100 fits. RGAT has more parameters than SHARE at R = 60 (124,833 against 94,369), so the study adds RGAT at hidden 54 (93,823) and SHARE at hidden 74 (125,019). Test NMAE: SHARE large 0.7126, SHARE 0.7143, RGAT matched 0.7198, RGAT 0.7230, SHARE cohort shuffle 0.8372.

- SHARE against matched RGAT: +0.0055 (95% interval +0.0014 to +0.0096), equivalent within the margin 0.0269. Shrinking RGAT to match cost it nothing measurable.
- At about 94,000 parameters SHARE and a smaller RGAT are equivalent: shared attention adds no measurable accuracy here. Not tested: a matched RGAT at larger relation counts.
- Full tables: [reports/synth2c_results.md](reports/synth2c_results.md).

Wording for any win over RGAT: "SHARE beat X in a regime built to contain the mechanism it uses. This shows capability, not general superiority." and "RGAT has more parameters here; the result does not separate the shared attention vector from the smaller parameter count."

## Real-data results (other branches)

On branch `testing`: AdventureWorks task A (ROC-AUC) SHARE 0.7464, RGCN 0.7840, RGAT 0.7478, GAT 0.7729, GraphSAGE 0.7992, LightGBM with aggregates 0.7435, so no "SHARE works" claim. Olist O1 and O2 (SHARE 0.5068 and 0.5878; RGCN 0.5278 and 0.5804): the "SHARE works" condition was met in neither task. The SupplyGraph tasks all failed their validation gate; test labels were never opened.

## Study map

| Item | Status | Where |
|---|---|---|
| Stage A on rel-trial (history of the base snapshot) | finished, locked | `prereg/addendum.md`, `prereg/LOCK`, [reports/stageA_results.md](reports/stageA_results.md) |
| Planted study, 7 cells, 378 fits | finished, locked | `prereg/addendum_planted.md`, `prereg/LOCK_planted`, [results](reports/planted_results.md) |
| Deviation after the lock: torch version check in the analysis | recorded | [prereg/deviations.md](prereg/deviations.md) |
| Synth2, 3 cells, 600 fits | finished, locked (addendum `e018e29`, lock `73e5219`, code `0c7dc8f`) | `prereg/addendum_synth2.md`, [results](reports/synth2_results.md), [spec](docs/synth2/spec.md) |
| Synth2b, thin relations, 2 cells, 400 fits | finished, locked (addendum `62110b3`, lock `16edb9a`, code `b93ed4f`) | `prereg/addendum_synth2b.md`, [results](reports/synth2b_results.md) |
| Synth2c, parameter-matched, 100 fits | finished, locked (addendum `42793ae`, lock `9cbe2c2`, code `f76e795`) | `prereg/addendum_synth2c.md`, [results](reports/synth2c_results.md) |

No further synthetic studies are planned.

## Branches

| Branch | Folder on the Mac | Content |
|---|---|---|
| `testing` | SHARE | The benchmark code and locked pre-registrations: rel-trial Stage A and sweep, AdventureWorks, SupplyGraph gate, Olist; layout by phase |
| `comparison` | SHARE2 | AdventureWorks data, labels and stored results; no benchmark code |
| `implementation` | SHARE3 | SupplyGraph and Olist data and documents; no benchmark code |
| `final` | SHARE4 | Base snapshot: the planted study as first committed |
| `synth2` (this branch) | SHARE4 | Planted study, synth2, synth2b, synth2c |

## Reference

- [Study notes](docs/synth/README.md), [decision log](docs/synth/decisions.md), [progress log (archived)](docs/archive/progress.md), [all documentation](docs/README.md), [path map for moved files](docs/path-map.md)
- [Planted addendum](prereg/addendum_planted.md) and its [lock](prereg/LOCK_planted)
- [Synth2 addendum](prereg/addendum_synth2.md) and its [lock](prereg/LOCK_synth2)
- [Gate report](reports/planted_gates.md) (validation only), [mechanism figures](reports/planted_mechanism_attention.svg), [reports index](reports/README.md)

## Layout

| Folder | Content |
|---|---|
| `docs/` | Plans and notes; `docs/synth/`, `docs/synth2/`; stale notes in `docs/archive/` |
| `prereg/` | Locked pre-registration addenda and deviations. Locked files are never edited |
| `reports/` | Generated reports and figures; phase folders index them (`common`, `01`, `02`, `03`, `08`, `archive`) |
| `scripts/` | Stage A phase scripts, by phase |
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

The synth2 main run used the GPU machine, from a clean clone at commit `73e5219` (code commit `0c7dc8f`; the tag `synth2-locked` marks that code commit):

    PYTHONPATH=src python -m spatial.synth2_main --list
    PYTHONPATH=src python -m spatial.synth2_main --device cuda
    PYTHONPATH=src python -m spatial.synth2_analysis

Synth2b (`synth2b_main`, `synth2b_analysis`) ran from `16edb9a` (code commit `b93ed4f`, tag `synth2b-locked`). Synth2c (`synth2c_main`, `synth2c_analysis`) ran from `9cbe2c2` (code commit `f76e795`, tag `synth2c-locked`). Each runner's start rule needs a clean tree, its pinned code commit as an ancestor, and only `prereg/` changed since. The synth2c commit edits `synth2.required_lock`, so the synth2b runner refuses to start from the current head; its analysis still runs. Rerun synth2b from `16edb9a`.

Graph layers are ported from earlier repositories; sources and hashes are in [PORTS.md](PORTS.md).
