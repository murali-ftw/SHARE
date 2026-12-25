# Olist scripts and what they reuse

Decided 2026-12-26: new Olist scripts import the shared parts, and no `aw_*` file is edited. No fit has been run.

## Files

| File | Role | Imported from earlier work |
|---|---|---|
| `src/spatial/olist_data.py` | graph, tasks, `OLIST_LOCK`, the shuffles, `FANOUTS`, `GATE_PASSED` | RelBench classes; `spatial.controls.shuffle_graph` |
| `src/spatial/olist_fit.py` | one graph fit | `spatial.train.fit`, `aw_layers` |
| `src/spatial/olist_device.py` | CPU or GPU for the graph fits | ported from SHARE4 `spatial/devices.py` |
| `src/spatial/olist_lgbm.py` | one LightGBM fit | `spatial.baselines` |
| `src/spatial/olist_pin.py` | data pin, `docs/07-olist/data.sha256` | `aw_pin`, `scg_pin` |
| `scripts/07-olist/run_olist.py` | gate, gate report and main run | `run_aw.py` (arms, seeds, exit codes, hardware record), `spatial.runner.preflight` |
| `src/spatial/olist_analysis.py` | results and sensitivity tables | `spatial.analysis`, record reading from `aw_analysis` |
| `scripts/07-olist/olist_shuffle_check.py` | [shuffle.md](shuffle.md) | |
| `scripts/07-olist/olist_probe.py` | [probe.md](probe.md) | |
| `scripts/07-olist/olist_timing.py` | seconds and GPU memory, for the GPU machine | settings of `spatial.train`, `olist_device` |

## LightGBM arms

Each arm contains the one before it.

| Arm | Columns | Content |
|---|---|---|
| `lgbm_snapshot` | 2 | the order's own features |
| `lgbm_snapshot_agg` | 16 | + one-hop count, mean and SD |
| `lgbm_snapshot_history` | 24 | + seller and product history |

## Fits per task

| Arm | Seeds | Fits |
|---|---|---|
| SHARE, RGCN, RGAT, GAT, GraphSAGE on real edges; SHARE day-cohort shuffle; SHARE no edges | 0-9 | 70 |
| SHARE global shuffle | 0-4 | 5 |
| SHARE `shuffled_own_kept` (exploratory, no label, not in the gate) | 0-4 | 5 |
| three LightGBM arms | 0-9 | 30 |
| **Total** (80 graph) | | **110** |

## Shuffle

Stage A's cohort shuffle permutes rows with the same timestamp. On Olist that changes 0.5% of order-item edges, and the 50% floor refuses it. `olist_data.shuffle_graph` uses calendar days instead. The global shuffle is Stage A's, unchanged. `shuffled_own_kept` is the day-cohort shuffle of the same run seed with the order-item and order-payment edges put back, so the two arms differ in those edges only. Effects on what a seed can see are in [shuffle.md](shuffle.md).

## Order of work

1. Set `olist_data.FANOUTS` after the timing probe. Until then the gate and the main run refuse to start.
2. Run `run_olist.py --gate`, then `--gate-report`.
3. Set `olist_data.GATE_PASSED`. Commit. That commit is the addendum's code commit, because later commits may touch only `prereg/`.
4. Lock, then run `run_olist.py`, then `python -m spatial.olist_analysis`.

## Device

`run_olist.py --device cuda` runs the graph fits on the GPU; the default is the CPU. LightGBM always runs on the CPU. Use one device throughout: a stored record from the other device stops the run, and the analysis refuses mixed records.

- `torch.cuda.set_per_process_memory_fraction(0.75)` is the first CUDA call of each fit process. If CUDA is missing the fit fails; it never falls back to the CPU.
- `spatial.train.fit` runs unchanged on both devices. For the GPU, `olist_device.place` wraps the model: batches go to the GPU and the outputs come back to the CPU, where the loss is computed. SHARE4 computes the loss on the GPU instead.
- GPU fits are not bit-reproducible (`index_reduce` has no deterministic CUDA version). The record holds the GPU name, peak GPU memory and the warnings.

## Sensitivity tables

Both cover the seven comparisons, are unadjusted, carry no label and need no extra fit.

- **Clustered bootstrap** (addendum section 8). Whole clusters of orders are resampled. An order's cluster is the seller of its first item (lowest `order_item_id`). An order without items is a cluster of its own.
- **O2 label rules** (addendum section 3). The main-run predictions are scored against labels from the earliest review and from the minimum score. The models are not refitted, so training and early stopping still use the latest review.
