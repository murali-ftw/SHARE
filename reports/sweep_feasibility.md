# Basis-count sweep: feasibility (Phase 1, 2026-12-23)

**Validation only.** Every fit here ran with test evaluation switched off (`train.fit(..., with_test=False)`). The records hold no test field, and the driver asserts this. No test label was read.

- **Code:** commit `be47ee5` (the `full_relation_weights` setting, the `init_match_bases=10` rescale, and tests).
- **Settings:** the same as Stage A (depth 3, fanout [10, 10, 10], batch 512, hidden 64, AdamW lr 1e-3, weight decay 1e-4, clip 1.0, patience 4, at most 50 epochs), with `init_match_bases=10`.
- **Hardware and outputs:** one fit per process, CPU, 8 torch threads, under `caffeinate -i`. Records are in `runs/sweep_smoke/` (run outputs, not committed).

## Parameter counts (30 directed edge types, hidden 64)

| Arm | Relation weights per layer | Graph layers (3) | Model total |
|---|---|---|---|
| B = 1 | 4,126 | 25,242 | 91,675 |
| B = 2 | 8,252 | 37,620 | 104,053 |
| B = 4 | 16,504 | 62,376 | 128,809 |
| B = 8 | 33,008 | 111,888 | 178,321 |
| B = 10 | 41,260 | 136,644 | 203,077 |
| B = 30 (free, 30 × 64 × 64) | 122,880 | 381,504 | 447,937 |

- Every layer also holds the self-loop W0 with bias (4,160) and the shared attention vectors (128).
- The feature encoder (66,368) and the head (65) are the same in every arm.
- The counts for B = 1, B = 10 and B = 30 equal the `n_params` stored by the fits. All six are asserted in `tests/test_models.py`.

## Initialisation after the rescale (owner decision 1)

The rescale sets each layer's variance of the effective W_r to that of the B = 10 model from the same seed. Measured on the rel-trial graph, seeds 0 to 2, all arms and layers:
- **Match:** the largest relative deviation from B = 10 is 1.4e-7.
- **Random numbers:** the RNG state after construction is identical with and without the rescale.
- **Other parameters:** every parameter other than the bases or W_r is identical.
- **B = 10:** the model with the setting equals the model without it, bit for bit.

Seed 0:

| Arm | Before (layers 1 / 2 / 3) | After | Factors |
|---|---|---|---|
| B = 1 | 2.40e-5 / 3.29e-5 / 2.41e-5 | 2.2245e-4 / 2.0678e-4 / 2.1411e-4 | 3.04 / 2.51 / 2.98 |
| B = 2 | 7.06e-5 / 6.17e-5 / 5.24e-5 | same | 1.78 / 1.83 / 2.02 |
| B = 4 | 9.06e-5 / 1.08e-4 / 1.03e-4 | same | 1.57 / 1.38 / 1.44 |
| B = 8 | 1.71e-4 / 1.70e-4 / 2.06e-4 | same | 1.14 / 1.11 / 1.02 |
| B = 10 | 2.2245e-4 / 2.0678e-4 / 2.1411e-4 | unchanged | 1 |
| B = 30 (free) | 3.33e-4 / 3.33e-4 / 3.32e-4 | same | 0.82 / 0.79 / 0.80 |

Only the variance over all entries is matched. Per-relation starting scales still differ between the basis path and the free path.

## Reproduction gate (owner decision 3)

The gate refit SHARE B = 10, seed 0, on study-outcome from `be47ee5`, with `init_match_bases=10` set and test evaluation off. It was compared with `runs/stageA/study-outcome__share__real__s0.json`, which comes from code commit `c40d7719`.

| Item | Stage A | Refit | Equal |
|---|---|---|---|
| Validation metric, every epoch (13 epochs) | – | – | 13 of 13, exactly |
| Training loss, every epoch | – | – | 13 of 13, exactly |
| Batches per epoch | – | – | 13 of 13 |
| Epochs run / best epoch | 13 / 8 | 13 / 8 | yes |
| Best validation metric | 0.6654738450404084 | 0.6654738450404084 | yes, exactly |
| Parameters | 203,077 | 203,077 | yes |

The only difference in settings is `init_match_bases`: absent in Stage A, 10 in the refit. **The gate passes.**

## Smoke fits (seed 0, validation only)

| Task | Arm | Epochs run | Seconds per epoch (mean / max) | Load and build (s) | Seconds per fit | Peak memory (GB) |
|---|---|---|---|---|---|---|
| study-outcome | B = 1 | 13 | 10.70 / 11.79 | 6.6 | 146 | 10.56 |
| study-outcome | B = 30 | 13 | 10.79 / 12.01 | 6.6 | 147 | 10.29 |
| study-outcome | B = 10 (reproduction) | 13 | 10.75 / 12.71 | 6.1 | 146 | 9.63 |
| study-adverse | B = 1 | 12 | 34.90 / 36.45 | 6.8 | 426 | 10.27 |
| study-adverse | B = 30 | 17 | 34.47 / 37.06 | 7.1 | 593 | 11.61 |

- **Cost does not depend on B.** Seconds per epoch are the same across B within about 1%, because every arm forms all 30 W_r and the messages h·W_r.
- **Memory:** peak memory stayed below 12 GB, well under the 20 GB stop rule. The Stage A SHARE B = 10 fits peaked at up to 16.6 GB.
- **Validation metrics** (one seed each; no conclusions drawn):

  | Fit | Validation metric |
  |---|---|
  | study-outcome AUC, B = 1 | 0.6618 |
  | study-outcome AUC, B = 30 | 0.6692 |
  | study-outcome AUC, B = 10 | 0.6655 |
  | study-adverse NMAE, B = 1 | 0.1499 |
  | study-adverse NMAE, B = 30 | 0.1491 |

## Time estimate for the 100 new fits (10 seeds × 5 arms × 2 tasks), one fit at a time

**Typical:**
- Seconds per epoch: the smoke means for B = 1 and B = 30. For B = 2, 4 and 8, the largest of the measured means is used (B = 1, B = 30, and Stage A B = 10).
- Epochs per fit: the Stage A SHARE mean epochs-to-stop (11.5 for study-outcome, 14.1 for study-adverse).
- Load and build: about 7 s per fit.

**Upper bound:** every fit runs all 50 epochs, at the slowest single epoch measured in the smoke fits or in Stage A SHARE B = 10 (12.0 s for study-outcome, 37.1 s for study-adverse).

| Part | Task | Fits | Typical | Upper bound |
|---|---|---|---|---|
| 1 | study-outcome | 50 | 1.8 h | 8.4 h |
| 2 | study-adverse | 50 | 6.9 h | 25.8 h |
| | **Both** | **100** | **8.7 h** | **34.3 h** |

Each part's upper bound is under 30 h.

The overall upper bound is higher than the provisional 31.6 h, which used the slowest fit's *mean* seconds per epoch (10.6 s and 34.7 s). This estimate uses the slowest *single* epoch instead.

Disk: 206 GB free.
