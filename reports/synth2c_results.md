# Synth2c study: results (test split)

**Run status: complete.** 100 of 100 records, no open failure.

Failed fits: none on file.

Code commit (pinned): `f76e7956e34ecb1f0bb7dfbd19029e8c1f1c139e`; HEAD of the fits: `9cbe2c2017937825c10968d00849f5e8691bdb6c`; addendum sha256: `9882d631094b9b3e380d7a2af1f53506777e56760395dab44cb374262d86b7a5`. Fits on cuda (NVIDIA GeForce RTX 4070 Ti, CUDA 13.2), torch_version `2.15.0+cu132`, layers: edgewise (spatial.synth2b_layers). **GPU runs are not bit-reproducible:** a rerun gives slightly different numbers.

Analysis commit: `9cbe2c2017937825c10968d00849f5e8691bdb6c` (the records' code commit is `f76e7956e34ecb1f0bb7dfbd19029e8c1f1c139e`).

Design: cell T3 (R = 60, top 2 rows by relevance), 5 arms × 10 fresh generator seeds (10 to 19) × 2 model seeds = 100 fits.

Hidden size 64, except by the size rule: RGAT matched 54 (closest to SHARE's parameter count at 64), SHARE large 74 (closest to RGAT's at 64).

Test NMAE, lower is better. Differences are signed so that positive means A is better. Unit: generator seed (10), after averaging the 2 model seeds; intervals mean ± t × SD / √10 with 9 df (t = 2.262 for 95%, 1.833 for 90%). The sensitivity rows use the 20 paired fits (19 df), which are not independent, and carry no label.

Labels: *difference* = p < 0.05 after Holm within the family, and the 95% interval excludes 0; *equivalent within delta* = the 90% interval lies strictly inside ±0.0269 (unadjusted). *No detectable difference* = neither: the data cannot separate the arms, which does not show that they perform the same.

The cell was built to contain the mechanism SHARE has. The results show what the encoders can represent; they are not evidence about real data.

## Control and primary comparisons

Control, SHARE vs its cohort shuffle: **holds** (mean difference +0.1229, 95% interval [+0.1094, +0.1364], 90% interval [+0.1120, +0.1339], δ = 0.0269). It holds if the comparison is labelled a difference with SHARE better and the mean exceeds δ.

- **SHARE vs RGAT matched** (named contrast, both at SHARE's parameter count; hidden 64, 94,369 parameters vs hidden 54, 93,823 parameters): **equivalent within delta** (mean difference +0.0055, 95% interval [+0.0014, +0.0096], 90% interval [+0.0022, +0.0089], δ = 0.0269, p (Holm) 0.0137).
  - Zero lies outside the 95% interval, but the mean difference is not larger than δ.
- **SHARE large vs RGAT** (both at RGAT's parameter count; hidden 74, 125,019 parameters vs hidden 64, 124,833 parameters): **equivalent within delta** (mean difference +0.0103, 95% interval [+0.0042, +0.0165], 90% interval [+0.0053, +0.0154], δ = 0.0269, p (Holm) 0.0129).
  - Zero lies outside the 95% interval, but the mean difference is not larger than δ.
- **SHARE vs RGAT** (both at hidden 64, the replication of synth2b on fresh seeds; hidden 64, 94,369 parameters vs hidden 64, 124,833 parameters): **equivalent within delta** (mean difference +0.0087, 95% interval [+0.0032, +0.0142], 90% interval [+0.0043, +0.0132], δ = 0.0269, p (Holm) 0.0129).
  - Zero lies outside the 95% interval, but the mean difference is not larger than δ.

### Primary family (Holm over the 3)

| A vs B | Unit | Mean | 95% interval | 90% interval | p | p (Holm) | Label |
|---|---|---|---|---|---|---|---|
| SHARE vs RGAT matched | 10 generator seeds | +0.0055 | [+0.0014, +0.0096] | [+0.0022, +0.0089] | 0.0137 | 0.0137 | difference, A better; equivalent within delta |
|  | sensitivity, 20 fits | +0.0055 | [+0.0008, +0.0103] | [+0.0016, +0.0094] | 0.0242 |  |  |
| SHARE large vs RGAT | 10 generator seeds | +0.0103 | [+0.0042, +0.0165] | [+0.0053, +0.0154] | 0.0043 | 0.0129 | difference, A better; equivalent within delta |
|  | sensitivity, 20 fits | +0.0103 | [+0.0057, +0.0150] | [+0.0065, +0.0142] | 0.0002 |  |  |
| SHARE vs RGAT | 10 generator seeds | +0.0087 | [+0.0032, +0.0142] | [+0.0043, +0.0132] | 0.0059 | 0.0129 | difference, A better; equivalent within delta |
|  | sensitivity, 20 fits | +0.0087 | [+0.0032, +0.0142] | [+0.0042, +0.0132] | 0.0035 |  |  |

### Control (outside the family, so its p is not adjusted)

| A vs B | Unit | Mean | 95% interval | 90% interval | p | p (Holm) | Label |
|---|---|---|---|---|---|---|---|
| SHARE vs SHARE, cohort shuffle | 10 generator seeds | +0.1229 | [+0.1094, +0.1364] | [+0.1120, +0.1339] | 7.1e-09 | 7.1e-09 | difference, A better |
|  | sensitivity, 20 fits | +0.1229 | [+0.1132, +0.1326] | [+0.1149, +0.1309] | 1.9e-16 |  |  |

## Test and validation NMAE per arm (mean, SD over generator seeds)

| Arm | Test | Validation |
|---|---|---|
| SHARE | 0.7143 (0.0077) | 0.7103 (0.0078) |
| SHARE, cohort shuffle | 0.8372 (0.0241) | 0.8256 (0.0147) |
| RGAT | 0.7230 (0.0121) | 0.7162 (0.0064) |
| RGAT matched | 0.7198 (0.0111) | 0.7127 (0.0081) |
| SHARE large | 0.7126 (0.0076) | 0.7051 (0.0095) |

## Descriptive (no labels)

- SHARE vs SHARE large: capacity effect: negative means the larger SHARE is better.
- RGAT vs RGAT matched: cost to RGAT of shrinking: positive means the full RGAT is better.

| A vs B | Unit | Mean | 95% interval | 90% interval |
|---|---|---|---|---|
| SHARE vs SHARE large | 10 generator seeds | -0.0016 | [-0.0046, +0.0013] | [-0.0040, +0.0007] |
|  | sensitivity, 20 fits | -0.0016 | [-0.0067, +0.0034] | [-0.0058, +0.0025] |
| RGAT vs RGAT matched | 10 generator seeds | -0.0032 | [-0.0075, +0.0011] | [-0.0067, +0.0003] |
|  | sensitivity, 20 fits | -0.0032 | [-0.0075, +0.0012] | [-0.0068, +0.0004] |

### Size and cost (means over the fits of an arm; memory is the largest peak)

| Arm | Hidden | Parameters | Seconds per fit | Epochs | Peak GPU GB |
|---|---|---|---|---|---|
| SHARE | 64 | 94,369 | 29.9 | 24.3 | 0.89 |
| SHARE, cohort shuffle | 64 | 94,369 | 26.8 | 21.7 | 0.89 |
| RGAT | 64 | 124,833 | 27.0 | 21.3 | 0.89 |
| RGAT matched | 54 | 93,823 | 28.8 | 24.2 | 0.76 |
| SHARE large | 74 | 125,019 | 33.5 | 25.1 | 1.02 |

### T3 in synth2b and here (SHARE and RGAT at hidden 64)

Test NMAE: mean (SD over generator seeds). Difference: mean and 95% interval, positive = SHARE better. Different graphs of the same cell: nothing is pooled across the rows.

| Study | Generator seeds | SHARE | RGAT | SHARE vs RGAT |
|---|---|---|---|---|
| synth2b | 0 to 9 | 0.7203 (0.0124) | 0.7260 (0.0103) | +0.0058 [+0.0017, +0.0098] |
| synth2c | 10 to 19 | 0.7143 (0.0077) | 0.7230 (0.0121) | +0.0087 [+0.0032, +0.0142] |
