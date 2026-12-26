# Synth2b study: results (test split)

**Run status: complete.** 400 of 400 records, no open failure.

Failed fits: none on file.

Code commit (pinned): `b93ed4f8fc77a4e1961f4bbdb5c79bfbccf30ff6`; HEAD of the fits: `16edb9ac81d447b5203eb4f1a6aecc9a32b051c9`; addendum sha256: `665844f6d950ac0e133c0c8e9c033431308a9d1f0476cd960daa3bc49bd99b7f`. Graph fits on cuda (NVIDIA GeForce RTX 4070 Ti, CUDA 13.2), torch_version `2.15.0+cu132`, SHARE, RGCN and RGAT layers: edgewise (spatial.synth2b_layers); LightGBM fits on the CPU, torch_version `2.15.0`. **GPU runs are not bit-reproducible:** a rerun gives slightly different numbers.

Analysis commit: `16edb9ac81d447b5203eb4f1a6aecc9a32b051c9` (the records' code commit is `b93ed4f8fc77a4e1961f4bbdb5c79bfbccf30ff6`).

Design: 2 cells × 10 arms × 10 generator seeds × 2 model seeds = 400 fits.

**This is a post-hoc extension.** The cells were chosen after the synth2 test results were known, and T3 and T3p were added after two thinner cells had failed the gates (listed below).

Test NMAE, lower is better. Differences are signed so that positive means A is better. Unit: generator seed (10), after averaging the 2 model seeds; intervals mean ± t × SD / √10 with 9 df (t = 2.262 for 95%, 1.833 for 90%). The sensitivity rows use the 20 paired fits (19 df), which are not independent, and carry no label.

Labels: *difference* = p < 0.05 after Holm within the family of the cell, and the 95% interval excludes 0; *equivalent* = the 90% interval lies strictly inside ±δ of the cell (unadjusted). *No detectable difference* = neither: the data cannot separate the arms, which does not show that they perform the same. The column *Holm, across cells* adjusts the same comparison over the two cells; no label uses it.

The cells were built to contain the mechanisms SHARE has, so a win shows what the encoder can represent; it is not evidence about real data. There is no null cell at R = 60; the synth2 null cell had R = 30.

## Named contrast: SHARE vs RGAT

Rule fixed in advance: SHARE has a use over RGAT in a cell if SHARE vs RGAT is labelled a difference with SHARE better and the mean difference exceeds δ. No claim is made for a cell where SHARE does not beat both of its controls (cohort shuffle, no edges) by more than δ.

Parameters: SHARE 94,369, RGAT 124,833, RGCN 94,113. The counts are not matched.

- **T3: thin and noisy, R = 60, top 2 rows by relevance (the C1 rule).** The pipeline detects the planted signal in T3. SHARE vs RGAT: **equivalent within delta** (mean difference +0.0058, 95% interval [+0.0017, +0.0098], 90% interval [+0.0025, +0.0090], δ = 0.0269, p (Holm, in cell) 0.0103).
  - The difference is not larger than δ, so the rule for a use over RGAT is not met.
  - Next to it, SHARE vs RGCN: **difference, SHARE better** (mean difference +0.0906, 95% interval [+0.0840, +0.0973], 90% interval [+0.0852, +0.0960], δ = 0.0269, p (Holm, in cell) 1.2e-09).
  - Next to it, SHARE vs LightGBM snapshot + rich aggregates: **difference, SHARE better** (mean difference +0.0507, 95% interval [+0.0435, +0.0579], 90% interval [+0.0449, +0.0566], δ = 0.0269, p (Holm, in cell) 1.8e-07).
- **T3p: thin and plain, R = 60, per-relation means of all rows (the R0 rule).** The pipeline detects the planted signal in T3p. SHARE vs RGAT: **equivalent within delta** (mean difference +0.0056, 95% interval [+0.0029, +0.0082], 90% interval [+0.0034, +0.0077], δ = 0.0261, p (Holm, in cell) 0.0011).
  - The difference is not larger than δ, so the rule for a use over RGAT is not met.
  - Next to it, SHARE vs RGCN: **difference, RGCN better** (mean difference -0.0655, 95% interval [-0.0715, -0.0595], 90% interval [-0.0703, -0.0606], δ = 0.0261, p (Holm, in cell) 5.5e-09).
  - Next to it, SHARE vs LightGBM snapshot + rich aggregates: **difference, SHARE better** (mean difference +0.0285, 95% interval [+0.0243, +0.0328], 90% interval [+0.0251, +0.0320], δ = 0.0261, p (Holm, in cell) 3.2e-07).

**No cell qualifies: in these regimes the shared attention vector gives no measurable advantage over per-relation vectors.**

## Reference: R = 30 next to R = 60 (descriptive)

Test NMAE: mean (SD over generator seeds). Differences: mean and 95% interval, positive = SHARE better. The cells are different graphs, so nothing is paired or pooled across rows, and no trend was tested. Dense and edge-wise layers compute the same function up to float rounding. R0 has heavy row counts and T3p uniform ones, so that pair differs in more than R.

| Cell | Relations | Rows per relation | Rule | Layers | SHARE | RGAT | SHARE vs RGAT | RGCN | SHARE vs RGCN |
|---|---|---|---|---|---|---|---|---|---|
| C1 (synth2) | 30 | 10,000 | top 2 rows by relevance | dense | 0.7050 (0.0127) | 0.7052 (0.0121) | +0.0002 [-0.0082, +0.0086] | 0.7924 (0.0103) | +0.0874 [+0.0774, +0.0973] |
| T3 | 60 | 5,000 | top 2 rows by relevance | edge-wise | 0.7203 (0.0124) | 0.7260 (0.0103) | +0.0058 [+0.0017, +0.0098] | 0.8109 (0.0124) | +0.0906 [+0.0840, +0.0973] |
| R0 (synth2) | 30 | 1,839 to 92,004 (heavy, 50:1) | per-relation means | dense | 0.7085 (0.0126) | 0.7221 (0.0131) | +0.0136 [+0.0080, +0.0192] | 0.6453 (0.0100) | -0.0632 [-0.0685, -0.0580] |
| T3p | 60 | 5,000 | per-relation means | edge-wise | 0.7154 (0.0094) | 0.7210 (0.0109) | +0.0056 [+0.0029, +0.0082] | 0.6499 (0.0068) | -0.0655 [-0.0715, -0.0595] |

## Dropped cells

Three thin cells with the noisy rule were tried (R = 100, 300 and 60) and two were dropped at the validation gate. No cell was re-tuned, and no test split of a dropped cell was used. G5 = (no edges - SHARE real) / (no edges - row-oracle) needs ≥ 0.5; G6 needs SDD ≤ δ.

| Cell | Relations | Fails | G5 | SDD | δ | No edges | SHARE real | Row-oracle |
|---|---|---|---|---|---|---|---|---|
| T1 | 100 | G5 and G6 | 0.482 | 0.0312 | 0.0261 | 0.8557 | 0.7301 | 0.5951 |
| T2 | 300 | G5 | 0.227 | 0.0088 | 0.0241 | 0.8325 | 0.7778 | 0.5912 |

V1 (the C1 rule, R = 30, heavy row counts 20:1) was dropped before any fit: G2 0.0325 (needs ≤ 0.02), G1 0.238. The sampler drops 12.4% of its visible rows at fanout 10. Variable row counts together with noisy neighbours are therefore untested.

Dropped in synth2: C3, C4u and C4h before the gate, C2 at the gate (reports/synth2_results.md).

## Test NMAE per cell and arm (mean, SD over generator seeds)

| Arm | T3 | T3p |
|---|---|---|
| SHARE | 0.7203 (0.0124) | 0.7154 (0.0094) |
| SHARE, cohort shuffle | 0.8534 (0.0200) | 0.8849 (0.0097) |
| SHARE, no edges | 0.8578 (0.0234) | 0.9001 (0.0139) |
| RGCN | 0.8109 (0.0124) | 0.6499 (0.0068) |
| RGAT | 0.7260 (0.0103) | 0.7210 (0.0109) |
| GAT | 0.8548 (0.0256) | 0.8964 (0.0134) |
| GraphSAGE | 0.8574 (0.0234) | 0.8966 (0.0133) |
| LightGBM snapshot | 0.8575 (0.0233) | 0.9001 (0.0140) |
| LightGBM snapshot + mean aggregates | 0.7772 (0.0158) | 0.7489 (0.0082) |
| LightGBM snapshot + rich aggregates | 0.7710 (0.0158) | 0.7440 (0.0078) |

## Primary comparisons (Holm over the 6 of a cell)

### T3: thin and noisy, R = 60, top 2 rows by relevance (the C1 rule) (δ = 0.0269)

| A vs B | Unit | Mean | 95% interval | 90% interval | p | p (Holm, in cell) | p (Holm, across cells) | Label |
|---|---|---|---|---|---|---|---|---|
| SHARE vs SHARE, cohort shuffle | 10 generator seeds | +0.1331 | [+0.1214, +0.1448] | [+0.1237, +0.1426] | 9.5e-10 | 4.7e-09 | 9.5e-10 | difference, A better |
|  | sensitivity, 20 fits | +0.1331 | [+0.1254, +0.1409] | [+0.1267, +0.1395] | 6.3e-19 |  |  |  |
| SHARE vs SHARE, no edges | 10 generator seeds | +0.1376 | [+0.1245, +0.1506] | [+0.1270, +0.1482] | 1.9e-09 | 7.7e-09 | 1.9e-09 | difference, A better |
|  | sensitivity, 20 fits | +0.1376 | [+0.1289, +0.1462] | [+0.1304, +0.1447] | 2.6e-18 |  |  |  |
| SHARE vs RGCN | 10 generator seeds | +0.0906 | [+0.0840, +0.0973] | [+0.0852, +0.0960] | 1.9e-10 | 1.2e-09 | 3.9e-10 | difference, A better |
|  | sensitivity, 20 fits | +0.0906 | [+0.0843, +0.0970] | [+0.0854, +0.0959] | 1.9e-17 |  |  |  |
| SHARE vs RGAT | 10 generator seeds | +0.0058 | [+0.0017, +0.0098] | [+0.0025, +0.0090] | 0.0103 | 0.0103 | 0.0103 | difference, A better; equivalent |
|  | sensitivity, 20 fits | +0.0058 | [+0.0019, +0.0096] | [+0.0026, +0.0089] | 0.0051 |  |  |  |
| SHARE vs LightGBM snapshot + mean aggregates | 10 generator seeds | +0.0569 | [+0.0490, +0.0649] | [+0.0505, +0.0634] | 5.9e-08 | 1.8e-07 | 1.2e-07 | difference, A better |
|  | sensitivity, 20 fits | +0.0569 | [+0.0513, +0.0626] | [+0.0523, +0.0616] | 1.2e-14 |  |  |  |
| SHARE vs LightGBM snapshot + rich aggregates | 10 generator seeds | +0.0507 | [+0.0435, +0.0579] | [+0.0449, +0.0566] | 6.5e-08 | 1.8e-07 | 1.3e-07 | difference, A better |
|  | sensitivity, 20 fits | +0.0507 | [+0.0455, +0.0560] | [+0.0464, +0.0551] | 2.7e-14 |  |  |  |

### T3p: thin and plain, R = 60, per-relation means of all rows (the R0 rule) (δ = 0.0261)

| A vs B | Unit | Mean | 95% interval | 90% interval | p | p (Holm, in cell) | p (Holm, across cells) | Label |
|---|---|---|---|---|---|---|---|---|
| SHARE vs SHARE, cohort shuffle | 10 generator seeds | +0.1695 | [+0.1647, +0.1742] | [+0.1656, +0.1733] | 3.6e-14 | 2.2e-13 | 7.3e-14 | difference, A better |
|  | sensitivity, 20 fits | +0.1695 | [+0.1648, +0.1741] | [+0.1656, +0.1733] | 4.2e-25 |  |  |  |
| SHARE vs SHARE, no edges | 10 generator seeds | +0.1847 | [+0.1760, +0.1935] | [+0.1776, +0.1918] | 3.9e-12 | 1.9e-11 | 7.7e-12 | difference, A better |
|  | sensitivity, 20 fits | +0.1847 | [+0.1790, +0.1904] | [+0.1800, +0.1894] | 4.3e-24 |  |  |  |
| SHARE vs RGCN | 10 generator seeds | -0.0655 | [-0.0715, -0.0595] | [-0.0703, -0.0606] | 1.4e-09 | 5.5e-09 | 1.4e-09 | difference, B better |
|  | sensitivity, 20 fits | -0.0655 | [-0.0696, -0.0614] | [-0.0689, -0.0621] | 2.6e-18 |  |  |  |
| SHARE vs RGAT | 10 generator seeds | +0.0056 | [+0.0029, +0.0082] | [+0.0034, +0.0077] | 0.0011 | 0.0011 | 0.0021 | difference, A better; equivalent |
|  | sensitivity, 20 fits | +0.0056 | [+0.0031, +0.0081] | [+0.0035, +0.0076] | 0.0002 |  |  |  |
| SHARE vs LightGBM snapshot + mean aggregates | 10 generator seeds | +0.0335 | [+0.0283, +0.0387] | [+0.0292, +0.0377] | 1.5e-07 | 3.2e-07 | 1.5e-07 | difference, A better |
|  | sensitivity, 20 fits | +0.0335 | [+0.0299, +0.0370] | [+0.0305, +0.0364] | 4.8e-14 |  |  |  |
| SHARE vs LightGBM snapshot + rich aggregates | 10 generator seeds | +0.0285 | [+0.0243, +0.0328] | [+0.0251, +0.0320] | 1.1e-07 | 3.2e-07 | 1.3e-07 | difference, A better |
|  | sensitivity, 20 fits | +0.0285 | [+0.0254, +0.0316] | [+0.0260, +0.0311] | 6.2e-14 |  |  |  |

## Relation-aware vs relation-blind (Holm over the 6 of a cell)

### T3: thin and noisy, R = 60, top 2 rows by relevance (the C1 rule) (δ = 0.0269)

| A vs B | Unit | Mean | 95% interval | 90% interval | p | p (Holm, in cell) | p (Holm, across cells) | Label |
|---|---|---|---|---|---|---|---|---|
| SHARE vs GAT | 10 generator seeds | +0.1345 | [+0.1201, +0.1489] | [+0.1228, +0.1462] | 5.6e-09 | 2.5e-08 | 5.6e-09 | difference, A better |
|  | sensitivity, 20 fits | +0.1345 | [+0.1250, +0.1440] | [+0.1267, +0.1424] | 2.3e-17 |  |  |  |
| SHARE vs GraphSAGE | 10 generator seeds | +0.1372 | [+0.1241, +0.1503] | [+0.1265, +0.1478] | 2.1e-09 | 1.2e-08 | 2.1e-09 | difference, A better |
|  | sensitivity, 20 fits | +0.1372 | [+0.1285, +0.1459] | [+0.1300, +0.1444] | 3.1e-18 |  |  |  |
| RGCN vs GAT | 10 generator seeds | +0.0439 | [+0.0286, +0.0592] | [+0.0315, +0.0563] | 0.0001 | 0.0001 | 0.0001 | difference, A better |
|  | sensitivity, 20 fits | +0.0439 | [+0.0337, +0.0541] | [+0.0354, +0.0523] | 2.8e-08 |  |  |  |
| RGCN vs GraphSAGE | 10 generator seeds | +0.0466 | [+0.0326, +0.0605] | [+0.0353, +0.0579] | 3.5e-05 | 7.0e-05 | 3.5e-05 | difference, A better |
|  | sensitivity, 20 fits | +0.0466 | [+0.0372, +0.0559] | [+0.0388, +0.0543] | 2.7e-09 |  |  |  |
| RGAT vs GAT | 10 generator seeds | +0.1288 | [+0.1137, +0.1438] | [+0.1166, +0.1409] | 1.2e-08 | 3.6e-08 | 1.2e-08 | difference, A better |
|  | sensitivity, 20 fits | +0.1288 | [+0.1187, +0.1388] | [+0.1204, +0.1371] | 1.5e-16 |  |  |  |
| RGAT vs GraphSAGE | 10 generator seeds | +0.1314 | [+0.1176, +0.1453] | [+0.1202, +0.1427] | 4.9e-09 | 2.5e-08 | 4.9e-09 | difference, A better |
|  | sensitivity, 20 fits | +0.1314 | [+0.1220, +0.1408] | [+0.1237, +0.1392] | 2.8e-17 |  |  |  |

### T3p: thin and plain, R = 60, per-relation means of all rows (the R0 rule) (δ = 0.0261)

| A vs B | Unit | Mean | 95% interval | 90% interval | p | p (Holm, in cell) | p (Holm, across cells) | Label |
|---|---|---|---|---|---|---|---|---|
| SHARE vs GAT | 10 generator seeds | +0.1810 | [+0.1725, +0.1895] | [+0.1741, +0.1879] | 3.7e-12 | 2.2e-11 | 7.3e-12 | difference, A better |
|  | sensitivity, 20 fits | +0.1810 | [+0.1754, +0.1866] | [+0.1764, +0.1856] | 3.9e-24 |  |  |  |
| SHARE vs GraphSAGE | 10 generator seeds | +0.1812 | [+0.1724, +0.1901] | [+0.1740, +0.1884] | 5.1e-12 | 2.3e-11 | 1.0e-11 | difference, A better |
|  | sensitivity, 20 fits | +0.1812 | [+0.1754, +0.1871] | [+0.1764, +0.1861] | 9.4e-24 |  |  |  |
| RGCN vs GAT | 10 generator seeds | +0.2465 | [+0.2346, +0.2584] | [+0.2368, +0.2562] | 4.7e-12 | 2.3e-11 | 9.3e-12 | difference, A better |
|  | sensitivity, 20 fits | +0.2465 | [+0.2388, +0.2542] | [+0.2401, +0.2529] | 5.3e-24 |  |  |  |
| RGCN vs GraphSAGE | 10 generator seeds | +0.2467 | [+0.2347, +0.2587] | [+0.2370, +0.2564] | 4.9e-12 | 2.3e-11 | 9.9e-12 | difference, A better |
|  | sensitivity, 20 fits | +0.2467 | [+0.2389, +0.2545] | [+0.2402, +0.2532] | 6.4e-24 |  |  |  |
| RGAT vs GAT | 10 generator seeds | +0.1754 | [+0.1651, +0.1858] | [+0.1670, +0.1838] | 2.8e-11 | 5.6e-11 | 5.6e-11 | difference, A better |
|  | sensitivity, 20 fits | +0.1754 | [+0.1687, +0.1822] | [+0.1699, +0.1810] | 2.6e-22 |  |  |  |
| RGAT vs GraphSAGE | 10 generator seeds | +0.1756 | [+0.1650, +0.1863] | [+0.1670, +0.1842] | 3.4e-11 | 5.6e-11 | 6.9e-11 | difference, A better |
|  | sensitivity, 20 fits | +0.1756 | [+0.1688, +0.1825] | [+0.1700, +0.1813] | 3.4e-22 |  |  |  |

## Exploratory (unadjusted, no labels, never promoted)

### GAT and GraphSAGE against every arm

#### T3: thin and noisy, R = 60, top 2 rows by relevance (the C1 rule)

| A vs B | Unit | Mean | 95% interval | 90% interval | p |
|---|---|---|---|---|---|
| GAT vs SHARE | 10 generator seeds | -0.1345 | [-0.1489, -0.1201] | [-0.1462, -0.1228] | 5.6e-09 |
|  | sensitivity, 20 fits | -0.1345 | [-0.1440, -0.1250] | [-0.1424, -0.1267] | 2.3e-17 |
| GAT vs SHARE, cohort shuffle | 10 generator seeds | -0.0014 | [-0.0067, +0.0039] | [-0.0057, +0.0029] | 0.5673 |
|  | sensitivity, 20 fits | -0.0014 | [-0.0052, +0.0024] | [-0.0045, +0.0017] | 0.4491 |
| GAT vs SHARE, no edges | 10 generator seeds | +0.0031 | [+0.0004, +0.0057] | [+0.0009, +0.0052] | 0.0292 |
|  | sensitivity, 20 fits | +0.0031 | [+0.0013, +0.0048] | [+0.0016, +0.0045] | 0.0015 |
| GAT vs RGCN | 10 generator seeds | -0.0439 | [-0.0592, -0.0286] | [-0.0563, -0.0315] | 0.0001 |
|  | sensitivity, 20 fits | -0.0439 | [-0.0541, -0.0337] | [-0.0523, -0.0354] | 2.8e-08 |
| GAT vs RGAT | 10 generator seeds | -0.1288 | [-0.1438, -0.1137] | [-0.1409, -0.1166] | 1.2e-08 |
|  | sensitivity, 20 fits | -0.1288 | [-0.1388, -0.1187] | [-0.1371, -0.1204] | 1.5e-16 |
| GAT vs GraphSAGE | 10 generator seeds | +0.0027 | [+0.0001, +0.0053] | [+0.0006, +0.0048] | 0.0439 |
|  | sensitivity, 20 fits | +0.0027 | [+0.0010, +0.0044] | [+0.0013, +0.0041] | 0.0035 |
| GAT vs LightGBM snapshot | 10 generator seeds | +0.0028 | [+0.0001, +0.0054] | [+0.0006, +0.0049] | 0.0419 |
|  | sensitivity, 20 fits | +0.0028 | [+0.0011, +0.0045] | [+0.0014, +0.0042] | 0.0031 |
| GAT vs LightGBM snapshot + mean aggregates | 10 generator seeds | -0.0776 | [-0.0877, -0.0674] | [-0.0858, -0.0693] | 3.3e-08 |
|  | sensitivity, 20 fits | -0.0776 | [-0.0841, -0.0711] | [-0.0830, -0.0722] | 5.5e-16 |
| GAT vs LightGBM snapshot + rich aggregates | 10 generator seeds | -0.0838 | [-0.0937, -0.0739] | [-0.0918, -0.0757] | 1.3e-08 |
|  | sensitivity, 20 fits | -0.0838 | [-0.0902, -0.0774] | [-0.0891, -0.0785] | 9.4e-17 |
| GraphSAGE vs SHARE | 10 generator seeds | -0.1372 | [-0.1503, -0.1241] | [-0.1478, -0.1265] | 2.1e-09 |
|  | sensitivity, 20 fits | -0.1372 | [-0.1459, -0.1285] | [-0.1444, -0.1300] | 3.1e-18 |
| GraphSAGE vs SHARE, cohort shuffle | 10 generator seeds | -0.0041 | [-0.0090, +0.0009] | [-0.0081, -0.0001] | 0.0949 |
|  | sensitivity, 20 fits | -0.0041 | [-0.0076, -0.0006] | [-0.0070, -0.0012] | 0.0252 |
| GraphSAGE vs SHARE, no edges | 10 generator seeds | +0.0004 | [+0.0001, +0.0006] | [+0.0002, +0.0006] | 0.0062 |
|  | sensitivity, 20 fits | +0.0004 | [+0.0001, +0.0006] | [+0.0002, +0.0006] | 0.0043 |
| GraphSAGE vs RGCN | 10 generator seeds | -0.0466 | [-0.0605, -0.0326] | [-0.0579, -0.0353] | 3.5e-05 |
|  | sensitivity, 20 fits | -0.0466 | [-0.0559, -0.0372] | [-0.0543, -0.0388] | 2.7e-09 |
| GraphSAGE vs RGAT | 10 generator seeds | -0.1314 | [-0.1453, -0.1176] | [-0.1427, -0.1202] | 4.9e-09 |
|  | sensitivity, 20 fits | -0.1314 | [-0.1408, -0.1220] | [-0.1392, -0.1237] | 2.8e-17 |
| GraphSAGE vs LightGBM snapshot | 10 generator seeds | +0.0001 | [-0.0002, +0.0004] | [-0.0002, +0.0004] | 0.5254 |
|  | sensitivity, 20 fits | +0.0001 | [-0.0002, +0.0004] | [-0.0001, +0.0003] | 0.4127 |
| GraphSAGE vs LightGBM snapshot + mean aggregates | 10 generator seeds | -0.0803 | [-0.0900, -0.0705] | [-0.0881, -0.0724] | 1.7e-08 |
|  | sensitivity, 20 fits | -0.0803 | [-0.0865, -0.0740] | [-0.0854, -0.0751] | 1.3e-16 |
| GraphSAGE vs LightGBM snapshot + rich aggregates | 10 generator seeds | -0.0865 | [-0.0958, -0.0771] | [-0.0940, -0.0789] | 6.0e-09 |
|  | sensitivity, 20 fits | -0.0865 | [-0.0925, -0.0804] | [-0.0915, -0.0815] | 1.9e-17 |

#### T3p: thin and plain, R = 60, per-relation means of all rows (the R0 rule)

| A vs B | Unit | Mean | 95% interval | 90% interval | p |
|---|---|---|---|---|---|
| GAT vs SHARE | 10 generator seeds | -0.1810 | [-0.1895, -0.1725] | [-0.1879, -0.1741] | 3.7e-12 |
|  | sensitivity, 20 fits | -0.1810 | [-0.1866, -0.1754] | [-0.1856, -0.1764] | 3.9e-24 |
| GAT vs SHARE, cohort shuffle | 10 generator seeds | -0.0116 | [-0.0177, -0.0054] | [-0.0165, -0.0066] | 0.0021 |
|  | sensitivity, 20 fits | -0.0116 | [-0.0169, -0.0062] | [-0.0160, -0.0072] | 0.0002 |
| GAT vs SHARE, no edges | 10 generator seeds | +0.0037 | [+0.0011, +0.0063] | [+0.0016, +0.0058] | 0.0104 |
|  | sensitivity, 20 fits | +0.0037 | [+0.0020, +0.0054] | [+0.0023, +0.0051] | 0.0002 |
| GAT vs RGCN | 10 generator seeds | -0.2465 | [-0.2584, -0.2346] | [-0.2562, -0.2368] | 4.7e-12 |
|  | sensitivity, 20 fits | -0.2465 | [-0.2542, -0.2388] | [-0.2529, -0.2401] | 5.3e-24 |
| GAT vs RGAT | 10 generator seeds | -0.1754 | [-0.1858, -0.1651] | [-0.1838, -0.1670] | 2.8e-11 |
|  | sensitivity, 20 fits | -0.1754 | [-0.1822, -0.1687] | [-0.1810, -0.1699] | 2.6e-22 |
| GAT vs GraphSAGE | 10 generator seeds | +0.0002 | [-0.0013, +0.0017] | [-0.0010, +0.0014] | 0.7614 |
|  | sensitivity, 20 fits | +0.0002 | [-0.0009, +0.0013] | [-0.0007, +0.0011] | 0.7004 |
| GAT vs LightGBM snapshot | 10 generator seeds | +0.0037 | [+0.0011, +0.0062] | [+0.0016, +0.0058] | 0.0106 |
|  | sensitivity, 20 fits | +0.0037 | [+0.0020, +0.0053] | [+0.0023, +0.0051] | 0.0002 |
| GAT vs LightGBM snapshot + mean aggregates | 10 generator seeds | -0.1476 | [-0.1539, -0.1412] | [-0.1527, -0.1424] | 1.6e-12 |
|  | sensitivity, 20 fits | -0.1476 | [-0.1517, -0.1435] | [-0.1509, -0.1442] | 5.2e-25 |
| GAT vs LightGBM snapshot + rich aggregates | 10 generator seeds | -0.1525 | [-0.1597, -0.1453] | [-0.1583, -0.1467] | 3.7e-12 |
|  | sensitivity, 20 fits | -0.1525 | [-0.1571, -0.1478] | [-0.1563, -0.1486] | 3.0e-24 |
| GraphSAGE vs SHARE | 10 generator seeds | -0.1812 | [-0.1901, -0.1724] | [-0.1884, -0.1740] | 5.1e-12 |
|  | sensitivity, 20 fits | -0.1812 | [-0.1871, -0.1754] | [-0.1861, -0.1764] | 9.4e-24 |
| GraphSAGE vs SHARE, cohort shuffle | 10 generator seeds | -0.0118 | [-0.0182, -0.0053] | [-0.0170, -0.0065] | 0.0026 |
|  | sensitivity, 20 fits | -0.0118 | [-0.0174, -0.0062] | [-0.0164, -0.0071] | 0.0003 |
| GraphSAGE vs SHARE, no edges | 10 generator seeds | +0.0035 | [+0.0016, +0.0054] | [+0.0019, +0.0051] | 0.0027 |
|  | sensitivity, 20 fits | +0.0035 | [+0.0022, +0.0048] | [+0.0024, +0.0046] | 2.2e-05 |
| GraphSAGE vs RGCN | 10 generator seeds | -0.2467 | [-0.2587, -0.2347] | [-0.2564, -0.2370] | 4.9e-12 |
|  | sensitivity, 20 fits | -0.2467 | [-0.2545, -0.2389] | [-0.2532, -0.2402] | 6.4e-24 |
| GraphSAGE vs RGAT | 10 generator seeds | -0.1756 | [-0.1863, -0.1650] | [-0.1842, -0.1670] | 3.4e-11 |
|  | sensitivity, 20 fits | -0.1756 | [-0.1825, -0.1688] | [-0.1813, -0.1700] | 3.4e-22 |
| GraphSAGE vs LightGBM snapshot | 10 generator seeds | +0.0035 | [+0.0016, +0.0054] | [+0.0019, +0.0050] | 0.0026 |
|  | sensitivity, 20 fits | +0.0035 | [+0.0022, +0.0048] | [+0.0024, +0.0045] | 2.2e-05 |
| GraphSAGE vs LightGBM snapshot + mean aggregates | 10 generator seeds | -0.1478 | [-0.1540, -0.1415] | [-0.1528, -0.1427] | 1.5e-12 |
|  | sensitivity, 20 fits | -0.1478 | [-0.1518, -0.1437] | [-0.1511, -0.1444] | 4.2e-25 |
| GraphSAGE vs LightGBM snapshot + rich aggregates | 10 generator seeds | -0.1527 | [-0.1598, -0.1456] | [-0.1584, -0.1469] | 3.4e-12 |
|  | sensitivity, 20 fits | -0.1527 | [-0.1573, -0.1481] | [-0.1565, -0.1489] | 2.4e-24 |

### Validation NMAE per cell and arm (mean, SD over generator seeds)

| Arm | T3 | T3p |
|---|---|---|
| SHARE | 0.7119 (0.0145) | 0.7135 (0.0092) |
| SHARE, cohort shuffle | 0.8329 (0.0256) | 0.8574 (0.0083) |
| SHARE, no edges | 0.8463 (0.0264) | 0.8948 (0.0110) |
| RGCN | 0.7815 (0.0142) | 0.6503 (0.0091) |
| RGAT | 0.7121 (0.0136) | 0.7196 (0.0098) |
| GAT | 0.8426 (0.0287) | 0.8901 (0.0112) |
| GraphSAGE | 0.8459 (0.0265) | 0.8913 (0.0102) |
| LightGBM snapshot | 0.8465 (0.0264) | 0.8949 (0.0110) |
| LightGBM snapshot + mean aggregates | 0.7456 (0.0210) | 0.7381 (0.0088) |
| LightGBM snapshot + rich aggregates | 0.7416 (0.0204) | 0.7343 (0.0082) |

### Gate G5 of SHARE against the number of relations (noisy rule)

Validation, generator seed 0, two model seeds each, so rough: T3 (R = 60) 0.598, T1 (R = 100) 0.482, T2 (R = 300) 0.227.

### Cost (means over all fits of an arm; memory is the largest peak)

| Arm | Seconds per fit | Epochs | Seconds per epoch | Peak GPU GB | Peak host GB | Parameters |
|---|---|---|---|---|---|---|
| SHARE | 27.8 | 22.9 | 1.19 | 0.89 | 1.87 | 94,369 |
| SHARE, cohort shuffle | 27.7 | 22.9 | 1.20 | 0.89 | 1.87 | 94,369 |
| SHARE, no edges | 2.4 | 10.1 | 0.20 | 0.04 | 1.75 | 94,369 |
| RGCN | 11.8 | 11.7 | 0.97 | 0.84 | 1.82 | 94,113 |
| RGAT | 27.2 | 21.8 | 1.23 | 0.89 | 1.88 | 124,833 |
| GAT | 15.1 | 18.6 | 0.80 | 0.40 | 1.87 | 18,241 |
| GraphSAGE | 11.9 | 15.4 | 0.75 | 0.35 | 1.81 | 17,985 |
| LightGBM snapshot | 0.8 | - | - | - | 0.33 | - |
| LightGBM snapshot + mean aggregates | 20.1 | - | - | - | 0.87 | - |
| LightGBM snapshot + rich aggregates | 53.8 | - | - | - | 1.46 | - |

### Mechanism figures (exploratory, descriptive)

- `synth2b_mechanism_attention.svg`: mean attention weight per directed edge type on the validation seeds, by cell, model and layer. Points: mean over the 20 fits; bars: smallest to largest fit. Each panel has its own vertical scale. A relation row has one neighbour, its node, so weights in the node to row direction are 1 by construction.
- `synth2b_mechanism_basis.svg`: SHARE's relation-to-basis coefficients per layer, one fit per cell (generator seed 0, model seed 0). The order and sign of the bases are arbitrary in every fit, so fits are not averaged and columns cannot be compared between panels.
