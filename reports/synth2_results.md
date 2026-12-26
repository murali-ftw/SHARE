# Synth2 study: results (test split)

**Run status: complete.** 600 of 600 records, no open failure.

Failed fits: none on file.

Code commit (pinned): `0c7dc8fe7d9f92d498b2ace88cad0de7979eac50`; HEAD of the fits: `73e521929c9d394d9605b058b84b94472019be9d`; addendum sha256: `d710a04e3fb68ad35b791b7d8ad10c3b2c637e7da52aff8c7e1b6c772509f33c`. Graph fits on cuda (NVIDIA GeForce RTX 4070 Ti, CUDA 13.2), torch_version `2.15.0+cu132`; LightGBM fits on the CPU, torch_version `2.15.0`. **GPU runs are not bit-reproducible:** a rerun gives slightly different numbers.

Analysis commit: `73e521929c9d394d9605b058b84b94472019be9d` (the records' code commit is `0c7dc8fe7d9f92d498b2ace88cad0de7979eac50`).

Design: 3 cells × 10 arms × 10 generator seeds × 2 model seeds = 600 fits. Three more cells were dropped before the gate and one at it (listed below).

Test NMAE, lower is better. Differences are signed so that positive means A is better. Unit: generator seed (10), after averaging the 2 model seeds; intervals mean ± t × SD / √10 with 9 df (t = 2.262 for 95%, 1.833 for 90%). The sensitivity rows use the 20 paired fits (19 df), which are not independent, and carry no label.

Labels: *difference* = p < 0.05 after Holm within the family of the cell, and the 95% interval excludes 0; *equivalent* = the 90% interval lies strictly inside ±δ of the cell (unadjusted). *No detectable difference* = neither: the data cannot separate the arms, which does not show that they perform the same. The column *Holm, across cells* adjusts the same comparison over the signal cells; no label uses it.

The cells were built to contain the mechanisms SHARE has, so a win shows what the encoder can represent; it is not evidence about real data. In C1 a tabular model with max or top-k features could approximate the rule; the rich-aggregate arm is included for that reason.

## Does SHARE have a use in these regimes?

Rule fixed in advance: in some cell SHARE beats RGCN with a Holm-adjusted p < 0.05 and a mean difference above δ.

- **C1 needle: uniform rows, top 2 rows by relevance:** SHARE beat the graph baselines RGCN, GAT, GraphSAGE (not RGAT) and LightGBM with rich aggregates in a regime built to contain the mechanism it uses. This shows capability, not general superiority.
  - SHARE vs LightGBM with rich aggregates: **SHARE beat rich aggregates**. Mean difference +0.0648, 95% interval [+0.0592, +0.0704], 90% interval [+0.0602, +0.0693], δ = 0.0238, p (Holm, in cell) 3.4e-09; label: difference, A better.

## Dropped cells

Dropped before the gate: C3 (design flaw), C4u, C4h (G1). No fit was run on them. Signal-only check on generator seed 0, validation day 800, with simulated noise. G1 = mean-prediction minus oracle NMAE (needs ≥ 0.20); G2 = loss from sampling at most 10 rows per relation (needs ≤ 0.02). C4u and C4h: after the one design revision; C3: before it.

| Cell | Reason | G1 | G2 |
|---|---|---|---|
| C3 | design flaw: RGCN can represent its rule | 0.114 | 0.029 |
| C4u | G1 | 0.185 | 0.000 |
| C4h | G1 | 0.180 | 0.015 |

C2 noisy neighbours: uniform rows, 55% junk: **dropped at the validation gate (G5 0.488)**. G5 = (no edges - SHARE real) / (no edges - row-oracle) needs ≥ 0.5. Validation NMAE, generator seed 0, mean of model seeds 0 and 1: no edges 0.9075, SHARE real 0.7764, row-oracle 0.6390. The cell was not re-tuned and its test split was not used.

## Test NMAE per cell and arm (mean, SD over generator seeds)

| Arm | R0 | C1 | N |
|---|---|---|---|
| SHARE | 0.7085 (0.0126) | 0.7050 (0.0127) | 0.7973 (0.0077) |
| SHARE, cohort shuffle | 0.8876 (0.0097) | 0.8519 (0.0121) | 0.7973 (0.0077) |
| SHARE, no edges | 0.9046 (0.0114) | 0.8581 (0.0144) | 0.7969 (0.0076) |
| RGCN | 0.6453 (0.0100) | 0.7924 (0.0103) | 0.7970 (0.0075) |
| RGAT | 0.7221 (0.0131) | 0.7052 (0.0121) | 0.7975 (0.0075) |
| GAT | 0.8986 (0.0135) | 0.8548 (0.0147) | 0.7969 (0.0077) |
| GraphSAGE | 0.8990 (0.0139) | 0.8571 (0.0143) | 0.7970 (0.0077) |
| LightGBM snapshot | 0.9047 (0.0114) | 0.8580 (0.0143) | 0.7969 (0.0078) |
| LightGBM snapshot + mean aggregates | 0.7312 (0.0106) | 0.7770 (0.0123) | 0.7972 (0.0077) |
| LightGBM snapshot + rich aggregates | 0.7324 (0.0117) | 0.7698 (0.0113) | 0.7975 (0.0078) |

## Primary comparisons (Holm over the 6 of a cell)

### R0 reference: heavy rows (50:1), per-relation means (δ = 0.0279)

| A vs B | Unit | Mean | 95% interval | 90% interval | p | p (Holm, in cell) | p (Holm, across cells) | Label |
|---|---|---|---|---|---|---|---|---|
| SHARE vs SHARE, cohort shuffle | 10 generator seeds | +0.1791 | [+0.1722, +0.1859] | [+0.1735, +0.1846] | 5.7e-13 | 2.8e-12 | 1.1e-12 | difference, A better |
|  | sensitivity, 20 fits | +0.1791 | [+0.1744, +0.1838] | [+0.1752, +0.1829] | 1.8e-25 |  |  |  |
| SHARE vs SHARE, no edges | 10 generator seeds | +0.1961 | [+0.1906, +0.2016] | [+0.1917, +0.2005] | 3.3e-14 | 2.0e-13 | 6.6e-14 | difference, A better |
|  | sensitivity, 20 fits | +0.1961 | [+0.1924, +0.1998] | [+0.1931, +0.1991] | 2.9e-28 |  |  |  |
| SHARE vs RGCN | 10 generator seeds | -0.0632 | [-0.0685, -0.0580] | [-0.0675, -0.0590] | 6.2e-10 | 2.5e-09 | 1.2e-09 | difference, B better |
|  | sensitivity, 20 fits | -0.0632 | [-0.0669, -0.0596] | [-0.0662, -0.0602] | 5.0e-19 |  |  |  |
| SHARE vs RGAT | 10 generator seeds | +0.0136 | [+0.0080, +0.0192] | [+0.0091, +0.0181] | 0.0004 | 0.0004 | 0.0007 | difference, A better; equivalent |
|  | sensitivity, 20 fits | +0.0136 | [+0.0096, +0.0176] | [+0.0103, +0.0169] | 8.4e-07 |  |  |  |
| SHARE vs LightGBM snapshot + mean aggregates | 10 generator seeds | +0.0227 | [+0.0164, +0.0289] | [+0.0176, +0.0278] | 1.8e-05 | 5.5e-05 | 1.8e-05 | difference, A better; equivalent |
|  | sensitivity, 20 fits | +0.0227 | [+0.0185, +0.0269] | [+0.0192, +0.0262] | 7.6e-10 |  |  |  |
| SHARE vs LightGBM snapshot + rich aggregates | 10 generator seeds | +0.0239 | [+0.0157, +0.0320] | [+0.0172, +0.0305] | 9.8e-05 | 0.0002 | 9.8e-05 | difference, A better |
|  | sensitivity, 20 fits | +0.0239 | [+0.0184, +0.0293] | [+0.0194, +0.0284] | 2.0e-08 |  |  |  |

### C1 needle: uniform rows, top 2 rows by relevance (δ = 0.0238)

| A vs B | Unit | Mean | 95% interval | 90% interval | p | p (Holm, in cell) | p (Holm, across cells) | Label |
|---|---|---|---|---|---|---|---|---|
| SHARE vs SHARE, cohort shuffle | 10 generator seeds | +0.1469 | [+0.1410, +0.1527] | [+0.1421, +0.1516] | 8.4e-13 | 5.0e-12 | 1.1e-12 | difference, A better |
|  | sensitivity, 20 fits | +0.1469 | [+0.1416, +0.1521] | [+0.1425, +0.1512] | 7.3e-23 |  |  |  |
| SHARE vs SHARE, no edges | 10 generator seeds | +0.1531 | [+0.1467, +0.1595] | [+0.1480, +0.1583] | 1.2e-12 | 5.9e-12 | 1.2e-12 | difference, A better |
|  | sensitivity, 20 fits | +0.1531 | [+0.1476, +0.1586] | [+0.1486, +0.1576] | 6.1e-23 |  |  |  |
| SHARE vs RGCN | 10 generator seeds | +0.0874 | [+0.0774, +0.0973] | [+0.0793, +0.0954] | 9.6e-09 | 1.9e-08 | 9.6e-09 | difference, A better |
|  | sensitivity, 20 fits | +0.0874 | [+0.0803, +0.0945] | [+0.0815, +0.0932] | 3.0e-16 |  |  |  |
| SHARE vs RGAT | 10 generator seeds | +0.0002 | [-0.0082, +0.0086] | [-0.0066, +0.0070] | 0.9581 | 0.9581 | 0.9581 | equivalent |
|  | sensitivity, 20 fits | +0.0002 | [-0.0060, +0.0064] | [-0.0050, +0.0054] | 0.9472 |  |  |  |
| SHARE vs LightGBM snapshot + mean aggregates | 10 generator seeds | +0.0719 | [+0.0657, +0.0782] | [+0.0669, +0.0770] | 8.4e-10 | 3.4e-09 | 1.7e-09 | difference, A better |
|  | sensitivity, 20 fits | +0.0719 | [+0.0667, +0.0772] | [+0.0676, +0.0763] | 4.1e-17 |  |  |  |
| SHARE vs LightGBM snapshot + rich aggregates | 10 generator seeds | +0.0648 | [+0.0592, +0.0704] | [+0.0602, +0.0693] | 8.4e-10 | 3.4e-09 | 1.7e-09 | difference, A better |
|  | sensitivity, 20 fits | +0.0648 | [+0.0596, +0.0700] | [+0.0605, +0.0691] | 2.2e-16 |  |  |  |

## Relation-aware vs relation-blind (Holm over the 6 of a cell)

### R0 reference: heavy rows (50:1), per-relation means (δ = 0.0279)

| A vs B | Unit | Mean | 95% interval | 90% interval | p | p (Holm, in cell) | p (Holm, across cells) | Label |
|---|---|---|---|---|---|---|---|---|
| SHARE vs GAT | 10 generator seeds | +0.1901 | [+0.1822, +0.1980] | [+0.1837, +0.1965] | 1.2e-12 | 2.5e-12 | 2.3e-12 | difference, A better |
|  | sensitivity, 20 fits | +0.1901 | [+0.1848, +0.1954] | [+0.1857, +0.1944] | 5.2e-25 |  |  |  |
| SHARE vs GraphSAGE | 10 generator seeds | +0.1905 | [+0.1833, +0.1977] | [+0.1846, +0.1963] | 5.2e-13 | 2.1e-12 | 1.0e-12 | difference, A better |
|  | sensitivity, 20 fits | +0.1905 | [+0.1856, +0.1953] | [+0.1865, +0.1945] | 1.0e-25 |  |  |  |
| RGCN vs GAT | 10 generator seeds | +0.2533 | [+0.2473, +0.2593] | [+0.2484, +0.2582] | 7.8e-15 | 3.9e-14 | 1.6e-14 | difference, A better |
|  | sensitivity, 20 fits | +0.2533 | [+0.2493, +0.2573] | [+0.2500, +0.2566] | 1.1e-29 |  |  |  |
| RGCN vs GraphSAGE | 10 generator seeds | +0.2537 | [+0.2480, +0.2594] | [+0.2491, +0.2583] | 4.7e-15 | 2.8e-14 | 9.4e-15 | difference, A better |
|  | sensitivity, 20 fits | +0.2537 | [+0.2499, +0.2575] | [+0.2506, +0.2569] | 4.3e-30 |  |  |  |
| RGAT vs GAT | 10 generator seeds | +0.1765 | [+0.1694, +0.1836] | [+0.1707, +0.1823] | 9.3e-13 | 2.5e-12 | 1.9e-12 | difference, A better |
|  | sensitivity, 20 fits | +0.1765 | [+0.1717, +0.1813] | [+0.1725, +0.1805] | 3.8e-25 |  |  |  |
| RGAT vs GraphSAGE | 10 generator seeds | +0.1769 | [+0.1698, +0.1840] | [+0.1712, +0.1826] | 8.5e-13 | 2.5e-12 | 1.7e-12 | difference, A better |
|  | sensitivity, 20 fits | +0.1769 | [+0.1722, +0.1816] | [+0.1730, +0.1808] | 2.6e-25 |  |  |  |

### C1 needle: uniform rows, top 2 rows by relevance (δ = 0.0238)

| A vs B | Unit | Mean | 95% interval | 90% interval | p | p (Holm, in cell) | p (Holm, across cells) | Label |
|---|---|---|---|---|---|---|---|---|
| SHARE vs GAT | 10 generator seeds | +0.1498 | [+0.1425, +0.1571] | [+0.1439, +0.1557] | 5.1e-12 | 2.5e-11 | 5.1e-12 | difference, A better |
|  | sensitivity, 20 fits | +0.1498 | [+0.1437, +0.1559] | [+0.1447, +0.1548] | 7.6e-22 |  |  |  |
| SHARE vs GraphSAGE | 10 generator seeds | +0.1521 | [+0.1458, +0.1583] | [+0.1470, +0.1571] | 1.1e-12 | 6.3e-12 | 1.1e-12 | difference, A better |
|  | sensitivity, 20 fits | +0.1521 | [+0.1466, +0.1575] | [+0.1475, +0.1566] | 7.2e-23 |  |  |  |
| RGCN vs GAT | 10 generator seeds | +0.0624 | [+0.0490, +0.0758] | [+0.0515, +0.0733] | 2.3e-06 | 2.3e-06 | 2.3e-06 | difference, A better |
|  | sensitivity, 20 fits | +0.0624 | [+0.0535, +0.0713] | [+0.0551, +0.0698] | 8.1e-12 |  |  |  |
| RGCN vs GraphSAGE | 10 generator seeds | +0.0647 | [+0.0525, +0.0769] | [+0.0548, +0.0746] | 7.6e-07 | 1.5e-06 | 7.6e-07 | difference, A better |
|  | sensitivity, 20 fits | +0.0647 | [+0.0566, +0.0727] | [+0.0580, +0.0713] | 7.2e-13 |  |  |  |
| RGAT vs GAT | 10 generator seeds | +0.1496 | [+0.1404, +0.1587] | [+0.1422, +0.1570] | 3.9e-11 | 1.5e-10 | 3.9e-11 | difference, A better |
|  | sensitivity, 20 fits | +0.1496 | [+0.1434, +0.1557] | [+0.1445, +0.1547] | 8.7e-22 |  |  |  |
| RGAT vs GraphSAGE | 10 generator seeds | +0.1519 | [+0.1425, +0.1612] | [+0.1443, +0.1594] | 4.0e-11 | 1.5e-10 | 4.0e-11 | difference, A better |
|  | sensitivity, 20 fits | +0.1519 | [+0.1455, +0.1582] | [+0.1466, +0.1571] | 1.2e-21 |  |  |  |

## Null cell: equivalence (per comparison, unadjusted)

*Equivalence not shown* does not say which arm is better or that they differ; read the interval.

### N null: heavy rows (50:1), no signal (δ = 0.0238): every arm against SHARE with no edges

| A vs B | Unit | Mean | 95% interval | 90% interval | p | Label |
|---|---|---|---|---|---|---|
| SHARE vs SHARE, no edges | 10 generator seeds | -0.0004 | [-0.0010, +0.0002] | [-0.0009, +0.0001] | 0.1427 | equivalent |
|  | sensitivity, 20 fits | -0.0004 | [-0.0009, +0.0001] | [-0.0008, -0.0000] | 0.0892 |  |
| SHARE, cohort shuffle vs SHARE, no edges | 10 generator seeds | -0.0004 | [-0.0013, +0.0005] | [-0.0011, +0.0003] | 0.3099 | equivalent |
|  | sensitivity, 20 fits | -0.0004 | [-0.0010, +0.0001] | [-0.0009, +0.0000] | 0.1380 |  |
| RGCN vs SHARE, no edges | 10 generator seeds | -0.0002 | [-0.0003, -0.0000] | [-0.0003, -0.0000] | 0.0478 | equivalent |
|  | sensitivity, 20 fits | -0.0002 | [-0.0003, +0.0000] | [-0.0003, -0.0000] | 0.0570 |  |
| RGAT vs SHARE, no edges | 10 generator seeds | -0.0006 | [-0.0013, +0.0001] | [-0.0012, +0.0000] | 0.1008 | equivalent |
|  | sensitivity, 20 fits | -0.0006 | [-0.0013, +0.0001] | [-0.0012, -0.0000] | 0.0890 |  |
| GAT vs SHARE, no edges | 10 generator seeds | -0.0001 | [-0.0002, +0.0001] | [-0.0002, +0.0001] | 0.3489 | equivalent |
|  | sensitivity, 20 fits | -0.0001 | [-0.0002, +0.0001] | [-0.0002, +0.0000] | 0.2800 |  |
| GraphSAGE vs SHARE, no edges | 10 generator seeds | -0.0001 | [-0.0003, +0.0001] | [-0.0003, +0.0001] | 0.2757 | equivalent |
|  | sensitivity, 20 fits | -0.0001 | [-0.0003, +0.0001] | [-0.0003, +0.0001] | 0.2738 |  |
| LightGBM snapshot vs SHARE, no edges | 10 generator seeds | -0.0000 | [-0.0002, +0.0001] | [-0.0002, +0.0001] | 0.5485 | equivalent |
|  | sensitivity, 20 fits | -0.0000 | [-0.0002, +0.0001] | [-0.0001, +0.0000] | 0.3806 |  |
| LightGBM snapshot + mean aggregates vs SHARE, no edges | 10 generator seeds | -0.0003 | [-0.0005, -0.0001] | [-0.0005, -0.0001] | 0.0067 | equivalent |
|  | sensitivity, 20 fits | -0.0003 | [-0.0005, -0.0001] | [-0.0004, -0.0002] | 0.0013 |  |
| LightGBM snapshot + rich aggregates vs SHARE, no edges | 10 generator seeds | -0.0006 | [-0.0013, +0.0001] | [-0.0011, -0.0000] | 0.0967 | equivalent |
|  | sensitivity, 20 fits | -0.0006 | [-0.0011, -0.0001] | [-0.0010, -0.0002] | 0.0290 |  |

## Exploratory (unadjusted, no labels, never promoted)

### GAT and GraphSAGE against every arm

#### R0 reference: heavy rows (50:1), per-relation means

| A vs B | Unit | Mean | 95% interval | 90% interval | p |
|---|---|---|---|---|---|
| GAT vs SHARE | 10 generator seeds | -0.1901 | [-0.1980, -0.1822] | [-0.1965, -0.1837] | 1.2e-12 |
|  | sensitivity, 20 fits | -0.1901 | [-0.1954, -0.1848] | [-0.1944, -0.1857] | 5.2e-25 |
| GAT vs SHARE, cohort shuffle | 10 generator seeds | -0.0110 | [-0.0182, -0.0038] | [-0.0168, -0.0052] | 0.0070 |
|  | sensitivity, 20 fits | -0.0110 | [-0.0159, -0.0061] | [-0.0151, -0.0069] | 0.0002 |
| GAT vs SHARE, no edges | 10 generator seeds | +0.0060 | [+0.0015, +0.0105] | [+0.0024, +0.0097] | 0.0144 |
|  | sensitivity, 20 fits | +0.0060 | [+0.0030, +0.0090] | [+0.0036, +0.0085] | 0.0004 |
| GAT vs RGCN | 10 generator seeds | -0.2533 | [-0.2593, -0.2473] | [-0.2582, -0.2484] | 7.8e-15 |
|  | sensitivity, 20 fits | -0.2533 | [-0.2573, -0.2493] | [-0.2566, -0.2500] | 1.1e-29 |
| GAT vs RGAT | 10 generator seeds | -0.1765 | [-0.1836, -0.1694] | [-0.1823, -0.1707] | 9.3e-13 |
|  | sensitivity, 20 fits | -0.1765 | [-0.1813, -0.1717] | [-0.1805, -0.1725] | 3.8e-25 |
| GAT vs GraphSAGE | 10 generator seeds | +0.0004 | [-0.0010, +0.0018] | [-0.0007, +0.0015] | 0.5272 |
|  | sensitivity, 20 fits | +0.0004 | [-0.0007, +0.0015] | [-0.0005, +0.0013] | 0.4468 |
| GAT vs LightGBM snapshot | 10 generator seeds | +0.0061 | [+0.0015, +0.0106] | [+0.0024, +0.0097] | 0.0146 |
|  | sensitivity, 20 fits | +0.0061 | [+0.0031, +0.0091] | [+0.0036, +0.0085] | 0.0005 |
| GAT vs LightGBM snapshot + mean aggregates | 10 generator seeds | -0.1674 | [-0.1748, -0.1600] | [-0.1734, -0.1614] | 2.1e-12 |
|  | sensitivity, 20 fits | -0.1674 | [-0.1722, -0.1626] | [-0.1714, -0.1634] | 1.0e-24 |
| GAT vs LightGBM snapshot + rich aggregates | 10 generator seeds | -0.1662 | [-0.1750, -0.1574] | [-0.1734, -0.1591] | 1.0e-11 |
|  | sensitivity, 20 fits | -0.1662 | [-0.1721, -0.1604] | [-0.1710, -0.1614] | 4.4e-23 |
| GraphSAGE vs SHARE | 10 generator seeds | -0.1905 | [-0.1977, -0.1833] | [-0.1963, -0.1846] | 5.2e-13 |
|  | sensitivity, 20 fits | -0.1905 | [-0.1953, -0.1856] | [-0.1945, -0.1865] | 1.0e-25 |
| GraphSAGE vs SHARE, cohort shuffle | 10 generator seeds | -0.0114 | [-0.0183, -0.0046] | [-0.0170, -0.0059] | 0.0044 |
|  | sensitivity, 20 fits | -0.0114 | [-0.0161, -0.0067] | [-0.0153, -0.0075] | 6.8e-05 |
| GraphSAGE vs SHARE, no edges | 10 generator seeds | +0.0056 | [+0.0017, +0.0096] | [+0.0024, +0.0088] | 0.0108 |
|  | sensitivity, 20 fits | +0.0056 | [+0.0030, +0.0082] | [+0.0035, +0.0078] | 0.0002 |
| GraphSAGE vs RGCN | 10 generator seeds | -0.2537 | [-0.2594, -0.2480] | [-0.2583, -0.2491] | 4.7e-15 |
|  | sensitivity, 20 fits | -0.2537 | [-0.2575, -0.2499] | [-0.2569, -0.2506] | 4.3e-30 |
| GraphSAGE vs RGAT | 10 generator seeds | -0.1769 | [-0.1840, -0.1698] | [-0.1826, -0.1712] | 8.5e-13 |
|  | sensitivity, 20 fits | -0.1769 | [-0.1816, -0.1722] | [-0.1808, -0.1730] | 2.6e-25 |
| GraphSAGE vs LightGBM snapshot | 10 generator seeds | +0.0056 | [+0.0016, +0.0096] | [+0.0024, +0.0089] | 0.0110 |
|  | sensitivity, 20 fits | +0.0056 | [+0.0030, +0.0083] | [+0.0035, +0.0078] | 0.0002 |
| GraphSAGE vs LightGBM snapshot + mean aggregates | 10 generator seeds | -0.1678 | [-0.1753, -0.1604] | [-0.1739, -0.1618] | 2.2e-12 |
|  | sensitivity, 20 fits | -0.1678 | [-0.1726, -0.1630] | [-0.1718, -0.1638] | 1.0e-24 |
| GraphSAGE vs LightGBM snapshot + rich aggregates | 10 generator seeds | -0.1666 | [-0.1757, -0.1576] | [-0.1740, -0.1593] | 1.3e-11 |
|  | sensitivity, 20 fits | -0.1666 | [-0.1726, -0.1607] | [-0.1716, -0.1617] | 6.4e-23 |

#### C1 needle: uniform rows, top 2 rows by relevance

| A vs B | Unit | Mean | 95% interval | 90% interval | p |
|---|---|---|---|---|---|
| GAT vs SHARE | 10 generator seeds | -0.1498 | [-0.1571, -0.1425] | [-0.1557, -0.1439] | 5.1e-12 |
|  | sensitivity, 20 fits | -0.1498 | [-0.1559, -0.1437] | [-0.1548, -0.1447] | 7.6e-22 |
| GAT vs SHARE, cohort shuffle | 10 generator seeds | -0.0029 | [-0.0072, +0.0014] | [-0.0064, +0.0006] | 0.1597 |
|  | sensitivity, 20 fits | -0.0029 | [-0.0068, +0.0009] | [-0.0061, +0.0003] | 0.1292 |
| GAT vs SHARE, no edges | 10 generator seeds | +0.0033 | [+0.0005, +0.0062] | [+0.0010, +0.0056] | 0.0263 |
|  | sensitivity, 20 fits | +0.0033 | [+0.0010, +0.0056] | [+0.0014, +0.0052] | 0.0074 |
| GAT vs RGCN | 10 generator seeds | -0.0624 | [-0.0758, -0.0490] | [-0.0733, -0.0515] | 2.3e-06 |
|  | sensitivity, 20 fits | -0.0624 | [-0.0713, -0.0535] | [-0.0698, -0.0551] | 8.1e-12 |
| GAT vs RGAT | 10 generator seeds | -0.1496 | [-0.1587, -0.1404] | [-0.1570, -0.1422] | 3.9e-11 |
|  | sensitivity, 20 fits | -0.1496 | [-0.1557, -0.1434] | [-0.1547, -0.1445] | 8.7e-22 |
| GAT vs GraphSAGE | 10 generator seeds | +0.0023 | [+0.0002, +0.0044] | [+0.0006, +0.0040] | 0.0378 |
|  | sensitivity, 20 fits | +0.0023 | [+0.0005, +0.0041] | [+0.0008, +0.0038] | 0.0147 |
| GAT vs LightGBM snapshot | 10 generator seeds | +0.0032 | [+0.0004, +0.0060] | [+0.0009, +0.0055] | 0.0308 |
|  | sensitivity, 20 fits | +0.0032 | [+0.0009, +0.0055] | [+0.0013, +0.0051] | 0.0095 |
| GAT vs LightGBM snapshot + mean aggregates | 10 generator seeds | -0.0778 | [-0.0865, -0.0692] | [-0.0848, -0.0709] | 7.5e-09 |
|  | sensitivity, 20 fits | -0.0778 | [-0.0836, -0.0721] | [-0.0826, -0.0731] | 5.5e-17 |
| GAT vs LightGBM snapshot + rich aggregates | 10 generator seeds | -0.0850 | [-0.0928, -0.0772] | [-0.0913, -0.0787] | 1.4e-09 |
|  | sensitivity, 20 fits | -0.0850 | [-0.0902, -0.0798] | [-0.0893, -0.0807] | 1.7e-18 |
| GraphSAGE vs SHARE | 10 generator seeds | -0.1521 | [-0.1583, -0.1458] | [-0.1571, -0.1470] | 1.1e-12 |
|  | sensitivity, 20 fits | -0.1521 | [-0.1575, -0.1466] | [-0.1566, -0.1475] | 7.2e-23 |
| GraphSAGE vs SHARE, cohort shuffle | 10 generator seeds | -0.0052 | [-0.0084, -0.0020] | [-0.0078, -0.0026] | 0.0052 |
|  | sensitivity, 20 fits | -0.0052 | [-0.0085, -0.0020] | [-0.0079, -0.0025] | 0.0033 |
| GraphSAGE vs SHARE, no edges | 10 generator seeds | +0.0010 | [+0.0002, +0.0019] | [+0.0003, +0.0017] | 0.0231 |
|  | sensitivity, 20 fits | +0.0010 | [+0.0004, +0.0017] | [+0.0005, +0.0016] | 0.0037 |
| GraphSAGE vs RGCN | 10 generator seeds | -0.0647 | [-0.0769, -0.0525] | [-0.0746, -0.0548] | 7.6e-07 |
|  | sensitivity, 20 fits | -0.0647 | [-0.0727, -0.0566] | [-0.0713, -0.0580] | 7.2e-13 |
| GraphSAGE vs RGAT | 10 generator seeds | -0.1519 | [-0.1612, -0.1425] | [-0.1594, -0.1443] | 4.0e-11 |
|  | sensitivity, 20 fits | -0.1519 | [-0.1582, -0.1455] | [-0.1571, -0.1466] | 1.2e-21 |
| GraphSAGE vs LightGBM snapshot | 10 generator seeds | +0.0009 | [+0.0000, +0.0018] | [+0.0002, +0.0016] | 0.0463 |
|  | sensitivity, 20 fits | +0.0009 | [+0.0002, +0.0016] | [+0.0003, +0.0015] | 0.0111 |
| GraphSAGE vs LightGBM snapshot + mean aggregates | 10 generator seeds | -0.0801 | [-0.0872, -0.0730] | [-0.0859, -0.0744] | 1.1e-09 |
|  | sensitivity, 20 fits | -0.0801 | [-0.0847, -0.0755] | [-0.0839, -0.0763] | 4.8e-19 |
| GraphSAGE vs LightGBM snapshot + rich aggregates | 10 generator seeds | -0.0873 | [-0.0936, -0.0810] | [-0.0924, -0.0822] | 1.7e-10 |
|  | sensitivity, 20 fits | -0.0873 | [-0.0914, -0.0832] | [-0.0907, -0.0839] | 1.0e-20 |

#### N null: heavy rows (50:1), no signal

| A vs B | Unit | Mean | 95% interval | 90% interval | p |
|---|---|---|---|---|---|
| GAT vs SHARE | 10 generator seeds | +0.0004 | [-0.0003, +0.0010] | [-0.0002, +0.0009] | 0.2377 |
|  | sensitivity, 20 fits | +0.0004 | [-0.0002, +0.0009] | [-0.0001, +0.0008] | 0.1590 |
| GAT vs SHARE, cohort shuffle | 10 generator seeds | +0.0004 | [-0.0006, +0.0013] | [-0.0004, +0.0011] | 0.4255 |
|  | sensitivity, 20 fits | +0.0004 | [-0.0003, +0.0010] | [-0.0002, +0.0009] | 0.2422 |
| GAT vs SHARE, no edges | 10 generator seeds | -0.0001 | [-0.0002, +0.0001] | [-0.0002, +0.0001] | 0.3489 |
|  | sensitivity, 20 fits | -0.0001 | [-0.0002, +0.0001] | [-0.0002, +0.0000] | 0.2800 |
| GAT vs RGCN | 10 generator seeds | +0.0001 | [-0.0001, +0.0003] | [-0.0001, +0.0003] | 0.4150 |
|  | sensitivity, 20 fits | +0.0001 | [-0.0001, +0.0003] | [-0.0001, +0.0002] | 0.3347 |
| GAT vs RGAT | 10 generator seeds | +0.0005 | [-0.0003, +0.0013] | [-0.0001, +0.0012] | 0.1618 |
|  | sensitivity, 20 fits | +0.0005 | [-0.0002, +0.0013] | [-0.0001, +0.0011] | 0.1444 |
| GAT vs GraphSAGE | 10 generator seeds | +0.0001 | [-0.0001, +0.0002] | [-0.0001, +0.0002] | 0.4089 |
|  | sensitivity, 20 fits | +0.0001 | [-0.0002, +0.0003] | [-0.0001, +0.0002] | 0.6252 |
| GAT vs LightGBM snapshot | 10 generator seeds | -0.0000 | [-0.0002, +0.0001] | [-0.0001, +0.0001] | 0.8396 |
|  | sensitivity, 20 fits | -0.0000 | [-0.0001, +0.0001] | [-0.0001, +0.0001] | 0.8232 |
| GAT vs LightGBM snapshot + mean aggregates | 10 generator seeds | +0.0002 | [-0.0000, +0.0005] | [+0.0000, +0.0004] | 0.0776 |
|  | sensitivity, 20 fits | +0.0002 | [+0.0000, +0.0004] | [+0.0001, +0.0004] | 0.0203 |
| GAT vs LightGBM snapshot + rich aggregates | 10 generator seeds | +0.0005 | [-0.0003, +0.0013] | [-0.0001, +0.0011] | 0.1697 |
|  | sensitivity, 20 fits | +0.0005 | [-0.0000, +0.0010] | [+0.0001, +0.0010] | 0.0651 |
| GraphSAGE vs SHARE | 10 generator seeds | +0.0003 | [-0.0004, +0.0010] | [-0.0003, +0.0009] | 0.3486 |
|  | sensitivity, 20 fits | +0.0003 | [-0.0002, +0.0008] | [-0.0001, +0.0007] | 0.2603 |
| GraphSAGE vs SHARE, cohort shuffle | 10 generator seeds | +0.0003 | [-0.0007, +0.0013] | [-0.0005, +0.0011] | 0.5055 |
|  | sensitivity, 20 fits | +0.0003 | [-0.0004, +0.0010] | [-0.0002, +0.0008] | 0.3500 |
| GraphSAGE vs SHARE, no edges | 10 generator seeds | -0.0001 | [-0.0003, +0.0001] | [-0.0003, +0.0001] | 0.2757 |
|  | sensitivity, 20 fits | -0.0001 | [-0.0003, +0.0001] | [-0.0003, +0.0001] | 0.2738 |
| GraphSAGE vs RGCN | 10 generator seeds | +0.0000 | [-0.0003, +0.0003] | [-0.0002, +0.0003] | 0.7832 |
|  | sensitivity, 20 fits | +0.0000 | [-0.0002, +0.0003] | [-0.0002, +0.0002] | 0.7644 |
| GraphSAGE vs RGAT | 10 generator seeds | +0.0005 | [-0.0003, +0.0013] | [-0.0002, +0.0012] | 0.2222 |
|  | sensitivity, 20 fits | +0.0005 | [-0.0003, +0.0012] | [-0.0001, +0.0011] | 0.2005 |
| GraphSAGE vs LightGBM snapshot | 10 generator seeds | -0.0001 | [-0.0003, +0.0002] | [-0.0003, +0.0002] | 0.5957 |
|  | sensitivity, 20 fits | -0.0001 | [-0.0003, +0.0002] | [-0.0003, +0.0001] | 0.5685 |
| GraphSAGE vs LightGBM snapshot + mean aggregates | 10 generator seeds | +0.0002 | [-0.0002, +0.0006] | [-0.0001, +0.0005] | 0.2956 |
|  | sensitivity, 20 fits | +0.0002 | [-0.0001, +0.0005] | [-0.0001, +0.0004] | 0.2480 |
| GraphSAGE vs LightGBM snapshot + rich aggregates | 10 generator seeds | +0.0005 | [-0.0004, +0.0013] | [-0.0002, +0.0011] | 0.2436 |
|  | sensitivity, 20 fits | +0.0005 | [-0.0001, +0.0010] | [-0.0000, +0.0009] | 0.1210 |

### Validation NMAE per cell and arm (mean, SD over generator seeds)

| Arm | R0 | C1 | N |
|---|---|---|---|
| SHARE | 0.7009 (0.0121) | 0.6931 (0.0165) | 0.7952 (0.0140) |
| SHARE, cohort shuffle | 0.8561 (0.0182) | 0.8264 (0.0157) | 0.7951 (0.0138) |
| SHARE, no edges | 0.8966 (0.0127) | 0.8491 (0.0196) | 0.7953 (0.0139) |
| RGCN | 0.6455 (0.0106) | 0.7607 (0.0140) | 0.7955 (0.0138) |
| RGAT | 0.7097 (0.0129) | 0.6912 (0.0140) | 0.7952 (0.0140) |
| GAT | 0.8893 (0.0151) | 0.8435 (0.0214) | 0.7952 (0.0140) |
| GraphSAGE | 0.8899 (0.0151) | 0.8471 (0.0207) | 0.7952 (0.0139) |
| LightGBM snapshot | 0.8966 (0.0127) | 0.8493 (0.0195) | 0.7953 (0.0140) |
| LightGBM snapshot + mean aggregates | 0.7189 (0.0143) | 0.7401 (0.0134) | 0.7954 (0.0138) |
| LightGBM snapshot + rich aggregates | 0.7191 (0.0147) | 0.7348 (0.0136) | 0.7952 (0.0138) |

### Cost (means over all fits of an arm; memory is the largest peak)

| Arm | Seconds per fit | Epochs | Seconds per epoch | Peak GPU GB | Peak host GB | Parameters |
|---|---|---|---|---|---|---|
| SHARE | 29.4 | 16.6 | 1.72 | 3.51 | 1.87 | 93,169 |
| SHARE, cohort shuffle | 36.4 | 20.8 | 1.72 | 3.51 | 1.87 | 93,169 |
| SHARE, no edges | 1.7 | 8.1 | 0.17 | 0.05 | 1.75 | 93,169 |
| RGCN | 13.7 | 10.6 | 1.24 | 3.50 | 1.81 | 92,913 |
| RGAT | 30.8 | 16.4 | 1.85 | 3.51 | 1.87 | 108,273 |
| GAT | 8.7 | 14.8 | 0.57 | 0.40 | 1.87 | 18,241 |
| GraphSAGE | 8.0 | 14.8 | 0.53 | 0.35 | 1.81 | 17,985 |
| LightGBM snapshot | 0.6 | - | - | - | 0.32 | - |
| LightGBM snapshot + mean aggregates | 9.0 | - | - | - | 0.60 | - |
| LightGBM snapshot + rich aggregates | 15.4 | - | - | - | 0.92 | - |

### Mechanism figures (exploratory, descriptive)

- `synth2_mechanism_attention.svg`: mean attention weight per directed edge type on the validation seeds, by cell, model and layer. Points: mean over the 20 fits; bars: smallest to largest fit. Each panel has its own vertical scale. A relation row has one neighbour, its node, so weights in the node to row direction are 1 by construction.
- `synth2_mechanism_basis.svg`: SHARE's relation-to-basis coefficients per layer, one fit per cell (generator seed 0, model seed 0). The order and sign of the bases are arbitrary in every fit, so fits are not averaged and columns cannot be compared between panels.
