# Planted study: results (test split)

**Run status: complete.** 378 of 378 records, no open failure.

Failed fits: none on file.

Code commit (pinned): `263878e8af9f3298a90cdf1bf57ae9c29e8312c1`; HEAD of the fits: `f8fcdf12299e6ed5df5f0814fc9964acc8e03679`; addendum sha256: `483898d428e599c1c9bd15013ace4d242d27a51253089dbc8ee7b92bb4f2d1ce`. Graph fits on cuda (NVIDIA GeForce RTX 4070 Ti, CUDA 13.2), torch_version `2.15.0+cu132`; LightGBM fits on the CPU, torch_version `2.15.0`. **GPU runs are not bit-reproducible:** a rerun gives slightly different numbers.

Analysis commit: `7fe4b42a1395ca0506f43f9d5f0eff5cfce6b34d` (the records' code commit is `263878e8af9f3298a90cdf1bf57ae9c29e8312c1`).

Test NMAE, lower is better. Differences are signed so that positive means A is better. Unit: generator seed (3), after averaging the 2 model seeds; intervals mean ± t(2 df) × SD / √3. The sensitivity rows use the 6 paired fits (5 df), which are not independent, and carry no label.

Labels: *difference* = Holm-adjusted p < 0.05 and the 95% interval excludes 0; *equivalent* = the 90% interval lies strictly inside ±δ of the cell (unadjusted). *No detectable difference* = neither: the data cannot separate the arms, which does not show that they perform the same. Planted data shows what the encoders can represent; it is not evidence about real data.

## Test NMAE per cell and arm (mean, SD over generator seeds)

| Arm | Cell 1 | Cell 2 | Cell 3 | Cell 4 | Cell 5 | Cell 6 | Cell 7 |
|---|---|---|---|---|---|---|---|
| SHARE | 0.6503 (0.0047) | 0.6689 (0.0132) | 0.6780 (0.0130) | 0.6763 (0.0151) | 0.7973 (0.0127) | 0.6820 (0.0102) | 0.6570 (0.0130) |
| SHARE, cohort shuffle | 0.8242 (0.0086) | 0.8248 (0.0120) | 0.8894 (0.0160) | 0.8798 (0.0244) | 0.7974 (0.0126) | 0.8723 (0.0147) | 0.8640 (0.0139) |
| SHARE, no edges | 0.8516 (0.0085) | 0.8574 (0.0156) | 0.9287 (0.0164) | 0.9152 (0.0204) | 0.7973 (0.0127) | 0.9286 (0.0164) | 0.9152 (0.0204) |
| RGCN | 0.5859 (0.0091) | 0.5934 (0.0048) | 0.5866 (0.0104) | 0.5929 (0.0159) | 0.7973 (0.0128) | 0.5880 (0.0092) | 0.5753 (0.0158) |
| RGAT | 0.6523 (0.0082) | 0.6729 (0.0117) | 0.6859 (0.0122) | 0.6892 (0.0191) | 0.7976 (0.0130) | 0.6826 (0.0128) | 0.6579 (0.0187) |
| GAT | 0.8436 (0.0104) | 0.8520 (0.0174) | 0.9194 (0.0166) | 0.9120 (0.0188) | 0.7972 (0.0127) | 0.6820 (0.0150) | 0.6575 (0.0140) |
| GraphSAGE | 0.8420 (0.0092) | 0.8513 (0.0159) | 0.9249 (0.0147) | 0.9124 (0.0188) | 0.7974 (0.0126) | 0.6721 (0.0134) | 0.6519 (0.0121) |
| LightGBM snapshot | 0.8516 (0.0085) | 0.8574 (0.0156) | 0.9286 (0.0163) | 0.9152 (0.0204) | 0.7975 (0.0127) | 0.9286 (0.0163) | 0.9152 (0.0204) |
| LightGBM snapshot + aggregates | 0.6608 (0.0114) | 0.6636 (0.0110) | 0.6851 (0.0184) | 0.6742 (0.0247) | 0.7973 (0.0127) | 0.6851 (0.0184) | 0.6742 (0.0247) |

Cells: 1: uniform rows, shared, shared map on; 2: uniform rows, distinct, shared map on; 3: heavy rows, shared, shared map on; 4: heavy rows, distinct, shared map on; 5: heavy rows, null, shared map on; 6: heavy rows, shared, shared map off; 7: heavy rows, distinct, shared map off.

## Primary comparisons (cells 1 to 4; Holm over the five of a cell)

### Cell 1: uniform rows, shared, shared map on (δ = 0.0296)

| A vs B | Unit | Mean | 95% interval | 90% interval | p | p (Holm) | Label |
|---|---|---|---|---|---|---|---|
| SHARE vs SHARE, cohort shuffle | 3 generator seeds | +0.1738 | [+0.1526, +0.1951] | [+0.1594, +0.1883] | 0.0008 | 0.0040 | difference, A better |
|  | sensitivity, 6 fits | +0.1738 | [+0.1601, +0.1876] | [+0.1630, +0.1847] | 5.2e-07 |  |  |
| SHARE vs SHARE, no edges | 3 generator seeds | +0.2013 | [+0.1766, +0.2259] | [+0.1846, +0.2180] | 0.0008 | 0.0040 | difference, A better |
|  | sensitivity, 6 fits | +0.2013 | [+0.1916, +0.2110] | [+0.1937, +0.2089] | 4.4e-08 |  |  |
| SHARE vs RGCN | 3 generator seeds | -0.0644 | [-0.0755, -0.0533] | [-0.0719, -0.0569] | 0.0016 | 0.0048 | difference, B better |
|  | sensitivity, 6 fits | -0.0644 | [-0.0709, -0.0579] | [-0.0695, -0.0593] | 1.7e-06 |  |  |
| SHARE vs RGAT | 3 generator seeds | +0.0020 | [-0.0114, +0.0154] | [-0.0071, +0.0111] | 0.5850 | 0.5850 | equivalent |
|  | sensitivity, 6 fits | +0.0020 | [-0.0043, +0.0083] | [-0.0029, +0.0069] | 0.4481 |  |  |
| SHARE vs LightGBM snapshot + aggregates | 3 generator seeds | +0.0105 | [-0.0087, +0.0296] | [-0.0025, +0.0235] | 0.1432 | 0.2863 | equivalent |
|  | sensitivity, 6 fits | +0.0105 | [+0.0026, +0.0183] | [+0.0043, +0.0166] | 0.0186 |  |  |

### Cell 2: uniform rows, distinct, shared map on (δ = 0.0309)

| A vs B | Unit | Mean | 95% interval | 90% interval | p | p (Holm) | Label |
|---|---|---|---|---|---|---|---|
| SHARE vs SHARE, cohort shuffle | 3 generator seeds | +0.1559 | [+0.1514, +0.1604] | [+0.1529, +0.1589] | 4.4e-05 | 0.0002 | difference, A better |
|  | sensitivity, 6 fits | +0.1559 | [+0.1490, +0.1628] | [+0.1505, +0.1613] | 2.8e-08 |  |  |
| SHARE vs SHARE, no edges | 3 generator seeds | +0.1885 | [+0.1823, +0.1947] | [+0.1843, +0.1927] | 5.8e-05 | 0.0002 | difference, A better |
|  | sensitivity, 6 fits | +0.1885 | [+0.1834, +0.1935] | [+0.1845, +0.1924] | 2.3e-09 |  |  |
| SHARE vs RGCN | 3 generator seeds | -0.0755 | [-0.0978, -0.0532] | [-0.0906, -0.0604] | 0.0047 | 0.0140 | difference, B better |
|  | sensitivity, 6 fits | -0.0755 | [-0.0852, -0.0659] | [-0.0831, -0.0680] | 5.6e-06 |  |  |
| SHARE vs RGAT | 3 generator seeds | +0.0040 | [-0.0031, +0.0110] | [-0.0008, +0.0087] | 0.1360 | 0.2720 | equivalent |
|  | sensitivity, 6 fits | +0.0040 | [-0.0001, +0.0080] | [+0.0008, +0.0071] | 0.0520 |  |  |
| SHARE vs LightGBM snapshot + aggregates | 3 generator seeds | -0.0053 | [-0.0154, +0.0049] | [-0.0122, +0.0016] | 0.1554 | 0.2720 | equivalent |
|  | sensitivity, 6 fits | -0.0053 | [-0.0114, +0.0008] | [-0.0100, -0.0005] | 0.0765 |  |  |

### Cell 3: heavy rows, shared, shared map on (δ = 0.0357)

| A vs B | Unit | Mean | 95% interval | 90% interval | p | p (Holm) | Label |
|---|---|---|---|---|---|---|---|
| SHARE vs SHARE, cohort shuffle | 3 generator seeds | +0.2114 | [+0.1709, +0.2519] | [+0.1839, +0.2389] | 0.0020 | 0.0079 | difference, A better |
|  | sensitivity, 6 fits | +0.2114 | [+0.1863, +0.2365] | [+0.1917, +0.2311] | 3.9e-06 |  |  |
| SHARE vs SHARE, no edges | 3 generator seeds | +0.2507 | [+0.2346, +0.2667] | [+0.2398, +0.2616] | 0.0002 | 0.0011 | difference, A better |
|  | sensitivity, 6 fits | +0.2507 | [+0.2432, +0.2581] | [+0.2448, +0.2565] | 4.0e-09 |  |  |
| SHARE vs RGCN | 3 generator seeds | -0.0914 | [-0.1194, -0.0634] | [-0.1104, -0.0724] | 0.0050 | 0.0151 | difference, B better |
|  | sensitivity, 6 fits | -0.0914 | [-0.1023, -0.0805] | [-0.0999, -0.0828] | 4.0e-06 |  |  |
| SHARE vs RGAT | 3 generator seeds | +0.0079 | [+0.0017, +0.0141] | [+0.0037, +0.0121] | 0.0319 | 0.0638 | equivalent |
|  | sensitivity, 6 fits | +0.0079 | [-0.0004, +0.0161] | [+0.0014, +0.0143] | 0.0573 |  |  |
| SHARE vs LightGBM snapshot + aggregates | 3 generator seeds | +0.0071 | [-0.0139, +0.0282] | [-0.0072, +0.0214] | 0.2824 | 0.2824 | equivalent |
|  | sensitivity, 6 fits | +0.0071 | [-0.0018, +0.0160] | [+0.0002, +0.0141] | 0.0943 |  |  |

### Cell 4: heavy rows, distinct, shared map on (δ = 0.0342)

| A vs B | Unit | Mean | 95% interval | 90% interval | p | p (Holm) | Label |
|---|---|---|---|---|---|---|---|
| SHARE vs SHARE, cohort shuffle | 3 generator seeds | +0.2035 | [+0.1805, +0.2266] | [+0.1879, +0.2192] | 0.0007 | 0.0035 | difference, A better |
|  | sensitivity, 6 fits | +0.2035 | [+0.1836, +0.2234] | [+0.1879, +0.2191] | 1.5e-06 |  |  |
| SHARE vs SHARE, no edges | 3 generator seeds | +0.2389 | [+0.2100, +0.2678] | [+0.2193, +0.2585] | 0.0008 | 0.0035 | difference, A better |
|  | sensitivity, 6 fits | +0.2389 | [+0.2250, +0.2528] | [+0.2280, +0.2498] | 1.1e-07 |  |  |
| SHARE vs RGCN | 3 generator seeds | -0.0834 | [-0.1102, -0.0566] | [-0.1015, -0.0652] | 0.0055 | 0.0166 | difference, B better |
|  | sensitivity, 6 fits | -0.0834 | [-0.0974, -0.0694] | [-0.0943, -0.0724] | 2.2e-05 |  |  |
| SHARE vs RGAT | 3 generator seeds | +0.0129 | [+0.0021, +0.0236] | [+0.0056, +0.0202] | 0.0357 | 0.0715 | equivalent |
|  | sensitivity, 6 fits | +0.0129 | [+0.0047, +0.0210] | [+0.0065, +0.0193] | 0.0098 |  |  |
| SHARE vs LightGBM snapshot + aggregates | 3 generator seeds | -0.0021 | [-0.0295, +0.0253] | [-0.0207, +0.0165] | 0.7718 | 0.7718 | equivalent |
|  | sensitivity, 6 fits | -0.0021 | [-0.0159, +0.0117] | [-0.0129, +0.0087] | 0.7107 |  |  |

## Relation-aware vs relation-blind, shared map on (Holm over the six of a cell)

### Cell 1: uniform rows, shared, shared map on (δ = 0.0296)

| A vs B | Unit | Mean | 95% interval | 90% interval | p | p (Holm) | Label |
|---|---|---|---|---|---|---|---|
| SHARE vs GAT | 3 generator seeds | +0.1933 | [+0.1745, +0.2121] | [+0.1805, +0.2061] | 0.0005 | 0.0008 | difference, A better |
|  | sensitivity, 6 fits | +0.1933 | [+0.1857, +0.2009] | [+0.1873, +0.1993] | 1.6e-08 |  |  |
| SHARE vs GraphSAGE | 3 generator seeds | +0.1917 | [+0.1771, +0.2064] | [+0.1818, +0.2016] | 0.0003 | 0.0008 | difference, A better |
|  | sensitivity, 6 fits | +0.1917 | [+0.1851, +0.1983] | [+0.1865, +0.1969] | 8.1e-09 |  |  |
| RGCN vs GAT | 3 generator seeds | +0.2577 | [+0.2397, +0.2757] | [+0.2455, +0.2699] | 0.0003 | 0.0008 | difference, A better |
|  | sensitivity, 6 fits | +0.2577 | [+0.2501, +0.2653] | [+0.2517, +0.2636] | 3.7e-09 |  |  |
| RGCN vs GraphSAGE | 3 generator seeds | +0.2561 | [+0.2423, +0.2699] | [+0.2467, +0.2655] | 0.0002 | 0.0006 | difference, A better |
|  | sensitivity, 6 fits | +0.2561 | [+0.2491, +0.2631] | [+0.2506, +0.2616] | 2.6e-09 |  |  |
| RGAT vs GAT | 3 generator seeds | +0.1913 | [+0.1856, +0.1969] | [+0.1875, +0.1951] | 4.7e-05 | 0.0002 | difference, A better |
|  | sensitivity, 6 fits | +0.1913 | [+0.1869, +0.1956] | [+0.1879, +0.1947] | 1.0e-09 |  |  |
| RGAT vs GraphSAGE | 3 generator seeds | +0.1897 | [+0.1866, +0.1928] | [+0.1876, +0.1918] | 1.4e-05 | 8.5e-05 | difference, A better |
|  | sensitivity, 6 fits | +0.1897 | [+0.1842, +0.1952] | [+0.1854, +0.1940] | 3.4e-09 |  |  |

### Cell 2: uniform rows, distinct, shared map on (δ = 0.0309)

| A vs B | Unit | Mean | 95% interval | 90% interval | p | p (Holm) | Label |
|---|---|---|---|---|---|---|---|
| SHARE vs GAT | 3 generator seeds | +0.1830 | [+0.1726, +0.1935] | [+0.1759, +0.1901] | 0.0002 | 0.0009 | difference, A better |
|  | sensitivity, 6 fits | +0.1830 | [+0.1773, +0.1888] | [+0.1786, +0.1875] | 5.1e-09 |  |  |
| SHARE vs GraphSAGE | 3 generator seeds | +0.1824 | [+0.1745, +0.1902] | [+0.1771, +0.1877] | 1.0e-04 | 0.0006 | difference, A better |
|  | sensitivity, 6 fits | +0.1824 | [+0.1761, +0.1887] | [+0.1774, +0.1873] | 8.2e-09 |  |  |
| RGCN vs GAT | 3 generator seeds | +0.2586 | [+0.2259, +0.2912] | [+0.2364, +0.2807] | 0.0009 | 0.0013 | difference, A better |
|  | sensitivity, 6 fits | +0.2586 | [+0.2461, +0.2710] | [+0.2488, +0.2683] | 4.3e-08 |  |  |
| RGCN vs GraphSAGE | 3 generator seeds | +0.2579 | [+0.2295, +0.2862] | [+0.2386, +0.2771] | 0.0007 | 0.0013 | difference, A better |
|  | sensitivity, 6 fits | +0.2579 | [+0.2470, +0.2687] | [+0.2494, +0.2664] | 2.2e-08 |  |  |
| RGAT vs GAT | 3 generator seeds | +0.1791 | [+0.1632, +0.1949] | [+0.1683, +0.1898] | 0.0004 | 0.0013 | difference, A better |
|  | sensitivity, 6 fits | +0.1791 | [+0.1719, +0.1863] | [+0.1734, +0.1847] | 1.8e-08 |  |  |
| RGAT vs GraphSAGE | 3 generator seeds | +0.1784 | [+0.1675, +0.1893] | [+0.1710, +0.1858] | 0.0002 | 0.0009 | difference, A better |
|  | sensitivity, 6 fits | +0.1784 | [+0.1714, +0.1854] | [+0.1729, +0.1839] | 1.6e-08 |  |  |

### Cell 3: heavy rows, shared, shared map on (δ = 0.0357)

| A vs B | Unit | Mean | 95% interval | 90% interval | p | p (Holm) | Label |
|---|---|---|---|---|---|---|---|
| SHARE vs GAT | 3 generator seeds | +0.2414 | [+0.2310, +0.2519] | [+0.2344, +0.2485] | 0.0001 | 0.0006 | difference, A better |
|  | sensitivity, 6 fits | +0.2414 | [+0.2335, +0.2494] | [+0.2352, +0.2476] | 6.4e-09 |  |  |
| SHARE vs GraphSAGE | 3 generator seeds | +0.2469 | [+0.2299, +0.2640] | [+0.2354, +0.2585] | 0.0003 | 0.0010 | difference, A better |
|  | sensitivity, 6 fits | +0.2469 | [+0.2388, +0.2551] | [+0.2405, +0.2534] | 6.7e-09 |  |  |
| RGCN vs GAT | 3 generator seeds | +0.3328 | [+0.3018, +0.3638] | [+0.3117, +0.3539] | 0.0005 | 0.0010 | difference, A better |
|  | sensitivity, 6 fits | +0.3328 | [+0.3202, +0.3454] | [+0.3229, +0.3427] | 1.3e-08 |  |  |
| RGCN vs GraphSAGE | 3 generator seeds | +0.3383 | [+0.3198, +0.3569] | [+0.3257, +0.3509] | 0.0002 | 0.0008 | difference, A better |
|  | sensitivity, 6 fits | +0.3383 | [+0.3308, +0.3458] | [+0.3324, +0.3442] | 9.1e-10 |  |  |
| RGAT vs GAT | 3 generator seeds | +0.2336 | [+0.2176, +0.2495] | [+0.2228, +0.2443] | 0.0003 | 0.0010 | difference, A better |
|  | sensitivity, 6 fits | +0.2336 | [+0.2242, +0.2429] | [+0.2262, +0.2409] | 1.7e-08 |  |  |
| RGAT vs GraphSAGE | 3 generator seeds | +0.2391 | [+0.2162, +0.2620] | [+0.2235, +0.2546] | 0.0005 | 0.0010 | difference, A better |
|  | sensitivity, 6 fits | +0.2391 | [+0.2293, +0.2489] | [+0.2314, +0.2467] | 1.9e-08 |  |  |

### Cell 4: heavy rows, distinct, shared map on (δ = 0.0342)

| A vs B | Unit | Mean | 95% interval | 90% interval | p | p (Holm) | Label |
|---|---|---|---|---|---|---|---|
| SHARE vs GAT | 3 generator seeds | +0.2357 | [+0.2031, +0.2683] | [+0.2136, +0.2579] | 0.0010 | 0.0062 | difference, A better |
|  | sensitivity, 6 fits | +0.2357 | [+0.2208, +0.2506] | [+0.2240, +0.2474] | 1.7e-07 |  |  |
| SHARE vs GraphSAGE | 3 generator seeds | +0.2361 | [+0.2028, +0.2694] | [+0.2135, +0.2587] | 0.0011 | 0.0062 | difference, A better |
|  | sensitivity, 6 fits | +0.2361 | [+0.2208, +0.2513] | [+0.2241, +0.2480] | 1.9e-07 |  |  |
| RGCN vs GAT | 3 generator seeds | +0.3191 | [+0.2609, +0.3773] | [+0.2796, +0.3586] | 0.0018 | 0.0062 | difference, A better |
|  | sensitivity, 6 fits | +0.3191 | [+0.2970, +0.3412] | [+0.3018, +0.3364] | 2.7e-07 |  |  |
| RGCN vs GraphSAGE | 3 generator seeds | +0.3194 | [+0.2607, +0.3782] | [+0.2796, +0.3593] | 0.0018 | 0.0062 | difference, A better |
|  | sensitivity, 6 fits | +0.3194 | [+0.2972, +0.3417] | [+0.3020, +0.3369] | 2.8e-07 |  |  |
| RGAT vs GAT | 3 generator seeds | +0.2229 | [+0.1920, +0.2537] | [+0.2019, +0.2438] | 0.0010 | 0.0062 | difference, A better |
|  | sensitivity, 6 fits | +0.2229 | [+0.2107, +0.2350] | [+0.2133, +0.2324] | 8.2e-08 |  |  |
| RGAT vs GraphSAGE | 3 generator seeds | +0.2232 | [+0.1916, +0.2548] | [+0.2017, +0.2447] | 0.0011 | 0.0062 | difference, A better |
|  | sensitivity, 6 fits | +0.2232 | [+0.2107, +0.2357] | [+0.2134, +0.2330] | 9.2e-08 |  |  |

## Equivalence checks (per comparison, unadjusted)

The question here is equivalence within ±δ. *Equivalence not shown* does not say which arm is better or that they differ; read the interval.

### Cell 5: heavy rows, null, shared map on (δ = 0.0296): every arm against SHARE with no edges

| A vs B | Unit | Mean | 95% interval | 90% interval | p | Label |
|---|---|---|---|---|---|---|
| SHARE vs SHARE, no edges | 3 generator seeds | -0.0000 | [-0.0001, +0.0001] | [-0.0001, +0.0001] | 0.8877 | equivalent |
|  | sensitivity, 6 fits | -0.0000 | [-0.0001, +0.0001] | [-0.0001, +0.0001] | 0.9170 |  |
| SHARE, cohort shuffle vs SHARE, no edges | 3 generator seeds | -0.0001 | [-0.0010, +0.0008] | [-0.0007, +0.0005] | 0.7070 | equivalent |
|  | sensitivity, 6 fits | -0.0001 | [-0.0004, +0.0003] | [-0.0004, +0.0002] | 0.5449 |  |
| RGCN vs SHARE, no edges | 3 generator seeds | +0.0000 | [-0.0001, +0.0001] | [-0.0001, +0.0001] | 0.9338 | equivalent |
|  | sensitivity, 6 fits | +0.0000 | [-0.0001, +0.0001] | [-0.0001, +0.0001] | 0.9415 |  |
| RGAT vs SHARE, no edges | 3 generator seeds | -0.0003 | [-0.0011, +0.0005] | [-0.0009, +0.0002] | 0.2348 | equivalent |
|  | sensitivity, 6 fits | -0.0003 | [-0.0008, +0.0002] | [-0.0007, +0.0001] | 0.1882 |  |
| GAT vs SHARE, no edges | 3 generator seeds | +0.0000 | [-0.0006, +0.0007] | [-0.0004, +0.0005] | 0.7941 | equivalent |
|  | sensitivity, 6 fits | +0.0000 | [-0.0002, +0.0003] | [-0.0002, +0.0003] | 0.6889 |  |
| GraphSAGE vs SHARE, no edges | 3 generator seeds | -0.0001 | [-0.0011, +0.0009] | [-0.0008, +0.0006] | 0.7816 | equivalent |
|  | sensitivity, 6 fits | -0.0001 | [-0.0005, +0.0003] | [-0.0004, +0.0002] | 0.6440 |  |
| LightGBM snapshot vs SHARE, no edges | 3 generator seeds | -0.0002 | [-0.0004, +0.0000] | [-0.0003, -0.0000] | 0.0663 | equivalent |
|  | sensitivity, 6 fits | -0.0002 | [-0.0002, -0.0001] | [-0.0002, -0.0001] | 0.0034 |  |
| LightGBM snapshot + aggregates vs SHARE, no edges | 3 generator seeds | -0.0001 | [-0.0002, +0.0001] | [-0.0002, +0.0001] | 0.2810 | equivalent |
|  | sensitivity, 6 fits | -0.0001 | [-0.0004, +0.0003] | [-0.0003, +0.0002] | 0.7042 |  |

### Cell 6: heavy rows, shared, shared map off (δ = 0.0357): relation-aware vs relation-blind

| A vs B | Unit | Mean | 95% interval | 90% interval | p | Label |
|---|---|---|---|---|---|---|
| SHARE vs GAT | 3 generator seeds | +0.0000 | [-0.0141, +0.0142] | [-0.0096, +0.0097] | 0.9933 | equivalent |
|  | sensitivity, 6 fits | +0.0000 | [-0.0063, +0.0064] | [-0.0049, +0.0050] | 0.9904 |  |
| SHARE vs GraphSAGE | 3 generator seeds | -0.0099 | [-0.0244, +0.0045] | [-0.0198, -0.0001] | 0.0982 | equivalent |
|  | sensitivity, 6 fits | -0.0099 | [-0.0166, -0.0032] | [-0.0152, -0.0047] | 0.0124 |  |
| RGCN vs GAT | 3 generator seeds | +0.0941 | [+0.0480, +0.1401] | [+0.0628, +0.1253] | 0.0127 | equivalence not shown |
|  | sensitivity, 6 fits | +0.0941 | [+0.0761, +0.1121] | [+0.0800, +0.1082] | 4.1e-05 |  |
| RGCN vs GraphSAGE | 3 generator seeds | +0.0841 | [+0.0448, +0.1234] | [+0.0574, +0.1108] | 0.0116 | equivalence not shown |
|  | sensitivity, 6 fits | +0.0841 | [+0.0682, +0.1000] | [+0.0716, +0.0966] | 3.9e-05 |  |
| RGAT vs GAT | 3 generator seeds | -0.0006 | [-0.0063, +0.0052] | [-0.0045, +0.0033] | 0.7066 | equivalent |
|  | sensitivity, 6 fits | -0.0006 | [-0.0038, +0.0026] | [-0.0031, +0.0019] | 0.6613 |  |
| RGAT vs GraphSAGE | 3 generator seeds | -0.0105 | [-0.0155, -0.0055] | [-0.0139, -0.0071] | 0.0120 | equivalent |
|  | sensitivity, 6 fits | -0.0105 | [-0.0139, -0.0072] | [-0.0132, -0.0079] | 0.0005 |  |

### Cell 7: heavy rows, distinct, shared map off (δ = 0.0342): relation-aware vs relation-blind

| A vs B | Unit | Mean | 95% interval | 90% interval | p | Label |
|---|---|---|---|---|---|---|
| SHARE vs GAT | 3 generator seeds | +0.0005 | [-0.0083, +0.0092] | [-0.0054, +0.0064] | 0.8313 | equivalent |
|  | sensitivity, 6 fits | +0.0005 | [-0.0073, +0.0083] | [-0.0056, +0.0066] | 0.8775 |  |
| SHARE vs GraphSAGE | 3 generator seeds | -0.0051 | [-0.0076, -0.0027] | [-0.0068, -0.0035] | 0.0120 | equivalent |
|  | sensitivity, 6 fits | -0.0051 | [-0.0103, +0.0000] | [-0.0092, -0.0011] | 0.0512 |  |
| RGCN vs GAT | 3 generator seeds | +0.0822 | [+0.0632, +0.1011] | [+0.0693, +0.0950] | 0.0029 | equivalence not shown |
|  | sensitivity, 6 fits | +0.0822 | [+0.0745, +0.0898] | [+0.0762, +0.0882] | 1.2e-06 |  |
| RGCN vs GraphSAGE | 3 generator seeds | +0.0765 | [+0.0638, +0.0893] | [+0.0679, +0.0852] | 0.0015 | equivalence not shown |
|  | sensitivity, 6 fits | +0.0765 | [+0.0713, +0.0818] | [+0.0724, +0.0806] | 2.5e-07 |  |
| RGAT vs GAT | 3 generator seeds | -0.0004 | [-0.0236, +0.0227] | [-0.0162, +0.0153] | 0.9411 | equivalent |
|  | sensitivity, 6 fits | -0.0004 | [-0.0110, +0.0101] | [-0.0087, +0.0078] | 0.9173 |  |
| RGAT vs GraphSAGE | 3 generator seeds | -0.0061 | [-0.0251, +0.0130] | [-0.0190, +0.0069] | 0.3036 | equivalent |
|  | sensitivity, 6 fits | -0.0061 | [-0.0148, +0.0026] | [-0.0129, +0.0008] | 0.1333 |  |

## Exploratory (unadjusted, no labels, never promoted)

### GAT and GraphSAGE against every arm

#### Cell 1: uniform rows, shared, shared map on

| A vs B | Unit | Mean | 95% interval | 90% interval | p |
|---|---|---|---|---|---|
| GAT vs SHARE | 3 generator seeds | -0.1933 | [-0.2121, -0.1745] | [-0.2061, -0.1805] | 0.0005 |
|  | sensitivity, 6 fits | -0.1933 | [-0.2009, -0.1857] | [-0.1993, -0.1873] | 1.6e-08 |
| GAT vs SHARE, cohort shuffle | 3 generator seeds | -0.0194 | [-0.0330, -0.0059] | [-0.0287, -0.0102] | 0.0253 |
|  | sensitivity, 6 fits | -0.0194 | [-0.0310, -0.0079] | [-0.0285, -0.0104] | 0.0074 |
| GAT vs SHARE, no edges | 3 generator seeds | +0.0080 | [-0.0127, +0.0287] | [-0.0060, +0.0220] | 0.2383 |
|  | sensitivity, 6 fits | +0.0080 | [+0.0002, +0.0158] | [+0.0018, +0.0141] | 0.0470 |
| GAT vs RGCN | 3 generator seeds | -0.2577 | [-0.2757, -0.2397] | [-0.2699, -0.2455] | 0.0003 |
|  | sensitivity, 6 fits | -0.2577 | [-0.2653, -0.2501] | [-0.2636, -0.2517] | 3.7e-09 |
| GAT vs RGAT | 3 generator seeds | -0.1913 | [-0.1969, -0.1856] | [-0.1951, -0.1875] | 4.7e-05 |
|  | sensitivity, 6 fits | -0.1913 | [-0.1956, -0.1869] | [-0.1947, -0.1879] | 1.0e-09 |
| GAT vs GraphSAGE | 3 generator seeds | -0.0016 | [-0.0060, +0.0029] | [-0.0046, +0.0014] | 0.2643 |
|  | sensitivity, 6 fits | -0.0016 | [-0.0039, +0.0008] | [-0.0034, +0.0003] | 0.1429 |
| GAT vs LightGBM snapshot | 3 generator seeds | +0.0080 | [-0.0126, +0.0286] | [-0.0060, +0.0220] | 0.2380 |
|  | sensitivity, 6 fits | +0.0080 | [+0.0002, +0.0158] | [+0.0019, +0.0141] | 0.0469 |
| GAT vs LightGBM snapshot + aggregates | 3 generator seeds | -0.1828 | [-0.1888, -0.1768] | [-0.1869, -0.1788] | 5.8e-05 |
|  | sensitivity, 6 fits | -0.1828 | [-0.1862, -0.1795] | [-0.1855, -0.1802] | 3.6e-10 |
| GraphSAGE vs SHARE | 3 generator seeds | -0.1917 | [-0.2064, -0.1771] | [-0.2016, -0.1818] | 0.0003 |
|  | sensitivity, 6 fits | -0.1917 | [-0.1983, -0.1851] | [-0.1969, -0.1865] | 8.1e-09 |
| GraphSAGE vs SHARE, cohort shuffle | 3 generator seeds | -0.0179 | [-0.0328, -0.0029] | [-0.0280, -0.0077] | 0.0358 |
|  | sensitivity, 6 fits | -0.0179 | [-0.0296, -0.0061] | [-0.0271, -0.0086] | 0.0113 |
| GraphSAGE vs SHARE, no edges | 3 generator seeds | +0.0096 | [-0.0120, +0.0312] | [-0.0051, +0.0242] | 0.1965 |
|  | sensitivity, 6 fits | +0.0096 | [+0.0013, +0.0179] | [+0.0031, +0.0161] | 0.0316 |
| GraphSAGE vs RGCN | 3 generator seeds | -0.2561 | [-0.2699, -0.2423] | [-0.2655, -0.2467] | 0.0002 |
|  | sensitivity, 6 fits | -0.2561 | [-0.2631, -0.2491] | [-0.2616, -0.2506] | 2.6e-09 |
| GraphSAGE vs RGAT | 3 generator seeds | -0.1897 | [-0.1928, -0.1866] | [-0.1918, -0.1876] | 1.4e-05 |
|  | sensitivity, 6 fits | -0.1897 | [-0.1952, -0.1842] | [-0.1940, -0.1854] | 3.4e-09 |
| GraphSAGE vs LightGBM snapshot | 3 generator seeds | +0.0096 | [-0.0120, +0.0311] | [-0.0051, +0.0242] | 0.1962 |
|  | sensitivity, 6 fits | +0.0096 | [+0.0013, +0.0179] | [+0.0031, +0.0161] | 0.0316 |
| GraphSAGE vs LightGBM snapshot + aggregates | 3 generator seeds | -0.1812 | [-0.1870, -0.1754] | [-0.1852, -0.1773] | 5.5e-05 |
|  | sensitivity, 6 fits | -0.1812 | [-0.1839, -0.1785] | [-0.1834, -0.1791] | 1.2e-10 |

#### Cell 2: uniform rows, distinct, shared map on

| A vs B | Unit | Mean | 95% interval | 90% interval | p |
|---|---|---|---|---|---|
| GAT vs SHARE | 3 generator seeds | -0.1830 | [-0.1935, -0.1726] | [-0.1901, -0.1759] | 0.0002 |
|  | sensitivity, 6 fits | -0.1830 | [-0.1888, -0.1773] | [-0.1875, -0.1786] | 5.1e-09 |
| GAT vs SHARE, cohort shuffle | 3 generator seeds | -0.0271 | [-0.0412, -0.0131] | [-0.0367, -0.0176] | 0.0141 |
|  | sensitivity, 6 fits | -0.0271 | [-0.0365, -0.0178] | [-0.0345, -0.0198] | 0.0007 |
| GAT vs SHARE, no edges | 3 generator seeds | +0.0054 | [+0.0006, +0.0103] | [+0.0021, +0.0087] | 0.0407 |
|  | sensitivity, 6 fits | +0.0054 | [+0.0034, +0.0075] | [+0.0038, +0.0070] | 0.0010 |
| GAT vs RGCN | 3 generator seeds | -0.2586 | [-0.2912, -0.2259] | [-0.2807, -0.2364] | 0.0009 |
|  | sensitivity, 6 fits | -0.2586 | [-0.2710, -0.2461] | [-0.2683, -0.2488] | 4.3e-08 |
| GAT vs RGAT | 3 generator seeds | -0.1791 | [-0.1949, -0.1632] | [-0.1898, -0.1683] | 0.0004 |
|  | sensitivity, 6 fits | -0.1791 | [-0.1863, -0.1719] | [-0.1847, -0.1734] | 1.8e-08 |
| GAT vs GraphSAGE | 3 generator seeds | -0.0007 | [-0.0067, +0.0053] | [-0.0047, +0.0034] | 0.6738 |
|  | sensitivity, 6 fits | -0.0007 | [-0.0035, +0.0021] | [-0.0029, +0.0015] | 0.5581 |
| GAT vs LightGBM snapshot | 3 generator seeds | +0.0054 | [+0.0006, +0.0103] | [+0.0021, +0.0087] | 0.0408 |
|  | sensitivity, 6 fits | +0.0054 | [+0.0034, +0.0075] | [+0.0038, +0.0070] | 0.0010 |
| GAT vs LightGBM snapshot + aggregates | 3 generator seeds | -0.1883 | [-0.2071, -0.1695] | [-0.2011, -0.1756] | 0.0005 |
|  | sensitivity, 6 fits | -0.1883 | [-0.1958, -0.1808] | [-0.1942, -0.1825] | 1.7e-08 |
| GraphSAGE vs SHARE | 3 generator seeds | -0.1824 | [-0.1902, -0.1745] | [-0.1877, -0.1771] | 1.0e-04 |
|  | sensitivity, 6 fits | -0.1824 | [-0.1887, -0.1761] | [-0.1873, -0.1774] | 8.2e-09 |
| GraphSAGE vs SHARE, cohort shuffle | 3 generator seeds | -0.0265 | [-0.0387, -0.0142] | [-0.0348, -0.0182] | 0.0114 |
|  | sensitivity, 6 fits | -0.0265 | [-0.0355, -0.0175] | [-0.0335, -0.0194] | 0.0006 |
| GraphSAGE vs SHARE, no edges | 3 generator seeds | +0.0061 | [+0.0034, +0.0088] | [+0.0043, +0.0079] | 0.0104 |
|  | sensitivity, 6 fits | +0.0061 | [+0.0042, +0.0080] | [+0.0046, +0.0076] | 0.0004 |
| GraphSAGE vs RGCN | 3 generator seeds | -0.2579 | [-0.2862, -0.2295] | [-0.2771, -0.2386] | 0.0007 |
|  | sensitivity, 6 fits | -0.2579 | [-0.2687, -0.2470] | [-0.2664, -0.2494] | 2.2e-08 |
| GraphSAGE vs RGAT | 3 generator seeds | -0.1784 | [-0.1893, -0.1675] | [-0.1858, -0.1710] | 0.0002 |
|  | sensitivity, 6 fits | -0.1784 | [-0.1854, -0.1714] | [-0.1839, -0.1729] | 1.6e-08 |
| GraphSAGE vs LightGBM snapshot | 3 generator seeds | +0.0061 | [+0.0034, +0.0088] | [+0.0043, +0.0079] | 0.0104 |
|  | sensitivity, 6 fits | +0.0061 | [+0.0042, +0.0080] | [+0.0046, +0.0076] | 0.0004 |
| GraphSAGE vs LightGBM snapshot + aggregates | 3 generator seeds | -0.1876 | [-0.2012, -0.1741] | [-0.1968, -0.1784] | 0.0003 |
|  | sensitivity, 6 fits | -0.1876 | [-0.1939, -0.1814] | [-0.1925, -0.1828] | 6.8e-09 |

#### Cell 3: heavy rows, shared, shared map on

| A vs B | Unit | Mean | 95% interval | 90% interval | p |
|---|---|---|---|---|---|
| GAT vs SHARE | 3 generator seeds | -0.2414 | [-0.2519, -0.2310] | [-0.2485, -0.2344] | 0.0001 |
|  | sensitivity, 6 fits | -0.2414 | [-0.2494, -0.2335] | [-0.2476, -0.2352] | 6.4e-09 |
| GAT vs SHARE, cohort shuffle | 3 generator seeds | -0.0301 | [-0.0705, +0.0104] | [-0.0575, -0.0026] | 0.0854 |
|  | sensitivity, 6 fits | -0.0301 | [-0.0532, -0.0069] | [-0.0482, -0.0119] | 0.0207 |
| GAT vs SHARE, no edges | 3 generator seeds | +0.0092 | [-0.0007, +0.0192] | [+0.0025, +0.0160] | 0.0573 |
|  | sensitivity, 6 fits | +0.0092 | [+0.0035, +0.0150] | [+0.0047, +0.0138] | 0.0093 |
| GAT vs RGCN | 3 generator seeds | -0.3328 | [-0.3638, -0.3018] | [-0.3539, -0.3117] | 0.0005 |
|  | sensitivity, 6 fits | -0.3328 | [-0.3454, -0.3202] | [-0.3427, -0.3229] | 1.3e-08 |
| GAT vs RGAT | 3 generator seeds | -0.2336 | [-0.2495, -0.2176] | [-0.2443, -0.2228] | 0.0003 |
|  | sensitivity, 6 fits | -0.2336 | [-0.2429, -0.2242] | [-0.2409, -0.2262] | 1.7e-08 |
| GAT vs GraphSAGE | 3 generator seeds | +0.0055 | [-0.0088, +0.0198] | [-0.0042, +0.0152] | 0.2385 |
|  | sensitivity, 6 fits | +0.0055 | [-0.0015, +0.0125] | [+0.0000, +0.0110] | 0.0994 |
| GAT vs LightGBM snapshot | 3 generator seeds | +0.0092 | [-0.0006, +0.0190] | [+0.0026, +0.0159] | 0.0558 |
|  | sensitivity, 6 fits | +0.0092 | [+0.0035, +0.0150] | [+0.0047, +0.0137] | 0.0091 |
| GAT vs LightGBM snapshot + aggregates | 3 generator seeds | -0.2343 | [-0.2475, -0.2211] | [-0.2433, -0.2254] | 0.0002 |
|  | sensitivity, 6 fits | -0.2343 | [-0.2413, -0.2273] | [-0.2398, -0.2288] | 4.0e-09 |
| GraphSAGE vs SHARE | 3 generator seeds | -0.2469 | [-0.2640, -0.2299] | [-0.2585, -0.2354] | 0.0003 |
|  | sensitivity, 6 fits | -0.2469 | [-0.2551, -0.2388] | [-0.2534, -0.2405] | 6.7e-09 |
| GraphSAGE vs SHARE, cohort shuffle | 3 generator seeds | -0.0356 | [-0.0618, -0.0094] | [-0.0534, -0.0178] | 0.0280 |
|  | sensitivity, 6 fits | -0.0356 | [-0.0554, -0.0157] | [-0.0511, -0.0200] | 0.0058 |
| GraphSAGE vs SHARE, no edges | 3 generator seeds | +0.0037 | [-0.0021, +0.0095] | [-0.0002, +0.0076] | 0.1100 |
|  | sensitivity, 6 fits | +0.0037 | [+0.0013, +0.0061] | [+0.0018, +0.0056] | 0.0103 |
| GraphSAGE vs RGCN | 3 generator seeds | -0.3383 | [-0.3569, -0.3198] | [-0.3509, -0.3257] | 0.0002 |
|  | sensitivity, 6 fits | -0.3383 | [-0.3458, -0.3308] | [-0.3442, -0.3324] | 9.1e-10 |
| GraphSAGE vs RGAT | 3 generator seeds | -0.2391 | [-0.2620, -0.2162] | [-0.2546, -0.2235] | 0.0005 |
|  | sensitivity, 6 fits | -0.2391 | [-0.2489, -0.2293] | [-0.2467, -0.2314] | 1.9e-08 |
| GraphSAGE vs LightGBM snapshot | 3 generator seeds | +0.0037 | [-0.0021, +0.0095] | [-0.0002, +0.0076] | 0.1108 |
|  | sensitivity, 6 fits | +0.0037 | [+0.0013, +0.0061] | [+0.0018, +0.0056] | 0.0105 |
| GraphSAGE vs LightGBM snapshot + aggregates | 3 generator seeds | -0.2398 | [-0.2493, -0.2304] | [-0.2462, -0.2334] | 8.4e-05 |
|  | sensitivity, 6 fits | -0.2398 | [-0.2439, -0.2357] | [-0.2430, -0.2366] | 2.4e-10 |

#### Cell 4: heavy rows, distinct, shared map on

| A vs B | Unit | Mean | 95% interval | 90% interval | p |
|---|---|---|---|---|---|
| GAT vs SHARE | 3 generator seeds | -0.2357 | [-0.2683, -0.2031] | [-0.2579, -0.2136] | 0.0010 |
|  | sensitivity, 6 fits | -0.2357 | [-0.2506, -0.2208] | [-0.2474, -0.2240] | 1.7e-07 |
| GAT vs SHARE, cohort shuffle | 3 generator seeds | -0.0322 | [-0.0731, +0.0087] | [-0.0599, -0.0044] | 0.0772 |
|  | sensitivity, 6 fits | -0.0322 | [-0.0506, -0.0137] | [-0.0467, -0.0177] | 0.0065 |
| GAT vs SHARE, no edges | 3 generator seeds | +0.0032 | [-0.0061, +0.0124] | [-0.0031, +0.0094] | 0.2769 |
|  | sensitivity, 6 fits | +0.0032 | [-0.0003, +0.0067] | [+0.0004, +0.0059] | 0.0673 |
| GAT vs RGCN | 3 generator seeds | -0.3191 | [-0.3773, -0.2609] | [-0.3586, -0.2796] | 0.0018 |
|  | sensitivity, 6 fits | -0.3191 | [-0.3412, -0.2970] | [-0.3364, -0.3018] | 2.7e-07 |
| GAT vs RGAT | 3 generator seeds | -0.2229 | [-0.2537, -0.1920] | [-0.2438, -0.2019] | 0.0010 |
|  | sensitivity, 6 fits | -0.2229 | [-0.2350, -0.2107] | [-0.2324, -0.2133] | 8.2e-08 |
| GAT vs GraphSAGE | 3 generator seeds | +0.0004 | [-0.0005, +0.0012] | [-0.0002, +0.0009] | 0.2096 |
|  | sensitivity, 6 fits | +0.0004 | [-0.0001, +0.0009] | [-0.0000, +0.0007] | 0.1260 |
| GAT vs LightGBM snapshot | 3 generator seeds | +0.0032 | [-0.0060, +0.0124] | [-0.0030, +0.0094] | 0.2713 |
|  | sensitivity, 6 fits | +0.0032 | [-0.0003, +0.0067] | [+0.0005, +0.0059] | 0.0641 |
| GAT vs LightGBM snapshot + aggregates | 3 generator seeds | -0.2378 | [-0.2674, -0.2082] | [-0.2579, -0.2177] | 0.0008 |
|  | sensitivity, 6 fits | -0.2378 | [-0.2491, -0.2266] | [-0.2466, -0.2290] | 4.0e-08 |
| GraphSAGE vs SHARE | 3 generator seeds | -0.2361 | [-0.2694, -0.2028] | [-0.2587, -0.2135] | 0.0011 |
|  | sensitivity, 6 fits | -0.2361 | [-0.2513, -0.2208] | [-0.2480, -0.2241] | 1.9e-07 |
| GraphSAGE vs SHARE, cohort shuffle | 3 generator seeds | -0.0325 | [-0.0743, +0.0092] | [-0.0608, -0.0042] | 0.0785 |
|  | sensitivity, 6 fits | -0.0325 | [-0.0512, -0.0139] | [-0.0471, -0.0179] | 0.0065 |
| GraphSAGE vs SHARE, no edges | 3 generator seeds | +0.0028 | [-0.0072, +0.0128] | [-0.0040, +0.0096] | 0.3486 |
|  | sensitivity, 6 fits | +0.0028 | [-0.0010, +0.0066] | [-0.0001, +0.0058] | 0.1133 |
| GraphSAGE vs RGCN | 3 generator seeds | -0.3194 | [-0.3782, -0.2607] | [-0.3593, -0.2796] | 0.0018 |
|  | sensitivity, 6 fits | -0.3194 | [-0.3417, -0.2972] | [-0.3369, -0.3020] | 2.8e-07 |
| GraphSAGE vs RGAT | 3 generator seeds | -0.2232 | [-0.2548, -0.1916] | [-0.2447, -0.2017] | 0.0011 |
|  | sensitivity, 6 fits | -0.2232 | [-0.2357, -0.2107] | [-0.2330, -0.2134] | 9.2e-08 |
| GraphSAGE vs LightGBM snapshot | 3 generator seeds | +0.0029 | [-0.0071, +0.0128] | [-0.0039, +0.0096] | 0.3423 |
|  | sensitivity, 6 fits | +0.0029 | [-0.0009, +0.0066] | [-0.0001, +0.0058] | 0.1087 |
| GraphSAGE vs LightGBM snapshot + aggregates | 3 generator seeds | -0.2382 | [-0.2686, -0.2078] | [-0.2588, -0.2176] | 0.0009 |
|  | sensitivity, 6 fits | -0.2382 | [-0.2497, -0.2266] | [-0.2472, -0.2291] | 4.5e-08 |

#### Cell 5: heavy rows, null, shared map on

| A vs B | Unit | Mean | 95% interval | 90% interval | p |
|---|---|---|---|---|---|
| GAT vs SHARE | 3 generator seeds | +0.0000 | [-0.0005, +0.0006] | [-0.0003, +0.0004] | 0.7380 |
|  | sensitivity, 6 fits | +0.0000 | [-0.0002, +0.0003] | [-0.0001, +0.0002] | 0.6089 |
| GAT vs SHARE, cohort shuffle | 3 generator seeds | +0.0001 | [-0.0001, +0.0003] | [-0.0000, +0.0003] | 0.1201 |
|  | sensitivity, 6 fits | +0.0001 | [-0.0001, +0.0003] | [-0.0000, +0.0003] | 0.1689 |
| GAT vs SHARE, no edges | 3 generator seeds | +0.0000 | [-0.0006, +0.0007] | [-0.0004, +0.0005] | 0.7941 |
|  | sensitivity, 6 fits | +0.0000 | [-0.0002, +0.0003] | [-0.0002, +0.0003] | 0.6889 |
| GAT vs RGCN | 3 generator seeds | +0.0000 | [-0.0007, +0.0008] | [-0.0005, +0.0005] | 0.8289 |
|  | sensitivity, 6 fits | +0.0000 | [-0.0002, +0.0003] | [-0.0002, +0.0003] | 0.7271 |
| GAT vs RGAT | 3 generator seeds | +0.0004 | [-0.0009, +0.0016] | [-0.0005, +0.0012] | 0.3552 |
|  | sensitivity, 6 fits | +0.0004 | [-0.0003, +0.0010] | [-0.0001, +0.0008] | 0.1937 |
| GAT vs GraphSAGE | 3 generator seeds | +0.0001 | [-0.0003, +0.0005] | [-0.0001, +0.0004] | 0.3164 |
|  | sensitivity, 6 fits | +0.0001 | [-0.0000, +0.0003] | [-0.0000, +0.0002] | 0.1186 |
| GAT vs LightGBM snapshot | 3 generator seeds | +0.0002 | [-0.0003, +0.0007] | [-0.0001, +0.0006] | 0.2206 |
|  | sensitivity, 6 fits | +0.0002 | [-0.0000, +0.0004] | [+0.0000, +0.0004] | 0.0553 |
| GAT vs LightGBM snapshot + aggregates | 3 generator seeds | +0.0001 | [-0.0004, +0.0006] | [-0.0003, +0.0004] | 0.4987 |
|  | sensitivity, 6 fits | +0.0001 | [-0.0003, +0.0005] | [-0.0002, +0.0004] | 0.5550 |
| GraphSAGE vs SHARE | 3 generator seeds | -0.0001 | [-0.0010, +0.0009] | [-0.0007, +0.0006] | 0.7729 |
|  | sensitivity, 6 fits | -0.0001 | [-0.0004, +0.0003] | [-0.0004, +0.0002] | 0.6342 |
| GraphSAGE vs SHARE, cohort shuffle | 3 generator seeds | +0.0000 | [-0.0002, +0.0002] | [-0.0001, +0.0001] | 0.8033 |
|  | sensitivity, 6 fits | +0.0000 | [-0.0001, +0.0002] | [-0.0001, +0.0001] | 0.8424 |
| GraphSAGE vs SHARE, no edges | 3 generator seeds | -0.0001 | [-0.0011, +0.0009] | [-0.0008, +0.0006] | 0.7816 |
|  | sensitivity, 6 fits | -0.0001 | [-0.0005, +0.0003] | [-0.0004, +0.0002] | 0.6440 |
| GraphSAGE vs RGCN | 3 generator seeds | -0.0001 | [-0.0012, +0.0010] | [-0.0008, +0.0007] | 0.7921 |
|  | sensitivity, 6 fits | -0.0001 | [-0.0005, +0.0004] | [-0.0004, +0.0003] | 0.6648 |
| GraphSAGE vs RGAT | 3 generator seeds | +0.0002 | [-0.0014, +0.0019] | [-0.0009, +0.0014] | 0.6039 |
|  | sensitivity, 6 fits | +0.0002 | [-0.0005, +0.0010] | [-0.0003, +0.0008] | 0.4460 |
| GraphSAGE vs LightGBM snapshot | 3 generator seeds | +0.0001 | [-0.0008, +0.0010] | [-0.0005, +0.0007] | 0.7105 |
|  | sensitivity, 6 fits | +0.0001 | [-0.0003, +0.0004] | [-0.0002, +0.0004] | 0.5343 |
| GraphSAGE vs LightGBM snapshot + aggregates | 3 generator seeds | -0.0000 | [-0.0009, +0.0009] | [-0.0006, +0.0006] | 0.9256 |
|  | sensitivity, 6 fits | -0.0000 | [-0.0005, +0.0004] | [-0.0004, +0.0003] | 0.9059 |

#### Cell 6: heavy rows, shared, shared map off

| A vs B | Unit | Mean | 95% interval | 90% interval | p |
|---|---|---|---|---|---|
| GAT vs SHARE | 3 generator seeds | -0.0000 | [-0.0142, +0.0141] | [-0.0097, +0.0096] | 0.9933 |
|  | sensitivity, 6 fits | -0.0000 | [-0.0064, +0.0063] | [-0.0050, +0.0049] | 0.9904 |
| GAT vs SHARE, cohort shuffle | 3 generator seeds | +0.1903 | [+0.1709, +0.2098] | [+0.1771, +0.2035] | 0.0006 |
|  | sensitivity, 6 fits | +0.1903 | [+0.1816, +0.1990] | [+0.1835, +0.1971] | 3.4e-08 |
| GAT vs SHARE, no edges | 3 generator seeds | +0.2466 | [+0.2232, +0.2701] | [+0.2307, +0.2625] | 0.0005 |
|  | sensitivity, 6 fits | +0.2466 | [+0.2376, +0.2557] | [+0.2395, +0.2537] | 1.1e-08 |
| GAT vs RGCN | 3 generator seeds | -0.0941 | [-0.1401, -0.0480] | [-0.1253, -0.0628] | 0.0127 |
|  | sensitivity, 6 fits | -0.0941 | [-0.1121, -0.0761] | [-0.1082, -0.0800] | 4.1e-05 |
| GAT vs RGAT | 3 generator seeds | +0.0006 | [-0.0052, +0.0063] | [-0.0033, +0.0045] | 0.7066 |
|  | sensitivity, 6 fits | +0.0006 | [-0.0026, +0.0038] | [-0.0019, +0.0031] | 0.6613 |
| GAT vs GraphSAGE | 3 generator seeds | -0.0100 | [-0.0173, -0.0026] | [-0.0150, -0.0050] | 0.0284 |
|  | sensitivity, 6 fits | -0.0100 | [-0.0130, -0.0069] | [-0.0123, -0.0076] | 0.0004 |
| GAT vs LightGBM snapshot | 3 generator seeds | +0.2466 | [+0.2233, +0.2699] | [+0.2308, +0.2624] | 0.0005 |
|  | sensitivity, 6 fits | +0.2466 | [+0.2376, +0.2556] | [+0.2396, +0.2537] | 1.1e-08 |
| GAT vs LightGBM snapshot + aggregates | 3 generator seeds | +0.0031 | [-0.0246, +0.0308] | [-0.0157, +0.0219] | 0.6795 |
|  | sensitivity, 6 fits | +0.0031 | [-0.0077, +0.0139] | [-0.0054, +0.0115] | 0.4963 |
| GraphSAGE vs SHARE | 3 generator seeds | +0.0099 | [-0.0045, +0.0244] | [+0.0001, +0.0198] | 0.0982 |
|  | sensitivity, 6 fits | +0.0099 | [+0.0032, +0.0166] | [+0.0047, +0.0152] | 0.0124 |
| GraphSAGE vs SHARE, cohort shuffle | 3 generator seeds | +0.2003 | [+0.1875, +0.2130] | [+0.1916, +0.2089] | 0.0002 |
|  | sensitivity, 6 fits | +0.2003 | [+0.1932, +0.2073] | [+0.1947, +0.2058] | 9.1e-09 |
| GraphSAGE vs SHARE, no edges | 3 generator seeds | +0.2566 | [+0.2393, +0.2739] | [+0.2448, +0.2683] | 0.0002 |
|  | sensitivity, 6 fits | +0.2566 | [+0.2497, +0.2635] | [+0.2512, +0.2620] | 2.4e-09 |
| GraphSAGE vs RGCN | 3 generator seeds | -0.0841 | [-0.1234, -0.0448] | [-0.1108, -0.0574] | 0.0116 |
|  | sensitivity, 6 fits | -0.0841 | [-0.1000, -0.0682] | [-0.0966, -0.0716] | 3.9e-05 |
| GraphSAGE vs RGAT | 3 generator seeds | +0.0105 | [+0.0055, +0.0155] | [+0.0071, +0.0139] | 0.0120 |
|  | sensitivity, 6 fits | +0.0105 | [+0.0072, +0.0139] | [+0.0079, +0.0132] | 0.0005 |
| GraphSAGE vs LightGBM snapshot | 3 generator seeds | +0.2566 | [+0.2394, +0.2737] | [+0.2449, +0.2682] | 0.0002 |
|  | sensitivity, 6 fits | +0.2566 | [+0.2497, +0.2634] | [+0.2512, +0.2619] | 2.3e-09 |
| GraphSAGE vs LightGBM snapshot + aggregates | 3 generator seeds | +0.0130 | [-0.0091, +0.0352] | [-0.0020, +0.0280] | 0.1266 |
|  | sensitivity, 6 fits | +0.0130 | [+0.0042, +0.0219] | [+0.0061, +0.0200] | 0.0127 |

#### Cell 7: heavy rows, distinct, shared map off

| A vs B | Unit | Mean | 95% interval | 90% interval | p |
|---|---|---|---|---|---|
| GAT vs SHARE | 3 generator seeds | -0.0005 | [-0.0092, +0.0083] | [-0.0064, +0.0054] | 0.8313 |
|  | sensitivity, 6 fits | -0.0005 | [-0.0083, +0.0073] | [-0.0066, +0.0056] | 0.8775 |
| GAT vs SHARE, cohort shuffle | 3 generator seeds | +0.2065 | [+0.1879, +0.2252] | [+0.1939, +0.2192] | 0.0004 |
|  | sensitivity, 6 fits | +0.2065 | [+0.1972, +0.2159] | [+0.1992, +0.2139] | 3.2e-08 |
| GAT vs SHARE, no edges | 3 generator seeds | +0.2577 | [+0.2245, +0.2909] | [+0.2352, +0.2802] | 0.0009 |
|  | sensitivity, 6 fits | +0.2577 | [+0.2450, +0.2704] | [+0.2478, +0.2676] | 4.9e-08 |
| GAT vs RGCN | 3 generator seeds | -0.0822 | [-0.1011, -0.0632] | [-0.0950, -0.0693] | 0.0029 |
|  | sensitivity, 6 fits | -0.0822 | [-0.0898, -0.0745] | [-0.0882, -0.0762] | 1.2e-06 |
| GAT vs RGAT | 3 generator seeds | +0.0004 | [-0.0227, +0.0236] | [-0.0153, +0.0162] | 0.9411 |
|  | sensitivity, 6 fits | +0.0004 | [-0.0101, +0.0110] | [-0.0078, +0.0087] | 0.9173 |
| GAT vs GraphSAGE | 3 generator seeds | -0.0056 | [-0.0149, +0.0037] | [-0.0119, +0.0007] | 0.1212 |
|  | sensitivity, 6 fits | -0.0056 | [-0.0102, -0.0011] | [-0.0092, -0.0021] | 0.0240 |
| GAT vs LightGBM snapshot | 3 generator seeds | +0.2577 | [+0.2246, +0.2908] | [+0.2353, +0.2802] | 0.0009 |
|  | sensitivity, 6 fits | +0.2577 | [+0.2451, +0.2704] | [+0.2478, +0.2677] | 4.8e-08 |
| GAT vs LightGBM snapshot + aggregates | 3 generator seeds | +0.0167 | [-0.0154, +0.0488] | [-0.0051, +0.0385] | 0.1548 |
|  | sensitivity, 6 fits | +0.0167 | [+0.0045, +0.0289] | [+0.0071, +0.0263] | 0.0171 |
| GraphSAGE vs SHARE | 3 generator seeds | +0.0051 | [+0.0027, +0.0076] | [+0.0035, +0.0068] | 0.0120 |
|  | sensitivity, 6 fits | +0.0051 | [-0.0000, +0.0103] | [+0.0011, +0.0092] | 0.0512 |
| GraphSAGE vs SHARE, cohort shuffle | 3 generator seeds | +0.2122 | [+0.1870, +0.2374] | [+0.1951, +0.2293] | 0.0008 |
|  | sensitivity, 6 fits | +0.2122 | [+0.1993, +0.2251] | [+0.2021, +0.2223] | 1.4e-07 |
| GraphSAGE vs SHARE, no edges | 3 generator seeds | +0.2633 | [+0.2219, +0.3048] | [+0.2352, +0.2915] | 0.0013 |
|  | sensitivity, 6 fits | +0.2633 | [+0.2476, +0.2790] | [+0.2510, +0.2756] | 1.3e-07 |
| GraphSAGE vs RGCN | 3 generator seeds | -0.0765 | [-0.0893, -0.0638] | [-0.0852, -0.0679] | 0.0015 |
|  | sensitivity, 6 fits | -0.0765 | [-0.0818, -0.0713] | [-0.0806, -0.0724] | 2.5e-07 |
| GraphSAGE vs RGAT | 3 generator seeds | +0.0061 | [-0.0130, +0.0251] | [-0.0069, +0.0190] | 0.3036 |
|  | sensitivity, 6 fits | +0.0061 | [-0.0026, +0.0148] | [-0.0008, +0.0129] | 0.1333 |
| GraphSAGE vs LightGBM snapshot | 3 generator seeds | +0.2634 | [+0.2220, +0.3047] | [+0.2353, +0.2914] | 0.0013 |
|  | sensitivity, 6 fits | +0.2634 | [+0.2477, +0.2790] | [+0.2511, +0.2757] | 1.3e-07 |
| GraphSAGE vs LightGBM snapshot + aggregates | 3 generator seeds | +0.0223 | [-0.0191, +0.0637] | [-0.0058, +0.0504] | 0.1461 |
|  | sensitivity, 6 fits | +0.0223 | [+0.0066, +0.0381] | [+0.0100, +0.0347] | 0.0148 |

### SHARE minus RGCN by skew and by regime (exploratory)

One gap per generator seed, signed as everywhere here: positive means SHARE has the lower NMAE. The two sides of a contrast are different generated graphs, so seeds are not paired and no interval or p-value is given.

| Contrast | Side | Generator seed 0 | Generator seed 1 | Generator seed 2 | Mean |
|---|---|---|---|---|---|
| skew, shared regime: heavy | uniform | Cell 3: heavy rows, shared, shared map on | -0.1036 | -0.0891 | -0.0814 | -0.0914 |
|  | Cell 1: uniform rows, shared, shared map on | -0.0610 | -0.0694 | -0.0628 | -0.0644 |
| skew, distinct regime: heavy | uniform | Cell 4: heavy rows, distinct, shared map on | -0.0951 | -0.0812 | -0.0738 | -0.0834 |
|  | Cell 2: uniform rows, distinct, shared map on | -0.0698 | -0.0859 | -0.0709 | -0.0755 |
| regime, uniform rows: shared | distinct | Cell 1: uniform rows, shared, shared map on | -0.0610 | -0.0694 | -0.0628 | -0.0644 |
|  | Cell 2: uniform rows, distinct, shared map on | -0.0698 | -0.0859 | -0.0709 | -0.0755 |
| regime, heavy rows: shared | distinct | Cell 3: heavy rows, shared, shared map on | -0.1036 | -0.0891 | -0.0814 | -0.0914 |
|  | Cell 4: heavy rows, distinct, shared map on | -0.0951 | -0.0812 | -0.0738 | -0.0834 |

### Validation NMAE per cell and arm (mean, SD over generator seeds)

| Arm | Cell 1 | Cell 2 | Cell 3 | Cell 4 | Cell 5 | Cell 6 | Cell 7 |
|---|---|---|---|---|---|---|---|
| SHARE | 0.6481 (0.0092) | 0.6588 (0.0133) | 0.6635 (0.0167) | 0.6670 (0.0049) | 0.7903 (0.0099) | 0.6690 (0.0105) | 0.6547 (0.0119) |
| SHARE, cohort shuffle | 0.7937 (0.0133) | 0.8023 (0.0126) | 0.8488 (0.0220) | 0.8387 (0.0156) | 0.7903 (0.0101) | 0.8182 (0.0134) | 0.8247 (0.0023) |
| SHARE, no edges | 0.8534 (0.0123) | 0.8588 (0.0146) | 0.9199 (0.0076) | 0.9121 (0.0135) | 0.7905 (0.0099) | 0.9199 (0.0076) | 0.9121 (0.0135) |
| RGCN | 0.5787 (0.0084) | 0.5921 (0.0129) | 0.5890 (0.0127) | 0.5979 (0.0085) | 0.7905 (0.0099) | 0.5896 (0.0115) | 0.5833 (0.0063) |
| RGAT | 0.6482 (0.0132) | 0.6621 (0.0150) | 0.6699 (0.0131) | 0.6825 (0.0076) | 0.7902 (0.0098) | 0.6678 (0.0120) | 0.6571 (0.0113) |
| GAT | 0.8429 (0.0160) | 0.8518 (0.0167) | 0.9072 (0.0122) | 0.9043 (0.0116) | 0.7903 (0.0100) | 0.6690 (0.0131) | 0.6569 (0.0126) |
| GraphSAGE | 0.8410 (0.0111) | 0.8510 (0.0162) | 0.9156 (0.0035) | 0.9051 (0.0113) | 0.7903 (0.0100) | 0.6625 (0.0128) | 0.6507 (0.0128) |
| LightGBM snapshot | 0.8535 (0.0123) | 0.8588 (0.0146) | 0.9199 (0.0076) | 0.9121 (0.0135) | 0.7905 (0.0102) | 0.9199 (0.0076) | 0.9121 (0.0135) |
| LightGBM snapshot + aggregates | 0.6505 (0.0097) | 0.6520 (0.0121) | 0.6688 (0.0144) | 0.6659 (0.0064) | 0.7904 (0.0102) | 0.6688 (0.0144) | 0.6659 (0.0064) |

### Cost (means over all fits of an arm; memory is the largest peak)

| Arm | Seconds per fit | Epochs | Seconds per epoch | Peak GPU GB | Peak host GB | Parameters, map on | Parameters, map off |
|---|---|---|---|---|---|---|---|
| SHARE | 31.7 | 18.2 | 1.72 | 3.50 | 1.86 | 93,169 | 126,577 |
| SHARE, cohort shuffle | 56.1 | 32.5 | 1.71 | 3.50 | 1.86 | 93,169 | 126,577 |
| SHARE, no edges | 1.9 | 8.2 | 0.20 | 0.05 | 1.74 | 93,169 | 126,577 |
| RGCN | 11.8 | 9.2 | 1.25 | 3.50 | 1.80 | 92,913 | 126,321 |
| RGAT | 37.1 | 20.0 | 1.84 | 3.50 | 1.86 | 108,273 | 141,681 |
| GAT | 11.1 | 18.2 | 0.59 | 0.40 | 1.86 | 18,241 | 51,649 |
| GraphSAGE | 10.9 | 20.1 | 0.53 | 0.35 | 1.80 | 17,985 | 51,393 |
| LightGBM snapshot | 0.6 | - | - | - | 0.31 | - | - |
| LightGBM snapshot + aggregates | 11.9 | - | - | - | 0.59 | - | - |

### Mechanism figures (exploratory, descriptive)

- `planted_mechanism_attention.svg`: mean attention weight per directed edge type on the validation seeds, by cell, model and layer. Points: mean over the 6 fits; bars: smallest to largest fit. Each panel has its own vertical scale. A relation row has one neighbour, its node, so weights in the node to row direction are 1 by construction.
- `planted_mechanism_basis.svg`: SHARE's relation-to-basis coefficients per layer, one fit per cell (generator seed 0, model seed 0). The order and sign of the bases are arbitrary in every fit, so fits are not averaged and columns cannot be compared between panels.
