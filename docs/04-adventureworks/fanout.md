# Fanout probes (AdventureWorks, train seeds only)

Written by `scripts/04-adventureworks/aw_probe.py table`. 10 training steps per probe on random batches of 512 train seeds (rng seed 0), SHARE, depth 3, real edges, CPU, 8 torch threads. Times are means over batches 2-10 (batch 1 holds one-off warm-up). No validation metric and no test row is read.

Typical epochs per fit (finished gate fits, epoch counts only): D 12.3 (6 gate fits); R 18.0 (1 gate fits); A 15.8 (6 gate fits); P 14.4 (pooled mean of 13 gate fits (none finished for P)).

Projection: fit = load + epochs x (ceil(train/512) x s/batch + val/512 x (sample+collate+forward)); main run = 75 fits, every fit costed as a SHARE fit.

## Diagnosis: ported layer at [10, 10, 10]

| task | s/batch | sample | collate | forward | backward | sampling share | nodes/seed by hop | edges/seed by hop | peak RSS GB | swap grew GB | swap-outs GB | pressure |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| D | 0.44 | 0.01 | 0.00 | 0.12 | 0.31 | 2% | 1 / 2 / 29 / 76 | 2 / 29 / 76 | 9.9 | 0.00 | 0.00 | 1 |
| R | 1.60 | 0.01 | 0.00 | 0.39 | 1.20 | 1% | 1 / 2 / 41 / 285 | 2 / 41 / 285 | 14.3 | 0.00 | 0.00 | 1 |
| A | 0.36 | 0.00 | 0.00 | 0.10 | 0.26 | 1% | 1 / 2 / 20 / 69 | 2 / 20 / 69 | 7.5 | 0.00 | 0.00 | 1 |
| P | 115.97 | 0.09 | 0.03 | 47.75 | 68.11 | 0% | 1 / 32 / 98 / 2019 | 32 / 98 / 2019 | 18.9 | 8.73 | 0.01 | 4 |

Pressure: kern.memorystatus_vm_pressure_level, 1 normal, 2 warn, 4 critical. Sampling share = (sample + collate) / batch time.

## Candidates: edge-wise layer (spatial/aw_layers.py)

| task | fanout | s/batch | sampling share | nodes/seed | edges/seed | peak RSS GB | epoch s | fit h | 75 fits h | within 10 h |
|---|---|---|---|---|---|---|---|---|---|---|
| D | [10, 10, 10] | 0.124 | 6% | 108 | 107 | 1.5 | 10.9 | 0.04 | 2.8 | yes |
| D | [10, 5, 5] | 0.091 | 6% | 65 | 64 | 1.1 | 8.1 | 0.03 | 2.1 | yes |
| D | [5, 5, 5] | 0.093 | 6% | 65 | 64 | 1.1 | 8.2 | 0.03 | 2.1 | yes |
| D | [10, 5, 3] | 0.085 | 6% | 60 | 59 | 1.0 | 7.5 | 0.03 | 1.9 | yes |
| D | [5, 3, 3] | 0.074 | 6% | 45 | 44 | 1.0 | 6.5 | 0.02 | 1.7 | yes |
| R | [10, 10, 10] | 0.435 | 3% | 330 | 329 | 2.3 | 75.2 | 0.38 | 28.2 | no |
| R | [10, 5, 5] | 0.221 | 4% | 179 | 178 | 2.1 | 38.5 | 0.19 | 14.5 | no |
| R | [5, 5, 5] | 0.221 | 4% | 177 | 176 | 2.1 | 38.6 | 0.19 | 14.5 | no |
| R | [10, 5, 3] | 0.193 | 5% | 152 | 151 | 1.9 | 33.7 | 0.17 | 12.6 | no |
| R | [5, 3, 3] | 0.159 | 5% | 118 | 117 | 1.7 | 27.7 | 0.14 | 10.4 | no |
| A | [10, 10, 10] | 0.127 | 4% | 91 | 90 | 1.2 | 0.6 | 0.00 | 0.2 | yes |
| A | [10, 5, 5] | 0.105 | 5% | 64 | 63 | 0.9 | 0.5 | 0.00 | 0.2 | yes |
| A | [5, 5, 5] | 0.105 | 5% | 64 | 63 | 0.9 | 0.5 | 0.00 | 0.2 | yes |
| A | [10, 5, 3] | 0.097 | 4% | 57 | 56 | 0.8 | 0.5 | 0.00 | 0.2 | yes |
| A | [5, 3, 3] | 0.091 | 4% | 49 | 48 | 0.9 | 0.5 | 0.00 | 0.2 | yes |
| P | [10, 10, 10] | 2.977 | 2% | 2150 | 2149 | 10.2 | 10.1 | 0.04 | 3.0 | yes |
| P | [10, 5, 5] | 1.744 | 3% | 1234 | 1233 | 6.0 | 6.0 | 0.02 | 1.8 | yes |
| P | [5, 5, 5] | 1.092 | 3% | 764 | 763 | 4.5 | 3.8 | 0.02 | 1.1 | yes |
| P | [10, 5, 3] | 1.338 | 3% | 924 | 923 | 4.8 | 4.6 | 0.02 | 1.4 | yes |
| P | [5, 3, 3] | 0.731 | 3% | 524 | 523 | 3.3 | 2.5 | 0.01 | 0.8 | yes |

## Chosen (largest subgraph within 10 h)

| task | s/batch | sampling share | nodes/seed | fanout | 75 fits h |
|---|---|---|---|---|---|
| D | 0.124 | 6% | 108 | [10, 10, 10] | 2.8 |
| R | - | - | - | none within 10 h: STOP | - |
| A | 0.127 | 4% | 91 | [10, 10, 10] | 0.2 |
| P | 2.977 | 2% | 2150 | [10, 10, 10] | 3.0 |

Projected graph fits (4 x 75 = 300): 6.1 h; the 80 LightGBM fits take seconds each (gate: 1-2 s per fit), under 0.1 h in total.
