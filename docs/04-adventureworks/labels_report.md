# Label and split tables (frozen)

Built by `scripts/build_labels.py` on 2026-12-24. No model has been run. Boundaries were frozen in step 2 from train and validation counts only ([decisions.md](decisions.md)); test boundaries did not move. Test rows are reported as counts only. Label files are in `data/labels/` (git-ignored) and contain only ids, seed time, label and split; no column that defines the label is included.

## D: work-order lateness

seed = WorkOrder.StartDate. train < 2013-07-01, val 2013-07 to 2013-12, test >= 2014-01-01 (frozen, unchanged)

| split | rows | positives | rate |
|---|---|---|---|
| train | 39,031 | 11,561 | 0.296 |
| val | 17,471 | 5,857 | 0.335 |
| test | 16,089 | - | not reported |

## A: purchase-line rejection

seed = header OrderDate. train < 2013-09-01, val 2013-09 to 2013-12, test >= 2014-01-01 (frozen). Rule: train >= 1,500 rows and >= 150 positives in each of train and val; the 276 train+val positives cannot give 150 + 150, so the cut is the monthly boundary with train >= 1,500 rows that maximises the smaller positive count (val stays below 150)

| split | rows | positives | rate |
|---|---|---|---|
| train | 1,677 | 169 | 0.101 |
| val | 1,890 | 107 | 0.057 |
| test | 5,278 | - | not reported |

## R: customer repeat purchase (90 days)

seed = (Customer, cutoff). train cutoffs monthly 2012-01 to 2013-09 (labels end before 2013-12-01), val cutoff 2013-12-01, test cutoff 2014-03-01 (frozen, unchanged). Limitation: label shift between train and val (rates in the table below); it is reported, not corrected

| split | rows | positives | rate |
|---|---|---|---|
| train | 85,239 | 10,030 | 0.118 |
| val | 12,044 | 2,462 | 0.204 |
| test | 15,128 | - | not reported |

Rows per cutoff (size, positives):

| split | cutoff | rows | positives |
|---|---|---|---|
| test | 2014-03-01 | 15,128 | - |
| train | 2012-01-01 | 1,406 | 188 |
| train | 2012-02-01 | 1,600 | 188 |
| train | 2012-03-01 | 1,782 | 151 |
| train | 2012-04-01 | 2,001 | 94 |
| train | 2012-05-01 | 2,204 | 88 |
| train | 2012-06-01 | 2,469 | 100 |
| train | 2012-07-01 | 2,799 | 110 |
| train | 2012-08-01 | 3,144 | 196 |
| train | 2012-09-01 | 3,359 | 232 |
| train | 2012-10-01 | 3,585 | 171 |
| train | 2012-11-01 | 3,800 | 299 |
| train | 2012-12-01 | 4,118 | 307 |
| train | 2013-01-01 | 4,367 | 311 |
| train | 2013-02-01 | 4,662 | 306 |
| train | 2013-03-01 | 4,914 | 233 |
| train | 2013-04-01 | 5,222 | 454 |
| train | 2013-05-01 | 5,550 | 744 |
| train | 2013-06-01 | 5,903 | 1,145 |
| train | 2013-07-01 | 6,206 | 1,201 |
| train | 2013-08-01 | 7,490 | 1,537 |
| train | 2013-09-01 | 8,658 | 1,975 |
| val | 2013-12-01 | 12,044 | 2,462 |

## P: product demand (log1p units next month)

seed = (Product, month cutoff). train cutoffs 2012-06 to 2013-03, val 2013-04 to 2013-09, test 2013-10 to 2014-05 (frozen); only rows with months_since_first_sale >= 3 are kept

| split | rows | positives | note |
|---|---|---|---|
| train | 1,176 | - | zero share 0.305 |
| val | 1,056 | - | zero share 0.413 |
| test | 2,128 | - | not reported |

Rows removed by the minimum-history rule (months_since_first_sale < 3): train 144, val 268, test 0

