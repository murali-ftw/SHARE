# SCG use cases (draft, nothing locked)

Status: draft written 2026-12-25. No model has been run and no label has been counted. Every task below is a candidate. A task is kept only if it passes the criteria in section 3, and no task is chosen because it favours any model.

Purpose: test whether a relation-aware graph encoder (SHARE, RGCN, RGAT) adds signal beyond (a) no edges, (b) shuffled edges and (c) a tabular model with neighbour aggregates, on a small real supply-chain graph. The benchmark is a pure representation-learner benchmark with no use-case heads. Null and negative results are reported. SCG has 4 relation families, so it supports the "does the graph help" question, not the shared-basis question.

## 1. Unit and split (fixed before any count)

- **Row:** one per (product, day), from the unit-version temporal data.
- **Split by day:** train days 1-121, validation days 122-166, test days 167-221 (55 days).
- **Test rule:** no label count, base rate or statistic is computed on test days before the addendum is locked. Test appears only as a row count.
- **Test rows:** 55 days x 41 products = 2,255 before lag trimming. A 20% block would give about 1,800, below the 2,000 bar, which is why the test block is 55 days.

## 2. Candidate tasks

| Id | Task | Label |
|---|---|---|
| T1 | Factory issue tomorrow | factory issue at day t+1 is > 0 (binary) |
| T2 | Fulfilment gap tomorrow | delivery to distributor at t+1 < sales order at t+1 (binary) |
| T3 | Next-day sales order | regression |
| T4 | Next-day production | regression |
| T5 | Next-day delivery | regression |

Rejected: product classification (group edges leak the label); relation classification and edge detection (link prediction); anomaly detection (no labels); spike detection (the threshold is a forking path).

## 3. Criteria a task must meet

- At least 150 positives in train and in validation (binary tasks).
- At least 2,000 test rows.
- The label is not computable from the same row or from a one-hop neighbour count at time t.
- Validation admissibility gate, the same rule as AdventureWorks: real edges must beat cohort-shuffled edges by more than 2 times the larger seed SD, and a tabular model with neighbour aggregates must differ from the real-edge model by more than 2 times its SD. Otherwise the task is reported as "no usable signal" and no test numbers are opened.
- Lag-only features (own values at t, t-1, t-7) must not already solve the task. This is a screen, reported as a number.

## 4. Controls and comparisons

Same as AdventureWorks: no-edge, cohort-shuffled and globally shuffled edges, LightGBM with and without neighbour aggregates, and the candidates SHARE, RGCN, RGAT, GAT and GraphSAGE. The six primary comparisons, the Holm rule and the claim wording come from the AdventureWorks addendum in the SHARE repository (`prereg/addendum_aw.md`). They are copied into an SCG addendum before any lock, not changed.

## 5. Locking

The test split stays locked until an SCG addendum is committed and its lock file holds the sha256 of that addendum. The lock file is written by Murali. No setting changes after a test number exists.
