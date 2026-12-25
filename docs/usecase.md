# SCG use cases (draft, nothing locked)

Status: CLOSED 2026-12-25 at the validation gate: all five tasks fail, no test label opened (decision 20). Draft written 2026-12-25. Labels were counted on train and validation days only (inspection on 41 series, then rerun on 40 products, see [progress.md](progress.md)). All five tasks go to the validation gate. No task is chosen because it favours any model.

Purpose: test whether a relation-aware graph encoder (SHARE, RGCN, RGAT) adds signal beyond (a) no edges, (b) shuffled edges and (c) a tabular model with neighbour aggregates, on a small real supply-chain graph. The benchmark is a pure representation-learner benchmark with no use-case heads. Null and negative results are reported. SCG has 4 relation families, so it supports the "does the graph help" question, not the shared-basis question.

## 1. Unit and split (fixed before any count)

- **Row:** one per (product, day), from the unit-version temporal data.
- **Split by day:** train days 1-121, validation days 122-166, test days 167-221 (55 days).
- **Test rule:** no label count, base rate or statistic is computed on test days before the addendum is locked. Test appears only as a row count.
- **Products:** 40. `POP001L12P.1` is dropped (decision 8 in [decisions.md](decisions.md)). Series are joined by name, never by position.
- **Last day of each split:** dropped, because its t+1 label falls in the next split.
- **Test rows:** 55 days x 40 products = 2,200; with the last day dropped, 54 x 40 = 2,160 labelled rows (confirmed by the rerun). A 20% block would give about 1,800, below the 2,000 bar, which is why the test block is 55 days.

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

- At least 150 positives in train and in validation (binary tasks; not applicable to T3-T5).
- For T3-T5 the admissibility gate uses validation NMAE (MAE divided by the mean actual value) in place of ROC-AUC, with the same 2-times-SD rule.
- At least 2,000 test rows.
- The label is not computable from the same row or from a one-hop neighbour count at time t.
- Validation admissibility gate (SCG version, decision 15 in [decisions.md](decisions.md)): SHARE with real edges must beat SHARE with no edges by more than 2 times the larger seed SD, and LightGBM with neighbour aggregates must differ from SHARE with real edges by more than 2 times the SD of SHARE real. AdventureWorks used shuffled edges instead of no edges; on SCG the shuffle is too weak to gate (88% of product pairs are linked). Otherwise the task is reported as "no usable signal" and no test numbers are opened.
- Lag-only features (own values at t, t-1, t-7) must not already solve the task. This is a screen, reported as a number.

## 4. Controls and comparisons

Same as AdventureWorks except for the shuffle: no-edge, one shuffled-edge arm (cohort and global shuffle coincide here), LightGBM with and without neighbour aggregates, and the candidates SHARE, RGCN, RGAT, GAT and GraphSAGE. Bootstrap over products (decision 16). The six primary comparisons, the Holm rule and the claim wording come from the AdventureWorks addendum in the SHARE repository (`prereg/addendum_aw.md`). They are copied into an SCG addendum before any lock, not changed.

## 5. Locking

The test split stays locked until an SCG addendum is committed and its lock file holds the sha256 of that addendum. The lock file is written by Murali. No setting changes after a test number exists.
