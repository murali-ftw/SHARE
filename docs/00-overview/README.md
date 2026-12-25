# Overview

**Question.** On one relational database, does SHARE differ from RGCN and RGAT when everything else is held fixed? SHARE is a graph encoder that builds per-relation weights from a few shared matrices and uses one attention vector for all relations ([models.md](../models.md)).

**Scope.** Only the spatial (graph) encoder is studied. There is no temporal encoder and no use-case-specific prediction head. Every graph model gets the same data, features, sampler and training settings, with no per-model tuning ([addendum.md](../../prereg/addendum.md) §4 to §6).

**Method.** Test numbers were computed only after a pre-registration addendum was committed and locked. Null and negative results are reported as they came out.

## Findings

- **Encoders.** No pre-registered comparison found a difference between SHARE and RGCN or RGAT. SHARE and RGAT are "equivalent" on both tasks. SHARE and RGCN are "no detectable difference" on both ([results](../01-stage-a-rel-trial/README.md)).
- **Real edges.** SHARE on real edges beat SHARE on cohort-shuffled edges on both tasks ("difference"). It beat SHARE with no edges on study-adverse only.
- **Tabular baseline.** On study-adverse, LightGBM with one-hop neighbour statistics beat SHARE ("difference"). On study-outcome the label is "no detectable difference".
- **Basis count.** On study-outcome, one shared matrix is "equivalent" to 30 free matrices. On study-adverse, no sweep comparison separates the arms ([results](../02-basis-sweep/README.md)).

## Phases

| Phase | Status | Page |
|---|---|---|
| 01 Stage A on rel-trial | finished, locked | [docs/01-stage-a-rel-trial](../01-stage-a-rel-trial/README.md) |
| 02 Basis-count sweep | finished, locked | [docs/02-basis-sweep](../02-basis-sweep/README.md) |
| 03 Planted-graph control | not locked, no test result | [docs/03-planted-control](../03-planted-control/README.md) |
| 04 AdventureWorks | on `testing`; draft addendum, not locked | [docs/04-adventureworks](../04-adventureworks/README.md) |
| 05 Not run | stopped before any fit | [docs/05-not-run](../05-not-run/README.md) |

## Why the architectures may not separate on this dataset

Each reason is tagged. Figures are from the [Stage A](../01-stage-a-rel-trial/README.md) and [sweep](../02-basis-sweep/README.md) result pages:
- **[tested]**: a result in this repo shows it.
- **[supported]**: results are consistent with it, but it was not isolated.
- **[hypothesis]**: untested.

GAT and GraphSAGE comparisons are exploratory. They are unadjusted, carry no label, and are never primary.

### Reasons that apply to all models

- **Edges matter on this dataset.** Real edges beat the cohort shuffle on both tasks ("difference"). SHARE beat no edges on study-adverse ("difference"), but not on study-outcome ("no detectable difference"). [tested]
- **Little for relation-specific weights to use.** Three facts point this way:
  - 10 of 15 FKs point into `studies`.
  - `facilities_studies` carries about half of the sampled edges that end in `studies` ([dataset.md](../dataset.md) §6).
  - Only 20 of 30 edge types carry any sampled edge for validation trials.

  On study-outcome, B = 1 (one scalar gain per relation) was "equivalent" to 30 free matrices. [supported] That the hub structure is the cause was not isolated. [hypothesis]
- **study-outcome is weak evidence for any null.** It has only 825 test rows. The model-vs-model bootstrap 95% intervals have half-widths of about 0.003 to 0.011. The controls' intervals are wider, about ±0.02 for SHARE vs no edges. Differences smaller than these widths cannot be detected there. [supported]
- **Much of the usable signal is first-order neighbour statistics.** LightGBM with one-hop aggregates beat SHARE on study-adverse ("difference", −0.0218). On study-outcome the result was "no detectable difference". [supported]
- **Neighbour table identifies the relation.** Each table has its own input map, and each pair of tables is linked by at most one FK. So a relation-blind model can still tell neighbours of different relations apart. [hypothesis] The planted-graph control's comparison P5 is meant to test this on synthetic data. It compares relation-aware with relation-blind models, using one input map per table as in Stage A. It has not been run on a test split ([phase 03](../03-planted-control/README.md)).

### Per candidate

- **SHARE (B = 10).**
  - What it did: 0.7126 on study-outcome and 0.1432 on study-adverse. Against RGCN, "no detectable difference" on both tasks. Against RGAT, "equivalent" on both tasks.
  - Why it did not beat RGCN or RGAT: all three see the same features and neighbours. They differ only in how relations are weighted, and the sweep shows little gain from relation-specific weights on study-outcome. [supported]
  - What a SHARE advantage would look like: "difference, in A's favour" on comparison 1 or 2. That needs both Holm-adjusted p below 0.05. On study-outcome vs RGCN, the seed Holm p was 0.0878 and the bootstrap Holm p was 0.2149.
- **RGCN.**
  - What it did: 0.7066 / 0.1411. Against SHARE, "no detectable difference" on both tasks. Against RGAT (comparison 6), "equivalent" on study-outcome and "no detectable difference" on study-adverse.
  - Why: the same reasons as SHARE. Mean aggregation without attention loses nothing detectable here. [supported] Attention may add little when one relation dominates the sampled edges. [hypothesis]
  - What an advantage would look like: "difference" in RGCN's favour on comparison 1 or 6.
- **RGAT.**
  - What it did: 0.7098 / 0.1435. "Equivalent" to SHARE on both tasks.
  - Why: per-relation attention and per-relation weights add no detectable accuracy over SHARE's shared attention on this data. [tested] Why they add nothing is not tested. [hypothesis]
  - What an advantage would look like: "difference" in RGAT's favour on comparison 2 or 6.
- **GAT (relation-blind; exploratory).**
  - What it did: 0.7095 / 0.1426. Against SHARE: −0.0031 [−0.0107, +0.0046] on study-outcome and +0.0006 [−0.0008, +0.0019] on study-adverse. The intervals include 0 on both tasks, with about 45% of SHARE's parameters.
  - Why it kept up without relation types: per-table input maps may already carry relation identity. [hypothesis] The planted control's comparison P5 is the test.
  - What an advantage would look like: an interval wholly above 0 against SHARE, RGCN or RGAT. As an exploratory arm, it could not get a label.
- **GraphSAGE (relation-blind; exploratory).**
  - What it did: 0.7026 / 0.1410. Against SHARE: −0.0100 [−0.0171, −0.0028] on study-outcome, i.e. SHARE ahead. On study-adverse: +0.0021 [+0.0014, +0.0028], i.e. GraphSAGE ahead. Both are unadjusted, with no label. So the relation-blind models did not match or beat SHARE on both tasks: GraphSAGE was behind on study-outcome and ahead on study-adverse. [tested]
  - Why it led on study-adverse: mean aggregation is close to the neighbour averages that helped LightGBM there. [hypothesis]
  - What an advantage would look like: intervals above 0 against the relation-aware models on both tasks, confirmed in a pre-registered comparison.
- **SHARE, no edges.**
  - What it did: 0.6927 / 0.1528. It was below SHARE with edges on both tasks. That is a "difference" on study-adverse and "no detectable difference" on study-outcome. Its bootstrap interval was [+0.0009, +0.0412], with a bootstrap Holm p of 0.2149.
  - Why: the neighbourhood adds information beyond the trial's own row. [tested] This holds for study-adverse only. On study-outcome, the 825 test rows leave the bootstrap too wide to confirm it. [supported]
- **SHARE, cohort shuffle.**
  - What it did: 0.6837 / 0.1498. Below real edges on both tasks ("difference").
  - Why: which neighbour a trial is linked to matters, not only how many neighbours it has, because the shuffle keeps neighbourhood sizes. [tested]
- **LightGBM snapshot + aggregates.**
  - What it did: 0.7019 / 0.1214. It was the best arm on study-adverse ("difference" against SHARE, in LightGBM's favour). Against SHARE on study-outcome, "no detectable difference".
  - Why it beat the graph models on study-adverse: exact one-hop counts and averages over every visible neighbour capture the signal. The graph models sample 10 neighbours per hop and learn from them. [hypothesis] That one-hop statistics carry much of the signal is [supported] by this result.
  - What a graph-model advantage would look like: "difference, in A's favour" on comparison 5.

## What this does not show

- It does not show an advantage for SHARE over RGCN, RGAT, GAT or GraphSAGE. No pre-registered comparison found a difference in SHARE's favour against another encoder.
- It does not generalise beyond rel-trial and these two tasks.
- On study-adverse, the sweep is inconclusive: every primary comparison is "no detectable difference".
- "No detectable difference" never means the arms are the same.
- Every mechanism above tagged [hypothesis] is untested.
