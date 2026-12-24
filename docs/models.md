# Models

Scope: every arm of Stage A and of the basis-count sweep. The five graph layers are ported from Temporal-SHARE without edits ([PORTS.md](../PORTS.md), [tshare_l2.py](../src/spatial/ports/tshare_l2.py)).

Tags on interpretive sentences: **[tested]**, **[supported]**, **[hypothesis]**, as defined in [dataset.md](dataset.md). "Not in repo" means that no file in this repository records the value.

## 1. Shared structure

Every graph model has the same three parts ([common.py](../src/spatial/models/common.py)):

1. **Input encoder.** For each table: a linear map of the numeric inputs, plus one embedding per categorical column, plus a learned vector for the table. The output has 64 dimensions ([encoder.py](../src/spatial/models/encoder.py)).
2. **Three graph layers.** Each layer computes h′ = ReLU(W₀h + aggregate), where W₀ is a linear map with bias. Only the aggregate differs between models.
3. **Head.** A linear map from 64 dimensions to one output on the seed node, initialised to zero.

The layers contain no dropout and no normalisation ([tshare_l2.py](../src/spatial/ports/tshare_l2.py)).

| Setting | Value | Source |
|---|---|---|
| Hidden size | 64 | [addendum.md](../prereg/addendum.md) §6 |
| Depth | 3 layers, 3 sampled hops | [addendum.md](../prereg/addendum.md) §5 |
| Bases B in SHARE, RGCN and RGAT | 10 | [addendum.md](../prereg/addendum.md) §7, [common.py](../src/spatial/models/common.py) |
| Directed edge types R | 30 | [graph.md](../reports/common/graph.md) |

## 2. Layer updates

Notation: node i receives messages from sampled neighbours j over edge type r. N(i) is all sampled incoming neighbours and N_r(i) is those of type r. Source: [tshare_l2.py](../src/spatial/ports/tshare_l2.py).

**Shared basis.** SHARE, RGCN and RGAT build each relation's weight from the same B matrices:

W_r = Σ_b a_rb V_b, with B matrices V_b (64 × 64) and one coefficient a_rb per relation and basis.

| Model | Aggregate | Attention | Uses edge type |
|---|---|---|---|
| **SHARE** | Σ_j α_ij W_r h_j | e_ij = LeakyReLU(a_dst · W_r h_i + a_src · W_r h_j), one vector pair for all relations | yes, through W_r |
| **RGCN** | Σ_r (1 / \|N_r(i)\|) Σ_{j ∈ N_r(i)} W_r h_j | none | yes, through W_r |
| **RGAT** | Σ_j α_ij W_r h_j | as SHARE, but one vector pair per relation | yes, through W_r and the attention |
| **GAT** | Σ_j α_ij W h_j | as SHARE, with a single W | no |
| **GraphSAGE** | mean over N(i) of W h_j | none | no |

- **Softmax.** In SHARE, RGAT and GAT, α_ij is a softmax over all incoming neighbours of node i, across relations. For RGAT this is the ARGAT variant.
- **Attention form.** Single head, LeakyReLU slope 0.2.
- **SHARE against RGAT.** They differ only in the attention vectors: one pair against 30 pairs.
- **SHARE against RGCN.** They differ in the aggregation: an attention-weighted sum over all neighbours, against a sum of per-relation means.
- **Initialisation.** Bases, coefficients and free matrices are Xavier uniform. Attention vectors are normal with SD 0.1.

## 3. Parameter counts

Per-layer counts are from [tests_phase4.md](../reports/common/tests_phase4.md). Totals are from [stageA_results.md](../reports/01-stage-a-rel-trial/stageA_results.md). Three-layer counts are from [addendum.md](../prereg/addendum.md) §7.

| Model | One layer | Three layers | Total |
|---|---|---|---|
| SHARE (B = 10) | 45,548 | 136,644 | 203,077 |
| RGCN (B = 10) | 45,420 | 136,260 | 202,693 |
| RGAT (B = 10) | 49,260 | 147,780 | 214,213 |
| GAT | 8,384 | 25,152 | 91,585 |
| GraphSAGE | 8,256 | 24,768 | 91,201 |

Each total includes the input encoder (66,368) and the head (65), which are the same for every graph model ([addendum.md](../prereg/addendum.md) §7). Counts are not matched across models.

**Sweep arms**, SHARE only. Source for every number: [sweep_feasibility.md](../reports/02-basis-sweep/sweep_feasibility.md).

| Arm | Relation weights per layer | Three layers | Total |
|---|---|---|---|
| B = 1 | 4,126 | 25,242 | 91,675 |
| B = 2 | 8,252 | 37,620 | 104,053 |
| B = 4 | 16,504 | 62,376 | 128,809 |
| B = 8 | 33,008 | 111,888 | 178,321 |
| B = 10 (Stage A records) | 41,260 | 136,644 | 203,077 |
| B = 30 (free) | 122,880 | 381,504 | 447,937 |

- **B = 30** is 30 independent 64 × 64 matrices with no coefficients, not 30 bases ([addendum_sweep.md](../prereg/addendum_sweep.md) §5).
- **Starting scale.** Every arm except B = 10 is rescaled after initialisation, so that each layer's variance of W_r matches the B = 10 model. Per-relation starting scales still differ between the basis path and the free path ([addendum_sweep.md](../prereg/addendum_sweep.md) §5.1).
- **Cost.** Seconds per epoch do not depend on B within about 1%, because every arm forms all 30 matrices ([sweep_feasibility.md](../reports/02-basis-sweep/sweep_feasibility.md)). Fewer parameters did not make training faster here.

## 4. Controls

Controls run with SHARE only ([addendum.md](../prereg/addendum.md) §8, [controls.py](../src/spatial/controls.py)).

| Control | What changes | Seeds |
|---|---|---|
| Cohort shuffle (primary) | Parent endpoints are permuted only among rows with the same timestamp. Every node keeps its number of visible edges at every time. Between 64.6% and 98.3% of endpoints change per foreign key | 0 to 9 |
| Global shuffle (sensitivity) | Parent endpoints are permuted across the whole foreign key. Validation seeds then see about twice as many neighbours ([shuffle_visibility.md](../reports/01-stage-a-rel-trial/shuffle_visibility.md)) | 0 to 4 |
| No edges | Only the seed's own row is used. Each layer reduces to ReLU(W₀h) | 0 to 9 |

The no-edges arm is reported with SHARE's full 203,077 parameters ([stageA_results.md](../reports/01-stage-a-rel-trial/stageA_results.md)), but its relation weights and attention vectors do nothing. The addendum describes the arm as "encoder + head". In code the three W₀ maps are also applied ([common.py](../src/spatial/models/common.py)).

## 5. LightGBM baselines

Source: [addendum.md](../prereg/addendum.md) §10, [baselines.py](../src/spatial/baselines.py). Feature counts are from [baselines.md](../reports/01-stage-a-rel-trial/baselines.md).

| Baseline | Features | Input |
|---|---|---|
| Snapshot | 18 | The `studies` row's own columns and its age at the seed time |
| Snapshot + aggregates | 46 | Adds, for each of the 10 edge types into `studies`, the neighbour count and the mean and SD of each numeric column, over every visible one-hop neighbour |

| Setting | Value |
|---|---|
| Learning rate, leaves, minimum rows per leaf | 0.05, 31, 20 |
| Feature fraction, bagging fraction, bagging frequency | 0.8, 0.8, 1 |
| L2 penalty, `max_cat_to_onehot` | 1.0, 4 |
| Trees | At most 2,000, stopping after 50 rounds without improvement on validation |
| Objective | Binary cross-entropy (study-outcome), L1 (study-adverse) |
| Seeds | 0 to 9. The seed changes only the bagging and feature draws |

Model size (number of trees or leaves in the locked runs): not in repo.

The baselines are not matched to the graph models in information. The aggregates use every visible one-hop neighbour, while the graph models sample at most 10 per edge type but reach three hops.

## 6. Training

The settings are identical for every graph model, and no model was tuned. Source: [addendum.md](../prereg/addendum.md) §5, §6 and §9, [train.py](../src/spatial/train.py).

| Setting | Value |
|---|---|
| Optimiser | AdamW, learning rate 1e-3, weight decay 1e-4 |
| Gradient-norm clip | 1.0 |
| Loss | Binary cross-entropy with logits (study-outcome), L1 (study-adverse) |
| Epochs | At most 50, stopping after 4 epochs without improvement on validation |
| Checkpoint | The epoch with the best validation metric |
| Batch size | 512 training seeds |
| Sampler | At most 10 neighbours per hop and per incoming edge type, uniform without replacement |
| Hardware | CPU, 8 torch threads, deterministic algorithms |
| Seeds | 0 to 9 for every arm except the global shuffle. One fresh process per fit |

**What the seed controls.** Seed s sets initialisation, the order of training rows and the neighbour sampling. Validation subgraphs use seed 10,000 + s, test subgraphs 20,000 + s, and shuffles 2,026 + s ([addendum.md](../prereg/addendum.md) §6).

**Fits.** Stage A has 150 graph fits and 40 LightGBM fits ([addendum.md](../prereg/addendum.md) §11). The sweep has 100 new fits and reuses 20 ([addendum_sweep.md](../prereg/addendum_sweep.md) §7). No Stage A graph fit reached the 50-epoch cap ([stageA_run_notes.md](../reports/01-stage-a-rel-trial/stageA_run_notes.md)).

## 7. What the results say about the design

- One attention vector pair for all relations gave results equivalent to one pair per relation, within δ, on both tasks. [tested]
- SHARE and RGCN were not separated on either task. This is a null result and does not show that they are the same.
- On study-outcome, one basis matrix was equivalent to 30 free matrices within δ. [tested] On study-adverse the sweep did not separate the arms.
- The relation-blind GAT was not clearly separated from SHARE on either task in unadjusted, exploratory intervals. Per-table input maps may already carry the relation's identity. [hypothesis]

Results are in [stageA_results.md](../reports/01-stage-a-rel-trial/stageA_results.md) and the [sweep page](02-basis-sweep/README.md).
