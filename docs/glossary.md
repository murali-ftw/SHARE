# Glossary

| Term | Meaning |
|---|---|
| Addendum | A pre-registration file in `prereg/` that fixes the design and analysis before any test number exists |
| Arm | One model in one mode, for example SHARE on real edges |
| ARGAT | The RGAT variant used here: the attention softmax runs over all incoming neighbours, across relations |
| B | Number of shared basis matrices from which per-relation weights are built |
| B = 30 | One free 64 × 64 matrix per directed edge type, with no basis |
| Cohort shuffle | Control graph: parent endpoints are permuted only among rows with the same timestamp, so every node keeps its number of visible edges at every time |
| Code commit | The commit pinned in an addendum. A locked runner starts only if nothing outside `prereg/` has changed since |
| δ (delta) | Equivalence margin: 0.01 ROC-AUC for study-outcome, 0.002 NMAE for study-adverse |
| Depth | Number of graph layers, equal to the number of sampled hops |
| "difference" | Label: both Holm-adjusted p-values are below 0.05 and both estimates have the same sign |
| Directed edge type | One foreign key in one direction. 15 foreign keys give 30 |
| Entity bootstrap | Resampling of test rows, with the same rows used for both arms |
| "equivalent" | Label: both 90% intervals lie strictly inside ±δ |
| f2p, rev_f2p | Edge from child row to parent row, and its reverse |
| Fanout | Largest number of neighbours sampled per hop and per incoming edge type |
| G1, G2, G3 | Gates passed before the lock: dataset size, cost, and whether the graph matters |
| Global shuffle | Sensitivity control: parent endpoints permuted across the whole foreign key. It does not keep visible neighbourhood sizes |
| Holm | Step-down correction for several comparisons, applied within a task |
| Lock | `prereg/LOCK` or `prereg/LOCK_sweep`: holds the sha256 of the addendum. The code refuses to read the test split without it |
| NMAE | Mean absolute error divided by the SD of the training labels |
| "no detectable difference" | Label: neither of the other two. It does not mean the arms are the same |
| Relation-blind | Does not use the edge type |
| Seed (run) | Random seed of a fit, 0 to 9 |
| Seed (node) | The `studies` row that a prediction is made for, at its seed time |
| Snapshot | The `studies` row's own features at the seed time |

Definitions follow [addendum.md](../prereg/addendum.md) §5 to §12 and [addendum_sweep.md](../prereg/addendum_sweep.md) §5.
