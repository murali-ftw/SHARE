"""Neighbours visible at seed time into the seed's `studies` node, real vs shuffled graph
(train and val seeds only). Writes reports/01-stage-a-rel-trial/shuffle_visibility.md."""
import sys; sys.path.insert(0, "src")
import numpy as np
from spatial.controls import shuffle_graph
from spatial.data import STAGE_A_TASKS, load_dataset, load_task, seed_arrays
from spatial.graph import build_graph
from spatial.sampling import TemporalNeighborSampler

ds = load_dataset(); tasks = {n: load_task(ds, n) for n in STAGE_A_TASKS}
g = build_graph(tasks[STAGE_A_TASKS[0]].get_db()); g2, _ = shuffle_graph(g, 0)
L = ["# Neighbours visible at seed time: real vs shuffled graph (Phase 3, 2026-12-22)\n",
     "Mean number of eligible incoming edges (edge time and source node time <= seed time) into the seed `studies` node, per edge type, "
     "for 2,000 seeds drawn with seed 0 from each split. Shuffle: run seed 0 (shuffle seed 2026). Train and validation seeds only.\n"]
for tn in STAGE_A_TASKS:
    for split in ("train", "val"):
        ids, t, _ = seed_arrays(g, tasks[tn], split)
        pick = np.random.default_rng(0).choice(len(ids), min(2000, len(ids)), replace=False)
        L += [f"## {tn}, {split} ({len(pick):,} seeds)\n", "| Edge type into studies | Real | Shuffled |", "|---|---|---|"]
        tr = ts = 0
        for et in g.in_types("studies"):
            a = TemporalNeighborSampler(g, [1])._eligible_count(et, ids[pick], t[pick]).mean()
            b = TemporalNeighborSampler(g2, [1])._eligible_count(et, ids[pick], t[pick]).mean()
            tr += a; ts += b
            L.append(f"| {et[0]} | {a:.2f} | {b:.2f} |")
        L.append(f"| **all** | **{tr:.2f}** | **{ts:.2f}** |\n")
L.append("Reading: the shuffle (as specified: per-FK permutation of parent endpoints on the full graph, timestamps kept on the edge rows) preserves every node's degree on the full graph, "
         "but not the number of neighbours visible at a given seed time. A child row keeps its own date while moving to a random parent, so a study can receive rows dated before the seed time that belonged to other studies, including rows of tables (outcomes, outcome_analyses, reported_event_totals, drop_withdrawals) that a real study at that time does not yet have. "
         "Real and shuffled subgraphs therefore differ in size and in which tables appear, not only in which neighbours are connected. "
         "The ported Temporal-SHARE `permute_relations` has a `cohort` option (permute only within groups of rows with the same entry time) that would keep visible degrees equal at chosen snapshots; it is not used, because the prompt fixes the shuffle as above. This is reported for the user's decision.")
open("reports/01-stage-a-rel-trial/shuffle_visibility.md", "w").write("\n".join(L) + "\n")
print("\n".join(L))
