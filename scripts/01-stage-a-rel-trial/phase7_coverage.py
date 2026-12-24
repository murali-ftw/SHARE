"""Edge-type coverage at 2, 3, 4 hops from the seed table, and edges visible per edge type at the
validation seed times. Validation seeds only; no labels used. Writes reports/01-stage-a-rel-trial/coverage.md.
Depth rule (fixed before this script was run): the smallest number of hops at which every edge type
with at least one edge visible at the validation seed time is reachable from the seed table."""
import sys; sys.path.insert(0, "src")
import numpy as np
from spatial.data import STAGE_A_TASKS, load_dataset, load_task, seed_arrays
from spatial.graph import build_graph
from spatial.sampling import TemporalNeighborSampler

ds = load_dataset(); tasks = {n: load_task(ds, n) for n in STAGE_A_TASKS}
g = build_graph(tasks[STAGE_A_TASKS[0]].get_db())
seed_type = tasks[STAGE_A_TASKS[0]].entity_table
assert all(t.entity_table == seed_type for t in tasks.values())

# schema-level: edge types usable at hop k (destination type in the frontier of hop k-1)
first_hop, frontier, seen_types = {}, {seed_type}, set()
for k in range(1, 5):
    usable = [et for et in g.edge_types if et[2] in frontier]
    for et in usable:
        first_hop.setdefault(et, k)
    frontier = {et[0] for et in usable}

val = {}
for tn, task in tasks.items():
    ids, t, _ = seed_arrays(g, task, "val")
    val[tn] = (ids, t)
val_times = sorted({int(x) for _, t in val.values() for x in np.unique(t)})
L = ["# Edge-type coverage by depth (Phase 7 prep, 2026-12-22)\n",
     "Validation seeds only; no labels read. Graph: real edges.\n",
     "**Depth rule, fixed before this report was computed:** the model depth (layers = sampled hops, fanout 10 per hop) is the smallest number of hops at which every edge type that has at least one edge visible at the validation seed time is reachable from the seed table. Validation accuracy plays no part.\n",
     f"Seed table: `{seed_type}` (both tasks). Validation seed times: {', '.join(str(np.datetime64(x, 's'))[:10] for x in val_times)}.\n",
     "## Edge types: first reachable hop and edges visible at the validation seed time\n",
     "Visible = edge time <= t and source node time <= t (the sampler's rule), counted over the whole graph at the validation seed time t.\n",
     "| # | Edge type (src, relation, dst) | First reachable at hop | Edges visible at val time | Edges in graph |",
     "|---|---|---|---|---|"]
tv = max(val_times)
visible = {}
for i, et in enumerate(sorted(g.edge_types, key=lambda e: (first_hop.get(e, 9), e)), 1):
    ft = np.maximum(g.edge_time[et], g.node_time[et[0]][g.edge_src[et]])
    visible[et] = int((ft <= tv).sum())
    L.append(f"| {i} | ({et[0]}, {et[1]}, {et[2]}) | {first_hop.get(et, '> 4')} | {visible[et]:,} | {g.num_edges(et):,} |")
need = {et for et, v in visible.items() if v > 0}
L.append("\n| Depth | Edge types reachable (schema) | of which with visible edges | Visible edge types not yet reachable |")
L.append("|---|---|---|---|")
for d in (2, 3, 4):
    reach = {et for et, k in first_hop.items() if k <= d}
    miss = sorted(need - reach)
    L.append(f"| {d} | {len(reach)} of {len(g.edge_types)} | {len(reach & need)} of {len(need)} | {', '.join(f'{e[0]}.{e[1]}' for e in miss) or 'none'} |")
depth = min(d for d in range(1, 5) if need <= {et for et, k in first_hop.items() if k <= d})
L.append(f"\n**Depth by the rule: {depth}.**\n")

L.append("## Edges sampled per edge type from validation seeds (fanout 10 per hop)\n")
L.append("500 validation seeds per task (drawn with seed 0), sampled at depth 2, 3 and 4; numbers are sampled edges per seed (mean). '-' = none sampled.\n")
counts = {}
for tn, (ids, t) in val.items():
    pick = np.random.default_rng(0).choice(len(ids), min(500, len(ids)), replace=False)
    for d in (2, 3, 4):
        sub = TemporalNeighborSampler(g, [10] * d).sample(seed_type, ids[pick], t[pick], np.random.default_rng(0))
        counts[(tn, d)] = {et: len(v) / len(pick) for et, v in sub.edge_eid.items()}
        counts[(tn, d, "nodes")] = sum(len(v) for v in sub.node_gid.values()) / len(pick)
hdr = " | ".join(f"{tn} d{d}" for tn in STAGE_A_TASKS for d in (2, 3, 4))
L += [f"| Edge type | {hdr} |", "|---|" + "---|" * 6]
for et in sorted(g.edge_types, key=lambda e: (first_hop.get(e, 9), e)):
    L.append(f"| ({et[0]}, {et[1]}, {et[2]}) | " + " | ".join(
        (f"{counts[(tn, d)][et]:.1f}" if counts[(tn, d)][et] > 0 else "-") for tn in STAGE_A_TASKS for d in (2, 3, 4)) + " |")
L.append("| **edge types with sampled edges** | " + " | ".join(str(sum(v > 0 for v in counts[(tn, d)].values())) for tn in STAGE_A_TASKS for d in (2, 3, 4)) + " |")
L.append("| **sampled nodes per seed** | " + " | ".join(f"{counts[(tn, d, 'nodes')]:.0f}" for tn in STAGE_A_TASKS for d in (2, 3, 4)) + " |")
open("reports/01-stage-a-rel-trial/coverage.md", "w").write("\n".join(L) + "\n")
print("depth", depth)
