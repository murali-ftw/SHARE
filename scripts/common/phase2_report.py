"""Build the graph and features for the Stage A tasks; write reports/common/graph.md and features.md."""
import sys, time, resource
sys.path.insert(0, "src")
import numpy as np
from spatial.data import STAGE_A_TASKS, load_dataset
from spatial.graph import build_graph
from spatial.features import build_features, VOCAB_CAP, CAT_MAX_UNIQUE, CAT_MAX_UNIQUE_RATIO, CLIP

t0 = time.time(); ds = load_dataset(); task = ds.load_task(STAGE_A_TASKS[0]); db = task.get_db(); t_db = time.time() - t0
t1 = time.time(); g = build_graph(db); t_g = time.time() - t1
t2 = time.time(); feats = build_features(db, ds.val_timestamp); t_f = time.time() - t2
rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30
L = ["# Graph (Phase 2, 2026-12-22)\n",
     f"Built by `spatial.graph.build_graph` from `task.get_db()` of {STAGE_A_TASKS[0]} (same database as {STAGE_A_TASKS[1]}: neither task removes columns). "
     f"The database is cut at the test timestamp {ds.test_timestamp.date()} by RelBench.\n",
     f"Load {t_db:.0f} s, graph build {t_g:.0f} s, feature build {t_f:.0f} s; peak RSS of the process {rss:.1f} GB.\n",
     "## Nodes\n", "| Node type | Nodes | Time | Num. feats (incl. indicators, age) | Cat. feats |", "|---|---|---|---|---|"]
for n in g.node_types:
    tf = feats[n]
    L.append(f"| {n} | {g.num_nodes[n]:,} | {'static (t0)' if g.static[n] else 'row time'} | {tf.num_dim} | {len(tf.cat_cols)} |")
L += [f"\nTotal nodes: {sum(g.num_nodes.values()):,}. t0 (earliest time, given to static rows) = {np.datetime64(g.t0, 's')}.\n",
      f"Static tables: {', '.join(n for n in g.node_types if g.static[n])}.\n",
      "## Directed edge types\n", "| # | Edge type (src, relation, dst) | Edges | FK rows dropped (null or missing parent) |", "|---|---|---|---|"]
for i, et in enumerate(g.edge_types, 1):
    c, col, p = g.fkey_of[et]
    L.append(f"| {i} | ({et[0]}, {et[1]}, {et[2]}) | {g.num_edges(et):,} | {g.dropped_fk_rows[(c, col)]:,} |")
L += [f"\nDirected edge types: {len(g.edge_types)}. Edges per direction: {sum(g.num_edges(et) for et in g.edge_types)//2:,} (each also present reversed).\n",
      "## Time rule\n",
      "Node time = the row's time column (static tables: t0). Edge time = the child row's time, for both directions. "
      "A sampled edge is eligible for a seed at time t only if edge time <= t and its source node's time <= t; the limit is t at every hop. "
      "Sampler: `spatial.sampling.TemporalNeighborSampler`, fanout per hop and incoming edge type, uniform without replacement (Floyd), seeded numpy Generator, disjoint tree per seed. "
      "Feasibility placeholder fanout [10, 10].\n",
      "## Tests\n", "PLACEHOLDER_TESTS\n"]
open("reports/common/graph.md", "w").write("\n".join(L) + "\n")
F = ["# Feature encoder (Phase 2, 2026-12-22)\n",
     "One encoder, `spatial.features`, used unchanged by every model. Fit on train rows only: rows whose time is before val_timestamp "
     f"({ds.val_timestamp.date()}); all rows of static tables.\n",
     "## Rules\n",
     "- Primary keys, foreign keys and the time column are not features.",
     f"- Numeric columns (int, float, bool dtype): standardised with the train-row mean and population std (std 0 or undefined becomes 1), clipped to [-{CLIP:g}, {CLIP:g}]. Missing values become 0 (the train mean) and every numeric column gets a 0/1 missing indicator.",
     f"- String columns: categorical if, on train rows, 1 <= number of distinct values <= {CAT_MAX_UNIQUE} and distinct <= {CAT_MAX_UNIQUE_RATIO} x non-null count; otherwise treated as text and dropped. Columns with no non-null train value are dropped.",
     f"- Categorical vocabulary: the {VOCAB_CAP} most frequent train values. Code 0 = missing, 1 = other (outside the vocabulary), 2..{VOCAB_CAP+1} = vocabulary. Each column has a learned embedding (dim = hidden size).",
     "- Time: for tables with a time column, one feature age = (seed time - row time) in years / 10, computed per sampled node against the seed it was sampled for. Static tables have no age.",
     "- No pretrained text encoder. Text columns are dropped.",
     "- Encoder module (`FeatureEncoder`): per node type, Linear(numeric + indicators + age -> hidden, no bias) + sum of categorical embeddings + a learned per-type bias vector. A node type with no features gets only the bias.\n",
     "## Columns per table\n", "| Table | Numeric | Categorical (vocab size) | Dropped as text | Dropped (empty) |", "|---|---|---|---|---|"]
for n in g.node_types:
    tf = feats[n]
    F.append(f"| {n} | {', '.join(tf.num_cols) or '-'} | {', '.join(f'{c} ({len(tf.vocab[c])})' for c in tf.cat_cols) or '-'} | {', '.join(tf.dropped_text) or '-'} | {', '.join(tf.dropped_empty) or '-'} |")
F.append("\nThe same as-of rule serves the tabular baselines (Phase 5): the entity's own row with its age relative to the seed time, plus neighbour aggregates over rows with time <= t.")
open("reports/common/features.md", "w").write("\n".join(F) + "\n")
print(f"load {t_db:.0f}s graph {t_g:.0f}s feats {t_f:.0f}s rss {rss:.1f}GB nodes {sum(g.num_nodes.values())} ets {len(g.edge_types)}")
