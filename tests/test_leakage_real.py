"""Leakage test on real rel-trial seeds (Phase 2.4): 200 validation seeds per chosen task.
Every sampled node and edge must have timestamp <= its seed's time. Slow (loads the data)."""
import numpy as np
import pytest

from spatial.controls import shuffle_graph
from spatial.data import STAGE_A_TASKS, load_dataset, load_task, seed_arrays
from spatial.graph import build_graph
from spatial.sampling import PLACEHOLDER_FANOUT, TemporalNeighborSampler

N_SEEDS = 200


@pytest.fixture(scope="module")
def ctx():
    ds = load_dataset()
    tasks = {n: load_task(ds, n) for n in STAGE_A_TASKS}
    # Neither task removes columns, so both see the same database.
    assert all(not t.remove_columns for t in tasks.values())
    db = tasks[STAGE_A_TASKS[0]].get_db()
    g = build_graph(db)
    g_glob, stats_glob = shuffle_graph(g, run_seed=0)
    g_coh, stats_coh = shuffle_graph(g, run_seed=0, cohort=True)
    return ({"real": g, "shuffled_global": g_glob, "shuffled_cohort": g_coh}, tasks,
            {"shuffled_global": stats_glob, "shuffled_cohort": stats_coh})


def check_subgraph(g, sub):
    n_nodes = n_edges = 0
    t_of = sub.seed_time
    for nt, ids in sub.node_gid.items():
        assert (g.node_time[nt][ids] <= t_of[sub.node_seed[nt]]).all(), nt
        n_nodes += len(ids)
    for et, eids in sub.edge_eid.items():
        dst_seed = sub.node_seed[et[2]][sub.edge_dst[et]]
        assert (g.edge_time[et][eids] <= t_of[dst_seed]).all(), et
        # endpoints in the subgraph are the true endpoints of the edge
        assert (sub.node_gid[et[0]][sub.edge_src[et]] == g.edge_src[et][eids]).all()
        assert (sub.node_gid[et[2]][sub.edge_dst[et]] == g.edge_dst[et][eids]).all()
        n_edges += len(eids)
    return n_nodes, n_edges


@pytest.mark.parametrize("task_name", STAGE_A_TASKS)
@pytest.mark.parametrize("graph_kind", ["real", "shuffled_global", "shuffled_cohort"])
def test_real_val_seeds_no_future(ctx, task_name, graph_kind):
    graphs, tasks, _ = ctx
    g = graphs[graph_kind]
    ids, times, _ = seed_arrays(g, tasks[task_name], "val")
    pick = np.random.default_rng(0).choice(len(ids), size=min(N_SEEDS, len(ids)), replace=False)
    sub = TemporalNeighborSampler(g, PLACEHOLDER_FANOUT).sample(
        tasks[task_name].entity_table, ids[pick], times[pick], np.random.default_rng(0))
    n_nodes, n_edges = check_subgraph(g, sub)
    used = [et for et, e in sub.edge_eid.items() if len(e)]
    print(f"\n{task_name} [{graph_kind}]: {len(pick)} val seeds, {n_nodes} sampled nodes, {n_edges} sampled edges, "
          f"{len(used)} of {len(g.edge_types)} edge types used; all timestamps <= seed time")
    assert n_edges > 0


@pytest.mark.parametrize("kind", ["shuffled_global", "shuffled_cohort"])
def test_real_shuffle_preserves_degrees_counts_and_changes_half(ctx, kind):
    from test_controls import check_cohort, check_shuffle
    graphs, _, all_stats = ctx
    stats = all_stats[kind]
    check_shuffle(graphs["real"], graphs[kind], stats)
    if kind == "shuffled_cohort":
        check_cohort(graphs["real"], graphs[kind])
    print(f"\n[{kind}]")
    for s_ in stats:
        print(f"shuffle {s_['relation']}: edges {s_['n_edges']:,}, endpoints changed {s_['pct_endpoint_changed']:.2f}%, "
              f"degrees identical {s_['degree_distribution_identical']}, expected unchanged if random {s_['expected_pct_unchanged_if_random']:.2f}%")
