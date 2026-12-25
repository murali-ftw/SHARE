"""What each shuffle does to the Olist graph. STRUCTURE ONLY: train and validation seeds, no label, no model.

    PYTHONPATH=src .venv/bin/python scripts/07-olist/olist_shuffle_check.py      # -> docs/07-olist/shuffle.md

1. Share of edges whose parent changes, per relation (floor 50%).
2. Share of seeds that see at least one earlier order, at least one earlier visible review, and at least one item.
   "See" is exact: some path of at most 5 hops exists whose rows are all visible at the seed's t (the sampler's rule),
   with no fanout limit. `first_visible` finds, for every node, the earliest t at which such a path exists.
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from spatial import olist_data as D
from spatial.graph import build_graph

ROOT = Path(__file__).resolve().parents[2]
DEPTH = 5
SHUFFLES = {"day cohort": lambda g, s: D.shuffle_graph(g, s, cohort=True), "own edges kept": D.shuffle_own_kept,
            "global": D.shuffle_graph}
SEEDS = {k: range(5) for k in SHUFFLES}
NEVER = np.iinfo(np.int64).max


def first_visible(g, target: str, depth: int = DEPTH) -> np.ndarray:
    """For every order x: the smallest t at which a `target` row other than x itself, dated before t (orders) or at or
    before t (reviews), is reachable from x in at most `depth` hops through rows visible at t. NEVER if none is.
    Keeps the two best (time, target row) pairs with different rows per node, so that x itself can be left out."""
    start = {nt: np.full((n, 2), NEVER) for nt, n in g.num_nodes.items()}
    owner = {nt: np.full((n, 2), -1) for nt, n in g.num_nodes.items()}
    start[target][:, 0] = g.node_time[target] + (target == "orders")  # an earlier order is strictly earlier
    owner[target][:, 0] = np.arange(g.num_nodes[target])
    best, who = start, owner
    for _ in range(depth):
        new_best, new_who = {}, {}
        for nt, n in g.num_nodes.items():
            node, time, row = [np.repeat(np.arange(n), 2)], [start[nt].ravel()], [owner[nt].ravel()]
            for et in g.in_types(nt):
                src, dst = g.edge_src[et], g.edge_dst[et]
                seen = np.maximum(g.edge_time[et], g.node_time[et[0]][src])
                node.append(np.repeat(dst, 2))
                time.append(np.maximum(best[et[0]][src], seen[:, None]).ravel())
                row.append(who[et[0]][src].ravel())
            new_best[nt], new_who[nt] = _two_best(n, *map(np.concatenate, (node, time, row)))
        best, who = new_best, new_who
    b, w = best["orders"], who["orders"]
    if target != "orders":
        return b[:, 0]
    return np.where(w[:, 0] == np.arange(len(w)), b[:, 1], b[:, 0])


def _two_best(n, node, time, row):
    ok = time < NEVER
    node, time, row = node[ok], time[ok], row[ok]
    o = np.lexsort((row, time, node))
    node, time, row = node[o], time[o], row[o]
    best, who = np.full((n, 2), NEVER), np.full((n, 2), -1)
    first = np.r_[True, node[1:] != node[:-1]] if len(node) else np.zeros(0, bool)
    best[node[first], 0], who[node[first], 0] = time[first], row[first]
    rest = row != who[node, 0]
    node, time, row = node[rest], time[rest], row[rest]
    first = np.r_[True, node[1:] != node[:-1]] if len(node) else np.zeros(0, bool)
    best[node[first], 1], who[node[first], 1] = time[first], row[first]
    return best, who


def seed_sets() -> dict:
    """Orders of either task, by split. The label column is not used."""
    ds, out = D.load_dataset(), {}
    for sp in ("train", "val"):
        out[sp] = np.unique(np.concatenate([D.load_task(ds, t).get_table(sp).df.order_id for t in D.OLIST_TASKS]))
    return out


def measure(job):
    kind, seed = job
    g, stats = build_graph(D.get_database()), None
    if kind != "real":
        g, stats = SHUFFLES[kind](g, seed)
    t = g.node_time["orders"]
    item = np.full(len(t), NEVER)
    et = ("order_items", "f2p_order_id", "orders")
    np.minimum.at(item, g.edge_dst[et], g.edge_time[et])
    see = {"order": first_visible(g, "orders") <= t, "review": first_visible(g, "reviews") <= t, "item": item <= t}
    share = {(k, sp): float(v[ids].mean()) for k, v in see.items() for sp, ids in seed_sets().items()}
    return kind, seed, share, stats and {s["relation"]: s["pct_endpoint_changed"] for s in stats}


def main():
    jobs = [("real", 0)] + [(k, s) for k, seeds in SEEDS.items() for s in seeds]
    with ProcessPoolExecutor(4) as ex:
        res = list(ex.map(measure, jobs))
    by = {k: [r for r in res if r[0] == k] for k in ("real", *SEEDS)}
    n = {sp: len(v) for sp, v in seed_sets().items()}
    out = ["# Shuffle check (Olist, structure only)", "",
           "Written by `scripts/07-olist/olist_shuffle_check.py`. No label and no model. Shuffles: `spatial.olist_data."
           "shuffle_graph`, run seeds 0-4. The day-cohort shuffle permutes parents among edge rows of the same calendar day; "
           "\"Own edges kept\" is the day-cohort shuffle of the same run seed with the order-item and order-payment edges left real "
           "(sensitivity arm). The global shuffle permutes over all edge rows.", "", "## Edges changed per relation", "",
           "Minimum to maximum over the five run seeds. Floor: 50% in every shuffled relation, enforced in code.", "",
           "| Relation | Day cohort | Own edges kept | Global |", "|---|---|---|---|"]
    rng = lambda v, f: f"{min(v):{f}}" if f"{min(v):{f}}" == f"{max(v):{f}}" else f"{min(v):{f}} to {max(v):{f}}"
    for rel in by["global"][0][3]:
        out.append(f"| {rel} | " + " | ".join(rng([r[3][rel] for r in by[k]], ".1f") + "%" for k in SEEDS) + " |")
    out += ["", "## What a seed can see", "",
            f"Share of seeds, train ({n['train']:,}) and validation ({n['val']:,}). Seeds are the orders of O1 or O2. Shuffled "
            "columns: mean over run seeds 0-4 (minimum to maximum).", "",
            "| At least one | Split | Real | Day cohort | Own edges kept | Global |", "|---|---|---|---|---|---|"]
    names = {"order": "earlier order", "review": "earlier visible review", "item": "item directly on the order"}
    for k, label in names.items():
        for sp in n:
            cells = [f"{by['real'][0][2][k, sp]:.2%}"]
            for kind in SEEDS:
                v = [r[2][k, sp] for r in by[kind]]
                cells.append(f"{np.mean(v):.2%} ({rng(v, '.2%')})")
            out.append(f"| {label} | {sp} | " + " | ".join(cells) + " |")
    out += ["", f"- A seed sees a row if a path of at most {DEPTH} hops leads to it and every row on the path is visible at the "
            "seed's purchase time. No fanout limit, so a sampled tree can see less.",
            "- An earlier order is another order placed strictly before the seed. Paths may go through sellers, products, "
            "categories and zip prefixes, so the real-graph share is not comparable with the 96.49% in `audit.md`, which "
            "used sellers, products and `customer_unique_id` over all orders.",
            "- The last rows show the side effect of a shuffle: an item keeps its own time, so an order that receives an item "
            "dated later than its purchase cannot see it.", ""]
    (ROOT / "docs/07-olist/shuffle.md").write_text("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    main()
