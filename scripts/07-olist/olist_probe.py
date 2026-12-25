"""Olist subgraph and memory probe: TRAIN SEEDS ONLY. No label is used, no optimiser step is taken, no test seed is read.

    PYTHONPATH=src .venv/bin/python scripts/07-olist/olist_probe.py        # all settings -> docs/07-olist/probe.md

Each setting (depth 3 and 5 x the fanout candidates of addendum_aw.md 13.4) runs in a fresh process:
1. one batch of 512 seeds: sample, collate, forward and backward of an untrained SHARE model (hidden 64, B = 10,
   edge-wise layer) on the sum of its outputs. Peak RSS is the whole process's, polled every 5 ms during the batch.
2. sampling only, 8 batches of 512: nodes per seed, and whether a seed's tree holds at least one review.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CANDIDATES = ([10, 10, 10], [10, 5, 5], [5, 5, 5], [10, 5, 3], [5, 3, 3])  # addendum_aw.md section 13 item 4
DEPTHS = (3, 5)
BATCH, N_BATCHES = 512, 8


def one(fanouts: list[int]) -> dict:
    import psutil
    import torch

    import spatial.train as T
    from spatial import aw_layers, olist_data
    from spatial.features import build_features
    from spatial.graph import build_graph
    from spatial.models import build
    from spatial.sampling import TemporalNeighborSampler, collate

    aw_layers.install("edgewise")
    torch.set_num_threads(T.SETTINGS["torch_threads"])
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(0)
    db = olist_data.get_database()
    g = build_graph(db)
    feats = build_features(db, olist_data.VAL_START)
    t = g.node_time["orders"]
    train = np.nonzero(t < olist_data.VAL_START.timestamp())[0]
    seeds = np.random.default_rng(0).permutation(train)[:BATCH * N_BATCHES].reshape(N_BATCHES, BATCH)
    sampler = TemporalNeighborSampler(g, fanouts)
    model = build("share", feats, g.edge_types, hidden=64, n_layers=len(fanouts), n_bases=10)
    rng = np.random.default_rng(0)
    before = psutil.Process(os.getpid()).memory_info().rss / 2**30
    a = time.time()
    with T.PeakRSS(every=0.005) as mem:
        batch = collate(sampler.sample("orders", seeds[0], t[seeds[0]], rng), feats, g)
        model(batch).sum().backward()
    seconds = time.time() - a
    del batch
    nodes, review = [], []
    for ids in seeds:
        sub = sampler.sample("orders", ids, t[ids], rng)
        nodes.append(sum(np.bincount(s, minlength=BATCH) for s in sub.node_seed.values()))
        review.append(np.bincount(sub.node_seed["reviews"], minlength=BATCH) > 0)
    nodes, review = np.concatenate(nodes), np.concatenate(review)
    return dict(fanouts=fanouts, mean=float(nodes.mean()), p99=float(np.percentile(nodes, 99)), max=int(nodes.max()),
                rss_before=before, rss_peak=mem.gb, seconds=seconds, reach=float(review.mean()), n=len(nodes))


def main():
    rows = []
    for depth in DEPTHS:
        for c in CANDIDATES:
            f = c + [c[-1]] * (depth - len(c))
            r = subprocess.run([sys.executable, "-W", "ignore", __file__, "one", json.dumps(f)], capture_output=True,
                               text=True, env={**os.environ, "PYTHONPATH": str(ROOT / "src")})
            if r.returncode:
                sys.exit(r.stderr)
            rows.append(json.loads(r.stdout.splitlines()[-1]))
            print(rows[-1], flush=True)
    out = ["# Subgraph and memory probe (Olist, train seeds only)", "",
           "Written by `scripts/07-olist/olist_probe.py`. Seeds: orders purchased before 2018-04-01, drawn at random (rng seed "
           "0). No label, no optimiser step, no fit, no validation or test seed. CPU, 8 torch threads.", "",
           "Candidates are those of `prereg/addendum_aw.md` section 13 item 4. They have three hops; for depth 5 the last "
           "value is repeated.", "",
           "| Depth | Fanout | Nodes per seed, mean | p99 | Max | Peak RSS, one batch of 512 (GB) | RSS before the batch (GB) | "
           "Seconds, one batch | Seeds that reach >= 1 earlier review |", "|---|---|---|---|---|---|---|---|---|"]
    out += [f"| {len(r['fanouts'])} | {r['fanouts']} | {r['mean']:,.0f} | {r['p99']:,.0f} | {r['max']:,} | {r['rss_peak']:.2f} | "
            f"{r['rss_before']:.2f} | {r['seconds']:.2f} | {r['reach']:.1%} |" for r in rows]
    out += ["", f"- **Nodes and reach:** {rows[0]['n']:,} seeds per row. Nodes count repeats, because the sampler builds a tree "
            "per seed and does not merge nodes.",
            "- **Peak RSS:** the whole process, for sample + collate + forward + backward of an untrained SHARE model (edge-wise "
            "layer, hidden 64, B = 10). Other encoders were not measured.",
            "- **Seconds:** the first batch of a process, so it includes warm-up. It is not a timing estimate for a fit.",
            "- **Reach:** a review sits next to its order only, and an order's own reviews are never visible. The shortest path "
            "to another order's review is 5 hops (order, item, seller, item, order, review), so depths 3 and 4 give 0% by "
            "construction.", ""]
    (ROOT / "docs/07-olist/probe.md").write_text("\n".join(out))


if __name__ == "__main__":
    if sys.argv[1:2] == ["one"]:
        print(json.dumps(one(json.loads(sys.argv[2]))))
    else:
        main()
