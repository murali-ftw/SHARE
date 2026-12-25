"""Olist timing probe for the GPU MACHINE. Prints seconds and peak GPU memory only.

    OLIST_DATA=<folder with the 9 CSVs> PYTHONPATH=src python scripts/07-olist/olist_timing.py [--task O2]

SHARE, real edges, depth 5, fanouts [10,5,3,3,3] and [5,3,3,3,3], each in a fresh process: 2 training epochs on every
train seed with the frozen settings of spatial.train, then one pass over the validation seeds whose predictions are
discarded. Training needs a loss for its gradient; it is never read back, printed or stored, and no metric is computed.
Validation labels are not used and no test row is read. The model is thrown away. The device setup (memory limit 0.75
first) and the model on the GPU are those of the real fits, spatial.olist_device.
"""
import argparse
import json
import subprocess
import sys
import time

FANOUTS = ([10, 5, 3, 3, 3], [5, 3, 3, 3, 3])
EPOCHS = 2


def one(task_name: str, fanouts: list[int]) -> dict:
    from spatial import olist_device
    dev = olist_device.setup("cuda")  # sets the memory limit; must stay before every other use of torch
    import numpy as np
    import torch

    import spatial.train as T
    from spatial import aw_layers, olist_data, olist_pin
    from spatial.data import labels, seed_arrays
    from spatial.features import build_features
    from spatial.graph import build_graph
    from spatial.models import build
    from spatial.sampling import TemporalNeighborSampler, collate

    olist_pin.check()
    aw_layers.install("edgewise")
    S = T.SETTINGS
    torch.set_num_threads(S["torch_threads"])
    torch.manual_seed(0)
    ds = olist_data.load_dataset()
    task = olist_data.load_task(ds, task_name)
    db = task.get_db()
    g = build_graph(db)
    feats = build_features(db, ds.val_timestamp)
    ids_tr, t_tr, df_tr = seed_arrays(g, task, "train")
    ids_va, t_va, _ = seed_arrays(g, task, "val")
    y = torch.from_numpy(labels(task, df_tr))
    sampler = TemporalNeighborSampler(g, fanouts)
    model = olist_device.place(build("share", feats, g.edge_types, hidden=S["hidden"], n_layers=len(fanouts),
                                     n_bases=S["n_bases"]), dev)
    opt = torch.optim.AdamW(model.parameters(), lr=S["lr"], weight_decay=S["weight_decay"])

    def load(ids, t, rng):
        return collate(sampler.sample("orders", ids, t, rng), feats, g)

    rng = np.random.default_rng(0)
    epoch_s = []
    for _ in range(EPOCHS):
        torch.cuda.synchronize()
        t0 = time.time()
        model.train()
        order = rng.permutation(len(ids_tr))
        for s in range(0, len(order), S["batch_size"]):
            i = order[s:s + S["batch_size"]]
            opt.zero_grad()
            torch.nn.functional.binary_cross_entropy_with_logits(model(load(ids_tr[i], t_tr[i], rng)), y[i]).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), S["clip"])
            opt.step()
        torch.cuda.synchronize()
        epoch_s.append(time.time() - t0)
    t0 = time.time()
    model.eval()
    with torch.no_grad():
        for s in range(0, len(ids_va), S["eval_batch_size"]):
            e = slice(s, s + S["eval_batch_size"])
            model(load(ids_va[e], t_va[e], rng))
    torch.cuda.synchronize()
    return dict(fanouts=fanouts, seconds_per_epoch=[round(x, 1) for x in epoch_s], seconds_per_evaluation=round(time.time() - t0, 1),
                peak_gpu_memory_allocated_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2),
                peak_gpu_memory_reserved_gb=round(torch.cuda.max_memory_reserved() / 2**30, 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="O2", choices=("O1", "O2"))
    ap.add_argument("--one", default=None, help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.one:
        print(json.dumps(one(a.task, json.loads(a.one))), flush=True)
        return 0
    for f in FANOUTS:
        r = subprocess.run([sys.executable, "-W", "ignore", __file__, "--task", a.task, "--one", json.dumps(f)])
        if r.returncode:
            return r.returncode
    return 0


if __name__ == "__main__":
    sys.exit(main())
