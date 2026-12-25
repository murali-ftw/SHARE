"""One-epoch SCG probe on TRAIN seeds only: peak memory and seconds per epoch. One model per process.

    PYTHONPATH=src .venv/bin/python scripts/06-supplygraph/scg_probe.py --model share

The step is spatial.train.fit's training step (full same-day graph, batch 512, depth 3). No validation or test label
is used and no metric is printed. `eval_seconds` times forward passes over 1,760 train seeds of 44 days, the size of
the validation split, so that the cost of a full fit can be estimated.
"""
import argparse
import json
import time

import numpy as np
import torch

import spatial.train as T
from spatial import scg_data, scg_full
from spatial.controls import fanouts_for_mode, graph_for_mode
from spatial.data import seed_arrays
from spatial.features import build_features
from spatial.models import build
from spatial.sampling import collate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="T1", choices=scg_data.SCG_TASKS)
    ap.add_argument("--model", required=True, choices=["share", "rgcn", "rgat", "gat", "sage"])
    ap.add_argument("--mode", default="real", choices=["real", "none"])
    a = ap.parse_args()
    S = dict(T.SETTINGS, **scg_full.settings())
    torch.set_num_threads(S["torch_threads"])
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(0)
    with scg_full.installed(a.task) as task, T.PeakRSS() as mem:
        t0 = time.time()
        db = task.get_db()
        g, _ = graph_for_mode(scg_data.build_graph(db), a.mode, 0)
        feats = build_features(db, task.val_timestamp)
        ids, t, df = seed_arrays(g, task, "train")
        y = torch.from_numpy(T.labels(task, df))
        use_edges = a.mode != "none"
        smp = scg_full.FullDaySampler(g, fanouts_for_mode(a.mode, S["fanouts"]))
        model = build(a.model, feats, g.edge_types, hidden=S["hidden"], n_layers=S["n_layers"], n_bases=S["n_bases"])
        opt = torch.optim.AdamW(model.parameters(), lr=S["lr"], weight_decay=S["weight_decay"])
        F = torch.nn.functional
        loss_fn = F.binary_cross_entropy_with_logits if task.task_type.value == "binary_classification" else F.l1_loss
        load = time.time() - t0
        rng = np.random.default_rng(0)
        order, sec, shape = rng.permutation(len(ids)), [], []
        for s in range(0, len(order), S["batch_size"]):
            if mem.gb > T.MEMORY_STOP_GB:
                raise MemoryError(f"probe over {T.MEMORY_STOP_GB} GB")
            tb = time.time()
            idx = order[s:s + S["batch_size"]]
            b = collate(smp.sample(task.entity_table, ids[idx], t[idx], rng), feats, g)
            opt.zero_grad()
            loss_fn(model(b, use_edges=use_edges), y[idx]).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), S["clip"])
            opt.step()
            sec.append(time.time() - tb)
            shape.append((len(b.x_num[scg_data.NODE]), sum(e.shape[1] for e in b.edge_index.values())))
        train_peak = mem.gb
        te = time.time()
        T.predict(model, smp, feats, g, task.entity_table, ids[:1760], t[:1760], use_edges, rng, S["eval_batch_size"])
        ev = time.time() - te
    print(json.dumps(dict(model=a.model, mode=a.mode, task=a.task, batches=len(sec), max_nodes=max(x[0] for x in shape),
                          max_edges=max(x[1] for x in shape), load_seconds=round(load, 2),
                          train_seconds_per_epoch=round(sum(sec), 2), seconds_per_batch=round(float(np.mean(sec)), 3),
                          eval_seconds=round(ev, 2), peak_rss_gb_train=round(train_peak, 2),
                          peak_rss_gb=round(mem.gb, 2))))


if __name__ == "__main__":
    main()
