"""Feasibility probe for synth2b: seconds and GPU memory of SHARE and RGAT on T1 and T2. Two epochs per arm, on the train
split only, on the GPU only.

    PYTHONPATH=src python -m spatial.synth2b_probe

Prints seconds per epoch, seconds per eval, peak GPU memory, parameter counts and the device, and nothing derived from a
label: no loss and no metric is printed, returned or saved. One fresh process per arm. The training step is train.fit's,
with its settings, and the layers are the edge-wise ones (spatial.synth2b_layers), as in every T1 and T2 fit. The eval pass scores 2,500 seeds, as many as the validation split has, but takes them from train day
700, so the validation split is not read; day 800 has about 16% more rows in reach (the counts grow with time, the
fanout is the same). The first CUDA call of each process is torch.cuda.set_per_process_memory_fraction(0.75)
(spatial.devices); if CUDA cannot be used the probe stops with an error.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from .synth2b_runner import GATE_PLANS

REPO = Path(__file__).resolve().parents[2]
GATE_CELLS = GATE_PLANS["gates"]  # T1 and T2; T3 and T3p are smaller and are not probed
MODELS = ("share", "rgat")
EPOCHS = 2
MARK = "PROBE "  # the child's result line


def probe(cell: str, model: str, device: str = "cuda") -> dict:
    """One arm in this process. device is an argument for the CPU tests only; the command line always uses cuda."""
    from . import devices

    dev = devices.setup(device)  # first: nothing may reach torch.cuda before the memory fraction is set
    import numpy as np
    import torch

    from . import synth2
    from .data import labels, seed_arrays
    from .features import build_features
    from .graph import build_graph
    from .models import n_params
    from .planted_runner import graph_settings
    from .sampling import TemporalNeighborSampler, collate
    from .synth2b_layers import build
    from .train import SETTINGS, encoder_kwargs, predict

    S = dict(SETTINGS, **graph_settings(True))
    torch.set_num_threads(S["torch_threads"])
    torch.use_deterministic_algorithms(True, warn_only=dev.is_cuda)
    torch.manual_seed(0)
    with dev.capture_warnings():
        ds, task = synth2.make(synth2.cell_from_name(cell))
        db = task.get_db()
        graph, feats = build_graph(db), build_features(db, ds.val_timestamp)
        ids, t, df = seed_arrays(graph, task, "train")
        y = torch.from_numpy(labels(task, df))
        last = t == t.max()  # train day 700
        sampler, rng = TemporalNeighborSampler(graph, S["fanouts"]), np.random.default_rng(0)
        net = build(model, feats, graph.edge_types, hidden=S["hidden"], n_layers=S["n_layers"], n_bases=S["n_bases"],
                    **encoder_kwargs(S, task)).to(dev.device)
        opt = torch.optim.AdamW(net.parameters(), lr=S["lr"], weight_decay=S["weight_decay"])
        epoch_s, eval_s = [], []
        for _ in range(EPOCHS):
            t0 = time.time()
            net.train()
            order = rng.permutation(len(ids))
            for s in range(0, len(order), S["batch_size"]):
                idx = order[s:s + S["batch_size"]]
                batch = collate(sampler.sample(task.entity_table, ids[idx], t[idx], rng), feats, graph).to(dev.device)
                opt.zero_grad()
                loss = torch.nn.functional.l1_loss(net(batch, use_edges=True), y[idx].to(dev.device))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), S["clip"])
                opt.step()
                loss.item()  # waits for the GPU, as train.fit does; the value is dropped
            epoch_s.append(round(time.time() - t0, 2))
            t0 = time.time()
            predict(net, sampler, feats, graph, task.entity_table, ids[last], t[last], True,
                    np.random.default_rng(10_000), S["eval_batch_size"], dev.device)
            eval_s.append(round(time.time() - t0, 2))
    return dict(cell=cell, model=model, seconds_per_epoch=epoch_s, seconds_per_eval=eval_s,
                peak_gpu_memory_gb=dev.final_fields().get("peak_gpu_memory_gb"), n_params=n_params(net),
                device=dev.info["gpu_name"] or dev.name)


def _spawn(cell: str, model: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-m", "spatial.synth2b_probe", "--one", cell, model], stdout=subprocess.PIPE,
                          text=True, env=dict(os.environ, PYTHONPATH=str(REPO / "src")), cwd=str(REPO))


def main(argv=None, spawn=_spawn) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--one", nargs=2, metavar=("CELL", "MODEL"), help="one arm in this process; used by the probe itself")
    a = ap.parse_args(argv)
    if a.one:
        if a.one[0] not in GATE_CELLS or a.one[1] not in MODELS:
            ap.error(f"cells {GATE_CELLS}, models {MODELS}")
        print(MARK + json.dumps(probe(*a.one)))
        return 0
    print("| cell | arm | seconds per epoch (1st, 2nd) | seconds per eval (1st, 2nd) | peak GPU GB | parameters | device |")
    print("|---|---|---|---|---|---|---|", flush=True)
    failed = False
    for cell in reversed(GATE_CELLS):  # T2 first: the larger one
        for model in MODELS:
            r = spawn(cell, model)
            lines = [s for s in r.stdout.splitlines() if s.startswith(MARK)]
            if r.returncode != 0 or len(lines) != 1:
                failed = True
                print(f"| {cell} | {model} | FAILED (exit {r.returncode}; the error is on stderr) | | | | |", flush=True)
                continue
            d = json.loads(lines[0][len(MARK):])
            pair = lambda k: ", ".join(f"{v:.2f}" for v in d[k])
            print(f"| {cell} | {model} | {pair('seconds_per_epoch')} | {pair('seconds_per_eval')} | "
                  f"{d['peak_gpu_memory_gb']} | {d['n_params']:,} | {d['device']} |", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
