"""Short timing probes for AdventureWorks graph fits: TRAIN SEEDS ONLY, no validation metric, no test split.

One probe = one fresh process: load the AW database (real edges), build the SHARE model at the fanout's depth,
then run `--batches` training steps (default 10) on random batches of 512 train seeds (rng seed 0). Per batch it
times sampling, collate, forward and backward+clip+step, and counts sampled nodes and edges per seed per hop.
A monitor thread samples process RSS, system swap use, swap-outs and the macOS memory-pressure level.

    PYTHONPATH=src python scripts/04-adventureworks/aw_probe.py one --task P --fanouts 10,10,10 --layer ported
    PYTHONPATH=src python scripts/04-adventureworks/aw_probe.py all     # every (task, fanout, layer) below, resumable
    PYTHONPATH=src python scripts/04-adventureworks/aw_probe.py table   # selection table -> docs/04-adventureworks/fanout.md

Selection rule (owner instruction 2026-12-25, deviation from Stage A's [10, 10, 10]): per task, the candidate with
the most sampled nodes per seed whose projected 75-graph-fit time is at most 10 h; same fanout for every arm of
the task; depth 3. Uses timing and subgraph size only; no validation metric is read.
"""
import argparse
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "runs/aw/probe"
CANDIDATES = ([10, 10, 10], [10, 5, 5], [5, 5, 5], [10, 5, 3], [5, 3, 3])
TASKS = ("D", "R", "A", "P")
BATCH = 512
EVAL_BATCH = 1024
FITS_PER_TASK = 75
BUDGET_H = 10.0
GATE = ROOT / "runs/aw/gate"


def fstr(f):
    return "-".join(map(str, f))


class Monitor:
    """Every 0.5 s: process RSS, swap used, swap-outs (psutil); every 1 s: kern.memorystatus_vm_pressure_level."""

    def __init__(self):
        import psutil
        self.psutil, self.p = psutil, psutil.Process(os.getpid())
        self.rss = self.swap = 0
        self.level = 1
        s = psutil.swap_memory()
        self.swap0, self.sout0 = s.used, s.sout
        self._stop = threading.Event()

    def _pressure(self):
        r = subprocess.run(["sysctl", "-n", "kern.memorystatus_vm_pressure_level"], capture_output=True, text=True)
        try:
            return int(r.stdout.strip())
        except ValueError:
            return 0

    def _run(self):
        i = 0
        while not self._stop.is_set():
            self.rss = max(self.rss, self.p.memory_info().rss)
            self.swap = max(self.swap, self.psutil.swap_memory().used)
            if i % 2 == 0:
                self.level = max(self.level, self._pressure())
            i += 1
            self._stop.wait(0.5)

    def __enter__(self):
        self.t = threading.Thread(target=self._run, daemon=True)
        self.t.start()
        return self

    def __exit__(self, *a):
        self._stop.set()
        self.t.join()

    def result(self):
        s = self.psutil.swap_memory()
        return dict(peak_rss_gb=round(self.rss / 2**30, 3), swap_used_start_gb=round(self.swap0 / 2**30, 3),
                    swap_used_peak_gb=round(self.swap / 2**30, 3),
                    swap_grew_gb=round((self.swap - self.swap0) / 2**30, 3),
                    swapouts_gb=round((s.sout - self.sout0) / 2**30, 3),
                    max_pressure_level=self.level)  # 1 normal, 2 warn, 4 critical


def one(task_name, fanouts, layer, n_batches, out):
    import torch
    import spatial.train as T
    from spatial import aw_data, aw_layers
    aw_data.install()
    aw_layers.install(layer)
    from spatial.features import build_features
    from spatial.graph import build_graph
    from spatial.models import build
    from spatial.sampling import TemporalNeighborSampler, collate

    S = dict(T.SETTINGS, n_layers=len(fanouts), fanouts=list(fanouts))
    torch.set_num_threads(S["torch_threads"])
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(0)
    with Monitor() as mon:
        t0 = time.time()
        ds = T.load_dataset()
        task = T.load_task(ds, task_name)
        db = task.get_db()
        graph = build_graph(db)
        feats = build_features(db, ds.val_timestamp)
        ids_tr, t_tr, df_tr = T.seed_arrays(graph, task, "train")
        ids_va, _, _ = T.seed_arrays(graph, task, "val")
        y_tr = torch.from_numpy(T.labels(task, df_tr))
        load_s = time.time() - t0
        sampler = TemporalNeighborSampler(graph, fanouts)
        model = build("share", feats, graph.edge_types, hidden=S["hidden"], n_layers=S["n_layers"],
                      n_bases=S["n_bases"])
        layer_cls = type(model.layers[0]).__name__
        opt = torch.optim.AdamW(model.parameters(), lr=S["lr"], weight_decay=S["weight_decay"])
        binary = task.task_type.value == "binary_classification"
        loss_fn = torch.nn.functional.binary_cross_entropy_with_logits if binary else torch.nn.functional.l1_loss
        rng = np.random.default_rng(0)
        rows = []
        for b in range(n_batches):
            idx = rng.choice(len(ids_tr), size=min(BATCH, len(ids_tr)), replace=False)
            model.train()
            a = time.time()
            sub = sampler.sample(task.entity_table, ids_tr[idx], t_tr[idx], rng)
            s1 = time.time()
            batch = collate(sub, feats, graph)
            s2 = time.time()
            opt.zero_grad()
            loss = loss_fn(model(batch, use_edges=True), y_tr[idx])
            s3 = time.time()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), S["clip"])
            opt.step()
            s4 = time.time()
            n = len(idx)
            nodes = [int(sum((sub.node_hop[nt] == h).sum() for nt in sub.node_hop)) / n for h in range(len(fanouts) + 1)]
            edges = [0.0] * len(fanouts)
            for et, es in sub.edge_src.items():
                if len(es):
                    hops = sub.node_hop[et[0]][es]
                    for h in range(1, len(fanouts) + 1):
                        edges[h - 1] += int((hops == h).sum()) / n
            rows.append(dict(sample=s1 - a, collate=s2 - s1, forward=s3 - s2, backward=s4 - s3, total=s4 - a,
                             nodes_per_seed_by_hop=nodes, edges_per_seed_by_hop=edges, n_seeds=n))
            print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rows[-1].items()
                              if k not in ("nodes_per_seed_by_hop", "edges_per_seed_by_hop")}), file=sys.stderr,
                  flush=True)
    keep = rows[1:] if len(rows) > 1 else rows  # first batch includes one-off allocation warm-up
    mean = lambda k: float(np.mean([r[k] for r in keep]))
    rec = dict(task=task_name, fanouts=list(fanouts), layer=layer, layer_class=layer_cls, n_batches=len(rows),
               batch_size=BATCH, n_train_seeds=int(len(ids_tr)), n_val_seeds=int(len(ids_va)),
               seconds_load=round(load_s, 2),
               s_per_batch=mean("total"), s_sample=mean("sample"), s_collate=mean("collate"),
               s_forward=mean("forward"), s_backward=mean("backward"),
               nodes_per_seed_by_hop=np.mean([r["nodes_per_seed_by_hop"] for r in rows], 0).tolist(),
               edges_per_seed_by_hop=np.mean([r["edges_per_seed_by_hop"] for r in rows], 0).tolist(),
               batches=rows, torch_threads=S["torch_threads"], **mon.result())
    rec["nodes_per_seed"] = float(sum(rec["nodes_per_seed_by_hop"]))
    rec["edges_per_seed"] = float(sum(rec["edges_per_seed_by_hop"]))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(rec, indent=1))
    print(json.dumps({k: rec[k] for k in ("task", "fanouts", "layer", "s_per_batch", "s_sample", "s_forward",
                                         "s_backward", "nodes_per_seed", "peak_rss_gb", "swap_grew_gb",
                                         "max_pressure_level")}))


def probe_path(task, fanouts, layer):
    return OUT / f"{task}_{fstr(fanouts)}_{layer}.json"


def jobs():
    for task in TASKS:  # ported layer at Stage A's fanout: the diagnosis
        yield task, [10, 10, 10], "ported"
    for task in TASKS:
        for f in CANDIDATES:
            yield task, f, "edgewise"


def run_all(n_batches):
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    for task, f, layer in jobs():
        out = probe_path(task, f, layer)
        if out.exists():
            continue
        t0 = time.time()
        with open(out.with_suffix(".log"), "w") as log:
            r = subprocess.run([sys.executable, "-W", "ignore", __file__, "one", "--task", task, "--fanouts", fstr(f),
                                "--layer", layer, "--batches", str(n_batches), "--out", str(out)],
                               stdout=log, stderr=subprocess.STDOUT, env=env)
        print(f"{time.strftime('%H:%M:%S')} {task} {f} {layer}: exit {r.returncode}, {time.time() - t0:.0f} s", flush=True)


def typical_epochs():
    """Mean epochs_run of the finished SHARE gate fits per task (epoch counts only; no metric is read).
    A task without finished fits gets the pooled mean over all finished fits."""
    per, pooled = {}, []
    for f in sorted(GATE.glob("*_share_*.json")):
        r = json.loads(f.read_text())
        per.setdefault(r["task"], []).append(r["epochs_run"])
        pooled.append(r["epochs_run"])
    out = {}
    for t in TASKS:
        if per.get(t):
            out[t] = (float(np.mean(per[t])), f"{len(per[t])} gate fits")
        else:
            out[t] = (float(np.mean(pooled)), f"pooled mean of {len(pooled)} gate fits (none finished for {t})")
    return out


def project(rec, epochs):
    n_tr_batches = int(np.ceil(rec["n_train_seeds"] / BATCH))
    fwd = rec["s_sample"] + rec["s_collate"] + rec["s_forward"]
    val_s = rec["n_val_seeds"] / BATCH * fwd  # validation = forward only, same seeds per batch cost
    epoch_s = n_tr_batches * rec["s_per_batch"] + val_s
    fit_s = rec["seconds_load"] + epochs * epoch_s
    return dict(epoch_s=epoch_s, fit_h=fit_s / 3600, main_h=FITS_PER_TASK * fit_s / 3600)


def table():
    ep = typical_epochs()
    recs = {(r["task"], fstr(r["fanouts"]), r["layer"]): r
            for r in (json.loads(p.read_text()) for p in OUT.glob("*.json"))}
    lines = ["# Fanout probes (AdventureWorks, train seeds only)", "",
             "Written by `scripts/04-adventureworks/aw_probe.py table`. 10 training steps per probe on random batches "
             "of 512 train seeds (rng seed 0), SHARE, depth 3, real edges, CPU, 8 torch threads. Times are means over "
             "batches 2-10 (batch 1 holds one-off warm-up). No validation metric and no test row is read.", "",
             "Typical epochs per fit (finished gate fits, epoch counts only): " +
             "; ".join(f"{t} {ep[t][0]:.1f} ({ep[t][1]})" for t in TASKS) + ".", "",
             "Projection: fit = load + epochs x (ceil(train/512) x s/batch + val/512 x (sample+collate+forward)); "
             f"main run = {FITS_PER_TASK} fits, every fit costed as a SHARE fit.", "",
             "## Diagnosis: ported layer at [10, 10, 10]", "",
             "| task | s/batch | sample | collate | forward | backward | sampling share | nodes/seed by hop | edges/seed by hop | peak RSS GB | swap grew GB | swap-outs GB | pressure |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for t in TASKS:
        r = recs.get((t, "10-10-10", "ported"))
        if not r:
            lines.append(f"| {t} | not run |")
            continue
        lines.append(f"| {t} | {r['s_per_batch']:.2f} | {r['s_sample']:.2f} | {r['s_collate']:.2f} | {r['s_forward']:.2f} | "
                     f"{r['s_backward']:.2f} | {(r['s_sample'] + r['s_collate']) / r['s_per_batch']:.0%} | "
                     f"{' / '.join(f'{x:.0f}' for x in r['nodes_per_seed_by_hop'])} | "
                     f"{' / '.join(f'{x:.0f}' for x in r['edges_per_seed_by_hop'])} | {r['peak_rss_gb']:.1f} | "
                     f"{r['swap_grew_gb']:.2f} | {r['swapouts_gb']:.2f} | {r['max_pressure_level']} |")
    lines += ["", "Pressure: kern.memorystatus_vm_pressure_level, 1 normal, 2 warn, 4 critical. "
              "Sampling share = (sample + collate) / batch time.", "",
              "## Candidates: edge-wise layer (spatial/aw_layers.py)", "",
              "| task | fanout | s/batch | sampling share | nodes/seed | edges/seed | peak RSS GB | epoch s | fit h | 75 fits h | within 10 h |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    chosen = {}
    for t in TASKS:
        cands = []
        for f in CANDIDATES:
            r = recs.get((t, fstr(f), "edgewise"))
            if not r:
                lines.append(f"| {t} | {f} | not run |")
                continue
            p = project(r, ep[t][0])
            ok = p["main_h"] <= BUDGET_H
            cands.append((r["nodes_per_seed"], f, r, p, ok))
            lines.append(f"| {t} | {f} | {r['s_per_batch']:.3f} | {(r['s_sample'] + r['s_collate']) / r['s_per_batch']:.0%} | "
                         f"{r['nodes_per_seed']:.0f} | {r['edges_per_seed']:.0f} | {r['peak_rss_gb']:.1f} | "
                         f"{p['epoch_s']:.1f} | {p['fit_h']:.2f} | {p['main_h']:.1f} | {'yes' if ok else 'no'} |")
        ok = sorted([c for c in cands if c[4]], key=lambda c: -c[0])
        chosen[t] = ok[0] if ok else None
    lines += ["", "## Chosen (largest subgraph within 10 h)", "",
              "| task | s/batch | sampling share | nodes/seed | fanout | 75 fits h |", "|---|---|---|---|---|---|"]
    total = 0.0
    for t in TASKS:
        c = chosen[t]
        if c is None:
            lines.append(f"| {t} | - | - | - | none within {BUDGET_H:.0f} h: STOP | - |")
            continue
        _, f, r, p, _ = c
        total += p["main_h"]
        lines.append(f"| {t} | {r['s_per_batch']:.3f} | {(r['s_sample'] + r['s_collate']) / r['s_per_batch']:.0%} | "
                     f"{r['nodes_per_seed']:.0f} | {f} | {p['main_h']:.1f} |")
    lines += ["", f"Projected graph fits (4 x {FITS_PER_TASK} = 300): {total:.1f} h; the 80 LightGBM fits take seconds "
              "each (gate: 1-2 s per fit), under 0.1 h in total.", ""]
    doc = ROOT / "docs/04-adventureworks/fanout.md"
    doc.write_text("\n".join(lines))
    print("\n".join(lines))
    print(json.dumps({t: (chosen[t][1] if chosen[t] else None) for t in TASKS}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["one", "all", "table"])
    ap.add_argument("--task")
    ap.add_argument("--fanouts")
    ap.add_argument("--layer", default="edgewise", choices=["edgewise", "ported"])
    ap.add_argument("--batches", type=int, default=10)
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.cmd == "one":
        one(a.task, [int(x) for x in a.fanouts.replace("-", ",").split(",")], a.layer, a.batches,
            a.out or probe_path(a.task, [int(x) for x in a.fanouts.replace("-", ",").split(",")], a.layer))
    elif a.cmd == "all":
        run_all(a.batches)
    else:
        table()


if __name__ == "__main__":
    main()
