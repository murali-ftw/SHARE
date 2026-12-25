"""Synth2 (docs/synth2/spec.md): design, validation-only fits, oracles and gate batches. Copied from planted_runner;
study-independent parts are imported from it. The batch and the command line never evaluate on the test split.

    python -m spatial.synth2_runner oracle                                     # every design cell -> runs/synth2/oracle/
    python -m spatial.synth2_runner batch --plan gates --device cuda [--dry-run] [--past-checkpoint]
    python -m spatial.synth2_runner gates                                      # gate table from the records (no fits)
    python -m spatial.synth2_runner fit --cell C1_g0 --model share --mode real --seed 0 --out F.json [--device cuda]

One fresh process per fit. Graph models: train.fit with depth 2, fanout 10 and the shared feature map. LightGBM arms,
always on the CPU: node snapshot; + count, mean, SD per relation (planted's arm); rich: + max and min.

C3, C4u and C4h were dropped before the gate (DROPPED_BEFORE_GATE) and C2 at it (DROPPED_AT_GATE); every entry point that
fits or computes an oracle refuses them. The gate table still reads C2's existing records. FULL_CELLS and DELTA are set
from the gate table of 2026-12-26; the locked runner refuses to start without a DELTA for every cell.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from .planted_runner import (CHECKPOINT_FACTOR, DEVICES, EXIT_CHECKPOINT, EXIT_DEVICE, EXIT_DISK, EXIT_FAILED,
                             EXIT_MEMORY, FULL_ARMS as PLANTED_ARMS, GRAPH_MODELS, LGBM_MODELS as PLANTED_LGBM,
                             MEMORY_STOP_GB, MODES, _peak_rss_gb, graph_settings, key)

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "runs" / "synth2"
CELLS = ("R0", "C1", "C2", "C4u", "C4h", "N")  # = synth2.CELLS, which this module must not import (torch)
NULL_CELL = "N"
RICH = "lgbm_snapshot_rich"
LGBM_MODELS = PLANTED_LGBM + (RICH,)
GATE_CELLS = ("R0", "C1", "C2", "N")  # the cells of the gate table
DROPPED_BEFORE_GATE = {  # the one signal-only check after the design revision; C3: the check before it (spec)
    "C3": dict(reason="design flaw: RGCN can represent its rule", G1=0.114, G2=0.029),
    "C4u": dict(reason="G1", G1=0.185, G2=0.000), "C4h": dict(reason="G1", G1=0.180, G2=0.015)}
DROPPED_AT_GATE = {  # validation NMAE, generator seed 0, model seeds 0 and 1; never re-tuned
    "C2": dict(reason="dropped at the validation gate (G5 0.488)", G5=0.488, none=0.9075, real=0.7764, row_oracle=0.6390)}
# ---- the design; the first two were set after the gates and before the lock, and never change later
FULL_CELLS = ("R0", "C1", "N")
DELTA = {"R0": 0.0279, "C1": 0.0238, "N": 0.0238}  # margins from the gate table; N takes the smallest signal delta
FULL_ARMS = PLANTED_ARMS + ((RICH, "tabular"),)
FULL_GEN_SEEDS, FULL_MODEL_SEEDS = tuple(range(10)), (0, 1)
# typical wall-clock hours, from the planted run's seconds per fit; the rich arm is a guess (40 s)
TYPICAL_HOURS = {"full": 5.0, "gates": 0.3, "timing": 0.1}


def cell_name(cell_id: str, g: int) -> str:
    return f"{cell_id}_g{g}"


def parse_cell(name: str) -> tuple[str, int]:
    """C1_g0 -> ("C1", 0). Only cells of the design."""
    cell_id, g = name.rsplit("_g", 1)
    if cell_id in DROPPED_BEFORE_GATE:
        raise ValueError(f"cell {cell_id} was dropped before the gate (docs/synth2/spec.md)")
    if cell_id in DROPPED_AT_GATE:
        raise ValueError(f"cell {cell_id} was {DROPPED_AT_GATE[cell_id]['reason']} (docs/synth2/spec.md)")
    if cell_id not in FULL_CELLS:
        raise ValueError(f"unknown cell {name}")
    return cell_id, int(g)


def signal_cells(cells=None) -> tuple[str, ...]:
    return tuple(c for c in (FULL_CELLS if cells is None else cells) if c != NULL_CELL)


def plan(name: str) -> list[tuple]:
    """(cell, model, mode, model seed, shared map). The map is on in every cell."""
    if name == "gates":  # planted's gates2: generator seed 0, SHARE real / shuffled / no edges, LightGBM snapshot
        arms = tuple(("share", m) for m in MODES) + (("lgbm_snapshot", "tabular"),)
        return [(cell_name(c, 0), model, mode, s, True) for c in FULL_CELLS for model, mode in arms for s in FULL_MODEL_SEEDS]
    if name == "timing":  # one fit of every arm
        return [(cell_name("R0", 0), model, mode, 0, True) for model, mode in FULL_ARMS]
    if name == "full":  # one generator seed after the other
        return [(cell_name(c, g), model, mode, s, True) for g in FULL_GEN_SEEDS for s in FULL_MODEL_SEEDS
                for c in FULL_CELLS for model, mode in FULL_ARMS]
    raise ValueError(name)


def fit_device(fit: tuple, device: str) -> str:
    return "cpu" if fit[1] in LGBM_MODELS else device


# ---- fits ------------------------------------------------------------------------------------------------------
def fit_graph(cell: str, model: str, mode: str, seed: int, shared_map: bool, pred_path=None, device="cpu") -> dict:
    from . import synth2
    from .train import fit

    data = synth2.make(synth2.cell_from_name(cell))
    rec = fit(data[1].name, model, mode, seed, settings=graph_settings(shared_map), data=data, pred_path=pred_path,
              device=device, log=lambda s: print(s, file=sys.stderr, flush=True))
    assert not any("test" in k for k in rec)
    return rec


class RichAggregator:
    """baselines.NeighbourAggregator (count, mean, population SD per relation and column) plus max and min, under the
    same as-of rule. A node's eligible rows are a prefix of its rows in time order, so running extremes suffice."""

    def __init__(self, graph, feats, table):
        from .baselines import NeighbourAggregator

        self.g, self.base, self.parts = graph, NeighbourAggregator(graph, feats, table), []
        for et in graph.in_types(table):
            raw = feats[et[0]].raw_num[graph.edge_src[et][graph.perm[et]]]
            ptr = graph.indptr[et]
            deg = np.diff(ptr)
            node, pos = np.repeat(np.arange(len(deg)), deg), np.arange(len(raw)) - np.repeat(ptr[:-1], deg)
            ok, out = np.isfinite(raw), []
            for sign in (1.0, -1.0):  # max(v), then min(v) = -max(-v)
                pad = np.full((len(deg), int(deg.max(initial=0)), raw.shape[1]), -np.inf)
                pad[node, pos] = np.where(ok, sign * raw, -np.inf)
                run = np.maximum.accumulate(pad, axis=1)[node, pos]
                out.append(np.where(np.isfinite(run), sign * run, np.nan))
            self.parts.append((et, feats[et[0]].num_cols, *out))

    def __call__(self, ids, t):
        import pandas as pd

        g, cols = self.g, {}
        for et, names, high, low in self.parts:
            q = (ids.astype(np.int64) << 32) | (t - g.t0).astype(np.int64)
            hi, lo = np.searchsorted(g.key[et], q, side="right"), g.indptr[et][ids]
            for stat, v in (("max", high), ("min", low)):
                x = np.full((len(ids), len(names)), np.nan)
                x[hi > lo] = v[hi[hi > lo] - 1]
                cols.update({f"{et[0]}.{et[1]}.{c}.{stat}": x[:, j] for j, c in enumerate(names)})
        return pd.concat([self.base(ids, t), pd.DataFrame(cols)], axis=1)


def fit_lgbm(cell: str, model: str, seed: int, pred_path=None, test_lock=None) -> dict:
    """test_lock: None (validation only) or lock.SYNTH2, from synth2_main alone: also evaluate on the test split."""
    from . import baselines as B
    from . import lock, synth2
    from .data import evaluate_split, evaluate_test_split, labels, official_metric, seed_arrays, test_seed_arrays
    from .features import build_features
    from .graph import build_graph
    from .runner import _versions

    t0 = time.time()
    ds, task = synth2.make(synth2.cell_from_name(cell))
    db = task.get_db()
    g = build_graph(db)
    feats = build_features(db, ds.val_timestamp)
    make_agg = {"lgbm_snapshot": None, "lgbm_snapshot_agg": B.NeighbourAggregator, RICH: RichAggregator}[model]
    agg = make_agg(g, feats, task.entity_table) if make_agg else None
    matrix = lambda ids, t: B.design_matrix(g, feats, task.entity_table, ids, t, agg is not None, agg)
    ids_tr, t_tr, df_tr = seed_arrays(g, task, "train")
    ids_va, t_va, df_va = seed_arrays(g, task, "val")
    X_tr, X_va = matrix(ids_tr, t_tr), matrix(ids_va, t_va)
    bst = B.fit_lightgbm(task.task_type.value, X_tr, labels(task, df_tr), X_va, labels(task, df_va), seed=seed)
    metric, versions = official_metric(task), _versions()
    p_va = bst.predict(X_va, num_iteration=bst.best_iteration)
    rec = dict(task=task.name, model=model, mode="tabular", seed=seed, metric=metric, data=task.describe(),
               device="cpu", memory_fraction=None, torch_version=versions["torch"], cuda_version=None, gpu_name=None,
               settings=dict(params=dict(B.LGB_PARAMS, seed=seed), num_boost_round=B.NUM_BOOST_ROUND,
                             early_stopping_rounds=B.EARLY_STOPPING_ROUNDS, with_aggregates=agg is not None,
                             rich_aggregates=model == RICH),
               versions=versions, best_iteration=bst.best_iteration, n_features=int(X_tr.shape[1]),
               val_metric=evaluate_split(task, p_va, "val")[metric])
    arrays = dict(val_ids=ids_va, val_t=t_va, val_pred=p_va)
    if test_lock is not None:
        ids_te, t_te, _ = test_seed_arrays(g, task, spec=test_lock)
        p_te = bst.predict(matrix(ids_te, t_te), num_iteration=bst.best_iteration)
        rec["test_metric"] = evaluate_test_split(task, p_te, spec=test_lock)[metric]
        rec["addendum_sha256"], rec["test_lock"] = lock.check_unlocked(spec=test_lock), test_lock.lockfile
        arrays.update(test_ids=ids_te, test_t=t_te, test_pred=p_te)
    if pred_path is not None:
        np.savez(pred_path, **arrays)
        rec["predictions_file"] = str(pred_path)
    rec.update(seconds_total=round(time.time() - t0, 2), peak_rss_gb=round(_peak_rss_gb(), 3))
    return rec


def oracles(cell: str, sampler_seed: int = 0) -> dict:
    """Validation NMAE of the oracle (y_sig on all rows <= t), of the row-oracle (the same rule on the sampler's
    fanout-10 draw of each relation's rows, the depth-2 learnability ceiling) and of the train mean."""
    from . import synth2
    from .data import evaluate_split, labels, seed_arrays
    from .graph import build_graph
    from .sampling import TemporalNeighborSampler

    parse_cell(cell)
    c = synth2.cell_from_name(cell)
    ds, task = synth2.make(c)
    w, g = ds.world, build_graph(task.get_db())
    y_tr, va = labels(task, task.get_table("train").df), task.get_table("val").df
    y_va, node = labels(task, va), va["node_id"].to_numpy()
    ev = lambda p: evaluate_split(task, np.asarray(p, dtype=float), "val")["nmae"]
    ids, t, _ = seed_arrays(g, task, "val")
    sub = TemporalNeighborSampler(g, [10]).sample("nodes", ids, t, np.random.default_rng(10_000 + sampler_seed))
    tables = [f"rel_{r + 1}" for r in range(c.R)]
    group = np.concatenate([sub.node_seed[n] for n in tables])
    rows = np.concatenate([sub.node_gid[n] + w.offset[r] for r, n in enumerate(tables)])  # gid = row_id = position
    signal = w.signal(synth2.T_VAL)[node]
    return dict(cell=cell, data=task.describe(), nmae_std=task.nmae_std,
                target_sd_train_period=float(np.std(y_tr, ddof=1)), target_sd_val_period=float(np.std(y_va, ddof=1)),
                oracle_val_nmae=ev(signal), mean_val_nmae=ev(np.full(len(va), y_tr.mean())),
                row_oracle_val_nmae=ev(w.rule(group, rows, len(ids)) / w.scale),
                oracle_signal_share_val=float(np.var(signal) / np.var(y_va)),
                rows_seen_share=len(rows) / len(w.rows_until(synth2.T_VAL)[1]),
                rows_per_relation=dict(min=int(w.n_rows.min()), max=int(w.n_rows.max())))


def write_json(path: Path, d: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(d, indent=1, default=float))
    tmp.rename(path)


def run_fit(cell, model, mode, seed, out: Path, device="cpu") -> dict:
    parse_cell(cell)
    t0, pred = time.time(), Path(out).with_suffix(".npz")
    if model in LGBM_MODELS:
        if device != "cpu":
            raise ValueError(f"{model} runs on the CPU only; --device {device} is for the graph models")
        rec = fit_lgbm(cell, model, seed, pred)
    else:
        rec = fit_graph(cell, model, mode, seed, True, pred, device)
    if "git_commit" not in rec:  # LightGBM; train.fit has already stored it for the graph models
        from .code_version import code_version

        rec.update(code_version())
    rec.update(cell=cell, shared_map=True, wall_seconds=round(time.time() - t0, 2))
    write_json(out, rec)
    return rec


# ---- batch -----------------------------------------------------------------------------------------------------
def spawn(fit: tuple, out_dir: Path, device: str) -> int:
    cell, model, mode, seed, _ = fit
    cmd = [sys.executable, "-m", "spatial.synth2_runner", "fit", "--cell", cell, "--model", model, "--mode", mode,
           "--seed", str(seed), "--out", str(out_dir / f"{key(*fit)}.json"), "--device", fit_device(fit, device)]
    with open(out_dir / f"{key(*fit)}.log", "w") as log:
        return subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=dict(os.environ, PYTHONPATH=str(REPO / "src")),
                              cwd=str(REPO)).returncode


def run_batch(name: str, dry_run=False, log=print, spawn_fit=spawn, now=time.time, past_checkpoint=False,
              out_root: Path | None = None, device: str = "cpu") -> int:
    out_dir, fits = (out_root or OUT) / name, plan(name)
    log(f"{name}: {len(fits)} fits")
    if dry_run:
        for f in fits:
            log(f"  {'done  ' if (out_dir / f'{key(*f)}.json').exists() else 'to run'} {key(*f)}")
        return 0
    out_dir.mkdir(parents=True, exist_ok=True)
    start, limit_h = now(), CHECKPOINT_FACTOR * TYPICAL_HOURS[name]
    for i, f in enumerate(fits):
        k, path = key(*f), out_dir / f"{key(*f)}.json"
        if path.exists():
            made_on = json.loads(path.read_text())["device"]
            if made_on != fit_device(f, device):
                log(f"{k} was made on {made_on}, this batch asks for {fit_device(f, device)}: not mixing devices")
                return EXIT_DEVICE
            continue
        if now() - start > limit_h * 3600 and not past_checkpoint:
            log(f"CHECKPOINT: more than {limit_h:.1f} h (2 x typical); rerun with --past-checkpoint to continue")
            return EXIT_CHECKPOINT
        if shutil.disk_usage(REPO).free / 2**30 < 20:
            log("free disk below 20 GB: stop")
            return EXIT_DISK
        t = now()
        rc = spawn_fit(f, out_dir, device)
        if rc != 0:
            log(f"FAILED {k} (exit {rc}); see {out_dir / (k + '.log')}")
            return EXIT_FAILED
        rec = json.loads(path.read_text())
        log(f"[{i + 1}/{len(fits)}] {k} val={rec['val_metric']:.4f} {now() - t:.0f}s rss={rec.get('peak_rss_gb')}")
        if (rec.get("peak_rss_gb") or 0) > MEMORY_STOP_GB:
            log(f"peak memory above {MEMORY_STOP_GB:.0f} GB: stop")
            return EXIT_MEMORY
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    f = sp.add_parser("fit")
    f.add_argument("--cell", required=True)
    f.add_argument("--model", required=True, choices=GRAPH_MODELS + LGBM_MODELS)
    f.add_argument("--mode", default="real")
    f.add_argument("--seed", type=int, required=True)
    f.add_argument("--device", default="cpu", choices=DEVICES)
    f.add_argument("--out", required=True)
    o = sp.add_parser("oracle")
    o.add_argument("--cell", nargs="+", default=[cell_name(c, 0) for c in FULL_CELLS])
    b = sp.add_parser("batch")
    b.add_argument("--plan", required=True, choices=("gates", "timing"))  # "full" runs only through synth2_main
    b.add_argument("--dry-run", action="store_true")
    b.add_argument("--past-checkpoint", action="store_true")
    b.add_argument("--device", default="cpu", choices=DEVICES)
    sp.add_parser("gates")
    a = ap.parse_args(argv)
    if a.cmd == "fit":
        rec = run_fit(a.cell, a.model, a.mode, a.seed, Path(a.out), a.device)
        print(json.dumps({k: rec.get(k) for k in ("task", "model", "mode", "seed", "val_metric", "wall_seconds")}))
        return 0
    if a.cmd == "oracle":
        for c in a.cell:
            write_json(OUT / "oracle" / f"{c}.json", oracles(c))
            print(f"wrote {OUT / 'oracle' / f'{c}.json'}")
        return 0
    if a.cmd == "gates":
        from .synth2_gates import gate_report

        print(gate_report(OUT / "gates", OUT / "oracle"))
        return 0
    return run_batch(a.plan, a.dry_run, log=lambda s: print(s, flush=True), past_checkpoint=a.past_checkpoint,
                     device=a.device)


if __name__ == "__main__":
    sys.exit(main())
