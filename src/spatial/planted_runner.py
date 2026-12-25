"""Planted-graph control: validation-only fits, oracles and gates (B3 to B5). No test split anywhere here.

    python -m spatial.planted_runner fit --cell R30_heavy_distinct_g0 --model share --mode real --seed 0 [--shared-map] [--device cuda]
    python -m spatial.planted_runner oracle --cell R30_heavy_distinct_g0
    python -m spatial.planted_runner batch --plan gates2 [--dry-run] [--past-checkpoint] [--device cuda] [--sweep-finished]
    python -m spatial.planted_runner gates --plan gates2      # gate table from the records (no fits)

Each fit runs in a fresh process (`batch` spawns one per fit). Graph models: train.fit with data=planted.make(cell),
depth 2 (coverage rule), fanout 10 per hop, every other setting as Stage A. LightGBM arms: snapshot features of the
node (its constant column and age; the nodes carry no per-node features since the review fix) and, for lgbm_snapshot_agg, the exact as-of one-hop aggregates (count, mean, std per relation),
as in Stage A's baselines. Records go to runs/planted/<plan>/<key>.json.

--device cuda (default cpu) applies to the graph models; see spatial.devices. LightGBM always runs on the CPU:
`batch --device cuda` runs those fits on the CPU and says so, `fit --device cuda` refuses them. A batch refuses to
resume over records made on another device.

--sweep-finished (batch, default off): the owner confirms that the basis-count sweep has finished, so the two sweep
checks are skipped (needed where the SHARE repository is absent). Every other check stays.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "runs" / "planted"
DEPTH = 2
MEMORY_STOP_GB = 20.0
GRAPH_MODELS = ("share", "rgcn", "rgat", "gat", "sage")
LGBM_MODELS = ("lgbm_snapshot", "lgbm_snapshot_agg")
DEVICES = ("cpu", "cuda")  # as spatial.devices, which this module must not import (torch)
MODES = ("real", "shuffled_cohort", "none")
EXIT_LOCK_SWEEP, EXIT_DISK, EXIT_FAILED, EXIT_MEMORY, EXIT_CHECKPOINT, EXIT_SWEEP_RUNNING, EXIT_DEVICE = 3, 4, 2, 5, 6, 7, 8
CHECKPOINT_FACTOR = 2  # pause when a batch's elapsed time exceeds 2 x its typical estimate (as the sweep)
# typical wall-clock hours per plan (from the first gate run, 2026-12-23); full: GPU estimate, addendum section 11
TYPICAL_HOURS = {"full": 2.5, "gates1": 1.6, "diag1": 0.7, "timing1": 0.15, "gates2": 1.6, "diag2": 0.7, "timing_rgat": 0.25}
# plans that rerun gate fits: only after the sweep has finished (owner instruction, 2026-12-23)
AFTER_SWEEP_PLANS = ("gates2", "diag2")
SWEEP_FINISHED_LINE = "sweep finished: confirmed by the owner (--sweep-finished)"
R_GRID = 30
# cells of the grid (B3): (skew, regime); null is heavy only
CELLS = (("uniform", "shared"), ("uniform", "distinct"), ("heavy", "shared"), ("heavy", "distinct"), ("heavy", "null"))
FLAG_FALSE_CELLS = (("heavy", "shared"), ("heavy", "distinct"))  # also run with shared_relation_feature_map=False
# the full design (addendum section 4): cell number -> (skew, regime, shared map); arms as (model, mode)
FULL_CELLS = {i: c for i, c in enumerate([(*c, True) for c in CELLS] + [(*c, False) for c in FLAG_FALSE_CELLS], start=1)}
FULL_ARMS = tuple(("share", m) for m in MODES) + tuple((m, "real") for m in GRAPH_MODELS[1:]) + \
    tuple((m, "tabular") for m in LGBM_MODELS)
FULL_GEN_SEEDS, FULL_MODEL_SEEDS = (0, 1, 2), (0, 1)


def cell_name(skew, regime, g, R=R_GRID):
    return f"R{R}_{skew}_{regime}_g{g}"


def key(cell, model, mode, seed, shared_map):
    return f"{cell}__{model}__{mode}__s{seed}__map{int(bool(shared_map))}"


def graph_settings(shared_map: bool) -> dict:
    from .train import depth_settings

    return dict(depth_settings(DEPTH), shared_relation_feature_map=bool(shared_map))


def fit_graph(cell: str, model: str, mode: str, seed: int, shared_map: bool, pred_path=None, device="cpu") -> dict:
    from . import planted
    from .train import fit

    data = planted.make(planted.cell_from_name(cell))
    rec = fit(data[1].name, model, mode, seed, settings=graph_settings(shared_map), data=data, pred_path=pred_path,
              device=device,
              log=lambda s: print(s, file=sys.stderr, flush=True))
    assert not any("test" in k for k in rec)
    return rec


def _peak_rss_gb() -> float:
    import resource

    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 2**30 if sys.platform == "darwin" else r / 2**20


def fit_lgbm(cell: str, model: str, seed: int, pred_path=None) -> dict:
    from importlib.metadata import version

    from . import baselines as B
    from . import planted
    from .data import evaluate_split, labels, official_metric, seed_arrays
    from .features import build_features
    from .graph import build_graph

    t0 = time.time()
    ds, task = planted.make(planted.cell_from_name(cell))
    with_agg = model == "lgbm_snapshot_agg"
    db = task.get_db()
    g = build_graph(db)
    feats = build_features(db, ds.val_timestamp)
    agg = B.NeighbourAggregator(g, feats, task.entity_table) if with_agg else None
    ids_tr, t_tr, df_tr = seed_arrays(g, task, "train")
    ids_va, t_va, df_va = seed_arrays(g, task, "val")
    X_tr = B.design_matrix(g, feats, task.entity_table, ids_tr, t_tr, with_agg, agg)
    X_va = B.design_matrix(g, feats, task.entity_table, ids_va, t_va, with_agg, agg)
    bst = B.fit_lightgbm(task.task_type.value, X_tr, labels(task, df_tr), X_va, labels(task, df_va), seed=seed)
    metric = official_metric(task)
    p_va = bst.predict(X_va, num_iteration=bst.best_iteration)
    if pred_path is not None:
        np.savez(pred_path, val_ids=ids_va, val_t=t_va, val_pred=p_va)
    return dict(task=task.name, model=model, mode="tabular", seed=seed, metric=metric, data=task.describe(),
                device="cpu", memory_fraction=None, torch_version=version("torch"), cuda_version=None, gpu_name=None,
                settings=dict(params=dict(B.LGB_PARAMS, seed=seed), num_boost_round=B.NUM_BOOST_ROUND,
                              early_stopping_rounds=B.EARLY_STOPPING_ROUNDS, with_aggregates=with_agg),
                best_iteration=bst.best_iteration, n_features=int(X_tr.shape[1]),
                val_metric=evaluate_split(task, p_va, "val")[metric],
                seconds_total=round(time.time() - t0, 2), peak_rss_gb=round(_peak_rss_gb(), 3))


def oracles(cell: str, sampler_seed: int = 0) -> dict:
    """Validation NMAE of: the oracle (true rule on all rows <= t, without the noise); the row-oracle (true rule on
    the rows the depth-2 models can see: the sampler's fanout-10 draw of each relation's rows, the learnability
    ceiling); predict-the-train-mean. Also the target SD over train-period and validation-period rows (labels of
    train and validation rows only)."""
    from . import planted
    from .data import evaluate_split, labels, seed_arrays
    from .features import build_features
    from .graph import build_graph, to_seconds
    from .sampling import TemporalNeighborSampler

    c = planted.cell_from_name(cell)
    ds, task = planted.make(c)
    w = ds.world
    db = task.get_db()
    g = build_graph(db)
    feats = build_features(db, ds.val_timestamp)
    out = dict(cell=cell, data=task.describe(), nmae_std=task.nmae_std)
    tr, va = task.get_table("train").df, task.get_table("val").df
    y_tr, y_va = labels(task, tr), labels(task, va)
    out["target_sd_train_period"] = float(np.std(y_tr, ddof=1))
    out["target_sd_val_period"] = float(np.std(y_va, ddof=1))
    out["target_mean_train_period"] = float(np.mean(y_tr))
    out["target_mean_val_period"] = float(np.mean(y_va))
    ev = lambda p: evaluate_split(task, np.asarray(p, dtype=float), "val")["nmae"]
    day = (va["timestamp"].iloc[0] - planted.BASE) / planted.DAY
    assert (va["timestamp"] == va["timestamp"].iloc[0]).all()
    node = va["node_id"].to_numpy()
    out["oracle_val_nmae"] = ev(w.signal(day)[node])
    out["mean_val_nmae"] = ev(np.full(len(va), y_tr.mean()))
    out["oracle_signal_share_val"] = float(np.var(w.signal(day)[node]) / np.var(y_va))
    ids, t, _ = seed_arrays(g, task, "val")
    sub = TemporalNeighborSampler(g, [10]).sample("nodes", ids, t, np.random.default_rng(10_000 + sampler_seed))
    pred = np.zeros(len(ids))
    covered = []
    for r in range(c.R):
        nt = f"rel_{r + 1}"
        gid, seed = sub.node_gid[nt], sub.node_seed[nt]
        x = w.rel[r][2][gid].astype(np.float64) @ w.u[r]  # gid == row position (row_id = arange)
        cnt = np.bincount(seed, minlength=len(ids))
        s = np.bincount(seed, weights=x, minlength=len(ids))
        pred += w.s[r] * np.where(cnt > 0, s / np.maximum(cnt, 1), 0.0)
        covered.append(float((cnt > 0).mean()))
    out["row_oracle_val_nmae"] = ev(pred)
    out["val_seed_coverage_by_relation"] = dict(min=min(covered), max=max(covered), mean=float(np.mean(covered)))
    out["rows_per_relation"] = dict(min=int(w.n_rows.min()), max=int(w.n_rows.max()))
    return out


def run_fit(args) -> dict:
    t0 = time.time()
    pred = Path(args.out).with_suffix(".npz") if args.out else None
    if args.model in LGBM_MODELS:
        if args.device != "cpu":
            raise ValueError(f"{args.model} runs on the CPU only; --device {args.device} is for the graph models")
        rec = fit_lgbm(args.cell, args.model, args.seed, pred)
    else:
        rec = fit_graph(args.cell, args.model, args.mode, args.seed, args.shared_map, pred, args.device)
    rec["cell"] = args.cell
    rec["shared_map"] = bool(args.shared_map)
    rec["wall_seconds"] = round(time.time() - t0, 2)
    if "git_commit" not in rec:  # LightGBM; train.fit has already stored it for the graph models
        from .code_version import code_version

        rec.update(code_version())
    rec["git_commit_planted"] = rec["git_commit"].removesuffix("-dirty")
    return rec


# ---- plans (lists of fits) -------------------------------------------------------------------------------------
def plan(name: str) -> list[tuple]:
    """(cell, model, mode, seed, shared_map). Gate plans are validation only."""
    fits = []
    if name == "gates1":  # one generator seed, SHARE real / shuffled / no-edge x 2 model seeds, every cell, flag True
        for skew, regime in CELLS:
            cell = cell_name(skew, regime, 0)
            for mode in MODES:
                for s in (0, 1):
                    fits.append((cell, "share", mode, s, True))
    elif name == "diag1":  # relation-aware vs relation-blind, distinct regime, with and without the shared map
        for skew in ("uniform", "heavy"):
            cell = cell_name(skew, "distinct", 0)
            for model in ("share", "rgcn", "gat", "sage"):
                for shared in (True, False):
                    for s in (0, 1):
                        fits.append((cell, model, "real", s, shared))
    elif name == "gates2":  # gates1 + LightGBM snapshot (gate G7), generator without per-node features
        fits = plan("gates1")
        for skew, regime in CELLS:
            for s in (0, 1):
                fits.append((cell_name(skew, regime, 0), "lgbm_snapshot", "tabular", s, True))
    elif name == "diag2":
        fits = plan("diag1")
    elif name == "timing_rgat":  # three RGAT validation fits for the time budget (review item 2e)
        for s in (0, 1, 2):
            fits.append((cell_name("heavy", "distinct", 0), "rgat", "real", s, True))
    elif name == "timing1":  # one fit of every arm on one cell, for the time estimate
        cell = cell_name("heavy", "distinct", 0)
        for model in GRAPH_MODELS:
            fits.append((cell, model, "real", 0, True))
        for model in LGBM_MODELS:
            fits.append((cell, model, "tabular", 0, True))
    elif name == "full":  # the pre-registered design: 7 cells x 9 arms x 3 generator seeds x 2 model seeds
        for g in FULL_GEN_SEEDS:
            fits_g = [(cell_name(skew, regime, g), model, mode, s, shared) for s in FULL_MODEL_SEEDS
                      for skew, regime, shared in FULL_CELLS.values() for model, mode in FULL_ARMS]
            assert len(set(fits_g)) == len(fits_g) == 126
            fits += fits_g
        assert len(set(fits)) == len(fits) == 378
    else:
        raise ValueError(name)
    # drop duplicates, keep order
    seen, out = set(), []
    for f in fits:
        if f not in seen:
            seen.add(f)
            out.append(f)
    return out


def fit_device(fit: tuple, device: str) -> str:
    """Device of one fit of a batch: LightGBM always runs on the CPU."""
    return "cpu" if fit[1] in LGBM_MODELS else device


def spawn(fit: tuple, out_dir: Path, device: str = "cpu") -> int:
    cell, model, mode, seed, shared = fit
    k = key(*fit)
    cmd = [sys.executable, "-m", "spatial.planted_runner", "fit", "--cell", cell, "--model", model, "--mode", mode,
           "--seed", str(seed), "--out", str(out_dir / f"{k}.json")] + (["--shared-map"] if shared else []) + \
        ["--device", fit_device(fit, device)]
    env = dict(os.environ, PYTHONPATH=str(REPO / "src"))
    with open(out_dir / f"{k}.log", "w") as log:
        return subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=str(REPO)).returncode


def lock_sweep_present() -> bool:
    main_repo = Path(os.environ.get("SHARE_MAIN_REPO", "/Users/muralik/Documents/Programs/SHARE"))
    return (main_repo / "prereg" / "LOCK_sweep").exists()


def sweep_complete(main_repo: Path | None = None) -> bool:
    """Both sweep parts finished: PART_1_DONE and PART_2_DONE in the runner's logs (runs/sweep_part{1,2}.log or
    runs/sweep/*.log), or every record of both parts' designs present in runs/sweep/."""
    main_repo = Path(main_repo or os.environ.get("SHARE_MAIN_REPO", "/Users/muralik/Documents/Programs/SHARE"))
    runs = main_repo / "runs"
    text = ""
    for f in list(runs.glob("sweep_part*.log")) + list((runs / "sweep").glob("*.log")):
        try:
            text += f.read_text(errors="replace")
        except OSError:
            pass
    if "PART_1_DONE" in text and "PART_2_DONE" in text:
        return True
    from .sweep_runner import design

    return all((runs / "sweep" / f"{f.key}.json").exists() for part in (1, 2) for f in design(part))


def run_batch(name: str, dry_run=False, log=print, spawn_fit=None, now=time.time, past_checkpoint=False,
              out_root: Path | None = None, lock_present=None, sweep_done=None, device: str = "cpu",
              sweep_finished=False) -> int:
    spawn_fit = spawn_fit or (lambda f, d: spawn(f, d, device))
    lock_present = lock_present or lock_sweep_present
    sweep_done = sweep_done or sweep_complete
    if sweep_finished:
        sweep_done = lambda: True
        if not dry_run:
            log(SWEEP_FINISHED_LINE)
    out_dir = (out_root or OUT) / name
    out_dir.mkdir(parents=True, exist_ok=True)
    fits = plan(name)
    log(f"{name}: {len(fits)} fits")
    n_lgbm = sum(f[1] in LGBM_MODELS for f in fits)
    if device != "cpu" and n_lgbm:
        log(f"--device {device}: the {n_lgbm} LightGBM fits run on the CPU")
    if name in AFTER_SWEEP_PLANS and not dry_run and not sweep_done():
        log("the sweep has not finished (PART_1_DONE and PART_2_DONE): gate fits wait")
        return EXIT_SWEEP_RUNNING
    t_start = now()
    limit = CHECKPOINT_FACTOR * TYPICAL_HOURS.get(name, float("inf")) * 3600
    for i, f in enumerate(fits):
        k = key(*f)
        if (out_dir / f"{k}.json").exists():
            made_on = json.loads((out_dir / f"{k}.json").read_text()).get("device", "cpu")
            if made_on != fit_device(f, device):
                log(f"{k} was made on {made_on}, this batch asks for {fit_device(f, device)}: not mixing devices")
                return EXIT_DEVICE
            continue
        if dry_run:
            log(f"  {k}")
            continue
        if now() - t_start > limit and not past_checkpoint:
            log(f"CHECKPOINT: elapsed {(now() - t_start) / 3600:.2f} h > {CHECKPOINT_FACTOR} x typical "
                f"{TYPICAL_HOURS[name]} h; rerun with --past-checkpoint to continue")
            return EXIT_CHECKPOINT
        if lock_present() and not sweep_done():
            log("prereg/LOCK_sweep exists and the sweep is incomplete: pausing heavy work")
            return EXIT_LOCK_SWEEP
        import shutil

        if shutil.disk_usage(REPO).free / 2**30 < 20:
            log("free disk below 20 GB: stop")
            return EXIT_DISK
        t = now()
        rc = spawn_fit(f, out_dir)
        if rc != 0:
            log(f"FAILED {k} (exit {rc}); see {out_dir / (k + '.log')}")
            return EXIT_FAILED
        rec = json.loads((out_dir / f"{k}.json").read_text())
        log(f"[{i + 1}/{len(fits)}] {k} val={rec.get('val_metric'):.4f} {now() - t:.0f}s "
            f"rss={rec.get('peak_rss_gb')}")
        if rec.get("peak_rss_gb", 0) > MEMORY_STOP_GB:
            log("peak memory above 20 GB: stop")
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
    f.add_argument("--shared-map", action="store_true")
    f.add_argument("--device", default="cpu", choices=DEVICES)
    f.add_argument("--out", required=True)
    o = sp.add_parser("oracle")
    o.add_argument("--cell", required=True)
    o.add_argument("--out", default=None)
    b = sp.add_parser("batch")
    b.add_argument("--plan", required=True)
    b.add_argument("--dry-run", action="store_true")
    b.add_argument("--past-checkpoint", action="store_true")
    b.add_argument("--device", default="cpu", choices=DEVICES)
    b.add_argument("--sweep-finished", action="store_true",
                   help="the owner confirms that the basis-count sweep has finished: skip the sweep checks")
    gt = sp.add_parser("gates")
    gt.add_argument("--plan", default="gates2")
    a = ap.parse_args(argv)
    if a.cmd == "fit":
        rec = run_fit(a)
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        tmp = Path(a.out).with_suffix(".tmp")
        tmp.write_text(json.dumps(rec, indent=1, default=float))
        tmp.rename(a.out)
        print(json.dumps({k: rec.get(k) for k in ("task", "model", "mode", "seed", "val_metric", "wall_seconds",
                                                  "peak_rss_gb")}))
        return 0
    if a.cmd == "oracle":
        res = oracles(a.cell)
        if a.out:
            Path(a.out).parent.mkdir(parents=True, exist_ok=True)
            Path(a.out).write_text(json.dumps(res, indent=1, default=float))
        print(json.dumps(res, indent=1, default=float))
        return 0
    if a.cmd == "gates":
        from .planted_gates import gate_report

        print(gate_report(OUT / a.plan, OUT / "oracle"))
        return 0
    return run_batch(a.plan, a.dry_run, past_checkpoint=a.past_checkpoint, device=a.device,
                     sweep_finished=a.sweep_finished)


if __name__ == "__main__":
    sys.exit(main())
