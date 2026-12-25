"""One fit: (task, model, mode, seed) -> one JSON record. Run each fit in a fresh process:

    .venv/bin/python -m spatial.train --task study-adverse --model share --mode real --seed 0 --out runs/x.json

Fixed settings (same for every model; SETTINGS below): AdamW lr 1e-3, weight decay 1e-4,
gradient-norm clip 1.0, early stopping with patience 4 on the validation metric, epoch cap 50,
hidden 64, 2 layers, B = 10. Loss: binary cross-entropy (binary classification), L1
(regression). Validation metric: the task's official RelBench metric on the validation table.

Seeds: `seed` sets torch's generator (initialisation), the numpy Generator for the per-epoch
order of training seeds and for neighbour sampling, and the shuffle (mode "shuffled"). The
validation subgraphs are sampled from a Generator reset to the same state (10_000 + seed) at
every evaluation, so every epoch is scored on the same validation subgraphs.

The test split is never touched here unless `with_test=True`, which goes through
spatial.lock (and raises while the addendum is not locked).
"""
from __future__ import annotations

from spatial import assert_not_loaded

assert_not_loaded("lightgbm", "spatial.train")

import argparse
import copy
import hashlib
import json
import os
import platform
import sys
import threading
import time
from pathlib import Path

import numpy as np
import psutil
import torch

from . import controls, devices, lock
from .code_version import code_version
from .data import (METRIC_DIRECTION, STAGE_A_TASKS, TIMING_ONLY_TASKS, evaluate_split, evaluate_test_split,
                   load_dataset, labels, load_task, official_metric, seed_arrays, test_seed_arrays)
from .features import build_features
from .graph import build_graph
from .models import build, n_params
from .sampling import PLACEHOLDER_FANOUT, TemporalNeighborSampler, collate

SETTINGS = dict(
    hidden=64, n_layers=2, n_bases=10,
    lr=1e-3, weight_decay=1e-4, clip=1.0, patience=4, max_epochs=50,
    batch_size=512,  # chosen in Phase 6 (see reports/feasibility.md); frozen in the addendum
    fanouts=list(PLACEHOLDER_FANOUT),  # fanout 10 per layer (frozen); one hop per layer, see depth_settings
    eval_batch_size=1024, torch_threads=8,
)
REPO = Path(__file__).resolve().parents[2]
MEMORY_STOP_GB = 20.0  # stop rule 7 of the study prompt
FANOUT_PER_LAYER = 10  # frozen (user decision 2026-12-22)


def depth_settings(depth: int) -> dict:
    """Model depth = number of hops sampled: `depth` layers, fanout 10 at every hop."""
    return dict(n_layers=depth, fanouts=[FANOUT_PER_LAYER] * depth)


class TestEvaluationDisabled(PermissionError):
    """with_test=True without an allowed lock: no code path computes a test metric under Stage A's LOCK."""


TEST_LOCKS = (lock.SWEEP,)  # experiments whose lock may open test evaluation in fit (rel-trial)
PLANTED_TEST_LOCKS = (lock.PLANTED,)  # the only lock that opens test evaluation on planted data (data=...)


def layer_n_bases(kind: str, S: dict):
    """n_bases passed to the ported layer. full_relation_weights=True (SHARE only; sweep addendum) passes
    n_bases=None, which makes the ported SHARELayer hold one free [64, 64] matrix per directed edge type
    with no coefficients. The setting must then also say n_bases=None, so a record cannot be misread."""
    if not S.get("full_relation_weights", False):
        return S["n_bases"]
    if kind != "share":
        raise ValueError("full_relation_weights applies to SHARE only")
    if S.get("n_bases") is not None:
        raise ValueError("full_relation_weights=True needs n_bases=None in the settings")
    return None


def encoder_kwargs(S: dict, task) -> dict:
    """shared_relation_feature_map=True (planted control): every table other than the task's entity table
    shares one feature map (Linear, embeddings and bias) in the FeatureEncoder, so a relation-blind model cannot
    tell relations apart through the encoder. False or absent: no argument is passed (bit-identical)."""
    if not S.get("shared_relation_feature_map", False):
        return {}
    return dict(shared_feature_group=lambda name: None if name == task.entity_table else "relations")


class PeakRSS:
    """Samples this process's resident memory every 0.2 s."""

    def __init__(self, every=0.2):
        self.peak, self.every, self._stop = 0, every, threading.Event()
        self.p = psutil.Process(os.getpid())

    def __enter__(self):
        self.t = threading.Thread(target=self._run, daemon=True)
        self.t.start()
        return self

    def _run(self):
        while not self._stop.is_set():
            self.peak = max(self.peak, self.p.memory_info().rss)
            self._stop.wait(self.every)

    def __exit__(self, *a):
        self._stop.set()
        self.t.join()
        self.peak = max(self.peak, self.p.memory_info().rss)

    @property
    def gb(self):
        return self.peak / 2**30


def versions() -> dict:
    from importlib.metadata import version
    return dict(python=platform.python_version(), platform=platform.platform(),
                **{p: version(p) for p in ("torch", "numpy", "pandas", "relbench", "torch_geometric", "lightgbm")})


def config_hash(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:16]


def predict(model, sampler, feats, graph, seed_type, ids, t, use_edges, rng, bs, device="cpu"):
    model.eval()
    out = []
    with torch.no_grad():
        for s in range(0, len(ids), bs):
            sub = sampler.sample(seed_type, ids[s:s + bs], t[s:s + bs], rng)
            out.append(model(collate(sub, feats, graph).to(device), use_edges=use_edges))
    return torch.cat(out).cpu().numpy()


MECH_KINDS = ("share", "rgat")


class RelationAttention:
    """Mean attention weight per directed edge type and layer, accumulated over every forward pass made while the
    hooks are on (the ported layers keep only the last batch's alpha). Read-only: the hooks return nothing."""

    def __init__(self, model, n_rel: int):
        self.model, L = model, len(model.layers)
        self.total, self.count = np.zeros((L, n_rel)), np.zeros((L, n_rel), dtype=np.int64)

    def __enter__(self):
        self.handles = [layer.register_forward_hook(self._hook(i)) for i, layer in enumerate(self.model.layers)]
        return self

    def __exit__(self, *a):
        for h in self.handles:
            h.remove()

    def _hook(self, i):
        def hook(layer, args, output):
            rel, n = args[3].cpu().numpy(), self.total.shape[1]
            self.total[i] += np.bincount(rel, weights=layer.alpha.cpu().numpy().astype(np.float64), minlength=n)
            self.count[i] += np.bincount(rel, minlength=n)
        return hook

    def mean(self) -> np.ndarray:
        """[layer, relation]; NaN where no edge of the type was seen."""
        return np.divide(self.total, self.count, out=np.full(self.total.shape, np.nan), where=self.count > 0)


def save_mechanism(path, model, kind: str, edge_types: list, run_validation) -> None:
    """Exploratory mechanism summaries of the trained model: run_validation() scores the validation seeds."""
    with RelationAttention(model, len(edge_types)) as att:
        run_validation()
    arrs = dict(relations=np.array(["|".join(et) for et in edge_types]), attention_mean=att.mean(), edge_count=att.count)
    if kind == "share":  # relation-to-basis coefficients [layer, relation, basis]
        arrs["basis_coef"] = np.stack([layer.coef.detach().cpu().numpy() for layer in model.layers])
    np.savez(path, **arrs)


def fit(task_name: str, kind: str, mode: str, seed: int, max_epochs: int | None = None,
        settings: dict | None = None, with_test: bool = False, log=print, pred_path=None, test_lock=None,
        data=None, device: str = "cpu", mech_path=None) -> dict:
    """pred_path: if given, write per-entity predictions (validation at the best epoch, and test
    when with_test) to this .npz, for the entity bootstrap of the addendum.

    data: None (default) loads rel-trial and the Stage A task `task_name`, exactly as before. Otherwise a
    (dataset, task) pair from spatial.planted.make: task_name must equal the task's name, and test evaluation
    is open only under lock.PLANTED (prereg/LOCK_planted), never under LOCK or LOCK_sweep.

    device: "cpu" (default, results unchanged) or "cuda" (spatial.devices: memory fraction first, deterministic
    algorithms in warn-only mode, warnings and peak GPU memory in the record).

    mech_path: None (default) or a .npz path for the mechanism summaries (SHARE and RGAT, on the validation seeds,
    best epoch). They are computed after everything else, so no metric or prediction depends on them."""
    allowed = TEST_LOCKS if data is None else PLANTED_TEST_LOCKS
    if data is not None and getattr(data[1], "name", None) != task_name:
        raise ValueError(f"data holds task {getattr(data[1], 'name', None)}, not {task_name}")
    if with_test:
        # Test evaluation only under a lock named here and allowed for new experiments; Stage A's prereg/LOCK
        # (lock.STAGE_A, the default) never opens it. The named lock is checked before any data is loaded.
        if test_lock not in allowed:
            raise TestEvaluationDisabled(
                f"with_test=True needs test_lock in {[l.lockfile for l in allowed]}; got {test_lock}. "
                "Stage A's prereg/LOCK does not open test evaluation (owner decision, 2026-12-23).")
        lock.check_unlocked(spec=test_lock)
    S = dict(SETTINGS, **(settings or {}))
    if max_epochs is not None:
        S["max_epochs"] = max_epochs
    timing_only = task_name in TIMING_ONLY_TASKS
    if data is None and task_name not in STAGE_A_TASKS and not timing_only:
        raise ValueError(f"{task_name} is not a Stage A task")
    if timing_only and with_test:
        raise ValueError("timing-only task")
    if mech_path is not None and (kind not in MECH_KINDS or S.get("full_relation_weights")):
        raise ValueError(f"mechanism summaries are for {MECH_KINDS} with bases, not {kind}")
    dev = devices.setup(device)  # before every other torch call: the memory fraction must be the first CUDA call
    torch.set_num_threads(S["torch_threads"])
    torch.use_deterministic_algorithms(True, warn_only=dev.is_cuda)
    torch.manual_seed(seed)
    rec = dict(task=task_name, model=kind, mode=mode, seed=seed, settings=S, **code_version(),
               versions=versions(), device=dev.name, **dev.info, timing_only=timing_only,
               deterministic_algorithms=torch.are_deterministic_algorithms_enabled())
    if data is not None:
        rec["data"] = data[1].describe()
    rec["config_hash"] = config_hash({k: rec[k] for k in ("task", "model", "mode", "seed", "settings")})
    with PeakRSS() as mem, dev.capture_warnings():
        t0 = time.time()
        if data is None:
            ds = load_dataset()
            task = load_task(ds, task_name)
        else:
            ds, task = data
        db = task.get_db()
        graph = build_graph(db)
        feats = build_features(db, ds.val_timestamp)
        graph, shuffle_stats = controls.graph_for_mode(graph, mode, seed)
        ids_tr, t_tr, df_tr = seed_arrays(graph, task, "train")
        ids_va, t_va, _ = seed_arrays(graph, task, "val")
        y_tr = torch.from_numpy(labels(task, df_tr))
        rec["seconds_load_and_build"] = round(time.time() - t0, 2)
        if shuffle_stats:
            rec["shuffle"] = [{k: s[k] for k in ("relation", "n_edges", "pct_endpoint_changed", "degree_distribution_identical")}
                              for s in shuffle_stats]
        sampler = TemporalNeighborSampler(graph, controls.fanouts_for_mode(mode, S["fanouts"]))
        use_edges = mode != "none"
        model = build(kind, feats, graph.edge_types, hidden=S["hidden"], n_layers=S["n_layers"],
                      n_bases=layer_n_bases(kind, S), init_match_bases=S.get("init_match_bases"),
                      **encoder_kwargs(S, task)).to(dev.device)  # initialised on the CPU for either device
        rec["n_params"] = dict(total=n_params(model), graph_layers=n_params(model, "layers"),
                               encoder=n_params(model, "encoder"), head=n_params(model, "head"))
        opt = torch.optim.AdamW(model.parameters(), lr=S["lr"], weight_decay=S["weight_decay"])
        binary = task.task_type.value == "binary_classification"
        loss_fn = torch.nn.functional.binary_cross_entropy_with_logits if binary else torch.nn.functional.l1_loss
        metric = official_metric(task)
        better = (lambda a, b: a > b) if METRIC_DIRECTION[metric] == "higher" else (lambda a, b: a < b)
        rng = np.random.default_rng(seed)
        best, best_state, best_epoch, bad, epochs = None, None, -1, 0, []
        for ep in range(S["max_epochs"]):
            te = time.time()
            model.train()
            order = rng.permutation(len(ids_tr))
            tot, nb = 0.0, 0
            for s in range(0, len(order), S["batch_size"]):
                if mem.gb > MEMORY_STOP_GB:
                    raise MemoryError(f"stop rule: peak RSS {mem.gb:.2f} GB > {MEMORY_STOP_GB} GB")
                idx = order[s:s + S["batch_size"]]
                batch = collate(sampler.sample(task.entity_table, ids_tr[idx], t_tr[idx], rng), feats, graph).to(dev.device)
                opt.zero_grad()
                loss = loss_fn(model(batch, use_edges=use_edges), y_tr[idx].to(dev.device))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), S["clip"])
                opt.step()
                tot += loss.item() * len(idx)
                nb += 1
            t_train = time.time() - te
            tv = time.time()
            p = predict(model, sampler, feats, graph, task.entity_table, ids_va, t_va, use_edges,
                        np.random.default_rng(10_000 + seed), S["eval_batch_size"], dev.device)
            if binary:
                p = 1 / (1 + np.exp(-p))
            val = evaluate_split(task, p, "val")[metric]
            e = dict(epoch=ep, train_loss=tot / len(order), val=val, batches=nb,
                     seconds_train=round(t_train, 2), seconds_val=round(time.time() - tv, 2),
                     seconds=round(time.time() - te, 2), rss_gb_so_far=round(mem.gb, 3))
            epochs.append(e)
            log(json.dumps({k: v for k, v in e.items() if not (timing_only and k in ("val", "train_loss"))}))
            if best is None or better(val, best):
                best, best_epoch, bad = val, ep, 0
                best_val_pred = p
                best_state = copy.deepcopy(model.state_dict())
            else:
                bad += 1
                if bad >= S["patience"]:
                    break
        rec.update(metric=metric, epochs_run=len(epochs), best_epoch=best_epoch, epochs=epochs,
                   seconds_total=round(time.time() - t0, 2))
        if timing_only:
            rec["epochs"] = [{k: v for k, v in e.items() if k not in ("val", "train_loss")} for e in epochs]
        else:
            rec["val_metric"] = best
        if with_test:
            model.load_state_dict(best_state)
            lock.check_unlocked(spec=test_lock)
            ids_te, t_te, _ = test_seed_arrays(graph, task, spec=test_lock)
            p_te = predict(model, sampler, feats, graph, task.entity_table, ids_te, t_te, use_edges,
                           np.random.default_rng(20_000 + seed), S["eval_batch_size"], dev.device)
            if binary:
                p_te = 1 / (1 + np.exp(-p_te))
            rec["test_metric"] = evaluate_test_split(task, p_te, spec=test_lock)[metric]
            rec["addendum_sha256"] = lock.check_unlocked(spec=test_lock)
            rec["test_lock"] = test_lock.lockfile
        if pred_path is not None and not timing_only:
            arrs = dict(val_ids=ids_va, val_t=t_va, val_pred=best_val_pred)
            if with_test:
                arrs.update(test_ids=ids_te, test_t=t_te, test_pred=p_te)
            np.savez(pred_path, **arrs)
            rec["predictions_file"] = str(pred_path)
        if mech_path is not None:
            model.load_state_dict(best_state)
            save_mechanism(mech_path, model, kind, graph.edge_types, lambda: predict(
                model, sampler, feats, graph, task.entity_table, ids_va, t_va, use_edges,
                np.random.default_rng(10_000 + seed), S["eval_batch_size"], dev.device))
            rec["mechanism_file"] = str(mech_path)
    rec["peak_rss_gb"] = round(mem.gb, 3)
    rec.update(dev.final_fields())
    return rec


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--model", required=True, choices=["share", "rgcn", "rgat", "gat", "sage"])
    ap.add_argument("--mode", default="real", choices=list(controls.MODES))
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--max-epochs", type=int, default=None)
    ap.add_argument("--depth", type=int, default=None, help="layers = hops; fanout 10 per hop")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    rec = fit(a.task, a.model, a.mode, a.seed, max_epochs=a.max_epochs,
              settings=depth_settings(a.depth) if a.depth else None,
              log=lambda s: print(s, file=sys.stderr, flush=True))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rec, indent=1, default=float))
    print(json.dumps({k: rec.get(k) for k in ("task", "model", "mode", "seed", "val_metric", "epochs_run",
                                              "best_epoch", "seconds_total", "peak_rss_gb")}))


if __name__ == "__main__":
    main()
