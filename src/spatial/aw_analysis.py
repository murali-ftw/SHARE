"""AdventureWorks analysis (prereg/addendum_aw.md section 9), task A only. Turns runs/aw/main records into
reports/04-adventureworks/aw_results.md and .json.

    PYTHONPATH=src .venv/bin/python -m spatial.aw_analysis

The statistics are Stage A's (spatial.analysis, imported, not edited): analyse_task, seed_stats, holm,
bootstrap_indices, labels_for, render.
- Six primary comparisons, in this order (spatial.analysis.PRIMARY, unchanged), sign x (A - B), +1 for ROC-AUC:
  1 SHARE vs RGCN; 2 SHARE vs RGAT; 3 SHARE (real) vs SHARE (cohort shuffle); 4 SHARE (real) vs SHARE (no edges);
  5 SHARE vs LightGBM snapshot + aggregates; 6 RGAT vs RGCN.
- Paired seed t-interval over seeds 0-9 (t(0.975, 9), 90% with t(0.95, 9)); two-sided paired t p-value.
- Paired entity bootstrap: 2,000 resamples of test entities, numpy.random.default_rng(20261222), the same index
  sets for every arm, seed and comparison; single-class resamples redrawn and counted.
- Holm over the six within the task, separately for seed and bootstrap p-values, at 0.05.
- Labels: "difference" (both Holm p < 0.05, same sign), "equivalent" (both 90% intervals strictly inside
  +-delta, delta = 0.01 AUC), otherwise "no detectable difference".
- Exploratory (unadjusted, no labels): GAT, GraphSAGE, global shuffle, LightGBM snapshot only.

Test labels are read only through spatial.lock with the AW lock (spatial.aw_data.AW_LOCK): main() checks the lock
before it reads any record or data. Imports neither torch nor LightGBM.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .analysis import (ARM_NAMES, BOOT_SEED, N_BOOT, PRIMARY, SIGN, analyse_task, exploratory_pairs, holm,
                       render as _stage_a_render, seed_stats)

REPO = Path(__file__).resolve().parents[2]
TASKS = ("A",)  # the admissibility gate (docs/04-adventureworks/gates.md)
METRIC = {"A": "roc_auc"}
DELTA = {"A": 0.01}  # decision 12, docs/04-adventureworks/deltas.md
SEEDS = tuple(range(10))
GLOBAL_SHUFFLE_SEEDS = tuple(range(5))
GRAPH_ARMS = (("share", "real"), ("rgcn", "real"), ("rgat", "real"), ("gat", "real"), ("sage", "real"),
              ("share", "shuffled_cohort"), ("share", "none"))
LGBM_ARMS = (("lgbm_snapshot", "tabular"), ("lgbm_snapshot_agg", "tabular"))
COMPARISONS = tuple((n, ARM_NAMES[a], ARM_NAMES[b]) for n, a, b in PRIMARY)


class RecordError(ValueError):
    pass


def expected_arms() -> dict[tuple, tuple]:
    """(model, mode) -> seeds, as run_aw.py's design (75 graph fits + 20 LightGBM per task)."""
    out = {a: SEEDS for a in GRAPH_ARMS}
    out[("share", "shuffled_global")] = GLOBAL_SHUFFLE_SEEDS
    out.update({a: SEEDS for a in LGBM_ARMS})
    return out


def fit_key(task: str, arm: tuple, seed: int) -> str:
    return f"{task}__{arm[0]}__{arm[1]}__s{seed}"


def load_records(runs: Path, task: str) -> list[dict]:
    """Every record of the design for `task`; all must agree on Y, addendum sha256 and lock file."""
    recs = []
    for arm, seeds in expected_arms().items():
        for s in seeds:
            p = Path(runs) / f"{fit_key(task, arm, s)}.json"
            if not p.exists():
                raise RecordError(f"missing record {p.name}: run_aw.py has not finished")
            r = json.loads(p.read_text())
            if (r.get("task"), r.get("model"), r.get("mode"), r.get("seed")) != (task, arm[0], arm[1], s):
                raise RecordError(f"{p.name}: record fields do not match its name")
            if arm[1] != "tabular" and r.get("layer_impl") != "edgewise":
                raise RecordError(f"{p.name}: layer_impl {r.get('layer_impl')!r}, expected 'edgewise'")
            recs.append(r)
    for k in ("code_commit", "addendum_sha256", "test_lock"):
        vals = {r.get(k) for r in recs}
        if len(vals) != 1 or None in vals:
            raise RecordError(f"records disagree on {k}: {sorted(map(str, vals))}")
    return recs


def collect(records: list[dict], ids_key: str = "test_ids", pred_key: str = "test_pred",
            metric_key: str = "test_metric") -> tuple[dict, dict, np.ndarray]:
    """preds {(model, mode): {seed: array}}, stored metrics, and the common entity ids (checked equal across fits)."""
    preds, recm, ref = {}, {}, None
    for r in records:
        z = np.load(r["predictions_file"])
        ids = z[ids_key]
        if ref is None:
            ref = ids
        elif not np.array_equal(ref, ids):
            raise RecordError(f"{r.get('key', r['model'])} seed {r['seed']}: entities differ from the other fits")
        arm = (r["model"], r["mode"])
        preds.setdefault(arm, {})[int(r["seed"])] = np.asarray(z[pred_key], float)
        recm.setdefault(arm, {})[int(r["seed"])] = float(r[metric_key])
    return preds, recm, ref


def check_seeds(preds: dict) -> None:
    for arm, seeds in expected_arms().items():
        got = tuple(sorted(preds.get(arm, {})))
        if got != tuple(seeds):
            raise RecordError(f"{ARM_NAMES[arm]}: seeds {got}, expected {tuple(seeds)}")


def analyse(task: str, y: np.ndarray, preds: dict, record_metrics: dict | None = None,
            n_boot: int = N_BOOT, boot_seed: int = BOOT_SEED) -> dict:
    """Section 9 for one task: Stage A's analyse_task with the AW delta, six comparisons, Holm within the task."""
    check_seeds(preds)
    return analyse_task(task, METRIC[task], y, preds, DELTA[task], record_metrics=record_metrics,
                        n_boot=n_boot, boot_seed=boot_seed, primary=PRIMARY, exploratory=exploratory_pairs())


def seed_comparisons(records: list[dict], task: str, metric_key: str, comparisons=PRIMARY) -> list[dict]:
    """Seed-level part only (paired t over common seeds, Holm across the comparisons that have >= 2 common seeds),
    from the metric stored in each record. Used on the validation gate records in the tests; the main analysis
    is analyse()."""
    sign = SIGN[METRIC[task]]
    v = {}
    for r in records:
        if r.get("task") == task and metric_key in r:
            v.setdefault((r["model"], r["mode"]), {})[int(r["seed"])] = float(r[metric_key])
    out = []
    for n, a, b in comparisons:
        seeds = sorted(set(v.get(a, {})) & set(v.get(b, {})))
        if len(seeds) < 2:
            continue
        d = np.array([sign * (v[a][s] - v[b][s]) for s in seeds])
        out.append(dict(number=n, A=ARM_NAMES[a], B=ARM_NAMES[b], seeds=seeds, seed=seed_stats(d)))
    for c, ph in zip(out, holm([c["seed"]["p"] for c in out])):
        c["seed"]["p_holm"] = ph
    return out


def render(results: dict) -> str:
    txt = _stage_a_render(results)
    old_title, new_title = "# Stage A results (test split)\n", "# AdventureWorks results, task A (test split)\n"
    old_src = "prereg/addendum.md section 12"
    if not txt.startswith(old_title) or old_src not in txt:
        raise RuntimeError("spatial.analysis.render changed; update aw_analysis.render")
    txt = new_title + txt[len(old_title):]
    return txt.replace("Generated by `spatial.analysis` as fixed in " + old_src,
                       "Generated by `spatial.aw_analysis` (Stage A statistics from `spatial.analysis`) as fixed in "
                       "prereg/addendum_aw.md section 9", 1)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(REPO / "runs" / "aw" / "main"))
    ap.add_argument("--md", default=str(REPO / "reports" / "04-adventureworks" / "aw_results.md"))
    ap.add_argument("--json", default=str(REPO / "reports" / "04-adventureworks" / "aw_results.json"))
    a = ap.parse_args(argv)
    from . import aw_data, aw_pin, lock
    from .data import labels
    from .graph import build_graph
    from .runner import _git

    digest = lock.check_unlocked(spec=aw_data.AW_LOCK)  # before any record or data is read
    aw_pin.check()
    out = dict(meta=dict(git_commit=_git(REPO, "rev-parse", "HEAD").stdout.strip(), addendum_sha256=digest), tasks=[])
    ds = aw_data.load_dataset()
    graph = build_graph(aw_data.get_database())
    for tn in TASKS:
        recs = load_records(Path(a.runs), tn)
        if recs[0]["addendum_sha256"] != digest:
            raise RecordError("records were made under a different addendum")
        out["meta"]["code_commit"] = recs[0]["code_commit"]
        task = aw_data.load_task(ds, tn)
        df = lock.test_table(task, spec=aw_data.AW_LOCK).df
        y = labels(task, df).astype(float)
        preds, recm, ids = collect(recs)
        want = graph.node_index[task.entity_table].get_indexer(df[task.entity_col].to_numpy())
        if not np.array_equal(want, ids):
            raise RecordError(f"{tn}: prediction entities are not the test table's, in order")
        res = analyse(tn, y, preds, record_metrics=recm)
        res["comparison_names"] = [f"{n}. {x} vs {z}" for n, x, z in COMPARISONS]
        out["tasks"].append(res)
    Path(a.md).parent.mkdir(parents=True, exist_ok=True)
    Path(a.json).write_text(json.dumps(out, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    Path(a.md).write_text(render(out))
    print(f"wrote {a.md} and {a.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
