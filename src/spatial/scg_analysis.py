"""SupplyGraph (SCG) analysis, modelled on spatial.aw_analysis. Turns runs/scg/main records into
reports/06-supplygraph/scg_results.md and .json.

    PYTHONPATH=src .venv/bin/python -m spatial.scg_analysis

The statistics are spatial.analysis (imported, not edited), per task:
- Six primary comparisons (spatial.analysis.PRIMARY), positive = first arm better (sign +1 ROC-AUC, -1 NMAE):
  1 SHARE vs RGCN; 2 SHARE vs RGAT; 3 SHARE real vs shuffled; 4 SHARE real vs no edges; 5 SHARE vs LightGBM +
  aggregates; 6 RGAT vs RGCN.
- Paired seed t-interval over seeds 0-9 and two-sided paired t p-value.
- Paired bootstrap over PRODUCTS, not rows: each of the 2,000 resamples draws 40 products with replacement
  (numpy.random.default_rng(20261225)) and takes all test days of every drawn product. The same resamples are used for
  every arm, seed and comparison of the task; single-class resamples (T1, T2) are redrawn and counted.
- Holm over the six within the task, separately for seed and bootstrap p-values, at 0.05.
- Labels as AW: "difference" (both Holm p < 0.05, same sign), "equivalent" (both 90% intervals strictly inside
  +-delta), otherwise "no detectable difference". delta = 0.01 absolute, for ROC-AUC and for NMAE.
- NMAE = MAE / mean actual value of the test rows, in original units (predictions in the records are already
  rescaled). As in Stage A and AW the divisor is one constant, also inside the bootstrap: it is not re-estimated per
  resample. That changes no sign and hence no bootstrap p-value, only the width of the intervals.
- Exploratory (unadjusted, no labels): GAT, GraphSAGE, LightGBM on own features.

Tasks: those not in spatial.scg_data.GATE_EXCLUDED. Test labels are read only behind the SCG lock: main() checks it
before it reads any record or data. Imports neither torch nor LightGBM.
"""
from __future__ import annotations

import argparse
import contextlib
import json
from pathlib import Path

import numpy as np

from . import analysis as SA
from . import scg_data
from .aw_analysis import RecordError, collect, fit_key

REPO = Path(__file__).resolve().parents[2]
SEEDS = tuple(range(10))
N_BOOT = 2000
BOOT_SEED = 20261225
DELTA = {t: 0.01 for t in scg_data.SCG_TASKS}
GRAPH_ARMS = (("share", "real"), ("rgcn", "real"), ("rgat", "real"), ("gat", "real"), ("sage", "real"),
              ("share", "shuffled_cohort"), ("share", "none"))
LGBM_ARMS = (("lgbm_snapshot", "tabular"), ("lgbm_snapshot_agg", "tabular"))
ARMS = GRAPH_ARMS + LGBM_ARMS
ARM_NAMES = dict(SA.ARM_NAMES)
ARM_NAMES[("share", "shuffled_cohort")] = "SHARE, shuffled"
ARM_NAMES[("lgbm_snapshot", "tabular")] = "LightGBM own features"
ARM_NAMES[("lgbm_snapshot_agg", "tabular")] = "LightGBM + aggregates"
COMPARISONS = tuple((n, ARM_NAMES[a], ARM_NAMES[b]) for n, a, b in SA.PRIMARY)


def tasks_in_plan() -> tuple[str, ...]:
    return tuple(t for t in scg_data.SCG_TASKS if t not in scg_data.GATE_EXCLUDED)


def cluster_indices(y: np.ndarray, clusters: np.ndarray, binary: bool, n_boot: int = N_BOOT, seed: int = BOOT_SEED):
    """-> ([n_boot, rows] row indices, number of redraws). A draw is as many clusters as there are, with replacement;
    each drawn cluster brings all its rows. Clusters must have equal size (40 products x 54 test days)."""
    y, clusters = np.asarray(y), np.asarray(clusters)
    if len(y) != len(clusters):
        raise ValueError(f"{len(clusters)} cluster ids for {len(y)} rows")
    names, sizes = np.unique(clusters, return_counts=True)
    if len(set(sizes)) != 1:
        raise ValueError("clusters differ in size")
    rows = np.argsort(clusters, kind="stable").reshape(len(names), sizes[0])
    rng = np.random.default_rng(seed)
    out, redraws = [], 0
    while len(out) < n_boot:
        idx = rows[rng.integers(0, len(names), size=len(names))].ravel()
        if binary and y[idx].min() == y[idx].max():
            redraws += 1
            continue
        out.append(idx)
    return np.stack(out), redraws


@contextlib.contextmanager
def _product_bootstrap(clusters: np.ndarray):
    """analyse_task draws its resamples through spatial.analysis.bootstrap_indices; swap in the product version."""
    saved = SA.bootstrap_indices
    SA.bootstrap_indices = lambda y, binary, n_boot, seed: cluster_indices(y, clusters, binary, n_boot, seed)
    try:
        yield
    finally:
        SA.bootstrap_indices = saved


def check_seeds(preds: dict) -> None:
    for arm in ARMS:
        got = tuple(sorted(preds.get(arm, {})))
        if got != SEEDS:
            raise RecordError(f"{ARM_NAMES[arm]}: seeds {got}, expected {SEEDS}")


def analyse(task: str, y: np.ndarray, products: np.ndarray, preds: dict, record_metrics: dict | None = None,
            n_boot: int = N_BOOT, boot_seed: int = BOOT_SEED) -> dict:
    check_seeds(preds)
    y = np.asarray(y, float)
    metric = scg_data.TASKS[task][1]
    with _product_bootstrap(products):
        res = SA.analyse_task(task, metric, y, preds, DELTA[task], nmae_std=float(y.mean()) if metric == "nmae" else None,
                              record_metrics=record_metrics, n_boot=n_boot, boot_seed=boot_seed, primary=SA.PRIMARY,
                              exploratory=SA.exploratory_pairs(), arm_names=ARM_NAMES)
    res["n_clusters"] = int(len(np.unique(products)))
    return res


def load_records(runs: Path, task: str) -> list[dict]:
    """All 90 main-run records of `task`; they must agree on Y, the addendum and the lock file."""
    recs = []
    for arm in ARMS:
        for s in SEEDS:
            p = Path(runs) / f"{fit_key(task, arm, s)}.json"
            if not p.exists():
                raise RecordError(f"missing record {p.name}: run_scg.py has not finished")
            r = json.loads(p.read_text())
            if (r.get("task"), r.get("model"), r.get("mode"), r.get("seed"), r.get("stage")) != (task, *arm, s, "main"):
                raise RecordError(f"{p.name}: record fields do not match its name or stage")
            if arm in GRAPH_ARMS and (r.get("layer_impl"), r.get("neighbourhood")) != ("edgewise", "full_same_day"):
                raise RecordError(f"{p.name}: not fitted on the full same-day graph with the edge-wise layer")
            recs.append(r)
    for k in ("code_commit", "addendum_sha256", "test_lock"):
        vals = {r.get(k) for r in recs}
        if len(vals) != 1 or None in vals:
            raise RecordError(f"records disagree on {k}: {sorted(map(str, vals))}")
    if recs[0]["test_lock"] != scg_data.SCG_LOCK.lockfile:
        raise RecordError(f"records were made under {recs[0]['test_lock']}")
    return recs


def render(results: dict) -> str:
    txt = SA.render(results)
    for old, new in (
            ("# Stage A results (test split)\n", "# SupplyGraph (SCG) results (test split)\n"),
            ("Generated by `spatial.analysis` as fixed in prereg/addendum.md section 12",
             "Generated by `spatial.scg_analysis` (statistics from `spatial.analysis`) as fixed in prereg/addendum_scg.md"),
            ("2,000 paired resamples of test entities",
             "2,000 paired resamples of whole products (40 clusters, all test days of each drawn product)")):
        if old not in txt:
            raise RuntimeError("spatial.analysis.render changed; update scg_analysis.render")
        txt = txt.replace(old, new, 1)
    return txt


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(REPO / "runs" / "scg" / "main"))
    ap.add_argument("--md", default=str(REPO / "reports" / "06-supplygraph" / "scg_results.md"))
    ap.add_argument("--json", default=str(REPO / "reports" / "06-supplygraph" / "scg_results.json"))
    a = ap.parse_args(argv)
    from . import lock, scg_pin
    from .runner import _git

    digest = lock.check_unlocked(spec=scg_data.SCG_LOCK)  # before any record or data is read
    scg_pin.check()
    out = dict(meta=dict(git_commit=_git(REPO, "rev-parse", "HEAD").stdout.strip(), addendum_sha256=digest), tasks=[])
    ds = scg_data.load_dataset(upto_test=True)
    for tn in tasks_in_plan():
        recs = load_records(Path(a.runs), tn)
        if recs[0]["addendum_sha256"] != digest:
            raise RecordError("records were made under a different addendum")
        if out["meta"].setdefault("code_commit", recs[0]["code_commit"]) != recs[0]["code_commit"]:
            raise RecordError("tasks were run at different code commits")
        task = scg_data.load_task(ds, tn)
        df = lock.test_table(task, spec=scg_data.SCG_LOCK).df
        preds, recm, ids = collect(recs)
        want = df[task.entity_col].to_numpy()  # node id = node key
        if not np.array_equal(want, ids):
            raise RecordError(f"{tn}: prediction rows are not the test table's, in order")
        y = df[task.target_col].to_numpy(dtype=float)  # the same float64 labels task.evaluate scored
        res = analyse(tn, y, want % scg_data.N_PRODUCTS, preds, record_metrics=recm)
        res["comparison_names"] = [f"{n}. {x} vs {z}" for n, x, z in COMPARISONS]
        out["tasks"].append(res)
    Path(a.md).parent.mkdir(parents=True, exist_ok=True)
    Path(a.json).write_text(json.dumps(out, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    Path(a.md).write_text(render(out))
    print(f"wrote {a.md} and {a.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
