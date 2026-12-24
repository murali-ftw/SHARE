"""Stage A analysis (prereg/addendum.md section 12). Turns runner records into
reports/01-stage-a-rel-trial/stageA_results.md and reports/01-stage-a-rel-trial/stageA_results.json.

    .venv/bin/python -m spatial.analysis

Reads test labels only through spatial.lock (raises TestSplitLocked until the addendum is locked).
Imports neither torch nor LightGBM.

Section 12, as implemented here (per task; tasks are separate families):
- Sign: sign = +1 for roc_auc, -1 for nmae; every difference is sign * (A - B), positive = A better.
- 12.1 seed interval: d_s = sign * (test metric of A, seed s - same for B) over the seeds both arms
  have (0..9 for primary comparisons). Mean +- t(q, n-1) * SD(d) / sqrt(n), SD with ddof 1;
  q = 0.975 (95%) and 0.95 (90%). p-value: two-sided paired t-test with n - 1 df.
- 12.2 entity bootstrap: 2,000 resamples of test entities with replacement from a fresh
  numpy.random.default_rng(20261222) per task. A resample whose labels are all one class
  (binary tasks) is replaced by the next draw of the same generator; the number of redraws is
  reported. The same index sets are used for every arm, seed and comparison of the task.
  D_b = mean over seeds of sign * (metric(A_s on b) - metric(B_s on b)); the metric is the
  official one (roc_auc: sklearn's; nmae: MAE / task.nmae_std). Intervals: percentiles
  (numpy linear interpolation) 2.5..97.5 (95%) and 5..95 (90%). Point estimate: D on the full
  test table. p = min(1, 2 * min(#{D_b <= 0} + 1, #{D_b >= 0} + 1) / (2000 + 1)).
- 12.3 Holm across the six primary comparisons at 0.05, separately for the seed p-values and
  the bootstrap p-values.
- 12.4 labels: "difference" if both Holm-adjusted p < 0.05 and both estimates have the same
  sign (in A's favour if positive); "equivalent" if both 90% intervals lie strictly inside
  (-delta, +delta); "no detectable difference" if neither. "difference" and "equivalent" can
  both apply. Exploratory comparisons get intervals and unadjusted p-values only, no labels.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

REPO = Path(__file__).resolve().parents[2]
N_BOOT = 2000
BOOT_SEED = 20261222
ALPHA = 0.05
DELTA = {"study-outcome": 0.01, "study-adverse": 0.002}
SIGN = {"roc_auc": 1.0, "nmae": -1.0}

ARM_NAMES = {
    ("share", "real"): "SHARE", ("rgcn", "real"): "RGCN", ("rgat", "real"): "RGAT",
    ("gat", "real"): "GAT", ("sage", "real"): "GraphSAGE",
    ("share", "shuffled_cohort"): "SHARE, cohort shuffle", ("share", "none"): "SHARE, no edges",
    ("share", "shuffled_global"): "SHARE, global shuffle",
    ("lgbm_snapshot", "tabular"): "LightGBM snapshot",
    ("lgbm_snapshot_agg", "tabular"): "LightGBM snapshot + aggregates",
}
PRIMARY = (
    (1, ("share", "real"), ("rgcn", "real")),
    (2, ("share", "real"), ("rgat", "real")),
    (3, ("share", "real"), ("share", "shuffled_cohort")),
    (4, ("share", "real"), ("share", "none")),
    (5, ("share", "real"), ("lgbm_snapshot_agg", "tabular")),
    (6, ("rgat", "real"), ("rgcn", "real")),
)


def exploratory_pairs() -> list[tuple]:
    pairs = [(("share", "real"), ("share", "shuffled_global")), (("share", "real"), ("lgbm_snapshot", "tabular"))]
    others = [a for a in ARM_NAMES if a not in (("gat", "real"), ("sage", "real"))]
    for x in (("gat", "real"), ("sage", "real")):
        pairs += [(x, o) for o in others]
    pairs.append((("gat", "real"), ("sage", "real")))
    return pairs


# ---- metrics ----
def auc(y: np.ndarray, p: np.ndarray) -> float:
    """ROC-AUC by average ranks (Mann-Whitney); equals sklearn.metrics.roc_auc_score."""
    pos = y == 1
    n1 = int(pos.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        raise ValueError("roc_auc undefined: one class only")
    r = stats.rankdata(p)
    return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def make_metric(metric: str, nmae_std: float | None = None):
    if metric == "roc_auc":
        return auc
    if metric == "nmae":
        return lambda y, p: float(np.abs(y - p).mean() / nmae_std)
    raise ValueError(metric)


# ---- statistics ----
def seed_stats(d: np.ndarray) -> dict:
    d = np.asarray(d, float)
    n = len(d)
    m = float(d.mean())
    sd = float(d.std(ddof=1)) if n > 1 else float("nan")
    se = sd / math.sqrt(n)
    out = dict(n=n, mean=m, sd=sd)
    for lvl, q in (("ci95", 0.975), ("ci90", 0.95)):
        h = stats.t.ppf(q, n - 1) * se
        out[lvl] = [m - h, m + h]
    if se == 0:
        out["p"] = 1.0 if m == 0 else 0.0
    else:
        out["p"] = float(2 * stats.t.sf(abs(m / se), n - 1))
    return out


def boot_stats(D: np.ndarray, point: float) -> dict:
    D = np.asarray(D, float)
    B = len(D)
    p = min(1.0, 2 * min((D <= 0).sum() + 1, (D >= 0).sum() + 1) / (B + 1))
    return dict(point=float(point), ci95=[float(np.percentile(D, 2.5)), float(np.percentile(D, 97.5))],
                ci90=[float(np.percentile(D, 5)), float(np.percentile(D, 95))], p=float(p), n_boot=B)


def holm(p: list[float]) -> list[float]:
    p = np.asarray(p, float)
    m = len(p)
    order = np.argsort(p, kind="stable")
    adj = np.empty(m)
    run = 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (m - k) * p[i]))
        adj[i] = run
    return adj.tolist()


def bootstrap_indices(y: np.ndarray, binary: bool, n_boot: int = N_BOOT, seed: int = BOOT_SEED):
    """n_boot index arrays; single-class resamples (binary) are replaced by the next draw."""
    rng = np.random.default_rng(seed)
    n = len(y)
    out, redraws = [], 0
    while len(out) < n_boot:
        idx = rng.integers(0, n, size=n)
        if binary and (y[idx].min() == y[idx].max()):
            redraws += 1
            continue
        out.append(idx)
    return np.stack(out), redraws


def labels_for(seed: dict, boot: dict, delta: float) -> list[str]:
    lab = []
    if (seed["p_holm"] < ALPHA and boot["p_holm"] < ALPHA
            and np.sign(seed["mean"]) == np.sign(boot["point"]) != 0):
        lab.append("difference, in A's favour" if seed["mean"] > 0 else "difference, in B's favour")
    if all(-delta < lo and hi < delta for lo, hi in (seed["ci90"], boot["ci90"])):
        lab.append("equivalent")
    return lab or ["no detectable difference"]


# ---- one task ----
def analyse_task(task: str, metric: str, y: np.ndarray, preds: dict, delta: float, nmae_std: float | None = None,
                 n_boot: int = N_BOOT, boot_seed: int = BOOT_SEED, record_metrics: dict | None = None,
                 primary=PRIMARY, exploratory=None, arm_names=None) -> dict:
    """preds: {(model, mode): {seed: per-entity test predictions in test-table order}}.
    record_metrics: optional {(model, mode): {seed: test metric stored in the record}}; each must
    equal the metric recomputed here on the full test table."""
    y = np.asarray(y, float)
    f = make_metric(metric, nmae_std)
    sign = SIGN[metric]
    binary = metric == "roc_auc"
    exploratory = exploratory_pairs() if exploratory is None else exploratory
    names = ARM_NAMES if arm_names is None else arm_names
    for arm, by_seed in preds.items():
        for s, p in by_seed.items():
            if len(p) != len(y):
                raise ValueError(f"{arm} seed {s}: {len(p)} predictions for {len(y)} test rows")
    full = {arm: {s: f(y, np.asarray(p, float)) for s, p in by.items()} for arm, by in preds.items()}
    if record_metrics:
        for arm, by in record_metrics.items():
            for s, v in by.items():
                if not math.isclose(v, full[arm][s], rel_tol=1e-9, abs_tol=1e-12):
                    raise ValueError(f"{arm} seed {s}: record test metric {v} != recomputed {full[arm][s]}")
    idx, redraws = bootstrap_indices(y, binary, n_boot, boot_seed)
    used = {a for pair in [(a, b) for _, a, b in primary] + list(exploratory) for a in pair if a in preds}
    boot = {}
    for arm in used:
        boot[arm] = {}
        for s, p in preds[arm].items():
            p = np.asarray(p, float)
            if metric == "nmae":
                boot[arm][s] = np.abs(y - p)[idx].mean(axis=1) / nmae_std
            else:
                boot[arm][s] = np.array([f(y[i], p[i]) for i in idx])

    def compare(a, b):
        seeds = sorted(set(preds[a]) & set(preds[b]))
        if len(seeds) < 2:
            raise ValueError(f"{a} vs {b}: fewer than 2 common seeds")
        d = np.array([sign * (full[a][s] - full[b][s]) for s in seeds])
        D = np.mean([sign * (boot[a][s] - boot[b][s]) for s in seeds], axis=0)
        point = float(np.mean([sign * (full[a][s] - full[b][s]) for s in seeds]))
        return dict(A=names.get(a, str(a)), B=names.get(b, str(b)), arm_a=list(a), arm_b=list(b),
                    seeds=seeds, seed=seed_stats(d), boot=boot_stats(D, point))

    prim = []
    for num, a, b in primary:
        c = compare(a, b)
        c["number"] = num
        prim.append(c)
    for key in ("seed", "boot"):
        for c, ph in zip(prim, holm([c[key]["p"] for c in prim])):
            c[key]["p_holm"] = ph
    for c in prim:
        c["labels"] = labels_for(c["seed"], c["boot"], delta)
    expl = [compare(a, b) for a, b in exploratory if a in preds and b in preds]
    arms = {}
    for arm, by in full.items():
        v = np.array([by[s] for s in sorted(by)])
        st = seed_stats(v)
        arms[names.get(arm, str(arm))] = dict(arm=list(arm), n=st["n"], mean=st["mean"], sd=st["sd"],
                                                 ci95=st["ci95"], per_seed={int(s): by[s] for s in sorted(by)})
    return dict(task=task, metric=metric, sign=sign, delta=delta, n_test=len(y), n_boot=n_boot, boot_seed=boot_seed,
                single_class_redraws=redraws, arms=arms, primary=prim, exploratory=expl)


# ---- report ----
def _f(x, nd=4):
    return "nan" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:+.{nd}f}"


def _ci(c, nd=4):
    return f"[{c[0]:+.{nd}f}, {c[1]:+.{nd}f}]"


def _p(p):
    return f"{p:.4f}" if p >= 1e-4 else f"{p:.1e}"


def render(results: dict) -> str:
    L = ["# Stage A results (test split)\n",
         f"Code commit (pinned): `{results['meta'].get('code_commit')}`; HEAD: `{results['meta'].get('git_commit')}`; "
         f"addendum sha256: `{results['meta'].get('addendum_sha256')}`. Generated by `spatial.analysis` as fixed in "
         "prereg/addendum.md section 12. Numbers and intervals only; no claim beyond what the intervals show.\n",
         "Differences are sign x (A - B), with sign +1 for roc_auc and -1 for nmae, so a positive value means A is "
         "better. Seed interval: paired t over seeds. Bootstrap: 2,000 paired resamples of test entities. Holm is "
         "applied within each task across the six primary comparisons, separately to the seed and bootstrap "
         "p-values. Labels: 'difference' needs both Holm-adjusted p < 0.05; 'equivalent' needs both 90% intervals "
         "inside +-delta (unadjusted, per comparison); otherwise 'no detectable difference'.\n"]
    for t in results["tasks"]:
        L.append(f"## {t['task']} ({t['metric']}, {'higher' if t['sign'] > 0 else 'lower'} is better; "
                 f"delta = {t['delta']}; {t['n_test']:,} test rows)\n")
        L.append(f"Bootstrap: {t['n_boot']} resamples, numpy default_rng({t['boot_seed']}); single-class resamples "
                 f"redrawn: {t['single_class_redraws']}.\n")
        L.append("### Test metric per arm (mean over seeds, 95% t-interval of the mean)\n")
        L += ["| Arm | Seeds | Mean | 95% interval | SD |", "|---|---|---|---|---|"]
        for name, a in t["arms"].items():
            L.append(f"| {name} | {a['n']} | {a['mean']:.4f} | [{a['ci95'][0]:.4f}, {a['ci95'][1]:.4f}] | "
                     f"{a['sd']:.4f} |")
        L.append("\n### Primary comparisons (in the order fixed by the addendum)\n")
        L += ["| # | A vs B | Seed mean | Seed 95% | Seed 90% | Seed p | Seed p (Holm) | Boot point | Boot 95% | "
              "Boot 90% | Boot p | Boot p (Holm) | Label |", "|" + "---|" * 13]
        for c in t["primary"]:
            s, b = c["seed"], c["boot"]
            L.append(f"| {c['number']} | {c['A']} vs {c['B']} | {_f(s['mean'])} | {_ci(s['ci95'])} | {_ci(s['ci90'])} "
                     f"| {_p(s['p'])} | {_p(s['p_holm'])} | {_f(b['point'])} | {_ci(b['ci95'])} | {_ci(b['ci90'])} "
                     f"| {_p(b['p'])} | {_p(b['p_holm'])} | {'; '.join(c['labels'])} |")
        L.append("\n### Exploratory comparisons (unadjusted; no labels; never primary)\n")
        L += ["| A vs B | Seeds | Seed mean | Seed 95% | Seed p | Boot point | Boot 95% | Boot p |", "|" + "---|" * 8]
        for c in t["exploratory"]:
            s, b = c["seed"], c["boot"]
            L.append(f"| {c['A']} vs {c['B']} | {len(c['seeds'])} | {_f(s['mean'])} | {_ci(s['ci95'])} | {_p(s['p'])} "
                     f"| {_f(b['point'])} | {_ci(b['ci95'])} | {_p(b['p'])} |")
        L.append("")
    if results.get("fits"):
        L.append("## Cost per arm (mean over seeds)\n")
        L += ["| Task | Arm | Parameters (total) | Seconds per fit | Epochs run | Peak RSS (GB) |", "|---|---|---|---|---|---|"]
        for r in results["fits"]:
            L.append(f"| {r['task']} | {r['arm']} | {r['params']} | {r['seconds']:.0f} | {r['epochs']} | {r['rss']:.2f} |")
        L.append("")
    return "\n".join(L) + "\n"


# ---- loading real records (needs the lock) ----
def load_records(runs: Path) -> list[dict]:
    from .runner import design

    recs = {}
    for f in design():
        p = runs / f"{f.key}.json"
        if not p.exists():
            raise FileNotFoundError(f"missing record {p.name}: run spatial.runner until it prints ALL_DONE")
        recs[f.key] = json.loads(p.read_text())
    meta_keys = ("code_commit", "addendum_sha256")
    for k in meta_keys:
        vals = {r.get(k) for r in recs.values()}
        if len(vals) != 1:
            raise ValueError(f"records disagree on {k}: {vals}")
    return list(recs.values())


def cost_rows(records: list[dict]) -> list[dict]:
    from collections import defaultdict

    g = defaultdict(list)
    for r in records:
        g[(r["task"], (r["model"], r["mode"]))].append(r)
    rows = []
    for (task, arm), rs in sorted(g.items(), key=lambda kv: (kv[0][0], list(ARM_NAMES).index(kv[0][1]))):
        par = rs[0].get("n_params", {}).get("total", "-")
        ep = [r.get("epochs_run") for r in rs if r.get("epochs_run") is not None]
        rows.append(dict(task=task, arm=ARM_NAMES[arm], params=f"{par:,}" if isinstance(par, int) else par,
                         seconds=float(np.mean([r["seconds_total"] for r in rs])),
                         epochs=f"{np.mean(ep):.1f}" if ep else "-", rss=float(np.mean([r["peak_rss_gb"] for r in rs]))))
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(REPO / "runs" / "stageA"))
    ap.add_argument("--md", default=str(REPO / "reports" / "01-stage-a-rel-trial" / "stageA_results.md"))
    ap.add_argument("--json", default=str(REPO / "reports" / "01-stage-a-rel-trial" / "stageA_results.json"))
    a = ap.parse_args(argv)
    from . import lock
    from .data import labels, load_dataset, load_task, official_metric
    from .runner import TASKS, _git

    digest = lock.check_unlocked()
    records = load_records(Path(a.runs))
    ds = load_dataset()
    out = dict(meta=dict(code_commit=records[0]["code_commit"], addendum_sha256=digest,
                         git_commit=_git(REPO, "rev-parse", "HEAD").stdout.strip()), tasks=[])
    if records[0]["addendum_sha256"] != digest:
        raise ValueError("records were made under a different addendum")
    for tn in TASKS:
        task = load_task(ds, tn)
        df = lock.test_table(task).df
        y = labels(task, df).astype(float)
        metric = official_metric(task)
        preds, recm = {}, {}
        ref_ids = None
        for r in (r for r in records if r["task"] == tn):
            z = np.load(r["predictions_file"])
            if ref_ids is None:
                ref_ids = z["test_ids"]
            elif not np.array_equal(ref_ids, z["test_ids"]):
                raise ValueError(f"{r['fit_key']}: test entities differ from the other fits")
            arm = (r["model"], r["mode"])
            preds.setdefault(arm, {})[r["seed"]] = z["test_pred"]
            recm.setdefault(arm, {})[r["seed"]] = r["test_metric"]
        out["tasks"].append(analyse_task(tn, metric, y, preds, DELTA[tn], nmae_std=getattr(task, "nmae_std", None),
                                         record_metrics=recm))
    out["fits"] = cost_rows(records)
    Path(a.json).write_text(json.dumps(out, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    Path(a.md).write_text(render(out))
    print(f"wrote {a.md} and {a.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
