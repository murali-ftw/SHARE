"""Basis-count sweep analysis (prereg/addendum_sweep.md sections 6, 8, 9, 10). Uses the Stage A statistics
unchanged (`spatial.analysis.analyse_task`: paired seed t-intervals, paired entity bootstrap with 2,000
resamples and default_rng(20261222), Holm within the task over the three primary comparisons, labels).

    .venv/bin/python -m spatial.sweep_analysis --task study-outcome     # after Part 1
    .venv/bin/python -m spatial.sweep_analysis --task study-adverse     # after Part 2

Writes reports/02-basis-sweep/sweep_results_<task>.md, .json and two SVG figures. Test labels are read only through
prereg/LOCK_sweep. The B = 10 arm is the 10 Stage A SHARE records of the task, matched by explicit fields
(section 6), never by config_hash.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from .analysis import DELTA, analyse_task

REPO = Path(__file__).resolve().parents[2]
STAGE_A_CODE_COMMIT = "c40d7719cd644e15b60002f5d4890dc0613ab11f"
ORDER = ("B1", "B2", "B4", "B8", "B10", "B30")
B_VALUE = {"B1": 1, "B2": 2, "B4": 4, "B8": 8, "B10": 10, "B30": 30}
ARM = {a: ("share", a) for a in ORDER}
NAMES = {ARM[a]: (f"SHARE B = {B_VALUE[a]}" if a != "B30" else "SHARE B = 30 (free per relation)") for a in ORDER}
NAMES[ARM["B10"]] = "SHARE B = 10 (Stage A records)"
PRIMARY = ((1, ARM["B10"], ARM["B30"]), (2, ARM["B4"], ARM["B30"]), (3, ARM["B1"], ARM["B30"]))
EXPLORATORY = [(ARM["B2"], ARM["B30"]), (ARM["B8"], ARM["B30"]), (ARM["B1"], ARM["B10"])]
DISCLOSURE = ("Every difference involving an arm other than B = 10 is reported with the section 5.1 disclosure: "
              "per-relation starting scales still differ between the basis path and the free path (only the "
              "variance over all entries of W_r is matched to B = 10).")


class ReuseRefused(ValueError):
    pass


def match_stage_a(records: list[dict], task: str, sweep_settings: dict) -> dict[int, dict]:
    """Section 6: exactly one Stage A record per seed 0..9 with these explicit fields."""
    allowed_extra = {"full_relation_weights", "init_match_bases"}
    out = {}
    for r in records:
        s = r.get("settings", {})
        if not (r.get("task") == task and r.get("model") == "share" and r.get("mode") == "real"
                and r.get("seed") in range(10) and s.get("n_bases") == 10 and s.get("n_layers") == 3
                and s.get("fanouts") == [10, 10, 10] and r.get("code_commit") == STAGE_A_CODE_COMMIT):
            continue
        if s.get("full_relation_weights"):
            raise ReuseRefused(f"seed {r['seed']}: full_relation_weights set in a B = 10 record")
        keys = (set(s) | set(sweep_settings)) - allowed_extra - {"n_bases"}
        bad = sorted(k for k in keys if s.get(k) != sweep_settings.get(k))
        if bad:
            raise ReuseRefused(f"seed {r['seed']}: settings differ from the sweep's: {bad}")
        if r["seed"] in out:
            raise ReuseRefused(f"seed {r['seed']}: more than one matching Stage A record")
        out[r["seed"]] = r
    missing = sorted(set(range(10)) - set(out))
    if missing:
        raise ReuseRefused(f"no matching Stage A record for seeds {missing}")
    return out


def curve_shape(means: dict[str, float], sign: float, delta: float) -> str:
    """Section 9 rule on sign-adjusted seed means (higher is better)."""
    m = {a: sign * means[a] for a in ORDER}
    best = max(m, key=m.get)
    if max(m.values()) - min(m.values()) < delta:
        return "flat"
    if best == "B30":
        return "rising"
    if best == "B1":
        return "falling"
    if m["B1"] <= m[best] - delta and m["B30"] <= m[best] - delta:
        return "peak"
    return "plateau"


def svg_curve(points: list[tuple], xlabel: str, ylabel: str, log_x: bool = True) -> str:
    """points: (x, mean, lo, hi, label). Plain SVG, no plotting library."""
    W, H, L, R, T, B = 560, 360, 70, 20, 20, 50
    xs = [math.log10(p[0]) if log_x else p[0] for p in points]
    ys = [v for p in points for v in p[2:4]]
    x0, x1 = min(xs), max(xs)
    y0, y1 = min(ys), max(ys)
    pad = (y1 - y0) * 0.1 or 0.01
    y0, y1 = y0 - pad, y1 + pad
    X = lambda x: L + (x - x0) / ((x1 - x0) or 1) * (W - L - R)
    Y = lambda y: T + (y1 - y) / (y1 - y0) * (H - T - B)
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" font-family="sans-serif" font-size="11">',
         f'<rect width="{W}" height="{H}" fill="white"/>',
         f'<line x1="{L}" y1="{H-B}" x2="{W-R}" y2="{H-B}" stroke="#444"/>',
         f'<line x1="{L}" y1="{T}" x2="{L}" y2="{H-B}" stroke="#444"/>']
    for k in range(5):
        yv = y0 + (y1 - y0) * k / 4
        o.append(f'<text x="{L-6}" y="{Y(yv)+4:.1f}" text-anchor="end">{yv:.4f}</text>')
    path = " ".join(f"{X(x):.1f},{Y(p[1]):.1f}" for x, p in zip(xs, points))
    o.append(f'<polyline points="{path}" fill="none" stroke="#2a6fb0" stroke-width="1.5"/>')
    for x, p in zip(xs, points):
        o.append(f'<line x1="{X(x):.1f}" y1="{Y(p[2]):.1f}" x2="{X(x):.1f}" y2="{Y(p[3]):.1f}" stroke="#2a6fb0"/>')
        o.append(f'<circle cx="{X(x):.1f}" cy="{Y(p[1]):.1f}" r="3.5" fill="#2a6fb0"/>')
        o.append(f'<text x="{X(x):.1f}" y="{H-B+16}" text-anchor="middle">{p[4]}</text>')
    o.append(f'<text x="{(L+W-R)/2}" y="{H-8}" text-anchor="middle">{xlabel}</text>')
    o.append(f'<text x="14" y="{(T+H-B)/2}" text-anchor="middle" transform="rotate(-90 14 {(T+H-B)/2})">{ylabel}</text>')
    o.append("</svg>")
    return "\n".join(o) + "\n"


def analyse(task: str, metric: str, y: np.ndarray, sweep_recs: list[dict], stage_a_recs: dict[int, dict],
            load_pred, nmae_std: float | None) -> dict:
    """load_pred(record) -> (test_ids, test_pred)."""
    preds, recm, ids_ref, params = {}, {}, None, {}
    rows = [(r["arm"], r) for r in sweep_recs] + [("B10", r) for r in stage_a_recs.values()]
    for arm, r in rows:
        ids, p = load_pred(r)
        if ids_ref is None:
            ids_ref = ids
        elif not np.array_equal(ids_ref, ids):
            raise ValueError(f"{arm} seed {r['seed']}: test entities differ from the other fits")
        preds.setdefault(ARM[arm], {})[r["seed"]] = p
        recm.setdefault(ARM[arm], {})[r["seed"]] = r["test_metric"]
        params[arm] = r.get("n_params", {}).get("total")
    for arm in ORDER:
        if sorted(preds.get(ARM[arm], {})) != list(range(10)):
            raise ValueError(f"{arm}: seeds {sorted(preds.get(ARM[arm], {}))}, need 0..9")
    res = analyse_task(task, metric, y, preds, DELTA[task], nmae_std=nmae_std, record_metrics=recm,
                       primary=PRIMARY, exploratory=EXPLORATORY, arm_names=NAMES)
    means = {a: res["arms"][NAMES[ARM[a]]]["mean"] for a in ORDER}
    res["curve"] = [dict(arm=a, B=B_VALUE[a], params=params[a], **{k: res["arms"][NAMES[ARM[a]]][k]
                    for k in ("mean", "ci95", "sd", "n")}) for a in ORDER]
    res["curve_shape"] = curve_shape(means, res["sign"], DELTA[task])
    res["disclosure"] = DISCLOSURE
    return res


def render(res: dict, meta: dict, cost: list[dict]) -> str:
    from .analysis import _ci, _f, _p

    t = res
    L = [f"# Basis-count sweep results: {t['task']} (test split)\n",
         f"Code commit (pinned): `{meta['code_commit']}`; HEAD: `{meta['git_commit']}`; addendum sha256: "
         f"`{meta['addendum_sha256']}`. Generated by `spatial.sweep_analysis` as fixed in prereg/addendum_sweep.md "
         "sections 8 to 10. Numbers and intervals only.\n",
         f"{t['metric']}, {'higher' if t['sign'] > 0 else 'lower'} is better; delta = {t['delta']}; "
         f"{t['n_test']:,} test rows. Differences are sign x (A - B), positive = A better. Bootstrap: "
         f"{t['n_boot']} resamples, default_rng({t['boot_seed']}); single-class resamples redrawn: "
         f"{t['single_class_redraws']}. Holm across the three primary comparisons of this task.\n",
         f"**Disclosure.** {t['disclosure']}\n",
         "## Test metric per arm (mean over seeds 0 to 9, 95% t-interval)\n",
         "| Arm | Parameters (total) | Mean | 95% interval | SD |", "|---|---|---|---|---|"]
    for c in t["curve"]:
        L.append(f"| {NAMES[ARM[c['arm']]]} | {c['params']:,} | {c['mean']:.4f} | [{c['ci95'][0]:.4f}, "
                 f"{c['ci95'][1]:.4f}] | {c['sd']:.4f} |")
    L += ["\n## Primary comparisons\n",
          "| # | A vs B | Seed mean | Seed 95% | Seed 90% | Seed p | Seed p (Holm) | Boot point | Boot 95% | "
          "Boot 90% | Boot p | Boot p (Holm) | Label |", "|" + "---|" * 13]
    for c in t["primary"]:
        s, b = c["seed"], c["boot"]
        L.append(f"| {c['number']} | {c['A']} vs {c['B']} | {_f(s['mean'])} | {_ci(s['ci95'])} | {_ci(s['ci90'])} "
                 f"| {_p(s['p'])} | {_p(s['p_holm'])} | {_f(b['point'])} | {_ci(b['ci95'])} | {_ci(b['ci90'])} "
                 f"| {_p(b['p'])} | {_p(b['p_holm'])} | {'; '.join(c['labels'])} |")
    L += ["\n## Exploratory (unadjusted; no labels)\n",
          "| A vs B | Seed mean | Seed 95% | Seed p | Boot point | Boot 95% | Boot p |", "|" + "---|" * 7]
    for c in t["exploratory"]:
        s, b = c["seed"], c["boot"]
        L.append(f"| {c['A']} vs {c['B']} | {_f(s['mean'])} | {_ci(s['ci95'])} | {_p(s['p'])} | {_f(b['point'])} "
                 f"| {_ci(b['ci95'])} | {_p(b['p'])} |")
    L += [f"\nCurve shape by the section 9 rule (a description of seed means, not a test): **{t['curve_shape']}**.\n",
          f"Figures: `sweep_{t['task']}_by_B.svg` (metric against B), `sweep_{t['task']}_by_params.svg` "
          "(metric against total parameters); points are seed means, bars 95% t-intervals.\n",
          "## Cost per arm (mean over seeds)\n",
          "| Arm | Seconds per fit | Epochs run | Peak RSS (GB) |", "|---|---|---|---|"]
    for c in cost:
        L.append(f"| {c['arm']} | {c['seconds']:.0f} | {c['epochs']:.1f} | {c['rss']:.2f} |")
    return "\n".join(L) + "\n"


def cost_rows(sweep_recs, stage_a_recs) -> list[dict]:
    rows = []
    groups = {a: [r for r in sweep_recs if r["arm"] == a] for a in ORDER if a != "B10"}
    groups["B10"] = list(stage_a_recs.values())
    for a in ORDER:
        rs = groups[a]
        rows.append(dict(arm=NAMES[ARM[a]], seconds=float(np.mean([r["seconds_total"] for r in rs])),
                         epochs=float(np.mean([r["epochs_run"] for r in rs])),
                         rss=float(np.mean([r["peak_rss_gb"] for r in rs]))))
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=["study-outcome", "study-adverse"])
    ap.add_argument("--runs", default=str(REPO / "runs" / "sweep"))
    ap.add_argument("--stage-a-runs", default=str(REPO / "runs" / "stageA"))
    ap.add_argument("--reports", default=str(REPO / "reports" / "02-basis-sweep"))
    a = ap.parse_args(argv)
    from . import lock
    from .data import labels, load_dataset, load_task, official_metric
    from .runner import _git
    from .sweep_runner import PART_TASK, design

    digest = lock.check_unlocked(spec=lock.SWEEP)
    part = {v: k for k, v in PART_TASK.items()}[a.task]
    runs = Path(a.runs)
    sweep_recs = []
    for f in design(part):
        p = runs / f"{f.key}.json"
        if not p.exists():
            raise FileNotFoundError(f"missing record {p.name}: Part {part} is not complete")
        sweep_recs.append(json.loads(p.read_text()))
    for k in ("code_commit", "addendum_sha256"):
        if len({r.get(k) for r in sweep_recs}) != 1:
            raise ValueError(f"sweep records disagree on {k}")
    if sweep_recs[0]["addendum_sha256"] != digest:
        raise ValueError("sweep records were made under a different addendum")
    stage_a_all = [json.loads(p.read_text()) for p in Path(a.stage_a_runs).glob(f"{a.task}__share__real__s*.json")]
    stage_a = match_stage_a(stage_a_all, a.task, next(r["settings"] for r in sweep_recs if r["arm"] == "B1"))
    ds = load_dataset()
    task = load_task(ds, a.task)
    df = lock.test_table(task, spec=lock.SWEEP).df
    y = labels(task, df).astype(float)

    def load_pred(r):
        z = np.load(r["predictions_file"])
        return z["test_ids"], z["test_pred"]

    res = analyse(a.task, official_metric(task), y, sweep_recs, stage_a, load_pred, getattr(task, "nmae_std", None))
    meta = dict(code_commit=sweep_recs[0]["code_commit"], addendum_sha256=digest,
                git_commit=_git(REPO, "rev-parse", "HEAD").stdout.strip())
    cost = cost_rows(sweep_recs, stage_a)
    rep = Path(a.reports)
    stem = f"sweep_results_{a.task}"
    (rep / f"{stem}.json").write_text(json.dumps(dict(meta=meta, result=res, cost=cost), indent=1,
                                                 default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    (rep / f"{stem}.md").write_text(render(res, meta, cost))
    ylab = f"test {res['metric']}"
    pts = [(c["B"], c["mean"], c["ci95"][0], c["ci95"][1], f"B={c['B']}") for c in res["curve"]]
    (rep / f"sweep_{a.task}_by_B.svg").write_text(svg_curve(pts, "B (log scale; 30 = free per relation)", ylab))
    pts = [(c["params"], c["mean"], c["ci95"][0], c["ci95"][1], f"B={c['B']}") for c in res["curve"]]
    (rep / f"sweep_{a.task}_by_params.svg").write_text(svg_curve(pts, "total parameters (log scale)", ylab))
    print(f"wrote {rep / stem}.md, .json and two SVG figures")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
