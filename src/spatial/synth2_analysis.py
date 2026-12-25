"""Analysis of synth2 (docs/synth2/spec.md, "Analysis"). Copied from planted_analysis; Holm, seed statistics, the label
rules, the failure list and the basis figure are imported.

    PYTHONPATH=src python -m spatial.synth2_analysis

Reads only the records of spatial.synth2_main, synth2_runner.DELTA and the .mech.npz files. Writes
reports/synth2_results.md and .json and two exploratory figures. Refuses if a record or a delta is missing or the records
do not come from one clean commit, addendum and device; with missing records and failures on file it writes a status
report without results (exit 4), as planted_analysis.

- Unit: generator seed. The model seeds are averaged; paired differences B - A in NMAE, so positive means A is better.
  t intervals with (generator seeds - 1) df. Seed and df counts in the report come from the design, never from text.
- Families per signal cell: SHARE vs its six primary comparators (planted's five and LightGBM with rich aggregates); the six relation-aware vs relation-blind pairs.
  Labels use Holm within the family of a cell. Second column: Holm across the signal cells for the same comparison.
- Null cell: equivalence to SHARE without edges, per comparison, unadjusted.
- "SHARE has a use" in a cell: SHARE vs RGCN is labelled "difference, A better" and the mean difference exceeds delta.
  The report prints SHARE vs rich aggregates next to it. Unless SHARE beats them, the claim is limited to the graph
  baselines, and it names any graph baseline that SHARE did not beat.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np

from . import synth2_runner as P
from .analysis import _ci, _f, _p, holm, seed_stats
from .code_version import code_version
from .planted_analysis import (ATTENTION_ARMS, AWARE_BLIND, BASIS_NOTE, BASIS_SEEDS, DIFF_A, DIFF_B, EQUIVALENT,
                               NAMES as PLANTED_NAMES, NO_DIFFERENCE, PRIMARY as PLANTED_PRIMARY, RecordsRefused, _svg_page, analysis_commit_line, basis_figure, edge_type_order,
                               label_equivalence, label_family, load_failures, status_section)
from .sweep_analysis import svg_curve
from .synth2_main import OUT, describe, design

REPO = Path(__file__).resolve().parents[2]
NAMES = {**PLANTED_NAMES, "lgbm_snapshot_agg": "LightGBM snapshot + mean aggregates", P.RICH: "LightGBM snapshot + rich aggregates"}
PRIMARY = PLANTED_PRIMARY + (("share", P.RICH),)
GRAPH_BASELINES = ("rgcn", "rgat", "gat", "sage")
NULL_PAIRS = tuple((a, "share_none") for a in NAMES if a != "share_none")
EXPLORATORY = tuple(("gat", b) for b in NAMES if b != "gat") + tuple(("sage", b) for b in NAMES if b not in ("gat", "sage"))
TITLES = {"R0": "R0 reference: heavy rows (50:1), per-relation means", "C1": "C1 needle: uniform rows, top 2 rows by relevance",
          "C2": "C2 noisy neighbours: uniform rows, 55% junk",
          "N": "N null: heavy rows (50:1), no signal"}
ATTENTION_SVG, BASIS_SVG = "synth2_mechanism_attention.svg", "synth2_mechanism_basis.svg"


def n_fits_per_arm() -> int:
    return len(P.FULL_GEN_SEEDS) * len(P.FULL_MODEL_SEEDS)


def attention_note() -> str:
    return ("mean attention weight per directed edge type on the validation seeds, by cell, model and layer. Points: mean "
            f"over the {n_fits_per_arm()} fits; bars: smallest to largest fit. Each panel has its own vertical scale. A "
            "relation row has one neighbour, its node, so weights in the node to row direction are 1 by construction.")


# ---- records ---------------------------------------------------------------------------------------------------
def load_records(runs: Path) -> dict[str, dict]:
    return {k: json.loads((Path(runs) / f"{k}.json").read_text()) for k in design() if (Path(runs) / f"{k}.json").exists()}


def run_status(records: dict, failures: list[dict]) -> dict:
    """open: failed, not reopened, no record. The run is complete only with every record and no open failure."""
    missing = [k for k in design() if k not in records]
    unresolved = [e["fit"] for e in failures if not e["reopened_utc"] and not e["has_record"]]
    return dict(complete=not missing and not unresolved, n_fits=len(design()), missing=missing, open=unresolved,
                failures=failures)


def check_records(records: dict[str, dict]) -> dict:
    """Every record of the design, from one clean pinned commit, addendum and device. Returns the header fields."""
    fits = design()
    missing = [k for k in fits if k not in records]
    if missing:
        raise RecordsRefused(f"{len(missing)} of {len(fits)} records are missing: " + ", ".join(missing))
    if set(P.DELTA) != set(P.FULL_CELLS):
        raise RecordsRefused("synth2_runner.DELTA does not hold one margin per cell of the design")
    for k, f in fits.items():
        r = records[k]
        wrong = {n: r.get(n) for n, v in describe(f).items() if r.get(n) != v}
        if wrong:
            raise RecordsRefused(f"{k}: the record does not describe this fit: {wrong}")
        if r.get("metric") != "nmae":
            raise RecordsRefused(f"{k}: metric is {r.get('metric')}, expected nmae")
        for n in ("val_metric", "test_metric"):
            if not isinstance(r.get(n), (int, float)) or not math.isfinite(r[n]):
                raise RecordsRefused(f"{k}: {n} is {r.get(n)}")
        if r.get("tree_state") != "clean" or not re.fullmatch(r"[0-9a-f]{40}", r.get("git_commit") or ""):
            raise RecordsRefused(f"{k}: code version {r.get('git_commit')} ({r.get('tree_state')})")

    def one(name, rs, get=None):
        vals = {get(r) if get else r.get(name) for r in rs}
        if len(vals) != 1:
            raise RecordsRefused(f"records disagree on {name}: {sorted(map(str, vals))}")
        return vals.pop()

    everything = [records[k] for k in fits]
    graph, lgbm = ([records[k] for k, f in fits.items() if (f[1] in P.LGBM_MODELS) is is_lgbm] for is_lgbm in (False, True))
    meta = {n: one(n, everything) for n in ("code_commit", "addendum_sha256")}
    if not all(meta.values()):
        raise RecordsRefused("records hold no code commit or addendum sha256")
    if not one("base torch_version", everything, lambda r: str(r.get("torch_version") or "").split("+")[0]):
        raise RecordsRefused("records hold no torch_version")
    if not one("versions.torch", everything, lambda r: (r.get("versions") or {}).get("torch")):
        raise RecordsRefused("records hold no versions.torch")
    meta.update(torch_version_graph=one("torch_version", graph), torch_version_lgbm=one("torch_version", lgbm))
    if one("device", lgbm) != "cpu":
        raise RecordsRefused("LightGBM records must come from the cpu")
    meta.update({n: one(n, graph) for n in ("device", "gpu_name", "cuda_version")})
    meta["git_commits"] = sorted({r["git_commit"] for r in everything})  # may differ from X, and only under prereg/
    return meta


# ---- statistics ------------------------------------------------------------------------------------------------
def metric_table(records: dict, name: str) -> dict:
    """{(cell, arm): array [generator seed, model seed]}"""
    G, S, out = P.FULL_GEN_SEEDS, P.FULL_MODEL_SEEDS, {}
    for r in records.values():
        a = out.setdefault((r["cell_id"], r["arm"]), np.full((len(G), len(S)), np.nan))
        a[G.index(r["gen_seed"]), S.index(r["model_seed"])] = r[name]
    return out


def compare(T: dict, cell: str, a: str, b: str) -> dict:
    d = T[(cell, b)] - T[(cell, a)]  # NMAE: lower is better, so positive = A better
    return dict(cell=cell, a=a, b=b, delta=P.DELTA[cell], main=seed_stats(d.mean(axis=1)), sensitivity=seed_stats(d.ravel()))


def holm_across_cells(family: dict[str, list[dict]]) -> dict[str, list[dict]]:
    """Adds p_holm_cells: for each comparison, Holm over the signal cells. No label depends on it."""
    for same in zip(*family.values()):
        for c, p in zip(same, holm([c["main"]["p"] for c in same])):
            c["p_holm_cells"] = p
    return family


def share_uses(primary: dict[str, list[dict]]) -> list[str]:
    """Cells where SHARE beats RGCN (Holm within the cell) by more than delta."""
    return [cell for cell, comps in primary.items() for c in comps
            if (c["a"], c["b"]) == ("share", "rgcn") and DIFF_A in c["labels"] and c["main"]["mean"] > c["delta"]]


def arm_costs(records: dict) -> list[dict]:
    rows = []
    for arm in NAMES:
        rs = [r for r in records.values() if r["arm"] == arm]
        full = lambda name: [r.get(name) for r in rs]
        mean = lambda v: float(np.mean(v)) if all(x is not None for x in v) else None
        high = lambda v: float(max(v)) if all(x is not None for x in v) else None
        rows.append(dict(arm=arm, seconds=mean(full("seconds_total")), epochs=mean(full("epochs_run")),
                         seconds_per_epoch=mean([float(np.mean([e["seconds"] for e in r["epochs"]])) if r.get("epochs") else None
                                                 for r in rs]),
                         peak_gpu_gb=high(full("peak_gpu_memory_gb")), peak_host_gb=high(full("peak_rss_gb")),
                         parameters=sorted({r["n_params"]["total"] for r in rs if "n_params" in r})))
    return rows


def analyse(records: dict[str, dict], failures: list[dict] = ()) -> dict:
    meta = check_records(records)
    T, V, cells, signal = metric_table(records, "test_metric"), metric_table(records, "val_metric"), P.FULL_CELLS, P.signal_cells()
    arms = []
    for cell in cells:
        for arm in NAMES:
            t, v = T[(cell, arm)].mean(axis=1), V[(cell, arm)].mean(axis=1)
            arms.append(dict(cell=cell, arm=arm, mean=float(t.mean()), sd=float(t.std(ddof=1)),
                             val_mean=float(v.mean()), val_sd=float(v.std(ddof=1))))
    family = lambda cell, pairs: [compare(T, cell, a, b) for a, b in pairs]
    primary = holm_across_cells({c: label_family(family(c, PRIMARY)) for c in signal})
    return dict(
        meta=meta, status=run_status(records, list(failures)), delta=dict(P.DELTA), arms=arms, primary=primary,
        design=dict(cells=list(cells), dropped_before_gate=P.DROPPED_BEFORE_GATE,
                    dropped_at_gate=P.DROPPED_AT_GATE, arms=len(NAMES),
                    generator_seeds=list(P.FULL_GEN_SEEDS), model_seeds=list(P.FULL_MODEL_SEEDS)),
        share_uses=share_uses(primary),
        aware_blind=holm_across_cells({c: label_family(family(c, AWARE_BLIND)) for c in signal}),
        null_cell=label_equivalence(family(P.NULL_CELL, NULL_PAIRS)) if P.NULL_CELL in cells else [],
        exploratory=dict(gat_sage={c: family(c, EXPLORATORY) for c in cells},
                         costs=arm_costs(records)))


# ---- report ----------------------------------------------------------------------------------------------------
def comparison_table(comps: list[dict]) -> list[str]:
    holm_cols = [(k, t) for k, t in (("p_holm", "p (Holm, in cell)"), ("p_holm_cells", "p (Holm, across cells)")) if k in comps[0]]
    labelled = "labels" in comps[0]
    cols = ["A vs B", "Unit", "Mean", "95% interval", "90% interval", "p"] + [t for _, t in holm_cols] + ["Label"] * labelled
    L = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for c in comps:
        for main, s in ((True, c["main"]), (False, c["sensitivity"])):
            unit = f"{s['n']} generator seeds" if main else f"sensitivity, {s['n']} fits"
            L.append("| " + " | ".join([f"{NAMES[c['a']]} vs {NAMES[c['b']]}" if main else "", unit, _f(s["mean"]), _ci(s["ci95"]), _ci(s["ci90"]), _p(s["p"])]
                                       + [_p(c[k]) if main else "" for k, _ in holm_cols]
                                       + (["; ".join(c["labels"]) if main else ""] if labelled else [])) + " |")
    return L + [""]


def render_status(st: dict) -> str:
    """The report while records are missing: no result."""
    return "\n".join(["# Synth2 study: status, no results", ""] + status_section(st)
                     + ["The analysis needs every record, so no result is shown.", "",
                        f"## Missing records ({len(st['missing'])})", ""] + [f"- `{k}`" for k in st["missing"]]) + "\n"


def claim(cell: str, comps: list[dict]) -> list[str]:
    """The finding for one cell, with SHARE vs rich aggregates next to it. Only what the labels support is named."""
    vs = {c["b"]: c for c in comps if c["a"] == "share"}
    beaten, not_beaten = ([NAMES[b] for b in GRAPH_BASELINES if (DIFF_A in vs[b]["labels"]) is won] for won in (True, False))
    rich = vs[P.RICH]
    outcome = "equivalent within delta" if EQUIVALENT in rich["labels"] else "SHARE beat rich aggregates" if DIFF_A in rich["labels"] \
        else "rich aggregates beat SHARE" if DIFF_B in rich["labels"] else NO_DIFFERENCE
    who = "the graph baselines" + (f" {', '.join(beaten)} (not {', '.join(not_beaten)})" if not_beaten else "")
    if outcome == "SHARE beat rich aggregates":
        who += " and LightGBM with rich aggregates"
    s = rich["main"]
    return [f"- **{TITLES[cell]}:** SHARE beat {who} in a regime built to contain the mechanism it uses. This shows capability, "
            "not general superiority.",
            f"  - SHARE vs LightGBM with rich aggregates: **{outcome}**. Mean difference {_f(s['mean'])}, 95% interval "
            f"{_ci(s['ci95'])}, 90% interval {_ci(s['ci90'])}, δ = {rich['delta']}, p (Holm, in cell) {_p(rich['p_holm'])}; "
            f"label: {'; '.join(rich['labels'])}."]


def dropped_section(d: dict) -> list[str]:
    L = ["## Dropped cells", "",
         "Dropped before the gate: C3 (design flaw), C4u, C4h (G1). No fit was run on them. Signal-only check on generator seed 0, "
         "validation day 800, with simulated noise. G1 = mean-prediction minus oracle NMAE (needs ≥ 0.20); G2 = loss from "
         "sampling at most 10 rows per relation (needs ≤ 0.02). C4u and C4h: after the one design revision; C3: before it.", "",
         "| Cell | Reason | G1 | G2 |", "|---|---|---|---|"]
    L += [f"| {c} | {x['reason']} | {x['G1']:.3f} | {x['G2']:.3f} |" for c, x in d["dropped_before_gate"].items()] + [""]
    for c, x in d["dropped_at_gate"].items():
        L += [f"{TITLES[c]}: **{x['reason']}**. G5 = (no edges - SHARE real) / (no edges - row-oracle) needs ≥ 0.5. Validation NMAE, "
              f"generator seed 0, mean of model seeds 0 and 1: no edges {x['none']:.4f}, SHARE real {x['real']:.4f}, row-oracle "
              f"{x['row_oracle']:.4f}. The cell was not re-tuned and its test split was not used.", ""]
    return L


def use_section(res: dict) -> list[str]:
    L = ["## Does SHARE have a use in these regimes?", "",
         "Rule fixed in advance: in some cell SHARE beats RGCN with a Holm-adjusted p < 0.05 and a mean difference above δ.", ""]
    if not res["share_uses"]:
        return L + ["**No cell qualifies: SHARE has no use in these regimes.**", ""]
    for c in res["share_uses"]:
        L += claim(c, res["primary"][c] + res["aware_blind"][c])
    return L + [""]


def render(res: dict) -> str:
    m, x, d, delta = res["meta"], res["exploratory"], res["design"], res["delta"]
    cells, G, S = d["cells"], len(d["generator_seeds"]), len(d["model_seeds"])
    gpu = f" ({m['gpu_name']}, CUDA {m['cuda_version']})" if m["device"] == "cuda" else ""
    t95, t90 = (_t_quantile(q, G - 1) for q in (0.975, 0.95))
    L = ["# Synth2 study: results (test split)", ""] + status_section(res["status"]) + [
        f"Code commit (pinned): `{m['code_commit']}`; HEAD of the fits: {', '.join(f'`{c}`' for c in m['git_commits'])}; "
        f"addendum sha256: `{m['addendum_sha256']}`. Graph fits on {m['device']}{gpu}, "
        f"torch_version `{m['torch_version_graph']}`; LightGBM fits on the CPU, torch_version `{m['torch_version_lgbm']}`. "
        "**GPU runs are not bit-reproducible:** a rerun gives slightly different numbers.", ""] + analysis_commit_line(m) + [
        f"Design: {len(cells)} cells × {d['arms']} arms × {G} generator seeds × {S} model seeds = {res['status']['n_fits']} fits. "
        "Three more cells were dropped before the gate and one at it (listed below).", "",
        f"Test NMAE, lower is better. Differences are signed so that positive means A is better. Unit: generator seed ({G}), "
        f"after averaging the {S} model seeds; intervals mean ± t × SD / √{G} with {G - 1} df (t = {t95:.3f} for 95%, {t90:.3f} for "
        f"90%). The sensitivity rows use the {G * S} paired fits ({G * S - 1} df), which are not independent, and carry no label.", "",
        "Labels: *difference* = p < 0.05 after Holm within the family of the cell, and the 95% interval excludes 0; "
        "*equivalent* = the 90% interval lies strictly inside ±δ of the cell (unadjusted). *No detectable difference* = "
        "neither: the data cannot separate the arms, which does not show that they perform the same. The column *Holm, across "
        "cells* adjusts the same comparison over the signal cells; no label uses it.", "",
        "The cells were built to contain the mechanisms SHARE has, so a win shows what the encoder can represent; it is not "
        "evidence about real data. In C1 a tabular model with max or top-k features could approximate the rule; the "
        "rich-aggregate arm is included for that reason.", ""] + use_section(res) + dropped_section(d) + [
        "## Test NMAE per cell and arm (mean, SD over generator seeds)", ""]
    by = {(a["cell"], a["arm"]): a for a in res["arms"]}
    title = lambda c: f"### {TITLES[c]} (δ = {delta[c]})"

    def arm_table(mean, sd):
        return ["| Arm | " + " | ".join(cells) + " |", "|" + "---|" * (len(cells) + 1)] + [
            "| " + " | ".join([NAMES[arm]] + [f"{by[(c, arm)][mean]:.4f} ({by[(c, arm)][sd]:.4f})" for c in cells]) + " |"
            for arm in NAMES] + [""]

    L += arm_table("mean", "sd")
    for fam, head in (("primary", f"## Primary comparisons (Holm over the {len(PRIMARY)} of a cell)"),
                      ("aware_blind", f"## Relation-aware vs relation-blind (Holm over the {len(AWARE_BLIND)} of a cell)")):
        L += [head, ""]
        for c, comps in res[fam].items():
            L += [title(c), ""] + comparison_table(comps)
    if res["null_cell"]:
        L += ["## Null cell: equivalence (per comparison, unadjusted)", "",
              "*Equivalence not shown* does not say which arm is better or that they differ; read the interval.", "",
              f"{title(P.NULL_CELL)}: every arm against SHARE with no edges", ""] + comparison_table(res["null_cell"])
    L += ["## Exploratory (unadjusted, no labels, never promoted)", "", "### GAT and GraphSAGE against every arm", ""]
    for c, comps in x["gat_sage"].items():
        L += [f"#### {TITLES[c]}", ""] + comparison_table(comps)
    L += ["### Validation NMAE per cell and arm (mean, SD over generator seeds)", ""] + arm_table("val_mean", "val_sd")
    L += ["### Cost (means over all fits of an arm; memory is the largest peak)", "",
          "| Arm | Seconds per fit | Epochs | Seconds per epoch | Peak GPU GB | Peak host GB | Parameters |", "|" + "---|" * 7]
    num = lambda v, nd: "-" if v is None else f"{v:.{nd}f}"
    for c in x["costs"]:
        L.append(f"| {NAMES[c['arm']]} | {num(c['seconds'], 1)} | {num(c['epochs'], 1)} | {num(c['seconds_per_epoch'], 2)} | "
                 f"{num(c['peak_gpu_gb'], 2)} | {num(c['peak_host_gb'], 2)} | {', '.join(f'{p:,}' for p in c['parameters']) or '-'} |")
    L += ["", "### Mechanism figures (exploratory, descriptive)", ""]
    if res.get("mechanism_missing"):
        L += [f"Not drawn: {len(res['mechanism_missing'])} files are missing: " + ", ".join(res["mechanism_missing"]) + "."]
    else:
        L += [f"- `{ATTENTION_SVG}`: {attention_note()}", f"- `{BASIS_SVG}`: {BASIS_NOTE}"]
    return "\n".join(L) + "\n"


def _t_quantile(q: float, df: int) -> float:
    from scipy import stats

    return float(stats.t.ppf(q, df))


# ---- mechanism figures (exploratory) ---------------------------------------------------------------------------
def attention_figure(mech: dict) -> str:
    """mech: {(cell, arm): list of loaded .mech.npz}. One row per cell; columns are model, layer and direction."""
    scale, top, left = 0.6, 100, 16
    w, h = 560 * scale, 360 * scale + 26
    cells = [c for c in P.FULL_CELLS if any(c == k for k, _ in mech)]
    body, n_cols = [], 0
    for row, cell in enumerate(cells):
        y = top + row * (h + 24)
        body.append(f'<text x="{left}" y="{y:.0f}" font-size="14" font-weight="bold">{escape(TITLES[cell])}</text>')
        col = 0
        for arm in (a for a in ATTENTION_ARMS if (cell, a) in mech):
            fits = mech[(cell, arm)]
            if any(list(f["relations"]) != list(fits[0]["relations"]) for f in fits):
                raise ValueError(f"cell {cell}, {arm}: the fits have different edge types")
            order, A = edge_type_order(fits[0]["relations"]), np.stack([f["attention_mean"] for f in fits])
            for layer in range(A.shape[1]):
                for into in (True, False):
                    pts = []
                    for r, i in ((r, i) for side, r, i in order if side is into):
                        v = A[:, layer, i][np.isfinite(A[:, layer, i])]  # NaN: no edge of this type was sampled
                        if len(v):
                            pts.append((r, float(v.mean()), float(v.min()), float(v.max()), str(r) if r == 1 or r % 5 == 0 else ""))
                    x = left + col * w
                    direction = "rows to node" if into else "node to rows"
                    body.append(f'<text x="{x + 42:.0f}" y="{y + 20:.0f}">{NAMES[arm]}, layer {layer + 1}, {direction}</text>')
                    if pts:
                        panel = svg_curve(pts, "relation number", "mean attention weight", log_x=False)
                        body.append(f'<g transform="translate({x:.1f} {y + 26:.1f}) scale({scale})">{panel}</g>')
                    col += 1
        n_cols = max(n_cols, col)
    return _svg_page(left * 2 + n_cols * w, top + len(cells) * (h + 24) + 10,
                     "Exploratory: mean attention per directed edge type", attention_note(), body)


def mechanism_figures(runs: Path) -> tuple[dict, list[str]]:
    """({file name: svg}, missing files); no figure when a file is missing."""
    path = lambda k: Path(runs) / f"{k}.mech.npz"
    keys, first = {}, {}
    for k, f in design().items():
        d = describe(f)
        if d["arm"] in ATTENTION_ARMS:  # SHARE is the real-edges arm only
            keys.setdefault((d["cell_id"], d["arm"]), []).append(k)
            if d["arm"] == "share" and (d["gen_seed"], d["model_seed"]) == BASIS_SEEDS:
                first[d["cell_id"]] = k
    missing = [path(k).name for ks in keys.values() for k in ks if not path(k).exists()]
    if missing:
        return {}, missing

    def load(k):
        with np.load(path(k)) as z:
            return {n: z[n] for n in z.files}

    return {ATTENTION_SVG: attention_figure({ca: [load(k) for k in ks] for ca, ks in keys.items()}),
            BASIS_SVG: basis_figure({c: load(k) for c, k in first.items()})}, []


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(OUT))
    ap.add_argument("--reports", default=str(REPO / "reports"))
    a = ap.parse_args(argv)
    reports, records = Path(a.reports), load_records(Path(a.runs))
    failures = load_failures(Path(a.runs), records)
    try:
        res = analyse(records, failures)
    except RecordsRefused as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        st = run_status(records, failures)
        if st["missing"] and failures:
            (reports / "synth2_results.json").write_text(json.dumps(dict(status=st), indent=1))
            (reports / "synth2_results.md").write_text(render_status(st))
            print(f"wrote a status report without results: {reports / 'synth2_results.md'}", file=sys.stderr)
        return 4
    res["meta"]["analysis_version"] = code_version(REPO)
    figures, res["mechanism_missing"] = mechanism_figures(Path(a.runs))
    text, data = render(res), json.dumps(res, indent=1, default=float)  # everything is ready before a file is written
    (reports / "synth2_results.json").write_text(data)
    (reports / "synth2_results.md").write_text(text)
    for name, svg in figures.items():
        (reports / name).write_text(svg)
    print(f"wrote {reports / 'synth2_results.md'}, synth2_results.json and {len(figures)} mechanism figures")
    if res["mechanism_missing"]:
        print(f"WARNING: mechanism figures not drawn, {len(res['mechanism_missing'])} .mech.npz files are missing",
              file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
