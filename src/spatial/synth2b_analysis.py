"""Analysis of synth2b (T3 and T3p; prereg/addendum_synth2b.md). Mirrors synth2_analysis; the statistics, label rules,
comparison families and tables that do not depend on synth2's design are imported from it, not copied.

    PYTHONPATH=src python -m spatial.synth2b_analysis

Stops before any record is read unless the synth2b lock is valid. Then reads the records of spatial.synth2b_main,
synth2b_runner.DELTA, the .mech.npz files and, for one descriptive table, reports/synth2_results.json (read only). Writes
reports/synth2b_results.md and .json and two exploratory figures. No test label is opened here: the records hold the metrics.

Refuses (exit 4) if a record or a delta is missing, or a record comes from another code commit or addendum than the
lock's, from a dirty tree, from mixed devices, or, for a graph fit, not from the edge-wise layers. With missing records
and failures on file it writes a status report without results.

- Unit: generator seed. The model seeds are averaged; paired differences B - A in NMAE, so positive means A is better.
- Family per cell, Holm within the cell: SHARE vs its six primary comparators (synth2's). Named contrast: SHARE vs RGAT.
  Second family: the six relation-aware vs relation-blind pairs. Holm across cells is a second column; no label uses it.
- H1, controls: SHARE beats the cohort shuffle and no edges, each labelled a difference and larger than delta. Without H1 no
  claim is made for the cell.
- "SHARE has a use over RGAT" in a cell: H1 holds, SHARE vs RGAT is labelled "difference, A better" and the mean exceeds delta.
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
from . import synth2b_runner as B
from .analysis import _ci, _f, _p, seed_stats
from .code_version import code_version
from .lock import TestSplitLocked
from .planted_analysis import (ATTENTION_ARMS, AWARE_BLIND, BASIS_NOTE, BASIS_SEEDS, DIFF_A, DIFF_B, EQUIVALENT, NO_DIFFERENCE,
                               RecordsRefused, _svg_page, analysis_commit_line, basis_figure, edge_type_order, label_family,
                               load_failures, status_section)
from .runner import RunRefused
from .sweep_analysis import svg_curve
from .synth2_analysis import EXPLORATORY, NAMES, PRIMARY, _t_quantile, arm_costs, comparison_table, holm_across_cells
from .synth2b_main import LAYER_IMPL, OUT, describe, design, pinned

REPO = Path(__file__).resolve().parents[2]
TITLES = {"T3": "T3: thin and noisy, R = 60, top 2 rows by relevance (the C1 rule)",
          "T3p": "T3p: thin and plain, R = 60, per-relation means of all rows (the R0 rule)"}
NAMED = ("share", "rgat")
ATTENTION_SVG, BASIS_SVG = "synth2b_mechanism_attention.svg", "synth2b_mechanism_basis.svg"
REFERENCE_CELLS = {"C1": dict(R=30, rows="10,000", rule="top 2 rows by relevance"),
                   "R0": dict(R=30, rows="1,839 to 92,004 (heavy, 50:1)", rule="per-relation means")}
CELL_INFO = {"T3": dict(R=60, rows="5,000", rule="top 2 rows by relevance"),
             "T3p": dict(R=60, rows="5,000", rule="per-relation means")}
GATE_G5 = {"T3 (R = 60)": 0.598, "T1 (R = 100)": 0.482, "T2 (R = 300)": 0.227}  # the noisy rule, from the gate table


def attention_note() -> str:
    n = len(B.FULL_GEN_SEEDS) * len(B.FULL_MODEL_SEEDS)
    return ("mean attention weight per directed edge type on the validation seeds, by cell, model and layer. Points: mean "
            f"over the {n} fits; bars: smallest to largest fit. Each panel has its own vertical scale. A relation row has "
            "one neighbour, its node, so weights in the node to row direction are 1 by construction.")


# ---- records ---------------------------------------------------------------------------------------------------
def load_records(runs: Path) -> dict[str, dict]:
    return {k: json.loads((Path(runs) / f"{k}.json").read_text()) for k in design() if (Path(runs) / f"{k}.json").exists()}


def run_status(records: dict, failures: list[dict]) -> dict:
    """open: failed, not reopened, no record. The run is complete only with every record and no open failure."""
    missing = [k for k in design() if k not in records]
    unresolved = [e["fit"] for e in failures if not e["reopened_utc"] and not e["has_record"]]
    return dict(complete=not missing and not unresolved, n_fits=len(design()), missing=missing, open=unresolved,
                failures=failures)


def check_records(records: dict[str, dict], pin: dict) -> dict:
    """Every record of the design, from the lock's code commit and addendum, one device and the edge-wise layers. Returns
    the header fields."""
    fits = design()
    missing = [k for k in fits if k not in records]
    if missing:
        raise RecordsRefused(f"{len(missing)} of {len(fits)} records are missing: " + ", ".join(missing))
    if set(B.DELTA) != set(B.FULL_CELLS):
        raise RecordsRefused("synth2b_runner.DELTA does not hold one margin per cell of the design")
    for k, f in fits.items():
        r = records[k]
        wrong = {n: r.get(n) for n, v in describe(f).items() if r.get(n) != v}
        if wrong:
            raise RecordsRefused(f"{k}: the record does not describe this fit: {wrong}")
        for n in ("code_commit", "addendum_sha256"):
            if r.get(n) != pin[n]:
                raise RecordsRefused(f"{k}: {n} is {r.get(n)}, the lock has {pin[n]}")
        if f[1] not in P.LGBM_MODELS and r.get("layer_impl") != LAYER_IMPL:
            raise RecordsRefused(f"{k}: layer_impl is {r.get('layer_impl')}, expected {LAYER_IMPL}")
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
    if not one("base torch_version", everything, lambda r: str(r.get("torch_version") or "").split("+")[0]):
        raise RecordsRefused("records hold no torch_version")
    if not one("versions.torch", everything, lambda r: (r.get("versions") or {}).get("torch")):
        raise RecordsRefused("records hold no versions.torch")
    meta = dict(pin, torch_version_graph=one("torch_version", graph), torch_version_lgbm=one("torch_version", lgbm),
                layer_impl=one("layer_impl", graph))
    if one("device", lgbm) != "cpu":
        raise RecordsRefused("LightGBM records must come from the cpu")
    meta.update({n: one(n, graph) for n in ("device", "gpu_name", "cuda_version")})
    meta["git_commits"] = sorted({r["git_commit"] for r in everything})  # may differ from X, and only under prereg/
    return meta


# ---- statistics ------------------------------------------------------------------------------------------------
def metric_table(records: dict, name: str) -> dict:
    """{(cell, arm): array [generator seed, model seed]}"""
    G, S, out = B.FULL_GEN_SEEDS, B.FULL_MODEL_SEEDS, {}
    for r in records.values():
        a = out.setdefault((r["cell_id"], r["arm"]), np.full((len(G), len(S)), np.nan))
        a[G.index(r["gen_seed"]), S.index(r["model_seed"])] = r[name]
    return out


def compare(T: dict, cell: str, a: str, b: str) -> dict:
    d = T[(cell, b)] - T[(cell, a)]  # NMAE: lower is better, so positive = A better
    return dict(cell=cell, a=a, b=b, delta=B.DELTA[cell], main=seed_stats(d.mean(axis=1)), sensitivity=seed_stats(d.ravel()))


def pick(comps: list[dict], a: str, b: str) -> dict:
    return next(c for c in comps if (c["a"], c["b"]) == (a, b))


def beats_by_delta(c: dict) -> bool:
    return DIFF_A in c["labels"] and c["main"]["mean"] > c["delta"]


def controls_hold(comps: list[dict]) -> bool:
    """H1: SHARE beats both of its controls by more than delta."""
    return all(beats_by_delta(pick(comps, "share", b)) for b in ("share_shuffled", "share_none"))


def outcome(c: dict) -> str:
    """One phrase for one comparison. "equivalent within delta" comes first, as in synth2_analysis.claim: a difference
    can be significant and still lie inside delta. The label column always shows both."""
    a, b = NAMES[c["a"]], NAMES[c["b"]]
    return "equivalent within delta" if EQUIVALENT in c["labels"] else f"difference, {a} better" if DIFF_A in c["labels"] \
        else f"difference, {b} better" if DIFF_B in c["labels"] else NO_DIFFERENCE


def reference(root: Path = REPO) -> dict:
    """Test NMAE of SHARE, RGAT and RGCN in synth2's C1 and R0, from its committed result file; {"why": ...} if it cannot be
    read or is not the locked study's. Read only."""
    path, lockfile = Path(root) / "reports" / "synth2_results.json", Path(root) / "prereg" / "LOCK_synth2"
    try:
        d, digest = json.loads(path.read_text()), lockfile.read_text().split()[0]
        if not d["status"]["complete"] or d["meta"]["addendum_sha256"] != digest:
            return dict(why=f"{path.name} is not a complete result under prereg/LOCK_synth2")
        by, cells = {(a["cell"], a["arm"]): a for a in d["arms"]}, {}
        for c in REFERENCE_CELLS:
            diffs = {x["b"]: x["main"] for x in d["primary"][c] if x["a"] == "share"}
            cells[c] = dict({arm: {k: by[(c, arm)][k] for k in ("mean", "sd")} for arm in ("share", "rgat", "rgcn")},
                            vs_rgat=diffs["rgat"], vs_rgcn=diffs["rgcn"])
        return dict(cells=cells, code_commit=d["meta"]["code_commit"])
    except (OSError, ValueError, KeyError, IndexError, TypeError) as e:
        return dict(why=f"{path.name} could not be read ({type(e).__name__})")


def analyse(records: dict[str, dict], pin: dict, failures: list[dict] = (), ref: dict | None = None) -> dict:
    meta, cells = check_records(records, pin), B.FULL_CELLS
    T, V, arms = metric_table(records, "test_metric"), metric_table(records, "val_metric"), []
    for cell in cells:
        for arm in NAMES:
            t, v = T[(cell, arm)].mean(axis=1), V[(cell, arm)].mean(axis=1)
            arms.append(dict(cell=cell, arm=arm, mean=float(t.mean()), sd=float(t.std(ddof=1)),
                             val_mean=float(v.mean()), val_sd=float(v.std(ddof=1))))
    family = lambda cell, pairs: [compare(T, cell, a, b) for a, b in pairs]
    primary = holm_across_cells({c: label_family(family(c, PRIMARY)) for c in cells})
    controls = {c: controls_hold(comps) for c, comps in primary.items()}
    return dict(
        meta=meta, status=run_status(records, list(failures)), delta=dict(B.DELTA), arms=arms, primary=primary,
        design=dict(cells=list(cells), dropped_before_gate=B.DROPPED_BEFORE_GATE, dropped_at_gate=B.DROPPED_AT_GATE,
                    arms=len(NAMES), generator_seeds=list(B.FULL_GEN_SEEDS), model_seeds=list(B.FULL_MODEL_SEEDS)),
        controls_hold=controls,
        uses_over_rgat=[c for c, comps in primary.items() if controls[c] and beats_by_delta(pick(comps, *NAMED))],
        aware_blind=holm_across_cells({c: label_family(family(c, AWARE_BLIND)) for c in cells}),
        reference=ref or dict(why="not read"),
        exploratory=dict(gat_sage={c: family(c, EXPLORATORY) for c in cells}, costs=arm_costs(records)))


# ---- report ----------------------------------------------------------------------------------------------------
def render_status(st: dict) -> str:
    """The report while records are missing: no result."""
    return "\n".join(["# Synth2b study: status, no results", ""] + status_section(st)
                     + ["The analysis needs every record, so no result is shown.", "",
                        f"## Missing records ({len(st['missing'])})", ""] + [f"- `{k}`" for k in st["missing"]]) + "\n"


def numbers(c: dict) -> str:
    s = c["main"]
    return (f"mean difference {_f(s['mean'])}, 95% interval {_ci(s['ci95'])}, 90% interval {_ci(s['ci90'])}, δ = {c['delta']}, "
            f"p (Holm, in cell) {_p(c['p_holm'])}")


def named_section(res: dict) -> list[str]:
    """SHARE vs RGAT per cell, in the wording fixed in the addendum."""
    count = {c["arm"]: " / ".join(f"{p:,}" for p in c["parameters"]) or "not recorded" for c in res["exploratory"]["costs"]}
    L = ["## Named contrast: SHARE vs RGAT", "",
         "Rule fixed in advance: SHARE has a use over RGAT in a cell if SHARE vs RGAT is labelled a difference with SHARE better and the "
         "mean difference exceeds δ. No claim is made for a cell where SHARE does not beat both of its controls (cohort "
         "shuffle, no edges) by more than δ.", "",
         f"Parameters: SHARE {count['share']}, RGAT {count['rgat']}, RGCN {count['rgcn']}. The counts are not matched.", ""]
    for cell, comps in res["primary"].items():
        c, title = pick(comps, *NAMED), TITLES[cell]
        if not res["controls_hold"][cell]:
            L += [f"- **{title}.** The controls do not hold in this cell, so no further claim is made for it. SHARE vs RGAT, numbers "
                  f"only: {numbers(c)}."]
            continue
        L += [f"- **{title}.** The pipeline detects the planted signal in {cell}. SHARE vs RGAT: **{outcome(c)}** ({numbers(c)})."]
        if cell in res["uses_over_rgat"]:
            L += ["  - SHARE beat RGAT in a regime built to contain the mechanism it uses. This shows capability, not general "
                  "superiority. RGAT has more parameters here; the result does not separate the shared attention vector from "
                  "the smaller parameter count."]
        elif DIFF_A in c["labels"]:
            L += ["  - The difference is not larger than δ, so the rule for a use over RGAT is not met."]
        else:
            L += ["  - SHARE does not beat RGAT in this cell."]
        for b in ("rgcn", P.RICH):
            x = pick(comps, "share", b)
            L += [f"  - Next to it, SHARE vs {NAMES[b]}: **{outcome(x)}** ({numbers(x)})."]
    if not res["uses_over_rgat"]:
        L += ["", "**No cell qualifies: in these regimes the shared attention vector gives no measurable advantage over "
              "per-relation vectors.**"]
    return L + [""]


def reference_section(res: dict) -> list[str]:
    """R = 30 next to R = 60. Descriptive: no pooling, no trend test."""
    ref, by = res["reference"], {(a["cell"], a["arm"]): a for a in res["arms"]}
    old, rows = ref.get("cells", {}), []
    level = lambda x: f"{x['mean']:.4f} ({x['sd']:.4f})"
    diff = lambda s: f"{_f(s['mean'])} {_ci(s['ci95'])}"
    for a, b in (("C1", "T3"), ("R0", "T3p")):
        x = old.get(a)
        info = REFERENCE_CELLS[a]
        values = [level(x["share"]), level(x["rgat"]), diff(x["vs_rgat"]), level(x["rgcn"]), diff(x["vs_rgcn"])] if x else [""] * 5
        rows.append([f"{a} (synth2)", str(info["R"]), info["rows"], info["rule"], "dense"] + values)
        info, comps = CELL_INFO[b], res["primary"][b]
        rows.append([b, str(info["R"]), info["rows"], info["rule"], "edge-wise", level(by[(b, "share")]), level(by[(b, "rgat")]),
                     diff(pick(comps, *NAMED)["main"]), level(by[(b, "rgcn")]), diff(pick(comps, "share", "rgcn")["main"])])
    cols = ["Cell", "Relations", "Rows per relation", "Rule", "Layers", "SHARE", "RGAT", "SHARE vs RGAT", "RGCN", "SHARE vs RGCN"]
    L = ["## Reference: R = 30 next to R = 60 (descriptive)", "",
         "Test NMAE: mean (SD over generator seeds). Differences: mean and 95% interval, positive = SHARE better. The cells are different "
         "graphs, so nothing is paired or pooled across rows, and no trend was tested. Dense and edge-wise layers compute the same "
         "function up to float rounding. R0 has heavy row counts and T3p uniform ones, so that pair differs in more than R.", ""]
    if not old:
        L += [f"**The synth2 rows are empty:** {ref['why']}.", ""]
    return L + ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)] + ["| " + " | ".join(r) + " |" for r in rows] + [""]


def dropped_section(d: dict) -> list[str]:
    L = ["## Dropped cells", "",
         "Three thin cells with the noisy rule were tried (R = 100, 300 and 60) and two were dropped at the validation gate. No cell was "
         "re-tuned, and no test split of a dropped cell was used. G5 = (no edges - SHARE real) / (no edges - row-oracle) needs ≥ 0.5; "
         "G6 needs SDD ≤ δ.", "",
         "| Cell | Relations | Fails | G5 | SDD | δ | No edges | SHARE real | Row-oracle |", "|" + "---|" * 9]
    for c, x in d["dropped_at_gate"].items():
        L.append(f"| {c} | {B.RELATIONS[c]} | {x['reason']} | {x['G5']:.3f} | {x['sdd']:.4f} | {x['delta']:.4f} | {x['none']:.4f} | "
                 f"{x['real']:.4f} | {x['row_oracle']:.4f} |")
    v = d["dropped_before_gate"]["V1"]
    return L + ["", f"V1 ({v['rule']}) was dropped before any fit: G2 {v['G2']:.4f} (needs ≤ 0.02), G1 {v['G1']:.3f}. The sampler drops "
                f"{100 * v['visible_rows_dropped']:.1f}% of its visible rows at fanout 10. Variable row counts together with noisy neighbours "
                "are therefore untested.", "",
                "Dropped in synth2: C3, C4u and C4h before the gate, C2 at the gate (reports/synth2_results.md).", ""]


def render(res: dict) -> str:
    m, x, d, delta = res["meta"], res["exploratory"], res["design"], res["delta"]
    cells, G, S = d["cells"], len(d["generator_seeds"]), len(d["model_seeds"])
    gpu = f" ({m['gpu_name']}, CUDA {m['cuda_version']})" if m["device"] == "cuda" else ""
    t95, t90 = (_t_quantile(q, G - 1) for q in (0.975, 0.95))
    L = ["# Synth2b study: results (test split)", ""] + status_section(res["status"]) + [
        f"Code commit (pinned): `{m['code_commit']}`; HEAD of the fits: {', '.join(f'`{c}`' for c in m['git_commits'])}; "
        f"addendum sha256: `{m['addendum_sha256']}`. Graph fits on {m['device']}{gpu}, torch_version `{m['torch_version_graph']}`, "
        f"SHARE, RGCN and RGAT layers: {m['layer_impl']}; LightGBM fits on the CPU, torch_version `{m['torch_version_lgbm']}`. "
        "**GPU runs are not bit-reproducible:** a rerun gives slightly different numbers.", ""] + analysis_commit_line(m) + [
        f"Design: {len(cells)} cells × {d['arms']} arms × {G} generator seeds × {S} model seeds = {res['status']['n_fits']} fits.", "",
        "**This is a post-hoc extension.** The cells were chosen after the synth2 test results were known, and T3 and T3p were added after "
        "two thinner cells had failed the gates (listed below).", "",
        f"Test NMAE, lower is better. Differences are signed so that positive means A is better. Unit: generator seed ({G}), "
        f"after averaging the {S} model seeds; intervals mean ± t × SD / √{G} with {G - 1} df (t = {t95:.3f} for 95%, {t90:.3f} for "
        f"90%). The sensitivity rows use the {G * S} paired fits ({G * S - 1} df), which are not independent, and carry no label.", "",
        "Labels: *difference* = p < 0.05 after Holm within the family of the cell, and the 95% interval excludes 0; "
        "*equivalent* = the 90% interval lies strictly inside ±δ of the cell (unadjusted). *No detectable difference* = "
        "neither: the data cannot separate the arms, which does not show that they perform the same. The column *Holm, across "
        "cells* adjusts the same comparison over the two cells; no label uses it.", "",
        "The cells were built to contain the mechanisms SHARE has, so a win shows what the encoder can represent; it is not "
        "evidence about real data. There is no null cell at R = 60; the synth2 null cell had R = 30.", ""]
    L += named_section(res) + reference_section(res) + dropped_section(d)
    L += ["## Test NMAE per cell and arm (mean, SD over generator seeds)", ""]
    by = {(a["cell"], a["arm"]): a for a in res["arms"]}

    def arm_table(mean, sd):
        return ["| Arm | " + " | ".join(cells) + " |", "|" + "---|" * (len(cells) + 1)] + [
            "| " + " | ".join([NAMES[arm]] + [f"{by[(c, arm)][mean]:.4f} ({by[(c, arm)][sd]:.4f})" for c in cells]) + " |"
            for arm in NAMES] + [""]

    L += arm_table("mean", "sd")
    for fam, head in (("primary", f"## Primary comparisons (Holm over the {len(PRIMARY)} of a cell)"),
                      ("aware_blind", f"## Relation-aware vs relation-blind (Holm over the {len(AWARE_BLIND)} of a cell)")):
        L += [head, ""]
        for c, comps in res[fam].items():
            L += [f"### {TITLES[c]} (δ = {delta[c]})", ""] + comparison_table(comps)
    L += ["## Exploratory (unadjusted, no labels, never promoted)", "", "### GAT and GraphSAGE against every arm", ""]
    for c, comps in x["gat_sage"].items():
        L += [f"#### {TITLES[c]}", ""] + comparison_table(comps)
    L += ["### Validation NMAE per cell and arm (mean, SD over generator seeds)", ""] + arm_table("val_mean", "val_sd")
    L += ["### Gate G5 of SHARE against the number of relations (noisy rule)", "",
          "Validation, generator seed 0, two model seeds each, so rough: " + ", ".join(f"{k} {v:.3f}" for k, v in GATE_G5.items()) + ".", ""]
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


# ---- mechanism figures (exploratory; copied from synth2_analysis, whose versions read synth2's design) ------------
def attention_figure(mech: dict) -> str:
    """mech: {(cell, arm): list of loaded .mech.npz}. One row per cell; columns are model, layer and direction."""
    scale, top, left = 0.6, 100, 16
    w, h = 560 * scale, 360 * scale + 26
    cells = [c for c in B.FULL_CELLS if any(c == k for k, _ in mech)]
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
                            pts.append((r, float(v.mean()), float(v.min()), float(v.max()), str(r) if r == 1 or r % 10 == 0 else ""))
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


def main(argv=None, root: Path = REPO) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(OUT))
    ap.add_argument("--reports", default=str(REPO / "reports"))
    a = ap.parse_args(argv)
    try:
        pin = pinned(root)  # first: no record is read without a valid lock
    except (TestSplitLocked, RunRefused) as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 4
    reports, records = Path(a.reports), load_records(Path(a.runs))
    failures = load_failures(Path(a.runs), records)
    try:
        res = analyse(records, pin, failures, reference(root))
    except RecordsRefused as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        st = run_status(records, failures)
        if st["missing"] and failures:
            (reports / "synth2b_results.json").write_text(json.dumps(dict(status=st), indent=1))
            (reports / "synth2b_results.md").write_text(render_status(st))
            print(f"wrote a status report without results: {reports / 'synth2b_results.md'}", file=sys.stderr)
        return 4
    res["meta"]["analysis_version"] = code_version(REPO)
    figures, res["mechanism_missing"] = mechanism_figures(Path(a.runs))
    text, data = render(res), json.dumps(res, indent=1, default=float)  # everything is ready before a file is written
    (reports / "synth2b_results.json").write_text(data)
    (reports / "synth2b_results.md").write_text(text)
    for name, svg in figures.items():
        (reports / name).write_text(svg)
    print(f"wrote {reports / 'synth2b_results.md'}, synth2b_results.json and {len(figures)} mechanism figures")
    if res["mechanism_missing"]:
        print(f"WARNING: mechanism figures not drawn, {len(res['mechanism_missing'])} .mech.npz files are missing",
              file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
