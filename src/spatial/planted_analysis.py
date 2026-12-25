"""Analysis of the planted study (prereg/addendum_planted.md, sections 7 to 10).

    PYTHONPATH=src python -m spatial.planted_analysis

Reads only the 378 records of spatial.planted_main (their stored val_metric and test_metric), the DELTA table below
and the .mech.npz files of the exploratory figures; no label, task or generator. Writes reports/planted_results.md,
planted_results.json, planted_mechanism_attention.svg and planted_mechanism_basis.svg. Refuses, and writes nothing,
if a record is missing or the records do not come from one clean commit, addendum and device. Missing .mech.npz files
do not hold back the results: the figures are then not drawn and the report names the files.

The torch version is compared without the "+local" build label: graph fits store torch.__version__ ("2.15.0+cu132"),
LightGBM fits, which never load torch, the package version ("2.15.0"). The report header shows both strings, and the
commit of this analysis if it is not the records' clean code commit (prereg/deviations.md, 1).

Every failed fit in failures.jsonl and failures_reopened.jsonl is listed in the report, also when a rerun succeeded.
If records are missing and failures are on file, the two report files are written as a status report: marked
INCOMPLETE, with the failures and the missing keys and no result. The analysis itself is still refused (exit 4).

- Unit: generator seed. Per cell and arm the 2 model seeds are averaged; paired differences over the 3 generator
  seeds, B - A for NMAE (lower is better), so positive means A is better. Interval: mean +- t(q, 2) x SD / sqrt(3).
- Sensitivity row: the 6 paired (generator x model seed) differences, 5 degrees of freedom.
- Holm within each family: (a) the five primary comparisons of a signal cell; (b) its six relation-aware vs
  relation-blind pairs. Labels there: "difference" (Holm p < 0.05 and the 95% interval excludes 0), "equivalent" (90%
  interval strictly inside +-delta), "no detectable difference" (neither). The first two can both apply (Stage A).
- Cells 5 to 7 ask for equivalence only, per comparison and unadjusted: "equivalent" or "equivalence not shown".
- Exploratory comparisons get intervals and unadjusted p-values, no labels. The skew and regime contrasts are lists of
  per-generator-seed gaps and their means only: the two sides are different graphs, so they are not paired.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import textwrap
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np

from .analysis import ALPHA, _ci, _f, _p, holm, seed_stats
from .code_version import code_version
from .planted_main import FAILURES_FILE, OUT, REOPENED_FILE, describe, design, read_failures
from .planted_runner import FULL_CELLS, FULL_GEN_SEEDS, FULL_MODEL_SEEDS, fit_device
from .sweep_analysis import svg_curve

REPO = Path(__file__).resolve().parents[2]
DELTA = {1: 0.0296, 2: 0.0309, 3: 0.0357, 4: 0.0342, 5: 0.0296, 6: 0.0357, 7: 0.0342}  # constants, never recomputed
SIGNAL_CELLS, NULL_CELL, MAP_OFF_CELLS = (1, 2, 3, 4), 5, (6, 7)
NAMES = {"share": "SHARE", "share_shuffled": "SHARE, cohort shuffle", "share_none": "SHARE, no edges", "rgcn": "RGCN",
         "rgat": "RGAT", "gat": "GAT", "sage": "GraphSAGE", "lgbm_snapshot": "LightGBM snapshot",
         "lgbm_snapshot_agg": "LightGBM snapshot + aggregates"}
PRIMARY = tuple(("share", b) for b in ("share_shuffled", "share_none", "rgcn", "rgat", "lgbm_snapshot_agg"))
AWARE_BLIND = tuple((a, b) for a in ("share", "rgcn", "rgat") for b in ("gat", "sage"))
NULL_PAIRS = tuple((a, "share_none") for a in NAMES if a != "share_none")
EXPLORATORY = tuple(("gat", b) for b in NAMES if b != "gat") + tuple(("sage", b) for b in NAMES if b not in ("gat", "sage"))
# SHARE vs RGCN gaps, side by side: (name, first cell, second cell)
CONTRASTS = (("skew, shared regime: heavy | uniform", 3, 1), ("skew, distinct regime: heavy | uniform", 4, 2),
             ("regime, uniform rows: shared | distinct", 1, 2), ("regime, heavy rows: shared | distinct", 3, 4))
DIFF_A, DIFF_B = "difference, A better", "difference, B better"
EQUIVALENT, NO_DIFFERENCE, NOT_SHOWN = "equivalent", "no detectable difference", "equivalence not shown"


class RecordsRefused(ValueError):
    pass


# ---- records ---------------------------------------------------------------------------------------------------
def load_records(runs: Path) -> dict[str, dict]:
    runs = Path(runs)
    return {k: json.loads((runs / f"{k}.json").read_text()) for k in design() if (runs / f"{k}.json").exists()}


def load_failures(runs: Path, records: dict) -> list[dict]:
    """One entry per failure, in time order: open ones and those moved to the history by planted_main --reopen."""
    out = []
    for e in read_failures(runs, REOPENED_FILE) + read_failures(runs, FAILURES_FILE):
        last = [s.strip() for s in (e.get("log_tail") or "").splitlines() if s.strip()][-1:]
        out.append(dict(fit=e["fit"], time=e.get("time"), reopened_utc=e.get("reopened_utc"), has_record=e["fit"] in records,
                        message=": ".join([f"{e.get('reason')} (exit {e.get('returncode')})"] + last)))
    return sorted(out, key=lambda e: e["time"] or 0)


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

    everything = list(records[k] for k in fits)
    graph = [records[k] for k, f in fits.items() if fit_device(f, "cuda") == "cuda"]
    lgbm = [records[k] for k, f in fits.items() if fit_device(f, "cuda") == "cpu"]
    meta = {n: one(n, everything) for n in ("code_commit", "addendum_sha256")}
    if not all(meta[n] for n in ("code_commit", "addendum_sha256")):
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
    """{(cell number, arm): array [generator seed, model seed]}"""
    out = {}
    for r in records.values():
        a = out.setdefault((r["cell_number"], r["arm"]), np.full((len(FULL_GEN_SEEDS), len(FULL_MODEL_SEEDS)), np.nan))
        a[r["gen_seed"], r["model_seed"]] = r[name]
    return out


def compare(T: dict, cell: int, a: str, b: str) -> dict:
    d = T[(cell, b)] - T[(cell, a)]  # NMAE: lower is better, so positive = A better
    return dict(cell=cell, a=a, b=b, delta=DELTA[cell], main=seed_stats(d.mean(axis=1)), sensitivity=seed_stats(d.ravel()))


def is_equivalent(c: dict) -> bool:
    lo, hi = c["main"]["ci90"]
    return -c["delta"] < lo and hi < c["delta"]


def label_family(comps: list[dict]) -> list[dict]:
    """Holm across `comps`, then the labels of addendum section 7."""
    for c, p in zip(comps, holm([c["main"]["p"] for c in comps])):
        c["p_holm"] = p
        lo, hi = c["main"]["ci95"]
        c["labels"] = []
        if p < ALPHA and (lo > 0 or hi < 0):
            c["labels"].append(DIFF_A if c["main"]["mean"] > 0 else DIFF_B)
        if is_equivalent(c):
            c["labels"].append(EQUIVALENT)
        c["labels"] = c["labels"] or [NO_DIFFERENCE]
    return comps


def label_equivalence(comps: list[dict]) -> list[dict]:
    for c in comps:
        c["labels"] = [EQUIVALENT if is_equivalent(c) else NOT_SHOWN]
    return comps


def arm_costs(records: dict) -> list[dict]:
    rows = []
    for arm in NAMES:
        rs = [r for r in records.values() if r["arm"] == arm]
        mean = lambda v: float(np.mean(v)) if v and all(x is not None for x in v) else None
        high = lambda v: float(max(v)) if v and all(x is not None for x in v) else None
        params = {n: sorted({r["n_params"]["total"] for r in rs if r["shared_map"] is m}) if "n_params" in rs[0] else []
                  for n, m in (("map_on", True), ("map_off", False))}
        rows.append(dict(arm=arm, seconds=mean([r["seconds_total"] for r in rs]), epochs=mean([r.get("epochs_run") for r in rs]),
                         seconds_per_epoch=mean([float(np.mean([e["seconds"] for e in r["epochs"]])) if r.get("epochs")
                                                 else None for r in rs]),
                         peak_gpu_gb=high([r.get("peak_gpu_memory_gb") for r in rs]),
                         peak_host_gb=high([r.get("peak_rss_gb") for r in rs]), parameters=params))
    return rows


def analyse(records: dict[str, dict], failures: list[dict] = ()) -> dict:
    meta = check_records(records)
    T, V = metric_table(records, "test_metric"), metric_table(records, "val_metric")
    arms = []
    for cell in FULL_CELLS:
        for arm in NAMES:
            t, v = T[(cell, arm)].mean(axis=1), V[(cell, arm)].mean(axis=1)
            arms.append(dict(cell=cell, arm=arm, mean=float(t.mean()), sd=float(t.std(ddof=1)),
                             val_mean=float(v.mean()), val_sd=float(v.std(ddof=1))))
    family = lambda cell, pairs: [compare(T, cell, a, b) for a, b in pairs]
    share_rgcn = {c: (T[(c, "rgcn")] - T[(c, "share")]).mean(axis=1) for c in SIGNAL_CELLS}
    return dict(
        meta=meta, status=run_status(records, list(failures)), delta=DELTA, arms=arms,
        primary={c: label_family(family(c, PRIMARY)) for c in SIGNAL_CELLS},
        aware_blind={c: label_family(family(c, AWARE_BLIND)) for c in SIGNAL_CELLS},
        null_cell=label_equivalence(family(NULL_CELL, NULL_PAIRS)),
        map_off={c: label_equivalence(family(c, AWARE_BLIND)) for c in MAP_OFF_CELLS},
        exploratory=dict(gat_sage={c: family(c, EXPLORATORY) for c in FULL_CELLS},
                         contrasts=[dict(name=n, sides=[dict(cell=c, gaps=share_rgcn[c].tolist(), mean=float(share_rgcn[c].mean()))
                                                       for c in (a, b)]) for n, a, b in CONTRASTS],
                         costs=arm_costs(records)))


# ---- report ----------------------------------------------------------------------------------------------------
def cell_title(cell: int) -> str:
    skew, regime, shared = FULL_CELLS[cell]
    return f"Cell {cell}: {skew} rows, {regime}, shared map {'on' if shared else 'off'}"


def comparison_table(comps: list[dict]) -> list[str]:
    adjusted, labelled = "p_holm" in comps[0], "labels" in comps[0]
    cols = ["A vs B", "Unit", "Mean", "95% interval", "90% interval", "p"] + ["p (Holm)"] * adjusted + ["Label"] * labelled
    L = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for c in comps:
        for name, s in (("3 generator seeds", c["main"]), ("sensitivity, 6 fits", c["sensitivity"])):
            main = s is c["main"]
            row = [f"{NAMES[c['a']]} vs {NAMES[c['b']]}" if main else "", name, _f(s["mean"]), _ci(s["ci95"]),
                   _ci(s["ci90"]), _p(s["p"])]
            if adjusted:
                row.append(_p(c["p_holm"]) if main else "")
            if labelled:
                row.append("; ".join(c["labels"]) if main else "")
            L.append("| " + " | ".join(row) + " |")
    return L + [""]


def status_section(st: dict) -> list[str]:
    """Top of the report: run status, open failures, every failure on file."""
    n, L = st["n_fits"], []
    if st["complete"]:
        L += [f"**Run status: complete.** {n} of {n} records, no open failure.", ""]
    else:
        L += [f"**Run status: INCOMPLETE.** {n - len(st['missing'])} of {n} records.", ""]
    if st["open"]:
        L += [f"**WARNING: {len(st['open'])} failed fits are open** (not reopened, no record): "
              + ", ".join(f"`{k}`" for k in st["open"]) + ".", ""]
    if not st["failures"]:
        return L + ["Failed fits: none on file.", ""]
    L += [f"## Failed fits ({len(st['failures'])} failures on file)", "",
          "| Fit | Failure | Reopened (UTC) | Record now |", "|" + "---|" * 4]
    for e in st["failures"]:
        message = e["message"].replace("|", "\\|")
        record = ("yes, from a rerun" if e["reopened_utc"] else "yes, but the failure was never reopened") if e["has_record"] \
            else "no"
        L.append(f"| `{e['fit']}` | {message[:300]} | {e['reopened_utc'] or 'no'} | {record} |")
    return L + [""]


def render_status(st: dict) -> str:
    """The report while records are missing: no result."""
    return "\n".join(["# Planted study: status, no results", ""] + status_section(st)
                     + ["The analysis needs every record, so no result is shown.", "",
                        f"## Missing records ({len(st['missing'])})", ""] + [f"- `{k}`" for k in st["missing"]]) + "\n"


def analysis_commit_line(meta: dict) -> list[str]:
    """Header line naming the commit of this analysis; none if it is the records' code commit, clean."""
    v = meta.get("analysis_version")
    if v is None or v == dict(git_commit=meta["code_commit"], tree_state="clean"):
        return []
    state = {"clean": "", "dirty": ", **dirty tree: uncommitted changes in `src/`**"}.get(v["tree_state"], ", tree state unknown")
    return [f"Analysis commit: `{v['git_commit'].removesuffix('-dirty')}`{state} (the records' code commit is "
            f"`{meta['code_commit']}`).", ""]


def render(res: dict) -> str:
    m, x = res["meta"], res["exploratory"]
    gpu = f" ({m['gpu_name']}, CUDA {m['cuda_version']})" if m["device"] == "cuda" else ""
    L = ["# Planted study: results (test split)", ""] + status_section(res["status"]) + [
         f"Code commit (pinned): `{m['code_commit']}`; HEAD of the fits: {', '.join(f'`{c}`' for c in m['git_commits'])}; "
         f"addendum sha256: `{m['addendum_sha256']}`. Graph fits on {m['device']}{gpu}, "
         f"torch_version `{m['torch_version_graph']}`; LightGBM fits on the CPU, torch_version `{m['torch_version_lgbm']}`. "
         "**GPU runs are not bit-reproducible:** a rerun gives slightly different numbers.", ""] + analysis_commit_line(m) + [
         "Test NMAE, lower is better. Differences are signed so that positive means A is better. Unit: generator seed "
         "(3), after averaging the 2 model seeds; intervals mean ± t(2 df) × SD / √3. The sensitivity rows use the 6 "
         "paired fits (5 df), which are not independent, and carry no label.", "",
         "Labels: *difference* = Holm-adjusted p < 0.05 and the 95% interval excludes 0; *equivalent* = the 90% interval "
         "lies strictly inside ±δ of the cell (unadjusted). *No detectable difference* = neither: the data cannot "
         "separate the arms, which does not show that they perform the same. Planted data shows what the encoders can "
         "represent; it is not evidence about real data.", "",
         "## Test NMAE per cell and arm (mean, SD over generator seeds)", "",
         "| Arm | " + " | ".join(f"Cell {c}" for c in FULL_CELLS) + " |", "|" + "---|" * (len(FULL_CELLS) + 1)]
    by = {(a["cell"], a["arm"]): a for a in res["arms"]}

    def arm_rows(mean, sd):
        return ["| " + " | ".join([NAMES[arm]] + [f"{by[(c, arm)][mean]:.4f} ({by[(c, arm)][sd]:.4f})" for c in FULL_CELLS])
                + " |" for arm in NAMES]

    L += arm_rows("mean", "sd") + ["", "Cells: " + "; ".join(cell_title(c)[5:] for c in FULL_CELLS) + ".", "",
                                   "## Primary comparisons (cells 1 to 4; Holm over the five of a cell)", ""]
    for c, comps in res["primary"].items():
        L += [f"### {cell_title(c)} (δ = {DELTA[c]})", ""] + comparison_table(comps)
    L += ["## Relation-aware vs relation-blind, shared map on (Holm over the six of a cell)", ""]
    for c, comps in res["aware_blind"].items():
        L += [f"### {cell_title(c)} (δ = {DELTA[c]})", ""] + comparison_table(comps)
    L += ["## Equivalence checks (per comparison, unadjusted)", "",
          "The question here is equivalence within ±δ. *Equivalence not shown* does not say which arm is better or that "
          "they differ; read the interval.", "",
          f"### {cell_title(NULL_CELL)} (δ = {DELTA[NULL_CELL]}): every arm against SHARE with no edges", ""]
    L += comparison_table(res["null_cell"])
    for c, comps in res["map_off"].items():
        L += [f"### {cell_title(c)} (δ = {DELTA[c]}): relation-aware vs relation-blind", ""] + comparison_table(comps)
    L += ["## Exploratory (unadjusted, no labels, never promoted)", "", "### GAT and GraphSAGE against every arm", ""]
    for c, comps in x["gat_sage"].items():
        L += [f"#### {cell_title(c)}", ""] + comparison_table(comps)
    L += ["### SHARE minus RGCN by skew and by regime (exploratory)", "",
          "One gap per generator seed, signed as everywhere here: positive means SHARE has the lower NMAE. The two sides of "
          "a contrast are different generated graphs, so seeds are not paired and no interval or p-value is given.", "",
          "| Contrast | Side | " + " | ".join(f"Generator seed {g}" for g in FULL_GEN_SEEDS) + " | Mean |",
          "|" + "---|" * (len(FULL_GEN_SEEDS) + 3)]
    for c in x["contrasts"]:
        for i, side in enumerate(c["sides"]):
            L.append(f"| {c['name'] if i == 0 else ''} | {cell_title(side['cell'])} | "
                     + " | ".join(_f(v) for v in side["gaps"]) + f" | {_f(side['mean'])} |")
    L += ["", "### Validation NMAE per cell and arm (mean, SD over generator seeds)", "",
          "| Arm | " + " | ".join(f"Cell {c}" for c in FULL_CELLS) + " |", "|" + "---|" * (len(FULL_CELLS) + 1)]
    L += arm_rows("val_mean", "val_sd")
    L += ["", "### Cost (means over all fits of an arm; memory is the largest peak)", "",
          "| Arm | Seconds per fit | Epochs | Seconds per epoch | Peak GPU GB | Peak host GB | Parameters, map on | "
          "Parameters, map off |", "|" + "---|" * 8]
    num = lambda v, nd: "-" if v is None else f"{v:.{nd}f}"
    for c in x["costs"]:
        par = [", ".join(f"{p:,}" for p in c["parameters"][k]) or "-" for k in ("map_on", "map_off")]
        L.append(f"| {NAMES[c['arm']]} | {num(c['seconds'], 1)} | {num(c['epochs'], 1)} | {num(c['seconds_per_epoch'], 2)} | "
                 f"{num(c['peak_gpu_gb'], 2)} | {num(c['peak_host_gb'], 2)} | {par[0]} | {par[1]} |")
    L += ["", "### Mechanism figures (exploratory, descriptive)", ""]
    if res.get("mechanism_missing"):
        L += [f"Not drawn: {len(res['mechanism_missing'])} files are missing: " + ", ".join(res["mechanism_missing"]) + "."]
    else:
        L += [f"- `{ATTENTION_SVG}`: {ATTENTION_NOTE}", f"- `{BASIS_SVG}`: {BASIS_NOTE}"]
    return "\n".join(L) + "\n"


# ---- mechanism figures (exploratory) ---------------------------------------------------------------------------
ATTENTION_SVG, BASIS_SVG = "planted_mechanism_attention.svg", "planted_mechanism_basis.svg"
ATTENTION_ARMS = ("share", "rgat")
BASIS_SEEDS = (0, 0)  # generator seed, model seed
ATTENTION_NOTE = ("mean attention weight per directed edge type on the validation seeds, by cell, model and layer. Points: "
                  "mean over the 6 fits; bars: smallest to largest fit. Each panel has its own vertical scale. A relation "
                  "row has one neighbour, its node, so weights in the node to row direction are 1 by construction.")
BASIS_NOTE = (f"SHARE's relation-to-basis coefficients per layer, one fit per cell (generator seed {BASIS_SEEDS[0]}, model "
              f"seed {BASIS_SEEDS[1]}). The order and sign of the bases are arbitrary in every fit, so fits are not averaged "
              "and columns cannot be compared between panels.")


def mechanism_keys() -> dict:
    """{(cell, arm): keys of the fits averaged in the attention figure}; SHARE is the real-edges arm only."""
    out = {}
    for k, f in design().items():
        d = describe(f)
        if d["arm"] in ATTENTION_ARMS:
            out.setdefault((d["cell_number"], d["arm"]), []).append(k)
    return out


def edge_type_order(relations) -> list[tuple]:
    """[(into the node, relation number, position in the arrays)]: row to node first, each by relation number."""
    out = []
    for i, name in enumerate(relations):
        src, _, dst = str(name).split("|")
        into = dst == "nodes"
        out.append((into, int((src if into else dst).removeprefix("rel_")), i))
    return sorted(out, key=lambda t: (not t[0], t[1]))


def _svg_page(width: float, height: float, title: str, note: str, body: list[str]) -> str:
    """A white page with a title and a note (wrapped) above `body`."""
    lines = textwrap.wrap(note, max(40, int(width / 6.5)))
    head = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width:.0f}" height="{height:.0f}" '
            f'viewBox="0 0 {width:.0f} {height:.0f}" font-family="sans-serif" font-size="12" fill="#222">',
            f'<rect width="{width:.0f}" height="{height:.0f}" fill="white"/>',
            f'<text x="16" y="24" font-size="16" font-weight="bold">{escape(title)}</text>']
    head += [f'<text x="16" y="{44 + 16 * i}">{escape(s)}</text>' for i, s in enumerate(lines)]
    return "\n".join(head + body + ["</svg>"]) + "\n"


def attention_figure(mech: dict) -> str:
    """mech: {(cell, arm): list of loaded .mech.npz}. One row per cell; columns are model, layer and direction."""
    scale, top, left = 0.6, 100, 16
    w, h = 560 * scale, 360 * scale + 26
    cells = sorted({c for c, _ in mech})
    body, n_cols = [], 0
    for row, cell in enumerate(cells):
        y = top + row * (h + 24)
        body.append(f'<text x="{left}" y="{y:.0f}" font-size="14" font-weight="bold">{escape(cell_title(cell))}</text>')
        col = 0
        for arm in (a for a in ATTENTION_ARMS if (cell, a) in mech):
            fits = mech[(cell, arm)]
            if any(list(f["relations"]) != list(fits[0]["relations"]) for f in fits):
                raise ValueError(f"cell {cell}, {arm}: the fits have different edge types")
            order, A = edge_type_order(fits[0]["relations"]), np.stack([f["attention_mean"] for f in fits])
            for layer in range(A.shape[1]):
                for into in (True, False):
                    pts = []
                    for r, i in ((r, i) for d, r, i in order if d is into):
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
                     "Exploratory: mean attention per directed edge type", ATTENTION_NOTE, body)


def diverging(t: float) -> str:
    """t in [-1, 1] -> blue (negative), neutral gray at 0, red (positive)."""
    mid, end = (239, 239, 239), (37, 125, 224) if t < 0 else (236, 70, 71)
    a = min(1.0, abs(t))
    return "#" + "".join(f"{round(m + (e - m) * a):02x}" for m, e in zip(mid, end))


def basis_figure(mech: dict) -> str:
    """mech: {cell: loaded .mech.npz of one SHARE fit}. One panel per cell and layer, rows = directed edge types."""
    cw, ch, top, left, gap = 13, 9, 150, 90, 22
    limit = max(float(np.abs(m["basis_coef"]).max()) for m in mech.values()) or 1.0  # one colour scale for the figure
    body, x, height = [], left, 0
    for cell in sorted(mech):
        order, C = edge_type_order(mech[cell]["relations"]), mech[cell]["basis_coef"]
        body.append(f'<text x="{x}" y="{top - 34}" font-weight="bold">Cell {cell}</text>')
        for layer in range(C.shape[0]):
            body.append(f'<text x="{x}" y="{top - 18}">layer {layer + 1}</text>')
            for b in range(C.shape[2]):
                body.append(f'<text x="{x + (b + 0.5) * cw:.1f}" y="{top - 4}" font-size="8" text-anchor="middle">{b + 1}</text>')
            for j, (into, r, i) in enumerate(order):
                y = top + j * ch + (0 if into else 14)
                name = f"rel {r} {'to node' if into else 'from node'}"
                if x == left:
                    body.append(f'<text x="{left - 6}" y="{y + ch - 1.5}" font-size="8" text-anchor="end">{name}</text>')
                for b in range(C.shape[2]):
                    v = float(C[layer, i, b])
                    body.append(f'<rect class="coef" x="{x + b * cw}" y="{y}" width="{cw}" height="{ch}" fill="{diverging(v / limit)}">'
                                f'<title>cell {cell}, layer {layer + 1}, {name}, basis {b + 1}: {v:+.3f}</title></rect>')
                height = max(height, y + ch)
            x += C.shape[2] * cw + gap
    width = max(x, 640)
    ly = height + 24
    for k in range(41):
        t = k / 20 - 1
        body.append(f'<rect x="{left + k * 6}" y="{ly}" width="6" height="10" fill="{diverging(t)}"/>')
    for k, t in ((0, -limit), (20, 0.0), (41, limit)):
        body.append(f'<text x="{left + k * 6}" y="{ly + 24}" font-size="10" text-anchor="middle">{t:+.2f}</text>')
    body.append(f'<text x="{left + 41 * 6 + 30}" y="{ly + 9}">coefficient (columns: basis; same colour scale in every panel)</text>')
    return _svg_page(width, ly + 40, "Exploratory: SHARE relation-to-basis coefficients", BASIS_NOTE, body)


def mechanism_figures(runs: Path) -> tuple[dict, list[str]]:
    """({file name: svg}, missing files); no figure when a file is missing."""
    path = lambda k: Path(runs) / f"{k}.mech.npz"
    keys = mechanism_keys()
    missing = [path(k).name for ks in keys.values() for k in ks if not path(k).exists()]
    if missing:
        return {}, missing

    def load(k):
        with np.load(path(k)) as z:
            return {n: z[n] for n in z.files}

    fits = design()
    first = {c: next(k for k in ks if (describe(fits[k])["gen_seed"], describe(fits[k])["model_seed"]) == BASIS_SEEDS)
             for (c, arm), ks in keys.items() if arm == "share"}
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
            (reports / "planted_results.json").write_text(json.dumps(dict(status=st), indent=1))
            (reports / "planted_results.md").write_text(render_status(st))
            print(f"wrote a status report without results: {reports / 'planted_results.md'}", file=sys.stderr)
        return 4
    res["meta"]["analysis_version"] = code_version(REPO)
    figures, res["mechanism_missing"] = mechanism_figures(Path(a.runs))
    text, data = render(res), json.dumps(res, indent=1, default=float)  # everything is ready before a file is written
    (reports / "planted_results.json").write_text(data)
    (reports / "planted_results.md").write_text(text)
    for name, svg in figures.items():
        (reports / name).write_text(svg)
    print(f"wrote {reports / 'planted_results.md'}, planted_results.json and {len(figures)} mechanism figures")
    if res["mechanism_missing"]:
        print(f"WARNING: mechanism figures not drawn, {len(res['mechanism_missing'])} .mech.npz files are missing",
              file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
