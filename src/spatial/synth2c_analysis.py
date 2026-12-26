"""Analysis of synth2c (T3, generator seeds 10 to 19; prereg/addendum_synth2c.md). Same conventions as synth2b_analysis.

    PYTHONPATH=src python -m spatial.synth2c_analysis

Stops before any record is read unless the synth2c lock is valid. Then reads the records of spatial.synth2c_main and, for one
descriptive table, reports/synth2b_results.json (read only). Writes reports/synth2c_results.md and .json. No test label is
opened here: the records hold the metrics.

Refuses (exit 4) if a record is missing, or comes from another code commit or addendum than the lock's, from a dirty tree,
from mixed devices, not from the edge-wise layers, or with a hidden size or parameter count other than the size rule's
(counted again here). With missing records and failures on file it writes a status report without results.

- Unit: generator seed. The model seeds are averaged; paired differences B - A in NMAE, so positive means A is better.
- Primary family, Holm over three: SHARE vs rgat_matched (the named contrast), share_large vs RGAT, SHARE vs RGAT.
- Control: SHARE beats the cohort shuffle, labelled a difference and larger than delta. It is not in the family. If it fails, no
  claim is made.
- Descriptive, no labels: SHARE vs share_large, RGAT vs rgat_matched, costs, and synth2b's T3 numbers next to these.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

from .analysis import _ci, _f, _p, seed_stats
from .code_version import code_version
from .lock import TestSplitLocked
from .planted_analysis import (DIFF_A, DIFF_B, EQUIVALENT, NO_DIFFERENCE, RecordsRefused, analysis_commit_line, label_family,
                               load_failures, status_section)
from .runner import RunRefused
from .synth2_analysis import _t_quantile
from .synth2b_main import LOCK as SYNTH2B_LOCK
from .synth2c_main import (ARMS, BASE_HIDDEN, CELL, DELTA, GEN_SEEDS, LAYER_IMPL, MODEL_SEEDS, OUT, describe, design,
                           hidden_sizes, pinned, size_table)

REPO = Path(__file__).resolve().parents[2]
NAMES = {"share": "SHARE", "share_shuffled_cohort": "SHARE, cohort shuffle", "rgat": "RGAT", "rgat_matched": "RGAT matched",
         "share_large": "SHARE large"}
PRIMARY = (("share", "rgat_matched"), ("share_large", "rgat"), ("share", "rgat"))  # the first is the named contrast
QUESTIONS = ("named contrast, both at SHARE's parameter count", "both at RGAT's parameter count",
             "both at hidden 64, the replication of synth2b on fresh seeds")
CONTROL = ("share", "share_shuffled_cohort")
WORDS = {EQUIVALENT: "equivalent within delta"}  # as printed; every other label is printed as it is
DESCRIPTIVE = {("share", "share_large"): "capacity effect: negative means the larger SHARE is better",
               ("rgat", "rgat_matched"): "cost to RGAT of shrinking: positive means the full RGAT is better"}


# ---- records ---------------------------------------------------------------------------------------------------
def load_records(runs: Path) -> dict[str, dict]:
    return {k: json.loads((Path(runs) / f"{k}.json").read_text()) for k in design() if (Path(runs) / f"{k}.json").exists()}


def run_status(records: dict, failures: list[dict]) -> dict:
    """open: failed, not reopened, no record. The run is complete only with every record and no open failure."""
    missing = [k for k in design() if k not in records]
    unresolved = [e["fit"] for e in failures if not e["reopened_utc"] and not e["has_record"]]
    return dict(complete=not missing and not unresolved, n_fits=len(design()), missing=missing, open=unresolved,
                failures=failures)


def check_records(records: dict[str, dict], pin: dict, table: dict) -> dict:
    """Every record of the design, from the lock's code commit and addendum, one device, the edge-wise layers and the sizes of
    the rule. Returns the header fields."""
    fits, hidden = design(), hidden_sizes(table)
    missing = [k for k in fits if k not in records]
    if missing:
        raise RecordsRefused(f"{len(missing)} of {len(fits)} records are missing: " + ", ".join(missing))
    for k, f in fits.items():
        r = records[k]
        want = describe(f)
        wrong = {n: r.get(n) for n, v in want.items() if r.get(n) != v}
        if wrong:
            raise RecordsRefused(f"{k}: the record does not describe this fit: {wrong}")
        for n in ("code_commit", "addendum_sha256"):
            if r.get(n) != pin[n]:
                raise RecordsRefused(f"{k}: {n} is {r.get(n)}, the lock has {pin[n]}")
        if r.get("layer_impl") != LAYER_IMPL:
            raise RecordsRefused(f"{k}: layer_impl is {r.get('layer_impl')}, expected {LAYER_IMPL}")
        h = hidden[want["arm"]]
        for n, v, e in (("hidden size", (r.get("settings") or {}).get("hidden"), h),
                        ("parameter count", (r.get("n_params") or {}).get("total"), table[h][want["model"]])):
            if v != e:
                raise RecordsRefused(f"{k}: {n} is {v}, the size rule gives {e}")
        if r.get("metric") != "nmae":
            raise RecordsRefused(f"{k}: metric is {r.get('metric')}, expected nmae")
        for n in ("val_metric", "test_metric"):
            if not isinstance(r.get(n), (int, float)) or not math.isfinite(r[n]):
                raise RecordsRefused(f"{k}: {n} is {r.get(n)}")
        if r.get("tree_state") != "clean" or not re.fullmatch(r"[0-9a-f]{40}", r.get("git_commit") or ""):
            raise RecordsRefused(f"{k}: code version {r.get('git_commit')} ({r.get('tree_state')})")

    def one(name):
        vals = {records[k].get(name) for k in fits}
        if len(vals) != 1:
            raise RecordsRefused(f"records disagree on {name}: {sorted(map(str, vals))}")
        return vals.pop()

    meta = dict(pin, **{n: one(n) for n in ("torch_version", "layer_impl", "device", "gpu_name", "cuda_version")})
    if not meta["torch_version"]:
        raise RecordsRefused("records hold no torch_version")
    meta["git_commits"] = sorted({records[k]["git_commit"] for k in fits})  # may differ from X, and only under prereg/
    return meta


# ---- statistics ------------------------------------------------------------------------------------------------
def metric_table(records: dict, name: str) -> dict:
    """{arm: array [generator seed, model seed]}"""
    out = {arm: np.full((len(GEN_SEEDS), len(MODEL_SEEDS)), np.nan) for arm in ARMS}
    for r in records.values():
        out[r["arm"]][GEN_SEEDS.index(r["gen_seed"]), MODEL_SEEDS.index(r["model_seed"])] = r[name]
    return out


def compare(T: dict, a: str, b: str) -> dict:
    d = T[b] - T[a]  # NMAE: lower is better, so positive = A better
    return dict(a=a, b=b, delta=DELTA, main=seed_stats(d.mean(axis=1)), sensitivity=seed_stats(d.ravel()))


def beats_by_delta(c: dict) -> bool:
    return DIFF_A in c["labels"] and c["main"]["mean"] > c["delta"]


def outcome(c: dict) -> str:
    """One phrase, as in synth2b_analysis: "equivalent within delta" comes first, because a difference can be significant and
    still lie inside delta. The label column always shows both."""
    return WORDS[EQUIVALENT] if EQUIVALENT in c["labels"] else f"difference, {NAMES[c['a']]} better" if DIFF_A in c["labels"] \
        else f"difference, {NAMES[c['b']]} better" if DIFF_B in c["labels"] else NO_DIFFERENCE


def costs(records: dict) -> list[dict]:
    rows = []
    for arm in ARMS:
        rs = [r for r in records.values() if r["arm"] == arm]
        mean = lambda name: float(np.mean([r[name] for r in rs])) if all(r.get(name) is not None for r in rs) else None
        gpu = [r.get("peak_gpu_memory_gb") for r in rs]
        rows.append(dict(arm=arm, hidden=rs[0]["settings"]["hidden"], parameters=rs[0]["n_params"]["total"],
                         seconds=mean("seconds_total"), epochs=mean("epochs_run"), peak_gpu_gb=None if None in gpu else max(gpu)))
    return rows


def reference(root: Path = REPO) -> dict:
    """SHARE and RGAT on T3 with generator seeds 0 to 9, from synth2b's result file; {"why": ...} if it cannot be read or is not
    the locked study's. Read only."""
    path = Path(root) / "reports" / "synth2b_results.json"
    try:
        d, digest = json.loads(path.read_text()), (Path(root) / SYNTH2B_LOCK.lockfile).read_text().split()[0]
        if not d["status"]["complete"] or d["meta"]["addendum_sha256"] != digest:
            return dict(why=f"{path.name} is not a complete result under {SYNTH2B_LOCK.lockfile}")
        by = {a["arm"]: a for a in d["arms"] if a["cell"] == CELL}
        diff = next(c["main"] for c in d["primary"][CELL] if (c["a"], c["b"]) == ("share", "rgat"))
        return dict({arm: {k: by[arm][k] for k in ("mean", "sd")} for arm in ("share", "rgat")}, vs_rgat=diff,
                    code_commit=d["meta"]["code_commit"])
    except (OSError, ValueError, KeyError, IndexError, TypeError, StopIteration) as e:
        return dict(why=f"{path.name} could not be read ({type(e).__name__})")


def analyse(records: dict[str, dict], pin: dict, table: dict, failures: list[dict] = (), ref: dict | None = None) -> dict:
    meta = check_records(records, pin, table)
    T, V, arms = metric_table(records, "test_metric"), metric_table(records, "val_metric"), []
    for arm in ARMS:
        t, v = T[arm].mean(axis=1), V[arm].mean(axis=1)
        arms.append(dict(arm=arm, mean=float(t.mean()), sd=float(t.std(ddof=1)), val_mean=float(v.mean()), val_sd=float(v.std(ddof=1))))
    control = label_family([compare(T, *CONTROL)])[0]  # a family of one: p is unadjusted
    return dict(meta=meta, status=run_status(records, list(failures)), delta=DELTA, hidden=hidden_sizes(table), arms=arms,
                design=dict(cell=CELL, arms=list(ARMS), generator_seeds=list(GEN_SEEDS), model_seeds=list(MODEL_SEEDS)),
                control=control, control_holds=beats_by_delta(control),
                primary=label_family([compare(T, a, b) for a, b in PRIMARY]),
                descriptive=[compare(T, a, b) for a, b in DESCRIPTIVE], costs=costs(records), reference=ref or dict(why="not read"))


# ---- report ----------------------------------------------------------------------------------------------------
def render_status(st: dict) -> str:
    """The report while records are missing: no result."""
    return "\n".join(["# Synth2c study: status, no results", ""] + status_section(st)
                     + ["The analysis needs every record, so no result is shown.", "",
                        f"## Missing records ({len(st['missing'])})", ""] + [f"- `{k}`" for k in st["missing"]]) + "\n"


def comparison_table(comps: list[dict]) -> list[str]:
    labelled = "labels" in comps[0]
    cols = ["A vs B", "Unit", "Mean", "95% interval", "90% interval"] + ["p", "p (Holm)", "Label"] * labelled
    L = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for c in comps:
        for unit, s in ((f"{c['main']['n']} generator seeds", c["main"]), (f"sensitivity, {c['sensitivity']['n']} fits", c["sensitivity"])):
            main = s is c["main"]
            row = [f"{NAMES[c['a']]} vs {NAMES[c['b']]}" if main else "", unit, _f(s["mean"]), _ci(s["ci95"]), _ci(s["ci90"])]
            if labelled:
                row += [_p(s["p"]), _p(c["p_holm"]) if main else "", "; ".join(WORDS.get(x, x) for x in c["labels"]) if main else ""]
            L.append("| " + " | ".join(row) + " |")
    return L + [""]


def primary_section(res: dict) -> list[str]:
    c, count = res["control"], {x["arm"]: f"hidden {x['hidden']}, {x['parameters']:,} parameters" for x in res["costs"]}
    numbers = lambda c: (f"mean difference {_f(c['main']['mean'])}, 95% interval {_ci(c['main']['ci95'])}, 90% interval "
                         f"{_ci(c['main']['ci90'])}, δ = {c['delta']}")
    L = ["## Control and primary comparisons", "",
         f"Control, SHARE vs its cohort shuffle: **{'holds' if res['control_holds'] else 'FAILS'}** ({numbers(c)}). It holds if the "
         "comparison is labelled a difference with SHARE better and the mean exceeds δ.", ""]
    if not res["control_holds"]:
        L += ["**The control fails, so no claim is made.** The comparisons below are numbers only.", ""]
    for c, question in zip(res["primary"], QUESTIONS):
        L += [f"- **{NAMES[c['a']]} vs {NAMES[c['b']]}** ({question}; {count[c['a']]} vs {count[c['b']]}): "
              + (f"**{outcome(c)}** " if res["control_holds"] else "") + f"({numbers(c)}, p (Holm) {_p(c['p_holm'])})."]
        if res["control_holds"] and (DIFF_A in c["labels"] or DIFF_B in c["labels"]) and abs(c["main"]["mean"]) <= c["delta"]:
            L += ["  - Zero lies outside the 95% interval, but the mean difference is not larger than δ."]
    primary = res["primary"] if res["control_holds"] else [{k: v for k, v in c.items() if k != "labels"} for c in res["primary"]]
    return L + ["", f"### Primary family (Holm over the {len(PRIMARY)})", ""] + comparison_table(primary) + [
        "### Control (outside the family, so its p is not adjusted)", ""] + comparison_table([res["control"]])


def reference_section(res: dict) -> list[str]:
    ref, by = res["reference"], {a["arm"]: a for a in res["arms"]}
    level = lambda x: f"{x['mean']:.4f} ({x['sd']:.4f})"
    diff = lambda s: f"{_f(s['mean'])} {_ci(s['ci95'])}"
    now = next(c["main"] for c in res["primary"] if (c["a"], c["b"]) == ("share", "rgat"))
    old = [level(ref["share"]), level(ref["rgat"]), diff(ref["vs_rgat"])] if "share" in ref else [""] * 3
    L = ["### T3 in synth2b and here (SHARE and RGAT at hidden 64)", "",
         "Test NMAE: mean (SD over generator seeds). Difference: mean and 95% interval, positive = SHARE better. Different graphs of the "
         "same cell: nothing is pooled across the rows.", ""]
    if "share" not in ref:
        L += [f"**The synth2b row is empty:** {ref['why']}.", ""]
    rows = [["synth2b", "0 to 9"] + old, ["synth2c", "10 to 19", level(by["share"]), level(by["rgat"]), diff(now)]]
    return L + ["| Study | Generator seeds | SHARE | RGAT | SHARE vs RGAT |", "|" + "---|" * 5] + [
        "| " + " | ".join(r) + " |" for r in rows] + [""]


def render(res: dict) -> str:
    m, d = res["meta"], res["design"]
    G, S = len(d["generator_seeds"]), len(d["model_seeds"])
    gpu = f" ({m['gpu_name']}, CUDA {m['cuda_version']})" if m["device"] == "cuda" else ""
    t95, t90 = (_t_quantile(q, G - 1) for q in (0.975, 0.95))
    L = ["# Synth2c study: results (test split)", ""] + status_section(res["status"]) + [
        f"Code commit (pinned): `{m['code_commit']}`; HEAD of the fits: {', '.join(f'`{c}`' for c in m['git_commits'])}; "
        f"addendum sha256: `{m['addendum_sha256']}`. Fits on {m['device']}{gpu}, torch_version `{m['torch_version']}`, layers: "
        f"{m['layer_impl']}. **GPU runs are not bit-reproducible:** a rerun gives slightly different numbers.", ""] + analysis_commit_line(m) + [
        f"Design: cell {d['cell']} (R = 60, top 2 rows by relevance), {len(d['arms'])} arms × {G} fresh generator seeds "
        f"({d['generator_seeds'][0]} to {d['generator_seeds'][-1]}) × {S} model seeds = {res['status']['n_fits']} fits.", "",
        f"Hidden size {BASE_HIDDEN}, except by the size rule: RGAT matched {res['hidden']['rgat_matched']} (closest to SHARE's parameter count "
        f"at {BASE_HIDDEN}), SHARE large {res['hidden']['share_large']} (closest to RGAT's at {BASE_HIDDEN}).", "",
        f"Test NMAE, lower is better. Differences are signed so that positive means A is better. Unit: generator seed ({G}), after "
        f"averaging the {S} model seeds; intervals mean ± t × SD / √{G} with {G - 1} df (t = {t95:.3f} for 95%, {t90:.3f} for 90%). "
        f"The sensitivity rows use the {G * S} paired fits ({G * S - 1} df), which are not independent, and carry no label.", "",
        "Labels: *difference* = p < 0.05 after Holm within the family, and the 95% interval excludes 0; *equivalent within delta* = the 90% interval "
        f"lies strictly inside ±{res['delta']} (unadjusted). *No detectable difference* = neither: the data cannot separate the arms, "
        "which does not show that they perform the same.", "",
        "The cell was built to contain the mechanism SHARE has. The results show what the encoders can represent; they are not evidence "
        "about real data.", ""]
    L += primary_section(res)
    L += ["## Test and validation NMAE per arm (mean, SD over generator seeds)", "", "| Arm | Test | Validation |", "|---|---|---|"]
    L += [f"| {NAMES[a['arm']]} | {a['mean']:.4f} ({a['sd']:.4f}) | {a['val_mean']:.4f} ({a['val_sd']:.4f}) |" for a in res["arms"]]
    L += ["", "## Descriptive (no labels)", ""] + [f"- {NAMES[a]} vs {NAMES[b]}: {text}." for (a, b), text in DESCRIPTIVE.items()] + [""]
    L += comparison_table(res["descriptive"])
    num = lambda v, nd: "-" if v is None else f"{v:.{nd}f}"
    L += ["### Size and cost (means over the fits of an arm; memory is the largest peak)", "",
          "| Arm | Hidden | Parameters | Seconds per fit | Epochs | Peak GPU GB |", "|" + "---|" * 6]
    L += [f"| {NAMES[c['arm']]} | {c['hidden']} | {c['parameters']:,} | {num(c['seconds'], 1)} | {num(c['epochs'], 1)} | "
          f"{num(c['peak_gpu_gb'], 2)} |" for c in res["costs"]] + [""]
    return "\n".join(L + reference_section(res)).rstrip() + "\n"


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
        res = analyse(records, pin, size_table(), failures, reference(root))
    except RecordsRefused as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        st = run_status(records, failures)
        if st["missing"] and failures:
            (reports / "synth2c_results.json").write_text(json.dumps(dict(status=st), indent=1))
            (reports / "synth2c_results.md").write_text(render_status(st))
            print(f"wrote a status report without results: {reports / 'synth2c_results.md'}", file=sys.stderr)
        return 4
    res["meta"]["analysis_version"] = code_version(REPO)
    text, data = render(res), json.dumps(res, indent=1, default=float)  # everything is ready before a file is written
    (reports / "synth2c_results.json").write_text(data)
    (reports / "synth2c_results.md").write_text(text)
    print(f"wrote {reports / 'synth2c_results.md'} and synth2c_results.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
