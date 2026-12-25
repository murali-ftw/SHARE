"""Olist analysis (prereg/addendum_olist.md section 8). runs/olist/main records -> reports/07-olist/olist_results.md, .json.

    PYTHONPATH=src .venv/bin/python -m spatial.olist_analysis

The statistics are spatial.analysis (imported, not edited), with these parameters:
- Seven primary comparisons per task: the six of Stage A and AW in their order, then SHARE vs LightGBM + history.
- Paired seed interval t(0.975, 9), seeds 0-9. Paired entity bootstrap, 2,000 resamples of test orders,
  numpy.random.default_rng(20261226). Holm over the seven within the task, for each p-value type, at 0.05.
- delta = 0.01 ROC-AUC. Labels as AW section 9: "difference", "equivalent", else "no detectable difference".
- Shown beside delta, not used: 2 x the validation SD of SHARE over the seeds.
- Exploratory (unadjusted, no labels): GAT, GraphSAGE, global shuffle, LightGBM snapshot, and SHARE with the day-cohort
  shuffle but real order-item and order-payment edges (seeds 0-4).

Sensitivity tables, for the seven comparisons, unadjusted and without labels. No fit is added for them:
- Seller-clustered bootstrap (section 8): whole clusters are resampled, 2,000 times, same generator seed. An order's
  cluster is the seller of its first item (lowest order_item_id); an order without items is a cluster of its own.
- O2 label rules (section 3): the predictions of the main run, trained and early-stopped on the latest review's score,
  scored against labels from the earliest review's score or the minimum score. The orders are the same.

main() checks OLIST_LOCK before it reads any record or data. Imports neither torch nor LightGBM.
"""
from __future__ import annotations

import argparse
import contextlib
import json
from pathlib import Path

import numpy as np

from . import analysis as SA
from . import lock, olist_data, olist_pin
from .aw_analysis import RecordError, collect
from .aw_analysis import expected_arms as _aw_arms
from .aw_analysis import fit_key

REPO = Path(__file__).resolve().parents[2]
BOOT_SEED, DELTA = 20261226, 0.01
SHARE, HISTORY = ("share", "real"), ("lgbm_snapshot_history", "tabular")
OWN_KEPT = ("share", olist_data.OWN_KEPT)
PRIMARY = (*SA.PRIMARY, (7, SHARE, HISTORY))
ARM_NAMES = {**SA.ARM_NAMES, ("share", "shuffled_cohort"): "SHARE, day-cohort shuffle",
             HISTORY: "LightGBM snapshot + aggregates + history",
             OWN_KEPT: "SHARE, day-cohort shuffle, own item and payment edges real"}
EXPLORATORY = (*SA.exploratory_pairs(), (("gat", "real"), HISTORY), (("sage", "real"), HISTORY), (SHARE, OWN_KEPT))
O2_RULES = ("latest", "earliest", "minimum")  # the first is the task's


def expected_arms() -> dict[tuple, tuple]:
    """(model, mode) -> seeds: AW's design plus the history and own-edges-kept arms; 110 fits per task."""
    return {**_aw_arms(), HISTORY: tuple(range(10)), OWN_KEPT: tuple(range(5))}


def load_records(runs: Path, task: str) -> list[dict]:
    """Every main-run record of `task`, made with one code commit, addendum and fanout setting; graph fits on one device."""
    recs = []
    for arm, seeds in expected_arms().items():
        for s in seeds:
            p = Path(runs) / f"{fit_key(task, arm, s)}.json"
            if not p.exists():
                raise RecordError(f"missing record {p.name}: run_olist.py has not finished")
            r = json.loads(p.read_text())
            if (r.get("dataset"), r.get("stage"), r.get("task"), r.get("model"), r.get("mode"), r.get("seed")) != \
                    ("olist", "main", task, *arm, s):
                raise RecordError(f"{p.name}: record fields do not match its name or stage")
            if arm[1] != "tabular" and (r.get("layer_impl"), r["settings"]["fanouts"]) != ("edgewise", olist_data.FANOUTS):
                raise RecordError(f"{p.name}: layer or fanouts are not those of the addendum")
            # Name only: the predictions lie next to the record. An absolute path (old record) may be another machine's.
            z = p.parent / Path(r["predictions_file"]).name
            if not z.exists():
                raise RecordError(f"{p.name}: predictions file {z.name} is not next to the record")
            r["predictions_file"] = str(z)
            recs.append(r)
    for k in ("code_commit", "addendum_sha256", "test_lock"):
        vals = {r.get(k) for r in recs}
        if len(vals) != 1 or None in vals:
            raise RecordError(f"records disagree on {k}: {sorted(map(str, vals))}")
    devices = {r.get("device") for r in recs if r["mode"] != "tabular"}
    if len(devices) != 1 or None in devices:
        raise RecordError(f"graph records disagree on device: {sorted(map(str, devices))}")
    if recs[0]["test_lock"] != olist_data.OLIST_LOCK.lockfile:
        raise RecordError(f"records were made under {recs[0]['test_lock']}")
    return recs


def analyse(task: str, y: np.ndarray, preds: dict, record_metrics: dict | None = None, n_boot: int = SA.N_BOOT) -> dict:
    for arm, seeds in expected_arms().items():
        if tuple(sorted(preds.get(arm, {}))) != tuple(seeds):
            raise RecordError(f"{ARM_NAMES[arm]}: seeds {sorted(preds.get(arm, {}))}, expected {seeds}")
    return SA.analyse_task(task, "roc_auc", y, preds, DELTA, record_metrics=record_metrics, n_boot=n_boot,
                           boot_seed=BOOT_SEED, primary=PRIMARY, exploratory=EXPLORATORY, arm_names=ARM_NAMES)


# ---- sensitivity tables
def cluster_indices(y: np.ndarray, clusters: np.ndarray, n_boot: int, seed: int) -> tuple[list, int]:
    """n_boot index arrays: as many clusters as there are, drawn with replacement, each with all its rows, so the arrays
    differ in length. Single-class resamples are replaced by the next draw."""
    order = np.argsort(clusters, kind="stable")
    _, start, size = np.unique(clusters[order], return_index=True, return_counts=True)
    rng = np.random.default_rng(seed)
    out, redraws = [], 0
    while len(out) < n_boot:
        c = rng.integers(0, len(size), size=len(size))
        n = size[c]
        idx = order[np.repeat(start[c] - np.r_[0, np.cumsum(n)[:-1]], n) + np.arange(n.sum())]
        if y[idx].min() == y[idx].max():
            redraws += 1
            continue
        out.append(idx)
    return out, redraws


@contextlib.contextmanager
def _cluster_bootstrap(clusters: np.ndarray):
    """analyse_task draws its resamples through spatial.analysis.bootstrap_indices; swap in the clustered version."""
    saved = SA.bootstrap_indices
    SA.bootstrap_indices = lambda y, binary, n_boot, seed: cluster_indices(y, clusters, n_boot, seed)
    try:
        yield
    finally:
        SA.bootstrap_indices = saved


def _unlabelled(res: dict) -> list[dict]:
    """The seven comparisons without labels or Holm-adjusted p-values."""
    drop = lambda d: {k: v for k, v in d.items() if k != "p_holm"}
    return [dict(number=c["number"], A=c["A"], B=c["B"], seed=drop(c["seed"]), boot=drop(c["boot"])) for c in res["primary"]]


def _seven(task: str, y, preds: dict, n_boot: int) -> dict:
    return SA.analyse_task(task, "roc_auc", y, preds, DELTA, n_boot=n_boot, boot_seed=BOOT_SEED, primary=PRIMARY,
                           exploratory=(), arm_names=ARM_NAMES)


def seller_clusters(raw: olist_data.Raw, ids: np.ndarray) -> np.ndarray:
    """Cluster of each order: the seller of its first item, or a negative number of its own if it has no item."""
    s = olist_data.first_seller(raw)[ids]
    return np.where(s >= 0, s, -1 - np.arange(len(s)))


def clustered(task: str, y: np.ndarray, preds: dict, clusters: np.ndarray, n_boot: int = SA.N_BOOT) -> dict:
    used = {a for _, *pair in PRIMARY for a in pair}
    with _cluster_bootstrap(np.asarray(clusters)):
        res = _seven(task, y, {a: preds[a] for a in used}, n_boot)
    _, size = np.unique(clusters, return_counts=True)
    return dict(n_clusters=len(size), largest_cluster=int(size.max()), orders_without_items=int((np.asarray(clusters) < 0).sum()),
                n_boot=n_boot, boot_seed=BOOT_SEED, single_class_redraws=res["single_class_redraws"], comparisons=_unlabelled(res))


def rule_labels(raw: olist_data.Raw) -> dict:
    """{split: (order ids, {rule: O2 labels})}. The test split is present only if `raw` was read under the open lock."""
    frames = {k: olist_data.label_frame(raw, "O2", k) for k in O2_RULES}
    ref = frames[O2_RULES[0]]
    for f in frames.values():
        if not np.array_equal(f.order_id, ref.order_id):
            raise RuntimeError("the O2 label rules cover different orders")
    t = ref[olist_data.PURCHASE]
    splits = {"train": t < olist_data.VAL_START, "val": (t >= olist_data.VAL_START) & (t < olist_data.TEST_START)}
    if raw.with_test:
        splits["test"] = t >= olist_data.TEST_START
    return {sp: (ref.order_id[m].to_numpy(), {k: f.label[m].to_numpy(float) for k, f in frames.items()})
            for sp, m in splits.items()}


def rule_counts(labels: dict) -> list[dict]:
    return [dict(split=sp, rule=k, orders=len(ids), positives=int(y.sum()), changed=int((y != by[O2_RULES[0]]).sum()))
            for sp, (ids, by) in labels.items() for k, y in by.items()]


def label_rules(y_by_rule: dict, preds: dict, n_boot: int = SA.N_BOOT) -> dict:
    """Arm means and the seven comparisons under each rule other than the task's."""
    out = {}
    for rule in O2_RULES[1:]:
        res = _seven("O2", y_by_rule[rule], preds, n_boot)
        out[rule] = dict(arms={k: dict(n=a["n"], mean=a["mean"], sd=a["sd"]) for k, a in res["arms"].items()},
                         comparisons=_unlabelled(res))
    return out


def _comparison_rows(columns: list[tuple[str, list[dict], str]]) -> list[str]:
    """Columns: (title, comparisons, "seed" or "boot"); each cell is the estimate with its 95% interval."""
    L = ["| # | A vs B | " + " | ".join(t for t, *_ in columns) + " |", "|" + "---|" * (2 + len(columns))]
    cell = lambda d: f"{SA._f(d.get('point', d.get('mean')))} {SA._ci(d['ci95'])}"
    for i, c in enumerate(columns[0][1]):
        L.append(f"| {c['number']} | {c['A']} vs {c['B']} | " + " | ".join(cell(cs[i][k]) for _, cs, k in columns) + " |")
    return L


def render_sensitivity(t: dict) -> str:
    L = []
    if "seller_clusters" in t:
        c = t["seller_clusters"]
        L += [f"### {t['task']}: bootstrap clustered by seller", "",
              f"Whole clusters of orders are resampled. Cluster: seller of the order's first item (lowest order_item_id). "
              f"{c['n_clusters']:,} clusters, the largest with {c['largest_cluster']:,} orders; {c['orders_without_items']:,} "
              f"orders without items are clusters of their own. {c['n_boot']} resamples, numpy default_rng({c['boot_seed']}); "
              f"single-class resamples redrawn: {c['single_class_redraws']}. Estimate and 95% interval, unadjusted, no label.", "",
              *_comparison_rows([("Orders resampled", t["primary"], "boot"), ("Sellers resampled", c["comparisons"], "boot")]), ""]
    if "label_rules" in t:
        r = t["label_rules"]
        L += [f"### {t['task']}: other label rules", "",
              "The task labels an order by its latest review. The same predictions are scored here against labels from the "
              "earliest review or the minimum score. No model was refitted: training and early stopping used the latest "
              "review. No label.", "", "| Split | Rule | Orders | Positives | Labels that differ from latest |", "|---|---|---|---|---|",
              *(f"| {x['split']} | {x['rule']} | {x['orders']:,} | {x['positives']:,} | {x['changed']:,} |" for x in t["label_rule_counts"]),
              "", "| Arm | Latest | " + " | ".join(k.capitalize() for k in r) + " |", "|" + "---|" * (2 + len(r)),
              *(f"| {n} | {a['mean']:.4f} | " + " | ".join(f"{x['arms'][n]['mean']:.4f}" for x in r.values()) + " |"
                for n, a in t["arms"].items()), ""]
        for key, name in (("seed", "Paired seed estimate"), ("boot", "Entity bootstrap estimate")):
            L += [f"{name} and 95% interval, unadjusted:", "",
                  *_comparison_rows([("Latest", t["primary"], key)] + [(k.capitalize(), x["comparisons"], key) for k, x in r.items()]), ""]
    return "\n".join(L)


def render(results: dict) -> str:
    txt = SA.render(results)
    for old, new in (("# Stage A results (test split)\n", "# Olist results (test split)\n"),
                     ("Generated by `spatial.analysis` as fixed in prereg/addendum.md section 12",
                      "Generated by `spatial.olist_analysis` (statistics from `spatial.analysis`) as fixed in "
                      "prereg/addendum_olist.md section 8"),
                     ("across the six primary comparisons", "across the seven primary comparisons")):
        if old not in txt:
            raise RuntimeError("spatial.analysis.render changed; update olist_analysis.render")
        txt = txt.replace(old, new, 1)
    notes = "".join(f"- {t['task']}: graph fits on {t['device']}. 2 x the validation SD of SHARE over seeds 0-9 = {t['two_val_sd']:.4f}; "
                    f"delta = {t['delta']}.\n" for t in results["tasks"])
    sens = "\n".join(filter(None, map(render_sensitivity, results["tasks"])))
    if sens:
        txt += "\n## Sensitivity tables\n\n" + sens
    return txt + "\n## Notes\n\n" + notes + ("- Orders that share a seller are not independent, so the entity bootstrap "
                                             "intervals are likely too narrow; the seller-clustered table "
                                             "shows how much.\n")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(REPO / "runs/olist/main"))
    ap.add_argument("--md", default=str(REPO / "reports/07-olist/olist_results.md"))
    ap.add_argument("--json", default=str(REPO / "reports/07-olist/olist_results.json"))
    a = ap.parse_args(argv)
    digest = lock.check_unlocked(spec=olist_data.OLIST_LOCK)  # before any record or data is read
    olist_pin.check()
    if not olist_data.GATE_PASSED:
        raise RecordError("spatial.olist_data.GATE_PASSED is not set, or no task passed the gate")
    from .runner import _git
    meta = dict(git_commit=_git(REPO, "rev-parse", "HEAD").stdout.strip(), addendum_sha256=digest)
    out = dict(meta=meta, tasks=[])
    for tn in olist_data.GATE_PASSED:
        recs = load_records(Path(a.runs), tn)
        if recs[0]["addendum_sha256"] != digest:
            raise RecordError("records were made under a different addendum")
        if meta.setdefault("code_commit", recs[0]["code_commit"]) != recs[0]["code_commit"]:
            raise RecordError("tasks were run at different code commits")
        df = lock.test_table(olist_data.load_task(olist_data.load_dataset(), tn), spec=olist_data.OLIST_LOCK).df
        preds, recm, ids = collect(recs)
        if not np.array_equal(df.order_id.to_numpy(), ids):  # the key of an order is its node id
            raise RecordError(f"{tn}: prediction rows are not the test table's, in order")
        y, raw = df.label.to_numpy(float), olist_data.get_raw()
        res = analyse(tn, y, preds, record_metrics=recm)
        res["device"] = next(r["device"] for r in recs if r["mode"] != "tabular")
        res["seller_clusters"] = clustered(tn, y, preds, seller_clusters(raw, ids))
        if tn == "O2":
            labels = rule_labels(raw)
            if not (np.array_equal(labels["test"][0], ids) and np.array_equal(labels["test"][1]["latest"], y)):
                raise RecordError("the label rules do not match the test table")
            res["label_rules"], res["label_rule_counts"] = label_rules(labels["test"][1], preds), rule_counts(labels)
        res["two_val_sd"] = 2 * float(np.std([r["val_metric"] for r in recs if (r["model"], r["mode"]) == SHARE], ddof=1))
        out["tasks"].append(res)
    Path(a.md).parent.mkdir(parents=True, exist_ok=True)
    Path(a.json).write_text(json.dumps(out, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    Path(a.md).write_text(render(out))
    print(f"wrote {a.md} and {a.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
