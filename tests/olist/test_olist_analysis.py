"""spatial.olist_analysis on synthetic predictions only. No Olist label and no test row is read."""
import json
import shutil
from functools import partial
from types import SimpleNamespace

import numpy as np
import pytest
from scipy import stats

from spatial import analysis as SA
from spatial import lock, olist_analysis as A, olist_data as D

FAN = [5, 3, 3, 3, 3]
STRENGTH = {("share", "real"): 2.0, ("share", "none"): 0.3, ("share", "shuffled_cohort"): 0.6, A.HISTORY: 3.5}


def synthetic(n=600, seed=0):
    rng = np.random.default_rng(seed)
    y, z = (rng.random(n) < 0.15).astype(float), rng.normal(size=n)
    preds = {}
    for i, (arm, seeds) in enumerate(A.expected_arms().items()):
        noise = 1e-4 if arm in (("rgcn", "real"), ("rgat", "real")) else 1.0  # RGCN = RGAT
        preds[arm] = {s: STRENGTH.get(arm, 1.0) * y + 0.5 * z + noise * np.random.default_rng(1000 * i + s).normal(size=n)
                      for s in seeds}
    return y, preds


@pytest.fixture(scope="module")
def result():
    y, preds = synthetic()
    return A.analyse("O2", y, preds), y, preds


def test_seven_comparisons_and_parameters(result):
    res = result[0]
    assert [(c["number"], c["A"], c["B"]) for c in res["primary"]] == [
        (1, "SHARE", "RGCN"), (2, "SHARE", "RGAT"), (3, "SHARE", "SHARE, day-cohort shuffle"), (4, "SHARE", "SHARE, no edges"),
        (5, "SHARE", "LightGBM snapshot + aggregates"), (6, "RGAT", "RGCN"),
        (7, "SHARE", "LightGBM snapshot + aggregates + history")]
    assert (res["delta"], res["n_boot"], res["boot_seed"], res["metric"]) == (0.01, 2000, 20261226, "roc_auc")
    assert all(c["seeds"] == list(range(10)) for c in res["primary"])
    assert all("labels" not in c for c in res["exploratory"])
    own = [c for c in res["exploratory"] if "own item" in c["B"] and c["A"] == "SHARE"]
    assert len(own) == 1 and own[0]["seeds"] == list(range(5))


def test_statistics(result):
    res, y, preds = result
    c = res["primary"][6]
    d = np.array([SA.auc(y, preds["share", "real"][s]) - SA.auc(y, preds[A.HISTORY][s]) for s in range(10)])
    h = stats.t.ppf(0.975, 9) * d.std(ddof=1) / np.sqrt(10)
    assert np.allclose(c["seed"]["ci95"], [d.mean() - h, d.mean() + h])
    for k in ("seed", "boot"):  # Holm over all seven
        p = [x[k]["p"] for x in res["primary"]]
        assert [x[k]["p_holm"] for x in res["primary"]] == SA.holm(p) and max(SA.holm(p)) >= 0
    k = int(np.argmin([x["seed"]["p"] for x in res["primary"]]))
    assert res["primary"][k]["seed"]["p_holm"] == pytest.approx(min(1, 7 * res["primary"][k]["seed"]["p"]))
    idx, _ = SA.bootstrap_indices(y, True, 1, A.BOOT_SEED)
    assert (idx[0] == np.random.default_rng(20261226).integers(0, len(y), len(y))).all()


def test_labels(result):
    lab = {c["number"]: c["labels"] for c in result[0]["primary"]}
    assert lab[4] == ["difference, in A's favour"] and lab[6] == ["equivalent"] and lab[7] == ["difference, in B's favour"]


def _write(d, y, preds, change=None):
    for arm, by in preds.items():
        for s, p in by.items():
            k = A.fit_key("O2", arm, s)
            np.savez(d / f"{k}.npz", test_ids=np.arange(len(y)), test_pred=p)
            r = dict(dataset="olist", stage="main", task="O2", model=arm[0], mode=arm[1], seed=s, key=k, code_commit="Y",
                     addendum_sha256="h", test_lock="prereg/LOCK_olist", predictions_file=f"{k}.npz",
                     test_metric=SA.auc(y, p), val_metric=0.7 + s / 1000, layer_impl="edgewise", settings=dict(fanouts=FAN),
                     device="cpu" if arm[1] == "tabular" else "cuda")
            (d / f"{k}.json").write_text(json.dumps({**r, **(change or {}).get(k, {})}))


def test_records_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setattr(D, "FANOUTS", FAN)
    y, preds = synthetic(300, 5)
    _write(tmp_path, y, preds)
    recs = A.load_records(tmp_path, "O2")
    assert len(recs) == 110
    p, m, _ = A.collect(recs)
    res = dict(A.analyse("O2", y, p, record_metrics=m, n_boot=50), two_val_sd=0.004, device="cuda")
    md = A.render(dict(meta=dict(code_commit="Y", git_commit="H", addendum_sha256="h"), tasks=[res]))
    assert md.startswith("# Olist results") and "seven primary comparisons" in md and "six" not in md
    assert "prereg/addendum_olist.md section 8" in md and "0.0040; delta = 0.01" in md and "graph fits on cuda" in md


@pytest.mark.parametrize("change,match", [
    (dict(code_commit="Z"), "code_commit"), (dict(stage="gate"), "stage"), (dict(settings=dict(fanouts=[10] * 3)), "fanouts"),
    (dict(layer_impl="ported"), "layer"), (dict(device="cpu"), "device"), (dict(test_lock="prereg/LOCK_planted"), "test_lock")])
def test_bad_records_refused(tmp_path, monkeypatch, change, match):
    monkeypatch.setattr(D, "FANOUTS", FAN)
    y, preds = synthetic(50)
    k = A.fit_key("O2", ("rgat", "real"), 4)
    _write(tmp_path, y, preds, {k: change})
    with pytest.raises(A.RecordError, match=match):
        A.load_records(tmp_path, "O2")
    (tmp_path / f"{k}.json").unlink()
    with pytest.raises(A.RecordError, match="missing record"):
        A.load_records(tmp_path, "O2")


def test_missing_seed_refused():
    y, preds = synthetic(100)
    del preds[A.HISTORY][9]
    with pytest.raises(A.RecordError, match="history"):
        A.analyse("O2", y, preds, n_boot=10)


@pytest.mark.skipif((lock.REPO / D.OLIST_LOCK.lockfile).exists(), reason="Olist lock present")
def test_main_refused_without_lock(tmp_path):
    with pytest.raises(lock.TestSplitLocked, match="olist"):
        A.main(["--runs", str(tmp_path), "--md", str(tmp_path / "r.md"), "--json", str(tmp_path / "r.json")])
    assert not (tmp_path / "r.md").exists()


# ---- sensitivity tables
def test_cluster_resamples_are_whole_clusters():
    rng = np.random.default_rng(0)
    clusters = rng.integers(-3, 12, 200)
    y = (rng.random(200) < 0.3).astype(float)
    out, redraws = A.cluster_indices(y, clusters, 200, 7)
    names, size = np.unique(clusters, return_counts=True)
    first = np.random.default_rng(7).integers(0, len(names), len(names))
    assert redraws == 0 and len({len(i) for i in out}) > 1
    for i in out:
        n = np.bincount(i, minlength=200)
        per = [set(n[clusters == c]) for c in names]
        assert all(len(s) == 1 for s in per) and sum(s.pop() for s in per) == len(names)
    assert np.array_equal(out[0], np.concatenate([np.nonzero(clusters == names[c])[0] for c in first]))
    assert A.cluster_indices(np.r_[1.0, np.zeros(9)], np.arange(10), 50, 0)[1] > 0  # one-class draws are replaced


def test_clusters_of_one_order_give_the_entity_bootstrap(result):
    res, y, preds = result
    c = A.clustered("O2", y, preds, np.arange(len(y)))
    assert [x["boot"]["ci95"] for x in c["comparisons"]] == [x["boot"]["ci95"] for x in res["primary"]]
    assert SA.bootstrap_indices.__module__ == "spatial.analysis"


def test_clustered_intervals_widen_when_orders_of_a_seller_agree():
    """20 copies of each order under one seller: the entity bootstrap counts them as independent."""
    y, preds = synthetic(60, 3)
    y, preds = np.repeat(y, 20), {a: {s: np.repeat(p, 20) for s, p in by.items()} for a, by in preds.items()}
    c = A.clustered("O1", y, preds, np.repeat(np.arange(60), 20), n_boot=300)
    e = A.analyse("O1", y, preds, n_boot=300)["primary"]
    width = lambda x: np.diff(x["boot"]["ci95"])[0]
    assert width(c["comparisons"][3]) > 2.5 * width(e[3]) and (c["n_clusters"], c["largest_cluster"]) == (60, 20)
    assert c["comparisons"][3]["boot"]["point"] == e[3]["boot"]["point"]


def test_first_seller_is_that_of_the_lowest_item_number(ctx):
    raw = ctx.raw
    got = D.first_seller(raw)
    best = {}
    for o, k, s in raw.items[["order", "order_item_id", "seller"]].itertuples(index=False):
        if o not in best or k < best[o][0]:
            best[o] = (k, s)
    assert (got >= 0).sum() == len(best) and all(got[o] == s for o, (_, s) in best.items())
    c = A.seller_clusters(raw, np.arange(len(got)))
    assert len(np.unique(c)) == len(np.unique(got[got >= 0])) + (got < 0).sum()  # no item: a cluster of its own
    assert "order_item_id" not in ctx.db.table_dict["order_items"].df


def test_rule_labels_train_and_validation_only(ctx):
    labels = A.rule_labels(ctx.raw)
    assert set(labels) == {"train", "val"}  # test needs the lock
    n = {(r["split"], r["rule"]): r for r in A.rule_counts(labels)}
    changed = {(sp, k): n[sp, k]["changed"] for sp in labels for k in A.O2_RULES}
    assert changed["train", "latest"] == changed["val", "latest"] == 0
    raw = ctx.raw
    by_order = raw.reviews.dropna(subset="score").groupby("order").score
    for sp, (ids, by) in labels.items():
        assert np.array_equal(by["minimum"], (by_order.min()[ids] <= 2).to_numpy(float))
        differ = (by["earliest"] != by["latest"]) | (by["minimum"] != by["latest"])
        assert differ.sum() == {"train": 89, "val": 6}[sp]  # docs/olist/audit_o2.md
        assert (by["minimum"] >= by["latest"]).all() and (by["minimum"] >= by["earliest"]).all()


def test_sensitivity_tables_are_rendered_without_labels(result):
    y, preds = synthetic(300, 5)
    flip = y.copy()
    flip[:10] = 1 - flip[:10]
    by = dict(latest=y, earliest=y, minimum=flip)
    res = dict(A.analyse("O2", y, preds, n_boot=50), two_val_sd=0.004, device="cpu",
               seller_clusters=A.clustered("O2", y, preds, np.arange(300) // 3, n_boot=50),
               label_rules=A.label_rules(by, preds, n_boot=50),
               label_rule_counts=A.rule_counts({"test": (np.arange(300), by)}))
    same, other = (res["label_rules"][k]["comparisons"] for k in ("earliest", "minimum"))
    assert [c["seed"]["mean"] for c in same] == [c["seed"]["mean"] for c in res["primary"]] != [c["seed"]["mean"] for c in other]
    md = A.render(dict(meta=dict(code_commit="Y", git_commit="H", addendum_sha256="h"), tasks=[res]))
    part = md[md.index("## Sensitivity tables"):md.index("## Notes")]
    assert "| test | minimum | 300 |" in part and "100 clusters, the largest with 3 orders" in part
    assert part.count("| 7 | SHARE vs LightGBM") == 3 and "detectable" not in part and "equivalent" not in part
    for c in (*same, *other, *res["seller_clusters"]["comparisons"]):
        assert "labels" not in c and "p_holm" not in c["seed"] and "p_holm" not in c["boot"]
    json.dumps(res, default=lambda o: o.tolist())


@pytest.mark.parametrize("old_records", [False, True])
def test_analysis_of_records_copied_to_another_folder(tmp_path, monkeypatch, old_records):
    """main() on a copy of the records and predictions, with the original folder gone. Synthetic labels and predictions."""
    here, there = tmp_path / "gpu/main", tmp_path / "mac/main"
    here.mkdir(parents=True)
    y, preds = synthetic(300, 5)
    keys = [A.fit_key("O2", arm, s) for arm, by in preds.items() for s in by]
    _write(here, y, preds, {k: dict(predictions_file=str(here / f"{k}.npz")) for k in keys} if old_records else None)
    shutil.copytree(here, there)
    shutil.rmtree(here)
    ids = np.arange(len(y))
    monkeypatch.setattr(D, "FANOUTS", FAN)
    monkeypatch.setattr(D, "GATE_PASSED", ("O2",))
    monkeypatch.setattr(D, "get_raw", lambda: None)
    monkeypatch.setattr(A.olist_pin, "check", lambda: None)
    monkeypatch.setattr(A.lock, "check_unlocked", lambda *a, **k: "h")
    monkeypatch.setattr(A.lock, "test_table", lambda *a, **k: SimpleNamespace(df=SimpleNamespace(
        order_id=SimpleNamespace(to_numpy=lambda: ids), label=SimpleNamespace(to_numpy=lambda t: y))))
    monkeypatch.setattr(A, "seller_clusters", lambda raw, ids: ids // 3)
    monkeypatch.setattr(A, "rule_labels", lambda raw: {"test": (ids, {k: y for k in A.O2_RULES})})
    for name in ("analyse", "clustered", "label_rules"):
        monkeypatch.setattr(A, name, partial(getattr(A, name), n_boot=20))
    assert A.main(["--runs", str(there), "--md", str(tmp_path / "r.md"), "--json", str(tmp_path / "r.json")]) == 0
    arms = json.loads((tmp_path / "r.json").read_text())["tasks"][0]["arms"]
    assert arms["SHARE"]["mean"] == pytest.approx(np.mean([SA.auc(y, p) for p in preds[A.SHARE].values()]))
    (there / f"{keys[0]}.npz").unlink()
    with pytest.raises(A.RecordError, match="not next to the record"):
        A.load_records(there, "O2")
