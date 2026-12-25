"""AdventureWorks loader tests (spatial.aw_data). Train and validation seeds only; the test split is
checked to be locked and is never read. Run: PYTHONPATH=src .venv/bin/python -m pytest tests/aw -q -s"""
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from spatial import aw_data as A
from spatial import lock
from spatial.data import seed_arrays
from spatial.features import build_features
from spatial.graph import build_graph, to_seconds
from spatial.sampling import TemporalNeighborSampler

DEPTH, FANOUT, N_SEEDS = 3, 10, 200
REPORT = A.DATA.parent / "docs" / "labels_report.md"

# SHARE2 docs/dataset.md section 3: null child keys (no edge); no orphans anywhere
DOCUMENTED_NULL_FK = {(A.NT(k[0]), k[1]): v for k, v in {
    ("Production.BillOfMaterials", "ProductAssemblyID"): 103, ("Production.Product", "ProductModelID"): 209,
    ("Production.Product", "ProductSubcategoryID"): 209, ("Sales.Customer", "StoreID"): 18484,
    ("Sales.SalesOrderHeader", "CreditCardID"): 1131, ("Sales.SalesOrderHeader", "CurrencyRateID"): 17489,
    ("Sales.SalesOrderHeader", "SalesPersonID"): 27659, ("Sales.SalesPerson", "TerritoryID"): 3,
}.items()}
# change B: label-bearing columns that must not reach any visible node's features or edges
LABEL_BEARING = {
    "D": {"Production.WorkOrder": ["EndDate", "ModifiedDate", "ScrappedQty", "StockedQty", "ScrapReasonID"],
          "Production.WorkOrderRouting": ["ActualStartDate", "ActualEndDate", "ActualResourceHrs", "PlannedCost",
                                          "ActualCost", "ScheduledEndDate", "ModifiedDate"]},
    "A": {"Purchasing.PurchaseOrderDetail": ["ReceivedQty", "StockedQty", "RejectedQty"],
          "Purchasing.PurchaseOrderHeader": ["Status"]},
}


@pytest.fixture(scope="module")
def ctx():
    ds = A.load_dataset()
    tasks = {n: A.load_task(ds, n) for n in A.AW_TASKS}
    db = A.get_database()
    g = build_graph(db)
    return db, g, tasks


def fwd(g):
    return [et for et in g.edge_types if et[1].startswith("f2p_")]


def test_graph_counts_match_dataset_md(ctx):
    _, g, _ = ctx
    assert len(g.node_types) == 27
    assert sum(g.num_nodes.values()) == 496_576
    assert len(fwd(g)) == 36 and len(g.edge_types) == 72
    assert sum(g.num_edges(et) for et in fwd(g)) == 968_975
    assert all("." not in nt for nt in g.node_types)
    assert "Person_Person" not in g.node_types and "Production_ScrapReason" not in g.node_types
    assert "Production_ProductInventory" not in g.node_types


def test_every_pkey_unique(ctx):
    db, _, _ = ctx
    for n, t in db.table_dict.items():
        assert t.pkey_col is not None, n
        assert t.df[t.pkey_col].is_unique, n


def test_dropped_fk_rows_only_documented(ctx):
    _, g, _ = ctx
    assert {k: v for k, v in g.dropped_fk_rows.items() if v} == DOCUMENTED_NULL_FK


def test_compound_fk_named_and_derived_edge(ctx):
    db, g, _ = ctx
    fk = pd.read_parquet(A.DATA / "adventureworks_bak/_foreign_keys.parquet")
    assert fk.fk_name.nunique() == 90 and len(fk) == 91
    sizes = fk.groupby("fk_name").size()
    assert list(sizes[sizes > 1].index) == [A.COMPOUND_FK]
    sod = db.table_dict["Sales_SalesOrderDetail"]
    assert sod.fkey_col_to_pkey_table[A.SOP_KEY_COL] == "Sales_SpecialOfferProduct"
    assert sod.fkey_col_to_pkey_table["ProductID"] == "Production_Product"
    assert db.fk_names[("Sales_SalesOrderDetail", "ProductID")] == "derived"
    assert db.fk_names[("Sales_SalesOrderDetail", A.SOP_KEY_COL)] == A.COMPOUND_FK
    assert g.num_edges(("Sales_SalesOrderDetail", "f2p_ProductID", "Production_Product")) == 121_317
    assert g.num_edges(("Sales_SalesOrderDetail", f"f2p_{A.SOP_KEY_COL}", "Sales_SpecialOfferProduct")) == 121_317


def test_time_columns(ctx):
    db, _, _ = ctx
    timed = {n: t.time_col for n, t in db.table_dict.items() if t.time_col}
    assert timed == {A.NT(k): v for k, v in A.TIME_COL.items()}
    for n, c in timed.items():
        assert c not in ("ModifiedDate", "EndDate"), n
    th = A._read("Production.TransactionHistory").set_index("TransactionID").TransactionDate
    t = db.table_dict["Production_TransactionHistory"].df.set_index("TransactionID").EdgeTime
    assert ((t - th.loc[t.index]) == pd.Timedelta(seconds=1)).all()


@pytest.mark.parametrize("task", A.AW_TASKS)
def test_masked_and_label_bearing_columns_absent(ctx, task):
    db, g, tasks = ctx
    feats = build_features(db, tasks[task].val_timestamp)
    for n, cols in A.MASKS.items():
        n = A.NT(n)
        f = set(feats[n].num_cols) | set(feats[n].cat_cols)
        assert not (f & set(cols)), (n, f & set(cols))
        assert not (set(db.table_dict[n].df.columns) & set(cols)), n
    for _, spec in LABEL_BEARING.items():  # checked for every task: one database serves all four
        for n, cols in spec.items():
            n = A.NT(n)
            f = set(feats[n].num_cols) | set(feats[n].cat_cols) | set(db.table_dict[n].df.columns)
            assert not (f & set(cols)), (task, n, f & set(cols))
    for et in g.edge_types:
        assert "ScrapReason" not in et[0] + et[2] and "ScrapReason" not in et[1], et
    for n, tf in feats.items():  # no ModifiedDate anywhere
        assert not any("ModifiedDate" in c for c in tf.num_cols + tf.cat_cols), n


def _report_counts():
    txt = REPORT.read_text()
    out = {}
    for sec in re.split(r"\n## ", txt)[1:]:
        t = sec[0]
        for sp in ("train", "val", "test"):
            m = re.search(rf"^\| {sp} \| ([\d,]+) \| ([\d,]+|-) \|", sec, re.M)
            out[(t, sp)] = (int(m.group(1).replace(",", "")), None if m.group(2) == "-" else int(m.group(2).replace(",", "")))
    return out


@pytest.mark.parametrize("task", A.AW_TASKS)
def test_label_tables_match_labels_report(ctx, task):
    _, g, tasks = ctx
    rep = _report_counts()
    t = tasks[task]
    for sp in ("train", "val"):
        df = t.get_table(sp).df
        rows, pos = rep[(task, sp)]
        assert len(df) == rows, (task, sp)
        if pos is not None:
            assert int(df.label.sum()) == pos, (task, sp)
        ids, times, _ = seed_arrays(g, t, sp)
        assert (ids >= 0).all()
        assert (times == to_seconds(df.seed_time) + t.visibility_offset_s).all()
    assert t.n_rows("test") == rep[(task, "test")][0]


@pytest.mark.skipif((lock.REPO / "prereg/LOCK_aw").exists(), reason="AW lock present")
def test_test_split_locked(ctx):
    _, _, tasks = ctx
    for t in tasks.values():
        with pytest.raises(lock.TestSplitLocked):
            t.get_table("test")
        with pytest.raises(lock.TestSplitLocked):
            t.evaluate(np.zeros(3))
        with pytest.raises(PermissionError):
            seed_arrays(None, t, "test")


def test_visibility_offsets():
    assert {n: A.TASKS[n][4] for n in A.AW_TASKS} == {"D": 0, "A": 0, "R": -1, "P": -1}


def _sample(g, t, sp, n, rng):
    ids, times, df = seed_arrays(g, t, sp)
    pick = rng.choice(len(ids), size=min(n, len(ids)), replace=False)
    sub = TemporalNeighborSampler(g, [FANOUT] * DEPTH).sample(t.entity_table, ids[pick], times[pick], rng)
    cutoff = to_seconds(df.seed_time.iloc[pick])
    return sub, cutoff


@pytest.mark.parametrize("task", A.AW_TASKS)
@pytest.mark.parametrize("split", ["train", "val"])
def test_no_edge_at_or_after_sampler_time(ctx, task, split):
    """Every sampled node and edge has time <= the sampler time t (= seed_time + offset). For R and P
    (offset -1 s) that means strictly before the cutoff: no row dated at or after the cutoff is visible."""
    _, g, tasks = ctx
    t = tasks[task]
    sub, cutoff = _sample(g, t, split, N_SEEDS, np.random.default_rng(7))
    n_e = 0
    for nt, ids in sub.node_gid.items():
        tt = sub.seed_time[sub.node_seed[nt]]
        assert (g.node_time[nt][ids] <= tt).all(), nt
        if t.visibility_offset_s < 0:
            assert (g.node_time[nt][ids] < cutoff[sub.node_seed[nt]]).all(), nt
    for et, eids in sub.edge_eid.items():
        s = sub.node_seed[et[2]][sub.edge_dst[et]]
        assert (g.edge_time[et][eids] <= sub.seed_time[s]).all(), et
        assert (g.node_time[et[0]][g.edge_src[et][eids]] <= sub.seed_time[s]).all(), et
        if t.visibility_offset_s < 0:
            assert (g.edge_time[et][eids] < cutoff[s]).all(), et
        n_e += len(eids)
    assert n_e > 0


def _hop1_visible(g, t, ids, times):
    """Per seed: number of visible incoming edges, per in-type, at hop 1."""
    smp = TemporalNeighborSampler(g, [FANOUT])
    return {et: smp._eligible_count(et, ids, times) for et in g.in_types(t.entity_table)}


@pytest.mark.parametrize("task", A.AW_TASKS)
def test_share_of_seeds_with_visible_edges(ctx, task, capsys):
    _, g, tasks = ctx
    t = tasks[task]
    for sp in ("train", "val"):
        ids, times, _ = seed_arrays(g, t, sp)
        vis = _hop1_visible(g, t, ids, times)
        any_edge = np.zeros(len(ids), dtype=bool)
        for c in vis.values():
            any_edge |= c > 0
        with capsys.disabled():
            print(f"\n[visibility] task {task} {sp}: {any_edge.mean():.4f} of {len(ids):,} seeds have >= 1 visible "
                  f"hop-1 edge (sampler offset {t.visibility_offset_s:+d} s)")
        assert any_edge.mean() > 0


@pytest.mark.parametrize("task", ["D", "A"])
def test_own_parent_edges_visible(ctx, task, capsys):
    """D and A (offset 0): every seed sees the edge from each of its own FK parents (rev_f2p into the seed)."""
    db, g, tasks = ctx
    t = tasks[task]
    tab = db.table_dict[t.entity_table]
    for sp in ("train", "val"):
        ids, times, _ = seed_arrays(g, t, sp)
        vis = _hop1_visible(g, t, ids, times)
        for col, parent in tab.fkey_col_to_pkey_table.items():
            et = (parent, f"rev_f2p_{col}", t.entity_table)
            has_parent = tab.df[col].notna().to_numpy()[ids]
            share = float((vis[et][has_parent] >= 1).mean())
            with capsys.disabled():
                print(f"\n[own parent] task {task} {sp}: {et[0]} via {col}: {share:.4f} of {int(has_parent.sum()):,} seeds")
            assert share == 1.0, (task, sp, col)


@pytest.mark.parametrize("task", A.AW_TASKS)
def test_cohort_shuffle_keeps_visible_degrees(ctx, task):
    """Cohort-preserving shuffle (the step-5 control). Its invariant, as in Stage A: every parent keeps, at
    every time t, the same number of incoming edges visible at t (checked at this task's validation sampler
    times), so hop-1 subgraphs have exactly the real graph's size. Deeper hops reach other nodes and may differ."""
    _, g, tasks = ctx
    g_coh, stats = A.shuffle_graph(g, run_seed=0, cohort=True)
    exempt = [s for s in stats if s["floor_exempt"]]
    assert [s["relation"] for s in exempt] == sorted(A.FLOOR_EXEMPT)
    assert all(s["pct_endpoint_changed"] >= 50 for s in stats if not s["floor_exempt"])
    _, glob = A.shuffle_graph(g, run_seed=0)
    assert all(s["pct_endpoint_changed"] < 50 for s in glob if s["floor_exempt"])  # floor unattainable
    t = tasks[task]
    ids, times, _ = seed_arrays(g, t, "val")
    for tt in np.unique(times)[:: max(1, len(np.unique(times)) // 5)]:
        for et in g.edge_types:
            if not et[1].startswith("f2p_"):
                continue
            for gg in (g, g_coh):
                ft = np.maximum(gg.edge_time[et], gg.node_time[et[0]][gg.edge_src[et]])
                d = np.bincount(gg.edge_dst[et][ft <= tt], minlength=g.num_nodes[et[2]])
                if gg is g:
                    d_real = d
            assert (d == d_real).all(), (et, tt)
    pick = np.random.default_rng(3).choice(len(ids), size=min(N_SEEDS, len(ids)), replace=False)
    sizes = []
    for gg in (g, g_coh):
        sub = TemporalNeighborSampler(gg, [FANOUT]).sample(t.entity_table, ids[pick], times[pick],
                                                           np.random.default_rng(11))
        sizes.append({nt: len(v) for nt, v in sub.node_gid.items()})
    assert sizes[0] == sizes[1]
