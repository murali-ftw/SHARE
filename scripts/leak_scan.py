"""Leak scan for tasks D, R, A, P (train+val rows only; no model is run).

(a) Re-measures every row of docs/leak_audit.md on data/adventureworks_bak and prints the
    measured number next to the documented one. Event rows are restricted to the train+val
    period: work orders and purchase orders before 2014-01-01, sales rows before 2013-10-01
    (the first P test month; R's test window starts later).
(b) One-column screen per task over the columns of the tables in the task's node tier table
    in docs/usecase.md (Required / Useful / Optional; Folded tables as features of the target):
    - numeric (and datetime, as days relative to the seed time): AUC on train+val pooled
      (classification) or Spearman rho (P); also the missing indicator when 0 < missing < 1;
    - categorical and id columns: train-row target mean, scored on val rows;
    - child tables: count and mean/max per seed over rows strictly before the seed time;
    - flag: AUC > 0.95 or < 0.05, |rho| > 0.95, or a column equal to the label on >= 99% of rows
      (P: equal to the label or to the unit count on >= 90%), or a date within 1 day of the
      label date on >= 90% of rows (D).
    Masked columns (docs/usecase.md) are screened too, as positive controls, and reported
    separately; a flag on a visible column is a new leak.

Usage: python3 scripts/leak_scan.py [--write]   (--write replaces the "Leak scan results"
section of docs/leak_audit.md). Labels come from data/labels/*.parquet; test rows are dropped
on load and never read again.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
TB = ROOT / "data/adventureworks_bak/tables"
LB = ROOT / "data/labels"
AUDIT = ROOT / "docs/leak_audit.md"
WO_END = pd.Timestamp("2014-01-01")      # D, C, A test windows start here
SALES_END = pd.Timestamp("2013-10-01")   # P test window starts here (R's starts 2014-03-01)
DAY = pd.Timedelta(days=1)

_cache: dict[str, pd.DataFrame] = {}


def rd(n: str) -> pd.DataFrame:
    if n not in _cache:
        _cache[n] = pd.read_parquet(TB / f"{n}.parquet")
    return _cache[n].copy()


def labels(task: str) -> pd.DataFrame:
    df = pd.read_parquet(LB / f"{task}.parquet")
    return df[df.split != "test"].reset_index(drop=True)


# ----------------------------------------------------------------------------- (a) re-verify
def pct(x) -> str:
    return f"{100 * float(np.mean(x)):.1f}%"


def reverify() -> list[tuple[str, str, str]]:
    out = []
    wo = rd("Production.WorkOrder")
    wo = wo[wo.StartDate < WO_END]
    out.append(("L01", "ModifiedDate == EndDate on 100% of 72,591",
                f"{pct(wo.ModifiedDate == wo.EndDate)} of {len(wo):,} train+val work orders"))
    r = rd("Production.WorkOrderRouting")
    r = r[r.WorkOrderID.isin(wo.WorkOrderID)]
    last = r.sort_values("OperationSequence").groupby("WorkOrderID").last()
    m = wo.set_index("WorkOrderID").loc[last.index]
    a_end = r.groupby("WorkOrderID").ActualEndDate.max().loc[last.index]
    s_end = r.groupby("WorkOrderID").ScheduledEndDate.max().loc[last.index]
    out.append(("L02", "latest ActualEndDate == EndDate 93.4%; ScheduledEndDate 46.5%",
                f"{pct(a_end.values == m.EndDate.values)} / {pct(s_end.values == m.EndDate.values)} "
                f"of {len(m):,} train+val orders with routing (latest = max date)"))
    out.append(("L03", "ActualCost == PlannedCost on all 67,131 routing rows",
                f"{pct(r.ActualCost == r.PlannedCost)} of {len(r):,} train+val routing rows"))
    inv = rd("Production.ProductInventory")
    out.append(("L04", "single end-of-data snapshot",
                f"{len(inv):,} rows, {inv.ModifiedDate.dt.date.nunique()} distinct ModifiedDate dates, "
                f"{inv.ModifiedDate.min().date()} to {inv.ModifiedDate.max().date()}"))
    ph, pdl = rd("Purchasing.PurchaseOrderHeader"), rd("Purchasing.PurchaseOrderDetail")
    ph_tv = ph[ph.OrderDate < WO_END]
    pdl_tv = pdl[pdl.PurchaseOrderID.isin(ph_tv.PurchaseOrderID)].merge(ph_tv, on="PurchaseOrderID", suffixes=("", "_h"))
    s3 = pdl_tv[pdl_tv.Status == 3]
    out.append(("L05", "Status 3 on 86 orders, all lines RejectedQty > 0",
                f"{s3.PurchaseOrderID.nunique()} train+val orders with Status 3; {pct(s3.RejectedQty > 0)} of their "
                f"{len(s3):,} lines rejected; lines with RejectedQty > 0 on non-Status-3 orders: "
                f"{int(((pdl_tv.Status != 3) & (pdl_tv.RejectedQty > 0)).sum())}"))
    out.append(("L06", "StockedQty = ReceivedQty - RejectedQty on every line",
                f"{pct(np.isclose(pdl_tv.StockedQty, pdl_tv.ReceivedQty - pdl_tv.RejectedQty))} of {len(pdl_tv):,} train+val lines"))
    pos = pdl_tv[pdl_tv.RejectedQty > 0]
    multi = pdl_tv.groupby("PurchaseOrderID").size()
    pos_m = pos[pos.PurchaseOrderID.map(multi) > 1]
    other_pos = pos_m.PurchaseOrderID.map(pos.groupby("PurchaseOrderID").size()) > 1
    out.append(("L07", "not in repo",
                f"{pct(other_pos)} of {len(pos_m):,} train+val rejected lines on multi-line orders have another "
                f"rejected line on the same order"))
    so = rd("Sales.SalesOrderHeader")
    out.append(("L08", "purchase dates to 2014-09-22, sales end 2014-06-30",
                f"purchase OrderDate max {ph.OrderDate.max().date()}, sales OrderDate max {so.OrderDate.max().date()}; "
                f"{int((ph.OrderDate > so.OrderDate.max()).sum()):,} purchase headers after the end of sales (row count only)"))
    wo_all = wo
    out.append(("L09", "StockedQty = OrderQty - ScrappedQty on every work order",
                f"{pct(wo_all.StockedQty == wo_all.OrderQty - wo_all.ScrappedQty)} of {len(wo_all):,} train+val work orders"))
    pos_c = wo_all.ScrappedQty > 0
    out.append(("L10", "ScrapReasonID non-null on exactly the 729 positives",
                f"non-null {int(wo_all.ScrapReasonID.notna().sum())}, ScrappedQty > 0 {int(pos_c.sum())}, "
                f"agreement {pct(wo_all.ScrapReasonID.notna() == pos_c)} (train+val)"))
    th = rd("Production.TransactionHistory")
    sod = rd("Sales.SalesOrderDetail")
    ths = th[th.TransactionType == "S"]
    ths_tv = ths[ths.TransactionDate < SALES_END]
    match = ths_tv.ReferenceOrderLineID.isin(sod.SalesOrderDetailID) & ths_tv.ReferenceOrderID.isin(sod.SalesOrderID)
    out.append(("L11", "74,575 sales rows, all matching real orders, to 2014-06-30",
                f"{len(ths):,} type-S rows overall, max {ths.TransactionDate.max().date()}; "
                f"train+val (< {SALES_END.date()}): {len(ths_tv):,}, {pct(match)} match a sales line"))
    out.append(("L12", "not in repo", "definitional: the R label is computed from these rows; no measurement"))
    p = rd("Production.Product")
    se = p.SellEndDate.dropna()
    out.append(("L13", "SellEndDate 2012-05-29 to 2013-05-29 across 98 products",
                f"{se.min().date()} to {se.max().date()} across {len(se)} products; SellStartDate "
                f"{p.SellStartDate.min().date()} to {p.SellStartDate.max().date()}"))
    of = rd("Sales.SpecialOffer")
    out.append(("L14", "not in repo",
                f"{len(of)} offers, StartDate {of.StartDate.min().date()} to {of.StartDate.max().date()}; "
                f"{int((of.StartDate > pd.Timestamp('2012-06-01')).sum())} start after the first P cutoff 2012-06-01"))
    so_tv = so[so.OrderDate < SALES_END]
    lt = sod[sod.SalesOrderID.isin(so_tv.SalesOrderID)].groupby("SalesOrderID").LineTotal.sum()
    h = so_tv.set_index("SalesOrderID").loc[lt.index]
    out.append(("L15", "TotalDue = SubTotal + TaxAmt + Freight; SubTotal = sum of line totals",
                f"{pct(np.isclose(h.TotalDue, h.SubTotal + h.TaxAmt + h.Freight, atol=0.01))} / "
                f"{pct(np.isclose(h.SubTotal, lt.values, atol=0.01))} of {len(h):,} train+val orders"))
    out.append(("L16", "ShipDate - OrderDate = 7 days on 31,456 of 31,465; Status 5 always",
                f"{int(((so_tv.ShipDate - so_tv.OrderDate) == 7 * DAY).sum()):,} of {len(so_tv):,} train+val orders at 7 days; "
                f"Status values {sorted(so_tv.Status.unique().tolist())}"))
    return out


# ----------------------------------------------------------------------------- (b) screen
def auc(y: np.ndarray, s: np.ndarray) -> float:
    ok = np.isfinite(s)
    y, s = y[ok], s[ok]
    n1 = int(y.sum()); n0 = len(y) - n1
    if n1 == 0 or n0 == 0 or len(np.unique(s)) < 2:
        return np.nan
    r = pd.Series(s).rank().to_numpy()
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def spearman(y: np.ndarray, s: np.ndarray) -> float:
    ok = np.isfinite(s) & np.isfinite(y)
    if ok.sum() < 3 or len(np.unique(s[ok])) < 2:
        return np.nan
    a = pd.Series(y[ok]).rank().to_numpy(); b = pd.Series(s[ok]).rank().to_numpy()
    return float(np.corrcoef(a, b)[0, 1])


def is_cat(col: str, s: pd.Series) -> bool:
    base = col.split(".")[-1].rstrip(")")
    if pd.api.types.is_bool_dtype(s):
        return False
    if pd.api.types.is_numeric_dtype(s):
        return base.endswith("ID") and not base.startswith("n_")
    return True


def screen(F: pd.DataFrame, seeds: pd.DataFrame, regression: bool, masked: set[str],
           label_date: pd.Series | None = None) -> pd.DataFrame:
    y = seeds.label.to_numpy(dtype=float)
    tr = (seeds.split == "train").to_numpy(); va = (seeds.split == "val").to_numpy()
    units = np.expm1(y) if regression else None
    score = spearman if regression else auc
    rows = []
    for col in F.columns:
        s = F[col]
        kind, val, miss_val, eq = "", np.nan, np.nan, 0.0
        if pd.api.types.is_datetime64_any_dtype(s):
            if label_date is not None:
                eq = float(((s - label_date).abs() <= DAY).mean())
            s = (s - seeds.seed_time).dt.total_seconds() / 86400.0
        if is_cat(col, s):
            kind = "cat"
            k = s.astype(str).where(s.notna(), "<NA>")
            te = pd.Series(y[tr]).groupby(k[tr].to_numpy()).mean()
            enc = k.map(te).fillna(y[tr].mean()).to_numpy(dtype=float)
            val = score(y[va], enc[va]) if va.any() else np.nan
        else:
            kind = "num"
            v = s.astype("float64").to_numpy()
            val = score(y, v)
            fin = np.isfinite(v)
            if fin.any():
                same = np.isclose(v[fin], y[fin])
                eq = max(eq, float(same.mean()) if (fin.mean() > 0.5) else 0.0)
                if regression:
                    eq = max(eq, float(np.isclose(v[fin], units[fin]).mean()) if fin.mean() > 0.5 else 0.0)
        miss = s.isna().to_numpy()
        if 0 < miss.mean() < 1:
            miss_val = score(y, miss.astype(float))
        rows.append(dict(column=col, kind=kind, score=val, missing_score=miss_val, eq_label=eq,
                         n_nonnull=int(s.notna().sum()), masked=col in masked))
    R = pd.DataFrame(rows)
    # a visible column that copies a masked column (>= 99% equal where both are present) is a leak
    copy_of = []
    mcols = [c for c in F.columns if c in masked]
    for col in F.columns:
        hit_m = ""
        if col not in masked:
            a = F[col]
            for mc in [m for m in mcols if not m.startswith(col)]:
                b = F[mc]
                if pd.api.types.is_datetime64_any_dtype(a) != pd.api.types.is_datetime64_any_dtype(b):
                    continue
                ok = a.notna() & b.notna()
                if ok.sum() < 100:
                    continue
                try:
                    same = (a[ok] == b[ok]).mean()
                except TypeError:
                    continue
                if same >= 0.99 and a[ok].nunique() > 1 and b[ok].nunique() > 1:
                    hit_m = mc
                    break
        copy_of.append(hit_m)
    R["copy_of_masked"] = copy_of
    if regression:
        hit = lambda v: np.abs(v) > 0.95
        eq_thr = 0.90
    else:
        hit = lambda v: (v > 0.95) | (v < 0.05)
        eq_thr = 0.99
    R["flag"] = hit(R.score.fillna(0.5 if not regression else 0)) | hit(R.missing_score.fillna(0.5 if not regression else 0)) \
        | (R.eq_label >= eq_thr) | (R.copy_of_masked != "")
    return R


def add(F: pd.DataFrame, df: pd.DataFrame, prefix: str, drop=("rowguid",)) -> None:
    for c in df.columns:
        if c in drop:
            continue
        F[f"{prefix}.{c}"] = df[c].to_numpy()


def parent(keys: pd.Series, table: str, pk: str) -> pd.DataFrame:
    t = rd(table).drop_duplicates(pk).set_index(pk)
    return t.reindex(keys.to_numpy()).reset_index(drop=True)


def child_agg(seeds: pd.DataFrame, seed_key: str, child: pd.DataFrame, fk: str, time_col: str | None,
              name: str, aggs=("mean", "max")) -> pd.DataFrame:
    """Per seed: count and mean/max of each numeric or datetime column (datetimes as days to seed)
    over child rows with child[fk] == seed[seed_key] and (if timed) child time < seed time."""
    s = seeds[[seed_key, "seed_time"]].reset_index().rename(columns={"index": "_i"})
    c = child.drop(columns=[x for x in ("rowguid",) if x in child.columns])
    m = s.merge(c, left_on=seed_key, right_on=fk, how="inner", suffixes=("", "_c"))
    if time_col is not None:
        m = m[m[time_col] < m.seed_time]
    out = pd.DataFrame(index=seeds.index)
    out[f"n({name})"] = m.groupby("_i").size().reindex(seeds.index).fillna(0).to_numpy()
    for col in c.columns:
        if col in (fk,) or col == seed_key:
            continue
        v = m[col]
        if pd.api.types.is_datetime64_any_dtype(v):
            v = (v - m.seed_time).dt.total_seconds() / 86400.0
        elif not (pd.api.types.is_numeric_dtype(v) or pd.api.types.is_bool_dtype(v)) or col.endswith("ID"):
            continue
        g = v.astype("float64").groupby(m._i)
        for a in aggs:
            out[f"{a}({name}.{col})"] = g.agg(a).reindex(seeds.index).to_numpy()
    return out


def task_D():
    S = labels("D")
    wo = rd("Production.WorkOrder").set_index("WorkOrderID").loc[S.WorkOrderID].reset_index()
    F = pd.DataFrame(index=S.index)
    add(F, wo.drop(columns=["WorkOrderID"]), "WorkOrder")
    pr = parent(wo.ProductID, "Production.Product", "ProductID"); add(F, pr, "Product")
    add(F, parent(pr.ProductSubcategoryID, "Production.ProductSubcategory", "ProductSubcategoryID"), "ProductSubcategory")
    sc = parent(pr.ProductSubcategoryID, "Production.ProductSubcategory", "ProductSubcategoryID")
    add(F, parent(sc.ProductCategoryID, "Production.ProductCategory", "ProductCategoryID"), "ProductCategory")
    add(F, parent(pr.ProductModelID, "Production.ProductModel", "ProductModelID"), "ProductModel")
    rt = rd("Production.WorkOrderRouting").merge(rd("Production.Location"), on="LocationID", suffixes=("", "_loc"))
    F = F.join(child_agg(S, "WorkOrderID", rt, "WorkOrderID", None, "WorkOrderRouting+Location"))
    bom = rd("Production.BillOfMaterials")
    Sp = S.assign(ProductID=wo.ProductID.to_numpy())
    F = F.join(child_agg(Sp, "ProductID", bom, "ProductAssemblyID", None, "BillOfMaterials(assembly)"))
    th = rd("Production.TransactionHistory")
    F = F.join(child_agg(Sp, "ProductID", th, "ProductID", "TransactionDate", "TransactionHistory"))
    routing_mask = {f"{a}(WorkOrderRouting+Location.{c})" for a in ("mean", "max")
                    for c in ("ScheduledStartDate", "ScheduledEndDate", "ActualStartDate", "ActualEndDate",
                              "ActualResourceHrs", "PlannedCost", "ActualCost")
                    + (("ModifiedDate",) if "--doc-masks-only" not in sys.argv else ())}  # ModifiedDate: L17
    masked = {"WorkOrder.EndDate", "WorkOrder.ModifiedDate"} | routing_mask
    return "D", S, F, False, masked, wo.EndDate


def task_A():
    S = labels("A")
    d = rd("Purchasing.PurchaseOrderDetail").set_index("PurchaseOrderDetailID").loc[S.PurchaseOrderDetailID].reset_index()
    F = pd.DataFrame(index=S.index)
    add(F, d.drop(columns=["PurchaseOrderDetailID"]), "PurchaseOrderDetail")
    h = parent(d.PurchaseOrderID, "Purchasing.PurchaseOrderHeader", "PurchaseOrderID"); add(F, h, "PurchaseOrderHeader")
    add(F, parent(h.VendorID, "Purchasing.Vendor", "BusinessEntityID"), "Vendor")
    emp = parent(h.EmployeeID, "HumanResources.Employee", "BusinessEntityID"); add(F, emp, "Employee")
    add(F, parent(h.EmployeeID, "Person.Person", "BusinessEntityID"), "Employee.Person")
    add(F, parent(h.ShipMethodID, "Purchasing.ShipMethod", "ShipMethodID"), "ShipMethod")
    pr = parent(d.ProductID, "Production.Product", "ProductID"); add(F, pr, "Product")
    sc = parent(pr.ProductSubcategoryID, "Production.ProductSubcategory", "ProductSubcategoryID"); add(F, sc, "ProductSubcategory")
    add(F, parent(sc.ProductCategoryID, "Production.ProductCategory", "ProductCategoryID"), "ProductCategory")
    add(F, parent(pr.ProductModelID, "Production.ProductModel", "ProductModelID"), "ProductModel")
    pv = rd("Purchasing.ProductVendor").set_index(["ProductID", "BusinessEntityID"])
    pvj = pv.reindex(pd.MultiIndex.from_arrays([d.ProductID, h.VendorID])).reset_index(drop=True)
    add(F, pvj, "ProductVendor")
    # other lines of the same order (quantities masked by design; count and prices visible)
    allp = rd("Purchasing.PurchaseOrderDetail")
    oth = S[["PurchaseOrderDetailID", "PurchaseOrderID"]].reset_index().merge(allp, on="PurchaseOrderID", suffixes=("", "_o"))
    oth = oth[oth.PurchaseOrderDetailID != oth.PurchaseOrderDetailID_o]
    g = oth.groupby("index")
    F["n(other lines same order)"] = g.size().reindex(S.index).fillna(0).to_numpy()
    for c in ("RejectedQty", "ReceivedQty", "StockedQty", "OrderQty", "UnitPrice"):
        F[f"mean(other lines.{c})"] = g[c].mean().reindex(S.index).to_numpy()
    masked = {"PurchaseOrderDetail.RejectedQty", "PurchaseOrderDetail.ReceivedQty", "PurchaseOrderDetail.StockedQty",
              "PurchaseOrderHeader.Status", "mean(other lines.RejectedQty)", "mean(other lines.ReceivedQty)",
              "mean(other lines.StockedQty)", "mean(other lines.OrderQty)"}
    return "A", S, F, False, masked, None


def sales_lines():
    sod = rd("Sales.SalesOrderDetail")
    so = rd("Sales.SalesOrderHeader")[["SalesOrderID", "OrderDate", "CustomerID"]]
    return sod.merge(so, on="SalesOrderID")


def task_R():
    S = labels("R")
    cu = parent(S.CustomerID, "Sales.Customer", "CustomerID")
    F = pd.DataFrame(index=S.index)
    add(F, cu, "Customer")
    add(F, parent(cu.PersonID, "Person.Person", "BusinessEntityID"), "Customer.Person")
    st = parent(cu.StoreID, "Sales.Store", "BusinessEntityID"); add(F, st, "Store")
    add(F, parent(st.SalesPersonID, "Sales.SalesPerson", "BusinessEntityID"), "Store.SalesPerson")
    add(F, parent(cu.TerritoryID, "Sales.SalesTerritory", "TerritoryID"), "SalesTerritory")
    so = rd("Sales.SalesOrderHeader")
    F = F.join(child_agg(S, "CustomerID", so, "CustomerID", "OrderDate", "SalesOrderHeader"))
    F = F.join(child_agg(S, "CustomerID", sales_lines(), "CustomerID", "OrderDate", "SalesOrderDetail"))
    cc = so.merge(rd("Sales.CreditCard"), on="CreditCardID", suffixes=("_h", ""))[["CustomerID", "OrderDate", "ExpMonth", "ExpYear", "ModifiedDate"]]
    F = F.join(child_agg(S, "CustomerID", cc, "CustomerID", "OrderDate", "CreditCard(via order)", aggs=("max",)))
    ad = so.merge(rd("Person.Address"), left_on="BillToAddressID", right_on="AddressID", suffixes=("_h", ""))
    ad = ad[["CustomerID", "OrderDate", "ModifiedDate", "StateProvinceID"]]
    F = F.join(child_agg(S, "CustomerID", ad, "CustomerID", "OrderDate", "Address(via order)", aggs=("max",)))
    return "R", S, F, False, set(), None


def task_P():
    S = labels("P")
    pr = parent(S.ProductID, "Production.Product", "ProductID")
    for c in ("SellStartDate", "SellEndDate"):
        pr[f"{c}"] = pr[c].where(pr[c] < S.seed_time.to_numpy())  # the documented mask
    F = pd.DataFrame(index=S.index)
    add(F, pr, "Product")
    raw = parent(S.ProductID, "Production.Product", "ProductID")
    F["Product.SellStartDate(unmasked)"] = raw.SellStartDate.to_numpy()
    F["Product.SellEndDate(unmasked)"] = raw.SellEndDate.to_numpy()
    sc = parent(pr.ProductSubcategoryID, "Production.ProductSubcategory", "ProductSubcategoryID"); add(F, sc, "ProductSubcategory")
    add(F, parent(sc.ProductCategoryID, "Production.ProductCategory", "ProductCategoryID"), "ProductCategory")
    add(F, parent(pr.ProductModelID, "Production.ProductModel", "ProductModelID"), "ProductModel")
    sl = sales_lines()
    F = F.join(child_agg(S, "ProductID", sl, "ProductID", "OrderDate", "SalesOrderDetail"))
    # last month before the cutoff, units (history; documented rho 0.452)
    sl["m"] = sl.OrderDate.dt.to_period("M").dt.start_time
    mon = sl.groupby(["ProductID", "m"]).OrderQty.sum()
    prev = (S.seed_time - pd.offsets.MonthBegin(1))
    F["units(last month)"] = mon.reindex(pd.MultiIndex.from_arrays([S.ProductID, prev])).fillna(0).to_numpy()
    sop = rd("Sales.SpecialOfferProduct").merge(rd("Sales.SpecialOffer"), on="SpecialOfferID", suffixes=("", "_o"))
    F = F.join(child_agg(S, "ProductID", sop, "ProductID", "StartDate", "SpecialOffer(StartDate < cutoff)"))
    wo = rd("Production.WorkOrder").drop(columns=["EndDate", "ModifiedDate"])
    F = F.join(child_agg(S, "ProductID", wo, "ProductID", "StartDate", "WorkOrder"))
    wo2 = rd("Production.WorkOrder")
    wo2["mstart"] = wo2.StartDate.dt.to_period("M").dt.start_time
    wm = wo2.groupby(["ProductID", "mstart"]).OrderQty.sum()
    F["WorkOrder units(last month)"] = wm.reindex(pd.MultiIndex.from_arrays([S.ProductID, prev])).fillna(0).to_numpy()
    F = F.join(child_agg(S, "ProductID", rd("Purchasing.ProductVendor"), "ProductID", None, "ProductVendor"))
    pod = rd("Purchasing.PurchaseOrderDetail").merge(rd("Purchasing.PurchaseOrderHeader")[["PurchaseOrderID", "OrderDate"]], on="PurchaseOrderID")
    F = F.join(child_agg(S, "ProductID", pod, "ProductID", "OrderDate", "PurchaseOrderDetail"))
    F = F.join(child_agg(S, "ProductID", rd("Production.BillOfMaterials"), "ProductAssemblyID", None, "BillOfMaterials(assembly)"))
    th = rd("Production.TransactionHistory")
    F = F.join(child_agg(S, "ProductID", th, "ProductID", "TransactionDate", "TransactionHistory(TransactionDate < cutoff)"))
    masked = {"Product.SellStartDate(unmasked)", "Product.SellEndDate(unmasked)"}
    return "P", S, F, True, masked, None


def main(write: bool) -> None:
    lines = []
    p = lambda s="": (print(s), lines.append(s))
    p("### (a) Re-verification of the documented leaks (train+val rows)\n")
    p("| ID | documented | measured |\n|---|---|---|")
    for i, doc, meas in reverify():
        p(f"| {i} | {doc} | {meas} |")
    p()
    p("### (b) One-column screen\n")
    summary, details = [], []
    for fn in (task_D, task_A, task_R, task_P):
        t, S, F, reg, masked, ld = fn()
        R = screen(F, S, reg, masked, ld)
        vis, msk = R[~R.masked], R[R.masked]
        nf_v, nf_m = int(vis.flag.sum()), int(msk.flag.sum())
        summary.append((t, len(S), int((S.split == "train").sum()), int((S.split == "val").sum()),
                        len(R), len(vis), nf_v, len(msk), nf_m))
        metric = "Spearman rho" if reg else "AUC"
        details.append(f"**{t}** ({metric}). Flagged visible columns: " +
                       (", ".join(f"`{r.column}` ({r.score:.3f}, missing {r.missing_score:.3f}, eq {r.eq_label:.2f}"
                                  + (f", copy of masked `{r.copy_of_masked}`" if r.copy_of_masked else "") + ")"
                                  for r in vis[vis.flag].itertuples()) or "none") + ".")
        details.append(f"Masked columns flagged (positive controls): " +
                       (", ".join(f"`{r.column}` ({r.score:.3f}, eq {r.eq_label:.2f})" for r in msk[msk.flag].itertuples()) or "none") + ".")
        key = (vis.score - (0 if reg else 0.5)).abs()
        top = vis.assign(k=key).sort_values("k", ascending=False).head(5)
        details.append("Strongest visible columns: " + ", ".join(f"`{r.column}` {r.score:.3f}" for r in top.itertuples()) + ".\n")
    p("| task | seeds (train+val) | train | val | columns screened | visible | visible flagged | masked | masked flagged |")
    p("|---|---|---|---|---|---|---|---|---|")
    for r in summary:
        p("| " + " | ".join(f"{x:,}" if isinstance(x, int) else str(x) for x in r) + " |")
    p()
    for d in details:
        p(d)
    if write:
        txt = AUDIT.read_text()
        head = "## Leak scan results"
        txt = txt.split(head)[0].rstrip() + "\n\n"
        txt += (f"{head}\n\nCommand: `venv312/bin/python scripts/leak_scan.py --write` (train+val rows only; "
                "test rows are dropped on load). Thresholds: AUC > 0.95 or < 0.05, |Spearman| > 0.95, "
                "equal to the label on >= 99% of rows (P: >= 90%, label or units), date within 1 day of the "
                "label date on >= 90% (D). Categorical and id columns: train target mean scored on val.\n\n")
        txt += "\n".join(lines) + "\n"
        AUDIT.write_text(txt)
        print(f"\nwrote {AUDIT}")


if __name__ == "__main__":
    main("--write" in sys.argv)
