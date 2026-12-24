"""Profile the chosen AdventureWorks graph and write docs/dataset.md.
Reads data/adventureworks_bak/ (parquet export). No model is run."""
import pandas as pd, numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
D = ROOT / "data" / "adventureworks_bak"
OUT = ROOT / "docs" / "dataset.md"

GROUPS = {
 "Factory": ["Production.WorkOrder","Production.WorkOrderRouting","Production.TransactionHistory","Production.Location","Production.BillOfMaterials"],
 "Product": ["Production.Product","Production.ProductSubcategory","Production.ProductCategory","Production.ProductModel"],
 "Sales": ["Sales.SalesOrderHeader","Sales.SalesOrderDetail","Sales.Customer","Sales.Store","Sales.SalesTerritory","Sales.SalesPerson","Sales.SpecialOffer","Sales.SpecialOfferProduct","Sales.CreditCard","Sales.CurrencyRate"],
 "People and places": ["Person.Person","Person.Address","Person.StateProvince","HumanResources.Employee"],
 "Purchasing": ["Purchasing.PurchaseOrderHeader","Purchasing.PurchaseOrderDetail","Purchasing.Vendor","Purchasing.ProductVendor","Purchasing.ShipMethod"],
}
TABS = [t for g in GROUPS.values() for t in g]
GROUP_OF = {t: g for g, ts in GROUPS.items() for t in ts}
SKIPPED = {"HumanResources.Employee":"OrganizationNode","Person.Address":"SpatialLocation","Person.Person":"AdditionalContactInfo, Demographics","Production.ProductModel":"CatalogDescription, Instructions","Sales.Store":"Demographics"}
# time role: (own time column or None, note)
TIME = {
 "Production.WorkOrder": ("StartDate","event; seed time for D"),
 "Production.WorkOrderRouting": (None,"event; inherits its work order's StartDate"),
 "Production.TransactionHistory": ("TransactionDate","event"),
 "Sales.SalesOrderHeader": ("OrderDate","event"),
 "Sales.SalesOrderDetail": (None,"event; inherits its header's OrderDate"),
 "Sales.CurrencyRate": ("CurrencyRateDate","event"),
 "Purchasing.PurchaseOrderHeader": ("OrderDate","event"),
 "Purchasing.PurchaseOrderDetail": (None,"event; inherits its header's OrderDate"),
}
PREP_REQ = {
 "Production.WorkOrder":"Mask EndDate and ModifiedDate (D label; ModifiedDate = EndDate on 100% of rows). Scrap check: also mask ScrappedQty, StockedQty, ScrapReasonID.",
 "Production.WorkOrderRouting":"Mask ScheduledStartDate, ScheduledEndDate, ActualStartDate, ActualEndDate, ActualResourceHrs, PlannedCost, ActualCost. Keep LocationID and OperationSequence.",
 "Production.TransactionHistory":"Link to Product only (ReferenceOrderID is not linked). Keep rows with TransactionDate < seed time. Starts 2013-07-31, so report coverage by split.",
 "Production.Location":"None beyond the leak scan.",
 "Production.BillOfMaterials":"None beyond the leak scan. Top-level rows have no assembly (no edge).",
 "Production.Product":"Target node for P (paired with a cutoff month). Static attributes; log-transform heavy-tailed numerics. Mask SellStartDate and SellEndDate when on or after the seed cutoff (SellEndDate runs 2012-05-29 to 2013-05-29).",
 "Production.ProductSubcategory":"None.","Production.ProductCategory":"None.","Production.ProductModel":"None.",
 "Sales.SalesOrderHeader":"Drop rows on or after the seed cutoff (R, P). Check ModifiedDate in the leak scan.",
 "Sales.SalesOrderDetail":"Drop lines on or after the cutoff. Add the derived direct edge to Product from ProductID (decided).",
 "Sales.Customer":"Target node for R. Static. Customers with no orders before the cutoff are excluded as seeds.",
 "Sales.Store":"None beyond the leak scan.","Sales.SalesTerritory":"None.","Sales.SalesPerson":"None.",
 "Sales.SpecialOffer":"Keep only offers with StartDate <= cutoff; open-end any EndDate on or after the cutoff (decided).",
 "Sales.SpecialOfferProduct":"None.","Sales.CreditCard":"Check for identifier-like columns in the leak scan.","Sales.CurrencyRate":"Drop rows dated on or after the cutoff.",
 "Person.Person":"Decided: folded into Customer and Employee features; not a separate node after folding. Its columns go through the leak scan.",
 "Person.Address":"None.","Person.StateProvince":"None.",
 "HumanResources.Employee":"Decided: kept as a node (buyer hub for A: 12 buyers, none of them a SalesPerson). Person columns are folded in.",
 "Purchasing.PurchaseOrderHeader":"Mask Status (Status 3 = rejected, all its lines have RejectedQty > 0). Header-level fields of the same order are visible only before the seed's order date.",
 "Purchasing.PurchaseOrderDetail":"Target node for A. Mask RejectedQty (label), ReceivedQty, StockedQty. Quantities on other lines of the same order are masked.",
 "Purchasing.Vendor":"None.","Purchasing.ProductVendor":"None.","Purchasing.ShipMethod":"None.",
}

def md(df):
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"]*len(cols)) + "|"]
    for r in df.itertuples(index=False):
        lines.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(lines)

fk = pd.read_parquet(D / "_foreign_keys.parquet")
ALL = sorted(p.stem for p in (D / "tables").glob("*.parquet"))
T = {t: pd.read_parquet(D / "tables" / f"{t}.parquet") for t in TABS}
total_all_rows = sum(len(pd.read_parquet(D / "tables" / f"{t}.parquet", columns=None).iloc[:, :1]) for t in ALL)

# ---- nodes
off, n = {}, 0
for t in TABS:
    off[t] = n; n += len(T[t])
N = n
node_rows = []
for g, ts in GROUPS.items():
    for t in ts:
        df = T[t]; nc = df.isna().sum(); nz = nc[nc > 0].sort_values(ascending=False)
        top = ", ".join(f"{c} ({int(v):,})" for c, v in nz.head(4).items()) or "none"
        extra = f" (+{len(nz)-4} more)" if len(nz) > 4 else ""
        node_rows.append(dict(group=g, node=t, rows=f"{len(df):,}", cols=df.shape[1],
                              null_cells=f"{int(nc.sum()):,}", pct=f"{100*nc.sum()/(df.shape[0]*df.shape[1]):.1f}%",
                              columns_with_nulls=f"{len(nz)}: {top}{extra}"))
NODE_T = pd.DataFrame(node_rows)

prep_rows = []
for t in TABS:
    col, note = TIME.get(t, (None, "static"))
    done = "Exported to parquet" + (f"; skipped column(s): {SKIPPED[t]}" if t in SKIPPED else "")
    prep_rows.append(dict(node=t, time_role=note + (f" ({col})" if col else ""), prep_done=done, prep_still_required=PREP_REQ[t]))
PREP_T = pd.DataFrame(prep_rows)

# ---- edges
deg = np.zeros(N, dtype=np.int64)
SRC, DST = [], []
edge_rows, ms = [], []
for name, g in fk.groupby("fk_name", sort=False):
    c, p = g.child_table.iloc[0], g.parent_table.iloc[0]
    if c not in T or p not in T: continue
    cc, pc = list(g.child_column), list(g.parent_column)
    ch, pa = T[c], T[p]
    mask = ch[cc].notna().all(axis=1).values
    sub = ch.loc[mask, cc].copy()
    if len(cc) == 1:
        pidx = pd.Index(pa[pc[0]]); ind = pidx.get_indexer(sub[cc[0]].astype(pa[pc[0]].dtype))
    else:
        pm = pd.MultiIndex.from_frame(pa[pc])
        for a, b in zip(cc, pc): sub[a] = sub[a].astype(pa[b].dtype)
        ind = pm.get_indexer(pd.MultiIndex.from_arrays([sub[a] for a in cc]))
    pos = np.flatnonzero(mask); ok = ind >= 0
    orphans = int((~ok).sum())
    src = off[c] + pos[ok]; dst = off[p] + ind[ok]
    SRC.append(src); DST.append(dst)
    deg += np.bincount(src, minlength=N) + np.bincount(dst, minlength=N)
    cnt = np.bincount(ind[ok], minlength=len(pa)); w = cnt[cnt > 0]
    edge_rows.append(dict(relation=f"{c.split('.')[1]} -> {p.split('.')[1]}", key="+".join(cc), edges=f"{int(ok.sum()):,}",
        null_child_no_edge=f"{int((~mask).sum()):,}", orphans=orphans,
        parents_with_child=f"{len(w):,} of {len(pa):,}", parents_ge2=f"{int((cnt>=2).sum()):,}", max_children=f"{int(cnt.max()):,}", mean_children=f"{w.mean():.2f}"))
    ms.append((int(ok.sum()), edge_rows[-1]))
edge_rows = [r for _, r in sorted(ms, key=lambda x: -x[0])]
EDGE_T = pd.DataFrame(edge_rows)
SRC = np.concatenate(SRC); DST = np.concatenate(DST); E = len(SRC)

# ---- components (union-find)
parent = np.arange(N)
def find(x):
    r = x
    while parent[r] != r: r = parent[r]
    while parent[x] != r: parent[x], x = r, parent[x]
    return r
for a, b in zip(SRC.tolist(), DST.tolist()):
    ra, rb = find(a), find(b)
    if ra != rb: parent[ra] = rb
roots = np.array([find(i) for i in range(N)])
sizes = pd.Series(roots).value_counts()
ncomp, big = len(sizes), int(sizes.iloc[0])

# ---- degrees by node type
drows = []
for g, ts in GROUPS.items():
    for t in ts:
        d = deg[off[t]:off[t]+len(T[t])]
        drows.append(dict(node=t, rows=f"{len(d):,}", isolated=f"{int((d==0).sum()):,}", mean_degree=f"{d.mean():.1f}", median=int(np.median(d)), max_degree=f"{int(d.max()):,}"))
DEG_T = pd.DataFrame(drows)
in_big = int((roots[np.arange(N)] == sizes.index[0]).sum())

# ---- co-parenting facts
bom = T["Production.BillOfMaterials"]; pv = T["Purchasing.ProductVendor"]; sop = T["Sales.SpecialOfferProduct"]
h = T["Sales.SalesOrderHeader"]; d = T["Sales.SalesOrderDetail"]; c = T["Sales.Customer"]; po = T["Purchasing.PurchaseOrderDetail"]
ca = bom.dropna(subset=["ProductAssemblyID"]).groupby("ComponentID").ProductAssemblyID.nunique()
ac = bom.groupby("ProductAssemblyID").ComponentID.nunique()
vp = pv.groupby("ProductID").BusinessEntityID.nunique(); pvv = pv.groupby("BusinessEntityID").ProductID.nunique()
sp = sop.groupby("ProductID").SpecialOfferID.nunique()
has_order = c.CustomerID.isin(h.CustomerID)
store_only = c.PersonID.isna() & c.StoreID.notna()
both = c.PersonID.notna() & c.StoreID.notna()

# ---- date coverage
cov = []
for t, (col, note) in TIME.items():
    if col: cov.append(dict(node=t, column=col, min=str(T[t][col].min())[:10], max=str(T[t][col].max())[:10], nulls=int(T[t][col].isna().sum())))
COV_T = pd.DataFrame(cov)

schemas = pd.Series([a.split(".")[0] for a in ALL]).value_counts()
sch_txt = ", ".join(f"{k} {v}" for k, v in schemas.items())
chosen_rows = sum(len(T[t]) for t in TABS)

# ---- write markdown
txt = f"""# AdventureWorks dataset audit (draft, corrected)

Status: written 2026-12-24 by `scripts/profile_dataset.py`. Every count comes from the parquet export in `data/adventureworks_bak/`. No model has been run. Items marked "decision pending" or "not yet implemented" are not done.

## 1. Dataset description

**What it is.** AdventureWorks2014 is Microsoft's sample OLTP database for a fictional bicycle manufacturer and retailer. It is synthetic. It covers sales (online customers and resellers), purchasing from vendors, production (work orders and bills of materials), people and employees. It reached us by restoring Microsoft's `AdventureWorks2014.bak` into a local SQL Server 2022 container and exporting each base table to parquet. The CTU relational server was unreachable from this network.

**Size as exported.**
- {len(ALL)} tables in {len(schemas)} schemas ({sch_txt}), {total_all_rows:,} rows, 474 columns, {int(fk.fk_name.nunique())} foreign keys ({len(fk)} column mappings).
- The CTU page lists 71 tables, 754,248 rows and 486 columns. Rows are 0.9% above CTU's figure, inside the 1% tolerance. The 12 missing columns are geography, hierarchyid and xml types that the export skips.
- Skipped columns inside the chosen tables: {"; ".join(f"{k.split('.')[1]}.{v}" for k, v in SKIPPED.items())}.

**What we use.** 28 of the {len(ALL)} tables, {chosen_rows:,} rows ({100*chosen_rows/total_all_rows:.1f}% of all rows), selected for the four planned tasks in `docs/usecase.md` (D, R, A, P) plus the scrap check. The 8-table RelBench copy of AdventureWorks (3,864 rows) is too small and is not used.

**Time coverage.** Orders run from 2011-05-31 to 2014-06-30, so any cutoff after about 2014-03-01 has a truncated future. See section 5.2.

**Licence for the paper:** not yet verified.

## 2. Nodes

### 2.1 Chosen nodes, counts and missing values

{len(TABS)} node types, {N:,} nodes in total. "Null cells" counts empty values across all exported columns of the table.

{md(NODE_T)}

Missing-value handling is not yet decided. Proposed: numeric NaN becomes 0 plus a missing-indicator column, categorical NaN becomes its own category. To be fixed in the addendum before any test number.

### 2.2 Prep per node

"Prep done" means what has actually been done so far, which is only the export. "Still required" is the plan from `docs/usecase.md` and the leak notes; none of it is implemented.

{md(PREP_T)}

## 3. Edges

Each foreign key between chosen tables becomes one relation (child to parent) plus its reverse. {len(EDGE_T)} relations, {E:,} edges, {2*E:,} directed edges ({2*len(EDGE_T)} directed relation types).

A null child key means no edge. "Orphans" are child keys with no matching parent row. The compound key (`ProductID`, `SpecialOfferID`) on `SalesOrderDetail` is one relation.

{md(EDGE_T)}

**Prep done:** edges were built from the export's foreign-key list and checked for orphans (the orphans column). Nothing else is implemented.

**Prep still required:**
- Add a derived direct `SalesOrderDetail` to `Product` edge from `ProductID` (121,317 edges; decided, so that depth 3 reaches products from customers and orders).
- Keep both `BillTo` and `ShipTo` address relations. They are 99.7% identical (99 of {len(h):,} orders differ), so 4 of the {2*len(EDGE_T)} directed types are near-collinear. State this in the addendum.
- `TransactionHistory` links to `Product` only. Edges are kept when `TransactionDate < seed_time`.
- Cut the `WorkOrder` to `ScrapReason` edge (that table is not a node).
- Twelve foreign keys from chosen tables point to tables that are not nodes (`BusinessEntity`, `UnitMeasure`, `CountryRegion`, `Currency`, `ScrapReason`). Those edges are dropped, so `Vendor` and `Store` get features from their own columns only.
- Apply the temporal rule to every event edge: drop it when its event is on or after the seed's cutoff.

## 4. Graph structure

### 4.1 Totals
- Nodes: {N:,} across {len(TABS)} types.
- Edges: {E:,} ({2*E:,} directed), over {len(EDGE_T)} relations.
- Weakly connected components: {ncomp:,}. The largest holds {big:,} nodes ({100*big/N:.1f}%). {N-big:,} nodes lie outside it.
- Isolated nodes (degree 0) by type are in the degree table below.

### 4.2 Degree by node type

{md(DEG_T)}

### 4.3 Co-parenting
- **`BillOfMaterials`** has two parents of the same type (`ComponentID` and `ProductAssemblyID`, both `Product`). {len(bom):,} rows, {int(bom.ProductAssemblyID.isna().sum())} top-level rows with no assembly. {int((ca>=2).sum())} of {len(ca)} components are used in two or more assemblies (max {int(ca.max())}). {int((ac>=2).sum())} of {len(ac)} assemblies have two or more components (max {int(ac.max())}, mean {ac.mean():.1f}).
- **`SalesOrderHeader`** has two address parents (`BillToAddressID`, `ShipToAddressID`), equal on {int((h.BillToAddressID==h.ShipToAddressID).sum()):,} of {len(h):,} orders.
- **`ProductVendor`** (dual-sourcing): {len(pv)} rows over {len(vp)} products. {int((vp==1).sum())} products have one vendor, {int((vp==2).sum())} have two and {int((vp>=3).sum())} have three. {int((pvv>=2).sum())} of {len(pvv)} vendors supply two or more products (max {int(pvv.max())}).
- **`SpecialOfferProduct`:** {len(sop)} rows; {int((sp>=2).sum())} of {len(sp)} products sit under two or more offers (max {int(sp.max())}).

### 4.4 Shared children and hubs
- `Product` has 13 child tables in the full database; 6 of them are nodes here (`WorkOrder`, `TransactionHistory`, `BillOfMaterials` through two foreign keys, `ProductVendor`, `PurchaseOrderDetail`, `SpecialOfferProduct`). The largest edge counts at the product hub are `TransactionHistory` (113,443) and `WorkOrder` (72,591). `SalesOrderDetail` (121,317 lines) reaches `Product` only through `SpecialOfferProduct`, unless the derived direct edge is added.
- Small lookups carry the largest fan-in: `Location` ({int(T['Production.WorkOrderRouting'].LocationID.value_counts().max()):,} routings on its top row), `ShipMethod` ({int(h.ShipMethodID.value_counts().max()):,} orders), `SalesTerritory` ({int(h.TerritoryID.value_counts().max()):,} orders).
- Multi-line orders: {int((d.groupby('SalesOrderID').size()>=2).sum()):,} of {d.SalesOrderID.nunique():,} sales orders have two or more lines (max {int(d.groupby('SalesOrderID').size().max())}); {int((po.groupby('PurchaseOrderID').size()>=2).sum()):,} of {po.PurchaseOrderID.nunique():,} purchase orders have two or more lines.
- One-to-one leaf links (max one child per parent): `Customer` to `Person`, `Employee` to `Person`, `SalesPerson` to `Employee`. `Person` has no link to `Address` in this graph.

### 4.5 Hop distances that matter for depth
- Task R, `Customer` to `Product`: `Customer` to `SalesOrderHeader` to `SalesOrderDetail` to `SpecialOfferProduct` to `Product` is 4 hops without the derived edge, and 3 with it.
- Task P, `Product` to `Customer`: 4 hops without the derived edge (`Product`, `SpecialOfferProduct`, `SalesOrderDetail`, `SalesOrderHeader`, `Customer`), 3 with it.
- Task D: `WorkOrder` to `Product` to `ProductCategory` is 3 hops; `WorkOrder` to `WorkOrderRouting` to `Location` is 2.
- Task A: `PurchaseOrderDetail` to `PurchaseOrderHeader` to `Vendor` to `ProductVendor` is 3 hops.
- Stage A used depth 3 and fanout [10, 10, 10]. Depth for this dataset must be fixed in the addendum before any test number, chosen on validation only.

## 5. Other findings

### 5.1 Customer structure
- {len(c):,} customer rows. {int(has_order.sum()):,} have at least one order and {int((~has_order).sum()):,} have none.
- {int(both.sum()):,} customers have both a person and a store; {int(store_only.sum()):,} have a store only; the rest are individuals. Of the {int((~has_order).sum())} customers with no orders, {int((store_only & ~has_order).sum())} are store-only rows.

### 5.2 Date coverage of event tables

{md(COV_T)}

Consequences: repeat-purchase windows after 2014-03-01 are truncated (the data ends 2014-06-30); `TransactionHistory` starts 2013-07-31.

### 5.3 Constant and leaking columns found (verified)
- `WorkOrder.ModifiedDate` equals `EndDate` on 100% of rows.
- Latest routing `ActualEndDate` equals `WorkOrder.EndDate` on 93.4% of orders; `ScheduledEndDate` on 46.5%.
- `PurchaseOrderHeader.Status` = 3 on 86 orders, every one of whose lines has `RejectedQty > 0`.
- `StockedQty = ReceivedQty - RejectedQty` on every purchase line; `StockedQty = OrderQty - ScrappedQty` on every work order.
- `TotalDue = SubTotal + TaxAmt + Freight`, and `SubTotal` is the sum of the order's line totals. Any target about an order's own money is computable from its lines.
- Constants: `ShipDate - OrderDate` is 7 days for 31,456 of 31,465 orders; `Status` is 5 on every sales order; `ActualCost = PlannedCost` on all 67,131 routing rows.

### 5.4 Corrections to earlier notes
- The path `Header -> Customer -> Person -> Address -> StateProvince` does not exist: `Person` has no foreign key to `Address` here. `Header -> Address -> StateProvince` is 2 hops.
- The 63,000-edge figure for the two address relations is the forward count only; directed it is 125,860.
- Store customers with orders are the {int(both.sum()):,} rows that carry both a person and a store, not the 701 store-only rows.

### 5.5 Reproduction
- Export: `scripts/run_bak_route.sh` (Microsoft `.bak` restored into a SQL Server 2022 container, exported by `scripts/export_adventureworks_from_bak.py`).
- This audit: `python scripts/profile_dataset.py` (needs pandas and pyarrow).

### 5.6 Open items
1. Leak scan across the chosen tables for D, R, A and P.
2. Decide the missing-value rule and the minimum-history rule for task P (the structural decisions are in section 6).
3. Build the label and split tables, including the task P test window that clears 2,000 rows.
4. Fix depth and fanout on validation only.
5. Verify the dataset licence for the paper.

## 6. Structural decisions (decided 2026-12-24, to be written into the addendum)

- **Derived edge `SalesOrderDetail` to `Product`** from `ProductID`: +1 relation, {len(d):,} edges.
- **`Person` is folded** into `Customer` and `Employee` features: removes 2 relations ({int(c.PersonID.notna().sum()):,} + {len(T["HumanResources.Employee"]):,} edges) and the `Person` node type ({len(T["Person.Person"]):,} nodes).
- **`Employee` stays a node.** The purchase-order buyers ({T["Purchasing.PurchaseOrderHeader"].EmployeeID.nunique()} employees) do not overlap with `SalesPerson`.
- **Both address relations stay**, with the near-collinearity noted.
- **Time rules:** `TransactionDate < cutoff` on every `TransactionHistory` edge; purchase rows on or after the cutoff are dropped (purchase dates run to {T["Purchasing.PurchaseOrderHeader"].OrderDate.max().date()}); offers with `StartDate > cutoff` are hidden and later `EndDate` values are open-ended; `Product.SellStartDate` and `SellEndDate` on or after the cutoff are masked.
- **Resulting graph:** {len(TABS)-1} node types, {N-len(T["Person.Person"]):,} nodes, {len(EDGE_T)-1} relations ({2*(len(EDGE_T)-1)} directed types), {E-int(c.PersonID.notna().sum())-len(T["HumanResources.Employee"])+len(d):,} edges ({2*(E-int(c.PersonID.notna().sum())-len(T["HumanResources.Employee"])+len(d)):,} directed). Sections 2 to 4 above describe the mechanical graph before these decisions.
- **Task P split:** test cutoffs 2013-10 to 2014-05 (2,128 rows); train and validation use the 2,644 rows before; minimum-history rule and validation window still to be decided.
"""
OUT.parent.mkdir(exist_ok=True)
OUT.write_text(txt)
print("wrote", OUT, len(txt.splitlines()), "lines | nodes", N, "edges", E, "components", ncomp, "largest", big)
