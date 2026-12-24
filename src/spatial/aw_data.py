"""AdventureWorks (AW) stand-ins for the RelBench Database / Table / Task objects used by spatial.

Nothing in spatial.data, train, runner or analysis is edited. Entry scripts in
scripts/04-adventureworks/ install this module with `install()`, which monkeypatches the names
`load_dataset`, `load_task` and `STAGE_A_TASKS` in spatial.data and in the modules that imported
them by name (spatial.train, spatial.runner).

Data: parquet export of AdventureWorks2014 and the frozen label tables, read from
$SHARE2_DATA (default /Users/muralik/Documents/Programs/SHARE2/data):
    adventureworks_bak/tables/<Schema>.<Table>.parquet, adventureworks_bak/_foreign_keys.parquet,
    labels/{D,R,A,P}.parquet  (columns: id, seed_time, label, split; P also units, months_since_first_sale)

Graph (SHARE2 docs/dataset.md section 6, docs/decisions.md):
- 27 node types: the 28 chosen tables minus Person.Person, whose columns are folded into
  Sales.Customer (via PersonID) and HumanResources.Employee (via BusinessEntityID) as features.
- Relations: every single-column FK in _foreign_keys.parquet between two node tables, the one
  compound FK (COMPOUND_FK, SalesOrderDetail (ProductID, SpecialOfferID) -> SpecialOfferProduct)
  through a surrogate key, and the derived SalesOrderDetail.ProductID -> Product edge: 36 relations.
- Surrogate keys (one unique key per table, required by spatial.graph):
  SpecialOfferProduct `_sop_key`, ProductVendor `_pv_key`, WorkOrderRouting `_routing_key`.
  SalesOrderDetailID and PurchaseOrderDetailID are unique on their own and are the keys.
- Time columns (event tables only; never ModifiedDate or EndDate):
    SalesOrderHeader.OrderDate; SalesOrderDetail.OrderDate (its header's); PurchaseOrderHeader.OrderDate;
    PurchaseOrderDetail.OrderDate (its header's); WorkOrder.StartDate; WorkOrderRouting.StartDate (its
    work order's StartDate, equal to ScheduledStartDate on 100% of rows); SpecialOffer.StartDate;
    TransactionHistory.EdgeTime = TransactionDate + 1 second. Every other table is static (t0).
- Masks (columns removed from every table; union over tasks, docs/usecase.md + leak_audit.md L17):
  see MASKS. Also removed: every datetime column that is not the table's time column (the Stage A
  encoder refuses extra datetime columns; this removes SellStartDate/SellEndDate, offer EndDate,
  DueDate, ShipDate), every ModifiedDate and rowguid, id columns that are neither a key nor an FK
  in the graph, and columns that are all-null or constant over the whole table.

Visibility (docs/decisions.md, change B, 2026-12-24): the sampler gets t = seed_time + visibility_offset_s.
R and P (cutoff-seeded) use -1 s (strictly before the cutoff); D and A use 0 (at or before the seed's
own event time, as in Stage A, so a seed sees its own edges). Label-table seed_time values are unchanged.

Test split: Task.get_table("test") and Task.evaluate(pred) without a target table check the AW lock
(prereg/addendum_aw.md + prereg/LOCK_aw) before anything is read; spatial.lock.guard_task is applied
on top. Stage A's lock does not open the AW test split.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

import numpy as np
import pandas as pd

from . import lock

DATA = Path(os.environ.get("SHARE2_DATA", "/Users/muralik/Documents/Programs/SHARE2/data"))
AW_LOCK = lock.LockSpec("prereg/addendum_aw.md", "prereg/LOCK_aw")
COMPOUND_FK = "FK_SalesOrderDetail_SpecialOfferProduct_SpecialOfferIDProductID"

NODE_TABLES = [
    "Production.WorkOrder", "Production.WorkOrderRouting", "Production.TransactionHistory", "Production.Location",
    "Production.BillOfMaterials", "Production.Product", "Production.ProductSubcategory", "Production.ProductCategory",
    "Production.ProductModel", "Sales.SalesOrderHeader", "Sales.SalesOrderDetail", "Sales.Customer", "Sales.Store",
    "Sales.SalesTerritory", "Sales.SalesPerson", "Sales.SpecialOffer", "Sales.SpecialOfferProduct", "Sales.CreditCard",
    "Sales.CurrencyRate", "Person.Address", "Person.StateProvince", "HumanResources.Employee",
    "Purchasing.PurchaseOrderHeader", "Purchasing.PurchaseOrderDetail", "Purchasing.Vendor", "Purchasing.ProductVendor",
    "Purchasing.ShipMethod",
]
FOLDED = "Person.Person"
PERSON_COLS = ["PersonType", "NameStyle", "Title", "FirstName", "MiddleName", "LastName", "Suffix", "EmailPromotion"]

PKEY = {  # one unique key per node table
    "Production.WorkOrder": "WorkOrderID", "Production.WorkOrderRouting": "_routing_key",
    "Production.TransactionHistory": "TransactionID", "Production.Location": "LocationID",
    "Production.BillOfMaterials": "BillOfMaterialsID", "Production.Product": "ProductID",
    "Production.ProductSubcategory": "ProductSubcategoryID", "Production.ProductCategory": "ProductCategoryID",
    "Production.ProductModel": "ProductModelID", "Sales.SalesOrderHeader": "SalesOrderID",
    "Sales.SalesOrderDetail": "SalesOrderDetailID", "Sales.Customer": "CustomerID", "Sales.Store": "BusinessEntityID",
    "Sales.SalesTerritory": "TerritoryID", "Sales.SalesPerson": "BusinessEntityID", "Sales.SpecialOffer": "SpecialOfferID",
    "Sales.SpecialOfferProduct": "_sop_key", "Sales.CreditCard": "CreditCardID", "Sales.CurrencyRate": "CurrencyRateID",
    "Person.Address": "AddressID", "Person.StateProvince": "StateProvinceID", "HumanResources.Employee": "BusinessEntityID",
    "Purchasing.PurchaseOrderHeader": "PurchaseOrderID", "Purchasing.PurchaseOrderDetail": "PurchaseOrderDetailID",
    "Purchasing.Vendor": "BusinessEntityID", "Purchasing.ProductVendor": "_pv_key", "Purchasing.ShipMethod": "ShipMethodID",
}
TIME_COL = {
    "Sales.SalesOrderHeader": "OrderDate", "Sales.SalesOrderDetail": "OrderDate",
    "Purchasing.PurchaseOrderHeader": "OrderDate", "Purchasing.PurchaseOrderDetail": "OrderDate",
    "Production.WorkOrder": "StartDate", "Production.WorkOrderRouting": "StartDate",
    "Sales.SpecialOffer": "StartDate", "Production.TransactionHistory": "EdgeTime",
}
MASKS = {  # label-bearing columns (docs/usecase.md masks; leak_audit.md L01-L03, L05-L06, L09-L10, L17)
    "Production.WorkOrder": ["EndDate", "ModifiedDate", "ScrappedQty", "StockedQty", "ScrapReasonID"],
    "Production.WorkOrderRouting": ["ScheduledStartDate", "ScheduledEndDate", "ActualStartDate", "ActualEndDate",
                                    "ActualResourceHrs", "PlannedCost", "ActualCost", "ModifiedDate"],
    "Purchasing.PurchaseOrderDetail": ["ReceivedQty", "RejectedQty", "StockedQty"],
    "Purchasing.PurchaseOrderHeader": ["Status"],
    "Production.Product": ["SellStartDate", "SellEndDate", "DiscontinuedDate"],
    "Sales.SpecialOffer": ["EndDate"],
}
DERIVED_FK = ("Sales.SalesOrderDetail", "ProductID", "Production.Product")
SOP_KEY_COL = "SpecialOfferProductKey"  # SalesOrderDetail column holding the compound FK's surrogate

TASKS = {
    # name: entity table, entity column, label file, task type, metric, visibility offset (s), first validation time
    "D": ("Production.WorkOrder", "WorkOrderID", "binary_classification", "roc_auc", 0, "2013-07-01"),
    "A": ("Purchasing.PurchaseOrderDetail", "PurchaseOrderDetailID", "binary_classification", "roc_auc", 0, "2013-09-01"),
    "R": ("Sales.Customer", "CustomerID", "binary_classification", "roc_auc", -1, "2013-12-01"),
    "P": ("Production.Product", "ProductID", "regression", "nmae", -1, "2013-04-01"),
}
AW_TASKS = tuple(TASKS)


def NT(name: str) -> str:
    """Node-type name used in the graph: torch ModuleDict keys cannot contain '.', so Schema.Table -> Schema_Table."""
    return name.replace(".", "_")


# ---------------------------------------------------------------------------------------- objects
@dataclass
class Table:
    df: pd.DataFrame
    fkey_col_to_pkey_table: dict[str, str]
    pkey_col: str | None
    time_col: str | None


@dataclass
class Database:
    table_dict: dict[str, Table]
    fk_names: dict[tuple[str, str], str] = field(default_factory=dict)  # (child, col) -> FK name or "derived"
    dropped_columns: dict[str, list[str]] = field(default_factory=dict)


class TaskType(Enum):
    BINARY_CLASSIFICATION = "binary_classification"
    REGRESSION = "regression"


def roc_auc(y_true, y_pred) -> float:
    y = np.asarray(y_true, dtype=float)
    s = np.asarray(y_pred, dtype=float)
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        raise ValueError("roc_auc undefined with one class")
    r = pd.Series(s).rank().to_numpy()
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def _make_nmae(train_std: float):
    def nmae(y_true, y_pred) -> float:
        return float(np.mean(np.abs(np.asarray(y_true, float) - np.asarray(y_pred, float))) / train_std)
    return nmae


# ---------------------------------------------------------------------------------------- build
def _read(name: str) -> pd.DataFrame:
    return pd.read_parquet(DATA / "adventureworks_bak/tables" / f"{name}.parquet")


def foreign_keys() -> tuple[list[tuple[str, str, str, str]], tuple]:
    """-> (single-column FKs between node tables as (name, child, col, parent), the compound FK row tuple)."""
    fk = pd.read_parquet(DATA / "adventureworks_bak/_foreign_keys.parquet")
    nodes = set(NODE_TABLES)
    inside = fk[fk.child_table.isin(nodes) & fk.parent_table.isin(nodes)]
    sizes = inside.groupby("fk_name").size()
    multi = sizes[sizes > 1]
    assert list(multi.index) == [COMPOUND_FK], f"compound FKs among node tables: {list(multi.index)}"
    comp = inside[inside.fk_name == COMPOUND_FK]
    single = []
    for r in inside[inside.fk_name != COMPOUND_FK].itertuples():
        assert r.parent_column == PKEY[r.parent_table], (r.fk_name, r.parent_column)
        single.append((r.fk_name, r.child_table, r.child_column, r.parent_table))
    return single, (comp.child_table.iloc[0], tuple(comp.child_column), comp.parent_table.iloc[0])


def build_database() -> Database:
    raw = {n: _read(n) for n in NODE_TABLES}
    person = _read(FOLDED).set_index("BusinessEntityID")[PERSON_COLS].add_prefix("Person_")
    # Person folded into Customer (PersonID) and Employee (BusinessEntityID)
    cu = raw["Sales.Customer"]
    raw["Sales.Customer"] = cu.join(person, on="PersonID").drop(columns=["PersonID"])
    em = raw["HumanResources.Employee"]
    raw["HumanResources.Employee"] = em.join(person, on="BusinessEntityID")
    # surrogate keys
    sop = raw["Sales.SpecialOfferProduct"].reset_index(drop=True)
    sop["_sop_key"] = np.arange(len(sop), dtype=np.int64)
    raw["Sales.SpecialOfferProduct"] = sop
    pv = raw["Purchasing.ProductVendor"].reset_index(drop=True)
    pv["_pv_key"] = np.arange(len(pv), dtype=np.int64)
    raw["Purchasing.ProductVendor"] = pv
    rt = raw["Production.WorkOrderRouting"].reset_index(drop=True)
    rt["_routing_key"] = np.arange(len(rt), dtype=np.int64)
    # compound FK -> surrogate column on SalesOrderDetail
    single, (cchild, ccols, cparent) = foreign_keys()
    assert (cchild, cparent) == ("Sales.SalesOrderDetail", "Sales.SpecialOfferProduct") and set(ccols) == {"ProductID", "SpecialOfferID"}
    sod = raw["Sales.SalesOrderDetail"]
    key = sop.set_index(["ProductID", "SpecialOfferID"])["_sop_key"]
    sod[SOP_KEY_COL] = key.reindex(pd.MultiIndex.from_arrays([sod.ProductID, sod.SpecialOfferID])).to_numpy()
    # time columns of detail tables and routing
    soh, poh, wo = raw["Sales.SalesOrderHeader"], raw["Purchasing.PurchaseOrderHeader"], raw["Production.WorkOrder"]
    sod["OrderDate"] = sod.SalesOrderID.map(soh.set_index("SalesOrderID").OrderDate)
    pod = raw["Purchasing.PurchaseOrderDetail"]
    pod["OrderDate"] = pod.PurchaseOrderID.map(poh.set_index("PurchaseOrderID").OrderDate)
    rt["StartDate"] = rt.WorkOrderID.map(wo.set_index("WorkOrderID").StartDate)
    raw["Production.WorkOrderRouting"] = rt
    th = raw["Production.TransactionHistory"]
    th["EdgeTime"] = th.TransactionDate + pd.Timedelta(seconds=1)
    raw["Production.TransactionHistory"] = th.drop(columns=["TransactionDate"])

    fkeys = {n: {} for n in NODE_TABLES}
    fk_names = {}
    for name, child, col, parent in single:
        fkeys[child][col] = parent
        fk_names[(child, col)] = name
    fkeys[cchild][SOP_KEY_COL] = cparent
    fk_names[(cchild, SOP_KEY_COL)] = COMPOUND_FK
    dchild, dcol, dparent = DERIVED_FK
    assert dcol not in fkeys[dchild]
    fkeys[dchild][dcol] = dparent
    fk_names[(dchild, dcol)] = "derived"

    tables, dropped = {}, {}
    for n in NODE_TABLES:
        df = raw[n]
        pk, tc = PKEY[n], TIME_COL.get(n)
        keep_keys = {pk, *fkeys[n]} | ({tc} if tc else set())
        drop = set(MASKS.get(n, [])) & set(df.columns)
        for c in df.columns:
            if c in keep_keys:
                continue
            s = df[c]
            if c in ("rowguid", "ModifiedDate") or c.endswith("Date") or pd.api.types.is_datetime64_any_dtype(s):
                drop.add(c)
            elif c.endswith("ID") or c.endswith("_key"):
                drop.add(c)  # an id that is neither a key nor an FK in this graph
            elif s.nunique(dropna=True) <= 1:
                drop.add(c)  # all-null or constant
        dropped[n] = sorted(drop)
        df = df.drop(columns=sorted(drop)).reset_index(drop=True)
        if tc:
            df[tc] = pd.to_datetime(df[tc])
        tables[NT(n)] = Table(df=df, fkey_col_to_pkey_table={c: NT(p) for c, p in fkeys[n].items()},
                              pkey_col=pk, time_col=tc)
    return Database(tables, {(NT(c), col): v for (c, col), v in fk_names.items()},
                    {NT(n): v for n, v in dropped.items()})


_DB: Database | None = None


def get_database() -> Database:
    global _DB
    if _DB is None:
        _DB = build_database()
    return _DB


# ---------------------------------------------------------------------------------------- tasks
@dataclass
class LabelTable:
    df: pd.DataFrame


class AWTask:
    time_col = "sampler_time"
    target_col = "label"

    def __init__(self, name: str):
        ent, col, ttype, metric, off, val_ts = TASKS[name]
        self.name, self.entity_table, self.entity_col = name, NT(ent), col
        self.task_type = TaskType(ttype)
        self.visibility_offset_s = int(off)
        self.val_timestamp = pd.Timestamp(val_ts)
        self._test_file = DATA / "labels" / f"{name}.parquet"
        # train and val rows only; test labels are never read here (row count from the split column only)
        lab = pd.read_parquet(self._test_file, filters=[("split", "in", ["train", "val"])])
        self._splits = {sp: lab[lab.split == sp].reset_index(drop=True) for sp in ("train", "val")}
        self._n_test = int((pd.read_parquet(self._test_file, columns=["split"]).split == "test").sum())
        if metric == "roc_auc":
            self.metrics = [roc_auc]
        else:
            train_std = float(np.std(self._splits["train"].label.to_numpy(dtype=float)))
            self.metrics = [_make_nmae(train_std)]
            self.nmae_std = train_std
        self.remove_columns = []

    def _frame(self, lab: pd.DataFrame) -> pd.DataFrame:
        df = lab[[self.entity_col, "seed_time", "label"]].copy()
        df[self.time_col] = pd.to_datetime(df.seed_time) + pd.Timedelta(seconds=self.visibility_offset_s)
        return df

    def get_table(self, split: str, mask_input_cols: bool = True) -> LabelTable:
        if split == "test":
            lock.check_unlocked(spec=AW_LOCK)  # raises TestSplitLocked unless the AW addendum is locked
            lab = pd.read_parquet(self._test_file)
            lab = lab[lab.split == "test"].reset_index(drop=True)
            return LabelTable(self._frame(lab))
        return LabelTable(self._frame(self._splits[split]))

    def n_rows(self, split: str) -> int:
        return self._n_test if split == "test" else len(self._splits[split])

    def get_db(self) -> Database:
        return get_database()

    def evaluate(self, pred, target_table: LabelTable | None = None, metrics=None) -> dict:
        if target_table is None:
            lock.check_unlocked(spec=AW_LOCK)
            target_table = self.get_table("test")
        y = target_table.df[self.target_col].to_numpy(dtype=float)
        return {m.__name__: m(y, pred) for m in (metrics or self.metrics)}


class AWDataset:
    def __init__(self):
        self.val_timestamp = None

    def get_task_names(self):
        return list(AW_TASKS)

    def load_task(self, name: str) -> AWTask:
        t = AWTask(name)
        self.val_timestamp = t.val_timestamp  # the encoder's train rows: before the task's first validation time
        return t


def load_dataset(spec: str | None = None) -> AWDataset:
    return AWDataset()


def load_task(ds: AWDataset, name: str) -> AWTask:
    return lock.guard_task(ds.load_task(name))


# Shuffle floor (deviation from Stage A, docs/decisions.md 2026-12-24, for Murali to confirm): Stage A's
# shuffle_graph requires >= 50% of endpoints changed in EVERY relation. A relation whose GLOBAL shuffle
# cannot reach 50% (a skewed two-valued FK) is exempt from the floor; it is still shuffled and reported.
FLOOR_EXEMPT = {"Sales_SalesOrderHeader.ShipMethodID -> Purchasing_ShipMethod"}  # global shuffle: 21.4%


def shuffle_graph(g, run_seed: int, min_pct_changed: float = 50.0, cohort: bool = False):
    from . import controls
    g2, stats = _ORIG_SHUFFLE(g, run_seed, min_pct_changed=0.0, cohort=cohort)
    for s in stats:
        s["floor_exempt"] = s["relation"] in FLOOR_EXEMPT
        if not s["floor_exempt"]:
            assert s["pct_endpoint_changed"] >= min_pct_changed, (s["relation"], s["pct_endpoint_changed"])
    return g2, stats


from . import controls as _controls  # noqa: E402
_ORIG_SHUFFLE = getattr(_controls.shuffle_graph, "_aw_original", _controls.shuffle_graph)
shuffle_graph._aw_original = _ORIG_SHUFFLE


def install() -> None:
    """Point spatial's loaders at AW. Patches spatial.data and every already-imported spatial module that
    imported the names (import spatial.train or spatial.runner BEFORE calling this; this function imports
    neither, so a LightGBM process never loads torch)."""
    import sys

    from . import data
    for modname in [m for m in list(sys.modules) if m == "spatial" or m.startswith("spatial.")]:
        mod = sys.modules[modname]
        if mod is None or modname == "spatial.aw_data":
            continue
        for k, v in (("load_dataset", load_dataset), ("load_task", load_task), ("STAGE_A_TASKS", AW_TASKS)):
            if hasattr(mod, k):
                setattr(mod, k, v)
    data.TIMING_ONLY_TASKS = ()
    _controls.shuffle_graph = shuffle_graph  # used by controls.graph_for_mode
