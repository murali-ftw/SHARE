"""Olist loader: the graph of the Olist addendum (section 3) in RelBench's own Database / Table / EntityTask classes.

Nothing in spatial.data, train, runner or the aw_* / scg_* modules is edited. Graph fits call `install()`, which
points spatial's loader names at this module (as spatial.aw_data.install does); see spatial.olist_fit.

Data: the 9 Kaggle CSVs in $OLIST_DATA (default ~/Documents/Programs/SHARE3/data/olist/raw).

Graph: 9 node types, 9 FK pairs, 18 directed edge types. Keys follow RelBench's contract (primary key = row number,
foreign key = the parent's row number, null when there is no parent); the original ids are used only to join.
- zip_prefixes: the distinct geolocation prefixes; features = mean latitude and longitude of the prefix's rows.
- categories: the translation table. It has no feature column (its two columns are both names of the category).
- Unlinked, not imputed: customer and seller zips absent from geolocation, products with no or no translated category.

Row times: order = purchase; item, payment = their order's purchase; review = review_answer_timestamp. Other tables
have none. A review answered at or before its own order's purchase is dropped (Raw.n_reviews_dropped), so an order's
own reviews are always later than its seed time. Seed time = purchase, visibility offset 0.

Never in any table (MASKED): order_status, order_approved_at, the two delivery dates, shipping_limit_date, review_id,
the review comment columns and review_creation_date. review_score stays as a feature of the review node.
order_estimated_delivery_date becomes `estimated_delivery_days` (days from purchase to the estimate): the shared
encoder refuses datetime columns other than the row time, and an absolute date would be out of range after the train
period. Key parts (order_item_id, payment_sequential) and customer_unique_id are not features either.

Test split (orders purchased from 2018-07-01): labels come only through OLIST_LOCK. While that lock is closed, the
status, delivery date and review score of a test order are skipped when the CSVs are read (the score is missing on its
review node). No train or validation seed can see such a row, so nothing computed for those seeds depends on it.
"""
from __future__ import annotations

import csv
import dataclasses
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from relbench.base import Database, Dataset, EntityTask, Table, TaskType
from relbench.metrics import roc_auc

from . import controls, lock

OLIST_LOCK = lock.LockSpec("prereg/addendum_olist.md", "prereg/LOCK_olist")
VAL_START, TEST_START = pd.Timestamp("2018-04-01"), pd.Timestamp("2018-07-01")
OLIST_TASKS = ("O1", "O2")
VISIBILITY_OFFSET_S = 0
FANOUTS: list[int] | None = [10, 5, 3, 3, 3]  # per hop, both stages; from the GPU timing probe (addendum section 5); depth = its length
GATE_PASSED: tuple[str, ...] | None = ("O1", "O2")  # [SET] after the gate, before the code commit is pinned; tasks of the main run
PURCHASE = "order_purchase_timestamp"
FILES = dict(orders="olist_orders_dataset", order_items="olist_order_items_dataset", products="olist_products_dataset",
             sellers="olist_sellers_dataset", payments="olist_order_payments_dataset",
             reviews="olist_order_reviews_dataset", customers="olist_customers_dataset",
             categories="product_category_name_translation", zip_prefixes="olist_geolocation_dataset")
MASKED = ("order_status", "order_approved_at", "order_delivered_carrier_date", "order_delivered_customer_date",
          "shipping_limit_date", "review_id", "review_comment_title", "review_comment_message", "review_creation_date")


def data_dir() -> Path:
    return Path(os.environ.get("OLIST_DATA", Path.home() / "Documents/Programs/SHARE3/data/olist/raw")).expanduser()


def lock_open() -> bool:
    try:
        lock.check_unlocked(spec=OLIST_LOCK)
        return True
    except lock.TestSplitLocked:
        return False


# ------------------------------------------------------------------------------------------ raw files
@dataclass
class Raw:
    """Joined inputs. `orders.delivered`, `orders.is_delivered` and `reviews.score` feed labels and time-gated history
    only; they are missing for test orders unless `with_test`."""
    orders: pd.DataFrame     # order_id, customer_id, purchase, estimated, delivered, is_delivered; row = order node
    reviews: pd.DataFrame    # order (row number), score, created, answered; every review, in file order
    items: pd.DataFrame      # order, product, seller (row numbers), order_item_id (not a feature), price, freight_value
    tables: dict[str, pd.DataFrame]
    with_test: bool

    @property
    def review_kept(self) -> np.ndarray:
        """Reviews in the graph: answered strictly after their own order's purchase."""
        return self.reviews.answered.to_numpy() > self.orders.purchase.to_numpy()[self.reviews.order.to_numpy()]

    @property
    def n_reviews_dropped(self) -> int:
        return int((~self.review_kept).sum())


def _records(name: str):
    with open(data_dir() / f"{FILES[name]}.csv", encoding="utf-8-sig", newline="") as f:
        rd = csv.reader(f)
        col = {c: i for i, c in enumerate(next(rd))}
        for r in rd:
            yield r, col


def _read(name: str, usecols=None) -> pd.DataFrame:
    ids = {c: str for c in ("order_id", "product_id", "seller_id", "customer_id", "geolocation_zip_code_prefix",
                            "customer_zip_code_prefix", "seller_zip_code_prefix")}
    return pd.read_csv(data_dir() / f"{FILES[name]}.csv", encoding="utf-8-sig", dtype=ids, usecols=usecols)


def read_raw(with_test: bool = False) -> Raw:
    """with_test=True needs the open lock. Otherwise the outcome fields of a test order are never accessed."""
    if with_test:
        lock.check_unlocked(spec=OLIST_LOCK)
    first_test = str(TEST_START)  # timestamps are ISO strings, so string order is time order
    rows, is_test = [], {}
    for r, c in _records("orders"):
        oid, t = r[c["order_id"]], r[c[PURCHASE]]
        is_test[oid] = t >= first_test
        seen = with_test or not is_test[oid]
        rows.append((oid, r[c["customer_id"]], t, r[c["order_estimated_delivery_date"]],
                     (r[c["order_delivered_customer_date"]] or None) if seen else None,
                     r[c["order_status"]] == "delivered" if seen else False))
    orders = pd.DataFrame(rows, columns=["order_id", "customer_id", "purchase", "estimated", "delivered", "is_delivered"])
    for k in ("purchase", "estimated", "delivered"):
        orders[k] = pd.to_datetime(orders[k])
    oix = pd.Index(orders.order_id)
    rows = []
    for r, c in _records("reviews"):
        oid = r[c["order_id"]]
        rows.append((oid, float(r[c["review_score"]]) if with_test or not is_test[oid] else np.nan,
                     r[c["review_creation_date"]], r[c["review_answer_timestamp"]]))
    reviews = pd.DataFrame(rows, columns=["order_id", "score", "created", "answered"])
    reviews["order"] = oix.get_indexer(reviews.pop("order_id"))
    for k in ("created", "answered"):
        reviews[k] = pd.to_datetime(reviews[k])
    tables = {n: _read(n) for n in ("products", "sellers", "customers", "categories")}
    tables["payments"] = _read("payments", ["order_id", "payment_type", "payment_installments", "payment_value"])
    tables["zip_prefixes"] = (_read("zip_prefixes", ["geolocation_zip_code_prefix", "geolocation_lat", "geolocation_lng"])
                              .groupby("geolocation_zip_code_prefix", as_index=False).mean())
    items = _read("order_items", ["order_id", "order_item_id", "product_id", "seller_id", "price", "freight_value"])
    items["order"] = oix.get_indexer(items.pop("order_id"))
    items["product"] = pd.Index(tables["products"].product_id).get_indexer(items.pop("product_id"))
    items["seller"] = pd.Index(tables["sellers"].seller_id).get_indexer(items.pop("seller_id"))
    if (reviews.order < 0).any() or (items[["order", "product", "seller"]] < 0).any(axis=None):
        raise ValueError("orphan order, product or seller id")
    return Raw(orders, reviews, items, tables, with_test)


_RAW: dict[bool, Raw] = {}
_DB: dict[bool, Database] = {}


def get_raw() -> Raw:
    """The raw inputs, with test outcomes only if OLIST_LOCK is open."""
    k = lock_open()
    if k not in _RAW:
        _RAW[k] = read_raw(with_test=k)
    return _RAW[k]


# ------------------------------------------------------------------------------------------ database
def _fk(values: pd.Series, parent_ids: pd.Series) -> pd.Series:
    """Parent row numbers, null where the value is missing or has no parent."""
    ix = pd.Series(pd.Index(parent_ids).get_indexer(values), index=values.index)
    return ix.where((ix >= 0) & values.notna()).astype("Int64")


def build_database(raw: Raw) -> Database:
    o, t = raw.orders, raw.tables
    bought = o.purchase.to_numpy()
    pay_order = pd.Index(o.order_id).get_indexer(t["payments"].order_id)
    rev = raw.reviews[raw.review_kept].reset_index(drop=True)
    zips, cats = t["zip_prefixes"], t["categories"]
    p, s, c = t["products"], t["sellers"], t["customers"]
    spec = {  # name: (feature columns, {fk column: (parent, row numbers)}, time)
        "orders": (dict(estimated_delivery_days=(o.estimated - o.purchase).dt.total_seconds() / 86400),
                   {"customer_id": ("customers", _fk(o.customer_id, c.customer_id))}, bought),
        "order_items": (dict(price=raw.items.price, freight_value=raw.items.freight_value),
                        {"order_id": ("orders", raw.items.order), "product_id": ("products", raw.items["product"]),
                         "seller_id": ("sellers", raw.items.seller)}, bought[raw.items.order]),
        "payments": (dict(t["payments"].drop(columns="order_id").items()),
                     {"order_id": ("orders", pd.Series(pay_order))}, bought[pay_order]),
        "reviews": (dict(review_score=rev.score), {"order_id": ("orders", rev.order)}, rev.answered.to_numpy()),
        "products": (dict(p.drop(columns=["product_id", "product_category_name"]).items()),
                     {"product_category_name": ("categories", _fk(p.product_category_name, cats.product_category_name))},
                     None),
        "sellers": (dict(s[["seller_city", "seller_state"]].items()),
                    {"seller_zip_code_prefix": ("zip_prefixes", _fk(s.seller_zip_code_prefix,
                                                                    zips.geolocation_zip_code_prefix))}, None),
        "customers": (dict(c[["customer_city", "customer_state"]].items()),
                      {"customer_zip_code_prefix": ("zip_prefixes", _fk(c.customer_zip_code_prefix,
                                                                        zips.geolocation_zip_code_prefix))}, None),
        "categories": ({}, {}, None),
        "zip_prefixes": (dict(zips[["geolocation_lat", "geolocation_lng"]].items()), {}, None),
    }
    sizes = dict(orders=len(o), order_items=len(raw.items), payments=len(t["payments"]), reviews=len(rev),
                 products=len(p), sellers=len(s), customers=len(c), categories=len(cats), zip_prefixes=len(zips))
    tables = {}
    for name, (features, fks, time) in spec.items():
        df = pd.DataFrame({"_id": np.arange(sizes[name]), **features, **{k: v for k, (_, v) in fks.items()}})
        if time is not None:
            df["row_time"] = time
        if set(df.columns) & set(MASKED):
            raise ValueError(f"{name}: masked column present")
        tables[name] = Table(df, {k: parent for k, (parent, _) in fks.items()}, pkey_col="_id",
                             time_col=None if time is None else "row_time")
    return Database(tables)


def get_database() -> Database:
    raw = get_raw()
    if raw.with_test not in _DB:
        _DB[raw.with_test] = build_database(raw)
    return _DB[raw.with_test]


# ------------------------------------------------------------------------------------------ tasks
def label_frame(raw: Raw, name: str, rule: str = "latest") -> pd.DataFrame:
    """order (row number), purchase time and label of every order whose outcome is in `raw`.
    O1: delivered orders with a delivery date, delivered > estimated. O2: orders with a review, score <= 2 under
    `rule`: latest (the task) or earliest by creation date, ties by answer time; or the minimum score."""
    o = raw.orders
    if name == "O1":
        d = o[o.is_delivered & o.delivered.notna()]
        lab = (d.delivered > d.estimated).astype("int64")
    elif name == "O2":
        r = raw.reviews.dropna(subset="score").sort_values(["created", "answered"], kind="stable").groupby("order").score
        score = {"latest": r.last, "earliest": r.first, "minimum": r.min}[rule]()
        lab = (score <= 2).astype("int64").sort_index()
    else:
        raise ValueError(name)
    ids = lab.index.to_numpy()
    return pd.DataFrame({"order_id": ids, PURCHASE: o.purchase.to_numpy()[ids], "label": lab.to_numpy()})


def first_seller(raw: Raw) -> np.ndarray:
    """Seller row number of each order's first item (lowest order_item_id); -1 for an order without items."""
    first = raw.items.sort_values(["order", "order_item_id"], kind="stable").drop_duplicates("order")
    out = np.full(len(raw.orders), -1, dtype=np.int64)
    out[first.order.to_numpy()] = first.seller.to_numpy()
    return out


class OlistDataset(Dataset):
    val_timestamp, test_timestamp = VAL_START, TEST_START

    def get_task_names(self):
        return list(OLIST_TASKS)

    def load_task(self, name: str) -> "OlistTask":
        return OlistTask(self, name)

    def get_db(self, upto_test_timestamp: bool = True) -> Database:
        """The whole database: test seeds are orders placed after test_timestamp, so rows are not cut there; the
        sampler gates every row by the seed's own time. Test outcomes are present only if OLIST_LOCK is open."""
        return get_database()


class OlistTask(EntityTask):
    entity_table, entity_col = "orders", "order_id"
    time_col, target_col = PURCHASE, "label"
    task_type = TaskType.BINARY_CLASSIFICATION
    timedelta = pd.Timedelta(0)  # one row per order at its own purchase time; there is no label window
    metrics = [roc_auc]
    visibility_offset_s = VISIBILITY_OFFSET_S

    def __init__(self, dataset: OlistDataset, name: str):
        if name not in OLIST_TASKS:
            raise ValueError(f"unknown Olist task {name!r}")
        super().__init__(dataset)
        self.name = name

    def _get_table(self, split: str, db: Database | None = None) -> Table:
        """Behind get_table, evaluate and stats of EntityTask: every test read passes the lock here."""
        if split == "test":
            lock.check_unlocked(spec=OLIST_LOCK)
        lab = label_frame(get_raw(), self.name)
        t = lab[PURCHASE]
        keep = {"train": t < VAL_START, "val": (t >= VAL_START) & (t < TEST_START), "test": t >= TEST_START}[split]
        return Table(lab[keep].reset_index(drop=True), {"order_id": "orders"}, time_col=PURCHASE)

    def n_rows(self, split: str) -> int:
        """Row count. For test it counts eligible orders (O1: delivered with a date; O2: with a review) without
        comparing dates or accessing a score."""
        if split != "test":
            return len(self._get_table(split).df)
        test = {r[c["order_id"]] for r, c in _records("orders") if r[c[PURCHASE]] >= str(TEST_START) and
                (self.name == "O2" or (r[c["order_status"]] == "delivered" and r[c["order_delivered_customer_date"]]))}
        return len(test if self.name == "O1" else test & {r[c["order_id"]] for r, c in _records("reviews")})


def load_dataset(spec: str | None = None) -> OlistDataset:
    return OlistDataset()


def load_task(ds: OlistDataset, name: str) -> OlistTask:
    return lock.guard_task(ds.load_task(name))


# ------------------------------------------------------------------------------------------ shuffle
_SHUFFLE = getattr(controls.shuffle_graph, "_aw_original", controls.shuffle_graph)  # Stage A's, not AW's wrapper
DAY_S = 86_400


def shuffle_graph(g, run_seed: int, min_pct_changed: float = 50.0, cohort: bool = False):
    """Stage A's shuffle, except that cohort=True permutes parents among the edge rows of one calendar day instead of
    one timestamp: Olist times are to the second, so equal-timestamp cohorts are almost all single orders. Every
    parent keeps its number of edges per day; within a day the number visible at t can change. Edge times and the 50%
    floor are unchanged. cohort=False is Stage A's global shuffle."""
    if not cohort:
        return _SHUFFLE(g, run_seed, min_pct_changed=min_pct_changed)
    by_day = dataclasses.replace(g, edge_time={et: t // DAY_S * DAY_S for et, t in g.edge_time.items()})
    shuffled, stats = _SHUFFLE(by_day, run_seed, min_pct_changed=min_pct_changed, cohort=True)
    return dataclasses.replace(shuffled, edge_time=g.edge_time, indptr={}, perm={}, key={}).finalize(), stats


OWN_KEPT = "shuffled_own_kept"  # mode of the sensitivity arm
OWN_RELATIONS = (("order_items", "f2p_order_id", "orders"), ("payments", "f2p_order_id", "orders"))


def shuffle_own_kept(g, run_seed: int):
    """The day-cohort shuffle of the same run seed, with the order-item and order-payment edges put back as they
    really are. Every other relation is exactly that of mode shuffled_cohort, floor included."""
    s, stats = shuffle_graph(g, run_seed, cohort=True)
    esrc, edst = dict(s.edge_src), dict(s.edge_dst)
    for et in OWN_RELATIONS:
        for e in (et, controls.reverse_of(et)):
            esrc[e], edst[e] = g.edge_src[e], g.edge_dst[e]
    kept = {f"{a}.{fk[4:]} -> {b}" for a, fk, b in OWN_RELATIONS}
    stats = [{**x, "edges_endpoint_changed": 0, "pct_endpoint_changed": 0.0} if x["relation"] in kept else x for x in stats]
    return dataclasses.replace(s, edge_src=esrc, edge_dst=edst, indptr={}, perm={}, key={}).finalize(), stats


_GRAPH_FOR_MODE = controls.graph_for_mode


def graph_for_mode(g, mode: str, run_seed: int):
    return shuffle_own_kept(g, run_seed) if mode == OWN_KEPT else _GRAPH_FOR_MODE(g, mode, run_seed)


shuffle_graph._aw_original = _SHUFFLE  # so that spatial.aw_data, imported later, still wraps Stage A's


def install() -> None:
    """Point spatial's loader names at Olist in every imported spatial module (import spatial.train first), and
    controls at the day-cohort shuffle and the extra mode OWN_KEPT. Imports no torch."""
    import sys

    from . import data
    names = dict(load_dataset=load_dataset, load_task=load_task, STAGE_A_TASKS=OLIST_TASKS)
    for modname in [m for m in sys.modules if m.startswith("spatial.")]:
        if modname.split(".")[1].startswith(("aw_", "scg_", "olist_")):
            continue
        for k, v in names.items():
            if hasattr(sys.modules[modname], k):
                setattr(sys.modules[modname], k, v)
    data.TIMING_ONLY_TASKS = ()
    controls.shuffle_graph = shuffle_graph
    controls.graph_for_mode = graph_for_mode
