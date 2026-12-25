"""SupplyGraph (SCG) stand-ins for the RelBench Database / Task objects used by spatial (as spatial.aw_data for AW).

No torch import here, so LightGBM processes can use it. The training side is spatial.scg_full.

Data: $SCG_DATA (default /Users/muralik/Documents/Programs/SHARE3/data/scg/raw), read in place, never copied.
- Unit version of the four series. Series are joined by product NAME, never by column position (node ids and column
  positions disagree from index 20 on). The series POP001L12P.1 is dropped: 40 products.
- Only days 1-166 are parsed. Days 167-221 (the test block; a test day's feature row holds the previous day's
  label) are parsed only on request (upto_test=True) and only while the SCG lock holds
  (prereg/addendum_scg.md + prereg/LOCK_scg).

Edges (homogeneous files, 4 families): an edge is (source, target, family, code), code = the group, sub-group, plant
or storage value, so a product pair linked through two plants is two edges. Exact duplicates are removed, also after
adding reverses. Directed counts are asserted: 358 / 96 / 3,294 / 6,092 = 9,840.

Graph: one node per (product, day). The same 9,840 edges link the product-day nodes of every day; no edge crosses
days. 8 directed types: per family the stored direction (`f2p_<family>`, 179 / 48 / 1,647 / 3,046 per day) and its
mirror (`rev_f2p_<family>`). For a pair stored in both directions the first stored row is the forward edge. The f2p_
prefix is the naming spatial.controls expects; the direction itself carries no meaning in the source.

Features of node (product, day t): log1p of the four series at t, t-1 and t-7 (missing before day 1).
Seeds: (product, t), sampler time = day t. Labels are day t+1 values; the last day of each split has no label row.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import lock
from .aw_data import Database, LabelTable, Table, TaskType, roc_auc
from .graph import TemporalHeteroGraph, to_seconds

SCG_LOCK = lock.LockSpec("prereg/addendum_scg.md", "prereg/LOCK_scg")
DEFAULT_DATA = "/Users/muralik/Documents/Programs/SHARE3/data/scg/raw"
HOMO = "homogenoeus"  # spelled this way in the source repository
SERIES = {"order": "Sales Order.csv", "production": "Production .csv", "delivery": "Delivery To distributor.csv",
          "issue": "Factory Issue.csv"}
DROPPED_SERIES = "POP001L12P.1"
N_PRODUCTS = 40
LAGS = (0, 1, 7)
DAY1 = pd.Timestamp("2023-01-01")
N_DAYS, N_OPEN_DAYS = 221, 166  # all days; days readable without the SCG lock
SPLIT_DAYS = {"train": (1, 121), "val": (122, 166), "test": (167, 221)}
EXPECTED_ROWS = {"train": 4800, "val": 1760, "test": 2160}
FAMILIES = {  # family: (file, code column, directed edges per day)
    "group": ("Edges (Product Group).csv", "GroupCode", 358),
    "subgroup": ("Edges (Product Sub-Group).csv", "SubGroupCode", 96),
    "plant": ("Edges (Plant).csv", "Plant", 3294),
    "storage": ("Edges (Storage Location).csv", "Storage Location", 6092),
}
N_EDGES_PER_DAY = 9840
NODE = "product_day"
KEY = "node_key"
TASKS = {  # name: (task type, metric)
    "T1": ("binary_classification", "roc_auc"), "T2": ("binary_classification", "roc_auc"),
    "T3": ("regression", "nmae"), "T4": ("regression", "nmae"), "T5": ("regression", "nmae"),
}
SCG_TASKS = tuple(TASKS)
# Tasks that did not pass the validation gate, with the reason; filled in after the gate, before the addendum is locked.
# The main run and spatial.scg_analysis both use only the tasks not listed here.
GATE_EXCLUDED: dict[str, str] = {
    "T1": "validation gate failed 2026-12-25, see docs/06-supplygraph/gates.md",
    "T2": "validation gate failed 2026-12-25, see docs/06-supplygraph/gates.md",
    "T3": "validation gate failed 2026-12-25, see docs/06-supplygraph/gates.md",
    "T4": "validation gate failed 2026-12-25, see docs/06-supplygraph/gates.md",
    "T5": "validation gate failed 2026-12-25, see docs/06-supplygraph/gates.md",
}
REGRESSION_SERIES = {"T3": "order", "T4": "production", "T5": "delivery"}


def data_dir() -> Path:
    return Path(os.environ.get("SCG_DATA", DEFAULT_DATA))


def nmae(y_true, y_pred) -> float:
    """MAE divided by the mean actual value of the rows being scored (original units)."""
    y = np.asarray(y_true, float)
    return float(np.mean(np.abs(y - np.asarray(y_pred, float))) / np.mean(y))


# ---------------------------------------------------------------------------------------- read
def products() -> list[str]:
    names = pd.read_csv(data_dir() / HOMO / "Nodes" / "Nodes.csv").Node
    out = list(dict.fromkeys(names))  # Nodes.csv lists POP001L12P twice
    assert len(out) == N_PRODUCTS, len(out)
    return out


def join_by_name(df: pd.DataFrame, names: list[str]) -> np.ndarray:
    """[days, products] in `names` order. Columns are matched by name; the unsuffixed product is kept."""
    df = df.drop(columns=[DROPPED_SERIES])
    if set(df.columns) != set(names) or not df.columns.is_unique:
        raise ValueError(f"series and products differ: {sorted(set(df.columns) ^ set(names))}")
    return df[names].to_numpy(dtype=float)


def read_series(names: list[str], upto_test: bool = False) -> dict[str, np.ndarray]:
    if upto_test:
        lock.check_unlocked(spec=SCG_LOCK)  # before any test-day row is parsed
    n = N_DAYS if upto_test else N_OPEN_DAYS
    out = {}
    for s, f in SERIES.items():
        df = pd.read_csv(data_dir() / HOMO / "Temporal Data" / "Unit" / f, nrows=n)
        days = pd.to_datetime(df.pop("Date"))
        assert len(df) == n and (days.to_numpy() == pd.date_range(DAY1, periods=n).to_numpy()).all(), f
        out[s] = join_by_name(df, names)
        assert np.isfinite(out[s]).all() and (out[s] >= 0).all(), f
    return out


def read_pairs(names: list[str]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """family -> (source product, target product) of the forward half; the reverse half is its mirror."""
    pos = {p: i for i, p in enumerate(names)}
    out, total = {}, 0
    for fam, (f, code, want) in FAMILIES.items():
        e = pd.read_csv(data_dir() / HOMO / "Edges" / f)
        fwd = {}
        for a, b, c in zip(e.node1.map(pos), e.node2.map(pos), e[code]):  # an unknown name maps to NaN and raises
            k = (int(a), int(b), c)
            assert k[0] != k[1], (fam, k)
            if k not in fwd and (k[1], k[0], c) not in fwd:
                fwd[k] = None
        directed = set(fwd) | {(b, a, c) for a, b, c in fwd}
        assert len(directed) == 2 * len(fwd) == want, (fam, len(directed), want)
        total += len(directed)
        out[fam] = (np.array([k[0] for k in fwd], dtype=np.int64), np.array([k[1] for k in fwd], dtype=np.int64))
    assert total == N_EDGES_PER_DAY, total
    return out


# ---------------------------------------------------------------------------------------- build
def feature_frame(series: dict[str, np.ndarray]) -> pd.DataFrame:
    """One row per (day, product), day-major: node id = (day - 1) * n_products + product position."""
    n_days, n_prod = next(iter(series.values())).shape
    cols = {KEY: np.arange(n_days * n_prod, dtype=np.int64),
            "day": np.repeat(pd.date_range(DAY1, periods=n_days).to_numpy(), n_prod)}
    for s, x in series.items():
        for lag in LAGS:
            v = np.full((n_days, n_prod), np.nan)
            v[lag:] = x[:n_days - lag]
            cols[f"{s}_lag{lag}"] = np.log1p(v).ravel()
    return pd.DataFrame(cols)


@dataclass
class SCGDatabase(Database):
    series: dict[str, np.ndarray] = field(default_factory=dict)
    pairs: dict[str, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)
    names: list[str] = field(default_factory=list)


@dataclass
class SCGGraph(TemporalHeteroGraph):
    """TemporalHeteroGraph whose edges are one product-level list repeated on every day."""
    pairs: dict[str, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)
    n_products: int = N_PRODUCTS

    @property
    def n_days(self) -> int:
        return self.num_nodes[NODE] // self.n_products


def build_database(upto_test: bool = False) -> SCGDatabase:
    names = products()
    series = read_series(names, upto_test)
    t = Table(df=feature_frame(series), fkey_col_to_pkey_table={}, pkey_col=KEY, time_col="day")
    return SCGDatabase({NODE: t}, series=series, pairs=read_pairs(names), names=names)


_DB: dict[bool, SCGDatabase] = {}


def get_database(upto_test: bool = False) -> SCGDatabase:
    if upto_test:
        lock.check_unlocked(spec=SCG_LOCK)
    if upto_test not in _DB:
        _DB[upto_test] = build_database(upto_test)
    return _DB[upto_test]


def edge_types(fam: str):
    return (NODE, f"f2p_{fam}", NODE), (NODE, f"rev_f2p_{fam}", NODE)


def graph_from_pairs(pairs: dict, node_time: np.ndarray, node_index: pd.Index) -> SCGGraph:
    n_nodes = len(node_time)
    assert n_nodes % N_PRODUCTS == 0
    base = np.arange(n_nodes // N_PRODUCTS, dtype=np.int64) * N_PRODUCTS
    ets, src, dst, et_time = [], {}, {}, {}
    for fam, (a, b) in pairs.items():
        s = (base[:, None] + a[None, :]).ravel()
        d = (base[:, None] + b[None, :]).ravel()
        for et, x, y in zip(edge_types(fam), (s, d), (d, s)):
            ets.append(et)
            src[et], dst[et], et_time[et] = x, y, node_time[x]
    return SCGGraph(node_types=[NODE], num_nodes={NODE: n_nodes}, node_time={NODE: node_time}, static={NODE: False},
                    edge_types=ets, edge_src=src, edge_dst=dst, edge_time=et_time, fkey_of={}, t0=int(node_time.min()),
                    node_index={NODE: node_index}, pairs=dict(pairs)).finalize()


def build_graph(db: SCGDatabase) -> SCGGraph:
    """Replaces spatial.graph.build_graph (which only builds edges from foreign keys)."""
    df = db.table_dict[NODE].df
    return graph_from_pairs(db.pairs, to_seconds(df["day"]), pd.Index(df[KEY].to_numpy()))


def remove_self_loops(src: np.ndarray, dst: np.ndarray, rng: np.random.Generator, max_rounds: int = 10_000) -> np.ndarray:
    """Re-draw the target of every self-loop: swap it with the target of a uniformly drawn edge of the same family, and
    keep the swap only if neither edge is then a self-loop. Swaps keep every product's in- and out-degree."""
    dst = np.array(dst, dtype=np.int64)
    for _ in range(max_rounds):
        loops = np.nonzero(src == dst)[0]
        if len(loops) == 0:
            return dst
        i, j = loops[0], rng.integers(len(dst))
        if dst[j] != src[i] and dst[i] != src[j]:
            dst[i], dst[j] = dst[j], dst[i]
    raise RuntimeError("self-loops left after the maximum number of re-draws")


def shuffle_graph(g: SCGGraph, run_seed: int, min_pct_changed: float = 50.0, cohort: bool = True):
    """The one SCG shuffle, on the product-level forward edge list, once per run seed and the same on every day:
    1. per family, permute the target column (ported HADES permutation, generator seed 2026 + run seed);
    2. re-draw the targets of self-loops until none is left (remove_self_loops, generator seed [2026 + run seed, 1]);
    3. mirror the reverse edges.
    Every product keeps its forward in-degree and out-degree in every family. At least 50% of the targets must change
    in every family, checked after step 2.

    The edge list does not depend on the day, so a shuffle within days and one across days coincide: there is no
    separate global shuffle. mode "shuffled_cohort" is this shuffle; "shuffled_global" is refused."""
    from .controls import SHUFFLE_SEED_BASE
    from .ports import load_hades
    if not cohort:
        raise ValueError("SCG has one shuffle arm (mode 'shuffled_cohort'); there is no global shuffle")
    _, gc = load_hades()
    seed = SHUFFLE_SEED_BASE + run_seed
    new, stats = gc.permute_relations([d for _, d in g.pairs.values()], seed)
    rng = np.random.default_rng([seed, 1])
    pairs = {}
    for (fam, (src, real)), permuted, st in zip(g.pairs.items(), new, stats):
        dst = remove_self_loops(src, permuted, rng)
        changed = dst != real
        st.update(relation=f"{NODE}.{fam} -> {NODE}", self_loops_redrawn=int((permuted == src).sum()),
                  edges_endpoint_changed=int(changed.sum()), pct_endpoint_changed=round(100.0 * float(changed.mean()), 4),
                  degree_distribution_identical=bool(np.array_equal(np.bincount(real, minlength=N_PRODUCTS),
                                                                    np.bincount(dst, minlength=N_PRODUCTS))))
        assert st["degree_distribution_identical"] and not (src == dst).any(), fam
        pairs[fam] = (src, dst)
    gc.assert_shuffle_is_real(stats, min_pct_changed=min_pct_changed)
    return graph_from_pairs(pairs, g.node_time[NODE], g.node_index[NODE]), stats


def shuffle_overlap(real: SCGGraph, shuffled: SCGGraph) -> dict[str, float]:
    """How much of the real graph is left: per family, the share of its undirected product-product edges (counted with
    multiplicity) also present after the shuffle; "linked_pairs": the share of product pairs linked in any family that
    are still linked in some family."""
    def counts(g):
        out = {}
        for fam, (a, b) in g.pairs.items():
            m = np.zeros((N_PRODUCTS, N_PRODUCTS))
            np.add.at(m, (a, b), 1)
            out[fam] = m + m.T
        return out
    r, s = counts(real), counts(shuffled)
    out = {f: float(np.minimum(r[f], s[f]).sum() / r[f].sum()) for f in r}
    a, b = sum(r.values()) > 0, sum(s.values()) > 0
    out["linked_pairs"] = float((a & b).sum() / a.sum())
    return out


# ---------------------------------------------------------------------------------------- tasks
def label_matrix(name: str, series: dict[str, np.ndarray]) -> np.ndarray:
    """[days - 1, products]: row i is the label of seed day i + 1, from the values of day i + 2."""
    nxt = {s: x[1:] for s, x in series.items()}
    if name == "T1":
        return (nxt["issue"] > 0).astype(float)
    if name == "T2":
        return (nxt["delivery"] < nxt["order"]).astype(float)
    return nxt[REGRESSION_SERIES[name]].astype(float)


class SCGTask:
    entity_table, entity_col = NODE, KEY
    time_col, target_col = "day", "label"
    remove_columns: list = []

    def __init__(self, name: str, upto_test: bool = False):
        ttype, metric = TASKS[name]
        self.name, self.upto_test = name, upto_test
        self.task_type = TaskType(ttype)
        self.metrics = [roc_auc if metric == "roc_auc" else nmae]
        self.val_timestamp = DAY1 + pd.Timedelta(days=SPLIT_DAYS["val"][0] - 1)
        self._splits = {sp: self._rows(sp, get_database().series) for sp in ("train", "val")}
        self.target_mean, self.target_std = 0.0, 1.0
        if self.task_type is TaskType.REGRESSION:  # every arm fits the standardised target (train rows only)
            y = self._splits["train"].label.to_numpy()
            self.target_mean, self.target_std = float(y.mean()), float(y.std())

    def _rows(self, split: str, series: dict) -> pd.DataFrame:
        first, last = SPLIT_DAYS[split]
        days = np.arange(first, last)  # the last day of the split is dropped: its label falls in the next split
        y = label_matrix(self.name, series)[days - 1]
        df = pd.DataFrame({KEY: ((days[:, None] - 1) * N_PRODUCTS + np.arange(N_PRODUCTS)[None, :]).ravel(),
                           "day": np.repeat((DAY1 + pd.to_timedelta(days - 1, unit="D")).to_numpy(), N_PRODUCTS),
                           "label": y.ravel()})
        assert len(df) == EXPECTED_ROWS[split] == self.n_rows(split), (split, len(df))
        return df

    def standardise(self, y):
        return (np.asarray(y, dtype=np.float64) - self.target_mean) / self.target_std

    def rescale(self, p):
        return np.asarray(p, dtype=np.float64) * self.target_std + self.target_mean

    def get_table(self, split: str, mask_input_cols: bool = True) -> LabelTable:
        if split == "test":
            lock.check_unlocked(spec=SCG_LOCK)  # raises TestSplitLocked unless the SCG addendum is locked
            return LabelTable(self._rows("test", get_database(True).series))
        return LabelTable(self._splits[split].copy())

    def n_rows(self, split: str) -> int:
        """From the split definition only; no test row is read."""
        first, last = SPLIT_DAYS[split]
        return (last - first) * N_PRODUCTS

    def get_db(self) -> SCGDatabase:
        return get_database(self.upto_test)

    def evaluate(self, pred, target_table: LabelTable | None = None, metrics=None) -> dict:
        if target_table is None:
            lock.check_unlocked(spec=SCG_LOCK)
            target_table = self.get_table("test")
        y = target_table.df[self.target_col].to_numpy(dtype=float)
        return {m.__name__: m(y, pred) for m in (metrics or self.metrics)}


class SCGDataset:
    def __init__(self, upto_test: bool = False):
        self.upto_test = upto_test
        self.val_timestamp = DAY1 + pd.Timedelta(days=SPLIT_DAYS["val"][0] - 1)

    def get_task_names(self):
        return list(SCG_TASKS)

    def load_task(self, name: str) -> SCGTask:
        return SCGTask(name, self.upto_test)


def load_dataset(spec: str | None = None, upto_test: bool = False) -> SCGDataset:
    return SCGDataset(upto_test)


def load_task(ds: SCGDataset, name: str) -> SCGTask:
    return lock.guard_task(ds.load_task(name))
