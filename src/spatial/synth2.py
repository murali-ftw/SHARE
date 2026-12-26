"""Synth2 generator (docs/synth2/spec.md). DRAFT: not locked, not pre-registered.

Same scaffold and structure as spatial.planted, whose row and direction construction is copied here, not imported, so
that planted.py stays untouched: `nodes` (constant feature) and R = 30 tables rel_r, rows x_j = z[node, r] + N(0, I_8),
directions u_r of the "shared" regime (K = 3 patterns), times days 100 to 1000 on a 10-day grid, train seed times days
100 to 700, validation day 800, test day 900. The RNG key is new, so every generator seed is a new graph. The cell is
part of the key: two cells never share a graph, also when their row counts follow the same rule. Row counts are
uniform or heavy with n_max / n_min = 50, except C4h and V1: 20 (design review in the spec).

Extra draws, after every planted-style draw: v and w, unit vectors in R^8. For row j of relation r(j):
  p_j = u_r(j) . x_j (value),  q_j = v . x_j (relevance),
  junk_j = 1 if w . x_j > c, with c the 0.45 quantile of w . x over all rows (55% junk).

y_sig of node i at time t, from S_i = rows of node i with time <= t (0 if there is no row to use):
  R0         sum_r s_r mean_{j in S_ir} p_j                        (the planted rule)
  C1         mean of p_j over the 2 rows of S_i with the highest q_j; 0 with fewer than 2 rows
  C2         sum_r s_r mean over the non-junk rows of S_ir of p_j
  C4u, C4h   sum_{j in S_i} softmax_j(BETA q_j) p_j
  N          0
  T1, T2     the C1 rule with R = 100 and R = 300 relations (follow-up study synth2b, added after synth2 was locked
             and run; its own test lock, see required_lock)
  T3         the C1 rule with R = 60: added after the T1/T2 gates (both dropped), the last thin cell with the C1 rule
  V1         the C1 rule with R = 30 and heavy row counts, 20:1: added after the T1/T2 gates, while T3's were running;
             dropped before any fit (G2), kept here only for its place in KEY_ORDER
  T3p        the R0 rule with R = 60, uniform (T3 without junk rows): added after the T1/T2 gates, while T3's were running
s_r = 1 / sqrt(R Var_train(term_r)). term_r is the per-relation mean that the rule sums: over all rows (R0, T3p),
over non-junk rows (C2).
y = y_sig / SD(y_sig on train day 700) + N(0, (1 - RHO) / RHO), so the oracle explains RHO of the variance on that day.
C3 (count-scaled) was retired in the design review, before any gate. Its place in KEY_ORDER stays, so the RNG keys of
the other cells do not move.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from relbench.base import Database, Dataset, EntityTask, Table, TaskType
from relbench.metrics import make_nmae

RNG_KEY = 20261226  # planted: 20261223
DIM = 8
K_SHARED = 3
SIGMA_ROW = 1.0
RHO = 0.5
SKEW_RATIO = 50.0
CELL_SKEW_RATIO = {"C4h": 20.0, "V1": 20.0}  # every other heavy cell: SKEW_RATIO
BETA = 1.0            # C4u, C4h: softmax sharpness
JUNK_QUANTILE = 0.45  # C2: rows above this quantile of w . x are junk
TOP_K = 2             # C1
BASE = pd.Timestamp("2000-01-01")
DAY = pd.Timedelta(days=1)
# times in days after BASE: data from day 100 to day 1000; val 800, test 900, window 100 days
T_START, T_END, T_VAL, T_TEST, WINDOW = 100, 1000, 800, 900, 100
GRID = 10  # days between possible row times (91 time points)
TRAIN_DAYS = tuple(range(T_VAL - WINDOW, T_START - 1, -WINDOW))
SCALE_DAY = 700  # the last train day
SKEW = {"R0": "heavy", "C1": "uniform", "C2": "uniform", "C4u": "uniform", "C4h": "heavy", "N": "heavy",
        "T1": "uniform", "T2": "uniform", "T3": "uniform", "V1": "heavy", "T3p": "uniform"}
CELLS = tuple(SKEW)
CELL_R = {"T1": 100, "T2": 300, "T3": 60, "V1": 30, "T3p": 60}  # every other cell: 30
TOP_K_CELLS = ("C1", "T1", "T2", "T3", "V1")
MEAN_CELLS = ("R0", "C2", "T3p")  # sum of per-relation means; only C2 leaves its junk rows out
SYNTH2B_CELLS = ("T1", "T2", "T3", "V1", "T3p")
# position = part of the RNG key: only append
KEY_ORDER = ("R0", "C1", "C2", "C3", "C4u", "C4h", "N", "T1", "T2", "T3", "V1", "T3p")
RETIRED = ("C3",)
GEN_SEEDS = tuple(range(10))


@dataclass(frozen=True)
class Cell:
    id: str            # one of CELLS
    gen_seed: int = 0
    R: int | None = None  # None: the cell's own number of relations
    n_nodes: int = 2500
    total_rows: int = 300_000

    def __post_init__(self):
        if self.id in RETIRED:
            raise ValueError(f"cell {self.id} is retired (docs/synth2/spec.md, design review)")
        if self.id not in SKEW:
            raise ValueError(f"unknown cell {self.id!r}, expected one of {CELLS}")
        if self.R is None:
            object.__setattr__(self, "R", CELL_R.get(self.id, 30))

    @property
    def skew(self) -> str:
        return SKEW[self.id]

    @property
    def skew_ratio(self) -> float:
        """n_max / n_min of the rows per relation."""
        return CELL_SKEW_RATIO.get(self.id, SKEW_RATIO) if self.skew == "heavy" else 1.0

    @property
    def name(self) -> str:
        return f"{self.id}_g{self.gen_seed}"


# ---- copied from planted.py ------------------------------------------------------------------------------------
def row_counts(R: int, skew: str, total: int, ratio: float = SKEW_RATIO) -> np.ndarray:
    if skew == "uniform":
        w = np.ones(R)
    elif skew == "heavy":
        a = np.log(ratio) / np.log(R)            # rank 1 / rank R = R^a = ratio
        w = np.arange(1, R + 1, dtype=float) ** -a
    else:
        raise ValueError(skew)
    n = np.floor(total * w / w.sum()).astype(np.int64)
    n[0] += total - n.sum()
    return n


def directions(R: int, rng: np.random.Generator) -> np.ndarray:
    """planted's "shared" regime."""
    v = rng.standard_normal((K_SHARED, DIM))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    u = rng.standard_normal((R, K_SHARED)) @ v
    return u / np.linalg.norm(u, axis=1, keepdims=True)


def rng_key(cell: Cell) -> list[int]:
    return [RNG_KEY, cell.R, KEY_ORDER.index(cell.id), cell.gen_seed]


class Synth2World:
    """All random draws of one generated graph, from one generator seed."""

    def __init__(self, cell: Cell):
        self.cell = cell
        rng = np.random.default_rng(rng_key(cell))
        N, R = cell.n_nodes, cell.R
        self.n_rows = row_counts(R, cell.skew, cell.total_rows, cell.skew_ratio)
        self.u = directions(R, rng)
        rng.standard_normal((N, 3))  # discarded, as in planted.py: the same key gives the same rows (tested)
        self.rel = []
        for r in range(R):
            z = rng.standard_normal((N, DIM))
            n = self.n_rows[r]
            node = rng.integers(0, N, n)
            day = np.sort(rng.integers(T_START // GRID, T_END // GRID + 1, n) * GRID).astype(float)
            x = (z[node] + SIGMA_ROW * rng.standard_normal((n, DIM))).astype(np.float32)
            self.rel.append((node, day, x))
        self.noise_key = rng.integers(0, 2**62)
        # ---- synth2 draws
        self.v, self.w = (a / np.linalg.norm(a) for a in rng.standard_normal((2, DIM)))
        # every row of every relation, in table order: row k of rel_{r+1} is offset[r] + k
        self.offset = np.concatenate([[0], np.cumsum(self.n_rows)])
        self.row_rel = np.repeat(np.arange(R), self.n_rows)
        self.row_node, self.row_day = (np.concatenate([t[i] for t in self.rel]) for i in (0, 1))
        X = [t[2].astype(np.float64) for t in self.rel]
        self.p = np.concatenate([x @ self.u[r] for r, x in enumerate(X)])
        self.q = np.concatenate([x @ self.v for x in X])
        junk_score = np.concatenate([x @ self.w for x in X])
        self.junk = junk_score > np.quantile(junk_score, JUNK_QUANTILE)
        self.s = np.zeros(R)
        if cell.id in MEAN_CELLS:
            terms = np.concatenate([self.terms(*self.rows_until(d), N) for d in TRAIN_DAYS], axis=1)
            self.s = 1.0 / np.sqrt(R * terms.var(axis=1, ddof=1))
        self.scale = 1.0 if cell.id == "N" else \
            float(self.rule(*self.rows_until(SCALE_DAY), N).std(ddof=1))
        self.noise_sd = np.sqrt((1 - RHO) / RHO)

    def rows_until(self, day: float) -> tuple[np.ndarray, np.ndarray]:
        """(node, row) of every row with time <= day."""
        rows = np.nonzero(self.row_day <= day)[0]
        return self.row_node[rows], rows

    def terms(self, group: np.ndarray, rows: np.ndarray, n: int) -> np.ndarray:
        """[R, n]: mean of p per relation and group, over non-junk rows only in C2; 0 where there is no row."""
        if self.cell.id == "C2":
            keep = ~self.junk[rows]
            group, rows = group[keep], rows[keep]
        R = self.cell.R
        i = self.row_rel[rows] * n + group
        cnt = np.bincount(i, minlength=R * n)
        return (np.bincount(i, weights=self.p[rows], minlength=R * n) / np.maximum(cnt, 1)).reshape(R, n)

    def rule(self, group: np.ndarray, rows: np.ndarray, n: int) -> np.ndarray:
        """y_sig before scaling, for n groups; row rows[k] belongs to group[k]. signal() passes every row up to the
        day, grouped by node; a row-oracle can pass the rows a sampler drew, grouped by seed."""
        c, p = self.cell.id, self.p[rows]
        if c == "N":
            return np.zeros(n)
        if c in MEAN_CELLS:
            return self.s @ self.terms(group, rows, n)
        cnt = np.bincount(group, minlength=n)
        if c in TOP_K_CELLS:
            order = np.lexsort((-self.q[rows], group))  # by group, highest q first
            first = np.concatenate([[0], np.cumsum(cnt)])[group[order]]
            top = order[np.arange(len(order)) - first < TOP_K]
            return np.where(cnt >= TOP_K, np.bincount(group[top], weights=p[top], minlength=n) / TOP_K, 0.0)
        a = BETA * self.q[rows]  # C4u, C4h
        high = np.full(n, -np.inf)
        np.maximum.at(high, group, a)
        a = np.exp(a - high[group])
        total = np.bincount(group, weights=a, minlength=n)
        return np.bincount(group, weights=a * p, minlength=n) / np.where(cnt > 0, total, 1.0)

    def signal(self, day: float) -> np.ndarray:
        """The oracle: y_sig(t) / its SD on train day 700, for every node."""
        return self.rule(*self.rows_until(day), self.cell.n_nodes) / self.scale

    def noise(self, day: float) -> np.ndarray:
        return np.random.default_rng([int(self.noise_key), int(day)]).standard_normal(self.cell.n_nodes) * self.noise_sd

    def target(self, day: float) -> np.ndarray:
        return self.signal(day) + self.noise(day)


class Synth2Dataset(Dataset):
    val_timestamp = BASE + T_VAL * DAY
    test_timestamp = BASE + T_TEST * DAY

    def __init__(self, cell: Cell):
        self.cell = cell
        self.world = Synth2World(cell)

    def make_db(self) -> Database:
        w, N = self.world, self.cell.n_nodes
        tables = {"nodes": Table(
            df=pd.DataFrame({"node_id": np.arange(N), "time": BASE + T_START * DAY,
                             "const": np.ones(N, dtype=np.float32)}),
            fkey_col_to_pkey_table={}, pkey_col="node_id", time_col="time")}
        for r, (node, day, x) in enumerate(w.rel, start=1):
            df = pd.DataFrame({"row_id": np.arange(len(node)), "node_id": node,
                               "time": BASE + pd.to_timedelta(day, unit="D"),
                               **{f"x{k}": x[:, k] for k in range(DIM)}})
            tables[f"rel_{r}"] = Table(df=df, fkey_col_to_pkey_table={"node_id": "nodes"}, pkey_col="row_id",
                                       time_col="time")
        return Database(tables)


class Synth2Task(EntityTask):
    task_type = TaskType.REGRESSION
    entity_col = "node_id"
    entity_table = "nodes"
    time_col = "timestamp"
    target_col = "y"
    timedelta = pd.Timedelta(days=WINDOW)

    def __init__(self, dataset: Synth2Dataset):
        super().__init__(dataset)
        self.name = f"synth2-{dataset.cell.name}"
        train = [dataset.world.target(d) for d in TRAIN_DAYS]
        self.nmae_std = float(np.concatenate(train).std(ddof=1))
        self.metrics = [make_nmae(lambda: self.nmae_std)]

    def describe(self) -> dict:
        c = self.dataset.cell
        return dict(kind="synth2", name=self.name, cell=c.id, R=c.R, directed_edge_types=2 * c.R, skew=c.skew,
                    regime="shared", gen_seed=c.gen_seed, n_nodes=c.n_nodes, total_rows=c.total_rows,
                    sigma_row=SIGMA_ROW, rho=RHO, skew_ratio=c.skew_ratio, scale_day=SCALE_DAY, grid_days=GRID, beta=BETA,
                    junk_quantile=JUNK_QUANTILE, top_k=TOP_K, rng_key=RNG_KEY)

    def make_table(self, db: Database, timestamps) -> Table:
        w, N = self.dataset.world, self.dataset.cell.n_nodes
        frames = []
        for ts in timestamps:
            day = (pd.Timestamp(ts) - BASE) / DAY
            frames.append(pd.DataFrame({"timestamp": pd.Timestamp(ts), "node_id": np.arange(N), "y": w.target(day)}))
        return Table(df=pd.concat(frames, ignore_index=True), fkey_col_to_pkey_table={"node_id": "nodes"},
                     pkey_col=None, time_col="timestamp")


def required_lock(cell: Cell):
    """The only lock that opens the cell's test split: lock.SYNTH2, which is valid since synth2 ran, or for
    synth2b's cells (T1, T2, T3, V1, T3p) its own (prereg/LOCK_synth2b, the owner's to write)."""
    from . import lock

    if cell.id == "T3" and cell.gen_seed >= 10:  # fresh seeds of synth2c
        return lock.LockSpec("prereg/addendum_synth2c.md", "prereg/LOCK_synth2c")
    if cell.id in SYNTH2B_CELLS:
        return lock.LockSpec("prereg/addendum_synth2b.md", "prereg/LOCK_synth2b")
    return lock.SYNTH2


def make(cell: Cell):
    """(dataset, task). Every test path of the task needs required_lock(cell); the attribute makes lock.test_table
    refuse any other lock, also a valid one."""
    from . import lock

    ds = Synth2Dataset(cell)
    task = Synth2Task(ds)
    task.required_lock = required_lock(cell)
    return ds, lock.guard_task(task, spec=task.required_lock)


def cell_from_name(name: str) -> Cell:
    """Inverse of Cell.name, with or without the 'synth2-' prefix: C4u_g0."""
    cell_id, g = name.removeprefix("synth2-").split("_")
    return Cell(cell_id, int(g.removeprefix("g")))
