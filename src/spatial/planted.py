"""Planted-graph generator (sweep/planted prompt, Phase 2). DRAFT: not approved, not pre-registered.

A synthetic relational database in RelBench's own classes (`relbench.base.Dataset`, `Database`, `Table`,
`EntityTask`), so the Stage A graph builder, feature encoder, sampler, controls, models and baselines read
it as they read rel-trial.

Schema
  nodes(node_id, time, const)                seed table; const = 1.0 for every node (no per-node features)
  rel_r(row_id, node_id -> nodes, time, x0..x7)   r = 1..R; one foreign key each, so 2R directed edge types

Rows of rel_r: x_j = z[i, r] + SIGMA_ROW * e_j, with i the row's node, z[i, r] ~ N(0, I_8) a latent vector
per (node, relation) and e_j ~ N(0, I_8). The latent makes the mean over a node's rows estimable from a
sample of them (the sampler draws at most `fanout` rows per edge type).

Planted rule, for node i at time t (rows with time <= t):
  y_i(t) = sum_r s_r * (u_r . m_ir(t)) + noise,   m_ir(t) = mean of x_j over rows j of rel_r linked to i
  m_ir(t) = 0 if node i has no such row.
  s_r makes every relation's term have the same variance over the train rows, and the signal total 1:
  s_r = 1 / sqrt(R * Var_train(u_r . m_ir)). Noise ~ N(0, (1 - RHO) / RHO), so the oracle explains RHO of
  the target variance (in expectation). Null cell: s_r = 0, y = noise.
  regime "shared":   u_r = normalise(sum_k c_rk v_k), K = 3 latent unit patterns v_k, c_rk ~ N(0, 1)
  regime "distinct": u_r drawn independently, uniform on the unit sphere in R^8
Row counts: uniform (equal per relation) or heavy (n_r proportional to rank^-a with n_max / n_min = 50),
with the same total rows M in both skew settings.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from relbench.base import Database, Dataset, EntityTask, Table, TaskType
from relbench.metrics import make_nmae

DIM = 8
K_SHARED = 3
SIGMA_ROW = 1.0
RHO = 0.5
SKEW_RATIO = 50.0
BASE = pd.Timestamp("2000-01-01")
DAY = pd.Timedelta(days=1)
# times in days after BASE: data from day 100 to day 1000; val 800, test 900, window 100 days
T_START, T_END, T_VAL, T_TEST, WINDOW = 100, 1000, 800, 900, 100
GRID = 10  # days between possible row times (91 time points)


@dataclass(frozen=True)
class Cell:
    R: int
    skew: str          # "uniform" | "heavy"
    regime: str        # "shared" | "distinct" | "null"
    gen_seed: int = 0
    n_nodes: int = 2500
    total_rows: int = 300_000

    @property
    def name(self) -> str:
        return f"R{self.R}_{self.skew}_{self.regime}_g{self.gen_seed}"


def row_counts(R: int, skew: str, total: int) -> np.ndarray:
    if skew == "uniform":
        w = np.ones(R)
    elif skew == "heavy":
        a = np.log(SKEW_RATIO) / np.log(R)       # rank 1 / rank R = R^a = SKEW_RATIO
        w = np.arange(1, R + 1, dtype=float) ** -a
    else:
        raise ValueError(skew)
    n = np.floor(total * w / w.sum()).astype(np.int64)
    n[0] += total - n.sum()
    return n


def directions(R: int, regime: str, rng: np.random.Generator) -> np.ndarray:
    if regime == "shared":
        v = rng.standard_normal((K_SHARED, DIM))
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        u = rng.standard_normal((R, K_SHARED)) @ v
    else:  # distinct, and null (directions unused)
        u = rng.standard_normal((R, DIM))
    return u / np.linalg.norm(u, axis=1, keepdims=True)


class PlantedWorld:
    """All random draws of one generated graph, from one generator seed."""

    def __init__(self, cell: Cell):
        self.cell = cell
        rng = np.random.default_rng([20261223, cell.R, ["uniform", "heavy"].index(cell.skew),
                                     ["shared", "distinct", "null"].index(cell.regime), cell.gen_seed])
        N, R = cell.n_nodes, cell.R
        self.n_rows = row_counts(R, cell.skew, cell.total_rows)
        self.u = directions(R, cell.regime, rng)
        # Drawn and discarded: the nodes' fixed noise features f0..f2 were removed in review (they let tree
        # models identify nodes and learn each node's persistent target from earlier labels). The draw is kept so
        # every later draw, and so every relation row, direction and target, is unchanged.
        rng.standard_normal((N, 3))
        self.rel = []
        for r in range(R):
            z = rng.standard_normal((N, DIM))
            n = self.n_rows[r]
            node = rng.integers(0, N, n)
            day = np.sort(rng.integers(T_START // GRID, T_END // GRID + 1, n) * GRID).astype(float)
            # row times on a GRID-day grid; rows sharing a time form the cohorts of the cohort-preserving shuffle
            x = (z[node] + SIGMA_ROW * rng.standard_normal((n, DIM))).astype(np.float32)
            self.rel.append((node, day, x))
        self.noise_key = rng.integers(0, 2**62)
        self.s = np.zeros(R)
        if cell.regime != "null":
            train_days = np.arange(T_VAL - WINDOW, T_START - 1, -WINDOW)
            for r in range(R):
                v = np.concatenate([self.term(r, d) for d in train_days])
                self.s[r] = 1.0 / np.sqrt(R * v.var(ddof=1))
        self.noise_sd = np.sqrt((1 - RHO) / RHO)

    def term(self, r: int, day: float) -> np.ndarray:
        """u_r . m_ir(t) for every node, rows with time <= t."""
        node, d, x = self.rel[r]
        k = np.searchsorted(d, day, side="right")
        N = self.cell.n_nodes
        cnt = np.bincount(node[:k], minlength=N)
        proj = x[:k].astype(np.float64) @ self.u[r]
        s = np.bincount(node[:k], weights=proj, minlength=N)
        return np.where(cnt > 0, s / np.maximum(cnt, 1), 0.0)

    def signal(self, day: float) -> np.ndarray:
        return sum(self.s[r] * self.term(r, day) for r in range(self.cell.R)) if self.cell.regime != "null" \
            else np.zeros(self.cell.n_nodes)

    def noise(self, day: float) -> np.ndarray:
        return np.random.default_rng([int(self.noise_key), int(day)]).standard_normal(self.cell.n_nodes) * self.noise_sd

    def target(self, day: float) -> np.ndarray:
        return self.signal(day) + self.noise(day)


class PlantedDataset(Dataset):
    val_timestamp = BASE + T_VAL * DAY
    test_timestamp = BASE + T_TEST * DAY

    def __init__(self, cell: Cell):
        self.cell = cell
        self.world = PlantedWorld(cell)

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


class PlantedTask(EntityTask):
    task_type = TaskType.REGRESSION
    entity_col = "node_id"
    entity_table = "nodes"
    time_col = "timestamp"
    target_col = "y"
    timedelta = pd.Timedelta(days=WINDOW)

    def __init__(self, dataset: PlantedDataset):
        super().__init__(dataset)
        self.name = f"planted-{dataset.cell.name}"
        train = [dataset.world.target(d) for d in np.arange(T_VAL - WINDOW, T_START - 1, -WINDOW)]
        self.nmae_std = float(np.concatenate(train).std(ddof=1))
        self.metrics = [make_nmae(lambda: self.nmae_std)]

    def describe(self) -> dict:
        c = self.dataset.cell
        return dict(kind="planted", name=self.name, R=c.R, directed_edge_types=2 * c.R, skew=c.skew,
                    regime=c.regime, gen_seed=c.gen_seed, n_nodes=c.n_nodes, total_rows=c.total_rows,
                    sigma_row=SIGMA_ROW, rho=RHO, skew_ratio=SKEW_RATIO, grid_days=GRID)

    def make_table(self, db: Database, timestamps) -> Table:
        w, N = self.dataset.world, self.dataset.cell.n_nodes
        frames = []
        for ts in timestamps:
            day = (pd.Timestamp(ts) - BASE) / DAY
            frames.append(pd.DataFrame({"timestamp": pd.Timestamp(ts), "node_id": np.arange(N), "y": w.target(day)}))
        return Table(df=pd.concat(frames, ignore_index=True), fkey_col_to_pkey_table={"node_id": "nodes"},
                     pkey_col=None, time_col="timestamp")


def make(cell: Cell):
    """(dataset, task). The task's own test paths (get_table("test"), evaluate without a table) go through
    lock.PLANTED: prereg/LOCK_planted, never Stage A's LOCK or LOCK_sweep."""
    from .lock import PLANTED, guard_task

    ds = PlantedDataset(cell)
    return ds, guard_task(PlantedTask(ds), spec=PLANTED)


def cell_from_name(name: str) -> Cell:
    """Inverse of Cell.name, with or without the 'planted-' prefix: R30_heavy_distinct_g0."""
    n = name.removeprefix("planted-")
    R, skew, regime, g = n.split("_")
    return Cell(int(R[1:]), skew, regime, int(g[1:]))
