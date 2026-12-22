"""ONE fixed feature encoder, identical for every model (Phase 2).

Rules (also written to reports/features.md):
- "Train rows" of a table: rows whose time column is < val_timestamp; every row of a static table.
- Excluded from features: primary key, foreign keys, the time column itself (it becomes the age).
- Numeric column (int/float/bool dtype, not a key): standardised with the train-row mean and
  std (std 0 or undefined -> 1), clipped to [-10, 10]; missing -> 0 (the train mean) plus a
  0/1 missing-indicator column. Every numeric column gets an indicator.
- Object/string column: categorical if, on train rows, 1 <= nunique <= 5000 and
  nunique <= 0.5 x non-null count; otherwise it is treated as text and dropped.
  Vocabulary: the 100 most frequent train values (ties broken by value order). Codes:
  0 = missing, 1 = other (outside vocabulary), 2.. = vocabulary entries. Learned lookup.
- Time: for a table with a time column, age = (seed time - row time) in years / 10, computed
  per sampled node against the seed it was sampled for. Static tables get no age.
- Text columns are dropped. No pretrained text encoder.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch
from torch import nn

VOCAB_CAP = 100
CAT_MAX_UNIQUE = 5000
CAT_MAX_UNIQUE_RATIO = 0.5
CLIP = 10.0
SECONDS_PER_YEAR = 365.25 * 24 * 3600
AGE_SCALE_YEARS = 10.0


@dataclass
class TableFeatures:
    name: str
    num_cols: list[str] = field(default_factory=list)
    num_mean: dict[str, float] = field(default_factory=dict)
    num_std: dict[str, float] = field(default_factory=dict)
    cat_cols: list[str] = field(default_factory=list)
    vocab: dict[str, list] = field(default_factory=dict)
    dropped_text: list[str] = field(default_factory=list)
    dropped_empty: list[str] = field(default_factory=list)
    has_time: bool = False
    # Encoded arrays, one row per node (row order of the table):
    x_num: np.ndarray | None = None  # float32 [n, 2 * len(num_cols)]  values then indicators
    x_cat: np.ndarray | None = None  # int64   [n, len(cat_cols)]
    raw_num: np.ndarray | None = None  # float64 [n, len(num_cols)] unstandardised (baselines)

    @property
    def num_dim(self) -> int:
        return 2 * len(self.num_cols) + (1 if self.has_time else 0)

    @property
    def cat_sizes(self) -> list[int]:
        return [len(self.vocab[c]) + 2 for c in self.cat_cols]


def _train_mask(df: pd.DataFrame, time_col, val_timestamp) -> np.ndarray:
    if time_col is None:
        return np.ones(len(df), dtype=bool)
    return (df[time_col] < val_timestamp).to_numpy()


def _is_numeric(s: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s)


def fit_table(name: str, table, val_timestamp) -> TableFeatures:
    df = table.df
    tf = TableFeatures(name=name, has_time=table.time_col is not None)
    excluded = {table.pkey_col, table.time_col, *table.fkey_col_to_pkey_table}
    train = _train_mask(df, table.time_col, val_timestamp)
    for col in df.columns:
        if col in excluded:
            continue
        s = df[col]
        if pd.api.types.is_datetime64_any_dtype(s):
            raise ValueError(f"{name}.{col}: unexpected extra datetime column")
        if _is_numeric(s):
            v = s.astype("float64").to_numpy(na_value=np.nan)[train]
            mean = float(np.nanmean(v)) if np.isfinite(v).any() else 0.0
            std = float(np.nanstd(v)) if np.isfinite(v).sum() > 1 else 1.0
            if not np.isfinite(std) or std == 0:
                std = 1.0
            tf.num_cols.append(col)
            tf.num_mean[col], tf.num_std[col] = mean, std
        else:
            st = s[train].dropna().astype(str)
            nu = st.nunique()
            if nu == 0:
                tf.dropped_empty.append(col)
            elif nu <= CAT_MAX_UNIQUE and nu <= CAT_MAX_UNIQUE_RATIO * len(st):
                vc = st.value_counts()
                vc = vc.sort_index(kind="stable").sort_values(ascending=False, kind="stable")
                tf.cat_cols.append(col)
                tf.vocab[col] = list(vc.index[:VOCAB_CAP])
            else:
                tf.dropped_text.append(col)
    return tf


def transform_table(tf: TableFeatures, table) -> None:
    df = table.df
    n = len(df)
    raw = np.zeros((n, len(tf.num_cols)), dtype=np.float64)
    xn = np.zeros((n, 2 * len(tf.num_cols)), dtype=np.float32)
    k = len(tf.num_cols)
    for i, col in enumerate(tf.num_cols):
        v = df[col].astype("float64").to_numpy(na_value=np.nan)
        raw[:, i] = v
        miss = ~np.isfinite(v)
        z = (v - tf.num_mean[col]) / tf.num_std[col]
        z = np.clip(np.where(miss, 0.0, z), -CLIP, CLIP)
        xn[:, i] = z
        xn[:, k + i] = miss
    xc = np.zeros((n, len(tf.cat_cols)), dtype=np.int64)
    for i, col in enumerate(tf.cat_cols):
        s = df[col]
        lut = {v: j + 2 for j, v in enumerate(tf.vocab[col])}
        codes = s.astype(object).map(lambda x: 0 if pd.isna(x) else lut.get(str(x), 1))
        xc[:, i] = codes.to_numpy(dtype=np.int64)
    tf.x_num, tf.x_cat, tf.raw_num = xn, xc, raw


def build_features(db, val_timestamp) -> dict[str, TableFeatures]:
    out = {}
    for name in sorted(db.table_dict):
        t = db.table_dict[name]
        tf = fit_table(name, t, val_timestamp)
        transform_table(tf, t)
        out[name] = tf
    return out


def age_feature(node_time_s: np.ndarray, seed_time_s: np.ndarray) -> np.ndarray:
    """Age of a row relative to its seed's time, in years / 10."""
    return ((seed_time_s - node_time_s) / SECONDS_PER_YEAR / AGE_SCALE_YEARS).astype(np.float32)


class FeatureEncoder(nn.Module):
    """Per node type: Linear(numeric + indicators + age) + sum of categorical embeddings
    + a learned per-type bias, giving a `hidden`-dim vector. Same module for every model."""

    def __init__(self, feats: dict[str, TableFeatures], hidden: int):
        super().__init__()
        self.lin = nn.ModuleDict()
        self.emb = nn.ModuleDict()
        self.bias = nn.ParameterDict()
        for name, tf in feats.items():
            if tf.num_dim > 0:
                self.lin[name] = nn.Linear(tf.num_dim, hidden, bias=False)
            self.emb[name] = nn.ModuleList(nn.Embedding(s, hidden) for s in tf.cat_sizes)
            self.bias[name] = nn.Parameter(torch.zeros(hidden))

    def forward(self, x_num: dict, x_cat: dict) -> dict:
        out = {}
        for name in x_num:
            h = self.bias[name].expand(x_num[name].shape[0], -1)
            if name in self.lin:
                h = h + self.lin[name](x_num[name])
            for j, e in enumerate(self.emb[name]):
                h = h + e(x_cat[name][:, j])
            out[name] = h
        return out
