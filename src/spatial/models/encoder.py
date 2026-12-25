"""Learned part of the fixed feature encoder (rules in spatial.features)."""
from __future__ import annotations

import torch
from torch import nn

from ..features import TableFeatures


class FeatureEncoder(nn.Module):
    """Per node type: Linear(numeric + indicators + age) + sum of categorical embeddings
    + a learned per-type bias, giving a `hidden`-dim vector. Same module for every model.

    shared_feature_group (planted control only; default None = one map per node type, unchanged): a function
    from table name to a group name or None. Tables with the same group name share one map (Linear,
    embeddings and bias); they must have the same feature layout. None keeps the table's own map."""

    def __init__(self, feats: dict[str, TableFeatures], hidden: int, shared_feature_group=None):
        super().__init__()
        self.lin = nn.ModuleDict()
        self.emb = nn.ModuleDict()
        self.bias = nn.ParameterDict()
        self.key = {}
        layout = {}
        for name, tf in feats.items():
            g = shared_feature_group(name) if shared_feature_group is not None else None
            key = name if g is None else f"__shared_{g}"
            self.key[name] = key
            if key in layout:  # a later member of a shared group reuses the group's modules
                if layout[key] != (tf.num_dim, tuple(tf.cat_sizes)):
                    raise ValueError(f"{name} does not have the feature layout of its group {g}")
                continue
            layout[key] = (tf.num_dim, tuple(tf.cat_sizes))
            if tf.num_dim > 0:
                self.lin[key] = nn.Linear(tf.num_dim, hidden, bias=False)
            self.emb[key] = nn.ModuleList(nn.Embedding(s, hidden) for s in tf.cat_sizes)
            self.bias[key] = nn.Parameter(torch.zeros(hidden))

    def forward(self, x_num: dict, x_cat: dict) -> dict:
        out = {}
        for name in x_num:
            key = self.key[name]
            h = self.bias[key].expand(x_num[name].shape[0], -1)
            if key in self.lin:
                h = h + self.lin[key](x_num[name])
            for j, e in enumerate(self.emb[key]):
                h = h + e(x_cat[name][:, j])
            out[name] = h
        return out
