"""Learned part of the fixed feature encoder (rules in spatial.features)."""
from __future__ import annotations

import torch
from torch import nn

from ..features import TableFeatures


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
