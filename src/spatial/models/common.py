"""One interface for all five encoders (Phase 3 adapter).

The graph layers are the ported, unedited classes of Temporal-SHARE `src/l2.py`
(`SHARELayer`, `RGCNLayer`, `RGATLayer`, `GATLayer`, `SAGELayer`; see PORTS.md). This adapter
only supplies what is specific to rel-trial:

    FeatureEncoder (spatial.features, same for every model)  -> h0 [N, 64] per node type
    flatten node types into one index space; edge type -> relation id (30 directed types)
    2 ported graph layers (hidden 64, B = 10 bases where the model has them)
    readout head Linear(64 -> out_dim) on the seed nodes, weight and bias zero-initialised

Control modes (spatial.controls): "real" uses the sampled edges; "shuffled" uses a graph whose
edges were permuted before sampling; "none" passes no edges, so every layer is the self-loop
path ReLU(W0 h).
"""
from __future__ import annotations

import torch
from torch import nn

from ..features import TableFeatures
from .encoder import FeatureEncoder
from ..ports import load_tshare_l2
from ..sampling import Batch

HIDDEN = 64
N_LAYERS = 2
N_BASES = 10
KINDS = ("share", "rgcn", "rgat", "gat", "sage")


class GraphModel(nn.Module):
    def __init__(self, kind: str, feats: dict[str, TableFeatures], edge_types: list,
                 hidden: int = HIDDEN, n_layers: int = N_LAYERS, n_bases: int = N_BASES, out_dim: int = 1):
        super().__init__()
        if kind not in KINDS:
            raise ValueError(kind)
        l2 = load_tshare_l2()
        self.kind = kind
        self.node_types = sorted(feats)
        self.edge_types = list(edge_types)
        self.rel_id = {et: i for i, et in enumerate(self.edge_types)}
        self.encoder = FeatureEncoder(feats, hidden)
        layer_cls = l2.LAYERS[kind]
        self.layers = nn.ModuleList(layer_cls(hidden, len(self.edge_types), n_bases) for _ in range(n_layers))
        self.head = nn.Linear(hidden, out_dim)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def flatten(self, batch: Batch, use_edges: bool = True):
        h_dict = self.encoder(batch.x_num, batch.x_cat)
        offs, hs, n = {}, [], 0
        for nt in self.node_types:
            if nt in h_dict:
                offs[nt] = n
                hs.append(h_dict[nt])
                n += h_dict[nt].shape[0]
        h = torch.cat(hs, 0)
        src, dst, rel = [], [], []
        if use_edges:
            for et, ei in batch.edge_index.items():
                src.append(ei[0] + offs[et[0]])
                dst.append(ei[1] + offs[et[2]])
                rel.append(torch.full((ei.shape[1],), self.rel_id[et], dtype=torch.long))
        cat = lambda a: torch.cat(a) if a else torch.zeros(0, dtype=torch.long)
        return h, cat(src), cat(dst), cat(rel), offs

    def encode(self, batch: Batch, use_edges: bool = True) -> torch.Tensor:
        """Seed-node representations [num_seeds, hidden]."""
        h, src, dst, rel, offs = self.flatten(batch, use_edges)
        for layer in self.layers:
            h = layer(h, src, dst, rel, h.shape[0])
        s = offs[batch.seed_type]
        return h[s:s + batch.num_seeds]

    def forward(self, batch: Batch, use_edges: bool = True) -> torch.Tensor:
        return self.head(self.encode(batch, use_edges)).squeeze(-1)


def n_params(model: nn.Module, part: str | None = None) -> int:
    mod = model if part is None else getattr(model, part)
    return int(sum(p.numel() for p in mod.parameters()))
