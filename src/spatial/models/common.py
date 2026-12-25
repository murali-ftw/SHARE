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
                 hidden: int = HIDDEN, n_layers: int = N_LAYERS, n_bases: int = N_BASES, out_dim: int = 1,
                 init_match_bases: int | None = None, shared_feature_group=None):
        super().__init__()
        if kind not in KINDS:
            raise ValueError(kind)
        rng_at_start = torch.get_rng_state() if init_match_bases is not None else None
        l2 = load_tshare_l2()
        self.kind = kind
        self.node_types = sorted(feats)
        self.edge_types = list(edge_types)
        self.rel_id = {et: i for i, et in enumerate(self.edge_types)}
        self.encoder = FeatureEncoder(feats, hidden) if shared_feature_group is None else \
            FeatureEncoder(feats, hidden, shared_feature_group=shared_feature_group)
        layer_cls = l2.LAYERS[kind]
        self.layers = nn.ModuleList(layer_cls(hidden, len(self.edge_types), n_bases) for _ in range(n_layers))
        self.head = nn.Linear(hidden, out_dim)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        if init_match_bases is not None and n_bases != init_match_bases:
            self.init_scale = match_relation_init(self, rng_at_start, kind, feats, edge_types, hidden, n_layers,
                                                  init_match_bases, out_dim, shared_feature_group)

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
                rel.append(torch.full((ei.shape[1],), self.rel_id[et], dtype=torch.long, device=ei.device))
        cat = lambda a: torch.cat(a) if a else torch.zeros(0, dtype=torch.long, device=h.device)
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


def match_relation_init(model, rng_at_start, kind, feats, edge_types, hidden, n_layers, ref_bases, out_dim,
                        shared_feature_group=None):
    """Sweep addendum, post-init rescale. After the standard (ported) initialisation, multiply each layer's
    relation weights (the bases on the basis path, W_r on the free path) by one factor so that the variance of
    that layer's effective W_r equals the variance of the same layer in the model with n_bases = ref_bases
    built from the same RNG state. The reference model is built inside fork_rng from the RNG state at the
    start of this model's construction, so random-number consumption is unchanged. Only the variance over
    all entries of W_r is matched; per-relation starting scales still differ between the paths.
    Returns the per-layer factors."""
    with torch.random.fork_rng(devices=[]):
        torch.set_rng_state(rng_at_start)
        ref = GraphModel(kind, feats, edge_types, hidden=hidden, n_layers=n_layers, n_bases=ref_bases, out_dim=out_dim,
                         shared_feature_group=shared_feature_group)
    factors = []
    with torch.no_grad():
        for layer, ref_layer in zip(model.layers, ref.layers):
            target = ref_layer.rel_weights().var()
            current = layer.rel_weights().var()
            f = float(torch.sqrt(target / current))
            (layer.W_r if layer.bases is None else layer.bases).mul_(f)
            factors.append(f)
    return factors


def n_params(model: nn.Module, part: str | None = None) -> int:
    mod = model if part is None else getattr(model, part)
    return int(sum(p.numel() for p in mod.parameters()))
