"""Edge-wise SHARE, RGCN and RGAT layers for synth2b's T1 and T2 (200 and 600 directed types).

The ported layers (ports/tshare_l2.py, never edited) transform every node by every relation, a tensor [R, n, d] that does
not fit the GPU at R = 200 or 600. These subclasses compute the same function from the bases:
    P = h V_b                       [n, B, d]
    W_rel h_src = sum_b coef[rel, b] P[src, b]     per edge; the same for h_dst
Only forward is new. Constructors, parameters (names, shapes, initial values), attention scores and softmax are the
ported ones, so a state_dict fits both. Results differ from the dense layers by float rounding only.

Used for T1 and T2 alone: spatial.synth2b_probe calls build() below, and synth2b_runner.run_fit puts it in place of
train.build for the length of one fit (edgewise_layers). Every other study keeps the dense layers. GAT and GraphSAGE have
one relation and stay as they are.
"""
from __future__ import annotations

from contextlib import contextmanager

import torch
import torch.nn.functional as F

from .models import build as dense_build
from .ports import load_tshare_l2

l2 = load_tshare_l2()
EDGE_CHUNK = 65_536  # edges per gather [E, B, d]: at most 160 MiB with B = 10, d = 64
LAYER_IMPL = "edgewise (spatial.synth2b_layers)"


def node_bases(layer, h):
    if layer.bases is None:
        raise ValueError("the edge-wise layers need a basis decomposition")
    return torch.einsum("nd,bde->nbe", h, layer.bases)


def edge_messages(layer, P, node, rel):
    """[E, d]: W_rel[e] h_node[e]."""
    return torch.cat([torch.einsum("eb,ebd->ed", layer.coef[r], P[i])
                      for i, r in zip(node.split(EDGE_CHUNK), rel.split(EDGE_CHUNK))])


class _EdgewiseAttention:
    """SHARELayer.forward, edge-wise; score() stays the layer's own."""

    def forward(self, h, src, dst, rel, n_nodes):
        P = node_bases(self, h)
        hs, hd = edge_messages(self, P, src, rel), edge_messages(self, P, dst, rel)
        alpha = l2.seg_softmax(self.score(hd, hs, rel), dst, n_nodes)
        self.alpha = alpha.detach()
        agg = torch.zeros(n_nodes, self.dim, device=h.device, dtype=h.dtype)
        agg.index_add_(0, dst, alpha.unsqueeze(-1) * hs)
        return F.relu(self.self_loop(h) + agg)


class EdgewiseSHARELayer(_EdgewiseAttention, l2.SHARELayer):
    pass


class EdgewiseRGATLayer(_EdgewiseAttention, l2.RGATLayer):
    pass


class EdgewiseRGCNLayer(l2.RGCNLayer):
    def forward(self, h, src, dst, rel, n_nodes):
        hs = edge_messages(self, node_bases(self, h), src, rel)
        # |N_r(i)| per edge, counted over the (node, relation) pairs that occur, not over all n x R pairs
        _, pair, count = torch.unique(dst * self.n_rel + rel, return_inverse=True, return_counts=True)
        agg = torch.zeros(n_nodes, self.dim, device=h.device, dtype=h.dtype)
        agg.index_add_(0, dst, hs / count[pair].to(h.dtype).unsqueeze(-1))
        return F.relu(self.self_loop(h) + agg)


EDGEWISE = {"share": EdgewiseSHARELayer, "rgcn": EdgewiseRGCNLayer, "rgat": EdgewiseRGATLayer}


def build(kind, feats, edge_types, **kw):
    """models.build, then the same layers with the edge-wise forward. Same random draws, same parameters."""
    model = dense_build(kind, feats, edge_types, **kw)
    if kind in EDGEWISE:
        for layer in model.layers:
            assert type(layer) is l2.LAYERS[kind]
            layer.__class__ = EDGEWISE[kind]
    return model


@contextmanager
def edgewise_layers():
    """train.fit builds its model with build() above while this is open."""
    from . import train

    old, train.build = train.build, build
    try:
        yield
    finally:
        train.build = old
