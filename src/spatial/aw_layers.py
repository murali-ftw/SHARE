"""Edge-wise forward for the ported SHARE / RGCN / RGAT layers (AdventureWorks; ports/tshare_l2.py is not edited).

The ported layers compute Hr = einsum("nd,rde->rne", h, W_r) for EVERY relation r and EVERY node, then gather
Hr[rel, src] and Hr[rel, dst]. That costs n_rel x N x dim floats and n_rel x N x dim^2 flops per layer, however
few edges each relation has. With 72 directed edge types in AdventureWorks, a P batch (512 product seeds, about
1.26M sampled nodes at fanout [10, 10, 10]) needs a 72 x 1.26M x 64 float32 tensor (about 23 GB) per layer.

Here each edge's message is computed only for its own relation: for each relation present in the batch,
hs = h[src_r] @ W_r and (SHARE / RGAT attention) hd = h[dst_r] @ W_r. The function computed is identical:
same parameters, same initialisation (the classes only override forward), same attention, softmax and
aggregation; outputs and gradients equal the ported ones up to float rounding (tests/aw/test_aw_layers.py).
GAT and SAGE have one relation, so their ported forward is already edge-proportional and is kept.

install() swaps the classes in the loaded port's LAYERS table; spatial.models.common.GraphModel looks the class
up there at build time. Call it only in torch processes (scripts/04-adventureworks/aw_fit.py, aw_probe.py).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .ports import load_tshare_l2

l2 = load_tshare_l2()
PORTED = dict(l2.LAYERS)


def per_edge_messages(h: torch.Tensor, W: torch.Tensor, src: torch.Tensor, dst: torch.Tensor, rel: torch.Tensor,
                      need_dst: bool):
    """-> (W_rel[e] h[src[e]], W_rel[e] h[dst[e]] or None), one row per edge, in edge order."""
    E, d = src.shape[0], W.shape[2]
    if E == 0:
        z = h.new_zeros(0, d) + 0 * W.sum()
        return z, (z if need_dst else None)
    order = torch.argsort(rel, stable=True)
    present, counts = torch.unique_consecutive(rel[order], return_counts=True)
    hs_parts, hd_parts, start = [], [], 0
    for r, c in zip(present.tolist(), counts.tolist()):
        e = order[start:start + c]
        start += c
        hs_parts.append(h[src[e]] @ W[r])
        if need_dst:
            hd_parts.append(h[dst[e]] @ W[r])
    inv = torch.empty_like(order)
    inv[order] = torch.arange(E, device=order.device)
    hs = torch.cat(hs_parts)[inv]
    hd = torch.cat(hd_parts)[inv] if need_dst else None
    return hs, hd


def _share_forward(self, h, src, dst, rel, n_nodes):
    W = self.rel_weights()
    hs, hd = per_edge_messages(h, W, src, dst, rel, need_dst=True)
    alpha = l2.seg_softmax(self.score(hd, hs, rel), dst, n_nodes)
    self.alpha = alpha.detach()
    agg = torch.zeros(n_nodes, self.dim, device=h.device, dtype=h.dtype)
    agg.index_add_(0, dst, alpha.unsqueeze(-1) * hs)
    return F.relu(self.self_loop(h) + agg)


class SHARELayerEdgewise(l2.SHARELayer):
    forward = _share_forward


class RGATLayerEdgewise(l2.RGATLayer):
    forward = _share_forward  # RGAT differs from SHARE only in score(), which is inherited


class RGCNLayerEdgewise(l2.RGCNLayer):
    def forward(self, h, src, dst, rel, n_nodes):
        W = self.rel_weights()
        hs, _ = per_edge_messages(h, W, src, dst, rel, need_dst=False)
        key = dst * self.n_rel + rel
        cnt = torch.zeros(n_nodes * self.n_rel, device=h.device, dtype=h.dtype)
        cnt.index_add_(0, key, torch.ones_like(hs[:, 0]))
        agg = torch.zeros(n_nodes, self.dim, device=h.device, dtype=h.dtype)
        agg.index_add_(0, dst, hs / cnt[key].unsqueeze(-1))
        return F.relu(self.self_loop(h) + agg)


EDGEWISE = {"share": SHARELayerEdgewise, "rgat": RGATLayerEdgewise, "rgcn": RGCNLayerEdgewise}


def install(kind: str = "edgewise"):
    """kind 'edgewise' (default for AW) or 'ported' (restores the original classes)."""
    if kind not in ("edgewise", "ported"):
        raise ValueError(kind)
    l2.LAYERS.update(PORTED)
    if kind == "edgewise":
        l2.LAYERS.update(EDGEWISE)
    return kind
