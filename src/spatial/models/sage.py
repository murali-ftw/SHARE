"""sage encoder: thin adapter over the ported layer (see common.py and PORTS.md)."""
from .common import GraphModel


def build(feats, edge_types, **kw) -> GraphModel:
    return GraphModel("sage", feats, edge_types, **kw)
