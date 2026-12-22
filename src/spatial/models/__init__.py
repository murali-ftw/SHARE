"""Model adapters: build(kind, feats, edge_types) -> GraphModel."""
from . import gat, rgat, rgcn, sage, share
from .common import KINDS, GraphModel, n_params

BUILDERS = {"share": share.build, "rgcn": rgcn.build, "rgat": rgat.build, "gat": gat.build, "sage": sage.build}


def build(kind, feats, edge_types, **kw) -> GraphModel:
    return BUILDERS[kind](feats, edge_types, **kw)
