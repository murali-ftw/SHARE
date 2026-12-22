"""Verbatim copies of validated source files (see PORTS.md) and loaders for them.

The copied files are never edited. These loaders supply the module names the copies import
from their home repositories.
"""
from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

_HERE = Path(__file__).parent


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _m5_stand_in() -> types.ModuleType:
    m = types.ModuleType("m5")
    m.__doc__ = "Stand-in for Temporal-SHARE's M5 data module; nothing here may use it."

    def __getattr__(attr):
        if attr.startswith("__"):
            raise AttributeError(attr)
        raise RuntimeError(f"m5.{attr} used: the M5 data module is not part of this study")

    m.__getattr__ = __getattr__
    return m


def load_tshare_l2():
    name = "spatial_ports_tshare_l2"
    if name in sys.modules:
        return sys.modules[name]
    prev = sys.modules.get("m5")
    sys.modules["m5"] = _m5_stand_in()
    try:
        return _load(_HERE / "tshare_l2.py", name)
    finally:
        if prev is None:
            del sys.modules["m5"]
        else:
            sys.modules["m5"] = prev


def load_hades():
    """-> (share module, graph_control module) from HADES_v4 at f6a2200."""
    share = sys.modules.get("spatial_ports_hades_share") or _load(_HERE / "hades_share.py", "spatial_ports_hades_share")
    prev = sys.modules.get("share")
    sys.modules["share"] = share
    try:
        gc = sys.modules.get("spatial_ports_hades_graph_control") or _load(
            _HERE / "hades_graph_control.py", "spatial_ports_hades_graph_control")
    finally:
        if prev is None:
            del sys.modules["share"]
        else:
            sys.modules["share"] = prev
    return share, gc
