"""Spatial-SHARE Stage A package.

LightGBM and torch must never be loaded in the same process on this Mac: each ships its own
OpenMP runtime, and with both loaded torch ops (deterministic mode) and LightGBM training
segfault, in either import order (reports/01-stage-a-rel-trial/feasibility.md). Graph-model fits (spatial.train)
load torch only; baseline fits (spatial.baselines) load LightGBM only. Both check this.
"""
import sys


def assert_not_loaded(module: str, here: str) -> None:
    if module in sys.modules:
        raise RuntimeError(f"{here}: {module} is already loaded in this process; "
                           "LightGBM and torch must run in separate processes (OpenMP clash)")
