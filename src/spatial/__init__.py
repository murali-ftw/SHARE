"""Spatial-SHARE Stage A package.

LightGBM is imported before torch: with torch loaded first, LightGBM training segfaults on
this Mac (exit 139; OpenMP runtime clash, also noted in Temporal-SHARE's l1_models.py).
"""
import lightgbm  # noqa: F401  (must precede any torch import)
