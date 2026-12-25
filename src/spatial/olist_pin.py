"""Data pin for Olist (as spatial.aw_pin): docs/07-olist/data.sha256 lists the sha256 of the 9 CSVs in $OLIST_DATA.
Every fit (spatial.olist_fit, spatial.olist_lgbm) refuses to start if a pinned file is missing or differs, or if an
unlisted CSV is present. Bytes are hashed; nothing is parsed.

    PYTHONPATH=src .venv/bin/python -m spatial.olist_pin write    # (re)writes the manifest
    PYTHONPATH=src .venv/bin/python -m spatial.olist_pin check
"""
from __future__ import annotations

import sys
from pathlib import Path

from . import scg_pin
from .aw_pin import sha256
from .olist_data import data_dir

MANIFEST = Path(__file__).resolve().parents[2] / "docs" / "07-olist" / "data.sha256"
HEADER = ("# sha256 of the Olist inputs, paths relative to $OLIST_DATA (default ~/Documents/Programs/SHARE3/data/olist/raw). "
          "Written by spatial.olist_pin; checked before any Olist fit reads data.")


def write(root: Path, manifest: Path = MANIFEST) -> dict[str, str]:
    h = {r: sha256(Path(root) / r) for r in scg_pin.pinned_files(root)}
    Path(manifest).write_text(HEADER + "\n" + "".join(f"{v}  {k}\n" for k, v in h.items()))
    return h


def check(root: Path | None = None, manifest: Path = MANIFEST) -> int:
    """Number of files checked; raises spatial.aw_pin.DataMismatch."""
    return scg_pin.check(data_dir() if root is None else root, manifest)


if __name__ == "__main__":
    if sys.argv[1:] == ["write"]:
        print(f"wrote {len(write(data_dir()))} hashes to {MANIFEST}")
    else:
        print(f"ok: {check()} files match {MANIFEST}")
