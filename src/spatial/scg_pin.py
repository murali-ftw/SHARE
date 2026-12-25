"""Data pin for SCG (as spatial.aw_pin): docs/06-supplygraph/data.sha256 lists the sha256 of every CSV under
$SCG_DATA. run_scg.py refuses to start, in the parent and in every fit process, if a pinned file is missing or
differs, or if an unlisted CSV is present. Bytes are hashed; no table is parsed and no label is read.

    PYTHONPATH=src .venv/bin/python -m spatial.scg_pin write    # (re)writes the manifest
    PYTHONPATH=src .venv/bin/python -m spatial.scg_pin check
"""
from __future__ import annotations

import sys
from pathlib import Path

from .aw_pin import DataMismatch, read, sha256
from .scg_data import data_dir

REPO = Path(__file__).resolve().parents[2]
MANIFEST = REPO / "docs" / "06-supplygraph" / "data.sha256"
HEADER = ("# sha256 of the SupplyGraph (SCG) inputs, paths relative to $SCG_DATA (default "
          "/Users/muralik/Documents/Programs/SHARE3/data/scg/raw). Written by spatial.scg_pin; checked by "
          "scripts/06-supplygraph/run_scg.py before any data is read.")


def pinned_files(root: Path) -> list[str]:
    return sorted(p.relative_to(root).as_posix() for p in Path(root).rglob("*.csv"))


def write(root: Path, manifest: Path = MANIFEST) -> dict[str, str]:
    h = {r: sha256(Path(root) / r) for r in pinned_files(root)}
    Path(manifest).write_text(HEADER + "\n" + "".join(f"{v}  {k}\n" for k, v in h.items()))
    return h


def check(root: Path | None = None, manifest: Path = MANIFEST) -> int:
    root = data_dir() if root is None else Path(root)
    if not Path(manifest).is_file():
        raise DataMismatch(f"data manifest missing: {manifest}")
    want = read(manifest)
    if not want:
        raise DataMismatch(f"data manifest is empty: {manifest}")
    problems = [f"missing {r}" if not (root / r).is_file() else f"sha256 differs: {r}"
                for r, d in want.items() if not (root / r).is_file() or sha256(root / r) != d]
    problems += [f"not in manifest: {r}" for r in pinned_files(root) if r not in want]
    if problems:
        raise DataMismatch(f"data under {root} does not match {Path(manifest).name}: " + "; ".join(problems[:10]))
    return len(want)


if __name__ == "__main__":
    if sys.argv[1:] == ["write"]:
        print(f"wrote {len(write(data_dir()))} hashes to {MANIFEST}")
    else:
        print(f"ok: {check()} files match {MANIFEST}")
