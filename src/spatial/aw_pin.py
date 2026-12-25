"""Data pinning for the AdventureWorks run (prereg/addendum_aw section 3).

docs/04-adventureworks/data.sha256 lists the sha256 of, relative to $SHARE2_DATA:
  - bak/AdventureWorks2014.bak (if present when the manifest was written),
  - every *.parquet under adventureworks_bak/ (the 71 tables and _foreign_keys.parquet),
  - labels/{D,R,A,P}.parquet.
`run_aw.py` refuses to start (parent and every fit process) if any pinned file is missing or differs, or if a
parquet file is present under adventureworks_bak/ or labels/ that the manifest does not list.

Hashing reads file bytes only; no table is parsed and no label is read.

    PYTHONPATH=src .venv/bin/python -m spatial.aw_pin write    # (re)writes the manifest; done once, 2026-12-25
    PYTHONPATH=src .venv/bin/python -m spatial.aw_pin check
"""
from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
MANIFEST = REPO / "docs" / "04-adventureworks" / "data.sha256"
BAK = "bak/AdventureWorks2014.bak"
HEADER = ("# sha256 of the AdventureWorks inputs, paths relative to $SHARE2_DATA "
          "(default /Users/muralik/Documents/Programs/SHARE2/data). Written by spatial.aw_pin; "
          "checked by scripts/04-adventureworks/run_aw.py before any data is read.")


class DataMismatch(RuntimeError):
    pass


def data_dir() -> Path:
    return Path(os.environ.get("SHARE2_DATA", "/Users/muralik/Documents/Programs/SHARE2/data"))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def pinned_files(root: Path) -> list[str]:
    """Relative paths covered by the pin, sorted."""
    root = Path(root)
    rel = [p.relative_to(root).as_posix() for sub in ("adventureworks_bak", "labels")
           for p in (root / sub).rglob("*.parquet")]
    if (root / BAK).is_file():
        rel.append(BAK)
    return sorted(rel)


def compute(root: Path) -> dict[str, str]:
    return {r: sha256(Path(root) / r) for r in pinned_files(root)}


def write(root: Path, manifest: Path = MANIFEST) -> dict[str, str]:
    h = compute(root)
    manifest.write_text(HEADER + "\n" + "".join(f"{v}  {k}\n" for k, v in h.items()))
    return h


def read(manifest: Path = MANIFEST) -> dict[str, str]:
    out = {}
    for line in Path(manifest).read_text().splitlines():
        if line.strip() and not line.startswith("#"):
            digest, rel = line.split(None, 1)
            out[rel.strip()] = digest
    return out


def check(root: Path | None = None, manifest: Path = MANIFEST) -> int:
    """Raise DataMismatch unless every pinned file exists with its pinned hash and no unlisted parquet is present.
    Returns the number of files checked."""
    root = data_dir() if root is None else Path(root)
    if not Path(manifest).is_file():
        raise DataMismatch(f"data manifest missing: {manifest}")
    want = read(manifest)
    if not want:
        raise DataMismatch(f"data manifest is empty: {manifest}")
    problems = []
    for rel, digest in want.items():
        p = root / rel
        if not p.is_file():
            problems.append(f"missing {rel}")
        elif sha256(p) != digest:
            problems.append(f"sha256 differs: {rel}")
    extra = [r for r in pinned_files(root) if r not in want]
    problems += [f"not in manifest: {r}" for r in extra]
    if problems:
        raise DataMismatch(f"data under {root} does not match {Path(manifest).name}: " + "; ".join(problems[:10])
                           + (f" (+{len(problems) - 10} more)" if len(problems) > 10 else ""))
    return len(want)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "check"
    if cmd == "write":
        print(f"wrote {len(write(data_dir()))} hashes to {MANIFEST}")
    else:
        print(f"ok: {check()} files match {MANIFEST}")
