"""Code version of a run record: {git_commit, tree_state}. No torch here (the LightGBM fits use it too).

1. <root>/.git exists: HEAD, with "-dirty" appended when src/ has uncommitted changes to tracked files.
2. No .git (the GPU machine gets the code by rsync without it): <root>/COMMIT, line 1 the 40-character commit
   hash, line 2 "clean" or "dirty".
3. Otherwise "unknown" for both, with a warning on stderr (a batch sends it to the fit's log).
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def _unknown(why: str) -> dict:
    print(f"WARNING: code version unknown: {why}", file=sys.stderr, flush=True)
    return dict(git_commit="unknown", tree_state="unknown")


def code_version(root: Path = REPO) -> dict:
    root = Path(root)
    if (root / ".git").exists():
        r = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True)
        if r.returncode != 0:
            return _unknown(f"git cannot read {root / '.git'}: {r.stderr.strip()}")
        dirty = subprocess.run(["git", "-C", str(root), "diff", "--quiet", "HEAD", "--", "src"]).returncode != 0
        return dict(git_commit=r.stdout.strip() + ("-dirty" if dirty else ""), tree_state="dirty" if dirty else "clean")
    f = root / "COMMIT"
    if not f.exists():
        return _unknown(f"no .git and no COMMIT file in {root}")
    lines = [s.strip() for s in f.read_text().splitlines()]
    if len(lines) < 2 or not re.fullmatch(r"[0-9a-f]{40}", lines[0]) or lines[1] not in ("clean", "dirty"):
        return _unknown(f"{f} must hold a 40-character commit hash on line 1 and clean or dirty on line 2")
    return dict(git_commit=lines[0], tree_state=lines[1])
