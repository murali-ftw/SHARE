"""Stage A runner (Phase 8). Runs the design fixed in prereg/addendum.md, one fit per process.

    caffeinate -i .venv/bin/python -m spatial.runner            # run (or resume) every fit
    .venv/bin/python -m spatial.runner --list                   # print the design, run nothing

Refuses to start, and every fit process refuses again before it reads any data, unless:
  1. the test lock holds (spatial.lock.check_unlocked: prereg/addendum.md committed, its sha256
     the first token of prereg/LOCK);
  2. `git status --porcelain` is empty for the whole tree (ignored paths such as runs/ excepted);
  3. prereg/addendum.md has a line `Code commit: <40-hex sha>` naming a commit X that is an
     ancestor of HEAD, and `git diff --name-only X..HEAD` lists only paths under prereg/.
Every record stores HEAD (`git_commit`), X (`code_commit`) and the addendum's sha256.

Resumable: a fit whose record exists in runs/stageA/ is skipped. Records are written to a
temporary file and renamed, so a crash never leaves a partial record. A fit that fails stops the
run (stop rule) and is logged in runs/stageA/failures.jsonl with its exit code and stderr tail;
rerunning the runner retries it with the same configuration.

This module imports neither torch nor LightGBM; a fit process imports only the one it needs
(the two crash in one process on this machine, see spatial/__init__.py).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import resource
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "runs" / "stageA"

# ---- the design (prereg/addendum.md sections 5, 7 to 11) ----
TASKS = ("study-outcome", "study-adverse")
DEPTH = 3
SEEDS = tuple(range(10))
GLOBAL_SHUFFLE_SEEDS = tuple(range(5))
GRAPH_ARMS = (("share", "real"), ("rgcn", "real"), ("rgat", "real"), ("gat", "real"), ("sage", "real"),
              ("share", "shuffled_cohort"), ("share", "none"))
GLOBAL_ARM = ("share", "shuffled_global")
LGBM_ARMS = (("lgbm_snapshot", "tabular"), ("lgbm_snapshot_agg", "tabular"))
MIN_FREE_DISK_GB = 30.0
EXIT_MEMORY_STOP = 3
EXIT_REFUSED = 4

CODE_COMMIT_RE = re.compile(r"^Code commit: ([0-9a-f]{40})\s*$", re.M)


@dataclass(frozen=True)
class Fit:
    task: str
    model: str
    mode: str
    seed: int

    @property
    def key(self) -> str:
        return f"{self.task}__{self.model}__{self.mode}__s{self.seed}"

    @property
    def is_lgbm(self) -> bool:
        return self.model.startswith("lgbm_")

    @classmethod
    def from_key(cls, key: str) -> "Fit":
        task, model, mode, s = key.split("__")
        return cls(task, model, mode, int(s[1:]))


def design() -> list[Fit]:
    """Seed-major order (all arms of seed 0 first), LightGBM fits before graph fits of a seed."""
    fits = []
    for seed in SEEDS:
        for task in TASKS:
            fits += [Fit(task, m, mode, seed) for m, mode in LGBM_ARMS]
            fits += [Fit(task, m, mode, seed) for m, mode in GRAPH_ARMS]
            if seed in GLOBAL_SHUFFLE_SEEDS:
                fits.append(Fit(task, *GLOBAL_ARM, seed))
    return fits


# ---- start conditions ----
class RunRefused(RuntimeError):
    pass


def _git(root: Path, *args) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True)


def preflight(root: Path = REPO, spec=None) -> dict:
    """Check every start condition; return HEAD, the pinned code commit X and the addendum sha256.
    Raises spatial.lock.TestSplitLocked or RunRefused. `spec` names the experiment's lock (default Stage A)."""
    from . import lock

    root = Path(root)
    spec = spec or lock.STAGE_A
    digest = lock.check_unlocked(root, spec)
    st = _git(root, "status", "--porcelain")
    if st.returncode != 0:
        raise RunRefused(f"git status failed: {st.stderr.strip()}")
    if st.stdout.strip():
        raise RunRefused("working tree is not clean (git status --porcelain):\n" + st.stdout.rstrip())
    m = CODE_COMMIT_RE.findall((root / spec.addendum).read_text())
    if len(m) != 1:
        raise RunRefused(f"{spec.addendum} must contain exactly one line 'Code commit: <40-hex sha>'"
                         f" (found {len(m)})")
    x = m[0]
    if _git(root, "cat-file", "-e", f"{x}^{{commit}}").returncode != 0:
        raise RunRefused(f"code commit {x} does not exist in this repository")
    if _git(root, "merge-base", "--is-ancestor", x, "HEAD").returncode != 0:
        raise RunRefused(f"code commit {x} is not an ancestor of HEAD")
    diff = _git(root, "diff", "--name-only", f"{x}..HEAD")
    if diff.returncode != 0:
        raise RunRefused(f"git diff failed: {diff.stderr.strip()}")
    outside = [p for p in diff.stdout.splitlines() if p and not p.startswith("prereg/")]
    if outside:
        raise RunRefused(f"HEAD differs from code commit {x} outside prereg/: {outside}")
    head = _git(root, "rev-parse", "HEAD").stdout.strip()
    return dict(git_commit=head, code_commit=x, addendum_sha256=digest)


def free_disk_gb(path: Path) -> float:
    return shutil.disk_usage(path).free / 2**30


# ---- one fit (runs in its own process) ----
def _versions() -> dict:
    from importlib.metadata import PackageNotFoundError, version

    out = dict(python=platform.python_version(), platform=platform.platform())
    for p in ("torch", "numpy", "pandas", "relbench", "torch_geometric", "lightgbm"):
        try:
            out[p] = version(p)
        except PackageNotFoundError:
            out[p] = None
    return out


def _peak_rss_gb() -> float:
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 2**30 if sys.platform == "darwin" else r / 2**20  # bytes on macOS, KiB on Linux


def fit_graph(fit: Fit, pred_path: Path) -> dict:
    from .train import depth_settings, fit as train_fit

    return train_fit(fit.task, fit.model, fit.mode, fit.seed, settings=depth_settings(DEPTH), with_test=True,
                     log=lambda s: print(s, file=sys.stderr, flush=True), pred_path=pred_path)


def fit_lgbm(fit: Fit, pred_path: Path) -> dict:
    import numpy as np

    from . import baselines as B
    from . import lock
    from .data import (evaluate_split, evaluate_test_split, labels, load_dataset, load_task, official_metric,
                       seed_arrays, test_seed_arrays)
    from .features import build_features
    from .graph import build_graph

    t0 = time.time()
    with_agg = fit.model == "lgbm_snapshot_agg"
    ds = load_dataset()
    task = load_task(ds, fit.task)
    db = task.get_db()
    g = build_graph(db)
    feats = build_features(db, ds.val_timestamp)
    agg = B.NeighbourAggregator(g, feats, task.entity_table) if with_agg else None
    ids_tr, t_tr, df_tr = seed_arrays(g, task, "train")
    ids_va, t_va, df_va = seed_arrays(g, task, "val")
    X_tr = B.design_matrix(g, feats, task.entity_table, ids_tr, t_tr, with_agg, agg)
    X_va = B.design_matrix(g, feats, task.entity_table, ids_va, t_va, with_agg, agg)
    bst = B.fit_lightgbm(task.task_type.value, X_tr, labels(task, df_tr), X_va, labels(task, df_va), seed=fit.seed)
    metric = official_metric(task)
    p_va = bst.predict(X_va, num_iteration=bst.best_iteration)
    rec = dict(task=fit.task, model=fit.model, mode=fit.mode, seed=fit.seed, metric=metric,
               settings=dict(params=dict(B.LGB_PARAMS, seed=fit.seed), num_boost_round=B.NUM_BOOST_ROUND,
                             early_stopping_rounds=B.EARLY_STOPPING_ROUNDS, with_aggregates=with_agg),
               versions=_versions(), best_iteration=bst.best_iteration, n_features=int(X_tr.shape[1]),
               val_metric=evaluate_split(task, p_va, "val")[metric])
    ids_te, t_te, _ = test_seed_arrays(g, task)
    X_te = B.design_matrix(g, feats, task.entity_table, ids_te, t_te, with_agg, agg)
    p_te = bst.predict(X_te, num_iteration=bst.best_iteration)
    rec["test_metric"] = evaluate_test_split(task, p_te)[metric]
    rec["addendum_sha256"] = lock.check_unlocked()
    np.savez(pred_path, val_ids=ids_va, val_t=t_va, val_pred=p_va, test_ids=ids_te, test_t=t_te, test_pred=p_te)
    rec["predictions_file"] = str(pred_path)
    rec["seconds_total"] = round(time.time() - t0, 2)
    rec["peak_rss_gb"] = round(_peak_rss_gb(), 3)
    return rec


def config_hash(fit: Fit, settings) -> str:
    cfg = dict(task=fit.task, model=fit.model, mode=fit.mode, seed=fit.seed, settings=settings)
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:16]


def run_one(fit: Fit, out: Path = OUT, root: Path = REPO, fitters: dict | None = None) -> dict:
    """Run one fit in this process and write its record. Re-checks every start condition first."""
    pre = preflight(root)
    fitters = fitters or dict(graph=fit_graph, lgbm=fit_lgbm)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rec = fitters["lgbm" if fit.is_lgbm else "graph"](fit, out / f"{fit.key}.npz")
    rec.update(pre)  # HEAD, code commit X and addendum sha256 from the checked state
    rec["config_hash"] = config_hash(fit, rec.get("settings"))
    rec["fit_key"] = fit.key
    tmp = out / f".{fit.key}.json.tmp"
    tmp.write_text(json.dumps(rec, indent=1, default=float))
    os.replace(tmp, out / f"{fit.key}.json")
    return rec


# ---- the loop (parent process) ----
def _spawn(fit: Fit, out: Path) -> subprocess.CompletedProcess:
    cmd = [sys.executable, "-m", "spatial.runner", "--one", fit.key, "--out", str(out)]
    if shutil.which("caffeinate"):
        cmd = ["caffeinate", "-i", *cmd]
    env = dict(os.environ, PYTHONPATH=str(REPO / "src"))
    return subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=str(REPO))


def run_all(out: Path = OUT, root: Path = REPO, fits: list[Fit] | None = None, spawn=_spawn, log=print) -> int:
    """Run every fit without a record. Returns 0 when all are done, nonzero when it stopped."""
    out = Path(out)
    preflight(root)
    fits = design() if fits is None else fits
    out.mkdir(parents=True, exist_ok=True)
    todo = [f for f in fits if not (out / f"{f.key}.json").exists()]
    log(f"{len(fits) - len(todo)} of {len(fits)} fits already have records; {len(todo)} to run")
    spent = []
    for i, f in enumerate(todo):
        if free_disk_gb(out) < MIN_FREE_DISK_GB:
            log(f"STOP: free disk {free_disk_gb(out):.1f} GB < {MIN_FREE_DISK_GB} GB")
            return 2
        t0 = time.time()
        r = spawn(f, out)
        spent.append(time.time() - t0)
        if r.returncode != 0 or not (out / f"{f.key}.json").exists():
            why = {EXIT_MEMORY_STOP: "memory stop rule (> 20 GB)", EXIT_REFUSED: "start conditions failed"}.get(
                r.returncode, "fit failed")
            with open(out / "failures.jsonl", "a") as fh:
                fh.write(json.dumps(dict(fit=f.key, returncode=r.returncode, reason=why, time=time.time(),
                                         stderr_tail=(r.stderr or "")[-4000:])) + "\n")
            log(f"STOP: {f.key}: {why} (exit {r.returncode}); see {out / 'failures.jsonl'}")
            return 1
        done = len(fits) - len(todo) + i + 1
        eta = sum(spent) / len(spent) * (len(todo) - i - 1) / 3600
        log(f"[{done}/{len(fits)}] {f.key} done in {spent[-1]:.0f} s; remaining about {eta:.1f} h "
            f"(mean of this session's fits)")
    log("ALL_DONE")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--one", help="run one fit (by key) in this process")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--list", action="store_true", help="print the design and exit")
    a = ap.parse_args(argv)
    if a.list:
        for f in design():
            print(f.key)
        return 0
    from .lock import TestSplitLocked

    try:
        if a.one:
            try:
                run_one(Fit.from_key(a.one), Path(a.out))
            except MemoryError as e:
                print(f"MemoryError: {e}", file=sys.stderr)
                return EXIT_MEMORY_STOP
            return 0
        return run_all(Path(a.out), log=lambda s: print(s, flush=True))
    except (TestSplitLocked, RunRefused) as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return EXIT_REFUSED


if __name__ == "__main__":
    sys.exit(main())
