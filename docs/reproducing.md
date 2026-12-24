# Reproducing the results

## Use the tags, not the head of `testing`

A locked runner refuses to start unless all of these hold ([addendum.md](../prereg/addendum.md) §2, [addendum_sweep.md](../prereg/addendum_sweep.md) §2):
- the lock file holds the sha256 of its committed addendum;
- the git tree is clean;
- `git diff --name-only <code commit>..HEAD` lists only paths under `prereg/`.

The head of `testing` changes paths outside `prereg/`, so the runners refuse it. Rerun from the tags:

| Phase | Tag | Tagged commit | Pinned code commit |
|---|---|---|---|
| Stage A | `stageA-locked` | `da09ef4` | `c40d771` |
| Basis sweep | `sweep-locked` | `74b6569` | `5ccdb95` |

`pre-restructure` marks the last commit before files were moved into phase folders. At all three tags, reports and scripts are at their old paths ([path-map.md](path-map.md)). The tags are local until they are pushed.

**The analysis modules do not apply the start rule.** `spatial.analysis` and `spatial.sweep_analysis` check only the lock. On the head of `testing` they would read test labels and overwrite the committed reports. Run them from the tags as well.

## Environment

Python 3.11.15, CPU only ([env.md](../reports/common/env.md)). The `spatial` package is not installed, so commands need `PYTHONPATH=src`.

## Stage A (190 fits)

The original run took about 9.75 h ([stageA_run_notes.md](../reports/01-stage-a-rel-trial/stageA_run_notes.md)).

```
git worktree add --detach ../SHARE-stageA stageA-locked
cd ../SHARE-stageA
python3.11 -m venv .venv && .venv/bin/pip install -r requirements.lock
PYTHONPATH=src .venv/bin/python -m spatial.runner --list          # print the design, run nothing
PYTHONPATH=src caffeinate -i .venv/bin/python -m spatial.runner   # run or resume all fits into runs/stageA/
PYTHONPATH=src .venv/bin/python -m spatial.analysis               # writes reports/stageA_results.md and .json
```

A separate worktree starts with an empty `runs/`. In a folder that already holds the records, the runner skips every finished fit.

## Basis-count sweep (100 new fits)

The sweep reuses the Stage A SHARE records, and its reproduction gate compares against one of them. `runs/` is not in git, so copy or regenerate `runs/stageA/` first, including the prediction files.

```
git worktree add --detach ../SHARE-sweep sweep-locked
cd ../SHARE-sweep
python3.11 -m venv .venv && .venv/bin/pip install -r requirements.lock
mkdir -p runs && cp -R <folder with Stage A runs>/runs/stageA runs/
PYTHONPATH=src caffeinate -i .venv/bin/python -m spatial.sweep_runner --part 1
PYTHONPATH=src .venv/bin/python -m spatial.sweep_analysis --task study-outcome
PYTHONPATH=src caffeinate -i .venv/bin/python -m spatial.sweep_runner --part 2
PYTHONPATH=src .venv/bin/python -m spatial.sweep_analysis --task study-adverse
```

The first analysis writes report files into the worktree, and the runner refuses an unclean tree. Move those files out of the worktree before starting Part 2.

## Tests

```
.venv/bin/python -m pytest tests
```

The lock files are written by the study owner, never by code.
