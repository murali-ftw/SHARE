"""Load rel-trial through RelBench 3.1.0 and describe its schema and tasks.

API names below were read from the installed package (relbench/load.py), not assumed:
    relbench.load_dataset(spec) -> RelBenchDataset
    ds.get_db(upto_test_timestamp=True) -> Database (table_dict of Table)
    ds.get_task_names(), ds.load_task(name)
    task.get_table(split) -> Table  (split "test" has the target column masked by default)
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

DATASET_SPEC = "stanford-star/relbench-v1/rel-trial"


def load_dataset(spec: str = DATASET_SPEC):
    import relbench

    return relbench.load_dataset(spec)


def load_task(ds, name: str):
    """Load a task with its test paths behind the lock (spatial.lock.guard_task)."""
    from .lock import guard_task

    return guard_task(ds.load_task(name))


@dataclass
class FKey:
    child: str
    col: str
    parent: str


def foreign_keys(db) -> list[FKey]:
    out = []
    for name in sorted(db.table_dict):
        t = db.table_dict[name]
        for col, parent in sorted(t.fkey_col_to_pkey_table.items()):
            out.append(FKey(name, col, parent))
    return out


def edge_types(fkeys: list[FKey]) -> list[tuple[str, str, str]]:
    """One forward and one reverse directed edge type per foreign key."""
    out = []
    for fk in fkeys:
        out.append((fk.child, f"f2p_{fk.col}", fk.parent))
        out.append((fk.parent, f"rev_f2p_{fk.col}", fk.child))
    return out


def multi_fk_pairs(fkeys: list[FKey]) -> dict[tuple[str, str], int]:
    """Unordered table pairs linked by more than one foreign key."""
    c = Counter(tuple(sorted((fk.child, fk.parent))) for fk in fkeys)
    return {k: v for k, v in c.items() if v > 1}


def link_tables(db) -> list[str]:
    """Tables with FKs to two or more different parents (candidate many-to-many link
    tables), each with its columns other than the primary key, FKs and time column."""
    out = []
    for name, t in db.table_dict.items():
        fks = t.fkey_col_to_pkey_table
        if len(set(fks.values())) < 2:
            continue
        rest = set(t.df.columns) - set(fks) - {t.pkey_col, t.time_col}
        out.append((name, sorted(rest)))
    return out


STAGE_A_TASKS = ("study-outcome", "study-adverse")  # chosen by the user after Phase 1
TIMING_ONLY_TASKS = ("site-success", "eligibilities-adult")  # Phase 6 seconds/epoch only


def seed_arrays(graph, task, split: str):
    """Node ids and int64-second times of a task split's seeds. Refuses the test split
    here; test access goes through spatial.lock (Phase 6)."""
    import numpy as np

    from .graph import to_seconds

    if split == "test":
        raise PermissionError("test split is locked; see spatial.lock")
    df = task.get_table(split).df
    ids = graph.node_index[task.entity_table].get_indexer(df[task.entity_col].to_numpy())
    if (ids < 0).any():
        raise ValueError(f"{(ids < 0).sum()} seeds not found in {task.entity_table}")
    return ids.astype(np.int64), to_seconds(df[task.time_col]), df


METRIC_DIRECTION = {"roc_auc": "higher", "nmae": "lower"}


def official_metric(task) -> str:
    names = [m.__name__ for m in task.metrics]
    assert len(names) == 1, names
    return names[0]


_TRUE, _FALSE = {"t", "true", "yes", "1"}, {"f", "false", "no", "0"}


def labels(task, df):
    """Target column as float. Binary targets stored as strings (e.g. eligibilities-adult:
    't'/'f') are mapped to 1/0; any other value raises."""
    import numpy as np

    y = df[task.target_col]
    if task.task_type.value == "binary_classification" and y.dtype == object:
        s = y.astype(str).str.lower()
        bad = ~s.isin(_TRUE | _FALSE)
        if bad.any():
            raise ValueError(f"unmapped binary labels: {sorted(s[bad].unique())[:5]}")
        return s.isin(_TRUE).to_numpy(dtype=np.float32)
    return y.to_numpy(dtype=np.float32)


def evaluate_split(task, pred, split: str) -> dict:
    """Official metric on a non-test split. RelBench's `task.evaluate` falls back to the TEST
    table when no target table is given; this always passes the table explicitly."""
    if split == "test":
        raise PermissionError("test split is locked; see spatial.lock")
    table = task.get_table(split)
    if table.df[task.target_col].dtype == object:
        import copy

        table = copy.copy(table)
        table.df = table.df.assign(**{task.target_col: labels(task, table.df)})
    return task.evaluate(pred, target_table=table)


def test_seed_arrays(graph, task, spec=None):
    """Node ids and times of the TEST seeds. Goes through spatial.lock, which raises
    TestSplitLocked unless prereg/addendum.md is committed and its sha256 is in prereg/LOCK."""
    import numpy as np

    from . import lock
    from .graph import to_seconds

    df = lock.test_table(task, spec=spec or lock.STAGE_A).df
    ids = graph.node_index[task.entity_table].get_indexer(df[task.entity_col].to_numpy())
    if (ids < 0).any():
        raise ValueError(f"{(ids < 0).sum()} test seeds not found in {task.entity_table}")
    return ids.astype(np.int64), to_seconds(df[task.time_col]), df


def evaluate_test_split(task, pred, spec=None) -> dict:
    """Official metric on the TEST split, through spatial.lock. Object-dtype binary labels are
    mapped as in evaluate_split."""
    import copy

    from . import lock

    table = lock.test_table(task, spec=spec or lock.STAGE_A)
    if table.df[task.target_col].dtype == object:
        table = copy.copy(table)
        table.df = table.df.assign(**{task.target_col: labels(task, table.df)})
    ev = getattr(task, "_unguarded_evaluate", task.evaluate)
    return ev(pred, target_table=table)
