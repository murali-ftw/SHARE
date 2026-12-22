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
