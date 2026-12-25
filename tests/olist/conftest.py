"""Shared Olist fixtures. The database is built with the lock closed: no outcome of a test order is loaded."""
from types import SimpleNamespace

import pytest

from spatial import olist_data as D
from spatial.features import build_features
from spatial.graph import build_graph


@pytest.fixture(scope="session")
def ctx():
    if not D.data_dir().is_dir():
        pytest.skip("Olist data not present")
    raw = D.read_raw()
    db = D.build_database(raw)
    ds = D.load_dataset()
    return SimpleNamespace(raw=raw, db=db, g=build_graph(db), feats=build_features(db, D.VAL_START),
                           tasks={n: D.load_task(ds, n) for n in D.OLIST_TASKS})
