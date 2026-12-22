import numpy as np
import pandas as pd
from relbench.base import Table

from spatial.features import VOCAB_CAP, fit_table, transform_table, age_feature

D = pd.Timestamp


def test_feature_rules():
    n = 400
    df = pd.DataFrame({
        "id": range(n), "fk": range(n),
        "num": [1.0, 2.0, np.nan, 3.0] * 100,
        "cat": (["x", "y", None, "z"] * 100),
        "text": [f"free text {i}" for i in range(n)],
        "wide": [f"v{i % 120}" for i in range(n)],  # 120 distinct in 300 train rows
        "empty": [None] * n,
        "t": [D("2001-01-01")] * 300 + [D("2021-01-01")] * 100,
    })
    df.loc[300:, "num"] = 1000.0  # val-period rows must not change train statistics
    tf = fit_table("T", Table(df, {"fk": "P"}, "id", "t"), D("2020-01-01"))
    assert tf.num_cols == ["num"] and tf.cat_cols == ["cat", "wide"]
    assert tf.dropped_text == ["text"] and tf.dropped_empty == ["empty"]
    assert np.isclose(tf.num_mean["num"], 2.0)
    assert len(tf.vocab["wide"]) == VOCAB_CAP
    transform_table(tf, Table(df, {"fk": "P"}, "id", "t"))
    assert tf.x_num.shape == (n, 2) and tf.num_dim == 3
    assert tf.x_num[2, 0] == 0 and tf.x_num[2, 1] == 1  # imputed + flagged
    assert tf.x_num[350, 0] == 10.0  # clipped
    assert tf.x_cat[2, 0] == 0  # missing code
    assert set(tf.x_cat[:, 1]) - {1} <= set(range(2, VOCAB_CAP + 2)) and (tf.x_cat[:, 1] == 1).any()


def test_age():
    a = age_feature(np.array([0]), np.array([int(365.25 * 24 * 3600 * 10)]))
    assert np.isclose(a[0], 1.0)
