"""spatial.scg_data on the real files: counts, join by name, no look-ahead, test lock. No test-day value is read."""
import numpy as np
import pandas as pd
import pytest

from spatial import lock
from spatial import scg_data as S
from spatial.data import seed_arrays

LOCKED = not (lock.REPO / S.SCG_LOCK.lockfile).exists()


@pytest.fixture(scope="module")
def db():
    return S.get_database()


@pytest.fixture(scope="module")
def g(db):
    return S.build_graph(db)


def test_edge_counts(g):
    n = {f: 2 * len(a) for f, (a, _) in g.pairs.items()}
    assert n == {"group": 358, "subgroup": 96, "plant": 3294, "storage": 6092} and sum(n.values()) == 9840
    assert len(g.edge_types) == 8 and g.n_days == 166
    assert {et[1]: g.num_edges(et) // g.n_days for et in g.edge_types if et[1].startswith("f2p_")} == {
        "f2p_group": 179, "f2p_subgroup": 48, "f2p_plant": 1647, "f2p_storage": 3046}


def test_reverse_is_mirror_and_edges_stay_within_a_day(g):
    for fam in S.FAMILIES:
        f, r = S.edge_types(fam)
        assert np.array_equal(g.edge_src[f], g.edge_dst[r]) and np.array_equal(g.edge_dst[f], g.edge_src[r])
        for et in (f, r):
            assert np.array_equal(g.edge_src[et] // 40, g.edge_dst[et] // 40)
            t = g.node_time[S.NODE]
            assert np.array_equal(g.edge_time[et], t[g.edge_src[et]]) and np.array_equal(g.edge_time[et], t[g.edge_dst[et]])


def test_wrong_edge_count_is_refused(monkeypatch):
    f, c, n = S.FAMILIES["plant"]
    monkeypatch.setitem(S.FAMILIES, "plant", (f, c, n - 2))
    with pytest.raises(AssertionError):
        S.read_pairs(S.products())


def test_products_and_join_by_name(db):
    assert len(db.names) == 40 and S.DROPPED_SERIES not in db.names and "POP001L12P" in db.names
    for s, f in S.SERIES.items():
        raw = pd.read_csv(S.data_dir() / S.HOMO / "Temporal Data" / "Unit" / f, nrows=S.N_OPEN_DAYS)
        for j, name in enumerate(db.names):
            assert np.array_equal(db.series[s][:, j], raw[name].to_numpy(float)), (s, name)
    # shuffling the file's columns changes nothing
    df = raw.drop(columns="Date")
    perm = df[np.random.default_rng(0).permutation(df.columns)]
    assert np.array_equal(S.join_by_name(df, db.names), S.join_by_name(perm, db.names))
    with pytest.raises(ValueError):
        S.join_by_name(df.rename(columns={db.names[0]: "unknown"}), db.names)


def test_features_are_lags_and_never_look_ahead(db):
    df = db.table_dict[S.NODE].df
    x = {s: v.copy() for s, v in db.series.items()}
    for s in x:
        for lag in S.LAGS:
            col = df[f"{s}_lag{lag}"].to_numpy().reshape(166, 40)
            assert np.isnan(col[:lag]).all() and np.allclose(col[lag:], np.log1p(x[s][:166 - lag]))
    for day in (1, 60, 121, 165):  # changing every value after `day` leaves the rows up to `day` unchanged
        y = {s: v.copy() for s, v in x.items()}
        for v in y.values():
            v[day:] = v[day:] * 3 + 17
        a, b = S.feature_frame(x).iloc[:day * 40], S.feature_frame(y).iloc[:day * 40]
        pd.testing.assert_frame_equal(a, b)


@pytest.mark.parametrize("name", S.SCG_TASKS)
def test_rows_and_labels(db, g, name):
    t = S.load_task(S.load_dataset(), name)
    x = db.series
    for sp, n in (("train", 4800), ("val", 1760)):
        ids, times, df = seed_arrays(g, t, sp)
        first, last = S.SPLIT_DAYS[sp]
        day, p = ids // 40 + 1, ids % 40
        assert len(df) == n and day.min() == first and day.max() == last - 1  # last day dropped
        assert np.array_equal(times, g.node_time[S.NODE][ids])
        nxt = {s: v[day, p] for s, v in x.items()}  # 0-based row `day` is calendar day + 1
        want = {"T1": nxt["issue"] > 0, "T2": nxt["delivery"] < nxt["order"], "T3": nxt["order"],
                "T4": nxt["production"], "T5": nxt["delivery"]}[name]
        assert np.array_equal(df.label.to_numpy(), want.astype(float))
    assert t.n_rows("test") == 2160


def test_binary_positives():
    ds = S.load_dataset()
    got = {n: [int(S.load_task(ds, n).get_table(sp).df.label.sum()) for sp in ("train", "val")] for n in ("T1", "T2")}
    assert got == {"T1": [2786, 922], "T2": [1415, 530]}


def test_nmae_and_standardisation():
    assert S.nmae([10, 30], [14, 30]) == pytest.approx(2 / 20)
    t = S.load_task(S.load_dataset(), "T3")
    y = t.get_table("train").df.label.to_numpy()
    z = t.standardise(y)
    assert abs(z.mean()) < 1e-9 and z.std() == pytest.approx(1) and np.allclose(t.rescale(z), y)


def test_only_open_days_loaded(db):
    assert all(v.shape == (166, 40) for v in db.series.values())
    assert db.table_dict[S.NODE].df.day.max() == pd.Timestamp("2023-06-15")


@pytest.mark.skipif(not LOCKED, reason="SCG lock present")
def test_test_split_locked():
    for name in S.SCG_TASKS:
        t = S.load_task(S.load_dataset(), name)
        with pytest.raises(lock.TestSplitLocked):
            t.get_table("test")
        with pytest.raises(lock.TestSplitLocked):
            t.evaluate(np.zeros(3))
        with pytest.raises(PermissionError):
            seed_arrays(None, t, "test")
        with pytest.raises(lock.TestSplitLocked):
            lock.test_table(t, spec=S.SCG_LOCK)
    for f in (lambda: S.get_database(True), lambda: S.read_series(S.products(), True)):
        with pytest.raises(lock.TestSplitLocked):
            f()


def test_shuffle(g):
    a, st = S.shuffle_graph(g, 0)
    b, _ = S.shuffle_graph(g, 0)
    c, _ = S.shuffle_graph(g, 1)
    assert all(s["pct_endpoint_changed"] >= 50 for s in st)
    for fam in S.FAMILIES:
        assert np.array_equal(a.pairs[fam][1], b.pairs[fam][1]) and not np.array_equal(a.pairs[fam][1], c.pairs[fam][1])
        f, r = S.edge_types(fam)
        assert np.array_equal(a.edge_src[f], a.edge_dst[r]) and np.array_equal(a.edge_dst[f], a.edge_src[r])
        for et in (f, r):  # degrees of every product-day, both ends
            for real, sh in ((g.edge_src, a.edge_src), (g.edge_dst, a.edge_dst)):
                assert np.array_equal(np.bincount(real[et], minlength=6640), np.bincount(sh[et], minlength=6640))
            m = a.num_edges(et) // a.n_days  # the same list on every day
            assert (a.edge_src[et].reshape(-1, m) % 40 == a.edge_src[et][:m] % 40).all()
            assert (a.edge_dst[et].reshape(-1, m) % 40 == a.edge_dst[et][:m] % 40).all()
            assert np.array_equal(a.edge_src[et] // 40, a.edge_dst[et] // 40)
    with pytest.raises(ValueError):
        S.shuffle_graph(g, 0, cohort=False)


def test_shuffle_has_no_self_loops(g):
    redrawn = 0
    for seed in range(10):
        h, st = S.shuffle_graph(g, seed)
        redrawn += sum(s["self_loops_redrawn"] for s in st)
        for et in h.edge_types:
            assert (h.edge_src[et] != h.edge_dst[et]).all()
        for fam in S.FAMILIES:
            (a, b), (c, d) = g.pairs[fam], h.pairs[fam]
            assert np.array_equal(a, c) and np.array_equal(np.sort(b), np.sort(d))
        assert all(0 < v < 1 for v in S.shuffle_overlap(g, h).values())
    assert redrawn > 0  # the plain permutation does create them
    assert all(v == 1 for v in S.shuffle_overlap(g, g).values())
