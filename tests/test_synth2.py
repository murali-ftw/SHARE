"""Synth2 generator (docs/synth2/spec.md): determinism, the rule of every cell, the null cell, and the test lock.
Train and validation days only: no test here generates or opens a synth2 test table."""
from functools import lru_cache

import numpy as np
import pytest

from spatial import lock, planted, synth2, train

SIGNAL = tuple(c for c in synth2.CELLS if c != "N")
small = lambda cell_id, g=0: synth2.Cell(cell_id, g, R=3, n_nodes=60, total_rows=900)


@lru_cache(maxsize=None)
def world(cell_id, g=0):
    """A full-size graph; tests must not change it."""
    return synth2.Synth2World(synth2.Cell(cell_id, g))


@pytest.fixture(autouse=True)
def no_synth2_lock(tmp_path, monkeypatch):
    """lock.SYNTH2 points at absent files, whatever the real prereg/ holds, and generating a test table fails."""
    absent = lock.LockSpec(str(tmp_path / "addendum_synth2.md"), str(tmp_path / "LOCK_synth2"))
    monkeypatch.setattr(lock, "SYNTH2", absent)
    make_table = synth2.Synth2Task.make_table

    def guarded(self, db, timestamps):
        if any(ts >= synth2.Synth2Dataset.test_timestamp for ts in timestamps):
            pytest.fail("a synth2 test table was generated")
        return make_table(self, db, timestamps)

    monkeypatch.setattr(synth2.Synth2Task, "make_table", guarded)


# ---- cells and scaffold ----------------------------------------------------------------------------------------
def test_cells_names_and_frozen_values():
    assert synth2.CELLS == ("R0", "C1", "C2", "C4u", "C4h", "N", "T1", "T2", "T3", "V1", "T3p") and synth2.GEN_SEEDS == tuple(range(10))
    assert {c for c in synth2.CELLS if synth2.SKEW[c] == "uniform"} == {"C1", "C2", "C4u", "T1", "T2", "T3", "T3p"}
    for c in synth2.CELLS:
        for g in synth2.GEN_SEEDS:
            cell = synth2.Cell(c, g)
            assert synth2.cell_from_name(cell.name) == synth2.cell_from_name(f"synth2-{cell.name}") == cell
            assert (cell.R, cell.n_nodes, cell.total_rows) == ({"T1": 100, "T2": 300, "T3": 60, "T3p": 60}.get(c, 30), 2500, 300_000)
    with pytest.raises(ValueError, match="unknown cell"):
        synth2.Cell("C4")
    with pytest.raises(ValueError, match="C3 is retired"):
        synth2.cell_from_name("C3_g0")
    for n in ("DIM", "K_SHARED", "SIGMA_ROW", "RHO", "SKEW_RATIO", "BASE", "T_START", "T_END", "T_VAL", "T_TEST",
              "WINDOW", "GRID"):
        assert getattr(synth2, n) == getattr(planted, n)
    assert (synth2.BETA, synth2.JUNK_QUANTILE, synth2.TOP_K) == (1.0, 0.45, 2)


def test_rng_keys_are_new_and_differ_between_cells_and_seeds():
    keys = {tuple(synth2.rng_key(synth2.Cell(c, g))) for c in synth2.CELLS for g in synth2.GEN_SEEDS}
    assert len(keys) == 110 and all(k[0] == synth2.RNG_KEY != 20261223 for k in keys)
    # C3 keeps its place (3), so its retirement moved no other cell's graph
    assert {c: synth2.rng_key(synth2.Cell(c, 7)) for c in synth2.CELLS} == {
        c: [20261226, 30, i, 7] for c, i in (("R0", 0), ("C1", 1), ("C2", 2), ("C4u", 4), ("C4h", 5), ("N", 6))} | {
        "T1": [20261226, 100, 7, 7], "T2": [20261226, 300, 8, 7], "T3": [20261226, 60, 9, 7],
        "V1": [20261226, 30, 10, 7], "T3p": [20261226, 60, 11, 7]}


def test_skew_ratio_per_cell():
    for c in synth2.CELLS:
        n = world(c).n_rows
        want = {"R0": 50, "N": 50, "C4h": 20, "V1": 20}.get(c, 1)
        assert synth2.Cell(c).skew_ratio == want and n[0] / n[-1] == pytest.approx(want, rel=0.01) and n.sum() == 300_000


@pytest.mark.parametrize("cell_id", ["R0", "C1"])
def test_the_scaffold_is_planteds(cell_id, monkeypatch):
    """With planted's key, the copied construction gives planted's rows, directions and noise, bit for bit."""
    c = small(cell_id)
    old = planted.PlantedWorld(planted.Cell(c.R, c.skew, "shared", 0, c.n_nodes, c.total_rows))
    monkeypatch.setattr(synth2, "rng_key", lambda cell: [20261223, c.R, ["uniform", "heavy"].index(c.skew), 0, 0])
    new = synth2.Synth2World(c)
    assert np.array_equal(old.u, new.u) and old.noise_key == new.noise_key
    assert all(np.array_equal(a, b) for r, s in zip(old.rel, new.rel) for a, b in zip(r, s))
    if cell_id == "R0":  # the planted rule, then the division by its SD
        assert np.allclose(old.signal(400) / new.scale, new.signal(400))


# ---- (a) determinism -------------------------------------------------------------------------------------------
@pytest.mark.parametrize("cell_id", synth2.CELLS)
def test_same_cell_and_seed_give_identical_data(cell_id):
    (da, ta), (db, tb), (dc, tc) = (synth2.make(small(cell_id, g)) for g in (0, 0, 1))
    A, B, C = (d.make_db().table_dict for d in (da, db, dc))
    assert list(A) == list(B) == ["nodes", "rel_1", "rel_2", "rel_3"]
    assert all(A[n].df.equals(B[n].df) for n in A) and not A["rel_1"].df.equals(C["rel_1"].df)
    for split in ("train", "val"):
        ya, yb, yc = (t.get_table(split, mask_input_cols=False).df for t in (ta, tb, tc))
        assert ya.equals(yb) and not ya.equals(yc)
    assert ta.nmae_std == tb.nmae_std


# ---- (b) the oracle --------------------------------------------------------------------------------------------
@pytest.mark.parametrize("cell_id", SIGNAL)
@pytest.mark.parametrize("g", [0, 1])
def test_oracle_explains_half_the_variance_on_train_day_700(cell_id, g):
    """The scale is the SD of y_sig on train day 700 only; other days have their own share."""
    w = world(cell_id, g)
    sig, y = w.signal(700), w.target(700)
    assert synth2.SCALE_DAY == 700 == max(synth2.TRAIN_DAYS)
    assert sig.std(ddof=1) == pytest.approx(1.0)
    assert 1 - np.mean((y - sig) ** 2) / y.var() == pytest.approx(0.5, abs=0.05)  # 2,500 nodes: SE about 0.014


# ---- (c) the null cell -----------------------------------------------------------------------------------------
def test_null_target_is_independent_of_the_rows():
    w = synth2.Synth2World(synth2.Cell("N"))
    days = synth2.TRAIN_DAYS + (synth2.T_VAL,)
    y = [w.target(d) for d in days]
    assert all(np.array_equal(a, w.noise(d)) and not w.signal(d).any() for a, d in zip(y, days))
    # no linear trace of the rows: per-node mean of p, mean of q, share of junk, number of rows
    n = w.cell.n_nodes
    for value in (w.p, w.q, w.junk.astype(float), None):
        f = []
        for d in days:
            node, rows = w.rows_until(d)
            cnt = np.bincount(node, minlength=n)
            f.append(cnt if value is None else np.bincount(node, weights=value[rows], minlength=n) / np.maximum(cnt, 1))
        assert abs(np.corrcoef(np.concatenate(f), np.concatenate(y))[0, 1]) < 0.03  # 20,000 pairs: about 4 SE
    # other rows, same target
    w.p, w.q, w.junk, w.row_node = -5 * w.p, w.q[::-1], ~w.junk, w.row_node[::-1]
    assert all(np.array_equal(a, w.target(d)) for a, d in zip(y, days))


# ---- (d) junk --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("cell_id", synth2.CELLS)
def test_junk_fraction_is_55_percent(cell_id):
    w = world(cell_id)
    assert w.junk.mean() == pytest.approx(0.55, abs=0.001)
    score = np.concatenate([x.astype(float) @ w.w for _, _, x in w.rel])
    assert score[w.junk].min() > score[~w.junk].max()
    assert np.linalg.norm(w.w) == pytest.approx(1) and np.linalg.norm(w.v) == pytest.approx(1)


# ---- (e) C1, and every other rule, against a plain loop over the database tables --------------------------------
def rows_by_node(ds, day, nodes):
    """{node: [(relation, x)]} from the tables, rows with time <= day."""
    out = {i: [] for i in nodes}
    for r in range(ds.cell.R):
        df = ds.make_db().table_dict[f"rel_{r + 1}"].df
        df = df[(df["time"] <= synth2.BASE + day * synth2.DAY) & df["node_id"].isin(nodes)]
        for node, x in zip(df["node_id"], df[[f"x{k}" for k in range(8)]].to_numpy(float)):
            out[node].append((r, x))
    return out


def by_hand(w, rows, c):
    p, q = [w.u[r] @ x for r, x in rows], [w.v @ x for _, x in rows]
    if c in ("C1", "T1", "T2", "T3", "V1"):
        top = sorted(range(len(rows)), key=lambda j: -q[j])[:2]
        return (p[top[0]] + p[top[1]]) / 2 if len(rows) >= 2 else 0.0
    if not rows:
        return 0.0
    if c in ("C4u", "C4h"):
        a = np.exp(q)
        return float(a @ np.array(p) / a.sum())
    cut = np.quantile(np.concatenate([x.astype(float) @ w.w for _, _, x in w.rel]), 0.45)
    use = [(r, pj) for (r, x), pj in zip(rows, p) if c in ("R0", "T3p") or w.w @ x <= cut]
    return sum(w.s[k] * np.mean([pj for r, pj in use if r == k]) for k in {r for r, _ in use})


@pytest.mark.parametrize("cell_id", SIGNAL)
def test_each_rule_matches_a_plain_loop(cell_id):
    ds = synth2.Synth2Dataset(small(cell_id))
    w, n = ds.world, ds.cell.n_nodes
    for day in (100, 400, 800):  # day 100: many nodes have no row or one row
        rows = rows_by_node(ds, day, range(n))
        assert day != 100 or {0, 1} <= {len(v) for v in rows.values()}
        assert np.allclose(w.signal(day) * w.scale, [by_hand(w, rows[i], cell_id) for i in range(n)])


def test_c1_uses_exactly_the_top_2_rows_by_q():
    w = synth2.Synth2World(synth2.Cell("C1"))
    day, n = 700, w.cell.n_nodes
    before = w.signal(day)
    node, rows = w.rows_until(day)
    top = np.zeros(len(w.p), bool)
    for i in range(n):
        mine = rows[node == i]
        assert len(mine) >= 2
        top[mine[np.argsort(-w.q[mine])[:2]]] = True
    assert top.sum() == 2 * n
    w.p = np.where(top, w.p, 1e6)  # every other row, and every later row: no effect
    assert np.array_equal(w.signal(day), before)
    w.p = np.where(top, w.p + 1.0, w.p)  # both rows count, with weight 1/2 each
    assert np.allclose(w.signal(day), before + 1.0 / w.scale)


def test_scaling_of_the_relation_terms():
    """s_r gives every relation's term the same variance over the train rows (R0 and C2: their own terms)."""
    for c in ("R0", "C2"):
        w = world(c)
        T = np.concatenate([w.terms(*w.rows_until(d), w.cell.n_nodes) for d in synth2.TRAIN_DAYS], axis=1)
        assert np.allclose(w.s**2 * T.var(axis=1, ddof=1), 1 / 30)


# ---- (f) the test lock -----------------------------------------------------------------------------------------
def test_lock_spec_names_the_synth2_files():
    fresh = lock.LockSpec("prereg/addendum_synth2.md", "prereg/LOCK_synth2")
    src = (lock.REPO / "src/spatial/lock.py").read_text()
    assert f'SYNTH2 = LockSpec("{fresh.addendum}", "{fresh.lockfile}")' in src  # the fixture replaces lock.SYNTH2
    assert fresh not in (lock.STAGE_A, lock.SWEEP, lock.PLANTED)


def test_test_labels_are_refused_while_the_lock_is_absent():
    _, task = synth2.make(small("C1"))
    for read in (lambda: task.get_table("test"), lambda: task.get_table("test", mask_input_cols=False),
                 lambda: task.evaluate(np.zeros(60)), lambda: lock.test_table(task, spec=lock.SYNTH2),
                 lambda: lock.evaluate_test(task, np.zeros(60), spec=lock.SYNTH2)):
        with pytest.raises(lock.TestSplitLocked, match="addendum_synth2.md does not exist"):
            read()
    assert len(task.get_table("val").df) == 60


@pytest.mark.parametrize("name", ["STAGE_A", "SWEEP", "PLANTED"])
def test_another_valid_lock_does_not_open_synth2(name, monkeypatch):
    _, task = synth2.make(small("C1"))
    monkeypatch.setattr(lock, "check_unlocked", lambda root=None, spec=None: "0" * 64)  # every lock is valid
    for read in (lock.test_table, lambda t, spec: lock.evaluate_test(t, np.zeros(60), spec=spec)):
        with pytest.raises(lock.TestSplitLocked, match="opens only with"):
            read(task, spec=getattr(lock, name))


# ---- the existing pipeline reads it ----------------------------------------------------------------------------
def test_a_validation_fit_runs_on_a_toy_graph():
    ds, task = synth2.make(small("C4h"))
    S = dict(train.depth_settings(2), shared_relation_feature_map=True)
    rec = train.fit(task.name, "share", "real", 0, max_epochs=1, settings=S, data=(ds, task), log=lambda s: None)
    assert rec["data"]["cell"] == "C4h" and np.isfinite(rec["val_metric"]) and "test_metric" not in rec
