"""Olist loader (spatial.olist_data): graph, masks, times, splits and labels. Labels on train and validation only.
Expected numbers are those of SHARE3 docs/olist/audit.md and audit_o2.md."""
import numpy as np
import pandas as pd
import pytest
import relbench.base as RB

from spatial import olist_data as D
from spatial.data import seed_arrays
from spatial.graph import to_seconds
from spatial.sampling import TemporalNeighborSampler, collate

NODES = dict(orders=99_441, customers=99_441, order_items=112_650, payments=103_886, products=32_951, sellers=3_095,
             zip_prefixes=19_015, categories=71)
REVIEW_ROWS = 99_224
EDGES = {("order_items", "order_id", "orders"): 112_650, ("order_items", "product_id", "products"): 112_650,
         ("order_items", "seller_id", "sellers"): 112_650, ("payments", "order_id", "orders"): 103_886,
         ("orders", "customer_id", "customers"): 99_441, ("products", "product_category_name", "categories"): 32_328,
         ("customers", "customer_zip_code_prefix", "zip_prefixes"): 99_163,
         ("sellers", "seller_zip_code_prefix", "zip_prefixes"): 3_088}
LABELS = {("O1", "train"): (64_320, 5_890), ("O1", "val"): (19_643, 1_000),
          ("O2", "train"): (66_059, 10_707), ("O2", "val"): (19_863, 2_370)}


def seeds(ctx):
    """Every train and validation seed of either task: node ids and sampler times."""
    parts = [seed_arrays(ctx.g, t, sp)[:2] for t in ctx.tasks.values() for sp in ("train", "val")]
    ids, first = np.unique(np.concatenate([p[0] for p in parts]), return_index=True)
    return ids, np.concatenate([p[1] for p in parts])[first]


# ---- (a) review visibility
def test_review_times_are_answer_times(ctx):
    """Independent read of the CSV (order_id and timestamps only)."""
    r = pd.read_csv(D.data_dir() / "olist_order_reviews_dataset.csv", usecols=["order_id", "review_answer_timestamp"])
    bought = ctx.raw.orders.set_index("order_id").purchase
    answered = pd.to_datetime(r.review_answer_timestamp)
    keep = answered.to_numpy() > r.order_id.map(bought).to_numpy()
    assert ctx.raw.n_reviews_dropped == (~keep).sum() == 63
    g, et = ctx.g, ("reviews", "f2p_order_id", "orders")
    assert (g.node_time["reviews"] == to_seconds(answered[keep])).all()
    assert (ctx.raw.orders.order_id.to_numpy()[g.edge_dst[et]] == r.order_id[keep].to_numpy()).all()
    assert (g.edge_time[et] == g.node_time["reviews"][g.edge_src[et]]).all()


def test_no_own_review_is_eligible_for_any_seed(ctx):
    """The sampler admits a row only if its time <= the seed's t, at every hop, so this covers every depth."""
    ids, t = seeds(ctx)
    assert len(ids) > 85_000 and (t == ctx.g.node_time["orders"][ids]).all()
    et = ("reviews", "f2p_order_id", "orders")
    g = ctx.g
    seed_t = np.full(g.num_nodes["orders"], -1, dtype=np.int64)
    seed_t[ids] = t
    own = seed_t[g.edge_dst[et]]
    assert (g.node_time["reviews"][g.edge_src[et]][own >= 0] > own[own >= 0]).all()
    assert (TemporalNeighborSampler(g, [1])._eligible_count(et, ids, t) == 0).all()


def test_sampled_trees_respect_time_for_every_seed(ctx):
    """Depth 5 (the first depth that reaches another order's review), one tree per train and validation seed."""
    g, (ids, t) = ctx.g, seeds(ctx)
    smp, rng = TemporalNeighborSampler(g, [2, 2, 3, 2, 2]), np.random.default_rng(0)
    review_order = g.edge_dst[("reviews", "f2p_order_id", "orders")]  # edge k is review k: every review has an order
    assert (g.edge_src[("reviews", "f2p_order_id", "orders")] == np.arange(g.num_nodes["reviews"])).all()
    n_reviews = 0
    for a in range(0, len(ids), 8192):
        sub = smp.sample("orders", ids[a:a + 8192], t[a:a + 8192], rng)
        for nt, gid in sub.node_gid.items():
            if not g.static[nt]:
                assert (g.node_time[nt][gid] <= sub.seed_time[sub.node_seed[nt]]).all(), nt
        rv = sub.node_gid["reviews"]
        assert (review_order[rv] != ids[a:a + 8192][sub.node_seed["reviews"]]).all()
        assert not np.isnan(ctx.feats["reviews"].raw_num[rv]).any()  # never the withheld score of a test order
        n_reviews += len(rv)
    assert n_reviews > 10_000


# ---- (b) masks
def test_masked_columns_absent(ctx):
    assert set(D.MASKED) >= {"order_status", "order_approved_at", "order_delivered_carrier_date",
                             "order_delivered_customer_date", "shipping_limit_date", "review_id",
                             "review_comment_title", "review_comment_message"}
    for n, t in ctx.db.table_dict.items():
        assert not set(t.df.columns) & set(D.MASKED), n


def test_features_are_exactly_these(ctx):
    got = {n: set(f.num_cols) | set(f.cat_cols) for n, f in ctx.feats.items()}
    assert got == {
        "orders": {"estimated_delivery_days"}, "order_items": {"price", "freight_value"},
        "payments": {"payment_type", "payment_installments", "payment_value"}, "reviews": {"review_score"},
        "products": {"product_name_lenght", "product_description_lenght", "product_photos_qty", "product_weight_g",
                     "product_length_cm", "product_height_cm", "product_width_cm"},
        "sellers": {"seller_city", "seller_state"}, "customers": {"customer_city", "customer_state"},
        "categories": set(), "zip_prefixes": {"geolocation_lat", "geolocation_lng"}}
    assert not any(f.dropped_text or f.dropped_empty for f in ctx.feats.values())


# ---- (c) graph
def test_graph_matches_audit(ctx):
    g = ctx.g
    assert all(type(t) is RB.Table for t in ctx.db.table_dict.values()) and type(ctx.db) is RB.Database
    assert g.num_nodes == {**NODES, "reviews": REVIEW_ROWS - ctx.raw.n_reviews_dropped}
    fwd = {(a, r[4:], b): g.num_edges((a, r, b)) for a, r, b in g.edge_types if r.startswith("f2p_")}
    assert fwd == {**EDGES, ("reviews", "order_id", "orders"): g.num_nodes["reviews"]}
    assert len(g.edge_types) == 18 and {(b, "rev_f2p_" + r, a) for a, r, b in fwd} < set(g.edge_types)


def test_unlinked_rows_match_audit(ctx):
    dropped = {k: v for k, v in ctx.g.dropped_fk_rows.items() if v}
    no_category = int(ctx.raw.tables["products"].product_category_name.isna().sum())
    assert no_category == 610
    assert dropped == {("customers", "customer_zip_code_prefix"): 278, ("sellers", "seller_zip_code_prefix"): 7,
                       ("products", "product_category_name"): no_category + 13}


def test_row_times_and_keys(ctx):
    timed = {n for n, t in ctx.db.table_dict.items() if t.time_col}
    assert timed == {"orders", "order_items", "payments", "reviews"}
    for t in ctx.db.table_dict.values():  # RelBench key contract
        assert (t.df[t.pkey_col] == np.arange(len(t.df))).all()
    bought = to_seconds(ctx.raw.orders.purchase)
    assert (ctx.g.node_time["orders"] == bought).all()
    for n in ("order_items", "payments"):
        assert (ctx.g.node_time[n] == bought[ctx.db.table_dict[n].df.order_id]).all()


def test_zip_features_are_prefix_means(ctx):
    geo = pd.read_csv(D.data_dir() / "olist_geolocation_dataset.csv", dtype={"geolocation_zip_code_prefix": str})
    z = ctx.raw.tables["zip_prefixes"].geolocation_zip_code_prefix
    for i in (0, 5_000, len(z) - 1):
        want = geo[geo.geolocation_zip_code_prefix == z[i]]
        assert ctx.feats["zip_prefixes"].raw_num[i] == pytest.approx([want.geolocation_lat.mean(), want.geolocation_lng.mean()])


# ---- (d) splits and labels
def test_split_sizes(ctx):
    t = ctx.raw.orders.purchase
    assert [int(m.sum()) for m in (t < D.VAL_START, (t >= D.VAL_START) & (t < D.TEST_START), t >= D.TEST_START)] == \
        [66_638, 19_979, 12_824]


@pytest.mark.parametrize("name,split", LABELS)
def test_label_counts(ctx, name, split):
    task = ctx.tasks[name]
    assert isinstance(task, RB.EntityTask) and task.visibility_offset_s == 0
    df = task.get_table(split).df
    assert (len(df), int(df.label.sum())) == LABELS[name, split] and task.n_rows(split) == len(df)
    lo, hi = {"train": (pd.Timestamp.min, D.VAL_START), "val": (D.VAL_START, D.TEST_START)}[split]
    assert df[D.PURCHASE].between(lo, hi, inclusive="left").all()


def test_o1_test_row_count(ctx):
    assert ctx.tasks["O1"].n_rows("test") == 12_507  # audit.md section 4; a row count, no dates compared


def test_o2_label_rules(ctx):
    f = {r: D.label_frame(ctx.raw, "O2", r) for r in ("latest", "earliest", "minimum")}
    train = f["latest"][D.PURCHASE] < D.VAL_START
    assert {r: (int(x.label[train].sum()), int(x.label[~train].sum())) for r, x in f.items()} == \
        {"latest": (10_707, 2_370), "earliest": (10_688, 2_370), "minimum": (10_742, 2_373)}


# ---- the models accept the graph (no fit, no label)
def test_forward_on_every_node_type(ctx):
    import torch

    from spatial.models import build
    ids, t = seeds(ctx)
    sub = TemporalNeighborSampler(ctx.g, [3] * 5).sample("orders", ids[-64:], t[-64:], np.random.default_rng(0))
    assert all(len(v) for v in sub.node_gid.values())
    out = build("share", ctx.feats, ctx.g.edge_types, n_layers=5)(collate(sub, ctx.feats, ctx.g))
    assert out.shape == (64,) and torch.isfinite(out).all()
