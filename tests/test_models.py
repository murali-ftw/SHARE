"""Phase 4 model tests (toy database; parameter counts at rel-trial's 30 directed edge types)."""
import numpy as np
import pytest
import torch

from spatial.models import KINDS, build, n_params
from spatial.ports import load_hades, load_tshare_l2
from toy import toy_batch, toy_setup

torch.use_deterministic_algorithms(True)


@pytest.fixture(scope="module")
def setup():
    return toy_setup()


def make(kind, g, feats, seed=0):
    torch.manual_seed(seed)
    return build(kind, feats, g.edge_types)


def layer_inputs(model, batch):
    return model.flatten(batch)


@pytest.mark.parametrize("kind", KINDS)
def test_output_shapes(setup, kind):
    _, g, feats = setup
    batch, _ = toy_batch(g, feats)
    m = make(kind, g, feats)
    out = m(batch)
    assert out.shape == (batch.num_seeds,)
    assert m.encode(batch).shape == (batch.num_seeds, 64)
    assert (out == 0).all()  # zero-initialised head


def test_parameter_counts_at_30_relations(setup):
    _, g, feats = setup
    l2 = load_tshare_l2()
    R = 30
    torch.manual_seed(0)
    per_layer = {k: n_params(l2.LAYERS[k](64, R, 10)) for k in KINDS}
    print(f"\ndirected edge types R = {R}; parameters per graph layer (hidden 64, B = 10): {per_layer}")
    print(f"two layers: { {k: 2 * v for k, v in per_layer.items()} }")
    assert per_layer["share"] - per_layer["rgcn"] == 2 * 64             # one shared attention vector a
    assert per_layer["rgat"] - per_layer["rgcn"] == 2 * 64 * R          # one (a_dst, a_src) per relation
    assert per_layer["rgcn"] < per_layer["share"] < per_layer["rgat"]


def test_basis_sharing(setup):
    _, g, feats = setup
    m = make("share", g, feats)
    L = m.layers[0]
    W0 = L.rel_weights().detach().clone()
    with torch.no_grad():
        L.bases[3] += 0.5
    W1 = L.rel_weights().detach()
    changed = [(W1[r] - W0[r]).abs().max().item() > 1e-6 for r in range(W0.shape[0])]
    assert sum(changed) > 1, changed
    # and the layer output changes for messages of two different relations
    batch, _ = toy_batch(g, feats)
    h, src, dst, rel, _ = layer_inputs(m, batch)
    rels = rel.unique()[:2]
    with torch.no_grad():
        L.bases[3] -= 0.5
        before = [L(h, src[rel == r], dst[rel == r], rel[rel == r], h.shape[0]) for r in rels]
        L.bases[3] += 0.5
        after = [L(h, src[rel == r], dst[rel == r], rel[rel == r], h.shape[0]) for r in rels]
    for b, a in zip(before, after):
        assert (a - b).abs().max() > 1e-6


@pytest.mark.parametrize("kind", ["share", "rgat", "gat"])
def test_attention_sums_to_one_across_relations(setup, kind):
    """SHARE and RGAT (ARGAT variant, as specified) normalise over ALL incoming edges of a node,
    across relations. GAT has one relation."""
    _, g, feats = setup
    m = make(kind, g, feats)
    batch, _ = toy_batch(g, feats)
    h, src, dst, rel, _ = layer_inputs(m, batch)
    N = h.shape[0]
    with torch.no_grad():
        m.layers[0](h, src, dst, rel, N)
    a = m.layers[0].alpha
    tot = torch.zeros(N).index_add_(0, dst, a)
    has_in = torch.bincount(dst, minlength=N) > 0
    assert (tot[has_in] - 1).abs().max() < 1e-5
    if kind in ("share", "rgat"):
        # not normalised within each relation separately (that would be WIRGAT)
        key = dst * len(g.edge_types) + rel
        per_rel = torch.zeros(N * len(g.edge_types)).index_add_(0, key, a)
        multi = torch.tensor([len(set(rel[dst == i].tolist())) > 1 for i in range(N)])
        assert multi.any()
        node_of_key = torch.arange(N * len(g.edge_types)) // len(g.edge_types)
        present = per_rel > 0
        assert ((per_rel[present & multi[node_of_key]] - 1).abs() > 1e-3).any()


@pytest.mark.parametrize("kind", KINDS)
def test_no_edge_equals_self_loop_path(setup, kind):
    _, g, feats = setup
    m = make(kind, g, feats)
    batch, _ = toy_batch(g, feats)
    seed_only, _ = toy_batch(g, feats, fanouts=())
    with torch.no_grad():
        a = m.encode(batch, use_edges=False)
        b = m.encode(seed_only)
        h = m.encoder(seed_only.x_num, seed_only.x_cat)["S"]
        for L in m.layers:
            h = torch.relu(L.self_loop(h))
    assert torch.equal(a, b) and torch.equal(b, h)


@pytest.mark.parametrize("kind", KINDS)
def test_determinism_same_process(setup, kind):
    _, g, feats = setup
    batch, _ = toy_batch(g, feats)
    y = torch.from_numpy(np.random.default_rng(0).integers(0, 2, batch.num_seeds).astype(np.float32))
    outs = []
    for _ in range(2):
        m = make(kind, g, feats, seed=0)
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
        for _ in range(3):
            opt.zero_grad()
            torch.nn.functional.binary_cross_entropy_with_logits(m(batch), y).backward()
            opt.step()
        outs.append((m(batch).detach(), {k: v.clone() for k, v in m.state_dict().items()}))
    assert torch.equal(outs[0][0], outs[1][0])
    assert all(torch.equal(outs[0][1][k], outs[1][1][k]) for k in outs[0][1])


@pytest.mark.parametrize("kind", KINDS)
def test_gradient_reaches_every_parameter(setup, kind):
    """3 hops so every relation occurs in the batch; loss over all nodes' layer output plus the
    seed head (head weight set non-zero: with the zero-initialised head nothing upstream gets
    a gradient at step 0, by design)."""
    _, g, feats = setup
    m = make(kind, g, feats)
    batch, _ = toy_batch(g, feats, fanouts=(5, 5, 5))
    assert set(batch.edge_index) == set(g.edge_types)
    with torch.no_grad():
        m.head.weight.normal_()
    h, src, dst, rel, offs = m.flatten(batch)
    for L in m.layers:
        h = L(h, src, dst, rel, h.shape[0])
    r = torch.randn_like(h)
    loss = (h * r).sum() + m.head(h[offs["S"]:offs["S"] + batch.num_seeds]).sum()
    loss.backward()
    missing = [n for n, p in m.named_parameters() if p.grad is None or p.grad.abs().sum() == 0]
    assert not missing, missing


@pytest.mark.parametrize("kind", KINDS)
def test_overfit_32_samples(setup, kind):
    _, g, feats = setup
    batch, _ = toy_batch(g, feats, n_seeds=32)
    y = torch.from_numpy(np.random.default_rng(1).integers(0, 2, 32).astype(np.float32))
    m = make(kind, g, feats)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-2)
    for _ in range(300):
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(m(batch), y)
        loss.backward()
        opt.step()
    acc = ((m(batch) > 0).float() == y).float().mean().item()
    assert loss.item() < 0.05 and acc == 1.0, (loss.item(), acc)


def test_ported_share_layer_matches_hades_original():
    share, _ = load_hades()
    l2 = load_tshare_l2()
    torch.manual_seed(0)
    a = l2.SHARELayer(16, 5, 10)
    b = share.SHARELayer(16, 5, 10)
    b.load_state_dict(a.state_dict())
    r = np.random.default_rng(0)
    h = torch.randn(30, 16)
    src, dst = (torch.from_numpy(r.integers(0, 30, 80)) for _ in range(2))
    rel = torch.from_numpy(r.integers(0, 5, 80))
    assert torch.equal(a(h, src, dst, rel, 30), b(h, src, dst, rel, 30))


# ------------------------------------------------------------------ sweep addendum: free W_r path and B = 1
def _rel_outputs(L, h, src, dst, rel, rels):
    with torch.no_grad():
        return {int(r): L(h, src[rel == r], dst[rel == r], rel[rel == r], h.shape[0]).clone() for r in rels}


def test_free_relation_weights_are_independent(setup):
    """n_bases=None (full_relation_weights): one free [64, 64] matrix per directed edge type, no coefficients.
    Changing the matrix of one edge type changes that edge type's output and leaves every other one unchanged."""
    _, g, feats = setup
    torch.manual_seed(0)
    m = build("share", feats, g.edge_types, n_bases=None)
    n_rel = len(g.edge_types)
    for L in m.layers:
        assert L.bases is None and not hasattr(L, "coef")
        assert tuple(L.W_r.shape) == (n_rel, 64, 64)
    L = m.layers[0]
    batch, _ = toy_batch(g, feats)
    h, src, dst, rel, _ = layer_inputs(m, batch)
    rels = [int(r) for r in rel.unique()]
    assert len(rels) >= 2, "toy batch needs edges of at least two edge types"
    for r0 in rels:
        before = _rel_outputs(L, h, src, dst, rel, rels)
        W0 = L.rel_weights().detach().clone()
        with torch.no_grad():
            L.W_r[r0] += 0.5
        W1 = L.rel_weights().detach()
        after = _rel_outputs(L, h, src, dst, rel, rels)
        with torch.no_grad():
            L.W_r[r0] -= 0.5
        assert [r for r in range(n_rel) if (W1[r] - W0[r]).abs().max() > 0] == [r0]
        for r in rels:
            diff = (after[r] - before[r]).abs().max().item()
            if r == r0:
                assert diff > 1e-6, (r0, diff)
            else:
                assert diff == 0.0, (r0, r, diff)


def test_one_basis(setup):
    """B = 1: every relation's matrix is its own scalar times the single shared basis."""
    _, g, feats = setup
    torch.manual_seed(0)
    m = build("share", feats, g.edge_types, n_bases=1)
    n_rel = len(g.edge_types)
    L = m.layers[0]
    assert tuple(L.bases.shape) == (1, 64, 64) and tuple(L.coef.shape) == (n_rel, 1)
    W = L.rel_weights().detach()
    for r in range(n_rel):
        assert torch.allclose(W[r], L.coef[r, 0].detach() * L.bases[0].detach(), atol=1e-7)
    W0 = W.clone()
    with torch.no_grad():
        L.bases[0] += 0.5
    W1 = L.rel_weights().detach()
    assert all((W1[r] - W0[r]).abs().max() > 1e-6 for r in range(n_rel))  # one basis is shared by all
    batch, _ = toy_batch(g, feats)
    assert m(batch).shape == (batch.num_seeds,)


SWEEP_ARMS = {1: 1, 2: 2, 4: 4, 8: 8, 10: 10, 30: None}  # arm label -> n_bases passed to the layer


@pytest.mark.parametrize("label", sorted(SWEEP_ARMS))
def test_sweep_parameter_counts_at_30_relations(label):
    l2 = load_tshare_l2()
    R, D = 30, 64
    L = l2.LAYERS["share"](D, R, SWEEP_ARMS[label])
    relation_part = R * D * D if label == 30 else label * D * D + R * label
    other = (D * D + D) + 2 * D                     # self loop W0 with bias, shared attention vector
    print(f"\nB = {label}: relation weights {relation_part:,} + other {other:,} = {n_params(L):,} per layer")
    assert n_params(L) == relation_part + other
    if label == 30:
        assert relation_part == 122_880


def test_layer_n_bases_setting():
    from spatial.train import SETTINGS, layer_n_bases
    assert layer_n_bases("share", dict(SETTINGS)) == 10
    assert layer_n_bases("share", dict(SETTINGS, n_bases=None, full_relation_weights=True)) is None
    with pytest.raises(ValueError):
        layer_n_bases("share", dict(SETTINGS, full_relation_weights=True))        # n_bases must be None too
    with pytest.raises(ValueError):
        layer_n_bases("rgcn", dict(SETTINGS, n_bases=None, full_relation_weights=True))


# ------------------------------------------------------------------ sweep addendum: post-init variance match to B = 10
def _built(g, feats, n_bases, match, seed=0):
    torch.manual_seed(seed)
    m = build("share", feats, g.edge_types, n_bases=n_bases, init_match_bases=10 if match else None)
    return m, torch.get_rng_state()


@pytest.mark.parametrize("n_bases", [1, 2, 4, 8, None])
def test_init_variance_matched_to_b10(setup, n_bases):
    _, g, feats = setup
    ref, _ = _built(g, feats, 10, False)
    plain, rng_plain = _built(g, feats, n_bases, False)
    matched, rng_matched = _built(g, feats, n_bases, True)
    for L, Lr in zip(matched.layers, ref.layers):          # per layer, equal to B = 10 from the same seed
        assert torch.isclose(L.rel_weights().var(), Lr.rel_weights().var(), rtol=1e-5)
    assert torch.equal(rng_plain, rng_matched)             # random-number consumption unchanged
    for (n, p), (_, q) in zip(plain.named_parameters(), matched.named_parameters()):
        if n.endswith(".bases") or n.endswith(".W_r"):      # only the relation weights are scaled, by one factor
            f = (q / p).flatten()
            assert torch.allclose(f, f[0].expand_as(f), rtol=1e-5)
        else:
            assert torch.equal(p, q), n


def test_init_match_is_a_no_op_at_b10(setup):
    _, g, feats = setup
    a, ra = _built(g, feats, 10, True)
    b, rb = _built(g, feats, 10, False)
    assert torch.equal(ra, rb) and not hasattr(a, "init_scale")
    assert all(torch.equal(p, q) for p, q in zip(a.parameters(), b.parameters()))
