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
