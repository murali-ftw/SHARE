"""Edge-wise layers (spatial.aw_layers) compute the same function as the ported layers: same parameters and
initialisation, same outputs and gradients up to float rounding. Synthetic tensors only (no data, no metric)."""
import pytest
import torch

from spatial import aw_layers

L2 = aw_layers.l2
KINDS = ["share", "rgat", "rgcn"]


def _case(n_nodes=300, n_edges=2000, n_rel=72, dim=64, seed=0, present=None):
    g = torch.Generator().manual_seed(seed)
    h = torch.randn(n_nodes, dim, generator=g)
    src = torch.randint(0, n_nodes, (n_edges,), generator=g)
    dst = torch.randint(0, n_nodes, (n_edges,), generator=g)
    pool = torch.tensor(present) if present is not None else torch.arange(n_rel)
    rel = pool[torch.randint(0, len(pool), (n_edges,), generator=g)]
    return h, src, dst, rel


@pytest.mark.parametrize("kind", KINDS)
def test_same_parameters_and_init(kind):
    torch.manual_seed(7)
    a = aw_layers.PORTED[kind](64, 72, 10)
    torch.manual_seed(7)
    b = aw_layers.EDGEWISE[kind](64, 72, 10)
    sa, sb = a.state_dict(), b.state_dict()
    assert list(sa) == list(sb)
    for k in sa:
        assert torch.equal(sa[k], sb[k]), k


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("present", [None, [0, 5, 71], [3]])
def test_same_output_and_gradients(kind, present):
    torch.manual_seed(1)
    a = aw_layers.PORTED[kind](64, 72, 10)
    b = aw_layers.EDGEWISE[kind](64, 72, 10)
    b.load_state_dict(a.state_dict())
    h, src, dst, rel = _case(present=present)
    ha, hb = h.clone().requires_grad_(), h.clone().requires_grad_()
    oa, ob = a(ha, src, dst, rel, h.shape[0]), b(hb, src, dst, rel, h.shape[0])
    assert torch.allclose(oa, ob, atol=1e-5, rtol=1e-5)
    w = torch.randn_like(oa)
    (oa * w).sum().backward()
    (ob * w).sum().backward()
    assert torch.allclose(ha.grad, hb.grad, atol=1e-4, rtol=1e-4)
    for (na, pa), (nb, pb) in zip(a.named_parameters(), b.named_parameters()):
        assert na == nb
        assert torch.allclose(pa.grad, pb.grad, atol=1e-4, rtol=1e-4), na


@pytest.mark.parametrize("kind", KINDS)
def test_no_edges_is_self_loop(kind):
    torch.manual_seed(2)
    a = aw_layers.PORTED[kind](64, 72, 10)
    b = aw_layers.EDGEWISE[kind](64, 72, 10)
    b.load_state_dict(a.state_dict())
    h = torch.randn(10, 64)
    e = torch.zeros(0, dtype=torch.long)
    assert torch.allclose(a(h, e, e, e, 10), b(h, e, e, e, 10), atol=1e-6)


def test_install_swaps_and_restores():
    aw_layers.install("edgewise")
    assert L2.LAYERS["share"] is aw_layers.SHARELayerEdgewise
    assert L2.LAYERS["gat"] is aw_layers.PORTED["gat"]
    aw_layers.install("ported")
    assert L2.LAYERS["share"] is aw_layers.PORTED["share"]
