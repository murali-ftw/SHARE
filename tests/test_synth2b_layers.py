"""The edge-wise layers of synth2b against the dense ported ones, their memory on a T2-size batch, and where they are used."""
import hashlib
import re
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves

from spatial import models, synth2, train
from spatial import synth2_runner as P
from spatial import synth2b_layers as E
from spatial import synth2b_runner as B

REPO = Path(__file__).resolve().parents[1]
KINDS = ("share", "rgcn", "rgat")
GIB = 2**30


def graph(n_rel, seed, n=80, m=400):
    """Random typed edges among the first n - 10 nodes (10 isolated nodes), with 40 edges listed twice."""
    g = torch.Generator().manual_seed(seed)
    src, dst = torch.randint(0, n - 10, (2, m), generator=g)
    rel = torch.randint(0, n_rel, (m,), generator=g)
    return torch.randn(n, 64, generator=g), *(torch.cat([a, a[:40]]) for a in (src, dst, rel))


def pair(kind, n_rel, dtype=torch.float32):
    """(dense layer, edge-wise layer from another seed, loaded with the dense state_dict)."""
    torch.manual_seed(1)
    dense = E.l2.LAYERS[kind](64, n_rel, 10).to(dtype)
    torch.manual_seed(2)
    new = E.EDGEWISE[kind](64, n_rel, 10).to(dtype)
    new.load_state_dict(dense.state_dict())
    return dense, new


def run(layer, h, src, dst, rel):
    """Output, and the gradient of a random-weighted mean for the input and every parameter."""
    h = h.clone().requires_grad_()
    layer.zero_grad()
    out = layer(h, src, dst, rel, len(h))
    (out * torch.randn(out.shape, generator=torch.Generator().manual_seed(3)).to(out.dtype)).mean().backward()
    return out.detach(), {"h": h.grad, **{n: p.grad for n, p in layer.named_parameters()}}


@pytest.mark.parametrize("dtype, atol", [(torch.float32, 1e-5), (torch.float64, 1e-12)])
@pytest.mark.parametrize("chunk", [65_536, 7])
@pytest.mark.parametrize("n_rel", [60, 200])
@pytest.mark.parametrize("kind", KINDS)
def test_outputs_gradients_and_attention_match_the_dense_layer(kind, n_rel, chunk, dtype, atol, monkeypatch):
    monkeypatch.setattr(E, "EDGE_CHUNK", chunk)
    dense, new = pair(kind, n_rel, dtype)
    for seed in range(3):
        h, *edges = graph(n_rel, seed)
        h = h.to(dtype)
        (o1, g1), (o2, g2) = run(dense, h, *edges), run(new, h, *edges)
        assert torch.allclose(o1, o2, rtol=0, atol=atol) and o1.abs().max() > 0.1
        assert g1.keys() == g2.keys()
        for name in g1:
            assert g1[name].abs().max() > 0 and torch.allclose(g1[name], g2[name], rtol=0, atol=atol), name
            if dtype == torch.float64:  # gradients are small: also compare relative to their size
                assert (g1[name] - g2[name]).abs().max() < 1e-9 * g1[name].abs().max(), name
        assert torch.equal(o2[-10:], torch.relu(new.self_loop(h[-10:])).detach())  # isolated nodes: self-loop only
        if kind == "rgcn":
            assert dense.alpha is None and new.alpha is None
        else:
            assert new.alpha.shape == (440,) and not new.alpha.requires_grad
            assert torch.allclose(dense.alpha, new.alpha, rtol=0, atol=atol)
            total = torch.zeros(80, dtype=dtype).index_add_(0, edges[1], new.alpha)[edges[1].unique()]
            assert torch.allclose(total, torch.ones_like(total), atol=1e-5)


@pytest.mark.parametrize("kind", KINDS)
def test_no_edges(kind):
    dense, new = pair(kind, 60)
    h, none = graph(60, 0)[0], torch.zeros(0, dtype=torch.long)
    (o1, g1), (o2, g2) = run(dense, h, none, none, none), run(new, h, none, none, none)
    assert torch.equal(o1, o2) and torch.equal(o2, torch.relu(new.self_loop(h)).detach())
    for name in g1:
        a, b = (torch.zeros(1) if g[name] is None else g[name] for g in (g1, g2))
        assert torch.equal(a, b) or (not a.any() and not b.any()), name
    if kind != "rgcn":
        assert new.alpha.shape == (0,)


@pytest.mark.parametrize("kind", KINDS)
def test_same_parameters_from_the_same_seed(kind):
    a, b = [], []
    for out, cls in ((a, E.l2.LAYERS[kind]), (b, E.EDGEWISE[kind])):
        torch.manual_seed(0)
        out.extend(cls(64, 60, 10).state_dict().items())
    assert [(n, p.shape) for n, p in a] == [(n, p.shape) for n, p in b] and all(torch.equal(p, q) for (_, p), (_, q) in zip(a, b))
    with pytest.raises(ValueError, match="basis"):
        E.node_bases(E.l2.SHARELayer(64, 3, None), torch.zeros(2, 64))


# ---- memory ----------------------------------------------------------------------------------------------------
class Largest(TorchDispatchMode):
    """The largest tensor any operation returns while it is on, backward included."""

    def __init__(self):
        super().__init__()
        self.bytes, self.what = 0, None

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        for t in tree_leaves(out):
            if isinstance(t, torch.Tensor) and t.numel() * t.element_size() > self.bytes:
                self.bytes, self.what = t.numel() * t.element_size(), (str(func), tuple(t.shape))
        return out


@pytest.fixture(scope="module")
def t2():
    from spatial.data import seed_arrays
    from spatial.features import build_features
    from spatial.graph import build_graph
    from spatial.sampling import TemporalNeighborSampler, collate

    ds, task = synth2.make(synth2.Cell("T2"))
    db = task.get_db()
    g, feats = build_graph(db), build_features(db, ds.val_timestamp)
    sampler, batches = TemporalNeighborSampler(g, [10, 10]), {}
    for split, size in (("train", 512), ("val", 1024)):
        ids, t, _ = seed_arrays(g, task, split)
        k = np.random.default_rng(0).permutation(len(ids))[:size]
        batches[split] = collate(sampler.sample("nodes", ids[k], t[k], np.random.default_rng(0)), feats, g)
    return task, g, feats, batches


@pytest.mark.parametrize("kind", KINDS)
def test_memory_on_a_t2_batch(t2, kind):
    """Tensor sizes of the real model on real T2 batches: a training step (512 seeds) and an eval pass (1,024 seeds)."""
    task, g, feats, batches = t2
    S = dict(train.SETTINGS, shared_relation_feature_map=True)
    assert (S["batch_size"], S["eval_batch_size"], S["fanouts"], len(g.edge_types)) == (512, 1024, [10, 10], 600)
    net = E.build(kind, feats, g.edge_types, **train.encoder_kwargs(S, task))
    for split, batch in batches.items():
        n = sum(len(x) for x in batch.x_num.values())
        m = sum(e.shape[1] for e in batch.edge_index.values())
        saved, own = {}, {id(p) for p in net.parameters()}

        def keep(t):
            if id(t) not in own:
                saved[t.untyped_storage().data_ptr()] = t.untyped_storage().nbytes()
            return t

        with Largest() as big:
            if split == "train":
                with torch.autograd.graph.saved_tensors_hooks(keep, lambda t: t):
                    out = net(batch)
                    loss = out.abs().mean()
                loss.backward()
            else:
                with torch.no_grad():
                    net(batch)
        dense = 600 * n * 64 * 4
        print(f"\n{kind} {split}: {n:,} nodes, {m:,} edges; dense [600, n, 64] {dense / GIB:.2f} GiB; edge-wise largest "
              f"{big.bytes / GIB:.3f} GiB {big.what}; kept for backward {sum(saved.values()) / GIB:.2f} GiB")
        assert dense > 5 * GIB and big.bytes <= max(n, E.EDGE_CHUNK) * 10 * 64 * 4 < GIB
        assert sum(saved.values()) < 2 * GIB


# ---- where they are used ---------------------------------------------------------------------------------------
@pytest.fixture
def built(monkeypatch):
    """Layer classes of every model train.fit builds, on toy graphs, one epoch."""
    seen, count = [], train.n_params
    monkeypatch.setattr(train, "n_params", lambda m, *a: (seen.extend(type(x) for x in m.layers) if not a else None, count(m, *a))[1])
    monkeypatch.setitem(train.SETTINGS, "max_epochs", 1)
    monkeypatch.setattr(synth2, "cell_from_name", lambda n: synth2.Cell(n.split("_")[0], 0, R=3, n_nodes=60, total_rows=900))
    return seen


def test_t_cells_fit_edgewise_and_the_synth2_cells_dense(built, tmp_path):
    before = P.run_fit("C1_g0", "share", "real", 0, tmp_path / "a.json")
    assert built == [E.l2.SHARELayer] * 2
    for c in ("T1", "T2", "T3", "T3p"):
        built.clear()
        rec = B.run_fit(f"{c}_g0", "share", "real", 0, tmp_path / f"{c}.json", "cpu")
        assert built == [E.EdgewiseSHARELayer] * 2 and rec["layer_impl"] == E.LAYER_IMPL
        assert train.build is models.build
    for c in ("R0", "C1", "N"):  # also in a process that has run a T cell
        for model in ("share", "rgcn", "rgat"):
            built.clear()
            rec = P.run_fit(f"{c}_g0", model, "real", 0, tmp_path / "b.json")
            assert built == [E.l2.LAYERS[model]] * 2 and "layer_impl" not in rec
            if (c, model) == ("C1", "share"):
                assert rec["val_metric"] == before["val_metric"]


def test_the_hook_is_removed_after_a_failed_fit(monkeypatch, tmp_path):
    def fail(*a, **k):
        assert train.build is E.build
        raise RuntimeError("toy")

    monkeypatch.setattr(P, "fit_graph", fail)
    with pytest.raises(RuntimeError, match="toy"):
        B.run_fit("T1_g0", "share", "real", 0, tmp_path / "f.json", "cpu")
    assert train.build is models.build


def test_a_t_fit_gives_the_dense_result_up_to_rounding(built, tmp_path):
    dense = P.fit_graph("T1_g0", "share", "real", 0, True)
    new = B.run_fit("T1_g0", "share", "real", 0, tmp_path / "f.json", "cpu")
    assert new["val_metric"] == pytest.approx(dense["val_metric"], abs=1e-4) and new["n_params"] == dense["n_params"]


def test_gat_and_sage_are_unchanged_and_the_port_is_not_edited(t2):
    _, g, feats, _ = t2
    for kind in ("gat", "sage"):
        assert {type(x) for x in E.build(kind, feats, g.edge_types).layers} == {E.l2.LAYERS[kind]}
    digest = hashlib.sha256((REPO / "src/spatial/ports/tshare_l2.py").read_bytes()).hexdigest()
    assert re.search(r"\| src/spatial/ports/tshare_l2\.py .*\| (\w{64}) \|", (REPO / "PORTS.md").read_text()).group(1) == digest


def test_the_probe_builds_edgewise_layers():
    src = (REPO / "src/spatial/synth2b_probe.py").read_text()
    assert "from .synth2b_layers import build" in src and "models import build" not in src
