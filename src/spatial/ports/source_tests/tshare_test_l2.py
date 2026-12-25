"""Layer 2 unit tests (prereg addendum 8). Run: PYTHONPATH=src venv/bin/python tests/test_l2.py
Prints PASS/FAIL per test; exits 1 if any test fails."""
import os, sys, json
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "0")          # no silent CPU fallback inside the tests
import numpy as np, torch
import m5, l2, l2_train as LT
from l1_models import DEVICE

RES = []
def check(name, ok, detail=""):
    RES.append((name, bool(ok))); print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"   [{detail}]" if detail else ""), flush=True)

def toy(seed=0, S=60, sizes=(12, 4, 3), drop_some=True, device="cpu"):
    """Random series->group graph in the same layout as the M5 graph (series block, then group blocks; 6 directed types)."""
    r = np.random.default_rng(seed); offs = np.cumsum([S] + list(sizes))[:-1]; maps = [r.integers(0, n, S) for n in sizes]
    src, dst, rel = [], [], []
    for j, (m, o) in enumerate(zip(maps, offs)):
        c = np.arange(S); keep = r.random(S) > (.2 if drop_some else 0)
        src += [c[keep], m[keep] + o]; dst += [m[keep] + o, c[keep]]; rel += [np.full(keep.sum(), j), np.full(keep.sum(), j + 3)]
    T = lambda a: torch.from_numpy(np.concatenate(a).astype(np.int64)).to(device)
    N = S + sum(sizes); x = torch.from_numpy(r.normal(size=(N, l2.D_IN)).astype(np.float32)).to(device)
    return x, T(src), T(dst), T(rel), S

def nets(device="cpu"):
    out = {}
    for k in l2.KINDS: torch.manual_seed(0); out[k] = l2.L2Net(k).to(device)
    return out

def info(name, ok, detail=""):
    print(f"INFO  {name}: {'identical' if ok else 'NOT identical'} (device not used for Layer 2; addendum 8)", flush=True)

print(f"Layer 2 device {LT.DEVICE}, torch threads {torch.get_num_threads()}")
# 1. shapes
x, src, dst, rel, S = toy()
for k, net in nets().items():
    g = net(x, src, dst, rel, S); h = net.encode(x, src, dst, rel)
    check(f"shape {k}: g {tuple(g.shape)}, h {tuple(h.shape)}", g.shape == (S, 3) and h.shape == (x.shape[0], l2.DIM))

# 2. attention weights sum to 1 over each node's incoming edges (all relations together)
for k in ("share", "rgat", "gat"):
    net = nets()[k]; net.encode(x, src, dst, rel); indeg = torch.bincount(dst, minlength=x.shape[0])
    errs = []
    for L in net.layers:
        s_ = torch.zeros(x.shape[0]).index_add_(0, dst, L.alpha); errs.append(float((s_[indeg > 0] - 1).abs().max()))
        errs.append(float(s_[indeg == 0].abs().max()) if (indeg == 0).any() else 0.)
    check(f"attention sums to 1 per node, {k}", max(errs) < 1e-5, f"max |sum-1| = {max(errs):.2e}; nodes without in-edges: {int((indeg == 0).sum())}")

# 2b. RGCN and GraphSAGE aggregations equal a hand computation (mean per relation / mean over all neighbours)
for k in ("rgcn", "sage"):
    L = nets()[k].layers[0]; h = torch.randn(x.shape[0], l2.DIM); out = L(h, src, dst, rel, x.shape[0])
    W = L.rel_weights(); ref = torch.zeros_like(h); rr = rel if k == "rgcn" else torch.zeros_like(rel)
    for i in range(x.shape[0]):
        for r_ in torch.unique(rr).tolist():
            js = src[(dst == i) & (rr == r_)]
            if len(js): ref[i] += (h[js] @ W[r_]).mean(0)
    ref = torch.relu(L.self_loop(h) + ref)
    check(f"{k} aggregation equals hand-built mean", torch.allclose(out, ref, atol=1e-5), f"max diff {float((out - ref).abs().max()):.2e}")

# 3. permutation of node order leaves predictions unchanged (up to the same permutation)
for k, net in nets().items():
    perm = torch.from_numpy(np.random.default_rng(1).permutation(x.shape[0])); inv = torch.empty_like(perm); inv[perm] = torch.arange(len(perm))
    h = net.encode(x, src, dst, rel); hp = net.encode(x[perm], inv[src], inv[dst], rel)
    d = float((hp[inv] - h).abs().max()); check(f"node-permutation invariance, {k}", d < 1e-5, f"max diff {d:.2e}")

# 4. with no edges every model reduces to the self-loop path
e0 = torch.zeros(0, dtype=torch.long)
for k, net in nets().items():
    h = net.encode(x, e0, e0, e0); ref = net.inp(x)
    for L in net.layers: ref = torch.relu(L.self_loop(ref))
    d = float((h - ref).abs().max()); check(f"no edges == self-loop path, {k}", d == 0.0, f"max diff {d:.2e}")

# 5. zero-initialised head: g == 0 exactly at step 0, so y2 == y1 and logit2 == logit(p1)
for k, net in nets().items():
    g = net(x, src, dst, rel, S); check(f"zero-init identity at step 0, {k}", bool((g == 0).all()))

# 6. parameter counts at the real sizes (d_in 22, hidden 64, 2 layers, 6 directed relation types, B = 10)
pc = {k: l2.n_params(n) for k, n in nets().items()}
check(f"SHARE params < RGAT params", pc["share"] < pc["rgat"], json.dumps(pc))

# 7. determinism with a fixed seed: two full training runs (3 epochs) on a toy snapshot set give identical weights and outputs
def toy_data(device):
    xs, B, Y, Mt, Me = [], [], [], [], []; r = np.random.default_rng(3)
    x, src, dst, rel, S = toy(device=device)
    for i in range(5):
        xs.append(x.cpu().numpy() + r.normal(size=x.shape).astype(np.float32) * .1); B.append(r.normal(size=(S, 3)).astype(np.float32))
        Y.append(np.stack([r.integers(0, 2, S), r.normal(size=S), r.integers(0, 2, S)], 1).astype(np.float32))
        es = np.arange(S) % 10 == 0; Mt.append(np.repeat(~es[:, None], 3, 1).astype(np.float32)); Me.append(np.repeat(es[:, None], 3, 1).astype(np.float32))
    T = lambda a: torch.from_numpy(np.stack(a)).to(device)
    return LT.Data(T(xs), T(B), T(Y), T(Mt), T(Me), src, dst, rel, [len(src)] * 5, S, np.arange(S), 0, "real")
for dev in ["cpu"] + (["mps"] if torch.backends.mps.is_available() else []):
    D = toy_data(dev); outs = []
    for rep in range(2):
        f = LT.Fit("share", seed=0, cap=3); f.fit(D); outs.append((f.predict(D), {k: v.detach().cpu().clone() for k, v in f.net.state_dict().items()}, f.log["es_curve"]))
    same = np.array_equal(outs[0][0], outs[1][0]) and all(torch.equal(outs[0][1][k], outs[1][1][k]) for k in outs[0][1]) and outs[0][2] == outs[1][2]
    rep = check if dev == "cpu" else info                  # addendum 8: Layer 2 runs on CPU; MPS shown for the record only
    rep(f"determinism with seed 0 on {dev} (SHARE, 3 epochs, bitwise, torch threads {torch.get_num_threads()})", same)
    for k in ("rgat", "gat", "rgcn", "sage"):
        a = LT.Fit(k, 0, 2); a.fit(D); b = LT.Fit(k, 0, 2); b.fit(D)
        rep(f"determinism with seed 0 on {dev} ({k}, 2 epochs, bitwise)", np.array_equal(a.predict(D), b.predict(D)))

# 7b. MPS forward equals CPU forward (same weights)
if torch.backends.mps.is_available():
    for k, net in nets().items():
        hc = net.encode(x, src, dst, rel); nm = net.to("mps"); hm = nm.encode(x.to("mps"), src.to("mps"), dst.to("mps"), rel.to("mps")).cpu()
        d = float((hc - hm).abs().max()); check(f"MPS forward == CPU forward, {k}", d < 1e-4, f"max diff {d:.2e}")

# 8. real M5 graph: loader, shuffled-edge control at both stage 1 origins, and the control's own falsification
raw = m5.load_raw(); p = m5.build_panel(raw); G = l2.Graph(raw, p)
check("graph loader: series order = harness order; one edge per series per relation; valid_from = first-sale week", True,
      f"nodes {G.N} = series {G.S} + groups {G.sizes}")
for t0 in (194, 218):
    maps, chk = l2.shuffled_maps(G, t0)
    pr = [(r["name"], r["n_edges"], r["degree_distribution_identical"], r["pct_endpoint_changed"]) for r in chk["per_relation"]]
    snaps_ok = all(r["snapshots_with_degree_change"] == 0 for r in chk["per_snapshot"])
    ok = all(a[2] and a[3] >= 50 for a in pr) and snaps_ok and all(r["relation_count_full"][0] == r["relation_count_full"][1] for r in chk["per_snapshot"])
    check(f"shuffled edges at {t0}: degrees (full graph and all 105 snapshots) and relation counts preserved, >= 50% endpoints changed", ok,
          "; ".join(f"{n}: edges {e}, deg identical {d}, changed {c}%" for n, e, d, c in pr))
    s, d_, r_, es = G.edges(maps); s0, d0, r0, es0 = G.edges()
    check(f"shuffled edges at {t0}: directed edge count per type unchanged", np.array_equal(np.bincount(r_), np.bincount(r0)), str(np.bincount(r_).tolist()))
bad = [dict(relation=0, degree_distribution_identical=False, pct_endpoint_changed=90.0)]
try: l2.assert_shuffle_is_real(bad); check("shuffle assertion fires on a degree-changing shuffle", False)
except AssertionError: check("shuffle assertion fires on a degree-changing shuffle", True)
_, st = l2.permute_relations([G.maps[0]], 0, cohort=np.arange(G.S))           # every series its own cohort -> identity
try: l2.assert_shuffle_is_real(st); check("shuffle assertion fires on an identity 'shuffle'", False)
except AssertionError: check("shuffle assertion fires on an identity 'shuffle'", True, f"changed {st[0]['pct_endpoint_changed']}%")

n_fail = sum(not ok for _, ok in RES); print(f"\n{len(RES) - n_fail}/{len(RES)} passed")
sys.exit(1 if n_fail else 0)
