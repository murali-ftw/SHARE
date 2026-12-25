"""Layer 2 on M5 (prereg addendum 8): graph loader, as-of node features, controls and encoders.

PORTED (copied, not imported) from ../HADES_v4 at commit f6a2200d09caf0d04bba3e284b5a5023d0c4ecba:
  * SHARELayer            <- ml/models/share.py        (unchanged apart from exposing the attention weights for tests)
  * permute_relations,
    assert_shuffle_is_real <- ml/models/graph_control.py (one addition: optional `cohort` -> the permutation is drawn within
                              entry cohorts so that degrees are preserved at every snapshot; cohort=None is the source)
BUILT here as modifications of SHARELayer (plain torch, index_add_ / index_reduce("amax")):
  RGCNLayer (per-relation mean), RGATLayer (per-relation additive query/key, across-relation softmax, ARGAT),
  GATLayer (one free W, one attention vector, relations collapsed), SAGELayer (one free W, mean over all neighbours).
Every layer: h' = ReLU(W0 h + aggregate); with no edges h' = ReLU(W0 h)."""
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
import m5

PORT_SOURCE = {"repo": "../HADES_v4", "commit": "f6a2200d09caf0d04bba3e284b5a5023d0c4ecba",
               "files": ["ml/models/share.py (SHARELayer)", "ml/models/graph_control.py (permute_relations, assert_shuffle_is_real)"]}
G = "graphs/M5/"
RELS = ["of_item", "at_store", "in_dept"]                 # addendum 8: no in_cat / in_state
GROUP_FILES = {"of_item": ("item", "edges_series__of_item__item.csv"), "at_store": ("store", "edges_series__at_store__store.csv"),
               "in_dept": ("dept", "edges_series__in_dept__dept.csv")}
N_REL = 2 * len(RELS)                                     # 6 directed types: 0..2 series->group, 3..5 group->series
D_IN, DIM, N_LAYERS, N_BASES = 22, 64, 2, 10
KINDS = ["gat", "rgcn", "rgat", "share", "sage"]
CONDITIONS = ["real", "none", "shuffled"]
SHUFFLE_SEED = 2026

# ------------------------------------------------------------------ attention softmax (port of the SHARELayer code)
def seg_softmax(e, dst, n):
    m = torch.full((n,), float("-inf"), device=e.device, dtype=e.dtype)
    m = m.index_reduce(0, dst, e, "amax", include_self=True)
    m = torch.nan_to_num(m, neginf=0.0)
    ex = torch.exp(e - m[dst])
    den = torch.zeros(n, device=e.device, dtype=e.dtype); den.index_add_(0, dst, ex)
    return ex / den[dst].clamp(min=1e-16)

# ------------------------------------------------------------------ SHARELayer: PORTED (share.py)
class SHARELayer(nn.Module):
    def __init__(self, dim: int, n_rel: int, n_bases: int = 10, negative_slope: float = 0.2):
        super().__init__()
        self.dim, self.n_rel, self.B = dim, n_rel, n_bases
        self.slope = negative_slope
        if n_bases is None:
            self.bases = None
            self.W_r = nn.Parameter(torch.empty(n_rel, dim, dim)); nn.init.xavier_uniform_(self.W_r)
        else:
            self.bases = nn.Parameter(torch.empty(n_bases, dim, dim))
            self.coef = nn.Parameter(torch.empty(n_rel, n_bases))
            nn.init.xavier_uniform_(self.bases); nn.init.xavier_uniform_(self.coef)
        self.self_loop = nn.Linear(dim, dim, bias=True)          # W_0
        self.att_dst = nn.Parameter(torch.empty(dim)); self.att_src = nn.Parameter(torch.empty(dim))
        nn.init.normal_(self.att_dst, std=0.1); nn.init.normal_(self.att_src, std=0.1)
        self.alpha = None                                        # last attention weights (tests only)

    def rel_weights(self):
        if self.bases is None: return self.W_r
        return torch.einsum("rb,bij->rij", self.coef, self.bases)

    def score(self, hd, hs, rel):
        return F.leaky_relu((hd * self.att_dst).sum(-1) + (hs * self.att_src).sum(-1), self.slope)

    def forward(self, h, src, dst, rel, n_nodes):
        W = self.rel_weights()
        Hr = torch.einsum("nd,rde->rne", h, W)
        hs = Hr[rel, src]; hd = Hr[rel, dst]
        alpha = seg_softmax(self.score(hd, hs, rel), dst, n_nodes); self.alpha = alpha.detach()
        agg = torch.zeros(n_nodes, self.dim, device=h.device, dtype=h.dtype)
        agg.index_add_(0, dst, alpha.unsqueeze(-1) * hs)
        return F.relu(self.self_loop(h) + agg)

# ------------------------------------------------------------------ modifications of SHARELayer
class RGCNLayer(SHARELayer):
    """h' = ReLU(W0 h + sum_r (1/|N_r(i)|) sum_j W_r h_j); W_r from the same B = 10 bases; no attention."""
    def __init__(self, dim, n_rel, n_bases=10):
        super().__init__(dim, n_rel, n_bases); del self.att_dst, self.att_src
    def forward(self, h, src, dst, rel, n_nodes):
        W = self.rel_weights(); Hr = torch.einsum("nd,rde->rne", h, W); hs = Hr[rel, src]
        key = dst * self.n_rel + rel
        cnt = torch.zeros(n_nodes * self.n_rel, device=h.device, dtype=h.dtype); cnt.index_add_(0, key, torch.ones_like(hs[:, 0]))
        agg = torch.zeros(n_nodes, self.dim, device=h.device, dtype=h.dtype)
        agg.index_add_(0, dst, hs / cnt[key].unsqueeze(-1))
        return F.relu(self.self_loop(h) + agg)

class RGATLayer(SHARELayer):
    """Busbridge et al. 2019, additive: q_i^r = a_dst,r . W_r h_i, k_j^r = a_src,r . W_r h_j (kernel size 1),
    E = LeakyReLU(q + k); ARGAT normalisation (softmax over all incoming neighbours, across relations)."""
    def __init__(self, dim, n_rel, n_bases=10):
        super().__init__(dim, n_rel, n_bases)
        self.att_dst = nn.Parameter(torch.empty(n_rel, dim)); self.att_src = nn.Parameter(torch.empty(n_rel, dim))
        nn.init.normal_(self.att_dst, std=0.1); nn.init.normal_(self.att_src, std=0.1)
    def score(self, hd, hs, rel):
        return F.leaky_relu((hd * self.att_dst[rel]).sum(-1) + (hs * self.att_src[rel]).sum(-1), self.slope)

class GATLayer(SHARELayer):
    """Relation-blind: one free W, one attention vector, softmax over all neighbours, relations collapsed."""
    def __init__(self, dim, n_rel=None, n_bases=None):
        super().__init__(dim, 1, None)
    def forward(self, h, src, dst, rel, n_nodes):
        return super().forward(h, src, dst, torch.zeros_like(rel), n_nodes)

class SAGELayer(RGCNLayer):
    """GraphSAGE mean aggregator, relation-blind, no attention: h' = ReLU(W0 h + W mean_{j in N(i)} h_j)."""
    def __init__(self, dim, n_rel=None, n_bases=None):
        super().__init__(dim, 1, None)
    def forward(self, h, src, dst, rel, n_nodes):
        return super().forward(h, src, dst, torch.zeros_like(rel), n_nodes)

LAYERS = {"share": SHARELayer, "rgcn": RGCNLayer, "rgat": RGATLayer, "gat": GATLayer, "sage": SAGELayer}

class L2Net(nn.Module):
    """Shared input Linear(22 -> 64) on every node, 2 graph layers, head Linear(64 -> 3) on series nodes, zero-initialised."""
    def __init__(self, kind, d_in=D_IN, dim=DIM, n_layers=N_LAYERS, n_rel=N_REL):
        super().__init__(); self.kind = kind
        self.inp = nn.Linear(d_in, dim)
        self.layers = nn.ModuleList([LAYERS[kind](dim, n_rel, N_BASES) for _ in range(n_layers)])
        self.head = nn.Linear(dim, 3); nn.init.zeros_(self.head.weight); nn.init.zeros_(self.head.bias)
    def encode(self, x, src, dst, rel):
        h = self.inp(x)
        for L in self.layers: h = L(h, src, dst, rel, x.shape[0])
        return h
    def forward(self, x, src, dst, rel, n_series):
        return self.head(self.encode(x, src, dst, rel)[:n_series])

def n_params(net): return int(sum(p.numel() for p in net.parameters()))

# ------------------------------------------------------------------ graph loader
class Graph:
    """Fixed node table: series 0..S-1, then item, store, dept blocks. maps[j][c] = local group id of series c under RELS[j]."""
    def __init__(self, raw, p):
        ns = pd.read_csv(G + "nodes_series.csv")
        assert (ns["idx"].to_numpy() == np.arange(len(ns))).all() and (ns["id"].to_numpy() == raw.ids["series_id"].to_numpy()).all(), "series order"
        self.S = len(ns); self.maps, self.sizes, self.offsets = [], [], []; off = self.S
        first_date = np.array([str(m5.week_date(f)) for f in p.first])
        for r in RELS:
            typ, f = GROUP_FILES[r]; e = pd.read_csv(G + f); n = len(pd.read_csv(G + f"nodes_{typ}.csv"))
            assert len(e) == self.S and (np.sort(e.src.to_numpy()) == np.arange(self.S)).all(), f"{r}: exactly one edge per series"
            e = e.sort_values("src"); assert (e.valid_from.to_numpy().astype(str) == first_date).all(), f"{r}: valid_from != first-sale week"
            self.maps.append(e.dst.to_numpy().astype(np.int64)); self.sizes.append(n); self.offsets.append(off); off += n
        self.N = off; self.first = p.first.copy()

    def edges(self, maps=None):
        """Directed edge list sorted by the series' first-sale week, so that the edges active at snapshot s are a prefix.
        Returns src, dst, rel, edge_series (numpy int64)."""
        maps = self.maps if maps is None else maps; c = np.arange(self.S); S_, D_, R_, E_ = [], [], [], []
        for j, (m, o) in enumerate(zip(maps, self.offsets)):
            S_ += [c, m + o]; D_ += [m + o, c]; R_ += [np.full(self.S, j), np.full(self.S, j + len(RELS))]; E_ += [c, c]
        src, dst, rel, es = (np.concatenate(x).astype(np.int64) for x in (S_, D_, R_, E_))
        o = np.argsort(self.first[es], kind="stable")
        return src[o], dst[o], rel[o], es[o]

    def n_active_edges(self, es_sorted, s):
        return int(np.searchsorted(self.first[es_sorted], s, side="right"))

# ------------------------------------------------------------------ shuffled-edge control: PORTED (graph_control.py)
def permute_relations(rel_list, seed: int, cohort=None):
    """-> (shuffled rel arrays, per-relation stats). Degree-preserving by construction. cohort (addition): permute only
    within groups of equal cohort id, a separate permutation per relation."""
    rng = np.random.default_rng(seed)
    out, stats = [], []
    for j, r in enumerate(rel_list):
        r = np.asarray(r)
        if cohort is None: pi = rng.permutation(len(r))
        else:
            pi = np.arange(len(r))
            for k in np.unique(cohort):
                idx = np.nonzero(cohort == k)[0]; pi[idx] = idx[rng.permutation(len(idx))]
        sh = r[pi]
        n_ent = int(max(r.max(), sh.max())) + 1
        deg_before = np.bincount(r, minlength=n_ent); deg_after = np.bincount(sh, minlength=n_ent)
        stats.append(dict(relation=j, n_edges=int(len(r)), n_entities=int((deg_before > 0).sum()),
                          edges_endpoint_changed=int((sh != r).sum()), pct_endpoint_changed=round(100.0 * float((sh != r).mean()), 4),
                          degree_distribution_identical=bool(np.array_equal(deg_before, deg_after)),
                          degree_min=int(deg_before.min()), degree_max=int(deg_before.max()), degree_median=float(np.median(deg_before)),
                          expected_pct_unchanged_if_random=round(100.0 * float((deg_before.astype(float) ** 2).sum() / len(r) ** 2), 4)))
        out.append(sh)
    return out, stats

def assert_shuffle_is_real(stats, min_pct_changed=50.0):
    for s in stats:
        assert s["degree_distribution_identical"], f"relation {s['relation']}: the shuffle changed the degree distribution"
        assert s["pct_endpoint_changed"] >= min_pct_changed, f"relation {s['relation']}: only {s['pct_endpoint_changed']}% of edges changed endpoint"
    return True

def entry_cohort(first, t0):
    s0 = int(m5.train_origins(t0)[0]); big = 10 ** 6
    return np.where(first <= s0, s0, np.where(first <= t0, first, big))

def shuffled_maps(graph, t0, seed=SHUFFLE_SEED):
    """Shuffle + checks: per-relation degrees on the full graph and at every snapshot (104 training origins and t0),
    relation counts, >= 50% endpoints changed. Returns (maps, check dict)."""
    maps, stats = permute_relations(graph.maps, seed, entry_cohort(graph.first, t0)); assert_shuffle_is_real(stats)
    snaps = list(m5.train_origins(t0)) + [t0]; per_snap = []
    for j, (a, b) in enumerate(zip(graph.maps, maps)):
        bad = [int(s) for s in snaps if not np.array_equal(np.bincount(a[graph.first <= s], minlength=graph.sizes[j]),
                                                           np.bincount(b[graph.first <= s], minlength=graph.sizes[j]))]
        per_snap.append({"relation": RELS[j], "snapshots_checked": len(snaps), "snapshots_with_degree_change": len(bad),
                         "relation_count_full": [int(len(a)), int(len(b))],
                         "active_edges_at_t0": [int((graph.first <= t0).sum())] * 2,
                         "pct_endpoint_changed_among_active_at_t0": round(100 * float((a != b)[graph.first <= t0].mean()), 3)})
        assert not bad, f"{RELS[j]}: degree changed at snapshots {bad[:5]}"
    return maps, {"seed": seed, "per_relation": [dict(name=RELS[s["relation"]], **s) for s in stats], "per_snapshot": per_snap}

# ------------------------------------------------------------------ as-of node features
def prep_for(p, t0):
    s = m5.train_origins(t0); return m5.Prep().fit(p, s[0] - m5.LOOKBACK + 1, s[-1])

def series_features(p, Zp, y1, s):
    """[S, 22] for every series at snapshot s; rows of inactive series (first > s) are 0. y1 [S, 3] (NaN where inactive)."""
    S = p.units.shape[0]; act = p.first <= s; c = np.arange(S); w = s + m5.PAD
    X = np.concatenate([np.nan_to_num(y1, nan=0.),
                        np.log1p(p.units[:, s - 12:s + 1].mean(1))[:, None],
                        Zp[:, w - m5.LOOKBACK + 1:w + 1, 2].mean(1)[:, None],
                        Zp[:, w, 1][:, None],
                        m5.calendar_block(p, c, np.full(S, s))], 1).astype(np.float32)
    X[~act] = 0.; return X

def group_means(graph, Xs, act, maps=None):
    """[sum sizes, F] mean of active member series' rows under each relation (0 if no active member)."""
    maps = graph.maps if maps is None else maps; out = []
    for m, n in zip(maps, graph.sizes):
        tot = np.zeros((n, Xs.shape[1]), np.float64); np.add.at(tot, m[act], Xs[act]); k = np.bincount(m[act], minlength=n)
        out.append((tot / np.maximum(k, 1)[:, None]).astype(np.float32))
    return np.concatenate(out, 0)

def node_features(graph, p, Zp, y1, s, maps=None):
    Xs = series_features(p, Zp, y1, s); act = p.first <= s
    return np.concatenate([Xs, group_means(graph, Xs, act, maps)], 0)

def neighbour_aggregates(graph, Xs, act):
    """Tabular baseline features (b): per relation, the group mean of y1 (3) and log1p 13-week mean (1) mapped back to the series."""
    cols = Xs[:, :4]; out = []
    for m, n in zip(graph.maps, graph.sizes):
        tot = np.zeros((n, 4)); np.add.at(tot, m[act], cols[act]); k = np.bincount(m[act], minlength=n)
        out.append((tot / np.maximum(k, 1)[:, None])[m].astype(np.float32))
    A = np.concatenate(out, 1); A[~act] = 0.; return A

def base_output(y1):
    """[S, 3] base in output space: logit(p1) for activity and drop (p1 clipped to [1e-6, 1 - 1e-6]), y1 for volume."""
    y = np.nan_to_num(y1, nan=0.5).astype(np.float64); pr = np.clip(y, 1e-6, 1 - 1e-6); lg = np.log(pr / (1 - pr))
    out = np.stack([lg[:, 0], np.nan_to_num(y1[:, 1], nan=0.), lg[:, 2]], 1).astype(np.float32); return out
