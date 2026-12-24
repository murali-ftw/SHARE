# Ports: what each source contains (Phase 3, 2026-12-22)

Both sources were only read (`git show`, `cat`). Nothing was written into either repository.

## Sources inspected

| Source | Commit | File |
|---|---|---|
| Temporal-SHARE | 7c7204f9960a235c5b53c7349b9fda006b4351bf (HEAD; `src/l2.py` and `tests/test_l2.py` clean against HEAD) | `src/l2.py`, `tests/test_l2.py` |
| HADES_v4 | f6a2200d09caf0d04bba3e284b5a5023d0c4ecba | `ml/models/share.py`, `ml/models/graph_control.py` |

## Inventory

| Piece | HADES_v4 `share.py` / `graph_control.py` | Temporal-SHARE `l2.py` | Used here |
|---|---|---|---|
| SHARE layer (B bases, one relation-blind attention vector, softmax across relations) | `SHARELayer(dim, n_rel, n_bases=10)`; `n_bases=None` gives SHARE-lite | `SHARELayer`, port of HADES with the scorer split into `score()`, the softmax into `seg_softmax()`, and the attention weights kept in `.alpha` | l2 `SHARELayer`, B = 10 (no SHARE-lite) |
| RGCN layer (basis W_r, per-relation mean) | absent | `RGCNLayer(SHARELayer)` | l2 |
| RGAT layer (ARGAT: per-relation additive query/key, softmax across relations, basis W_r) | absent | `RGATLayer(SHARELayer)` | l2 |
| GAT layer (one free W, one attention vector, relations collapsed) | absent | `GATLayer(SHARELayer)` | l2 |
| GraphSAGE layer (mean, relation-blind, no attention) | absent | `SAGELayer(RGCNLayer)` | l2 |
| Full model wrapper | `SHARE` (4 layers, hidden 128, TCN channel input; M5/HADES-specific) | `L2Net` (input Linear 22 -> 64, 2 layers, head 64 -> 3 zero-init; M5-specific) | neither; new adapter `spatial.models.common.GraphModel` |
| No-edge control | none (no code needed) | the layers with empty edge tensors reduce to ReLU(W0 h) (tested in the source) | same, plus seed-only sampling (`spatial.controls`) |
| Shuffled-edge control | `permute_relations(rel_list, seed)`, `assert_shuffle_is_real(stats, min_pct_changed=50)`; also `shuffled_world` and relation-drop code (HADES graph format, not used) | `permute_relations(rel_list, seed, cohort=None)` (cohort=None identical to HADES, tested), `assert_shuffle_is_real`, `shuffled_maps` (M5-specific) | HADES `permute_relations` and `assert_shuffle_is_real`, applied per FK by `spatial.controls.shuffle_graph` |

## Layer interface (all five, unchanged from the source)

`Layer(dim, n_rel, n_bases)`; `forward(h [N, dim], src [E], dst [E], rel [E], n_nodes) -> [N, dim]`; edges point src -> dst; update `ReLU(W0 h + aggregate)` with `W0 = nn.Linear(dim, dim, bias=True)`. GAT and GraphSAGE ignore `n_rel` and `n_bases` (one free W). SHARE, RGCN and RGAT form `W_r = sum_b coef[r, b] * bases[b]`.

## Checks against the Phase 3 spec

- SHARE: `e_ij = LeakyReLU(att_dst . W_r h_i + att_src . W_r h_j)` (that is, `a^T [W_r h_i || W_r h_j]` with one vector `a = [att_dst; att_src]`); softmax over all incoming edges of i across relations; `h_i' = ReLU(W0 h_i + sum alpha_ij W_r h_j)`. Matches.
- RGCN: `ReLU(W0 h_i + sum_r mean_{j in N_r(i)} W_r h_j)`, basis W_r. Matches.
- RGAT: per-relation `att_dst[r]`, `att_src[r]`, same scorer form, softmax across relations (ARGAT), basis W_r. It differs from SHARE only in the scorer. Matches. Not WIRGAT.
- GAT: one W, one attention vector, relations collapsed. GraphSAGE: `ReLU(W0 h + W mean_j h_j)`. Match.
- Model adapter (new): FeatureEncoder (`spatial.features`) -> 2 layers, hidden 64 -> head `Linear(64, 1)` with weight and bias zero-initialised, on the seed nodes.

## Source unit tests (run before adapting)

`tests/test_l2.py` is a script (PASS/FAIL lines), not a pytest file. It needs the M5 data and other Temporal-SHARE modules (`m5`, `l2_train`, `l1_models`, polars), so it was run from a scratch copy of Temporal-SHARE's `src/`, `tests/`, `graphs/` and `db/M5/`, with Temporal-SHARE's own `venv` (Python 3.14) and `PYTHONDONTWRITEBYTECODE=1`. To keep to CPU only, a `sitecustomize.py` made `torch.backends.mps.is_available()` return False; the test file was not edited. Result: **38/38 passed** (the "43" at last report includes 5 MPS-vs-CPU forward checks, which do not run without MPS). Summary lines:

```
PASS  shape gat|rgcn|rgat|share|sage
PASS  attention sums to 1 per node, share|rgat|gat
PASS  rgcn|sage aggregation equals hand-built mean
PASS  node-permutation invariance, (5 models)
PASS  no edges == self-loop path, (5 models)
PASS  zero-init identity at step 0, (5 models)
PASS  SHARE params < RGAT params   [{"gat": 18435, "rgcn": 92027, "rgat": 93563, "share": 92283, "sage": 18179}]
PASS  determinism with seed 0 on cpu (share 3 epochs; rgat, gat, rgcn, sage 2 epochs; bitwise)
PASS  graph loader ...; shuffled edges at 194 and 218 (degrees, counts, >= 50% changed); directed edge counts unchanged
PASS  shuffle assertion fires on a degree-changing shuffle; on an identity 'shuffle'
38/38 passed
```

HADES_v4 has no test file for `share.py` or `graph_control.py` at f6a2200 (`git ls-tree` search). Its pieces are covered here by `tests/test_models.py::test_ported_share_layer_matches_hades_original` (HADES `SHARELayer` and the l2 port give identical outputs with the same weights) and `tests/test_controls.py::test_ported_permutation_matches_between_sources`.

## How the copies are imported

`tshare_l2.py` runs `import m5` at module level. `spatial.ports.load_tshare_l2()` provides a stand-in `m5` that raises on any use; no function used here touches it. `hades_graph_control.py` runs `from share import build_graph`; `spatial.ports.load_hades()` provides `hades_share.py` under that name. File hashes are in `PORTS.md`.

## Shuffle as applied to rel-trial

One relation = one FK (15). The parent column over the FK's edge rows is permuted with the ported `permute_relations` (seed 2026 + run seed); the child endpoint and the edge time stay on the edge row; the reverse type is rebuilt from the permuted forward type. Per-relation counts and every node's degree are preserved on the full graph; 97.8% to 100% of endpoints change per FK (run seed 0). See `reports/shuffle_visibility.md` for a property of this shuffle under time masking: on validation seeds the shuffled graph shows about twice as many neighbours at seed time as the real graph.
