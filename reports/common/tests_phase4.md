# Phase 4 unit tests (2026-12-22)

Command: `.venv/bin/python -m pytest tests` (run as two parallel parts: `tests/test_leakage_real.py`, which loads rel-trial, and the rest). CPU only; `torch.use_deterministic_algorithms(True)` in `tests/test_models.py` (no op raised under it).

**Result: 49 passed, 0 failed** (44 in 9.4 s, 5 in 6.3 s).

## Parameter counts (graph layers only, hidden 64, B = 10, rel-trial's 30 directed edge types)

| Model | One layer | Two layers |
|---|---|---|
| SHARE | 45,548 | 91,096 |
| RGCN | 45,420 | 90,840 |
| RGAT | 49,260 | 98,520 |
| GAT | 8,384 | 16,768 |
| GraphSAGE | 8,256 | 16,512 |

SHARE - RGCN = 2 x 64 per layer (one attention vector); RGAT - RGCN = 2 x 64 x 30 per layer (one per relation). The feature encoder and head are the same for every model; full-model counts on rel-trial are in `reports/feasibility.md` (Phase 6).

## What each test checks

| Prompt item | Test |
|---|---|
| Output shapes | `test_models.py::test_output_shapes` (5 models; zero-init head gives 0 at step 0) |
| Parameter counts SHARE vs RGAT vs RGCN, edge type count | `test_parameter_counts_at_30_relations` (table above) |
| Basis sharing | `test_basis_sharing`: changing one basis changes W_r of more than one relation, and the layer output for messages of two different relations |
| Attention softmax | `test_attention_sums_to_one_across_relations` for SHARE, RGAT and GAT: weights sum to 1 over each node's incoming edges across relations; for SHARE and RGAT they do not sum to 1 within each relation separately. See the note below on RGAT |
| No-edge = self-loop path | `test_no_edge_equals_self_loop_path`: edges dropped == seed-only sampling == ReLU(W0 ...) by hand, exactly |
| Shuffle: degrees, counts, >= 50% changed | `test_controls.py::test_toy_shuffle_...`, `test_leakage_real.py::test_real_shuffle_...` (all 15 FKs of rel-trial: 97.81% to 100.00% changed), `test_shuffle_assertion_fires` |
| Shuffled graph passes the leakage test | `test_shuffled_mini_graph_has_no_future_rows` (run seeds 0, 1, 2; exact match to brute force), `test_leakage_real.py::test_real_val_seeds_no_future[shuffled-*]` (200 val seeds per task) |
| Determinism (same seed, same process) | `test_determinism_same_process` (5 models, 3 AdamW steps, bitwise equal outputs and weights) |
| Gradient reaches all parameters | `test_gradient_reaches_every_parameter` (5 models; 3-hop batch so all 8 toy relations occur; head weight set non-zero because the zero-init head blocks upstream gradients at step 0 by design) |
| Overfit 32 samples | `test_overfit_32_samples` (5 models, random binary labels, BCE < 0.05 and 100% accuracy after 300 AdamW steps at lr 1e-2) |
| Ported code equals its source | `test_ported_share_layer_matches_hades_original`, `test_ported_permutation_matches_between_sources` |

Note on RGAT. Phase 4 asks that attention "sums to 1 ... per relation-group for RGAT", but the Phase 3 spec defines RGAT as the ARGAT variant with the softmax across relations (and excludes WIRGAT, whose softmax is per relation). The test follows the Phase 3 spec: RGAT weights sum to 1 over all incoming edges across relations, and the test confirms they are not normalised per relation.

## pytest output

```
tests/test_controls.py::test_toy_shuffle_preserves_degrees_counts_and_changes_half PASSED
tests/test_controls.py::test_shuffle_assertion_fires PASSED
tests/test_controls.py::test_ported_permutation_matches_between_sources PASSED
tests/test_controls.py::test_shuffled_mini_graph_has_no_future_rows[0] PASSED
tests/test_controls.py::test_shuffled_mini_graph_has_no_future_rows[1] PASSED
tests/test_controls.py::test_shuffled_mini_graph_has_no_future_rows[2] PASSED
tests/test_features.py::test_feature_rules PASSED
tests/test_features.py::test_age PASSED
tests/test_graph.py::test_mini_graph_shape PASSED
tests/test_graph.py::test_no_future_rows_within_two_hops[100] PASSED
tests/test_graph.py::test_no_future_rows_within_two_hops[1] PASSED
tests/test_graph.py::test_known_future_rows_are_blocked PASSED
tests/test_graph.py::test_sampler_without_replacement_and_seeded PASSED
tests/test_models.py::test_output_shapes[share] PASSED
tests/test_models.py::test_output_shapes[rgcn] PASSED
tests/test_models.py::test_output_shapes[rgat] PASSED
tests/test_models.py::test_output_shapes[gat] PASSED
tests/test_models.py::test_output_shapes[sage] PASSED
tests/test_models.py::test_parameter_counts_at_30_relations PASSED
tests/test_models.py::test_basis_sharing PASSED
tests/test_models.py::test_attention_sums_to_one_across_relations[share] PASSED
tests/test_models.py::test_attention_sums_to_one_across_relations[rgat] PASSED
tests/test_models.py::test_attention_sums_to_one_across_relations[gat] PASSED
tests/test_models.py::test_no_edge_equals_self_loop_path[share] PASSED
tests/test_models.py::test_no_edge_equals_self_loop_path[rgcn] PASSED
tests/test_models.py::test_no_edge_equals_self_loop_path[rgat] PASSED
tests/test_models.py::test_no_edge_equals_self_loop_path[gat] PASSED
tests/test_models.py::test_no_edge_equals_self_loop_path[sage] PASSED
tests/test_models.py::test_determinism_same_process[share] PASSED
tests/test_models.py::test_determinism_same_process[rgcn] PASSED
tests/test_models.py::test_determinism_same_process[rgat] PASSED
tests/test_models.py::test_determinism_same_process[gat] PASSED
tests/test_models.py::test_determinism_same_process[sage] PASSED
tests/test_models.py::test_gradient_reaches_every_parameter[share] PASSED
tests/test_models.py::test_gradient_reaches_every_parameter[rgcn] PASSED
tests/test_models.py::test_gradient_reaches_every_parameter[rgat] PASSED
tests/test_models.py::test_gradient_reaches_every_parameter[gat] PASSED
tests/test_models.py::test_gradient_reaches_every_parameter[sage] PASSED
tests/test_models.py::test_overfit_32_samples[share] PASSED
tests/test_models.py::test_overfit_32_samples[rgcn] PASSED
tests/test_models.py::test_overfit_32_samples[rgat] PASSED
tests/test_models.py::test_overfit_32_samples[gat] PASSED
tests/test_models.py::test_overfit_32_samples[sage] PASSED
tests/test_models.py::test_ported_share_layer_matches_hades_original PASSED
============================== 44 passed in 9.36s ==============================
tests/test_leakage_real.py::test_real_val_seeds_no_future[real-study-outcome] PASSED
tests/test_leakage_real.py::test_real_val_seeds_no_future[real-study-adverse] PASSED
tests/test_leakage_real.py::test_real_val_seeds_no_future[shuffled-study-outcome] PASSED
tests/test_leakage_real.py::test_real_val_seeds_no_future[shuffled-study-adverse] PASSED
tests/test_leakage_real.py::test_real_shuffle_preserves_degrees_counts_and_changes_half PASSED
============================== 5 passed in 6.27s ===============================
```
