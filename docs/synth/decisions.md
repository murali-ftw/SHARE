# Decisions and open items (synthetic study)

Date of first entry: 2026-12-25. Decisions are Murali's.

## Decided

1. **Synthetic data:** a generator written and frozen before any run. HADES v1 and v2 stay appendix-only. The base is the existing `planted` generator (decision 2).
2. **Code location:** SHARE4 holds a copy of branch `planted` (commit 34cf765). SHARE is not edited.
3. **Where it computes:** on the GPU machine (SSH `murali@100.108.21.69`, 12 GB card, 9 GB allocated). Every process must call `torch.cuda.set_per_process_memory_fraction(0.75)` before any other CUDA call (mandatory). Results are copied to the Mac; locks, analysis and the pinned commit stay on the Mac. No keys or passwords in chat or in files.
4. **SCG stays on the Mac CPU.** Only the synthetic study moves to the GPU. All arms of the synthetic study run on the same device.

## Open (must be settled before the addendum is locked)

5. **Null-cell delta** is degenerate (0.00001); P4 needs another delta (proposal in the stop report: 0.0334).
6. **Node features f0 to f2:** already removed in the generator on 2026-12-23 (nodes carry one constant column; `reports/planted_gates.md`, change 1, gate G7). Nothing to decide; the stop report is older than this change.
7. **Relation-aware vs relation-blind (P1)** appears only with the shared feature map. Confirm the shared map is part of the design.
8. **Device option.** Add `--device {cpu,cuda}` (default cpu, CPU results unchanged), the memory fraction, deterministic flags, and device, torch and CUDA versions in every run record. GPU results are not bit-reproducible; the addendum must say so.
9. **Memory: resolved by the GPU probe (2026-12-25).** Cell R30_heavy_distinct_g0, seed 0, validation, shared map, cap 0.75: peak GPU memory 2.34 GB (SHARE, RGAT, RGCN, SHARE shuffled), 0.27 GB (GAT), 0.23 GB (GraphSAGE); host RAM 1.86 GB. Wall seconds: SHARE 37, RGAT 41, RGCN 17, GAT 11, GraphSAGE 8, SHARE shuffled 72 (42 epochs). Run records show `git_commit: -dirty` because the GPU copy has no `.git`: the commit must be recorded in every record before any pinned run.
10. **Locked runner** (preflight, test evaluation under `LOCK_planted`, analysis) is not written.
11. **Hypotheses for when attention and the shared basis help** are written in the addendum before any test number exists.
12. **GPU sharing.** Unknown whether other jobs share the 9 GB. The runner resumes per fit.
