# Decisions log

Each entry is dated. "Decided" items go into the SCG addendum before any lock. No model has been run.

## 2026-12-25

### Decided

1. **SHARE3 is only for the SCG implementation and nothing else** (Murali). No other dataset or code for other datasets goes here.
2. **Repository and folder structure is Murali's call.** Nothing is moved, created or branched here without his instruction.
3. **Data source:** the SCG repository at commit `28a7f9c4b99cb4ddbc4e54eb8d51ba879d569017`, data files only, copied into `data/scg/`. No code from it was run. Details in [dataset.md](dataset.md).
4. **Frozen model and training settings** (hidden 64, depth 3, 10 seeds, the optimiser and early-stopping rules, the six comparisons) are those of the SHARE repository, branch `testing`. They are not copied here and not changed.
5. **Claim wording** follows the AdventureWorks addendum section 11. "SHARE works" is not claimed unless SHARE beats both RGCN and RGAT with both intervals clear of zero; "no detectable difference" is never read as equivalence.

6. **Split by day:** train 1-121, validation 122-166, test 167-221, with the last day of each split dropped because its t+1 label falls in the next split. See [usecase.md](usecase.md) section 1.
7. **Candidate tasks T1-T5** as written in [usecase.md](usecase.md).
8. **Drop `POP001L12P.1`** (Murali, 2026-12-25). Keep the unsuffixed `POP001L12P`, 40 products. The edges cannot say which of the two series they mean, so this is a stated limitation.
9. **All five tasks go to the validation gate** (Murali, 2026-12-25). The gate decides which tasks get test numbers. For T3-T5 it uses validation NMAE with the same 2-times-SD rule.
10. **Join series by name, never by position.** Node ids do not match temporal column positions from index 20 on.
11. **Use the unit version** of the temporal data. In the weight version `POV005L04P` has factory issue always zero.
12. **Edges:** remove exact duplicate rows within a family (all involve `POP001L12P`). Keep repeated product pairs under different plant or location codes as separate edges. Stored edges are one-directional, so reverses are added: 4 families, 8 directed types. After adding reverses, dedup again, because three pairs in each of the product group and sub-group families are stored in both directions. Result: 358, 96, 3,294 and 6,092 directed edges, 9,840 in total (rerun, 2026-12-25). The dedup key includes the plant or storage code; without it the counts fall to 2,504.
13. **Full-neighbourhood path instead of sampling** (2026-12-25). The frozen fanout [10, 10, 10] does not fit this graph: each product links to a median of 37 of the other 39, so [10, 10, 10] reaches about 114,361 nodes per seed (about 490 GB). Each seed (product, day) instead uses the full same-day graph of 40 nodes and 9,840 edges, no sampling. Depth 3, hidden 64, batch 512 seeds and the optimiser stay frozen. This is a stated deviation from AdventureWorks. Probe on train seeds, one epoch: SHARE 7.6 GB and 13.3 s, RGCN 4.9 GB and 4.2 s, RGAT 9.6 GB and 15.8 s.
14. **Shuffled arm:** one arm only. One permutation per seed, the same on every day, targets permuted within each family, degrees kept, reverse edges mirrored, no self-loops. Global shuffle is dropped because cohort and global coincide when the same edge list repeats every day. **Known weakness:** 88% of product pairs are linked in some family, and after shuffling 86% of linked pairs are still linked (81% of storage and 60% of plant edges unchanged). The real-versus-shuffled contrast is therefore weak and is reported with that caveat. It does not gate.
15. **SCG gate rule** (Murali, 2026-12-25, set before any SCG fit exists; changed from AdventureWorks for the structural reason in item 14). On validation, per task: (a) SHARE with real edges must beat SHARE with no edges by more than 2 times the larger seed SD; (b) LightGBM with neighbour aggregates must differ from SHARE with real edges by more than 2 times the SD of SHARE real. Seeds 0-9. Arms: SHARE real, SHARE no edges, LightGBM with aggregates. 5 tasks x 3 arms x 10 seeds = 150 fits. Tasks that fail are reported as "no usable signal" and no test numbers are opened. Because the gate does not use the shuffle, passing it says that neighbours' features carry signal, not that the specific wiring matters; the addendum says so.
16. **Bootstrap unit** (Murali, 2026-12-25): resample whole products (40 clusters), 2,000 resamples, a fixed seed, plus the paired seed t-interval over seeds 0-9, as in AdventureWorks. Limitation: days within a product and products within a day are correlated, so intervals are approximate. Equivalence margin: 0.01 absolute, for ROC-AUC and for NMAE.
17. **T3-T5 targets** are standardised with the train mean and SD for every arm, predictions are rescaled, and NMAE (MAE divided by the mean actual of the split scored) is computed in original units. The optimiser and learning rate stay frozen.
18. **Main run per task:** SHARE, RGCN, RGAT, GAT and GraphSAGE on real edges; SHARE shuffled; SHARE no edges; LightGBM on own features; LightGBM with aggregates; seeds 0-9 = 90 fits per task.

21. **Olist licence and location** (2026-12-26): the Brazilian E-Commerce Public Dataset by Olist (Kaggle, olistbr/brazilian-ecommerce) is licensed CC BY-NC-SA 4.0, read from the Kaggle page. Non-commercial and share-alike: fine for a research paper, to be cited with attribution; no redistribution of the raw files from this repository. The 9 CSVs are in `data/olist/raw/` (git-ignored). No Olist label or task has been looked at yet.

22. **Olist design choices** (Murali, 2026-12-26, after the audit `docs/olist/audit.md`): (a) relation set = 18 directed types: 9 FK pairs, with zip-prefix nodes derived from the distinct prefixes in geolocation and category nodes from the translation table; the 278 customer and 7 seller zip prefixes without a match, and the 13 products without a translation, stay unlinked. Fixed before any gate. (b) Late-delivery labels are kept as they are, including 3,852 train and 1,701 validation orders delivered after their own split ended; disclosed in the report; test labels are never used for training. (c) A second audit for task O2 (review score <= 2) runs on train and validation only, with the same rules; test stays closed. (d) Olist code lives in the SHARE repository, branch `testing`, `scripts/07-olist`; data in SHARE3, read via `OLIST_DATA`.

23. **Olist gate and arms; synth tabular arm** (Murali, 2026-12-26): (a) Olist gate keeps criterion (a) only; criterion (b) of AW is reported, not gated (it removes ties, which are valid results). (b) Olist adds a LightGBM arm with strictly time-gated seller and product history (+10 fits per task). (c) The synthetic study (SHARE4, `synth2`) adds a LightGBM arm with rich per-relation aggregates (count, mean, SD, max, min): 10 arms, 1,400 fits.

### Incident

19. **2026-12-25:** the existing AdventureWorks test `test_test_split_locked` (tests/aw/test_aw_loader.py) expects a refusal, but `prereg/LOCK_aw` now exists, so it loaded the test labels of AW task D into memory. Nothing was printed or computed, and D left the plan at the validation gate, so no test number from D exists. Fix: add the "skip if the lock exists" guard that other AW tests have. Until then, do not run `tests/aw`. No SCG test labels were read.

### Closed

20. **SCG closed at the validation gate** (Murali, 2026-12-25). All five tasks fail the gate of item 15 on validation (150 fits, seeds 0-9, report in the SHARE repository at `docs/06-supplygraph/gates.md`). Rule (a) fails everywhere: SHARE on real edges does not beat SHARE with no edges by more than 2 times the larger seed SD (T1 AUC 0.9177 vs 0.9197; T2 0.8063 vs 0.7958; NMAE real vs no edges T3 0.685 vs 0.632, T4 0.765 vs 0.635, T5 0.508 vs 0.381; real is worse on T1, T3, T4 and T5). Rule (b): LightGBM with aggregates beats SHARE real on all five (T3 to T5 beyond the threshold). All five are "no usable signal"; no SCG test label is opened and no main run is done. Thresholds, arms and tasks are not changed after seeing these numbers. The wording stays: inconclusive, not evidence that the graph carries no signal. Not claimed: that supply-chain links are useless. Hypothesis, not tested: small data (about 4,800 training rows, 40 products), a near-complete graph (88% of product pairs linked) and a one-day horizon with strong own-history features leave little for the graph. A validation-only comparison of RGCN, RGAT, GAT and GraphSAGE was offered and not run. The gate results are reported in the appendix as a validation-only result.

### Open

1. **Licence:** Zenodo says CC BY 4.0, GitHub says LGPL-2.1. Check before the paper cites the data.
2. **Where the SCG code lives:** decided, plan B (SHARE branch `testing`). SCG is closed, see item 20.
3. **Attention and basis recording:** moved to the synthetic study (SHARE4). Whether each SHARE, RGAT and RGCN fit saves per-relation attention summaries and the SHARE basis coefficients. Murali decides before the code commit is pinned.
4. **Relation types:** 4 families, below the 20 directed types set for the basis question. SCG is a supporting dataset for the graph-versus-controls question.
