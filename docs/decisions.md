# Decisions log

Each entry is dated. "Decided" items go into the SCG addendum before any lock. No model has been run.

## 2026-12-25

### Decided

1. **SHARE3 is only for the SCG implementation and nothing else** (Murali). No other dataset or code for other datasets goes here.
2. **Repository and folder structure is Murali's call.** Nothing is moved, created or branched here without his instruction.
3. **Data source:** the SCG repository at commit `28a7f9c4b99cb4ddbc4e54eb8d51ba879d569017`, data files only, copied into `data/scg/`. No code from it was run. Details in [dataset.md](dataset.md).
4. **Frozen model and training settings** (hidden 64, depth 3, 10 seeds, the optimiser and early-stopping rules, the six comparisons) are those of the SHARE repository, branch `testing`. They are not copied here and not changed.
5. **Claim wording** follows the AdventureWorks addendum section 11. "SHARE works" is not claimed unless SHARE beats both RGCN and RGAT with both intervals clear of zero; "no detectable difference" is never read as equivalence.

### Proposed, not yet run

6. **Split by day:** train 1-121, validation 122-166, test 167-221. See [usecase.md](usecase.md) section 1.
7. **Candidate tasks T1-T5** as written in [usecase.md](usecase.md). Which survive is decided from train and validation counts only.

### Open

1. **Licence:** Zenodo says CC BY 4.0, GitHub says LGPL-2.1. Check before the paper cites the data.
2. **Where the SCG code lives:** not decided. Murali decides.
3. **Bootstrap unit:** the rows are product-days but there are only 41 products. The entity bootstrap must resample products (or whole-product blocks), not rows. To be fixed in the addendum before any run.
4. **Relation types:** 4 families, below the 20 directed types set for the basis question. SCG is a supporting dataset for the graph-versus-controls question.
