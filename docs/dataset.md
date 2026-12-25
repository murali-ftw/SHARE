# SupplyGraph (SCG) dataset audit (draft)

Status: written 2026-12-25 from the files in `data/scg/` and the published paper. No model has been run. Nothing here is locked. Counts marked "from files" were read from the CSVs; the rest come from the paper or the repository page and are not verified.

## 1. What it is

SupplyGraph is a supply-chain dataset from a fast-moving consumer goods company in Bangladesh. The paper is arXiv 2401.15299; the journal version is arXiv 2411.08550. The SCG repository holds the same homogeneous files as the original SupplyGraph repository (same file sizes) and adds a heterogeneous folder. It is a superset, not a larger dataset.

## 2. Source and provenance

| Item | Value |
|---|---|
| Repository | https://github.com/ciol-researchlab/SCG (renamed from CIOL-SUST/SCG) |
| Commit copied | `28a7f9c4b99cb4ddbc4e54eb8d51ba879d569017` |
| Zenodo record | 13652825, `raw.zip` (343.9 kB, md5 `5e14f34bc528164c910ee16cf951f5a2`), CC BY 4.0, published 2024-09-03 |
| Licence on GitHub | LGPL-2.1 |
| Local copy | `data/scg/` (31 CSV files, 1.5 MB), with `README.md`, `LICENSE`, `SOURCE.txt` |
| Not copied | `code/coding_directions.md`, `fig/WHAT-M.png` |

**Licence mismatch:** Zenodo says CC BY 4.0 and GitHub says LGPL-2.1. Not resolved. It must be settled before the paper cites the data.

`data/` is git-ignored. The copy is rebuilt from the commit above.

## 3. Nodes, time and series (from files)

- 41 product nodes.
- 221 days, 2023-01-01 to 2023-08-09.
- Four temporal series per product: sales order, production, delivery to distributor, factory issue. Each exists in a unit version and a weight version.
- Temporal data: `raw/homogenoeus/Temporal Data/{Unit,Weight}` and `raw/heterogeneous/Temporal Data/{Unit,Weight}` (the folder name "homogenoeus" is spelled that way in the repository).

## 4. Edges (from files)

Homogeneous graph, edge rows by relation family:

| Family | Rows |
|---|---|
| Plant | 1,647 |
| Product group | 188 |
| Product sub-group | 52 |
| Storage location | 3,046 |
| Total | 4,933 |

- The paper's "684 unique edges" and "62 edge types" do not match the files. 62 is the number of classes inside the four families (5 + 19 + 25 + 13).
- The heterogeneous version adds plant and storage-location nodes (a 6,545-row nodes-and-edges file).
- **Relation count:** 4 families. This is below the 20 directed relation types set for the basis question, so SCG cannot test the shared basis at scale.

## 4b. Inspection findings (2026-12-25, train and validation days only)

Source: read-only inspection by Claude Code run by Murali; nothing was written. Details in [progress.md](progress.md).

- **Duplicate product:** the Nodes file lists `POP001L12P` twice, so there are 41 rows but 40 unique names. The temporal files hold 41 series, including `POP001L12P.1`, which has no node or edges of its own. Both Nodes rows carry index 12, so the edges cannot say which series they mean. Handled by decision 8 in [decisions.md](decisions.md).
- **Index alignment:** from index 20 on, node ids no longer line up with temporal column positions. Series must be joined by name, never by position. `EdgesIndex` matches `Edges` row for row.
- **Edge duplicates:** product group 6 duplicate rows, sub-group 1, plant 0, storage 0, no self-loops. All duplicates involve `POP001L12P`. Plant and storage repeat product pairs under different plant or location codes; these are not duplicates.
- **Sub-group family:** 10 product names have no sub-group edge.
- **After dropping `.1`, dedup and reverses:** 358 product-group, 96 sub-group, 3,294 plant and 6,092 storage directed edges, 9,840 in total. Three pairs in each of the group and sub-group families are stored in both directions, so dedup is repeated after adding reverses.
- **Missing and negative values:** none in either version (days 1-166).
- **Zeros, train / validation:** sales order 46.1% / 41.8%, production 61.1% / 64.1%, factory issue 41.1% / 46.9%, delivery 35.3% / 33.8%.
- **Unit versus weight:** zeros match for sales order, production and delivery. Factory issue differs on 155 product-days, all `POV005L04P`, whose weight is always zero while units are not. The unit version is used.

## 5. Published use

The paper benchmarks DCRNN, TGCN, GConvGRU, GCN, GAT, GANF, GDN, THGNN, HTGNN, HSTGCN, Ad-EHG and HRGCN. It does not use RGCN, RGAT or GraphSAGE, and has no shuffled-edge or no-edge control and no significance test. The number of seeds is not given.

## 6. Limits to carry into any claim

- One company, one country, 40 usable products (after dropping `POP001L12P.1`), 221 days.
- Rows are product-days, but there are only 41 products, so the effective sample is far smaller than the row count. See [decisions.md](decisions.md), open item 3.
- Edges are static and sit in 4 families.
- Provenance of the underlying company data is as stated by the authors and is not checked.
