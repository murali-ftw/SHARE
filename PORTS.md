# Ported files

Every file copied verbatim into `src/spatial/ports/`, with source path, source commit and sha256. Copied in Phase 3 (2026-12-22) with `git show <commit>:<path>`; both source repos were only read.

| Copied to | Source path | Source commit | sha256 |
|---|---|---|---|
| src/spatial/ports/tshare_l2.py | /Users/muralik/Documents/Programs/Temporal-SHARE/src/l2.py | 7c7204f9960a235c5b53c7349b9fda006b4351bf | 7788af3dfa51c281825f5ec15142f5ee2688ad803babbfc5baa6ddd744cfd024 |
| src/spatial/ports/source_tests/tshare_test_l2.py | /Users/muralik/Documents/Programs/Temporal-SHARE/tests/test_l2.py | 7c7204f9960a235c5b53c7349b9fda006b4351bf | f5ab83360e2498103b06c15e3cf392a4671025cb9954a005158253c431877e86 |
| src/spatial/ports/hades_share.py | /Users/muralik/Documents/Programs/HADES_v4/ml/models/share.py | f6a2200d09caf0d04bba3e284b5a5023d0c4ecba | 8ebde70c1d9fddad55e34498d328aa9c5ea3ece8b46903f405bf4e964eb1caa8 |
| src/spatial/ports/hades_graph_control.py | /Users/muralik/Documents/Programs/HADES_v4/ml/models/graph_control.py | f6a2200d09caf0d04bba3e284b5a5023d0c4ecba | d81ecb572bc913c613a7892a767b3d436f353e87d51ed1070f8f923cd763896e |

Notes:
- `tshare_l2.py` is byte-identical to the Temporal-SHARE working-tree file (that file is clean against HEAD).
- `tshare_l2.py` runs `import m5` at module level, the M5 data module of its home repo. Nothing used here touches it. `spatial.ports.load_tshare_l2()` imports the file with a stand-in `m5` module that raises if any attribute is used. The copied file is not edited.
- `hades_graph_control.py` runs `from share import build_graph`. `spatial.ports.load_hades()` registers `hades_share.py` under the name `share` before importing it.
- `source_tests/tshare_test_l2.py` is the source's own test script. It needs the M5 data and the rest of the Temporal-SHARE `src/`, so it was run from a scratch copy of that repo (see reports/common/ports.md), not from here.
