# Environment (Phase 0, 2026-12-22)

## Machine
- macOS 27.0.1 (build 26A434), Apple silicon
- RAM: 24 GiB (hw.memsize 25769803776); CPUs: 14; torch default threads: 10
- Free disk at start: 212 GiB on /System/Volumes/Data (stop rule is under 30 GB)
- Device for all work: CPU (`torch.device("cpu")`). MPS is available on this machine and is not used.

## Python and packages
Virtual environment: `.venv`, made with `/opt/homebrew/bin/python3.11 -m venv` (`uv` is not installed). Full pin list: `requirements.lock`.

| Package | Version |
|---|---|
| Python | 3.11.15 |
| torch | 2.15.0 |
| torch_geometric | 2.8.1 |
| relbench | 3.1.0 |
| lightgbm | 4.7.0 |
| pandas | 3.1.2 |
| numpy | 2.4.6 |
| scipy | 1.17.1 |
| scikit-learn | 1.9.1 |
| pyarrow | 27.0.0 |
| psutil | 7.2.2 |

## Differences from the prompt
1. **Python.** The system `python3` is 3.14.8, too new for the torch and PyG wheels used here. Python 3.11 (Homebrew) is used instead. An older `venv/` folder made with 3.14 was already in this folder; it is left untouched and ignored by git.
2. **torch version.** `pip install torch` picked torch 2.16.0, which no longer has `torch.jit.script`. torch_geometric 2.8.1 (the newest) calls it at import and fails with:
   `AttributeError: module 'torch.jit' has no attribute 'script'. Did you mean: '_script'?`
   torch was pinned to **2.15.0**. With it PyG imports, with a `FutureWarning: torch.jit.script is deprecated`.
3. **RelBench version and API.** The installed RelBench is **3.1.0**, not a v1 package. It loads datasets from Hugging Face manifests (`relbench.load_dataset("stanford-star/relbench-v1/rel-trial")`, `ds.get_task_names()`, `ds.load_task(name)`, `ds.get_db()`, `task.get_table(split)`, `task.evaluate(pred)`). The v1 calls `relbench.datasets.get_dataset` and `relbench.tasks.get_task` do not exist in this version. The data are the RelBench v1 dataset files (`stanford-star/relbench-v1` repo).
4. **torch_frame.** Not installed. RelBench 3.1.0 reads plain parquet with pandas and does not need it to load data. The study's own feature encoder (Phase 2) replaces it.
