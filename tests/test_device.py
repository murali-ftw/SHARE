"""The --device option of the planted runner. CPU only, except one test that needs a GPU (skipped without one).

Fits here use a small planted cell (300 nodes, 3 relations) and 2 epochs: they check the code, they are not results.
Each runs in a fresh process through planted_runner.main, as in a batch.
"""
import io
import json
import math
import os
import shutil
import subprocess
import sys
import tarfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
import torch

from spatial import devices, planted_runner as P
from spatial.code_version import code_version

REPO = Path(__file__).resolve().parents[1]
BEFORE = "5214784"  # last commit before the device option

# argv: out dir, JSON list of [name, runner arguments]
FITS = """
import json, sys
from pathlib import Path
from spatial import planted, planted_runner as P
planted.cell_from_name = lambda name: planted.Cell(R=3, skew="heavy", regime="distinct", n_nodes=300, total_rows=9000)
def run(out, fits):
    for name, args in fits:
        if "lgbm" not in name:
            from spatial import train
            train.SETTINGS["max_epochs"] = 2
        assert P.main(["fit", "--cell", "tiny", "--seed", "0", "--out", str(Path(out) / f"{name}.json"), *args]) == 0
"""
RUN = FITS + "\nrun(sys.argv[1], json.loads(sys.argv[2]))\n"


def python(code, src, *args):
    env = dict(os.environ, PYTHONPATH=str(src))
    env.pop("CUBLAS_WORKSPACE_CONFIG", None)
    return subprocess.run([sys.executable, "-c", code, *map(str, args)], capture_output=True, text=True, env=env,
                          timeout=600)


# ---- the default path is unchanged -----------------------------------------------------------------------------
GRAPH_FITS = [[f"{m}_real", ["--model", m, "--shared-map"]] for m in P.GRAPH_MODELS] + [
    ["share_none", ["--model", "share", "--mode", "none", "--shared-map"]],
    ["share_shuffled", ["--model", "share", "--mode", "shuffled_cohort", "--shared-map"]],
    ["share_ownmap", ["--model", "share"]]]
LGBM_FITS = [[m, ["--model", m, "--mode", "tabular"]] for m in P.LGBM_MODELS]
NEW_KEYS = {"memory_fraction", "torch_version", "cuda_version", "gpu_name", "tree_state"}
VOLATILE = {"seconds_load_and_build", "seconds_total", "wall_seconds", "peak_rss_gb", "git_commit",
            "git_commit_planted", "predictions_file"}
VOLATILE_EPOCH = {"seconds", "seconds_train", "seconds_val", "rss_gb_so_far"}


@pytest.fixture(scope="module")
def old_and_new(tmp_path_factory):
    root = tmp_path_factory.mktemp("before_after")
    tar = subprocess.run(["git", "-C", str(REPO), "archive", BEFORE, "src"], capture_output=True, check=True).stdout
    with tarfile.open(fileobj=io.BytesIO(tar)) as t:
        t.extractall(root / "code", filter="data")
    assert not (root / "code/src/spatial/devices.py").exists()
    jobs = []
    for side, src in (("old", root / "code/src"), ("new", REPO / "src")):
        (root / side).mkdir()
        jobs += [(src, root / side, GRAPH_FITS), (src, root / side, LGBM_FITS)]  # torch and LightGBM apart
    with ThreadPoolExecutor(2) as ex:
        for r in ex.map(lambda j: python(RUN, j[0], j[1], json.dumps(j[2])), jobs):
            assert r.returncode == 0, r.stderr[-3000:]
    return root / "old", root / "new"


@pytest.mark.parametrize("name", [n for n, _ in GRAPH_FITS + LGBM_FITS])
def test_default_cpu_output_is_identical_to_the_code_before(old_and_new, name):
    (old, a), (new, b) = [(json.loads((d / f"{name}.json").read_text()), np.load(d / f"{name}.npz"))
                          for d in old_and_new]
    added = NEW_KEYS if name not in P.LGBM_MODELS else NEW_KEYS | {"device", "git_commit"}
    assert set(new) - set(old) == added and set(old) <= set(new)

    def stable(rec):
        rec = {k: v for k, v in rec.items() if k not in VOLATILE | added}
        if "epochs" in rec:
            rec["epochs"] = [{k: v for k, v in e.items() if k not in VOLATILE_EPOCH} for e in rec["epochs"]]
        return rec

    assert stable(old) == stable(new)  # losses and metrics per epoch as exact floats, settings, config hash
    assert sorted(a.files) == sorted(b.files) and "val_pred" in a.files
    for k in a.files:
        assert a[k].dtype == b[k].dtype and a[k].tobytes() == b[k].tobytes(), k
    assert new["device"] == "cpu" and new["torch_version"] == torch.__version__
    assert new["memory_fraction"] is new["cuda_version"] is new["gpu_name"] is None


# ---- the cuda path, with torch.cuda mocked ---------------------------------------------------------------------
# Every function of torch.cuda is wrapped before `spatial` is imported, so the list holds each call in order. The
# GPU itself is stood in for by the CPU; creating the device object is logged too, since no tensor or model can be
# placed on the GPU before it exists.
MOCKED = """
import functools, inspect, json, os, sys, torch, warnings
calls = []
FAKE = dict(set_per_process_memory_fraction=lambda *a: [warnings.warn("mock GPU warning") for _ in range(3)] and None,
            get_device_name=lambda *a: "Mock GPU", max_memory_allocated=lambda *a: 3 * 2**30)
def wrap(name, f):
    @functools.wraps(f)
    def g(*a, **k):
        calls.append([name, [repr(x) for x in a]])
        return f(*a, **k)
    return g
for name, f in list(vars(torch.cuda).items()):
    if inspect.isfunction(f):
        setattr(torch.cuda, name, wrap(name, FAKE.get(name, f)))
real_deterministic = torch.use_deterministic_algorithms
def deterministic(mode, *, warn_only=False):
    calls.append(["deterministic", [mode, warn_only, os.environ.get("CUBLAS_WORKSPACE_CONFIG")]])
    real_deterministic(mode, warn_only=warn_only)
torch.use_deterministic_algorithms = deterministic
""" + FITS + """
from spatial import devices
devices._torch_device = lambda name: (calls.append(["device", [name]]), torch.device("cpu"))[1]
run(sys.argv[1], json.loads(sys.argv[2]))
print("CALLS" + json.dumps(calls))
"""
CUDA_FIT = [["fit", ["--model", "share", "--shared-map", "--device", "cuda"]]]


def mocked_calls(src, out):
    r = python(MOCKED, src, out, json.dumps(CUDA_FIT))
    assert r.returncode == 0, r.stderr[-3000:]
    return json.loads(r.stdout.split("CALLS")[1])


def check_fraction_is_first(calls):
    assert calls, "no torch.cuda call at all"
    assert calls[0] == ["set_per_process_memory_fraction", ["0.75"]], f"first CUDA call is {calls[0]}"


def test_memory_fraction_is_the_first_cuda_call(tmp_path):
    calls = mocked_calls(REPO / "src", tmp_path)
    check_fraction_is_first(calls)
    names = [c[0] for c in calls]
    assert calls[1] == ["deterministic", [True, True, ":4096:8"]]  # CUBLAS set by then, warn_only
    assert all(c[1][:2] == [True, True] for c in calls if c[0] == "deterministic")
    assert names.index("device") < names.index("manual_seed_all") < names.index("max_memory_allocated")
    rec = json.loads((tmp_path / "fit.json").read_text())
    assert rec["device"] == "cuda" and rec["memory_fraction"] == 0.75 and rec["gpu_name"] == "Mock GPU"
    assert rec["torch_version"] == torch.__version__ and "cuda_version" in rec
    assert rec["peak_gpu_memory_gb"] == 3.0
    count = {w["message"]: w["count"] for w in rec["warnings"]}
    assert count["mock GPU warning"] == 3
    assert any("index_reduce" in m for m in count)  # a warning torch itself gives during training


CALL = "torch.cuda.set_per_process_memory_fraction(MEMORY_FRACTION)"


@pytest.mark.parametrize("bad", ["pass", f"torch.cuda.is_available(); {CALL}", f"torch.manual_seed(0); {CALL}"])
def test_the_check_catches_a_missing_or_late_memory_fraction(tmp_path, bad):
    src = tmp_path / "src"
    shutil.copytree(REPO / "src", src, ignore=shutil.ignore_patterns("__pycache__"))
    f = src / "spatial/devices.py"
    text = f.read_text()
    assert text.count(CALL) == 1
    f.write_text(text.replace(CALL, bad))
    with pytest.raises(AssertionError, match="first CUDA call is"):
        check_fraction_is_first(mocked_calls(src, tmp_path))


# ---- no silent fallback ----------------------------------------------------------------------------------------
def test_cuda_unavailable_is_a_clear_error_and_leaves_no_record(tmp_path):
    code = "import torch\ndef no(): raise RuntimeError('No CUDA GPUs are available')\ntorch.cuda._lazy_init = no\n" \
           "import torch.cuda.memory as m; m._lazy_init = no\n" + RUN
    r = python(code, REPO / "src", tmp_path, json.dumps(CUDA_FIT))
    assert r.returncode != 0
    assert "DeviceUnavailable: --device cuda was requested" in r.stderr and "Not falling back to cpu" in r.stderr
    assert not list(tmp_path.iterdir())


def test_unknown_device_is_refused():
    with pytest.raises(ValueError, match="device must be one of"):
        devices.setup("mps")
    assert P.DEVICES == devices.DEVICES


def test_lightgbm_refuses_cuda(tmp_path):
    with pytest.raises(ValueError, match="runs on the CPU only"):
        P.main(["fit", "--cell", "R30_heavy_distinct_g0", "--model", "lgbm_snapshot", "--seed", "0", "--device", "cuda",
                "--out", str(tmp_path / "x.json")])


# ---- batches ---------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("args, graph_device", [([], "cpu"), (["--device", "cuda"], "cuda")])
def test_batch_passes_the_device_to_every_fresh_process(tmp_path, monkeypatch, args, graph_device):
    seen = {}

    def fake_run(cmd, **kw):
        a = {k: v for k, v in zip(cmd, cmd[1:]) if k.startswith("--")}
        seen[a["--model"]] = a["--device"]
        Path(a["--out"]).write_text(json.dumps(dict(val_metric=0.5, peak_rss_gb=1.0, device=a["--device"])))
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(P, "OUT", tmp_path)
    monkeypatch.setattr(P, "lock_sweep_present", lambda: False)
    monkeypatch.setattr(P.subprocess, "run", fake_run)
    assert P.main(["batch", "--plan", "timing1", *args]) == 0
    assert seen == {**{m: graph_device for m in P.GRAPH_MODELS}, **{m: "cpu" for m in P.LGBM_MODELS}}


def test_batch_does_not_resume_over_records_of_another_device(tmp_path):
    kw = dict(out_root=tmp_path, log=lambda s: None, sweep_done=lambda: True, lock_present=lambda: False,
              spawn_fit=lambda f, d: pytest.fail("no fit may run"))
    (tmp_path / "timing_rgat").mkdir()
    for f in P.plan("timing_rgat"):
        (tmp_path / "timing_rgat" / f"{P.key(*f)}.json").write_text(json.dumps(dict(device="cpu")))
    assert P.run_batch("timing_rgat", **kw) == 0
    assert P.run_batch("timing_rgat", device="cuda", **kw) == P.EXIT_DEVICE


# ---- code version in the record -------------------------------------------------------------------------------
HASH = "0123456789abcdef0123456789abcdef01234567"
UNKNOWN = dict(git_commit="unknown", tree_state="unknown")


def test_code_version_from_git_wins_over_the_commit_file(tmp_path):
    def git(*a):
        return subprocess.run(["git", "-C", str(tmp_path), "-c", "user.name=t", "-c", "user.email=t@t", *a], check=True,
                              capture_output=True, text=True).stdout.strip()

    (tmp_path / "src").mkdir()
    (tmp_path / "src/a.py").write_text("x = 1\n")
    (tmp_path / "COMMIT").write_text(f"{HASH}\nclean\n")
    git("init", "-q")
    git("add", "src")
    git("commit", "-q", "-m", "m")
    head = git("rev-parse", "HEAD")
    assert code_version(tmp_path) == dict(git_commit=head, tree_state="clean")
    (tmp_path / "src/a.py").write_text("x = 2\n")
    assert code_version(tmp_path) == dict(git_commit=f"{head}-dirty", tree_state="dirty")


@pytest.mark.parametrize("state", ["clean", "dirty"])
def test_code_version_from_the_commit_file(tmp_path, capfd, state):
    (tmp_path / "COMMIT").write_text(f"{HASH}\n{state}\n")
    assert code_version(tmp_path) == dict(git_commit=HASH, tree_state=state)
    assert capfd.readouterr().err == ""


def test_code_version_unknown_with_a_warning(tmp_path, capfd):
    assert code_version(tmp_path) == UNKNOWN
    assert "WARNING: code version unknown: no .git and no COMMIT file" in capfd.readouterr().err


@pytest.mark.parametrize("text", ["", HASH, f"{HASH[:7]}\nclean\n", f"{HASH}\nmaybe\n"])
def test_malformed_commit_file_is_unknown(tmp_path, capfd, text):
    (tmp_path / "COMMIT").write_text(text)
    assert code_version(tmp_path) == UNKNOWN
    assert "WARNING: code version unknown" in capfd.readouterr().err


@pytest.mark.parametrize("model", ["share", "lgbm_snapshot"])
@pytest.mark.parametrize("commit_file", [True, False])
def test_records_of_a_copy_without_git(tmp_path, model, commit_file):
    shutil.copytree(REPO / "src", tmp_path / "src", ignore=shutil.ignore_patterns("__pycache__"))
    if commit_file:
        (tmp_path / "COMMIT").write_text(f"{HASH}\nclean\n")
    r = python(RUN, tmp_path / "src", tmp_path, json.dumps([[model, ["--model", model]]]))
    assert r.returncode == 0, r.stderr[-3000:]
    rec = json.loads((tmp_path / f"{model}.json").read_text())
    want = dict(git_commit=HASH, tree_state="clean") if commit_file else UNKNOWN
    assert {k: rec[k] for k in want} == want and rec["git_commit_planted"] == want["git_commit"]
    assert r.stderr.count("WARNING: code version unknown") == (0 if commit_file else 1)


# ---- a real GPU ------------------------------------------------------------------------------------------------
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
@pytest.mark.parametrize("model", P.GRAPH_MODELS)
def test_real_cuda_fit(tmp_path, model):
    code = RUN + "import torch\nassert torch.cuda.get_per_process_memory_fraction() == 0.75\n"
    r = python(code, REPO / "src", tmp_path, json.dumps([["fit", ["--model", model, "--shared-map", "--device", "cuda"]]]))
    assert r.returncode == 0, r.stderr[-3000:]
    rec = json.loads((tmp_path / "fit.json").read_text())
    assert rec["device"] == "cuda" and rec["memory_fraction"] == 0.75
    assert rec["cuda_version"] == torch.version.cuda and rec["gpu_name"] and isinstance(rec["warnings"], list)
    assert 0 < rec["peak_gpu_memory_gb"] < 9
    assert math.isfinite(rec["val_metric"]) and np.isfinite(np.load(tmp_path / "fit.npz")["val_pred"]).all()
