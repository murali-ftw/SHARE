"""The device option of Olist graph fits (spatial.olist_device), and the timing probe that uses it.

Fits here are 2 epochs on the made-up database of toy.py with random labels, each in a fresh process: they check the
code and are not results. No Olist file is read. The GPU is stood in for by the CPU or, where there is one, by Apple's
GPU (a real second device, so a tensor left on the CPU fails).
"""
import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
import torch

from spatial import lock, olist_device

ROOT = lock.REPO
TOY = ROOT / "tests/olist/toy.py"
MPS = torch.backends.mps.is_available()
real_gpu = pytest.mark.skipif(not (sys.platform != "darwin" and torch.backends.cuda.is_built()), reason="needs a CUDA GPU")
CALL = "torch.cuda.set_per_process_memory_fraction(MEMORY_FRACTION)"
LATE = {"missing": "pass", "after is_available": f"torch.cuda.is_available(); {CALL}",
        "after manual_seed": f"torch.manual_seed(0); {CALL}"}


def fit_job(model="share", mode="real", device="cuda"):
    return dict(model=model, mode=mode, device=device)


def python(stand_in, job, out, src=ROOT / "src"):
    env = dict(os.environ, PYTHONPATH=str(src), PYTHONDONTWRITEBYTECODE="1", OLIST_DATA="/nonexistent")
    env.pop("CUBLAS_WORKSPACE_CONFIG", None)
    return subprocess.run([sys.executable, "-W", "ignore", str(TOY), stand_in, json.dumps(job), str(out)],
                          capture_output=True, text=True, env=env, timeout=300)


@pytest.fixture(scope="module")
def done(tmp_path_factory):
    """Every process of this file, four at a time: name -> (process, record file content, predictions)."""
    root = tmp_path_factory.mktemp("device")
    timing = dict(timing=True, script=str(ROOT / "scripts/07-olist/olist_timing.py"))
    jobs = {"cpu": ("none", fit_job(device="cpu")), "cuda": ("cpu", fit_job()), "no edges": ("cpu", fit_job(mode="none")),
            "own kept, cpu": ("none", fit_job(mode="shuffled_own_kept", device="cpu")),
            "own kept": ("cpu", fit_job(mode="shuffled_own_kept")), "timing": ("cpu", timing),
            "unavailable": ("missing", fit_job())}
    if MPS:
        jobs |= {f"mps {m}": ("mps", fit_job(m)) for m in ("share", "rgcn", "rgat", "gat", "sage")}
        jobs |= {"mps no edges": ("mps", fit_job(mode="none")), "mps timing": ("mps", timing)}
    srcs = {}
    for i, (name, text) in enumerate(LATE.items()):
        srcs[name] = root / f"src{i}"
        shutil.copytree(ROOT / "src", srcs[name], ignore=shutil.ignore_patterns("__pycache__"))
        f = srcs[name] / "spatial/olist_device.py"
        assert f.read_text().count(CALL) == 1
        f.write_text(f.read_text().replace(CALL, text))
        jobs[name] = ("cpu", fit_job())

    def one(item):
        i, (name, (stand_in, job)) = item
        out = root / f"job{i}"
        r = python(stand_in, job, out, srcs.get(name, ROOT / "src"))
        read = lambda ext, f: f(f"{out}.{ext}") if os.path.exists(f"{out}.{ext}") else None
        return name, (r, read("json", lambda p: json.load(open(p))), read("npz", lambda p: dict(np.load(p))))
    with ThreadPoolExecutor(4) as ex:
        return dict(ex.map(one, enumerate(jobs.items())))


def ok(done, name):
    r, res, pred = done[name]
    assert r.returncode == 0, r.stderr[-3000:]
    return res, pred


def fraction_is_first(calls):
    assert calls and calls[0] == ["set_per_process_memory_fraction", ["0.75"]], f"first CUDA call is {calls[:1]}"


@pytest.mark.parametrize("name", ["cuda", "no edges", "own kept", "timing"])
def test_memory_fraction_is_the_first_cuda_call(done, name):
    res, _ = ok(done, name)
    fraction_is_first(res["calls"])
    assert res["calls"][1][0] == "device" and res["cublas"] == ":4096:8"  # nothing can be on the GPU before that


@pytest.mark.parametrize("name", list(LATE))
def test_the_check_catches_a_missing_or_late_memory_fraction(done, name):
    res, _ = ok(done, name)
    with pytest.raises(AssertionError, match="first CUDA call is"):
        fraction_is_first(res["calls"])


def test_gpu_path_runs_the_same_training_as_the_cpu_path(done):
    """With the CPU standing in for the GPU, losses, metrics and predictions are identical to device="cpu"."""
    for a, b in (("cpu", "cuda"), ("own kept, cpu", "own kept")):
        (x, p), (y, q) = ok(done, a), ok(done, b)
        curve = lambda r: [(e["train_loss"], e["val"]) for e in r["rec"]["epochs"]]
        assert curve(x) == curve(y) and x["rec"]["n_params"] == y["rec"]["n_params"]
        assert p["val_pred"].tobytes() == q["val_pred"].tobytes() and len(np.unique(p["val_pred"])) > 10
    assert ok(done, "cpu")[1]["val_pred"].tobytes() != ok(done, "own kept, cpu")[1]["val_pred"].tobytes()


def test_records(done):
    cpu, gpu = ok(done, "cpu")[0], ok(done, "cuda")[0]["rec"]
    assert cpu["cublas"] is None and cpu["rec"]["device"] == "cpu" and not cpu["rec"]["deterministic_warn_only"]
    assert cpu["rec"]["memory_fraction"] is None and "peak_gpu_memory_gb" not in cpu["rec"]
    assert (gpu["device"], gpu["memory_fraction"], gpu["gpu_name"], gpu["peak_gpu_memory_gb"]) == ("cuda", 0.75, "Mock GPU", 3.0)
    assert gpu["deterministic_warn_only"] and gpu["torch_version"] == torch.__version__
    count = {w["message"]: w["count"] for w in gpu["warnings"]}
    assert count["mock GPU warning"] == 3 and any("index_reduce" in m for m in count)
    kept = {s["relation"]: s["pct_endpoint_changed"] for s in ok(done, "own kept")[0]["rec"]["shuffle"]}
    assert {k for k, v in kept.items() if v == 0} == {"order_items.order_id -> orders", "payments.order_id -> orders"}


@pytest.mark.skipif(not MPS, reason="needs an Apple GPU")
@pytest.mark.parametrize("name", ["share", "rgcn", "rgat", "gat", "sage", "no edges", "timing"])
def test_every_tensor_reaches_a_real_second_device(done, name):
    res, pred = ok(done, f"mps {name}")
    if name in ("share", "no edges"):
        ref = ok(done, dict(share="cpu").get(name, name))[1]["val_pred"]
        assert np.abs(pred["val_pred"] - ref).max() < 0.02
    assert name == "timing" or np.isfinite(pred["val_pred"]).all()


def test_cuda_unavailable_is_an_error_and_leaves_no_record(done):
    r, res, pred = done["unavailable"]
    assert r.returncode != 0 and res is None and pred is None
    assert "DeviceUnavailable: --device cuda was requested" in r.stderr and "Not falling back to cpu" in r.stderr


def test_unknown_device():
    with pytest.raises(ValueError, match="device must be one of"):
        olist_device.setup("mps")


def test_timing_probe_result_holds_no_metric(done):
    assert set(ok(done, "timing")[0]["rec"]) == {"fanouts", "seconds_per_epoch", "seconds_per_evaluation",
                                                 "peak_gpu_memory_allocated_gb", "peak_gpu_memory_reserved_gb"}


@real_gpu
def test_real_cuda_fit(tmp_path):
    r = python("none", fit_job(), tmp_path / "x")
    assert r.returncode == 0, r.stderr[-3000:]
    rec = json.loads((tmp_path / "x.json").read_text())["rec"]
    assert rec["device"] == "cuda" and rec["memory_fraction"] == 0.75 and rec["gpu_name"] and rec["peak_gpu_memory_gb"] > 0
    assert np.isfinite(np.load(tmp_path / "x.npz")["val_pred"]).all()
