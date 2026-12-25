"""Compute device of one Olist graph fit. Ported from SHARE4's spatial.devices; spatial.train is not edited.

cpu (default): place() returns the model as it is and nothing here touches torch.cuda or changes a setting.
cuda: the first CUDA call of the process is torch.cuda.set_per_process_memory_fraction(0.75) (mandatory; the GPU is
shared). Do not call torch.cuda.is_available() or torch.manual_seed() before setup(): both reach torch.cuda. If CUDA
cannot be used, setup() raises; it never falls back to the CPU.

Difference from SHARE4, whose train.py moves batches and labels itself: spatial.train here only knows the CPU, so
place() puts the model on the GPU and wraps its forward. The wrapper moves the batch to the GPU and returns the
output to the CPU, where spatial.train computes the loss of the (at most 512) outputs. The training loop, sampling,
early stopping and initialisation (on the CPU) are therefore the same code for both devices. GPU fits are not
bit-reproducible: index_reduce has no deterministic CUDA version, so deterministic mode only warns.
"""
from __future__ import annotations

import dataclasses
import os
import sys
import warnings
from collections import Counter
from contextlib import contextmanager

import torch

DEVICES = ("cpu", "cuda")
MEMORY_FRACTION = 0.75
CUBLAS_WORKSPACE_CONFIG = ":4096:8"
_torch_device = torch.device  # a name of its own so tests without a GPU can stand in for it


class DeviceUnavailable(RuntimeError):
    """cuda was requested and cannot be used."""


class DeviceSetup:
    """The torch device, the device fields of the run record, and the warnings caught so far."""

    def __init__(self, name: str):
        self.name, self.is_cuda, self.device = name, name == "cuda", None
        self.info = {}
        self._warnings = Counter()

    @contextmanager
    def capture_warnings(self):
        """cuda: count every warning (deterministic mode warns on each call), print each distinct one once.
        cpu: no effect."""
        if not self.is_cuda:
            yield
            return

        def show(message, category, filename, lineno, file=None, line=None):
            k = (category.__name__, str(message), filename, lineno)
            self._warnings[k] += 1
            if self._warnings[k] == 1:
                print(warnings.formatwarning(message, category, filename, lineno, line), file=sys.stderr, flush=True)

        with warnings.catch_warnings():
            warnings.simplefilter("always")
            warnings.showwarning = show
            yield

    def final_fields(self) -> dict:
        """Record fields known only after the fit (cuda only)."""
        if not self.is_cuda:
            return {}
        return dict(peak_gpu_memory_gb=round(torch.cuda.max_memory_allocated() / 2**30, 3),
                    warnings=[dict(category=c, message=m, file=f, line=n, count=k)
                              for (c, m, f, n), k in self._warnings.items()])


def setup(name: str = "cpu") -> DeviceSetup:
    if name not in DEVICES:
        raise ValueError(f"device must be one of {DEVICES}, got {name!r}")
    d = DeviceSetup(name)
    if d.is_cuda:
        with d.capture_warnings():
            try:
                torch.cuda.set_per_process_memory_fraction(MEMORY_FRACTION)  # must stay the first CUDA call
            except Exception as e:
                raise DeviceUnavailable(f"--device cuda was requested but CUDA cannot be used (torch "
                                        f"{torch.__version__}, built for CUDA {torch.version.cuda}): {e}. "
                                        "Not falling back to cpu.") from e
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = CUBLAS_WORKSPACE_CONFIG
    d.device = _torch_device(name)
    d.info = dict(memory_fraction=MEMORY_FRACTION if d.is_cuda else None, torch_version=str(torch.__version__),
                  cuda_version=torch.version.cuda if d.is_cuda else None,
                  gpu_name=torch.cuda.get_device_name() if d.is_cuda else None)
    return d


def to_device(batch, device):
    mv = lambda d: {k: v.to(device) for k, v in d.items()}
    return dataclasses.replace(batch, x_num=mv(batch.x_num), x_cat=mv(batch.x_cat), edge_index=mv(batch.edge_index))


def place(model, dev: DeviceSetup):
    """The model on its device, taking CPU batches and returning CPU outputs. Call after spatial.train has set the
    strict deterministic mode, which CUDA cannot satisfy; this switches it to warn-only."""
    if not dev.is_cuda:
        return model
    torch.use_deterministic_algorithms(True, warn_only=True)
    model.to(dev.device)
    forward = model.forward

    def on_device(batch, use_edges: bool = True):
        with dev.device:  # GraphModel.flatten creates its relation ids on the default device
            return forward(to_device(batch, dev.device), use_edges=use_edges).cpu()

    model.forward = on_device
    return model
