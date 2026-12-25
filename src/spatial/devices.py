"""Compute device of one graph-model fit (docs/synth/decisions.md, items 3 and 8).

cpu (default): nothing here touches torch.cuda or changes any setting.
cuda: the first CUDA call of the process is torch.cuda.set_per_process_memory_fraction(0.75) (mandatory; the GPU
is shared). Do not call torch.cuda.is_available() or torch.manual_seed() before setup(): both reach torch.cuda.
If CUDA cannot be used, setup() raises; it never falls back to the CPU.
"""
from __future__ import annotations

import os
import sys
import warnings
from collections import Counter
from contextlib import contextmanager

import torch

DEVICES = ("cpu", "cuda")
MEMORY_FRACTION = 0.75  # 9 GB of the 12 GB card
CUBLAS_WORKSPACE_CONFIG = ":4096:8"
_torch_device = torch.device  # a name of its own so the CPU-only tests can stand in for the GPU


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
            torch.use_deterministic_algorithms(True, warn_only=True)
    d.device = _torch_device(name)
    d.info = dict(memory_fraction=MEMORY_FRACTION if d.is_cuda else None, torch_version=str(torch.__version__),
                  cuda_version=torch.version.cuda if d.is_cuda else None,
                  gpu_name=torch.cuda.get_device_name() if d.is_cuda else None)
    return d
