"""One Olist graph fit: spatial.train.fit with the Olist loader, the edge-wise layer and OLIST_LOCK.

The test split is scored only with with_test=True, which needs OLIST_LOCK (checked here before any data is read, and
again by spatial.train.fit and by the task object). Import this only in torch processes. Called by
scripts/07-olist/run_olist.py. device: "cpu" (spatial.train.fit as it is) or "cuda" (spatial.olist_device).
"""
from __future__ import annotations

from . import train as T
from . import aw_layers, lock, olist_data, olist_device, olist_pin


def fit(task: str, model: str, mode: str, seed: int, fanouts: list[int], with_test: bool = False,
        device: str = "cpu", **kw) -> dict:
    """Depth = len(fanouts). kw goes to spatial.train.fit (max_epochs, log, pred_path)."""
    if with_test:
        lock.check_unlocked(spec=olist_data.OLIST_LOCK)
    dev = olist_device.setup(device)  # before every other torch call: the memory fraction must be the first CUDA call
    olist_pin.check()
    olist_data.install()
    aw_layers.install("edgewise")
    T.TEST_LOCKS = (olist_data.OLIST_LOCK,)
    build = T.build
    if dev.is_cuda:
        T.build = lambda *a, **k: olist_device.place(build(*a, **k), dev)
    try:
        with dev.capture_warnings():
            rec = T.fit(task, model, mode, seed, settings=dict(n_layers=len(fanouts), fanouts=list(fanouts)),
                        with_test=with_test, test_lock=olist_data.OLIST_LOCK if with_test else None, **kw)
    finally:
        T.build = build
    rec.update(dataset="olist", layer_impl="edgewise", visibility_offset_s=olist_data.VISIBILITY_OFFSET_S,
               device=dev.name, deterministic_warn_only=dev.is_cuda, **dev.info, **dev.final_fields())
    return rec
