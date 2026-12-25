"""A small made-up database with Olist's tables and random labels, for the device tests. Nothing is read from the data
folder. The first argument of the process picks what stands in for the GPU; see test_olist_device.py."""
import functools
import inspect
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd

FAN = [3, 2, 2, 2, 2]


def raw():
    from spatial import olist_data as D
    rng = np.random.default_rng(0)
    n, m, ids = 900, 1100, lambda p, k: [f"{p}{i}" for i in range(k)]
    bought = pd.Timestamp("2018-01-01") + pd.to_timedelta(np.sort(rng.integers(0, 170 * 86400, n)), unit="s")
    orders = pd.DataFrame(dict(order_id=ids("o", n), customer_id=ids("c", n), purchase=bought,
                               estimated=bought + pd.Timedelta(days=20),
                               delivered=bought + pd.to_timedelta(rng.integers(5, 30, n), unit="D"), is_delivered=True))
    created = bought + pd.to_timedelta(rng.integers(5, 30, n), unit="D")
    reviews = pd.DataFrame(dict(score=rng.integers(1, 6, n).astype(float), created=created,
                                answered=created + pd.Timedelta(days=1), order=np.arange(n)))
    items = pd.DataFrame(dict(order_item_id=1, price=rng.random(m), freight_value=rng.random(m), order=rng.integers(0, n, m),
                              product=rng.integers(0, 60, m), seller=rng.integers(0, 20, m)))
    state = lambda k: rng.choice(["SP", "RJ", "MG"], k)
    tables = dict(
        products=pd.DataFrame(dict(product_id=ids("p", 60), product_category_name=rng.choice(ids("k", 5), 60),
                                   product_weight_g=rng.random(60))),
        sellers=pd.DataFrame(dict(seller_id=ids("s", 20), seller_zip_code_prefix=rng.choice(ids("z", 9), 20),
                                  seller_city=state(20), seller_state=state(20))),
        customers=pd.DataFrame(dict(customer_id=ids("c", n), customer_zip_code_prefix=rng.choice(ids("z", 9), n),
                                    customer_city=state(n), customer_state=state(n))),
        categories=pd.DataFrame(dict(product_category_name=ids("k", 5))),
        payments=pd.DataFrame(dict(order_id=ids("o", n), payment_type=state(n), payment_installments=1 + np.arange(n) % 4,
                                   payment_value=rng.random(n))),
        zip_prefixes=pd.DataFrame(dict(geolocation_zip_code_prefix=ids("z", 9), geolocation_lat=rng.random(9),
                                       geolocation_lng=rng.random(9))))
    return D.Raw(orders, reviews, items, tables, False)


def use_toy():
    from spatial import olist_data as D
    from spatial import olist_pin
    r = raw()
    db = D.build_database(r)
    D.get_raw, D.get_database, olist_pin.check = (lambda: r), (lambda: db), (lambda: None)


def log_cuda_calls(calls):
    """Wrap every function of torch.cuda, before spatial is imported, so that each call is listed in order."""
    import torch
    fake = dict(set_per_process_memory_fraction=lambda *a: [warnings.warn("mock GPU warning") for _ in range(3)] and None,
                get_device_name=lambda *a: "Mock GPU", max_memory_allocated=lambda *a: 3 * 2**30,
                max_memory_reserved=lambda *a: 4 * 2**30, synchronize=lambda *a: None)
    for name, f in list(vars(torch.cuda).items()):
        if inspect.isfunction(f):
            def wrapped(*a, _f=fake.get(name, f), _n=name, **k):
                calls.append([_n, [repr(x) for x in a]])
                return _f(*a, **k)
            setattr(torch.cuda, name, functools.wraps(f)(wrapped))


def main(stand_in: str, job: str, out: str):
    calls = []
    if stand_in in ("cpu", "mps"):
        log_cuda_calls(calls)
        import torch
        from spatial import olist_device
        real = torch.device
        olist_device._torch_device = lambda name: (calls.append(["device", [name]]), real(stand_in))[1]
    if stand_in == "missing":
        import torch
        import torch.cuda.memory as mem

        def no():
            raise RuntimeError("No CUDA GPUs are available")
        torch.cuda._lazy_init = mem._lazy_init = no
    use_toy()
    job = json.loads(job)
    if job.pop("timing", False):
        import importlib.util
        spec = importlib.util.spec_from_file_location("t", job["script"])
        t = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(t)
        res = t.one("O2", FAN)
    else:
        from spatial import olist_fit
        res = olist_fit.fit("O2", job["model"], job["mode"], 0, FAN, device=job["device"], max_epochs=2,
                            log=lambda s: None, pred_path=out + ".npz")
    with open(out + ".json", "w") as f:
        json.dump(dict(rec=res, calls=calls, cublas=os.environ.get("CUBLAS_WORKSPACE_CONFIG")), f, default=float)


if __name__ == "__main__":
    main(*sys.argv[1:])
