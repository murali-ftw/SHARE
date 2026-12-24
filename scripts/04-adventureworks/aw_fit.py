"""One AdventureWorks graph fit, VALIDATION ONLY (no test path): spatial.train.fit with the AW loader installed.

    PYTHONPATH=src .venv/bin/python scripts/04-adventureworks/aw_fit.py --task D --model share --mode real \
        --seed 0 --depth 3 [--max-epochs 3] --out runs/aw/x.json

spatial.train is imported first, then spatial.aw_data.install() patches load_dataset / load_task /
STAGE_A_TASKS in spatial.data and spatial.train, and controls.shuffle_graph (floor exemption, see aw_data).
with_test is never passed, so the trainer never touches the test split.
"""
import argparse
import json
import sys
from pathlib import Path

import spatial.train as T  # noqa: E402  (import before install)
from spatial import aw_data, aw_layers

aw_data.install()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=list(aw_data.AW_TASKS))
    ap.add_argument("--model", required=True, choices=["share", "rgcn", "rgat", "gat", "sage"])
    ap.add_argument("--mode", default="real", choices=["real", "shuffled_cohort", "shuffled_global", "none"])
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--depth", type=int, required=True)
    ap.add_argument("--fanouts", default=None, help="per-hop fanout, e.g. 10,5,5 (depth must equal its length); "
                    "default 10 per hop (Stage A)")
    ap.add_argument("--layer", default="ported", choices=["ported", "edgewise"],
                    help="edgewise: spatial.aw_layers (same function, per-edge messages); ported: tshare_l2 as is")
    ap.add_argument("--max-epochs", type=int, default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    aw_layers.install(a.layer)
    settings = T.depth_settings(a.depth)
    if a.fanouts:
        f = [int(x) for x in a.fanouts.split(",")]
        if len(f) != a.depth:
            raise SystemExit(f"--fanouts {f} has {len(f)} hops, --depth is {a.depth}")
        settings["fanouts"] = f
    rec = T.fit(a.task, a.model, a.mode, a.seed, max_epochs=a.max_epochs, settings=settings,
                with_test=False, log=lambda s: print(s, file=sys.stderr, flush=True))
    rec["dataset"] = "adventureworks"
    rec["visibility_offset_s"] = aw_data.TASKS[a.task][4]
    rec["layer_impl"] = a.layer
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rec, indent=1, default=float))
    print(json.dumps({k: rec.get(k) for k in ("task", "model", "mode", "seed", "val_metric", "epochs_run",
                                              "best_epoch", "seconds_total", "peak_rss_gb")}))


if __name__ == "__main__":
    main()
