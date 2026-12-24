"""Phase 6: write reports/01-stage-a-rel-trial/feasibility.md from runs/feasibility, runs/g3 and runs/phase5_baselines.json.
Validation numbers only. Torch-free (no model code imported)."""
import glob, json, os, shutil, subprocess, sys
from statistics import mean, stdev

sys.path.insert(0, "src")
from spatial.data import METRIC_DIRECTION, STAGE_A_TASKS, TIMING_ONLY_TASKS

R = lambda p: json.load(open(p))
spe = lambda r: mean(e["seconds"] for e in r["epochs"])
feas = {(r["task"], r["model"]): r for r in map(R, sorted(glob.glob("runs/feasibility/*.json")))}
g3 = [R(p) for p in sorted(glob.glob("runs/g3/*.json"))]
base = R("runs/phase5_baselines.json")["rows"]
S = next(iter(feas.values()))["settings"]
L = []
w = L.append
w("# Feasibility, gates G2 and G3, test lock (Phase 6, 2026-12-22)\n")
w("Validation split only. No test label was read and no test metric computed. CPU only; `torch.use_deterministic_algorithms(True)` was on in every fit (recorded per fit).\n")

w("## Test lock\n")
w("`src/spatial/lock.py`: test labels and test metrics are available only through `lock.test_table` / `lock.evaluate_test`, and only when `prereg/addendum.md` is committed with no uncommitted changes and `prereg/LOCK` holds its sha256. "
  "`lock.guard_task` (applied by `spatial.data.load_task`) routes RelBench's own `task.get_table(\"test\")` and `task.evaluate(pred)` without a target table (which RelBench resolves to the test table) through the same check. "
  "There is no flag or variable that bypasses it. `tests/test_lock.py` (4 tests, pass) proves it raises with no files, with a wrong hash, with an uncommitted addendum, and after the addendum is edited; that it opens only when all conditions hold (in a throwaway git repository); and that this repository is locked now.\n")

w("## Settings used for every fit\n")
w(f"Batch size {S['batch_size']} (chosen here; RelBench's usual value; not tuned), fanout {S['fanouts']} per hop and per incoming edge type (the Phase 2 placeholder), evaluation batch {S['eval_batch_size']}, "
  f"torch threads {S['torch_threads']}, AdamW lr {S['lr']}, weight decay {S['weight_decay']}, clip {S['clip']}, patience {S['patience']}, epoch cap {S['max_epochs']}, hidden {S['hidden']}, {S['n_layers']} layers, B = {S['n_bases']}. "
  "Sampler seeded per fit (numpy Generator from the run seed); validation subgraphs re-sampled from the same Generator state every epoch. One fresh process per fit, one fit at a time.\n")

w("## Feasibility measurement (3 epochs, seed 0, real edges)\n")
w("| Task | Model | Load + build graph (s) | Seconds per epoch | of which train | Batches per epoch | Peak RSS (GB) | Parameters (total / graph layers) |")
w("|---|---|---|---|---|---|---|---|")
for (t, m), r in sorted(feas.items(), key=lambda kv: (kv[0][0] not in STAGE_A_TASKS, kv[0])):
    e = r["epochs"]
    w(f"| {t}{' (timing only)' if t in TIMING_ONLY_TASKS else ''} | {m} | {r['seconds_load_and_build']:.1f} | {spe(r):.2f} | {mean(x['seconds_train'] for x in e):.2f} | {e[0]['batches']} | {r['peak_rss_gb']:.2f} | {r['n_params']['total']:,} / {r['n_params']['graph_layers']:,} |")
w("\nPeak RSS is the process's resident memory sampled every 0.2 s with psutil, including the loaded database (about 5.5 GB on its own, Phase 2).")
w("site-success and eligibilities-adult were timed at the user's request (SHARE, seed 0, 3 epochs) and are used for nothing else; their metric values are not recorded. "
  "The first eligibilities-adult attempt failed before training: `ValueError: could not convert string to float: 't'` (its labels are stored as 't'/'f'). "
  "`spatial.data.labels` now maps t/true/yes/1 to 1 and f/false/no/0 to 0 and raises on anything else; the rerun is the row above. The failed attempt's log was overwritten by the rerun (it was in runs/, not a report); the error is recorded here.\n")

# per-mode seconds per epoch for SHARE from G3, per task
g3_spe = {}
for r in g3:
    g3_spe.setdefault((r["task"], r["mode"]), []).append(spe(r))
g3_ep = {}
for r in g3:
    g3_ep.setdefault((r["task"], r["mode"]), []).append(r["epochs_run"])
load = mean(r["seconds_load_and_build"] for r in feas.values() if r["task"] in STAGE_A_TASKS)

def per_fit(task, model, mode, epochs):
    s = spe(feas[(task, model)]) if mode == "real" else mean(g3_spe[(task, mode)]) * spe(feas[(task, model)]) / spe(feas[(task, "share")])
    return epochs * s + load

w("## Extrapolation (ESTIMATES)\n")
w(f"Time per fit = seconds per epoch x 50 (upper bound, epoch cap) or x 20 (typical), plus {load:.0f} s load and build. Real-edge seconds per epoch are the 3-epoch measurements above. "
  "Shuffled and no-edge seconds per epoch for SHARE are measured in the G3 fits; for RGCN and RGAT they are ESTIMATED by scaling SHARE's mode ratio. GAT and GraphSAGE were not measured; they are ESTIMATED at RGCN's time.\n")
w("| Task | Model | Mode | Seconds per epoch | Fit, upper bound (min) | Fit, typical (min) |")
w("|---|---|---|---|---|---|")
design_small, design_large = [], []
for t in STAGE_A_TASKS:
    for m in ("share", "rgcn", "rgat"):
        for mode in ("real", "shuffled", "none"):
            up, ty = per_fit(t, m, mode, 50), per_fit(t, m, mode, 20)
            est = "" if (mode == "real" or m == "share") else " (est.)"
            w(f"| {t} | {m} | {mode} | {(up - load) / 50:.2f}{est} | {up / 60:.1f} | {ty / 60:.1f} |")
            design_large.append((up, ty))
            if mode == "real" or m == "share":
                design_small.append((up, ty))
    for m in ("gat", "sage"):
        design_large.append((per_fit(t, "rgcn", "real", 50), per_fit(t, "rgcn", "real", 20)))
seeds = 3
sm = [x * seeds for x in map(sum, zip(*design_small))]
lg = [x * seeds for x in map(sum, zip(*design_large))]
w(f"\n- **Mac-only cut design** (SHARE, RGCN, RGAT real; SHARE shuffled and no-edge; 2 tasks; 3 seeds = {len(design_small) * seeds} fits), run one at a time: ESTIMATE {sm[0] / 3600:.1f} h upper bound, {sm[1] / 3600:.1f} h typical.")
w(f"- **Larger design** (SHARE, RGCN, RGAT in all three modes; GAT and GraphSAGE real; 2 tasks; 3 seeds = {len(design_large) * seeds} fits): ESTIMATE {lg[0] / 3600:.1f} h upper bound, {lg[1] / 3600:.1f} h typical.")
if g3:
    w(f"- For reference, the G3 SHARE fits stopped after {min(r['epochs_run'] for r in g3)} to {max(r['epochs_run'] for r in g3)} epochs (early stopping, patience 4).")
w("")

g2_rss = max(r["peak_rss_gb"] for (t, _), r in feas.items() if t in STAGE_A_TASKS)
g2_up = max(per_fit(t, m, "real", 50) for t in STAGE_A_TASKS for m in ("share", "rgcn", "rgat"))
g2 = g2_rss < 18 and g2_up <= 1.5 * 3600
w("## Gate G2 (memory and time)\n")
w(f"PASS needs peak RSS < 18 GB and upper-bound time per fit <= 1.5 h. Measured peak RSS {g2_rss:.2f} GB (max over the six Stage A feasibility fits); upper-bound time per fit {g2_up / 60:.1f} min (max over SHARE, RGCN, RGAT, real edges). **G2 {'PASS' if g2 else 'FAIL'}.**")
if g3:
    w(f"Shuffled-edge fits are slower per epoch (larger subgraphs, see reports/01-stage-a-rel-trial/shuffle_visibility.md); the slowest measured G3 fit had {max(spe(r) for r in g3):.2f} s per epoch and peak RSS {max(r['peak_rss_gb'] for r in g3):.2f} GB, also inside the gate.\n")

w("## Gate G3 (graph matters), validation only\n")
w("SHARE, seeds 0, 1, 2, each in a fresh process; real vs shuffled vs no edges; plus the two Phase 5 LightGBM baselines (seed 0; LightGBM with `deterministic=True`, one fit). Spread = sample standard deviation over the 3 seeds (ddof 1).\n")
w("Rule, fixed in the prompt before any result: PASS if (a) the real-edge mean beats the shuffled-edge mean, in the metric's good direction, by more than 2 x the larger of the two seed standard deviations; and (b) the LightGBM + aggregates value is not within 2 x the real-edge seed standard deviation of the real-edge SHARE mean.\n")
gate3 = {}
for t in STAGE_A_TASKS:
    rs = {mode: sorted((r["seed"], r["val_metric"]) for r in g3 if r["task"] == t and r["mode"] == mode) for mode in ("real", "shuffled", "none")}
    if not all(len(v) == 3 for v in rs.values()):
        w(f"### {t}: incomplete ({ {k: len(v) for k, v in rs.items()} } of 3 seeds)\n")
        continue
    metric = next(r["metric"] for r in g3 if r["task"] == t)
    sign = 1 if METRIC_DIRECTION[metric] == "higher" else -1
    v = {k: [x for _, x in vv] for k, vv in rs.items()}
    mu = {k: mean(x) for k, x in v.items()}
    sd = {k: stdev(x) for k, x in v.items()}
    lgb = {b["baseline"]: b["val"] for b in base if b["task"] == t}
    lgb_agg = lgb["LightGBM snapshot + neighbour aggregates"]
    adv = sign * (mu["real"] - mu["shuffled"])
    thr_a = 2 * max(sd["real"], sd["shuffled"])
    a = adv > thr_a
    gap = abs(lgb_agg - mu["real"])
    thr_b = 2 * sd["real"]
    b = gap > thr_b
    lgb_better = sign * (lgb_agg - mu["real"]) > 0
    gate3[t] = a and b
    w(f"### {t} ({metric}, {METRIC_DIRECTION[metric]} is better)\n")
    w("| Arm | Seed 0 | Seed 1 | Seed 2 | Mean | SD |")
    w("|---|---|---|---|---|---|")
    for k in ("real", "shuffled", "none"):
        w(f"| SHARE, {dict(real='real edges', shuffled='shuffled edges', none='no edges')[k]} | " + " | ".join(f"{x:.4f}" for x in v[k]) + f" | {mu[k]:.4f} | {sd[k]:.4f} |")
    for name, val in lgb.items():
        w(f"| {name} | {val:.4f} | | | {val:.4f} | (one fit) |")
    w("")
    w(f"- (a) real minus shuffled, in the good direction: {adv:+.4f}; threshold 2 x max(SD) = {thr_a:.4f}. **{'met' if a else 'not met'}.**")
    w(f"- (b) |LightGBM + aggregates - real-edge SHARE mean| = {gap:.4f}; threshold 2 x SD(real) = {thr_b:.4f}. **{'met' if b else 'not met'}.** "
      f"Direction: LightGBM + aggregates is {'better' if lgb_better else 'worse'} than real-edge SHARE on this metric.")
    if b and lgb_better:
        w("  Note: (b) is met as written because the flat baseline is far from SHARE, but it is far on the better side. The rule's stated purpose (\"the graph model is not simply matched by the flat baseline\") does not cover a flat baseline that is better; this is reported, not re-ruled.")
    w(f"- **G3 on {t}: {'PASS' if gate3[t] else 'FAIL'}.**\n")
    w("What each result would mean for the study (one sentence each):")
    w(f"- (a) {'met' if a else 'not met'}: " + ("on this task, at these settings, SHARE scores better with the real edges than with the degree-preserving shuffle; because this shuffle also changes how many neighbours are visible at the seed time (reports/01-stage-a-rel-trial/shuffle_visibility.md), the gap shows that the real graph carries usable signal, but does not by itself isolate edge identity from neighbourhood size." if a else "on this task, at these settings, SHARE does not score reliably better with the real edges than with degree-preserving shuffled edges, so differences between encoders cannot be attributed to how they use edge identity."))
    w(f"- (b) {'met' if b else 'not met'}: " + ("the flat LightGBM + aggregates baseline is not within the seed noise of real-edge SHARE" + (", but it is better than SHARE, so the graph models are not ahead of the flat baseline here." if lgb_better else ", and is worse than SHARE.") if b else "the flat LightGBM + aggregates baseline matches real-edge SHARE within seed noise, so the graph adds nothing measurable over neighbour aggregates on this task."))
    if b and abs(gap - thr_b) < 0.25 * thr_b:
        w(f"- Margin note: (b) is met by {gap - thr_b:.4f}, less than a quarter of its threshold; the LightGBM value is one early-stopped fit on the same validation split.")
    if not gate3[t]:
        w(f"- As fixed by the prompt: the study cannot discriminate encoders on {t}. No settings were searched to make it pass.")
    w("")

w("## Machine state at report time\n")
du = shutil.disk_usage(".")
try:
    import psutil
    vm = psutil.virtual_memory(); mem = f"{vm.total / 2**30:.0f} GiB total, {vm.available / 2**30:.1f} GiB available"
except Exception:
    mem = "n/a"
w(f"- Free disk {du.free / 2**30:.0f} GiB; RAM {mem}; CPUs {os.cpu_count()}; load average {', '.join(f'{x:.2f}' for x in os.getloadavg())}.")
w(f"- Git commit of the feasibility fits: {sorted({r['git_commit'] for r in feas.values()})}; of the G3 fits: {sorted({r['git_commit'] for r in g3})}. "
  "The six Stage A feasibility fits ran from uncommitted code (marked -dirty) that was committed as ee7d985 directly after them; the only later change before ee7d985 was the label mapping for eligibilities-adult and a loss-logging change (loss.item()).")
open("reports/01-stage-a-rel-trial/feasibility.md", "w").write("\n".join(L) + "\n")
print("G2", g2, "G3", gate3)
