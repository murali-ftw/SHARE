"""Gates after the user's 2026-12-22 decisions: G2 at depth 3, G3 at depth 2 and 3 with the cohort
shuffle as the primary shuffle and the global shuffle as a sensitivity row. Validation only.
Writes reports/01-stage-a-rel-trial/gates_depth3.md (successor to reports/01-stage-a-rel-trial/feasibility.md, which stays as it is)."""
import glob, json, os, shutil, sys
from statistics import mean, stdev

sys.path.insert(0, "src")
from spatial.data import METRIC_DIRECTION, STAGE_A_TASKS, TIMING_ONLY_TASKS

R = lambda p: json.load(open(p))
spe = lambda r: mean(e["seconds"] for e in r["epochs"])
MODE_NAME = {"real": "real edges", "shuffled_cohort": "cohort shuffle (primary)",
             "shuffled_global": "global shuffle (sensitivity)", "none": "no edges"}


def load_g3(d, rename=None):
    out = []
    for p in sorted(glob.glob(f"runs/{d}/*.json")):
        r = R(p)
        if rename and r["mode"] in rename:
            r["mode"] = rename[r["mode"]]
        out.append(r)
    return out


feas = {(r["task"], r["model"]): r for r in map(R, sorted(glob.glob("runs/feasibility_d3/*.json")))}
g3 = {2: load_g3("g3", {"shuffled": "shuffled_global"}) + load_g3("g3_d2"), 3: load_g3("g3_d3")}
base = {(b["task"], b["baseline"]): b["val"] for b in R("runs/phase5_baselines.json")["rows"]}
L = []
w = L.append
w("# Gates at the chosen depth, with the cohort-preserving shuffle (2026-12-22)\n")
w("Successor to `reports/01-stage-a-rel-trial/feasibility.md` (depth 2, global shuffle), which is kept unchanged. Validation split only; no test label read, no test metric computed. "
  "Decisions applied (user, 2026-12-22): run on this Mac; cohort-preserving shuffle is the primary shuffle, the original (global) shuffle a sensitivity row; G3 thresholds unchanged; "
  "depth chosen from edge-type coverage only (`reports/01-stage-a-rel-trial/coverage.md`: depth 3); batch 512 and fanout 10 per layer frozen.\n")
w("Cohort shuffle: within each FK, parent endpoints are permuted only among edge rows with the same edge timestamp, so every parent keeps, at every time t, the same number of incoming edges with timestamp <= t (tested on the real graph: `tests/test_leakage_real.py`, `tests/test_controls.py`). On the 200-seed leakage sample its subgraphs have exactly the real graph's size (7,081 vs 7,081 nodes for study-outcome), while 64.6% to 98.3% of endpoints change per FK.\n")

# ---------------- G2
w("## G2 at depth 3 (3 epochs, seed 0, real edges, fanout [10, 10, 10], batch 512)\n")
w("| Task | Model | Load + build (s) | Seconds per epoch | Batches | Peak RSS (GB) | Parameters (total / graph layers) |")
w("|---|---|---|---|---|---|---|")
for (t, m), r in sorted(feas.items(), key=lambda kv: (kv[0][0] not in STAGE_A_TASKS, kv[0])):
    w(f"| {t}{' (timing only)' if t in TIMING_ONLY_TASKS else ''} | {m} | {r['seconds_load_and_build']:.1f} | {spe(r):.2f} | {r['epochs'][0]['batches']} | {r['peak_rss_gb']:.2f} | {r['n_params']['total']:,} / {r['n_params']['graph_layers']:,} |")
stage = [r for (t, _), r in feas.items() if t in STAGE_A_TASKS]
load = mean(r["seconds_load_and_build"] for r in stage)
rss = max(r["peak_rss_gb"] for r in stage)
up = max(50 * spe(r) + load for r in stage)
g2 = rss < 18 and up <= 5400
w(f"\nPeak RSS {rss:.2f} GB (< 18 required); upper-bound time per fit {up / 60:.1f} min (<= 90 required). **G2 at depth 3: {'PASS' if g2 else 'FAIL'}.**")
if g3[3]:
    w(f"G3 fits at depth 3: peak RSS up to {max(r['peak_rss_gb'] for r in g3[3]):.2f} GB, up to {max(spe(r) for r in g3[3]):.1f} s per epoch, {min(r['epochs_run'] for r in g3[3])} to {max(r['epochs_run'] for r in g3[3])} epochs run.\n")

# ---------------- extrapolation for the proposed design
def sp(t, model, mode):
    if mode == "real" and (t, model) in feas:
        return spe(feas[(t, model)]), ""
    base_m = model if (t, model) in feas else "rgcn"
    s = spe(feas[(t, base_m)])
    tag = "" if (t, model) in feas else " (est.: RGCN's time)"
    if mode != "real":
        rs = [spe(r) for r in g3[3] if r["task"] == t and r["mode"] == mode]
        rr = [spe(r) for r in g3[3] if r["task"] == t and r["mode"] == "real"]
        if rs and rr:
            s *= mean(rs) / mean(rr)
            tag = "" if model == "share" else " (est.: SHARE's mode ratio)"
        else:
            tag = " (est.: no measurement)"
    return s, tag

design = [(m, "real") for m in ("share", "rgcn", "rgat")] + [("share", "shuffled_cohort"), ("share", "none"), ("share", "shuffled_global")] + \
         [(m, "real") for m in ("gat", "sage")]
w("## Time ESTIMATE for the design proposed in the addendum draft\n")
w("Per task: SHARE, RGCN, RGAT (real); SHARE cohort shuffle, no edges, global shuffle; GAT and GraphSAGE (real, exploratory). 8 configurations x 2 tasks x 3 seeds = 48 fits, one at a time. "
  "Upper bound = 50 epochs; typical = the mean number of epochs run by the depth-3 G3 fits of the same task and mode (real-mode mean for models without G3 fits).\n")
w("| Task | Model | Mode | s / epoch | Fit, upper (min) | Fit, typical (min) |")
w("|---|---|---|---|---|---|")
tot_up = tot_ty = 0
for t in STAGE_A_TASKS:
    for m, mode in design:
        s, tag = sp(t, m, mode)
        ep = [r["epochs_run"] for r in g3[3] if r["task"] == t and r["mode"] == mode] or [r["epochs_run"] for r in g3[3] if r["task"] == t and r["mode"] == "real"] or [20]
        fu, ft = 50 * s + load, mean(ep) * s + load
        tot_up += 3 * fu; tot_ty += 3 * ft
        w(f"| {t} | {m} | {mode} | {s:.1f}{tag} | {fu / 60:.1f} | {ft / 60:.1f} |")
w(f"\n**ESTIMATE for 48 fits: {tot_up / 3600:.1f} h upper bound, {tot_ty / 3600:.1f} h typical.**\n")

# ---------------- G3
def gate(rows, t, shuffle_mode):
    v = {k: [r["val_metric"] for r in sorted(rows, key=lambda r: r["seed"]) if r["task"] == t and r["mode"] == k]
         for k in ("real", "shuffled_cohort", "shuffled_global", "none")}
    if len(v["real"]) != 3 or len(v[shuffle_mode]) != 3:
        return None
    metric = next(r["metric"] for r in rows if r["task"] == t)
    sign = 1 if METRIC_DIRECTION[metric] == "higher" else -1
    mu = {k: mean(x) for k, x in v.items() if len(x) == 3}
    sd = {k: stdev(x) for k, x in v.items() if len(x) == 3}
    lgb = base[(t, "LightGBM snapshot + neighbour aggregates")]
    adv = sign * (mu["real"] - mu[shuffle_mode]); thr_a = 2 * max(sd["real"], sd[shuffle_mode])
    gap = abs(lgb - mu["real"]); thr_b = 2 * sd["real"]
    return dict(v=v, mu=mu, sd=sd, metric=metric, sign=sign, lgb=lgb, adv=adv, thr_a=thr_a, a=adv > thr_a,
                gap=gap, thr_b=thr_b, b=gap > thr_b, lgb_better=sign * (lgb - mu["real"]) > 0)

w("## G3 (graph matters), validation only, thresholds unchanged\n")
w("PASS if (a) the real-edge mean beats the shuffled-edge mean in the metric's good direction by more than 2 x the larger of the two seed SDs, and (b) LightGBM + neighbour aggregates is not within 2 x the real-edge seed SD of the real-edge SHARE mean. "
  "The primary G3 uses the cohort shuffle; the same rule with the global shuffle is shown as a sensitivity row. SHARE, seeds 0, 1, 2, fresh process each. SD = sample SD (ddof 1). LightGBM: Phase 5, seed 0, one fit (its features do not depend on depth).\n")
verdict = {}
for d in (2, 3):
    for t in STAGE_A_TASKS:
        G = {sm: gate(g3[d], t, sm) for sm in ("shuffled_cohort", "shuffled_global")}
        g = G["shuffled_cohort"] or G["shuffled_global"]
        if g is None:
            w(f"### Depth {d}, {t}: incomplete\n"); continue
        w(f"### Depth {d}, {t} ({g['metric']}, {METRIC_DIRECTION[g['metric']]} is better)\n")
        w("| Arm | Seed 0 | Seed 1 | Seed 2 | Mean | SD |"); w("|---|---|---|---|---|---|")
        for k in ("real", "shuffled_cohort", "shuffled_global", "none"):
            if len(g["v"][k]) == 3:
                w(f"| SHARE, {MODE_NAME[k]} | " + " | ".join(f"{x:.4f}" for x in g["v"][k]) + f" | {g['mu'][k]:.4f} | {g['sd'][k]:.4f} |")
        for bn in ("LightGBM snapshot", "LightGBM snapshot + neighbour aggregates"):
            w(f"| {bn} | {base[(t, bn)]:.4f} | | | {base[(t, bn)]:.4f} | (one fit) |")
        w("")
        for sm, lab in (("shuffled_cohort", "primary, cohort shuffle"), ("shuffled_global", "sensitivity, global shuffle")):
            x = G[sm]
            if x is None:
                w(f"- G3 ({lab}): not run."); continue
            res = x["a"] and x["b"]
            if sm == "shuffled_cohort":
                verdict[(d, t)] = res
            w(f"- G3 ({lab}): (a) real - shuffle = {x['adv']:+.4f} vs threshold {x['thr_a']:.4f}: {'met' if x['a'] else 'not met'}; "
              f"(b) |LightGBM+agg - real| = {x['gap']:.4f} vs threshold {x['thr_b']:.4f}: {'met' if x['b'] else 'not met'}. **{'PASS' if res else 'FAIL'}.**")
        g = G["shuffled_cohort"] or G["shuffled_global"]
        w(f"- Direction of (b): LightGBM + aggregates is {'better' if g['lgb_better'] else 'worse'} than real-edge SHARE.")
        if g["b"] and abs(g["gap"] - g["thr_b"]) < 0.25 * g["thr_b"]:
            w(f"- Margin: (b) is met by {g['gap'] - g['thr_b']:.4f}, less than a quarter of its threshold; LightGBM is one early-stopped fit on the same validation split.")
        if d == 3 and verdict.get((d, t)) is False:
            w(f"- As fixed by the prompt: at the chosen depth the study cannot discriminate encoders on {t}. No settings were searched to make it pass.")
        w("")

w("## Caveats recorded (G3 stands as written; user decision 2026-12-22)\n")
w("1. Global shuffle (sensitivity row): it does not keep the number of neighbours visible at the seed time (on validation seeds about twice the real graph's, `reports/01-stage-a-rel-trial/shuffle_visibility.md`), so real vs global shuffle mixes edge identity with neighbourhood size. The cohort shuffle keeps visible f2p degrees exactly and is the primary control.")
w("2. study-adverse: both LightGBM baselines (NMAE 0.1306 snapshot, 0.1212 with aggregates) are better than every SHARE arm on validation at both depths. Criterion (b) is met because the gap is large, but in the flat baseline's favour; the rule is not re-ruled. The addendum states that this will be reported as a result.")
w("3. study-outcome, depth 2: criterion (b) was met by a narrow margin (0.0134 vs 0.0130) against one LightGBM fit.")
_gpk = max(r["peak_rss_gb"] for r in g3[3] if r["mode"] == "shuffled_global")
_opk = max(r["peak_rss_gb"] for r in g3[3] if r["mode"] != "shuffled_global")
w(f"4. Memory: G2 is measured on real-edge fits and passes. The global-shuffle fits at depth 3 (sensitivity row) peaked at {_gpk:.2f} GB, {'above' if _gpk >= 18 else 'below'} G2's 18 GB figure and below the 20 GB stop rule (the trainer raises MemoryError above 20 GB). All other depth-3 G3 fits peaked at or below {_opk:.2f} GB. The global shuffle shows about twice as many neighbours per seed (caveat 1), which is why it uses more memory. In Phase 8 a global-shuffle fit that crosses 20 GB stops and is reported, not retried with other settings.\n")
w("## Verdict at the chosen depth (3), primary cohort shuffle\n")
for t in STAGE_A_TASKS:
    w(f"- {t}: **G3 {'PASS' if verdict.get((3, t)) else ('FAIL' if (3, t) in verdict else 'not complete')}**")
w(f"- G2 at depth 3: **{'PASS' if g2 else 'FAIL'}**\n")
du = shutil.disk_usage(".")
import psutil
vm = psutil.virtual_memory()
w(f"Machine at report time: free disk {du.free / 2**30:.0f} GiB; RAM {vm.total / 2**30:.0f} GiB, {vm.available / 2**30:.1f} available; load {', '.join(f'{x:.2f}' for x in os.getloadavg())}. "
  f"Git commits of the fits: feasibility {sorted({r['git_commit'] for r in feas.values()})}; G3 depth 3 {sorted({r['git_commit'] for r in g3[3]})}; G3 depth 2 cohort {sorted({r['git_commit'] for r in g3[2] if r['mode'] == 'shuffled_cohort'})}.")
open("reports/01-stage-a-rel-trial/gates_depth3.md", "w").write("\n".join(L) + "\n")
print("G2", g2, "G3", verdict)
