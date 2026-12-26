"""The analysis of synth2c on made-up records. No test label is generated or read."""
import json
import re
from pathlib import Path

import numpy as np
import pytest

from spatial import synth2c_analysis as A
from spatial import synth2c_main as M
from spatial.analysis import holm
from spatial.planted_main import FAILURES_FILE
from test_planted_runner import failure, no_batch
from test_synth2c_main import put_lock, repo, sha  # noqa: F401  (repo is a fixture)

REPO = Path(__file__).resolve().parents[1]
PIN = dict(code_commit="b" * 40, addendum_sha256="c" * 64)
TABLE = M.size_table()


def records(level=None, spread=None, jitter=0.0005):
    """level: {arm: NMAE}; by default SHARE beats its shuffle and equals the rest. spread: {arm: +- per generator seed}."""
    out, rng, sizes = {}, np.random.default_rng(0), M.hidden_sizes(TABLE)
    level = {"share_shuffled_cohort": 0.95, **(level or {})}
    for k, f in M.design().items():
        d = M.describe(f)
        v = level.get(d["arm"], 0.8) + 0.01 * (d["gen_seed"] - 10) + jitter * rng.standard_normal() \
            + (spread or {}).get(d["arm"], 0) * (-1) ** d["gen_seed"]
        h = sizes[d["arm"]]
        out[k] = dict(d, **PIN, metric="nmae", test_metric=v, val_metric=v - 0.01, tree_state="clean", git_commit="a" * 40,
                      torch_version="2.15.0+cu132", device="cuda", layer_impl=M.LAYER_IMPL, cuda_version="13.2", gpu_name="Fake GPU",
                      seconds_total=30.0, epochs_run=20, peak_gpu_memory_gb=0.9, settings=dict(hidden=h),
                      n_params=dict(total=TABLE[h][d["model"]]))
    return out


def analyse(rec, **kw):
    return A.analyse(rec, PIN, TABLE, **kw)


def test_ten_seeds_the_sign_and_the_two_t_quantiles():
    rec, gap = records(jitter=0.0), np.random.default_rng(1).normal(0.02, 0.01, (10, 2))
    for r in rec.values():
        if r["arm"] == "rgat_matched":
            r["test_metric"] += gap[r["gen_seed"] - 10, r["model_seed"]]
    c, x = analyse(rec)["primary"][0], gap.mean(axis=1)
    se = x.std(ddof=1) / np.sqrt(10)
    assert (c["a"], c["b"], c["main"]["n"], c["sensitivity"]["n"], c["delta"]) == ("share", "rgat_matched", 10, 20, 0.0269)
    assert c["main"]["mean"] == pytest.approx(x.mean())  # RGAT matched is worse: positive, SHARE better
    assert c["main"]["ci95"] == pytest.approx([x.mean() - 2.262157 * se, x.mean() + 2.262157 * se], abs=1e-7)
    assert c["main"]["ci90"] == pytest.approx([x.mean() - 1.833113 * se, x.mean() + 1.833113 * se], abs=1e-7)


def test_the_family_is_three_with_holm_and_the_rest_has_no_label():
    res = analyse(records(jitter=0.02))
    assert [(c["a"], c["b"]) for c in res["primary"]] == [("share", "rgat_matched"), ("share_large", "rgat"), ("share", "rgat")]
    assert [c["p_holm"] for c in res["primary"]] == holm([c["main"]["p"] for c in res["primary"]])
    assert res["control"]["p_holm"] == res["control"]["main"]["p"]
    assert [(c["a"], c["b"]) for c in res["descriptive"]] == [("share", "share_large"), ("rgat", "rgat_matched")]
    assert not any({"labels", "p_holm"} & set(c) for c in res["descriptive"])
    part = A.render(res).split("## Descriptive (no labels)")[1].split("\n### ")[0]
    assert not re.search(r"equivalent|better \||p \(Holm\)|detectable", part)


@pytest.mark.parametrize("rgat, spread, phrase", [(0.90, 0, "difference, SHARE better"), (0.81, 0, "equivalent within delta"),
                                                  (0.80, 0, "equivalent within delta"), (0.70, 0, "difference, RGAT matched better"),
                                                  (0.80, 0.1, "no detectable difference")])
def test_every_outcome_of_the_named_contrast(rgat, spread, phrase):
    res = analyse(records({"rgat_matched": rgat}, {"rgat_matched": spread}))
    text = A.render(res)
    line = next(s for s in text.splitlines() if s.startswith("- **SHARE vs RGAT matched**"))
    assert f"**{phrase}**" in line and "hidden 64, 94,369 parameters" in line and res["control_holds"]
    assert ("not larger than δ" in text.split("### Primary")[0]) is (rgat == 0.81)
    assert not re.search(r"\b(tie|ties|tied)\b", text, re.I)
    row = next(s for s in text.split("### Primary family")[1].splitlines() if s.startswith("| SHARE vs RGAT matched"))
    assert ("equivalent within delta" in row) is (phrase == "equivalent within delta")


def test_no_claim_where_the_control_fails():
    res = analyse(records({"share_shuffled_cohort": 0.81, "rgat_matched": 0.9}))  # a difference, but below delta
    text = A.render(res)
    assert res["control"]["labels"][0] == A.DIFF_A and not res["control_holds"]
    assert "**FAILS**" in text and "no claim is made" in text and "**difference, SHARE better**" not in text
    family = text.split("### Primary family")[1].split("###")[0]
    assert "Label" not in family and "better" not in family


@pytest.mark.parametrize("change, match", [
    (dict(code_commit="d" * 40), "code_commit is d+, the lock has b+"), (dict(addendum_sha256="d" * 64), "addendum_sha256 is"),
    (dict(device="cpu"), "disagree on device"), (dict(layer_impl=None), "layer_impl is None"), (dict(layer_impl="dense"), "layer_impl is dense"),
    (dict(tree_state="dirty"), "code version"), (dict(test_metric=None), "test_metric is None"), (dict(gen_seed=12), "does not describe this fit"),
    (dict(torch_version="2.14.0"), "disagree on torch_version"), (dict(settings=dict(hidden=63)), "hidden size is 63, the size rule gives 64"),
    (dict(n_params=dict(total=1)), "parameter count is 1")])
def test_bad_records_are_refused(change, match):
    rec = records()
    next(iter(rec.values())).update(change)
    with pytest.raises(A.RecordsRefused, match=match):
        analyse(rec)


def test_records_that_agree_on_another_commit_or_are_missing_are_refused():
    rec = records()
    for r in rec.values():
        r["code_commit"] = "d" * 40
    with pytest.raises(A.RecordsRefused, match="the lock has"):
        analyse(rec)
    rec = records()
    del rec[list(rec)[5]]
    with pytest.raises(A.RecordsRefused, match="1 of 100 records are missing"):
        analyse(rec)


def test_the_synth2b_rows(tmp_path):
    d = dict(status=dict(complete=True), meta=dict(addendum_sha256="e" * 64, code_commit="f" * 40),
             arms=[dict(cell=c, arm=a, mean=m, sd=0.01) for c, a, m in (("T3p", "share", 0.1), ("T3", "share", 0.7203), ("T3", "rgat", 0.7260),
                                                                        ("T3p", "rgat", 0.2))],
             primary=dict(T3=[dict(a="share", b="rgat", main=dict(mean=0.0058, ci95=[0.0017, 0.0098]))]))
    (tmp_path / "reports").mkdir(), (tmp_path / "prereg").mkdir()
    f = tmp_path / "reports/synth2b_results.json"
    f.write_text(json.dumps(d))
    before = sha(f)
    (tmp_path / "prereg/LOCK_synth2b").write_text("0" * 64)
    assert "not a complete result under prereg/LOCK_synth2b" in A.reference(tmp_path)["why"]
    (tmp_path / "prereg/LOCK_synth2b").write_text("e" * 64 + "  prereg/addendum_synth2b.md\n")
    text = A.render(analyse(records(), ref=A.reference(tmp_path))).split("### T3 in synth2b")[1]
    assert "| synth2b | 0 to 9 | 0.7203 (0.0100) | 0.7260 (0.0100) | +0.0058 [+0.0017, +0.0098] |" in text and "| synth2c | 10 to 19 | 0.8" in text
    f.unlink()
    text = A.render(analyse(records(), ref=A.reference(tmp_path)))
    assert "The synth2b row is empty:** synth2b_results.json could not be read" in text and "| synth2b | 0 to 9 |  |  |  |" in text
    f.write_text(json.dumps(d))
    assert sha(f) == before


def test_the_report_states_the_design_sizes_and_costs():
    text, sizes = A.render(analyse(records())), M.hidden_sizes(TABLE)
    for s in ("5 arms × 10 fresh generator seeds (10 to 19) × 2 model seeds = 100 fits", "with 9 df", "t = 2.262 for 95%, 1.833 for 90%",
              "20 paired fits (19 df)", "Holm over the 3", "edgewise (spatial.synth2b_layers)", "±0.0269", "| SHARE | 64 | 94,369 | 30.0 |",
              f"| RGAT matched | {sizes['rgat_matched']} |", f"| SHARE large | {sizes['share_large']} |"):
        assert s in text, s


def test_main_needs_the_lock_and_writes_the_report(repo, tmp_path, monkeypatch, capsys):  # noqa: F811
    root, x = repo
    runs, reports = tmp_path / "runs", tmp_path / "reports"
    runs.mkdir(), reports.mkdir()
    args = ["--runs", str(runs), "--reports", str(reports)]
    with monkeypatch.context() as m:
        m.setattr(A, "load_records", lambda *a: pytest.fail("a record was read without a lock"))
        assert A.main(args, root) == 4 and "LOCK_synth2c does not exist" in capsys.readouterr().err
    put_lock(root)
    pin = M.pinned(root)
    rec, gone = {k: dict(r, **pin) for k, r in records().items()}, list(M.design())[7]
    for k, r in rec.items():
        if k != gone:
            (runs / f"{k}.json").write_text(json.dumps(r))
    assert A.main(args, root) == 4 and not list(reports.iterdir()) and gone in capsys.readouterr().err
    (runs / FAILURES_FILE).write_text(json.dumps(failure(gone)) + "\n")
    assert A.main(args, root) == 4
    text = (reports / "synth2c_results.md").read_text()
    assert "INCOMPLETE" in text and "99 of 100" in text and "NMAE" not in text
    M.PM.reopen([gone], runs, running=no_batch, log=lambda s: None)
    (runs / f"{gone}.json").write_text(json.dumps(rec[gone]))
    assert A.main(args, root) == 0 and pin["code_commit"] == x
    text = (reports / "synth2c_results.md").read_text()
    assert "**Run status: complete.** 100 of 100" in text and {p.name for p in reports.iterdir()} == {"synth2c_results.md", "synth2c_results.json"}
