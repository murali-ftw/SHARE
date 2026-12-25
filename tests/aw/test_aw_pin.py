"""Data pinning (docs/04-adventureworks/data.sha256) and run_aw.py's start rule 4.
Hashes bytes only; no table is parsed and no label is read."""
import importlib.util
import shutil
from pathlib import Path

import pytest

from spatial import aw_pin
from spatial.runner import RunRefused

ROOT = Path(__file__).resolve().parents[2]
DATA = aw_pin.data_dir()
_spec = importlib.util.spec_from_file_location("run_aw", ROOT / "scripts/04-adventureworks/run_aw.py")
R = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(R)

needs_data = pytest.mark.skipif(not (DATA / "adventureworks_bak").is_dir(), reason="SHARE2 data not present")


@pytest.fixture(scope="module")
def copy(tmp_path_factory):
    dst = tmp_path_factory.mktemp("share2_data")
    for sub in ("adventureworks_bak", "labels", "bak"):
        if (DATA / sub).exists():
            shutil.copytree(DATA / sub, dst / sub)
    return dst


def test_manifest_covers_the_inputs():
    pins = aw_pin.read(aw_pin.MANIFEST)
    tables = [r for r in pins if r.startswith("adventureworks_bak/tables/")]
    assert len(tables) == 71
    assert "adventureworks_bak/_foreign_keys.parquet" in pins
    assert {f"labels/{t}.parquet" for t in "DRAP"} <= set(pins)
    assert aw_pin.BAK in pins
    # label hashes equal the frozen ones (labels.sha256, step 2)
    frozen = {l.split()[1]: l.split()[0] for l in (ROOT / "docs/04-adventureworks/labels.sha256").read_text().splitlines()
              if l.strip() and not l.startswith("#")}
    for t, h in frozen.items():
        assert pins[f"labels/{t}"] == h


@needs_data
def test_live_data_matches():
    assert R.check_data() == len(aw_pin.read(aw_pin.MANIFEST)) == 77


@needs_data
def test_untampered_copy_passes(copy):
    assert R.check_data(copy) == 77


def _tamper(path: Path):
    b = bytearray(path.read_bytes())
    b[len(b) // 2] ^= 0xFF
    path.write_bytes(bytes(b))


@needs_data
@pytest.mark.parametrize("rel", ["adventureworks_bak/tables/Purchasing.PurchaseOrderDetail.parquet",
                                 "adventureworks_bak/_foreign_keys.parquet", "labels/A.parquet",
                                 aw_pin.BAK])
def test_tampered_copy_refused(tmp_path, copy, rel):
    d = tmp_path / "d"
    shutil.copytree(copy, d)
    _tamper(d / rel)
    with pytest.raises(RunRefused, match="sha256 differs"):
        R.check_data(d)


@needs_data
def test_missing_and_extra_files_refused(tmp_path, copy):
    d = tmp_path / "d"
    shutil.copytree(copy, d)
    (d / "labels/A.parquet").unlink()
    with pytest.raises(RunRefused, match="missing labels/A.parquet"):
        R.check_data(d)
    shutil.copy(copy / "labels/A.parquet", d / "labels/A.parquet")
    shutil.copy(copy / "labels/A.parquet", d / "adventureworks_bak/tables/Extra.Table.parquet")
    with pytest.raises(RunRefused, match="not in manifest"):
        R.check_data(d)


def test_missing_manifest_refused(tmp_path):
    with pytest.raises(RunRefused, match="manifest missing"):
        R.check_data(tmp_path, tmp_path / "none.sha256")


@needs_data
def test_fit_process_checks_data(tmp_path, monkeypatch, copy):
    """fit_one checks the data right after the lock; with a passing preflight a tampered copy is still refused."""
    d = tmp_path / "d"
    shutil.copytree(copy, d)
    _tamper(d / "labels/A.parquet")
    monkeypatch.setenv("SHARE2_DATA", str(d))
    monkeypatch.setattr(R, "preflight", lambda root, spec=None: {})
    f = dict(task="A", kind="graph", model="share", mode="real", seed=0)
    with pytest.raises(RunRefused, match="labels/A.parquet"):
        R.fit_one(f, tmp_path / "rec.json")
    assert not (tmp_path / "rec.json").exists()
