"""A preview must never install incomplete results where benchmark tests look."""

import runpy
import shutil
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PREVIEW = runpy.run_path(str(ROOT / "design/site_audit_2022/build_preview.py"))


@pytest.mark.parametrize("has_live_run", [False, True])
def test_snapshots_are_isolated_from_live_results(tmp_path, has_live_run):
    root, stage = tmp_path / "checkout with spaces", tmp_path / "preview with spaces"
    root.mkdir()
    stage.mkdir()
    (root / "src").mkdir()
    (root / "docs_src/site").mkdir(parents=True)
    for name in ("README.md", "chartbook.toml"):
        shutil.copyfile(ROOT / name, root / name)
    audited = PREVIEW["AUDIT"] / "benchmarks"
    shutil.copytree(ROOT / audited, root / audited)
    live = root / "_data/benchmarks/managed_portfolio"
    if has_live_run:
        for path in ("results/2022Q4.parquet", "metadata/2022Q4.json"):
            (live / path).parent.mkdir(parents=True)
            (live / path).write_bytes(b"existing production output")

    PREVIEW["prepare_project"](root, stage)

    original = tomllib.loads((root / "chartbook.toml").read_text(encoding="utf-8"))
    copied = tomllib.loads((stage / "chartbook.toml").read_text(encoding="utf-8"))
    for key, rel in PREVIEW["SNAPSHOTS"].items():
        assert original["dataframes"][key]["path"] == f"_data/benchmarks/{rel}"
        assert copied["dataframes"][key]["path"] == (audited / rel).as_posix()
        assert (stage / audited / rel).read_bytes() == (
            ROOT / audited / rel
        ).read_bytes()
    assert not (stage / "_data").exists()
    if has_live_run:
        for path in ("results/2022Q4.parquet", "metadata/2022Q4.json"):
            assert (live / path).read_bytes() == b"existing production output"
    else:
        assert not (root / "_data").exists()
