"""Check the isolated preview against its committed benchmark snapshots."""

import re
import runpy
import shutil
import tomllib
from pathlib import Path

import pandas as pd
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

    production_manifest = (root / "chartbook.toml").read_bytes()
    PREVIEW["prepare_project"](root, stage)

    assert (root / "chartbook.toml").read_bytes() == production_manifest
    original = tomllib.loads(production_manifest.decode("utf-8"))
    copied = tomllib.loads((stage / "chartbook.toml").read_text(encoding="utf-8"))
    for key, rel in PREVIEW["SNAPSHOTS"].items():
        assert original["dataframes"][key]["path"] == f"_data/benchmarks/{rel}"
        assert copied["dataframes"][key]["path"] == (audited / rel).as_posix()
        assert (stage / audited / rel).read_bytes() == (
            ROOT / audited / rel
        ).read_bytes()
    mp = "managed_portfolio_results"
    assert copied["dataframes"][mp] == {
        **original["dataframes"][mp],
        "path": copied["dataframes"][mp]["path"],
    }
    assert not (stage / "_data").exists()
    if has_live_run:
        for path in ("results/2022Q4.parquet", "metadata/2022Q4.json"):
            assert (live / path).read_bytes() == b"existing production output"
    else:
        assert not (root / "_data").exists()


@pytest.mark.parametrize(
    "name,first_quarter,n_quarters",
    [
        ("relative_valuation_results", "2022Q1", 4),
        ("return_comovement_results", "2022Q2", 3),
    ],
)
def test_preview_descriptions_match_the_file(tmp_path, name, first_quarter, n_quarters):
    PREVIEW["prepare_project"](ROOT, tmp_path)
    preview = tomllib.loads((tmp_path / "chartbook.toml").read_text(encoding="utf-8"))
    entry = preview["dataframes"][name]
    rows = pd.read_parquet(tmp_path / entry["path"])
    columns = ["window", "first_quarter", "last_quarter", "n_quarters"]
    windows = set(rows[columns].itertuples(index=False, name=None))
    assert windows == {
        ("paper", first_quarter, "2022Q4", n_quarters),
        ("sample", first_quarter, "2022Q4", n_quarters),
    }
    for field in ("description", "docs"):
        for window, start, end, _ in windows:
            assert re.search(rf"(?<![\w-]){window}(?![\w-])", entry[field]), field
            assert start in entry[field] and end in entry[field], field
        assert "2005Q" not in entry[field] and "2025Q" not in entry[field]
    if name == "return_comovement_results":
        assert set(rows["n_months"]) == {9}
        assert "FDATE" in entry["docs"] and "public" in entry["docs"].lower()
