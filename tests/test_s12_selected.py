"""Test S12 sample dates, report selection and cache checks using local fixtures."""

import json
from datetime import date

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from holdings_pipeline import clean_s12, s12_extract
from settings import config


def test_fixed_sample_rejects_env_and_cli(monkeypatch, tmp_path):
    monkeypatch.setenv("START_DATE", "2022-01-01")
    with pytest.raises(ValueError, match="cannot be overridden"):
        config("START_DATE")
    with pytest.raises(ValueError, match="command line"):
        config("END_DATE", cli_vars={"END_DATE": "2024-12-31"})

    from decouple import Config, RepositoryEnv

    import settings

    env = tmp_path / ".env"
    env.write_text("END_DATE=2022-12-31")
    monkeypatch.setattr(settings, "_config", Config(RepositoryEnv(str(env))))
    with pytest.raises(ValueError, match="cannot be overridden"):
        config("END_DATE")


@pytest.mark.parametrize(
    "arguments",
    [["END_DATE=2022-12-31"], ["--END_DATE=2022-12-31"], ["--END_DATE", "2022-12-31"]],
)
def test_cli_date_overrides_are_rejected(arguments):
    from settings import find_all_caps_cli_vars

    with pytest.raises(ValueError, match="command line"):
        config("END_DATE", cli_vars=find_all_caps_cli_vars(arguments))


def bounds_fixture():
    return {
        "tfn.s12": ["1979-06-30", "2026-03-31"],
        "tfn.s12type1": ["1979-06-30", "2026-03-31"],
        "crspm.msf_v2": ["1925-12-31", "2026-10-30"],
        "crspm.msenames": ["1925-12-31", "2024-12-31"],
        "crsp.stocknames_v2": ["1925-12-31", "2025-12-31"],
    }


def test_unavailable_source_stops_before_processing(tmp_path, monkeypatch):
    receipt = tmp_path / "coverage.json"
    receipt.write_text(json.dumps(bounds_fixture()))
    monkeypatch.setattr(s12_extract, "COVERAGE", receipt)
    s12_extract.require_coverage(["2024Q4"])
    with pytest.raises(ValueError, match="2025Q1: crspm.msenames"):
        s12_extract.require_coverage(["2024Q4", "2025Q1"], mapping="msenames")
    s12_extract.require_coverage(["2025Q1", "2025Q4"], mapping="stocknames_v2")


def test_quarter_end_coverage_uses_the_correct_date_for_each_source():
    bounds = bounds_fixture()
    assert s12_extract.missing_sources("2025Q4", bounds) == []
    bounds["crsp.stocknames_v2"][1] = "2025-12-30"
    assert s12_extract.missing_sources("2025Q4", bounds) == ["crsp.stocknames_v2"]
    bounds["crsp.stocknames_v2"][1] = "2025-12-31"
    bounds["tfn.s12"][1] = "2025-12-25"
    bounds["crspm.msf_v2"][1] = "2025-11-28"
    assert s12_extract.missing_sources("2025Q4", bounds) == ["tfn.s12", "crspm.msf_v2"]


def test_prefilter_preserves_report_choice_and_date_precision(tmp_path):
    # The second fund's selected report has no surviving CRSP candidates.
    q = pd.Period("2022Q4")
    end = date(2022, 12, 31)
    header = pd.DataFrame(
        {
            "fundno": [1, 1, 2],
            "rdate": [end] * 3,
            "fdate": [date(2023, 3, 31), end, end],
            "fundname": ["a", "a", "b"],
            "country": ["US"] * 3,
            "ioc": [1] * 3,
        }
    )
    header.to_parquet(tmp_path / "s12type1.parquet", index=False)
    positions = pa.table(
        {
            "fundno": [1],
            "rdate": [end],
            "fdate": [end],
            "shares": [10.0],
            "cusip": ["00000001"],
        }
    )
    pq.write_table(positions, tmp_path / "raw_s12_holdings.parquet")
    snapshot, _, selected, counts = clean_s12.selected_snapshot(tmp_path, q)
    assert list(selected.fundno) == [1, 2]
    assert counts == (1, 1)
    assert snapshot.fundname.tolist() == ["a"]
    assert str(snapshot.rdate.dtype) == "datetime64[ms]"


def test_report_checks_cache_and_classifies_current_run(tmp_path, monkeypatch):
    from holdings_pipeline import s12_reporter as reporter
    from holdings_pipeline.pull_s12 import file_hash

    monkeypatch.setattr(reporter, "YEARS", [2022])
    monkeypatch.setattr(reporter, "annual_dir", lambda year: tmp_path)
    monkeypatch.setattr(reporter, "COVERAGE", tmp_path / "bounds.json")
    reporter.COVERAGE.write_text(json.dumps(bounds_fixture()))
    for name in ("raw_s12_holdings", "s12type1"):
        path = tmp_path / f"{name}.parquet"
        path.write_bytes(b"fixture")
        query = (
            s12_extract.HEADERS
            if name == "s12type1"
            else s12_extract.positions_query("msenames")
        )
        meta = {
            "params": {"start": "2022-01-01", "end": "2022-12-31"},
            "query": query,
            "rows": 4,
            "downloaded_at_utc": "t1",
            "sha256": file_hash(path),
        }
        path.with_suffix(".json").write_text(json.dumps(meta))
    (tmp_path / "source_row_counts.json").write_text(
        json.dumps(
            {
                "year": 2022,
                "name_source": "crspm.msenames",
                "total_rows": 4,
                "report_window": {str(i): {"after": [1, 1, 1]} for i in range(1, 5)},
                "max_report_age_days": 5,
                "rows_by_report_quarter": {str(i): 1 for i in range(1, 5)},
            }
        )
    )
    assert {r["status"] for r in reporter.pull_rows({2022: None}, set())} == {
        "downloaded"
    }
    assert {r["status"] for r in reporter.pull_rows({2022: "t1"}, set())} == {"cached"}
    path.write_bytes(b"corrupt")
    assert all(
        row["status"] == "failed" for row in reporter.pull_rows({2022: "t1"}, set())
    )
