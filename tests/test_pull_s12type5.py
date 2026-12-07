"""Tests for pull_s12type5.py on small hand-made data."""

import pandas as pd
import pytest

from holdings_pipeline import pull_s12type5 as p


class FakeDB:
    """Stands in for a WRDS connection: records the query, returns a fixed table."""

    def __init__(self, result):
        self.result = result
        self.sql = None

    def raw_sql(self, sql, date_cols=None):
        self.sql = sql
        return self.result


def _mapping(quarters):
    """Two funds per quarter, both filed by manager 100."""
    rows = []
    for q in quarters:
        fdate = pd.Period(q, freq="Q").end_time.normalize()
        for fundno in (1, 2):
            rows.append(
                {
                    "fdate": fdate,
                    "fundno": fundno,
                    "mgrcocd": 100,
                    "fundname": f"FUND {fundno}",
                    "mgrco": "MANAGER",
                }
            )
    return pd.DataFrame(rows)


def test_window_runs_from_the_year_before_to_the_year_after():
    assert p.snapshot_window("2022Q4") == ("2021-01-01", "2023-12-31")
    quarters = p.snapshot_quarters("2022Q4")
    assert len(quarters) == 12
    assert quarters[0] == "2021Q1" and quarters[-1] == "2023Q4"
    assert "2022Q4" in quarters


def test_query_restricts_only_dates_and_columns():
    db = FakeDB(_mapping(["2022Q4"]))
    out = p.pull_s12type5(db, "2021-01-01", "2023-12-31")
    assert out is db.result
    assert "FROM tfn.s12type5" in db.sql
    assert "fdate, fundno, mgrcocd, fundname, mgrco" in db.sql
    assert "BETWEEN '2021-01-01' AND '2023-12-31'" in db.sql


def test_save_and_load_one_file_per_quarter(tmp_path):
    quarters = p.snapshot_quarters("2022Q4")
    raw = tmp_path / "raw" / "s12type5"
    p.save_by_quarter(_mapping(quarters), quarters, raw_dir=raw)
    files = sorted(f.stem for f in raw.glob("*.parquet"))
    assert files == sorted(quarters)
    q4 = p.load_s12type5("2022Q4", data_dir=tmp_path)
    assert len(q4) == 2
    assert (q4["fdate"] == pd.Timestamp("2022-12-31")).all()


def test_missing_snapshot_quarter_stops_the_pull(tmp_path):
    quarters = p.snapshot_quarters("2022Q4")
    with pytest.raises(ValueError, match="2022Q3"):
        p.save_by_quarter(
            _mapping([q for q in quarters if q != "2022Q3"]), quarters, raw_dir=tmp_path
        )
