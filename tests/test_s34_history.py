"""Tests for s34_history.py on small hand-made S34 files (no WRDS needed)."""

import pandas as pd
import pytest

from holdings_pipeline import pull_s34
from holdings_pipeline.clean_s34 import quarter_file
from holdings_pipeline.s34_history import COLUMNS, main, summarize


def _write_quarter(data_dir, rdate, scale=1):
    """Save a filter log and holdings for one quarter, as clean_s34.py does."""
    s34_dir = data_dir / "clean" / "s34"
    steps = {
        "1_download": (1000, 100, None),
        "2_match_cusip": (900, 99, 500),
        "3_common_stock": (700, 98, 400),
        "4_price": (690, 98, 395),
        "5_aggregate_permco": (680, 97, 390),
    }
    log = pd.DataFrame(
        [
            {"quarter": pd.Timestamp(rdate), "step": step, "n_obs": o * scale,
             "n_investors": i, "n_firms": f}
            for step, (o, i, f) in steps.items()
        ]
    )  # fmt: skip
    holdings = pd.DataFrame({"dollar_holding": [1.5e9, 2.5e9]})
    quarter_file(rdate, "log", s34_dir).parent.mkdir(parents=True, exist_ok=True)
    log.to_parquet(quarter_file(rdate, "log", s34_dir), index=False)
    holdings.to_parquet(quarter_file(rdate, "holdings", s34_dir), index=False)


def test_summary_row_comes_from_the_log_and_holdings(tmp_path):
    _write_quarter(tmp_path, "2022-12-31")
    row = summarize(["2022Q4"], tmp_path).iloc[0]
    assert list(row.index) == COLUMNS
    assert row["managers_reported"] == 100 and row["holdings_reported"] == 1000
    assert row["cusip_match_pct"] == 90.0
    assert (row["managers"], row["firms"], row["manager_firm_positions"]) == (
        97,
        390,
        680,
    )
    assert row["holdings_usd"] == 4e9


def test_a_missing_step_stops_the_summary(tmp_path):
    _write_quarter(tmp_path, "2022-12-31")
    path = quarter_file("2022-12-31", "log", tmp_path / "clean" / "s34")
    log = pd.read_parquet(path)
    log[log["step"] != "2_match_cusip"].to_parquet(path, index=False)
    with pytest.raises(KeyError):
        summarize(["2022Q4"], tmp_path)


def test_main_writes_one_row_per_quarter(tmp_path, monkeypatch):
    for rdate in ("2022-09-30", "2022-12-31"):
        _write_quarter(tmp_path, rdate)
    monkeypatch.setattr(pull_s34, "sample_quarters", lambda: ["2022Q3", "2022Q4"])
    out = tmp_path / "coverage.csv"
    main(["--out", str(out)], tmp_path)
    table = pd.read_csv(out)
    assert table["quarter"].tolist() == ["2022Q3", "2022Q4"]
