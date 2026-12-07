"""Recheck S12 files on disk, by quarter, without using the build's verdicts.

Each test name matches one check in holdings_pipeline.s12_history.CHECKS.
CI can run without WRDS data. Once a quarter exists, missing inputs are errors.
"""

import json
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import pytest

from holdings_pipeline.clean_s12 import MAX_REPORT_AGE_DAYS
from settings import config

# Allow rounding when adding a fund's portfolio weights.
WEIGHT_SUM_ATOL = 1e-10
# Allow summation-order differences between security and firm dollar totals.
VALUE_RTOL = 1e-12
# Preserve the cleaner's np.isclose absolute floor in USD.
VALUE_ATOL = 1e-8
# Ignore rounding within one millionth of the firm's market equity.
OWNERSHIP_ATOL = 1e-6
# MAX_REPORT_AGE_DAYS is the pipeline's inclusive five-calendar-day cutoff.

DATA_DIR = Path(config("DATA_DIR"))
CLEAN = DATA_DIR / "clean" / "s12"
EXCEPTIONS = Path(__file__).resolve().parents[1] / "design/s12_history/exceptions.csv"
PERIODS = pd.period_range(config("START_DATE"), config("END_DATE"), freq="Q")
QUARTERS = [str(period) for period in PERIODS if (CLEAN / str(period)).is_dir()]
pytestmark = pytest.mark.skipif(
    not QUARTERS, reason="requires a clean S12 quarter within the configured sample"
)
POSITIVE_COLUMNS = [
    "shares",
    "dollar_holding",
    "me",
    "portfolio_weight",
    "ownership_share",
]


@pytest.fixture(scope="module", params=QUARTERS or [None], ids=QUARTERS or ["no-data"])
def quarter(request):
    return pd.Period(request.param, freq="Q")


@pytest.fixture(scope="module")
def holdings(quarter):
    return pd.read_parquet(
        CLEAN / str(quarter) / "holdings_s12.parquet",
        columns=[
            "quarter",
            "investor_id",
            "permco",
            "rdate",
            "fdate",
            "ownership_flag",
            *POSITIVE_COLUMNS,
        ],
    )


@pytest.fixture(scope="module")
def securities(quarter):
    return pd.read_parquet(
        CLEAN / str(quarter) / "holdings_s12_security.parquet",
        columns=["quarter", "investor_id", "permno", "dollar_holding"],
    )


@pytest.fixture(scope="module")
def investors(quarter):
    return pd.read_parquet(
        CLEAN / str(quarter) / "investors_s12.parquet",
        columns=["quarter", "investor_id"],
    )


@pytest.fixture(scope="module")
def firms(quarter):
    return pd.read_parquet(
        CLEAN / str(quarter) / "firm_names_s12.parquet", columns=["quarter", "permco"]
    )


@pytest.fixture(scope="module")
def filter_log(quarter):
    return pd.read_parquet(
        CLEAN / str(quarter) / "filter_log_s12.parquet", columns=["quarter", "n_obs"]
    )


def test_nonempty(holdings):
    assert len(holdings) > 0


def _assert_unique(frame, keys):
    assert frame[keys].notna().all().all(), f"null key in {keys}"
    duplicates = int(frame.duplicated(keys).sum())
    assert duplicates == 0, f"{duplicates} duplicate row(s) for {keys}"


def test_unique_fund_firm(holdings):
    _assert_unique(holdings, ["quarter", "investor_id", "permco"])


def test_unique_fund_security(securities):
    _assert_unique(securities, ["quarter", "investor_id", "permno"])


def test_positive_finite_values(holdings):
    for col in POSITIVE_COLUMNS:
        values = holdings[col].to_numpy()
        assert np.isfinite(values).all() and (values > 0).all(), col


def test_portfolio_weights_sum_to_one(holdings):
    deviation = holdings.groupby("investor_id").portfolio_weight.sum().sub(1).abs()
    max_deviation = deviation.max()
    assert max_deviation < WEIGHT_SUM_ATOL


def test_aggregation_preserves_value(holdings, securities):
    security_usd = securities.dollar_holding.sum()
    firm_usd = holdings.dollar_holding.sum()
    assert np.isclose(security_usd, firm_usd, rtol=VALUE_RTOL, atol=VALUE_ATOL)


def test_investor_coverage(holdings, investors):
    assert set(holdings.investor_id.unique()) == set(investors.investor_id)


def test_firm_coverage(holdings, firms):
    assert set(holdings.permco.unique()) == set(firms.permco)


def test_filter_rows_nonincreasing(filter_log):
    counts = filter_log.n_obs
    assert not counts.empty and counts.notna().all()
    assert counts.is_monotonic_decreasing, counts.tolist()


def test_quarter_keys_are_quarter_end_dates(
    quarter, holdings, securities, investors, firms, filter_log
):
    for frame in (holdings, securities, investors, firms, filter_log):
        dates = frame["quarter"]
        assert pd.api.types.is_datetime64_any_dtype(dates)
        assert dates.notna().all() and dates.eq(quarter.end_time.normalize()).all()


def test_reports_within_five_days_of_quarter_end(holdings):
    age = (holdings.quarter - holdings.rdate).dt.days
    assert age.notna().all() and age.between(0, MAX_REPORT_AGE_DAYS).all()


def test_vintage_not_before_report(holdings):
    assert holdings[["fdate", "rdate"]].notna().all().all()
    assert holdings.fdate.ge(holdings.rdate).all()


@cache
def known_exceptions():
    """Only ownership warnings in the versioned list are accepted."""
    table = pd.read_csv(EXCEPTIONS).query("exception == 'ownership_above_one'")
    return set(zip(table["quarter"], table["permco"], strict=True))


def test_firm_ownership_at_most_one(quarter, holdings):
    # Rebuild ownership from holding values and CRSP equity, including all funds.
    total = (holdings.dollar_holding / holdings.me).groupby(holdings.permco).sum()
    observed = set(total.index[total > 1 + OWNERSHIP_ATOL])
    expected = {p for q, p in known_exceptions() if q == str(quarter)}
    assert observed == expected, (
        f"unexpected PERMCOs: {sorted(observed - expected)}; "
        f"no longer flagged: {sorted(expected - observed)}"
    )
    saved = holdings.groupby("permco").ownership_share.sum()
    assert set(saved.index[saved > 1 + OWNERSHIP_ATOL]) == observed
    assert holdings.ownership_flag.notna().all()
    assert holdings.ownership_flag.eq(holdings.permco.isin(observed)).all()


@cache
def _raw_counts(year):
    """Read only RDATE once per raw year and use the independent WRDS receipt."""
    directory = DATA_DIR / "raw" / "s12" / str(year)
    receipt = json.loads((directory / "source_row_counts.json").read_text("utf-8"))
    assert receipt["year"] == year, f"{year}: wrong receipt year"
    expected = receipt["rows_by_report_quarter"]
    assert set(expected) == set("1234"), f"{year}: missing quarterly WRDS counts"
    assert sum(expected.values()) == receipt["total_rows"], (
        f"{year}: inconsistent receipt"
    )
    grouped = (
        pl.scan_parquet(directory / "raw_s12_holdings.parquet")
        .group_by(
            pl.col("rdate").dt.year().alias("year"),
            pl.col("rdate").dt.quarter().alias("q"),
        )
        .len()
        .collect()
    )
    return {(y, q): n for y, q, n in grouped.iter_rows()}, receipt


def test_annual_rows_match_wrds_count(quarter):
    counts, receipt = _raw_counts(quarter.year)
    assert all(y == quarter.year and q in (1, 2, 3, 4) for y, q in counts), (
        "Annual raw positions contain a null or out-of-year report date"
    )
    assert sum(counts.values()) == receipt["total_rows"]


def test_quarter_rows_match_wrds_count(quarter):
    counts, receipt = _raw_counts(quarter.year)
    assert (
        counts.get((quarter.year, quarter.quarter), 0)
        == (receipt["rows_by_report_quarter"][str(quarter.quarter)])
    )
