"""Tests for clean_firm_monthly.py, on synthetic CRSP monthly rows.

uv run pytest tests/test_firm_monthly.py
"""

import numpy as np
import pandas as pd
import pytest

from holdings_pipeline.clean_firm_monthly import (
    check,
    firm_months,
    security_months,
)


def _row(permno, permco, month, prc, shrout, ret, **overrides):
    row = {
        "permno": permno,
        "permco": permco,
        "mthcaldt": month,
        "mthprc": str(prc),
        "shrout": shrout,
        "mthret": None if ret is None else str(ret),
        "securitytype": "EQTY",
        "securitysubtype": "COM",
        "sharetype": "NS",
        "issuertype": "CORP",
        "primaryexch": "N",
    }
    row.update(overrides)
    return row


def _monthly(rows):
    return pd.DataFrame(rows)


def test_firm_return_weights_securities_by_last_months_market_cap():
    rows = [
        # Firm 1: two share classes. Month 1 caps 100 and 300 (millions).
        _row(10, 1, "2022-01-31", 10.0, 10_000, 0.00),
        _row(11, 1, "2022-01-31", 30.0, 10_000, 0.00),
        # Month 2: weights are month 1's caps, 1/4 and 3/4, not month 2's.
        _row(10, 1, "2022-02-28", 20.0, 10_000, 0.10),
        _row(11, 1, "2022-02-28", 30.0, 10_000, -0.10),
    ]
    firm = firm_months(security_months(_monthly(rows)))
    feb = firm[firm["month"].eq(pd.Timestamp("2022-02-28"))].iloc[0]
    assert feb["ret"] == pytest.approx(0.25 * 0.10 + 0.75 * -0.10)
    assert feb["me"] == pytest.approx(200 + 300)
    assert feb["n_securities"] == 2 and feb["n_return_securities"] == 2


def test_first_month_and_gaps_use_the_current_market_cap():
    rows = [
        _row(10, 1, "2022-01-31", 10.0, 10_000, 0.02),
        _row(11, 1, "2022-01-31", 30.0, 10_000, 0.06),
        # Security 10 skips February: in March its weight is March's cap.
        _row(11, 1, "2022-02-28", 30.0, 10_000, 0.00),
        _row(10, 1, "2022-03-31", 10.0, 10_000, 0.10),
        _row(11, 1, "2022-03-31", 30.0, 10_000, 0.00),
    ]
    firm = firm_months(security_months(_monthly(rows))).set_index("month")
    assert firm.loc["2022-01-31", "ret"] == pytest.approx(0.25 * 0.02 + 0.75 * 0.06)
    assert firm.loc["2022-03-31", "ret"] == pytest.approx(0.25 * 0.10)


def test_only_common_stocks_count():
    rows = [
        _row(10, 1, "2022-01-31", 10.0, 10_000, 0.10),
        _row(12, 1, "2022-01-31", 10.0, 10_000, 0.90, sharetype="AD"),
        _row(13, 1, "2022-01-31", 10.0, 10_000, 0.90, primaryexch="B"),
        _row(14, 1, "2022-01-31", 10.0, 10_000, 0.90, securitysubtype="ETF"),
        _row(15, 1, "2022-01-31", 10.0, 10_000, 0.90, issuertype="REIT"),
    ]
    firm = firm_months(security_months(_monthly(rows)))
    assert len(firm) == 1
    assert firm["ret"].iloc[0] == pytest.approx(0.10)
    assert firm["n_securities"].iloc[0] == 1


def test_negative_prices_are_bid_ask_midpoints():
    rows = [_row(10, 1, "2022-01-31", -10.0, 10_000, 0.01)]
    firm = firm_months(security_months(_monthly(rows)))
    assert firm["me"].iloc[0] == pytest.approx(100.0)


def test_a_firm_without_a_return_is_kept_with_a_missing_return():
    rows = [
        _row(10, 1, "2022-01-31", 10.0, 10_000, None),
        _row(20, 2, "2022-01-31", 10.0, 10_000, 0.05),
    ]
    firm = firm_months(security_months(_monthly(rows))).set_index("permco")
    assert np.isnan(firm.loc[1, "ret"])
    assert firm.loc[1, "n_return_securities"] == 0
    assert firm.loc[2, "ret"] == pytest.approx(0.05)


def test_duplicate_security_months_raise():
    rows = [
        _row(10, 1, "2022-01-31", 10.0, 10_000, 0.01),
        _row(10, 1, "2022-01-31", 11.0, 10_000, 0.02),
    ]
    with pytest.raises(ValueError, match="more than one row"):
        security_months(_monthly(rows))


def test_check_rejects_returns_below_minus_one():
    firm = pd.DataFrame(
        {"month": [pd.Timestamp("2022-01-31")], "permco": [1], "ret": [-1.5]}
    )
    with pytest.raises(ValueError, match="below -100%"):
        check(firm)
    # -100% is a valid return (a worthless delisting).
    check(firm.assign(ret=[-1.0]))
