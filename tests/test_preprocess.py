"""Tests for preprocess.py.

Unit tests use small synthetic tables with a low minimum degree. Output tests
check the saved tables in DATA_DIR/preprocessed and are skipped when they do
not exist yet.

    uv run pytest tests/test_preprocess.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from holdings_pipeline.preprocess import (
    LOG_COLUMNS,
    TABLES,
    check_alignment,
    degree_filter,
    drop_concentrated,
    firm_universe,
    preprocess_quarter,
)
from settings import config

Q = pd.Timestamp("2022-12-31")


def _firm(permco, size_grp="large", be=10.0, beta_60m=1.0):
    return {
        "quarter": Q,
        "permco": permco,
        "me": 100.0,
        "be": be,
        "log_be_me": 0.0,
        "at_gr1": 0.1,
        "gp_at": 0.2,
        "ret_12_1": 0.0,
        "div_at": 0.01,
        "beta_60m": beta_60m,
        "size_grp": size_grp,
    }


@pytest.fixture(scope="module")
def firms():
    return pd.DataFrame(
        [
            _firm(1),
            _firm(2),
            _firm(3, size_grp="mega"),
            _firm(4, size_grp="micro"),
            _firm(5, be=-1.0),
            _firm(6, beta_60m=np.nan),
            _firm(7, size_grp=None),
            _firm(1) | {"quarter": pd.Timestamp("2022-09-30")},  # other quarter
        ]
    )


def _holdings(positions):
    rows = [
        {"quarter": Q, "investor_id": i, "permco": p, "dollar_holding": float(v)}
        for i, p, v in positions
    ]
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def holdings():
    return _holdings(
        [
            ("A", 1, 10), ("A", 2, 10), ("A", 3, 10),
            ("B", 1, 10), ("B", 2, 10), ("B", 3, 10),
            # 90% in firm 1: concentrated, dropped
            ("C", 1, 90), ("C", 2, 5), ("C", 3, 5),
            # 90% in a micro cap; 50/50 once restricted to the universe: kept
            ("D", 4, 900), ("D", 1, 10), ("D", 2, 10),
            # Only firm 1 left after the firm screen: 100%, dropped
            ("E", 1, 10), ("E", 6, 10),
        ]
    )  # fmt: skip


@pytest.fixture(scope="module")
def inputs(holdings, firms):
    """Clean inputs of one quarter, as preprocess_quarter receives them."""
    permcos = range(1, 8)
    return {
        "holdings": holdings,
        "investors": pd.DataFrame(
            {
                "quarter": Q,
                "investor_id": list("ABCDE"),
                "n_holdings": 0,
                "aum": 0.0,
                "name": list("abcde"),
            }
        ),
        "firms": firms,
        "firms_full": pd.DataFrame({"quarter": Q, "permco": permcos, "agr": 1.0}),
        "firm_names": pd.DataFrame({"permco": permcos, "name": "x", "quarter": Q}),
    }


@pytest.fixture(scope="module")
def tables(inputs):
    return preprocess_quarter(quarter="2022Q4", min_degree=2, **inputs)


def test_firm_universe(firms):
    eligible, log = firm_universe(firms[firms["quarter"] == Q], Q)
    assert set(eligible["permco"]) == {1, 2, 3}
    assert [row["n_firms"] for row in log] == [7, 5, 4, 3]


def test_drop_concentrated():
    h = _holdings([("X", 1, 75), ("X", 2, 25), ("Y", 1, 76), ("Y", 2, 24)])
    assert set(drop_concentrated(h)["investor_id"]) == {"X"}  # exactly 75% kept


def test_degree_filter_iterates_until_convergence():
    h = _holdings([("X", 1, 1), ("X", 2, 1), ("Y", 1, 1), ("Y", 2, 1),
                   ("Z", 1, 1), ("Z", 3, 1)])  # fmt: skip
    out, passes = degree_filter(h, min_degree=2)
    # Firm 3 has one investor; dropping it leaves Z with one firm
    assert set(out["investor_id"]) == {"X", "Y"}
    assert set(out["permco"]) == {1, 2}
    assert passes == 3


def test_final_sample(tables):
    h = tables["holdings"]
    assert set(h["investor_id"]) == {"A", "B", "D"}
    assert set(h["permco"]) == {1, 2, 3}


def test_concentration_measured_after_firm_screen(tables):
    d = tables["holdings"].query("investor_id == 'D'")
    assert d["portfolio_weight"].tolist() == pytest.approx([0.5, 0.5])


def test_weights_and_investor_totals(tables):
    h, inv = tables["holdings"], tables["investors"].set_index("investor_id")
    assert h.groupby("investor_id")["portfolio_weight"].sum().to_numpy() == (
        pytest.approx(1.0)
    )
    assert inv.loc["D", "n_holdings"] == 2
    assert inv.loc["D", "aum"] == 20.0
    assert inv.loc["A", "name"] == "a"


def test_tables_aligned(tables):
    assert set(tables) == set(TABLES)
    check_alignment(tables)
    assert (tables["firm_quarterly"]["quarter"] == Q).all()


def test_filter_log(tables):
    log = tables["filter_log"]
    assert list(log.columns) == LOG_COLUMNS
    h = log[log["step"].str.startswith("2")].set_index("step")
    assert h["n_investors"].tolist() == [5, 5, 3, 3]
    assert h["n_obs"].is_monotonic_decreasing


def test_concentration_rule_can_be_skipped(inputs):
    t = preprocess_quarter(quarter="2022Q4", max_weight=None, min_degree=2, **inputs)
    assert "C" in set(t["holdings"]["investor_id"])


def test_rejects_other_quarters(inputs):
    other = inputs | {
        "holdings": inputs["holdings"].assign(quarter=pd.Timestamp("2022-09-30"))
    }
    with pytest.raises(ValueError, match="only 2022Q4"):
        preprocess_quarter(quarter="2022Q4", **other)


# Checks on saved outputs --------------------------------------------------

OUT_DIR = Path(config("DATA_DIR")) / "preprocessed"
SAVED = sorted(p.stem for p in (OUT_DIR / "holdings").glob("*.parquet"))

FIRM_STEPS = [
    "1a_firms_all",
    "1b_firms_drop_micro_nano",
    "1c_firms_drop_nonpositive_or_missing_be",
    "1d_firms_drop_missing_chars",
]
# Plausible share of firms each firm screen keeps relative to the previous
# step, as (lower, upper). Set from what each step does, not observed ratios.
KEEP_RANGE = {
    # Micro and nano caps (below the NYSE 20th size percentile) are roughly
    # 60% of US stocks by count (Fama and French, 2008). The upper bound
    # catches a size filter that silently removes nothing.
    "1b_firms_drop_micro_nano": (0.25, 0.75),
    # Negative or missing book equity is uncommon outside micro caps.
    "1c_firms_drop_nonpositive_or_missing_be": (0.85, 1.00),
    # Firms with short return histories lack beta_60m, and new firms lack
    # asset growth, so this step can drop a noticeable share.
    "1d_firms_drop_missing_chars": (0.60, 1.00),
}
# The paper's final sample has roughly 1,500-1,800 firms per quarter
# (Figure 2). The firm universe before the holdings filters should be at least
# that large, but well below the number of non-micro US firms.
FIRM_UNIVERSE_RANGE = (1_500, 3_500)


def _read(table, quarter):
    return pd.read_parquet(OUT_DIR / table / f"{quarter}.parquet")


@pytest.mark.skipif(not SAVED, reason="No saved preprocessed tables yet")
@pytest.mark.parametrize("quarter", SAVED)
def test_saved_quarter(quarter):
    tables = {name: _read(name, quarter) for name in TABLES}
    check_alignment(tables)
    h = tables["holdings"]
    assert not h.duplicated(["investor_id", "permco"]).any()
    assert h["quarter"].nunique() == 1 and h["quarter"].dt.is_quarter_end.all()
    assert (h["dollar_holding"] > 0).all()
    assert h.groupby("investor_id").size().min() >= 20
    assert h.groupby("permco").size().min() >= 20
    weights = h.groupby("investor_id")["portfolio_weight"].sum()
    assert np.allclose(weights, 1.0)

    log = tables["filter_log"].set_index("step")
    firms = log.loc[FIRM_STEPS, "n_firms"]
    assert firms.is_monotonic_decreasing
    for step, (low, high) in KEEP_RANGE.items():
        prev = FIRM_STEPS[FIRM_STEPS.index(step) - 1]
        assert low <= firms[step] / firms[prev] <= high, step
    low, high = FIRM_UNIVERSE_RANGE
    assert low <= firms[FIRM_STEPS[-1]] <= high
    rows = log.loc[log.index.str.startswith("2"), "n_obs"]
    assert rows.is_monotonic_decreasing
    assert log["n_obs"].iloc[-1] == len(h)
