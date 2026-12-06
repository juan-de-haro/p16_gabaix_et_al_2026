"""Validation of the S12 and S34 history tables committed to design/.

The history tables are in the repository, so these checks also run in CI. The
last two compare them with the tables the pipeline builds for the sample
quarters, and skip when those are missing.
"""

import pandas as pd
import pytest

from data_comparison import coverage_history as p
from holdings_pipeline.s34_history import OUT_DIR as S34_OUT
from settings import config

HISTORIES = {source: p.load_history(source) for source in p.SOURCES}
S12_OUT = config("OUTPUT_DIR") / "s12_history" / "quarterly_coverage.csv"


@pytest.mark.parametrize("source", p.SOURCES)
def test_every_quarter_is_there(source):
    quarters = HISTORIES[source]["quarter"]
    expected = pd.period_range(quarters.iloc[0], quarters.iloc[-1], freq="Q")
    assert quarters.tolist() == [str(q) for q in expected]


def test_no_unexplained_breaks():
    # Fixed limits: the firms change by under 10% and the match rate by under
    # 3 points, except in the quarters of KNOWN_BREAKS.
    assert p.unexplained_breaks(HISTORIES) == []


@pytest.mark.parametrize("source, quarter", list(p.KNOWN_BREAKS))
def test_known_breaks_are_still_breaks(source, quarter):
    # If a known break no longer exceeds a limit, remove it from KNOWN_BREAKS.
    assert quarter in p.breaks(source, HISTORIES[source])


def _compare(committed, built, columns):
    common = built.merge(committed, on="quarter", suffixes=("_built", ""))
    assert len(common) == len(built), "a sample quarter is missing from design/"
    for c in columns:
        assert (common[f"{c}_built"] == common[c]).all(), c


def test_s34_history_matches_the_pipeline():
    path = S34_OUT / "quarterly_coverage.csv"
    if not path.exists():
        pytest.skip("requires the S34 history built by the pipeline")
    columns = ["managers_reported", "holdings_reported", "managers", "firms"]
    _compare(pd.read_csv(p.SOURCES["s34"]["path"]), pd.read_csv(path), columns)


def test_s12_history_matches_the_pipeline():
    if not S12_OUT.exists():
        pytest.skip("requires the S12 history built by the pipeline")
    columns = ["funds", "firms", "fund_firm_positions"]
    _compare(pd.read_csv(p.SOURCES["s12"]["path"]), pd.read_csv(S12_OUT), columns)
