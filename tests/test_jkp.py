"""Tests for clean_jkp.py.

Unit tests use a small synthetic JKP panel that covers the aggregation rules:
one gvkey with two share classes (Berkshire A/B), several gvkeys in one PERMCO
(Liberty Media tracking stocks), and firms that the preprocessed layer will
drop later (kept here on purpose). Output tests check
the saved firm tables in DATA_DIR and are skipped when they do not exist yet.

    uv run pytest tests/test_jkp.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from holdings_pipeline.clean_jkp import build_firm_quarterly, build_jkp_full
from settings import config

Q = pd.Timestamp("2022-12-31")


def _row(permno, permco, gvkey, size_grp, me, be, **chars):
    base = {
        "at_gr1": 0.1,
        "gp_at": 0.2,
        "ret_12_1": 0.0,
        "div_at": 0.01,
        "beta_60m": 1.0,
    }
    base.update(chars)
    return {
        "permno": permno,
        "permco": permco,
        "gvkey": gvkey,
        "eom": Q,
        "size_grp": size_grp,
        "me": me,
        "book_equity": be,
        **base,
    }


@pytest.fixture(scope="module")
def jkp():
    rows = [
        _row(1, 7, "A", "mega", 1000.0, 50.0),
        # Berkshire-like: one gvkey, two classes, book equity repeated
        _row(2, 540, "B", "mega", 300.0, 200.0, beta_60m=1.0),
        _row(3, 540, "B", "large", 100.0, 200.0, beta_60m=3.0),
        # Liberty-like: three classes, two gvkeys
        _row(4, 543, "C1", "small", 20.0, 10.0),
        _row(5, 543, "C1", "micro", 10.0, 10.0),
        _row(6, 543, "C2", "small", 30.0, 15.0),
        # Only micro/nano: kept here, dropped in preprocessed
        _row(7, 700, "D", "micro", 5.0, 5.0),
        _row(8, 700, "D", "nano", 1.0, 5.0),
        # Negative book equity: kept here, dropped in preprocessed
        _row(9, 800, "E", "large", 50.0, -1.0),
        # Missing beta: kept here, dropped in preprocessed
        _row(10, 900, "F", "large", 50.0, 10.0, beta_60m=np.nan),
    ]
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def built(jkp):
    return build_firm_quarterly(jkp)


def test_keeps_every_firm(built):
    fq, _ = built
    assert set(fq["permco"]) == {7, 540, 543, 700, 800, 900}
    assert not fq.duplicated(["quarter", "permco"]).any()
    size = fq.set_index("permco")["size_grp"]
    assert size[700] == "micro"  # largest group among its PERMNOs
    assert size[543] == "small"


def test_no_filter_inputs_are_altered(built):
    fq, _ = built
    fq = fq.set_index("permco")
    assert fq.loc[800, "be"] == -1.0
    assert np.isnan(fq.loc[800, "log_be"]) and np.isnan(fq.loc[800, "log_be_me"])
    assert np.isnan(fq.loc[900, "beta_60m"])


def test_aggregation(built):
    fq, _ = built
    fq = fq.set_index("permco")
    assert fq.loc[540, "me"] == 400.0
    assert fq.loc[540, "be"] == 200.0  # same gvkey: counted once
    assert fq.loc[543, "be"] == 25.0  # two gvkeys: 10 + 15
    assert fq.loc[543, "me"] == 60.0
    assert fq.loc[540, "beta_60m"] == pytest.approx((300 * 1 + 100 * 3) / 400)
    assert fq.loc[540, "size_grp"] == "mega"
    # Not winsorized: log_be_me is exactly log(be / me) for every firm with be > 0
    pos = fq[fq["be"] > 0]
    assert np.allclose(pos["log_be_me"], np.log(pos["be"] / pos["me"]))
    assert np.allclose(fq["log_me"], np.log(fq["me"]))


def test_filter_log(built):
    _, log = built
    assert list(log.columns) == ["quarter", "step", "n_obs", "n_investors", "n_firms"]
    assert list(log["step"]) == ["5a_aggregate_permco"]
    assert log["n_firms"].iloc[0] == 6


def test_jkp_full(jkp, built):
    fq, _ = built
    df = jkp[["permco", "eom", "me", "at_gr1"]].assign(market_equity=jkp["me"])
    full = build_jkp_full(df, fq, ["at_gr1", "market_equity"])
    assert list(full.columns) == ["quarter", "permco", "at_gr1", "market_equity"]
    assert set(zip(full["quarter"], full["permco"])) == set(
        zip(fq["quarter"], fq["permco"])
    )
    assert full.set_index("permco").loc[540, "market_equity"] == 400.0


# Checks on saved outputs --------------------------------------------------

DATA_DIR = Path(config("DATA_DIR"))
FQ_PATH = DATA_DIR / "clean" / "jkp" / "firm_quarterly_jkp.parquet"
FULL_PATH = DATA_DIR / "clean" / "jkp" / "firm_quarterly_jkp_full.parquet"


@pytest.mark.skipif(not FQ_PATH.exists(), reason="No saved firm_quarterly_jkp yet")
def test_saved_firm_quarterly():
    fq = pd.read_parquet(FQ_PATH)
    assert not fq.duplicated(["quarter", "permco"]).any()
    assert (
        fq["size_grp"].dropna().isin(["nano", "micro", "small", "large", "mega"]).all()
    )
    # Unfiltered: micro/nano firms and missing characteristics are still present
    assert fq["size_grp"].isin(["nano", "micro"]).any()
    assert fq["beta_60m"].isna().any()
    assert fq.loc[~(fq["be"] > 0), "log_be"].isna().all()
    assert pd.api.types.is_datetime64_any_dtype(fq["quarter"])
    assert fq["quarter"].dt.is_quarter_end.all()


@pytest.mark.skipif(
    not (FQ_PATH.exists() and FULL_PATH.exists()), reason="No saved JKP tables yet"
)
def test_saved_jkp_full_matches_universe():
    fq = pd.read_parquet(FQ_PATH)
    full = pd.read_parquet(FULL_PATH)
    assert not full.duplicated(["quarter", "permco"]).any()
    keys_fq = set(zip(fq["quarter"], fq["permco"]))
    keys_full = set(zip(full["quarter"], full["permco"]))
    assert keys_fq == keys_full
