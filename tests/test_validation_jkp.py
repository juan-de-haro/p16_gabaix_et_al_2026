"""Data validation for the JKP firm filter log.

clean_jkp.py only aggregates JKP to PERMCO, so the log has one step per
quarter. The universe filters (micro/nano, book equity, missing
characteristics) and their plausibility checks belong to the preprocessed
layer.
"""

from pathlib import Path

import pandas as pd
import pytest

from settings import config

LOG_PATH = Path(config("DATA_DIR")) / "clean" / "jkp" / "filter_log_jkp.parquet"

pytestmark = pytest.mark.skipif(
    not LOG_PATH.exists(), reason="requires the JKP filter log built from WRDS data"
)


@pytest.fixture(scope="module")
def filter_log():
    return pd.read_parquet(LOG_PATH)


def test_only_aggregation_step(filter_log):
    assert set(filter_log["step"]) == {"5a_aggregate_permco"}
    assert not filter_log["quarter"].duplicated().any()


def test_one_row_per_firm(filter_log):
    assert (filter_log["n_obs"] == filter_log["n_firms"]).all()
