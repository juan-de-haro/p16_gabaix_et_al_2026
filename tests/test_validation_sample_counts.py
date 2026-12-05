"""Validation of the filter counts of S12 and S34 on the real data.

The tests skip when the filter logs are missing, e.g. in CI, which has no WRDS
access.
"""

import pytest

from data_comparison import sample_comparison as sc

FILES = [path for layers in sc.log_files().values() for path in layers.values()]
pytestmark = pytest.mark.skipif(
    not all(path.exists() for path in FILES),
    reason="requires the S12 and S34 filter logs built from WRDS data",
)


@pytest.fixture(scope="module")
def counts():
    return sc.counts_table(sc.load_logs())


@pytest.mark.parametrize("source", sc.SOURCES)
def test_counts_never_increase_within_a_section(counts, source):
    for section, rows in counts.groupby("section", sort=False):
        for count in sc.COUNTS:
            values = rows[f"{source}_{count}"].dropna()
            assert values.is_monotonic_decreasing, (section, count)


@pytest.mark.parametrize("source", sc.SOURCES)
def test_clean_layer_and_preprocessing_agree(source):
    # The last cleaning step and the first preprocessing step are the same table.
    logs = sc.load_logs()[source]
    last_clean = {"s12": "aggregate_share_classes_to_firm", "s34": "5_aggregate_permco"}
    clean = sc.step_counts(logs["clean"], last_clean[source])
    preprocessed = sc.step_counts(logs["preprocessed"], "2a_holdings_clean")
    assert clean == preprocessed
