"""Validation of the filter counts of S12 and S34 on the real data.

One test per sample quarter and source. The tests skip when the filter logs are
missing.
"""

import pytest

from data_comparison import sample_comparison as sc

CASES = [(q, source) for q in sc.QUARTERS for source in sc.SOURCES]


def _logs(quarter):
    files = sc.log_files(quarter)
    if not all(path.exists() for layers in files.values() for path in layers.values()):
        pytest.skip("requires the S12 and S34 filter logs built from WRDS data")
    return sc.load_logs(quarter)


@pytest.mark.parametrize("quarter, source", CASES)
def test_counts_never_increase_within_a_section(quarter, source):
    counts = sc.counts_table(_logs(quarter))
    for section, rows in counts.groupby("section", sort=False):
        for count in sc.COUNTS:
            values = rows[f"{source}_{count}"].dropna()
            assert values.is_monotonic_decreasing, (quarter, section, count)


@pytest.mark.parametrize("quarter, source", CASES)
def test_clean_layer_and_preprocessing_agree(quarter, source):
    # The last cleaning step and the first preprocessing step are the same table.
    logs = _logs(quarter)[source]
    last_clean = {"s12": "aggregate_share_classes_to_firm", "s34": "5_aggregate_permco"}
    clean = sc.step_counts(logs["clean"], last_clean[source])
    preprocessed = sc.step_counts(logs["preprocessed"], "2a_holdings_clean")
    assert clean == preprocessed, quarter
