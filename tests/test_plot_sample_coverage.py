"""Check the sample coverage figure against synthetic preprocessing logs."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from plots import plot_sample_coverage as coverage


@pytest.fixture
def logs(tmp_path, monkeypatch):
    periods = {
        "replication": ("2022Q3", "2022Q4"),
        "update": ("2023Q1", "2023Q2"),
    }
    for period, (first, last) in periods.items():
        monkeypatch.setitem(
            coverage.PERIODS, period, {"quarters": (first, last), "cross_section": last}
        )
    for i, quarter in enumerate(("2022Q3", "2022Q4", "2023Q1", "2023Q2")):
        pd.DataFrame(
            {
                "step": ["2b_holdings_in_firm_universe", coverage.FINAL_STEP],
                "n_investors": [120, 60 + i],
                "n_firms": [140, 70 + i],
                "n_obs": [5_000, 2_000 + 50 * i],
            }
        ).to_parquet(tmp_path / f"{quarter}.parquet", index=False)
    return tmp_path


def test_load_uses_post_filter_position_counts(logs):
    table = coverage.load(logs)
    assert table["holdings"].tolist() == [2_000, 2_050, 2_100, 2_150]


def test_load_names_a_missing_quarter(logs):
    (logs / "2023Q1.parquet").unlink()
    with pytest.raises(ValueError, match="update: no filter log for 2023Q1"):
        coverage.load(logs)


def test_plots_three_series_and_the_cross_sections(logs):
    table = coverage.load(logs)
    fig = coverage.plot(table)
    try:
        assert len(fig.axes) == 3
        x = table["quarter"].map(coverage.position)
        cross = table["quarter"].isin(["2022Q4", "2023Q2"])
        for ax, column in zip(fig.axes, ("funds", "firms", "holdings"), strict=True):
            (series,) = [line for line in ax.lines if len(line.get_ydata()) == len(x)]
            np.testing.assert_array_equal(series.get_xdata(), x)
            np.testing.assert_array_equal(series.get_ydata(), table[column])
            points = {
                (line.get_xdata()[0], line.get_ydata()[0])
                for line in ax.lines
                if len(line.get_ydata()) == 1
            }
            assert points == set(zip(x[cross], table.loc[cross, column], strict=True))
    finally:
        plt.close(fig)


def test_caption_uses_post_filter_holdings_for_each_cross_section(logs):
    macros = coverage.macros(coverage.load(logs))
    assert r"\newcommand{\CoverageReplicationCrossHoldings}{2,050}" in macros
    assert r"\newcommand{\CoverageUpdateCrossHoldings}{2,150}" in macros


def test_annual_points_average_four_quarters_and_omit_partial_years():
    table = pd.DataFrame(
        {
            "quarter": ["2022Q1", "2022Q2", "2022Q3", "2022Q4", "2025Q3", "2025Q4"],
            "period": ["replication"] * 4 + ["update"] * 2,
            "funds": [100, 120, 80, 108, 49, 50],
            "firms": [160, 156, 164, 168, 200, 240],
            "holdings": [3_000, 1_000, 1_250, 2_000, 4_000, 6_000],
        }
    )
    expected = [102.0, 162.0, 1_812.5]
    annual = coverage.annual_means(table)
    assert annual.index.tolist() == [2022]
    np.testing.assert_allclose(
        annual.loc[2022, ["funds", "firms", "holdings"]], expected
    )
    fig = coverage.plot(table)
    try:
        for ax, value in zip(fig.axes, expected, strict=True):
            (annual_points,) = ax.collections
            np.testing.assert_allclose(annual_points.get_offsets(), [[2022.5, value]])
    finally:
        plt.close(fig)
