"""Tests for plot_figure12.py and plot_figure13.py, on a synthetic results table.

uv run pytest tests/test_plot_figure12_13.py
"""

import numpy as np
import pandas as pd
import pytest

from benchmarks import plot_figure12, plot_figure13
from benchmarks.managed_portfolio import MODELS, output_path


def _write_results(out_dir, rs_l_estimated=False):
    rows = []
    for model, dims in MODELS.items():
        for k in dims:
            estimated = model != "rs_l" or rs_l_estimated
            rows.append(
                {
                    "model": model,
                    "label": model,
                    "n_dimensions": k,
                    "status": "estimated" if estimated else "not_estimated",
                    "mp": 0.1 + 0.001 * k if estimated else np.nan,
                    "mp_se": 0.005 if estimated else np.nan,
                    "alpha": 1.0 if estimated else np.nan,
                    "n_cases": 1067 if estimated else np.nan,
                }
            )
    rows.append(
        {"model": "popularity", "n_dimensions": 0, "status": "diagnostic", "mp": 0.2}
    )
    path = output_path("results", "2022Q4", out_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(path, index=False)


def test_figure12_has_one_bar_per_paper_slot(tmp_path):
    _write_results(tmp_path)
    table = plot_figure12.figure_table(plot_figure12.load_results("2022Q4", tmp_path))
    # Placebo, Beta and Chars: one bar each; the five RS models: base and large.
    assert len(table) == 3 + 2 * 5
    single = table[table["model"].isin(plot_figure12.SINGLE)]
    assert single["size"].eq("single").all()
    assert table.loc[table["model"].eq("placebo"), "n_dimensions"].item() == 6
    assert table.loc[table["model"].eq("rs_l"), "mp"].isna().all()
    assert table.loc[table["model"].eq("chars"), "paper_approx"].item() == 0.181
    assert "popularity" not in set(table["model"])


@pytest.mark.parametrize("rs_l_estimated", [False, True])
def test_figure12_writes_outputs(tmp_path, rs_l_estimated):
    _write_results(tmp_path / "bench", rs_l_estimated)
    plot_figure12.run("2022Q4", tmp_path / "bench", tmp_path / "fig")
    for ext in ("png", "pdf", "csv"):
        assert (tmp_path / "fig" / f"{plot_figure12.OUT_NAME}.{ext}").exists()


def test_figure13_plots_the_high_dimensions(tmp_path):
    _write_results(tmp_path / "bench")
    table = plot_figure13.run("2022Q4", tmp_path / "bench", tmp_path / "fig")
    assert table["n_dimensions"].tolist() == [4, 8, 16, 32, 64, 128]
    assert table["paper_approx"].notna().all()
    for ext in ("png", "pdf", "csv"):
        assert (tmp_path / "fig" / f"{plot_figure13.OUT_NAME}.{ext}").exists()


def test_missing_results_raise_a_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="managed_portfolio.py"):
        plot_figure12.load_results("2022Q4", tmp_path)
