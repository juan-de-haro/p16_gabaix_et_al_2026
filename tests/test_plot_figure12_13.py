"""Tests for plot_figure12.py and plot_figure13.py, on a synthetic results table.

uv run pytest tests/test_plot_figure12_13.py
"""

import pandas as pd
import pytest

from benchmarks import plot_figure12, plot_figure13
from benchmarks.managed_portfolio import MODELS, output_path

OUTSIDE = ("rs_l", "word2vec")


def _write_results(out_dir, estimated=()):
    # The benchmark writes no rows for an outside model it could not estimate.
    rows = []
    for model, dims in MODELS.items():
        if model in OUTSIDE and model not in estimated:
            continue
        for k in dims:
            rows.append(
                {
                    "model": model,
                    "label": model,
                    "n_dimensions": k,
                    "status": "estimated",
                    "mp": 0.1 + 0.001 * k,
                    "mp_se": 0.005,
                    "alpha": 1.0,
                    "n_cases": 1067,
                }
            )
    rows.append(
        {"model": "popularity", "n_dimensions": 0, "status": "diagnostic", "mp": 0.2}
    )
    path = output_path("results", "2022Q4", out_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(path, index=False)


def test_figure12_has_one_bar_per_paper_slot(tmp_path):
    _write_results(tmp_path, estimated=OUTSIDE)
    table = plot_figure12.figure_table(plot_figure12.load_results("2022Q4", tmp_path))
    # Placebo, Beta and Chars: one bar each; the five RS models and Word2Vec:
    # base and large.
    assert len(table) == 3 + 2 * 6
    assert plot_figure12.missing_note(table) == ""
    single = table[table["model"].isin(plot_figure12.SINGLE)]
    assert single["size"].eq("single").all()
    assert table.loc[table["model"].eq("placebo"), "n_dimensions"].item() == 6
    assert table.loc[table["model"].eq("chars"), "paper_approx"].item() == 0.181
    # Every bar has a paper value, RS-L and Word2Vec included.
    assert table["paper_approx"].notna().all()
    assert "popularity" not in set(table["model"])


@pytest.mark.parametrize(
    "estimated, message, note",
    [
        ((), "RS-L, Word2Vec: left out", " RS-L and Word2Vec are not estimated."),
        (("rs_l",), "Word2Vec: left out", " Word2Vec is not estimated."),
        (("word2vec",), "RS-L: left out", " RS-L is not estimated."),
    ],
)
def test_figure12_leaves_out_missing_models_with_a_warning(
    tmp_path, estimated, message, note
):
    _write_results(tmp_path, estimated)
    results = plot_figure12.load_results("2022Q4", tmp_path)
    with pytest.warns(UserWarning, match=message):
        table = plot_figure12.figure_table(results)
    assert set(table["model"]) & set(OUTSIDE) == set(estimated)
    assert len(table) == 3 + 2 * (4 + len(estimated))
    assert plot_figure12.missing_note(table) == note


@pytest.mark.parametrize("estimated", [(), OUTSIDE])
def test_figure12_writes_outputs(tmp_path, estimated):
    _write_results(tmp_path / "bench", estimated)
    if estimated:
        plot_figure12.run("2022Q4", tmp_path / "bench", tmp_path / "fig")
    else:
        with pytest.warns(UserWarning, match="left out"):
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
