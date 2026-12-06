"""Tests for Figure 7: the text-based run's checks and plot_figure7.py, on
synthetic data. The reduction of the text embeddings is tested in
tests/test_text_embeddings_k.py.

uv run pytest tests/test_plot_figure7.py
"""

import warnings

import pandas as pd
import pytest

from benchmarks.relative_valuation import run_relative_valuation as rv
from plots import plot_figure7


def test_the_text_quarter_must_be_in_the_sample():
    rv.check_text_quarter("2022Q4", ["2022Q3", "2022Q4"])
    with pytest.raises(ValueError, match="PAPER_CROSS_SECTION_QUARTER"):
        rv.check_text_quarter("2022Q4", ["2021Q4"])


def results():
    """The results table of a text-based run, as run_text writes it."""
    rows = [("placebo", "embeddings", k, 0.0) for k in (4, 10)]
    rows += [("beta", "embeddings", 1, 0.02), ("chars", "embeddings", 4, 0.12)]
    models = (*rv.RS_VARIANTS, *rv.TEXT_MODELS)
    for i, model in enumerate(models):
        for k in (4, 10):
            rows.append((model, "embeddings", k, 0.1 + 0.01 * i + k / 100))
            rows.append((model, "plus_chars", k, 0.2 + 0.01 * i + k / 100))
    table = pd.DataFrame(rows, columns=["model", "spec", "n_dimensions", "rv"])
    table["alpha"] = 10.0
    table["n_test"] = 418
    return table


def test_figure7_has_the_text_models_at_base_and_large():
    with pytest.warns(UserWarning, match="RS-L, W2V"):
        table = plot_figure7.figure_table(results())
    singles = table[table.bar.eq("single")]
    assert singles.model.tolist() == ["placebo", "beta", "chars"]
    assert singles.n_dimensions.tolist() == [4, 1, 4]
    text = table[table.model.isin(["cohere", "openai"])]
    assert set(zip(text.model, text.bar, text.n_dimensions)) == {
        ("cohere", "base", 4),
        ("cohere", "large", 10),
        ("openai", "base", 4),
        ("openai", "large", 10),
    }
    # The text models come last, in the paper's order; the diagnostic is out.
    assert list(dict.fromkeys(table.model))[-2:] == ["cohere", "openai"]
    assert not {"cohere_pca", "openai_pca"} & set(table.model)
    # Every drawn bar has the paper's value; one quarter, no whiskers.
    assert table.paper_approx.notna().all()
    assert table.rv_se_quarters.isna().all()
    assert (table.first_quarter == "2022Q4").all()


def test_figure7_files_are_written(tmp_path):
    out = tmp_path / "bench"
    path = rv.output_path("results", rv.text_stem("2022Q4"), out)
    path.parent.mkdir(parents=True)
    results().to_parquet(path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        table = plot_figure7.run("2022Q4", out, tmp_path / "fig")
    for ext in ("png", "pdf", "csv"):
        assert (tmp_path / "fig" / f"{plot_figure7.OUT_NAME}.{ext}").is_file()
    assert (table["quarter"] == "2022Q4").all()


def test_figure7_says_what_to_run_without_results(tmp_path):
    with pytest.raises(FileNotFoundError, match="--text"):
        plot_figure7.load_results("2022Q4", tmp_path)
