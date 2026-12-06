"""Tests for Figure 7: the text-based run's checks and plot_figure7.py, on
synthetic data. The reduction of the text embeddings is tested in
tests/test_text_embeddings_k.py.

uv run pytest tests/test_plot_figure7.py
"""

import json
import warnings

import pandas as pd
import pytest

from benchmarks.relative_valuation import run_relative_valuation as rv
from plots import plot_figure5, plot_figure7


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


def left_out(models=("rs_l", "word2vec"), dims=(4, 10)):
    """models.left_out of the text run's metadata for per-K models not saved."""
    return {
        (m, s, k): "not saved"
        for m in models
        for k in dims
        for s in ("embeddings", "plus_chars")
    }


def with_model(table, model, dims):
    """The results with a per-K model scored at dims only."""
    rows = [
        {"model": model, "spec": s, "n_dimensions": k, "rv": 0.5, "alpha": 10.0}
        for k in dims
        for s in ("embeddings", "plus_chars")
    ]
    return pd.concat([table, pd.DataFrame(rows).assign(n_test=418)], ignore_index=True)


def test_figure7_has_the_text_models_at_base_and_large():
    with pytest.warns(UserWarning, match="RS-L: not saved, W2V: not saved"):
        table = plot_figure7.figure_table(results(), left_out())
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


def test_figure7_with_rs_l_at_k4_only_draws_its_k4_bar():
    # Issue #57: "Expected one result for rs_l K=10" with RS-L saved at K = 4.
    partial = with_model(results(), "rs_l", (4,))
    reported = left_out(("rs_l",), (10,)) | left_out(("word2vec",))
    with pytest.warns(UserWarning, match=r"RS-L \(K = 10\): not saved"):
        table = plot_figure7.figure_table(partial, reported)
    rs_l = table[table.model.eq("rs_l")]
    assert list(zip(rs_l.bar, rs_l.n_dimensions)) == [("base", 4)]
    note = plot_figure5.missing_note(table, plot_figure7.BAR_SPECS, plot_figure7.LABELS)
    assert note == " RS-L (K = 10) and W2V are not estimated."


def test_figure7_complete_pair_control():
    complete = with_model(with_model(results(), "rs_l", (4, 10)), "word2vec", (4, 10))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        table = plot_figure7.figure_table(complete, {})
    assert len(table) == len(plot_figure7.BAR_SPECS)


def test_figure7_missing_bar_without_a_report_raises():
    partial = with_model(results(), "rs_l", (4,))
    with pytest.raises(ValueError, match="no result for rs_l embeddings K=10"):
        plot_figure7.figure_table(partial, left_out(("word2vec",)))


def test_figure7_bars_on_other_test_firms_raise():
    table = results()
    table.loc[table.model.eq("openai"), "n_test"] = 400
    with pytest.raises(ValueError, match="n_test"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            plot_figure7.figure_table(table, left_out())


def test_figure7_files_are_written(tmp_path):
    out = tmp_path / "bench"
    path = rv.output_path("results", rv.text_stem("2022Q4"), out)
    path.parent.mkdir(parents=True)
    results().to_parquet(path)
    meta = rv.metadata_path(rv.text_stem("2022Q4"), out)
    meta.parent.mkdir(parents=True)
    entries = [
        {"model": m, "spec": s, "n_dimensions": k, "reason": r}
        for (m, s, k), r in left_out().items()
    ]
    meta.write_text(json.dumps({"models": {"left_out": entries}}))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        table = plot_figure7.run("2022Q4", out, tmp_path / "fig")
    for ext in ("png", "pdf", "csv"):
        assert (tmp_path / "fig" / f"{plot_figure7.OUT_NAME}.{ext}").is_file()
    assert (table["quarter"] == "2022Q4").all()


def test_figure7_says_what_to_run_without_results(tmp_path):
    with pytest.raises(FileNotFoundError, match="--text"):
        plot_figure7.load_results("2022Q4", tmp_path)
