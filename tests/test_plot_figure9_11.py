"""Tests for plot_figure9.py, plot_figure10.py and plot_figure11.py, on a
synthetic summary table.

uv run pytest tests/test_plot_figure9_11.py
"""

import pandas as pd
import pytest

from benchmarks.return_comovement import MODELS, summary_path
from plots import plot_figure9, plot_figure10, plot_figure11

OUTSIDE = ("rs_l", "word2vec")


def _write_summary(out_dir, estimated=(), windows=("replication", "update")):
    # The summary has no rows for a model whose embeddings are not saved.
    rows = []
    for window in windows:
        for model, dims in MODELS.items():
            if model in OUTSIDE and model not in estimated:
                continue
            for k in dims:
                rows.append(
                    {
                        "window": window,
                        "model": model,
                        "spec": "embeddings",
                        "n_dimensions": k,
                        "rc": 0.01 + 0.001 * k,
                        "rc_se": 0.002,
                        "rc_se_months": 0.004,
                        "n_months": 9,
                        "first_quarter": "2022Q2",
                        "last_quarter": "2022Q4",
                    }
                )
            # The benchmark adds the characteristics to the large models only.
            if model in ("placebo", "rs_binary", "rs_ranks", "rs_l_0", "rs_l_min") or (
                model in estimated
            ):
                rows.append(
                    {**rows[-1], "spec": "plus_chars", "n_dimensions": 10, "rc": 0.09}
                )
    path = summary_path("results", out_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(path, index=False)


def test_figure_9_draws_single_base_and_large_bars(tmp_path):
    _write_summary(tmp_path / "out", estimated=OUTSIDE)
    table = plot_figure9.run(tmp_path / "out", tmp_path / "fig")
    for ext in ("png", "pdf", "csv"):
        assert (tmp_path / "fig" / f"{plot_figure9.OUT_NAME}.{ext}").exists()
    sizes = table.groupby("model")["size"].apply(list)
    assert sizes["placebo"] == ["single"] and sizes["beta"] == ["single"]
    assert sizes["rs_l_min"] == ["base", "large"]
    assert len(table) == 3 + 2 * 6
    # The plus_chars rows (Figure 10) are not bars of Figure 9.
    assert table.loc[table["model"].eq("rs_binary"), "rc"].max() < 0.09
    assert table["paper_approx"].notna().all()


def test_models_without_results_are_left_out_and_named(tmp_path):
    _write_summary(tmp_path / "out")
    with pytest.warns(UserWarning, match="RS-L, Word2Vec"):
        table = plot_figure9.run(tmp_path / "out", tmp_path / "fig")
    assert not set(OUTSIDE) & set(table["model"])
    assert plot_figure9.missing_note(table) == " RS-L and Word2Vec are not estimated."
    assert plot_figure9.period_note(table) == "returns 2022Q2-2022Q4 (9 months)"


def test_a_missing_window_raises(tmp_path):
    _write_summary(tmp_path / "out", estimated=OUTSIDE, windows=("update",))
    with pytest.raises(ValueError, match="replication"):
        plot_figure9.run(tmp_path / "out", tmp_path / "fig")
    table = plot_figure9.run(tmp_path / "out", tmp_path / "fig", period="update")
    assert table["window"].eq("update").all()
    # The update is named after its period.
    for ext in ("png", "pdf", "csv"):
        assert (tmp_path / "fig" / f"{plot_figure9.OUT_NAME}_update.{ext}").exists()


def test_missing_summary_says_what_to_run(tmp_path):
    with pytest.raises(FileNotFoundError, match="--summary"):
        plot_figure9.run(tmp_path / "out", tmp_path / "fig")


def test_figure_10_pairs_each_large_model_with_its_plus_chars_model(tmp_path):
    _write_summary(tmp_path / "out", estimated=OUTSIDE)
    table = plot_figure10.run(tmp_path / "out", tmp_path / "fig")
    for ext in ("png", "pdf", "csv"):
        assert (tmp_path / "fig" / f"{plot_figure10.OUT_NAME}.{ext}").exists()
    drawn = table[table["drawn"]]
    bars = drawn.groupby("model")["bar"].apply(list)
    assert bars["beta"] == ["single"] and bars["chars"] == ["single"]
    assert bars["rs_l_min"] == ["embeddings", "plus_chars"]
    # Embeddings only are the large models of Figure 9; Placebo at 10 too.
    assert (drawn.loc[drawn["bar"].eq("embeddings"), "n_dimensions"] == 10).all()
    assert drawn.loc[drawn["model"].eq("placebo"), "n_dimensions"].item() == 10
    # The placebo plus characteristics is kept in the CSV, not drawn.
    check = table[~table["drawn"]]
    assert check[["model", "bar"]].values.tolist() == [["placebo", "plus_chars"]]
    assert drawn["paper_approx"].notna().all()


def test_figure_10_leaves_out_models_without_results(tmp_path):
    _write_summary(tmp_path / "out")
    with pytest.warns(UserWarning, match="Figure 10"):
        table = plot_figure10.run(tmp_path / "out", tmp_path / "fig")
    assert not set(OUTSIDE) & set(table["model"])


def test_figure_11_draws_rs_l_min_at_every_high_dimension(tmp_path):
    _write_summary(tmp_path / "out")
    table = plot_figure11.run(tmp_path / "out", tmp_path / "fig")
    for ext in ("png", "pdf", "csv"):
        assert (tmp_path / "fig" / f"{plot_figure11.OUT_NAME}.{ext}").exists()
    assert table["n_dimensions"].tolist() == [4, 8, 16, 32, 64, 128]
    assert table["rc"].tolist() == pytest.approx(
        [0.01 + 0.001 * k for k in [4, 8, 16, 32, 64, 128]]
    )
    assert table["chars_rc"].eq(0.016).all()
    assert table["paper_rs_l_min_approx"].max() == pytest.approx(0.072)


def test_figure_11_raises_without_the_high_dimensions(tmp_path):
    _write_summary(tmp_path / "out")
    path = summary_path("results", tmp_path / "out")
    frame = pd.read_parquet(path)
    frame[~(frame["model"].eq("rs_l_min") & frame["n_dimensions"].eq(64))].to_parquet(
        path, index=False
    )
    with pytest.raises(ValueError, match="64"):
        plot_figure11.run(tmp_path / "out", tmp_path / "fig")
