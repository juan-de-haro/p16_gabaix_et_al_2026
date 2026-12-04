"""Tests for Figure 7: the reduction of the text-based embeddings, the
text-based run's checks and plot_figure7.py, on synthetic data.

uv run pytest tests/test_plot_figure7.py
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from benchmarks import plot_figure7
from benchmarks.relative_valuation import run_relative_valuation as rv


def _vectors(n=200, m=40, seed=0):
    rng = np.random.default_rng(seed)
    # Columns of decreasing scale, so the principal components are distinct.
    return rng.normal(size=(n, m)) * np.linspace(3, 0.5, m)


def test_truncation_keeps_the_first_dimensions_at_unit_length():
    vectors = _vectors()
    reduced = rv.reduce_text(vectors, "truncate", 4)
    assert reduced.shape == (200, 4)
    np.testing.assert_allclose(np.linalg.norm(reduced, axis=1), 1.0)
    # The same direction as the first four dimensions.
    ratio = vectors[:, :4] / reduced
    np.testing.assert_allclose(ratio, ratio[:, :1] * np.ones((1, 4)))


def test_pca_gives_k_components_ordered_by_variance():
    vectors = _vectors()
    reduced = rv.reduce_text(vectors, "pca", 10)
    assert reduced.shape == (200, 10)
    variance = reduced.var(axis=0)
    assert (np.diff(variance) <= 1e-12).all()
    # Uncorrelated, centered components.
    np.testing.assert_allclose(reduced.mean(axis=0), 0.0, atol=1e-10)
    cov = np.cov(reduced, rowvar=False)
    np.testing.assert_allclose(cov - np.diag(np.diag(cov)), 0.0, atol=1e-8)
    # Nested: the first 4 components at K = 10 are the components at K = 4.
    np.testing.assert_allclose(
        np.abs(rv.reduce_text(vectors, "pca", 4)), np.abs(reduced[:, :4])
    )


def test_umap_gives_k_finite_dimensions_and_is_reproducible():
    vectors = _vectors(n=120, m=20)
    reduced = rv.reduce_text(vectors, "umap", 4)
    assert reduced.shape == (120, 4)
    assert np.isfinite(reduced).all()
    np.testing.assert_allclose(rv.reduce_text(vectors, "umap", 4), reduced)


def test_unknown_reduction_fails():
    with pytest.raises(ValueError, match="Unknown reduction"):
        rv.reduce_text(_vectors(), "tsne", 4)


def test_text_models_are_asset_tables_by_k():
    permcos = np.arange(1, 201)
    vectors = {"cohere": _vectors(seed=1), "openai": _vectors(seed=2)}
    models = rv.text_models("2022Q4", permcos, vectors)
    assert set(models) == set(rv.TEXT_DIMENSIONS)
    for k, tables in models.items():
        assert set(tables) == set(rv.TEXT_REDUCTIONS)
        for table in tables.values():
            assert list(table.columns) == ["quarter", "permco"] + [
                f"emb_{i}" for i in range(k)
            ]
            assert table["permco"].tolist() == permcos.tolist()
            assert (table["quarter"] == pd.Timestamp("2022-12-31")).all()


def test_the_text_quarter_must_be_in_the_sample():
    rv.check_text_quarter("2022Q4", ["2022Q3", "2022Q4"])
    with pytest.raises(ValueError, match="PAPER_CROSS_SECTION_QUARTER"):
        rv.check_text_quarter("2022Q4", ["2021Q4"])


def results():
    """The results table of a text-based run, as run_text writes it."""
    rows = [("placebo", "embeddings", k, 0.0) for k in (4, 10)]
    rows += [("beta", "embeddings", 1, 0.02), ("chars", "embeddings", 4, 0.12)]
    models = (*rv.RS_VARIANTS, *rv.TEXT_REDUCTIONS)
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
