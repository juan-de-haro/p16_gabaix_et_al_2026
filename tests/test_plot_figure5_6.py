import warnings

import pandas as pd
import pytest

from benchmarks import plot_figure5, plot_figure6
from benchmarks.relative_valuation import run_relative_valuation as rv


def summary():
    """A summary table as run_relative_valuation.summarize writes it."""
    rows = [("placebo", "embeddings", k, 0.0) for k in (4, 10, 128)]
    rows += [("beta", "embeddings", 1, 0.01), ("chars", "embeddings", 4, 0.12)]
    for i, model in enumerate(rv.RS_VARIANTS):
        for k in (4, 10, 128):
            rows.append((model, "embeddings", k, 0.2 + 0.01 * i + k / 1000))
            rows.append((model, "plus_chars", k, 0.3 + 0.01 * i + k / 1000))
    table = pd.DataFrame(rows, columns=["model", "spec", "n_dimensions", "rv"])
    table["label"] = table.model.map(rv.LABELS)
    table["rv_se_quarters"] = 0.01
    table["n_quarters"] = 4
    table["first_quarter"] = "2022Q1"
    table["last_quarter"] = "2022Q4"
    table["window"] = "paper"
    return table


def test_figure5_bars():
    with pytest.warns(UserWarning, match="RS-L, W2V"):
        table = plot_figure5.figure_table(summary())
    singles = table[table.bar.eq("single")]
    assert singles.model.tolist() == ["placebo", "beta", "chars"]
    assert singles.n_dimensions.tolist() == [4, 1, 4]
    rs = table[~table.bar.eq("single")]
    assert len(rs) == 2 * len(rv.RS_VARIANTS)
    assert set(zip(rs.bar, rs.n_dimensions)) == {("base", 4), ("large", 10)}
    assert plot_figure5.missing_note(table) == " RS-L and W2V are not estimated."
    # Every drawn bar has the paper's value.
    assert table.paper_approx.notna().all()
    assert (
        table.set_index(["model", "bar"]).paper_approx[("rs_l_min", "large")]
        == (plot_figure5.PAPER[("rs_l_min", "large")])
    )


def test_figure6_bars():
    with pytest.warns(UserWarning):
        table = plot_figure6.figure_table(summary())
    assert table.query("model == 'placebo'").n_dimensions.tolist() == [10]
    rs = table[table.model.isin(rv.RS_VARIANTS)]
    assert set(rs.n_dimensions) == {10}
    assert set(rs.bar) == {"embeddings", "plus_chars"}
    assert table.paper_approx.notna().all()


@pytest.mark.parametrize("module", [plot_figure5, plot_figure6])
def test_figures_are_written(tmp_path, module):
    out = tmp_path / "bench"
    path = rv.summary_path("results", out)
    path.parent.mkdir(parents=True)
    summary().to_parquet(path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        module.run(out, tmp_path / "fig")
    for ext in ("png", "pdf", "csv"):
        assert (tmp_path / "fig" / f"{module.OUT_NAME}.{ext}").is_file()


def test_no_paper_window_fails(tmp_path):
    out = tmp_path / "bench"
    path = rv.summary_path("results", out)
    path.parent.mkdir(parents=True)
    summary().assign(window="sample").to_parquet(path)
    with pytest.raises(ValueError, match="no 'paper' window"):
        plot_figure5.load_results(out)
