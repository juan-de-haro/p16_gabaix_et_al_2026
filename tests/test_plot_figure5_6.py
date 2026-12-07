"""Test the bars and files for Figures 5 and 6 using synthetic valuation results."""

import json
import warnings

import pandas as pd
import pytest

from benchmarks.relative_valuation import run_relative_valuation as rv
from plots import plot_figure5, plot_figure6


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
    table["window"] = "replication"
    return table


def left_out(models=("rs_l", "word2vec"), dims=(4, 10)):
    """The left_out of the summary metadata for per-K results not saved."""
    return {
        (m, s, k): "not saved in any quarter"
        for m in models
        for k in dims
        for s in ("embeddings", "plus_chars")
    }


def with_rs_l(table, dims=(4,)):
    """The summary with RS-L scored, in every quarter, at dims only."""
    rows = [
        {**table.iloc[-1].to_dict(), "model": "rs_l", "spec": s, "n_dimensions": k}
        for k in dims
        for s in ("embeddings", "plus_chars")
    ]
    return pd.concat([table, pd.DataFrame(rows)], ignore_index=True)


def test_figure5_bars():
    with pytest.warns(UserWarning, match="RS-L: not saved.*W2V: not saved"):
        table = plot_figure5.figure_table(summary(), left_out())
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


def test_figure5_keeps_the_saved_dimension_of_a_partial_model():
    # Issue #57: RS-L at K = 4 only (K = 10 not scored in every quarter).
    partial = with_rs_l(summary(), dims=(4,))
    reported = left_out() | {
        ("rs_l", s, 10): "scored in 3 of 4 quarters"
        for s in ("embeddings", "plus_chars")
    }
    for key in [k for k in reported if k[0] == "rs_l" and k[2] == 4]:
        del reported[key]
    with pytest.warns(UserWarning, match=r"RS-L \(K = 10\): scored in 3 of 4"):
        table = plot_figure5.figure_table(partial, reported)
    rs_l = table[table.model.eq("rs_l")]
    assert rs_l.bar.tolist() == ["base"]
    assert (
        plot_figure5.missing_note(table) == " RS-L (K = 10) and W2V are not estimated."
    )


def test_figure5_complete_pair_control():
    complete = with_rs_l(summary(), dims=(4, 10))
    with pytest.warns(UserWarning, match="W2V") as record:
        table = plot_figure5.figure_table(complete, left_out(("word2vec",)))
    assert "RS-L" not in str(record[0].message)
    assert table[table.model.eq("rs_l")].bar.tolist() == ["base", "large"]
    assert plot_figure5.missing_note(table) == " W2V is not estimated."


def test_figure5_missing_bar_without_a_report_raises():
    with pytest.raises(ValueError, match="does not report it as left out"):
        plot_figure5.figure_table(summary())


def test_figure5_bars_of_other_periods_raise():
    table = summary()
    table.loc[table.model.eq("rs_binary"), "n_quarters"] = 3
    with pytest.raises(ValueError, match="do not share their sample"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            plot_figure5.figure_table(table, left_out())


def test_figure6_bars():
    with pytest.warns(UserWarning):
        table = plot_figure6.figure_table(summary(), left_out())
    assert table.query("model == 'placebo'").n_dimensions.tolist() == [10]
    rs = table[table.model.isin(rv.RS_VARIANTS)]
    assert set(rs.n_dimensions) == {10}
    assert set(rs.bar) == {"embeddings", "plus_chars"}
    assert table.paper_approx.notna().all()


def test_figure6_leaves_out_a_model_without_its_large_dimension():
    # Figure 6 draws K = 10 only: RS-L at K = 4 only has no bar there.
    partial = with_rs_l(summary(), dims=(4,))
    reported = {
        k: r for k, r in left_out().items() if not (k[0] == "rs_l" and k[2] == 4)
    }
    with pytest.warns(UserWarning, match="RS-L: not saved"):
        table = plot_figure6.figure_table(partial, reported)
    assert "rs_l" not in set(table.model)
    assert (
        plot_figure5.missing_note(
            table, plot_figure6.FIGURE_BARS, parts=plot_figure6.PARTS
        )
        == " RS-L and W2V are not estimated."
    )


def write_summary(out, table):
    """The summary and its metadata, as summarize writes them."""
    path = rv.summary_path("results", out)
    path.parent.mkdir(parents=True)
    table.to_parquet(path)
    entries = [
        {"model": m, "spec": s, "n_dimensions": k, "reason": r}
        for (m, s, k), r in left_out().items()
    ]
    rv.summary_metadata_path(out).write_text(
        json.dumps({"left_out": {"replication": entries, "update": entries}})
    )


@pytest.mark.parametrize("module", [plot_figure5, plot_figure6])
def test_figures_are_written(tmp_path, module):
    out = tmp_path / "bench"
    write_summary(out, summary())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        module.run(out, tmp_path / "fig")
    for ext in ("png", "pdf", "csv"):
        assert (tmp_path / "fig" / f"{module.OUT_NAME}.{ext}").is_file()


def test_no_replication_window_fails(tmp_path):
    out = tmp_path / "bench"
    path = rv.summary_path("results", out)
    path.parent.mkdir(parents=True)
    summary().assign(window="update").to_parquet(path)
    with pytest.raises(ValueError, match="no 'replication' window"):
        plot_figure5.load_results(out)


@pytest.mark.parametrize("module", [plot_figure5, plot_figure6])
def test_the_update_is_drawn_from_its_window(tmp_path, module):
    out = tmp_path / "bench"
    write_summary(out, summary().assign(window="update"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        table = module.run(out, tmp_path / "fig", period="update")
    assert table["window"].eq("update").all()
    for ext in ("png", "pdf", "csv"):
        assert (tmp_path / "fig" / f"{module.OUT_NAME}_update.{ext}").is_file()
