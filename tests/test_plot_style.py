"""Tests for src/plot_style.py, the style shared by every figure.

uv run pytest tests/test_plot_style.py
"""

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import plot_style as style


def test_bar_roles_have_the_papers_three_colours():
    assert style.BAR_COLORS["base"] == style.BAR_COLORS["embeddings"]
    assert style.BAR_COLORS["large"] == style.BAR_COLORS["plus_chars"]
    assert len({style.BAR_COLORS[k] for k in ("single", "base", "large")}) == 3


def test_line_figures_take_the_papers_colours():
    colors = style.LINE_COLORS
    # As in the paper: RS-L-Min is green in Figure 3, blue in 11 and 13.
    assert colors["figure03"]["rs_l_min"] == style.TAB_GREEN
    assert colors["figure11"]["rs_l_min"] == style.TAB_BLUE
    assert colors["figure13"]["rs_l_min"] == style.TAB_BLUE
    assert colors["figure04"]["cohere"] == style.TAB_BLUE
    assert colors["figure04"]["openai"] == style.TAB_ORANGE
    # Within a figure, no two lines share a colour.
    for figure in colors.values():
        assert len(set(figure.values())) == len(figure)


def test_new_figure_applies_the_shared_rcparams():
    matplotlib.rcParams.update({"font.size": 20, "axes.grid": False})
    fig, ax = style.new_figure("lines")
    for key, value in style.RC_PARAMS.items():
        assert matplotlib.rcParams[key] == value, key
    assert fig.dpi == style.DPI
    assert tuple(fig.get_size_inches()) == style.FIGSIZE["lines"]
    plt.close(fig)


def test_missing_note():
    assert style.missing_note([]) == ""
    assert style.missing_note(["RS-L"]) == " RS-L is not estimated."
    assert style.missing_note(["A", "B", "C"]) == " A, B and C are not estimated."


def test_bar_limits_fit_bars_whiskers_and_paper_values():
    table = pd.DataFrame(
        {
            "v": [-0.01, 0.30],
            "se": [0.01, 0.05],
            "paper_approx": [np.nan, 0.50],
        }
    )
    low, high = style.bar_limits(table, "v", "se")
    assert low < -0.01 - 1.96 * 0.01
    assert high > 0.50
    assert style.bar_limits(table, "v", floor=(0.0, 1.0)) == (
        style.bar_limits(table, "v")[0],
        1.0,
    )


def test_spread_keeps_the_order_and_the_gap():
    placed = style.spread([10.0, 11.0, 30.0], min_gap=5)
    assert placed[0] < placed[1] < placed[2]
    assert np.diff(np.sort(placed)).min() >= 5 - 1e-9


def test_bars_and_titles_draw(tmp_path):
    table = pd.DataFrame(
        {
            "model": ["beta", "rs", "rs"],
            "bar": ["single", "base", "large"],
            "v": [0.1, 0.2, 0.3],
            "se": [0.01, np.nan, 0.02],
            "paper_approx": [0.12, np.nan, 0.28],
        }
    )
    fig, ax = style.new_figure("bars")
    centers = style.draw_bars(
        ax, table, "v", "bar", {"beta": "Beta", "rs": "RS"}, se="se"
    )
    style.bar_legend(ax, ("base", "large"), ("Base", "Large"), "2022Q4")
    style.titles(fig, ax, "Title", "Subtitle")
    assert list(centers) == [0, 1]
    assert [t.get_text() for t in ax.get_xticklabels()] == ["Beta", "RS"]
    style.save_figure(fig, table, tmp_path, "x")
    for ext in ("png", "pdf", "csv"):
        assert (tmp_path / f"x.{ext}").is_file()
