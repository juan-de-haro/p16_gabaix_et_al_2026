"""Tests for coverage_history.py on small hand-made history tables."""

import pandas as pd
import pytest

from data_comparison import coverage_history as p


def _histories():
    """Ten quarters around 2011Q1; S12 loses 20% of its firms in 2011Q1."""
    quarters = [str(q) for q in pd.period_range("2009Q3", "2011Q4", freq="Q")]
    firms_s12 = [4000.0] * 6 + [3200.0] * 4  # the drop is in 2011Q1
    return {
        "s12": pd.DataFrame(
            {"quarter": quarters, "investors": 5000, "firms": firms_s12, "match": 99.0}
        ),
        "s34": pd.DataFrame(
            {"quarter": quarters, "investors": 3000, "firms": 4100.0, "match": 98.0}
        ),
    }


def test_quarter_changes_and_breaks():
    histories = _histories()
    changes = p.quarter_changes(histories["s12"]).set_index("quarter")
    assert changes.loc["2011Q1", "firms"] == pytest.approx(-0.2)
    assert p.breaks("s12", histories["s12"]) == ["2011Q1"]
    assert p.breaks("s34", histories["s34"]) == []
    assert p.unexplained_breaks(histories) == []  # 2011Q1 is a known S12 break


def test_an_unknown_break_is_reported():
    histories = _histories()
    histories["s34"].loc[3, "match"] = 90.0  # 2010Q2 falls by 8 points
    assert ("s34", "2010Q2") in p.unexplained_breaks(histories)


def test_outputs(tmp_path):
    histories = _histories()
    quarters = [str(q) for q in pd.period_range("2017Q1", "2018Q2", freq="Q")]
    extra = pd.DataFrame(
        {"quarter": quarters, "investors": 1, "firms": 1.0, "match": 1.0}
    )
    paths = {}
    for source, history in histories.items():
        table = pd.concat([history, extra], ignore_index=True)
        spec = p.SOURCES[source]
        table = table.rename(
            columns={"investors": spec["investors"], "match": spec["match"]}
        )
        paths[source] = tmp_path / f"{source}.csv"
        table.to_csv(paths[source], index=False)
    p.main(paths, out_dir=tmp_path / "out")
    assert sorted(f.name for f in (tmp_path / "out").iterdir()) == sorted(
        p.OUTPUT_FILES
    )
    markdown = (tmp_path / "out" / "coverage_breaks.md").read_text(encoding="utf-8")
    assert "| S12 | 2011Q1 | Firms | 4,000 | 3,200 |" in markdown
    caption = (tmp_path / "out" / "coverage_caption.tex").read_text(encoding="utf-8")
    assert r"10\%" in caption


def test_the_caption_places_the_update():
    after = p.update_sentence(update=("2023Q1", "2023Q2"))
    assert after == (
        "The update after the paper's sample period (2023, shaded) lies after both "
        "changes and is left out of the comparison."
    )
    mixed = p.update_sentence(update=("2017Q3", "2022Q2"))
    assert mixed == (
        "The update after the paper's sample period (2017-2022, shaded) is not "
        "entirely after these changes."
    )
    assert p.update_sentence(update=()) == ""


def test_the_update_follows_the_paper_window():
    from settings import PAPER_SAMPLE_QUARTERS

    assert all(q > PAPER_SAMPLE_QUARTERS[1] for q in p.UPDATE)
    assert not set(p.UPDATE) & set(p.COMPARED)


def test_the_figure_draws_each_source_once():
    histories = {s: p.load_history(s) for s in p.SOURCES}
    legend = p.figure(histories).axes[0].get_legend()
    labels = [text.get_text() for text in legend.get_texts()]
    assert len(labels) == len(set(labels)) == len(p.SOURCES) + bool(p.UPDATE)
