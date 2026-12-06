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


def test_the_caption_follows_the_sample():
    quarters = ["2017Q3", "2017Q4", "2022Q1", "2022Q2"]
    match = {"s12": [99.0, 91.0, 98.0, 98.0], "s34": [98.0, 90.0, 96.0, 97.0]}
    histories = {
        s: pd.DataFrame({"quarter": quarters, "investors": 1, "firms": 1.0, "match": m})
        for s, m in match.items()
    }
    after = p.sample_sentence(histories, sample=("2022Q1", "2022Q2"))
    assert after.startswith("Our benchmarks use 2022, after both changes.")
    assert "98.0% in S12 and 96.5% in S34, against 99.0% and 98.0% in 2017Q3" in after
    mixed = p.sample_sentence(histories, sample=("2017Q3", "2022Q2"))
    assert (
        mixed
        == "Our benchmarks use 2017-2022, which is not entirely after these changes."
    )
