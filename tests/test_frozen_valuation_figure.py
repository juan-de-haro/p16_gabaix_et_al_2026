"""Check the report figure against the public PR #77 quarterly aggregates."""

import base64
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from plots.frozen_valuation_update import (
    SERIES,
    build,
    load_quarters,
    make_figure,
    report_macros,
)

CSV = (
    Path(__file__).resolve().parents[1]
    / "design/frozen_valuation_update/quarterly_results.csv"
)


def test_real_points_and_report_statistics():
    frame = load_quarters(CSV)
    fig = make_figure(frame)
    upper, lower = fig.axes
    np.testing.assert_allclose(
        upper.lines[-1].get_ydata(), frame["matched_firms"] / frame["eligible_firms"]
    )
    for column, (label, *_rest) in SERIES.items():
        (line,) = [line for line in lower.lines if line.get_label() == label]
        np.testing.assert_allclose(line.get_ydata(), frame[column])
        np.testing.assert_equal(line.get_xdata(), np.arange(len(frame)))
    values = report_macros(frame)
    assert values == {
        "QuarterCount": "12",
        "FirstQuarter": "2023Q1",
        "LastQuarter": "2025Q4",
        "FirstEligible": "2,000",
        "LastEligible": "1,882",
        "FirstMatched": "1,957",
        "LastMatched": "1,515",
        "FirstCoverage": r"97.85\%",
        "LastCoverage": r"80.50\%",
        "FirstScore": r"22.52\%",
        "LowScore": r"12.22\%",
        "LowQuarter": "2024Q4",
        "LastScore": r"19.96\%",
        "CombinedWins": "12",
        "EmbeddingWins": "6",
    }


def test_builds_web_report_and_macros(tmp_path):
    build(CSV, tmp_path)
    png = (tmp_path / "frozen_valuation_update.png").read_bytes()
    assert png.startswith(b"\x89PNG")
    assert (tmp_path / "frozen_valuation_update.pdf").read_bytes().startswith(b"%PDF-")
    html = (tmp_path / "frozen_valuation_update.html").read_text(encoding="utf-8")
    (payload,) = re.findall(r'src="data:image/png;base64,([^"]+)"', html)
    assert base64.b64decode(payload, validate=True) == png
    assert 'alt="Matched coverage was 97.85% in 2023Q1 and 80.50%' in html
    assert "<script" not in html.lower() and "https://" not in html
    frame = load_quarters(CSV)
    for row in frame.itertuples(index=False):
        cells = (
            f"{row.matched_firms:,} / {row.eligible_firms:,}",
            f"{row.coverage:.2%}",
            *(f"{getattr(row, column):.2%}" for column in SERIES),
        )
        table_row = f'<tr><th scope="row">{row.quarter}</th>'
        assert table_row + "".join(f"<td>{c}</td>" for c in cells) + "</tr>" in html
    tex = (tmp_path / "frozen_valuation_macros.tex").read_text(encoding="utf-8")
    for key, value in report_macros(frame).items():
        assert rf"\newcommand{{\FrozenRV{key}}}{{{value}}}" in tex


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        ("quarter", "2023Q2", "one row per quarter"),
        ("coverage", 0.81, "Coverage must equal"),
        ("n_train", 1563, "Inconsistent"),
        ("eligible_firms", 2100, "Inconsistent"),
        ("matched_firms", 1.25, "nonnegative integers"),
        ("n_test", 0, "nonempty"),
        ("rs_binary", float("nan"), "non-finite"),
        ("characteristics", float("inf"), "non-finite"),
    ],
)
def test_invalid_aggregates_fail_before_writing_outputs(
    tmp_path, column, value, message
):
    frame = pd.read_csv(CSV)
    if column == "matched_firms":
        frame[column] = frame[column].astype(float)
    frame.loc[0, column] = value
    path = tmp_path / "data.csv"
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError, match=message):
        build(path, tmp_path / "figures")
    assert not (tmp_path / "figures").exists()


def test_missing_input_column_fails(tmp_path):
    path = tmp_path / "incomplete.csv"
    pd.read_csv(CSV).drop(columns=["rs_binary"]).to_csv(path, index=False)
    with pytest.raises(ValueError, match="rs_binary"):
        load_quarters(path)


def test_negative_heldout_scores_are_retained(tmp_path):
    frame = pd.read_csv(CSV)
    frame.loc[0, "rs_binary"] = -0.25
    path = tmp_path / "negative.csv"
    frame.to_csv(path, index=False)
    parsed = load_quarters(path)
    assert report_macros(parsed)["LowScore"] == r"-25.00\%"
    assert make_figure(parsed).axes[1].get_ylim()[0] <= -0.25
