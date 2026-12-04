"""Tests for report_s34_coverage.py on small hand-made data (no WRDS needed).

The filters themselves are tested in test_preprocess.py; here we check that the
report runs them on S34 and lays out the results.
"""

import numpy as np
import pandas as pd
import pytest

from holdings_pipeline.preprocess import FIRM_CHARS
from holdings_pipeline.report_s34_coverage import (
    LABELS,
    annual_coverage,
    build_counts,
    coverage_figure,
    figure_note,
    filter_table,
    gap_summary,
    to_latex,
    to_markdown,
)

Q, END = "2022Q4", pd.Timestamp("2022-12-31")


def _firms():
    """25 JKP firms: 20 eligible, 2 micro caps, 1 negative book equity, 2 missing."""
    rows = []
    for p in range(1, 26):
        row = {"quarter": END, "permco": p, "size_grp": "large"}
        row.update({c: 1.0 for c in FIRM_CHARS})
        if p in (21, 22):
            row["size_grp"] = "micro"
        if p == 23:
            row["be"] = -1.0
        if p in (24, 25):
            row["gp_at"] = np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def _s34_holdings():
    """20 core investors hold the 20 eligible firms; three extra cases."""
    rows = [(f"s34_{i}", p, 10.0) for i in range(20) for p in range(1, 21)]
    rows.append(("s34_0", 21, 10.0))  # a micro cap: dropped at 2b
    rows += [("s34_c", 1, 1000.0)] + [("s34_c", p, 1.0) for p in range(2, 21)]  # 2c
    rows += [("s34_s", p, 10.0) for p in range(1, 6)]  # only 5 stocks: dropped at 2d
    h = pd.DataFrame(rows, columns=["investor_id", "permco", "dollar_holding"])
    return h.assign(quarter=END, shares=1.0)


def _write_data(root):
    s34 = root / "clean" / "s34" / Q
    s34.mkdir(parents=True)
    h = _s34_holdings()
    h.to_parquet(s34 / "holdings_s34.parquet", index=False)
    inv = pd.DataFrame({"quarter": END, "investor_id": h["investor_id"].unique()})
    inv.to_parquet(s34 / "investors_s34.parquet", index=False)
    steps = [
        "1_download",
        "2_match_cusip",
        "2b_aliases_quarantined",
        "3_common_stock",
        "4_price",
        "5_aggregate_permco",
    ]
    pd.DataFrame(
        {
            "quarter": END,
            "step": steps,
            "n_obs": [500, 480, 480, 440, 430, 426],
            "n_investors": 22,
            "n_firms": [np.nan, 30, 30, 26, 25, 25],
        }
    ).to_parquet(root / "clean" / "s34" / "filter_log_s34.parquet", index=False)
    jkp = root / "clean" / "jkp"
    jkp.mkdir(parents=True)
    _firms().to_parquet(jkp / "firm_quarterly_jkp.parquet", index=False)


def _step(counts, panel, step):
    row = counts[(counts["panel"] == panel) & (counts["step"] == step)].iloc[0]
    return (
        int(row["n_obs"]) if pd.notna(row["n_obs"]) else None,
        int(row["n_investors"]) if pd.notna(row["n_investors"]) else None,
        int(row["n_firms"]),
    )


def test_s34_goes_through_preprocess(tmp_path):
    _write_data(tmp_path)
    c = build_counts(tmp_path)
    # Panel B: the firm screens of preprocess.py
    assert [_step(c, "B", s)[2] for s in ("1a", "1b", "1c", "1d")] == [25, 23, 22, 20]
    # Panel C: the holdings filters applied to S34
    assert _step(c, "C", "2a") == (426, 22, 21)
    assert _step(c, "C", "2b") == (425, 22, 20)  # micro cap gone
    assert _step(c, "C", "2c") == (405, 21, 20)  # concentrated investor gone
    assert _step(c, "C", "2d") == (400, 20, 20)  # 5-stock investor gone


def test_table_and_outputs(tmp_path):
    _write_data(tmp_path)
    c = build_counts(tmp_path)
    assert set(c["panel"]) == set(LABELS)
    t = filter_table(c, quarter=END)
    assert len(t) == sum(len(s) for s in LABELS.values())
    md = to_markdown(t, c, END)
    assert "final sample in 2022Q4 has 400 positions held by 20 institutions" in md
    assert r"20$\times$20" in to_latex(t, c, END)
    fig = coverage_figure(annual_coverage(c))
    assert len(fig.axes) == 3


def _counts(quarters):
    """Synthetic counts with every step, and an S34 dip inside the coverage gap."""
    rows = []
    order = {k: i for i, k in enumerate((p, s) for p in LABELS for s in LABELS[p])}
    for q in pd.to_datetime(quarters):
        in_gap = pd.Timestamp("2011-03-31") <= q <= pd.Timestamp("2017-09-30")
        for (panel, step), i in order.items():
            n = 1600 - (150 if in_gap and (panel, step) == ("C", "2d") else 0)
            if (panel, step) == ("C", "2d") and not in_gap:
                n = 1590
            rows.append(
                {
                    "quarter": q,
                    "panel": panel,
                    "step": step,
                    "label": LABELS[panel][step],
                    "order": i,
                    "n_obs": np.nan if panel == "B" else 1000 * n,
                    "n_investors": np.nan if panel == "B" else 3000,
                    "n_firms": n,
                }
            )
    return pd.DataFrame(rows)


def test_averages_skip_incomplete_quarters():
    c = _counts(["2022-09-30", "2022-12-31"])
    q3, q4 = pd.Timestamp("2022-09-30"), pd.Timestamp("2022-12-31")
    c = c[~((c["quarter"] == q3) & (c["step"] == "2b") & (c["panel"] == "A"))]
    t = filter_table(c, quarter=q4)
    assert (t["avg_n_firms"] == t["q_n_firms"]).all()
    assert "excluding 1 quarter whose logs lack a step" in to_markdown(t, c, q4)
    with pytest.raises(ValueError, match="does not log every step"):
        filter_table(c, quarter=q3)


def test_gap_summary_and_note():
    quarters = pd.date_range("2010-03-31", "2018-12-31", freq="QE")
    c = _counts(quarters)
    assert gap_summary(c) == (150, 150, 10)
    note = figure_note(c)
    assert (
        "drop 150-150 universe firms per quarter, against a median of 10 in 2005-2010"
        in note
    )
    assert "Sample: 2010Q1–2018Q4" in note


def test_annual_coverage_and_figure():
    quarters = pd.date_range("2021-03-31", "2022-12-31", freq="QE")
    a = annual_coverage(_counts(quarters))
    assert list(a.index) == [2021, 2022]
    assert a.loc[2022, "universe_firms"] == 1600 and a.loc[2022, "n_firms"] == 1590
    labels = [t.get_text() for t in coverage_figure(a).legends[0].get_texts()]
    assert labels == [
        "Thomson coverage gap",
        "Update period",
        "S34 sample",
        "Firm universe",
    ]
