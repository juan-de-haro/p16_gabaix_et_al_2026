"""Tests for sample_comparison.py on small hand-made filter logs (no WRDS needed)."""

import re

import numpy as np
import pandas as pd
import pytest

from data_comparison import sample_comparison as sc

END = pd.Timestamp("2022-12-31")


def _log(steps):
    """A filter log; steps maps step name to (n_obs, n_investors, n_firms)."""
    return pd.DataFrame(
        [
            {"quarter": END, "step": s, "n_obs": o, "n_investors": i, "n_firms": f}
            for s, (o, i, f) in steps.items()
        ]
    )


PRE = {
    "1a_firms_all": (500, np.nan, 500),
    "1b_firms_drop_micro_nano": (300, np.nan, 300),
    "1c_firms_drop_nonpositive_or_missing_be": (280, np.nan, 280),
    "1d_firms_drop_missing_chars": (250, np.nan, 250),
    "2a_holdings_clean": (900, 90, 400),
    "2b_holdings_in_firm_universe": (800, 85, 240),
    "2c_holdings_drop_concentrated": (790, 80, 240),
    "2d_holdings_min_degree": (700, 60, 230),
}


def _logs():
    s12_clean = {
        "latest_report_first_vintage": (2000, 120, 450),
        "report_within_five_days": (1800, 110, 440),
        "unique_cusip_at_report_date": (1500, 105, 430),
        "us_common_stock_at_report": (1200, 100, 420),
        "quarter_common_stocks_and_split_factors": (1100, 98, 410),
        "aggregate_share_classes_to_firm": (1000, 98, 400),
    }
    s34_clean = {
        "1_download": (3000, 70, np.nan),
        "2_match_cusip": (2800, 69, 460),
        "3_common_stock": (2000, 68, 440),
        "4_price": (1950, 68, 435),
        "5_aggregate_permco": (1900, 68, 430),
    }
    return {
        "s12": {"clean": _log(s12_clean), "preprocessed": _log(PRE)},
        "s34": {"clean": _log(s34_clean), "preprocessed": _log(PRE)},
    }


def test_every_rule_has_a_valid_status_and_cites_the_paper():
    rules = sc.rules_table()
    for col in ("s12_status", "s34_status"):
        assert rules[col].dropna().isin(sc.STATUSES).all()
    for r in rules.itertuples():
        assert r.rule and r.s12 and r.s34
        if r.section != "Thomson Reuters data issues" and r.paper != "Not disclosed":
            assert re.search(r"\((Sec\.|App\.|fn\.)", r.paper), r.rule


def test_counts_table_reads_each_step_from_its_log():
    counts = sc.counts_table(_logs()).set_index("step")
    window = counts.loc["Report dated within five days of the quarter end"]
    assert window[["s12_holdings", "s12_investors", "s12_firms"]].tolist() == [
        1800,
        110,
        440,
    ]
    assert window[["s34_holdings", "s34_investors", "s34_firms"]].isna().all()
    final = counts.loc["At least 20 firms per investor and 20 investors per firm"]
    assert final["s12_holdings"] == 700 and final["s34_firms"] == 230


def test_firm_universe_rows_show_only_firms():
    counts = sc.counts_table(_logs())
    firms = counts[counts["section"] == "JKP firm universe"]
    assert firms["s12_firms"].tolist() == [500, 300, 280, 250]
    assert firms[["s12_holdings", "s12_investors", "s34_holdings"]].isna().all().all()


def test_a_missing_step_stops_the_table():
    logs = _logs()
    logs["s34"]["clean"] = logs["s34"]["clean"].query("step != '4_price'")
    with pytest.raises(KeyError, match="4_price"):
        sc.counts_table(logs)


def test_main_writes_the_six_outputs(tmp_path):
    logs = _logs()
    for source, layers in sc.log_files("2022Q4", tmp_path).items():
        for layer, path in layers.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            logs[source][layer].to_parquet(path, index=False)
    out = tmp_path / "out"
    sc.main("2022Q4", data_dir=tmp_path, out_dir=out)
    assert sorted(f.name for f in out.iterdir()) == sorted(sc.OUTPUT_FILES)

    rules_md = (out / "sample_rules.md").read_text(encoding="utf-8")
    assert "| **Sample filters** | | | |" in rules_md
    assert "*Not possible.* Thomson Reuters has no rollup entities" in rules_md
    counts_md = (out / "sample_counts.md").read_text(encoding="utf-8")
    assert "| Report dated within five days of the quarter end | 1,800 |" in counts_md

    for name in [f for f in sc.OUTPUT_FILES if f.endswith(".tex")]:
        latex = (out / name).read_text(encoding="utf-8")
        # Every percent sign, dollar sign and underscore is escaped.
        assert not re.search(r"(?<!\\)[%$_]", latex), name


def test_the_two_latex_rule_tables_cover_every_section_once():
    parts = [s for sections in sc.RULE_TABLES.values() for s in sections]
    assert sorted(parts) == sorted(sc.rules_table()["section"].unique())
