"""Extension, part 1: our S12 and S34 samples next to the paper's FactSet sample.

Two tables, for the sample quarters of the comparison:

- Rules: every data source and sample rule the paper discloses (Section 5.1
  and Appendix D), what we do with S12 and with S34, and whether we apply the
  rule as it is, adapt it, or cannot apply it with Thomson Reuters data. Rules
  the paper does not disclose are marked as our choice. The last section lists
  the Thomson Reuters data issues we found. The rules are written here by hand,
  each with the section of the paper it comes from.
- Counts: how many holdings, investors and firms each step leaves in S12 and
  in S34, read from the filter logs that the pipeline writes:
      DATA_DIR/clean/s12/<YYYYQn>/filter_log_s12.parquet     (clean_s12.py)
      DATA_DIR/clean/s34/<YYYYQn>/filter_log_s34.parquet     (clean_s34.py)
      DATA_DIR/preprocessed/filter_log/<YYYYQn>.parquet      (preprocess.py)
      DATA_DIR/preprocessed_s34/filter_log/<YYYYQn>.parquet  (preprocess_s34.py)
  A step that a source does not have is left blank; a step missing from a log
  stops the run, so a renamed step cannot silently empty a row. The counts
  cover every sample quarter; the LaTeX table shows the paper's cross section
  (PAPER_CROSS_SECTION_QUARTER, 2022Q4).

Outputs, in OUTPUT_DIR/data_comparison/:
    sample_rules.parquet, sample_rules.md   all the rules
    sample_rules_data.tex                   data sources, reports and securities
    sample_rules_filters.tex                firm universe, sample filters, data
                                            issues (two LaTeX tables, so each
                                            fits on a page)
    sample_counts.parquet, sample_counts.md  every sample quarter
    sample_counts.tex                        the paper's cross section

Usage (from the project root):

    uv run python src/data_comparison/sample_comparison.py
"""

import sys
from pathlib import Path

# settings.py lives in src/, one level up from this folder
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from holdings_pipeline.preprocess_s34 import QUARTERS
from settings import PAPER_CROSS_SECTION_QUARTER, PAPER_SAMPLE_QUARTERS, config

DATA_DIR = Path(config("DATA_DIR"))
OUT_DIR = Path(config("OUTPUT_DIR")) / "data_comparison"
QUARTER = str(pd.Period(PAPER_CROSS_SECTION_QUARTER, freq="Q"))
# Our sample, START_DATE to END_DATE in settings.py, for the rules that name it.
SAMPLE = QUARTERS[0] if len(QUARTERS) == 1 else f"{QUARTERS[0]}-{QUARTERS[-1]}"
# The compared quarters follow the paper's window when the sample covers it.
PERIOD_STATUS = (
    "Applied" if (QUARTERS[0], QUARTERS[-1]) == PAPER_SAMPLE_QUARTERS else "Adapted"
)
# The rules go into two LaTeX tables, so that each one fits on a page.
RULE_TABLES = {
    "sample_rules_data": ("Data sources", "Reports and securities"),
    "sample_rules_filters": (
        "Firm universe",
        "Sample filters",
        "Thomson Reuters data issues",
    ),
}
OUTPUT_FILES = (
    "sample_rules.parquet",
    "sample_rules.md",
    *(f"{name}.tex" for name in RULE_TABLES),
    "sample_counts.parquet",
    "sample_counts.md",
    "sample_counts.tex",
)
STATUSES = ("Applied", "Adapted", "Not possible", "Our choice")
SOURCES = ("s12", "s34")
COUNTS = ("holdings", "investors", "firms")


def _where(first, last):
    """Whether a period of Thomson Reuters data overlaps our sample."""
    return "inside" if first <= QUARTERS[-1] and last >= QUARTERS[0] else "outside"


def _rule(section, rule, paper, s12, s34):
    """One row of the rules table. s12 and s34 are (status, what we do); a
    status of None means the rule does not apply to that source."""
    return {
        "section": section,
        "rule": rule,
        "paper": paper,
        "s12_status": s12[0],
        "s12": s12[1],
        "s34_status": s34[0],
        "s34": s34[1],
    }


SHARED = "Shared code for both sources"
RULES = [
    _rule(
        "Data sources",
        "Holdings data",
        "FactSet Ownership Data (Sec. 5.1)",
        ("Adapted", "Thomson Reuters S12 fund holdings on WRDS (tfn)"),
        ("Adapted", "Thomson Reuters S34 13F holdings on WRDS (tr_13f)"),
    ),
    _rule(
        "Data sources",
        "Investor level",
        "Fund level for mutual funds, ETFs, closed-end and variable annuity "
        "funds; 13F filer level for hedge funds (Sec. 5.1)",
        ("Adapted", "Fund level; S12 has no hedge funds"),
        (
            "Adapted",
            "13F filer level for every institution, as in the paper's earlier "
            "version (fn. 10)",
        ),
    ),
    _rule(
        "Data sources",
        "13F rollup entities",
        "13F filers aggregated to FactSet rollup entities (App. D.1.1)",
        (None, "Does not apply: fund level"),
        (
            "Not possible",
            "Thomson Reuters has no rollup entities; each 13F filer (mgrno) is "
            "one investor",
        ),
    ),
    _rule(
        "Data sources",
        "Firm data",
        "JKP characteristics built from CRSP and Compustat (Sec. 5.1, App. D.1.2)",
        ("Applied", "JKP characteristics on WRDS (contrib_global_factor); CRSP"),
        ("Applied", "JKP characteristics on WRDS (contrib_global_factor); CRSP"),
    ),
    _rule(
        "Reports and securities",
        "One report per investor and quarter",
        "The last fund report of the quarter (App. D.1.1)",
        ("Adapted", "The latest report of the quarter, in its earliest vintage"),
        ("Adapted", "The 13F report of the quarter, in its earliest vintage"),
    ),
    _rule(
        "Reports and securities",
        "Report date",
        "Fund reports dated within five days of the quarter end (App. D.1.1)",
        ("Applied", "The same five-day window"),
        ("Applied", "Holds by construction: 13F reports are dated at the quarter end"),
    ),
    _rule(
        "Reports and securities",
        "Link to securities",
        "By date and CUSIP, with FactSet's CUSIP history (App. D.1.1, D.1.3)",
        ("Adapted", "A unique CRSP security for the CUSIP on the report date"),
        (
            "Adapted",
            "A unique CRSP security for the CUSIP on the report date; the "
            "fallback to later CUSIPs is off",
        ),
    ),
    _rule(
        "Reports and securities",
        "Security type",
        "Not disclosed",
        ("Our choice", "CRSP share codes 10, 11 and 12 on NYSE, AMEX or Nasdaq"),
        (
            "Our choice",
            "CRSP common stock (EQTY, COM, NS; CORP or ACOR); "
            "foreign-incorporated firms kept",
        ),
    ),
    _rule(
        "Reports and securities",
        "Holding values",
        "FactSet's reported dollar holdings; positive values only (App. D.1.1)",
        ("Adapted", "Shares times the CRSP quarter-end price; positive shares only"),
        (
            "Adapted",
            "Split-adjusted shares times the CRSP price on the report date; "
            "positive shares only",
        ),
    ),
    _rule(
        "Reports and securities",
        "Firm level",
        "Securities aggregated to CRSP PERMCO (Sec. 5.1)",
        ("Applied", "Share classes summed to PERMCO"),
        ("Applied", "Share classes summed to PERMCO"),
    ),
    _rule(
        "Firm universe",
        "Characteristics by firm",
        "Stock-level JKP data aggregated to PERMCO with market-equity weights "
        "(App. D.1.2)",
        ("Applied", f"Market-equity weights (clean_jkp.py). {SHARED}"),
        ("Applied", f"Market-equity weights (clean_jkp.py). {SHARED}"),
    ),
    _rule(
        "Firm universe",
        "Micro and nano caps",
        "Keep firms with at least one stock above the 20th percentile of market "
        "equity (Sec. 5.1, App. D.1.2)",
        ("Applied", "Largest JKP size group small or above (step 1b)"),
        ("Applied", "Largest JKP size group small or above (step 1b)"),
    ),
    _rule(
        "Firm universe",
        "Book equity and characteristics",
        "Drop firms with missing characteristics or non-positive book equity "
        "(App. D.1.2)",
        ("Applied", "Steps 1c and 1d"),
        ("Applied", "Steps 1c and 1d"),
    ),
    _rule(
        "Firm universe",
        "Winsorized characteristics",
        "Log book-to-market, asset growth, profitability and momentum at 1% and "
        "99%; dividend-asset ratio at 99% (App. D.1.2)",
        ("Applied", "The same, in each benchmark's cross section"),
        ("Applied", "The same, in each benchmark's cross section"),
    ),
    _rule(
        "Sample filters",
        "Concentrated investors",
        "Drop investors with one holding above 75% of the portfolio (App. D.1.3)",
        ("Applied", "The same, measured within the firm universe (step 2c)"),
        ("Applied", "The same, measured within the firm universe (step 2c)"),
    ),
    _rule(
        "Sample filters",
        "Minimum degree",
        "Investors with at least 20 stocks and stocks with at least 20 "
        "investors, iterated (Sec. 5.1, App. D.1.3)",
        ("Applied", "The same (step 2d)"),
        ("Applied", "The same (step 2d)"),
    ),
    _rule(
        "Sample filters",
        "Log holdings",
        "Remove investor and stock medians, winsorize at 2.5% and 97.5%, "
        "recenter with means (App. D.1.3)",
        ("Applied", "The same, inside the RS-L recommender systems"),
        ("Applied", "The same, inside the RS-L recommender systems"),
    ),
    _rule(
        "Sample filters",
        "Sample period",
        "2005Q1-2022Q4; 2022Q4 for the single-cross-section results (Sec. 5.1, 7)",
        (
            PERIOD_STATUS,
            f"{SAMPLE}, the sample quarters inside the paper's window "
            f"(PAPER_SAMPLE_QUARTERS); {QUARTER} for the single-cross-section results",
        ),
        (PERIOD_STATUS, f"{SAMPLE}, as for S12"),
    ),
    _rule(
        "Thomson Reuters data issues",
        "Regenerated data, 2011Q1-2017Q3",
        "Does not apply (FactSet)",
        (None, f"Also affected; {_where('2011Q1', '2017Q3')} our {SAMPLE} sample"),
        (
            None,
            "Some widely held firms are missing; "
            f"{_where('2011Q1', '2017Q3')} our {SAMPLE} sample",
        ),
    ),
    _rule(
        "Thomson Reuters data issues",
        "CUSIPs assigned later",
        "Does not apply (FactSet)",
        (None, "Same feed: holdings under a later CUSIP are not matched"),
        (
            None,
            "Not matched by default; the historical-CUSIP sensitivity run "
            "recovers them",
        ),
    ),
    _rule(
        "Thomson Reuters data issues",
        "S12 coverage expands in 2017Q4",
        "Does not apply (FactSet)",
        (
            None,
            "Many more funds, mostly holding non-US securities; matched US "
            "holdings rise",
        ),
        (None, "Does not apply"),
    ),
]


def rules_table():
    """The rules as a table, one row per rule."""
    return pd.DataFrame(RULES)


def _clean(step):
    return ("clean", step)


def _pre(step):
    return ("preprocessed", step)


# section, label, S12 step, S34 step, firms only. A step is (log, step name);
# None when the source has no such step.
COUNT_ROWS = [
    ("Cleaning", "One report per investor and quarter, earliest vintage",
     _clean("latest_report_first_vintage"), _clean("1_download"), False),
    ("Cleaning", "Report dated within five days of the quarter end",
     _clean("report_within_five_days"), None, False),
    ("Cleaning", "Matched to one CRSP security on the report date",
     _clean("unique_cusip_at_report_date"), _clean("2_match_cusip"), False),
    ("Cleaning", "CRSP common stock",
     _clean("us_common_stock_at_report"), _clean("3_common_stock"), False),
    ("Cleaning", "Valued with CRSP prices",
     _clean("quarter_common_stocks_and_split_factors"), _clean("4_price"), False),
    ("Cleaning", "Aggregated to firms (PERMCO)",
     _clean("aggregate_share_classes_to_firm"), _clean("5_aggregate_permco"), False),
    ("JKP firm universe", "All JKP firms",
     _pre("1a_firms_all"), _pre("1a_firms_all"), True),
    ("JKP firm universe", "Micro and nano caps dropped",
     _pre("1b_firms_drop_micro_nano"), _pre("1b_firms_drop_micro_nano"), True),
    ("JKP firm universe", "Non-positive or missing book equity dropped",
     _pre("1c_firms_drop_nonpositive_or_missing_be"),
     _pre("1c_firms_drop_nonpositive_or_missing_be"), True),
    ("JKP firm universe", "Missing characteristics dropped",
     _pre("1d_firms_drop_missing_chars"), _pre("1d_firms_drop_missing_chars"), True),
    ("Sample filters", "Holdings of firms in the JKP universe",
     _pre("2b_holdings_in_firm_universe"), _pre("2b_holdings_in_firm_universe"),
     False),
    ("Sample filters", "Investors with one holding above 75% dropped",
     _pre("2c_holdings_drop_concentrated"), _pre("2c_holdings_drop_concentrated"),
     False),
    ("Sample filters", "At least 20 firms per investor and 20 investors per firm",
     _pre("2d_holdings_min_degree"), _pre("2d_holdings_min_degree"), False),
]  # fmt: skip


def log_files(quarter=QUARTER, data_dir=DATA_DIR):
    """Paths of the four filter logs, by source and layer."""
    q = str(pd.Period(quarter, freq="Q"))
    data_dir = Path(data_dir)
    return {
        "s12": {
            "clean": data_dir / "clean" / "s12" / q / "filter_log_s12.parquet",
            "preprocessed": data_dir / "preprocessed" / "filter_log" / f"{q}.parquet",
        },
        "s34": {
            "clean": data_dir / "clean" / "s34" / q / "filter_log_s34.parquet",
            "preprocessed": data_dir
            / "preprocessed_s34"
            / "filter_log"
            / f"{q}.parquet",
        },
    }


def load_logs(quarter=QUARTER, data_dir=DATA_DIR):
    """The four filter logs, by source and layer."""
    files = log_files(quarter, data_dir)
    return {
        source: {layer: pd.read_parquet(path) for layer, path in layers.items()}
        for source, layers in files.items()
    }


def step_counts(log, step):
    """Holdings, investors and firms after one step; the step must be logged once."""
    rows = log[log["step"] == step]
    if len(rows) != 1:
        raise KeyError(f"Step {step!r} is not in the filter log exactly once")
    row = rows.iloc[0]
    return [float(row[c]) for c in ("n_obs", "n_investors", "n_firms")]


def counts_table(logs):
    """One row per step, with the counts of each source side by side."""
    rows = []
    for section, label, s12_step, s34_step, firms_only in COUNT_ROWS:
        row = {"section": section, "step": label}
        for source, spec in zip(SOURCES, (s12_step, s34_step)):
            values = [np.nan] * 3
            if spec is not None:
                layer, step = spec
                values = step_counts(logs[source][layer], step)
            if firms_only:  # the number of observations is the number of firms
                values[:2] = [np.nan, np.nan]
            row.update({f"{source}_{c}": v for c, v in zip(COUNTS, values)})
        rows.append(row)
    return pd.DataFrame(rows)


def _latex_escape(text):
    """Escape the LaTeX special characters that our tables use."""
    for char in ("&", "%", "$", "#", "_"):
        text = text.replace(char, "\\" + char)
    return text


def _entry(status, text, italic):
    """A cell with its status first, e.g. 'Adapted. Fund level'."""
    if status is None:
        return text
    return f"{italic(status + '.')} {text}"


def rules_markdown(rules):
    """Markdown table of the rules, one header row per section."""
    lines = ["| Rule | Paper (FactSet) | S12 | S34 |", "|---|---|---|---|"]
    for section, rows in rules.groupby("section", sort=False):
        lines.append(f"| **{section}** | | | |")
        for r in rows.itertuples(index=False):
            s12 = _entry(r.s12_status, r.s12, lambda s: f"*{s}*")
            s34 = _entry(r.s34_status, r.s34, lambda s: f"*{s}*")
            lines.append(f"| {r.rule} | {r.paper} | {s12} | {s34} |")
    return "\n".join(lines) + "\n"


def rules_latex(rules):
    """LaTeX table of the rules (booktabs, tabularx), one header row per section."""

    def italic(s):
        return rf"\textit{{{s}}}"

    column = r">{\raggedright\arraybackslash}"
    lines = [
        rf"\begin{{tabularx}}{{\textwidth}}{{{column}p{{2.6cm}}"
        rf"{column}X{column}X{column}X}}",
        r"\toprule",
        r"Rule & Paper (FactSet) & S12 & S34 \\",
        r"\midrule",
    ]
    for i, (section, rows) in enumerate(rules.groupby("section", sort=False)):
        if i:
            lines.append(r"\addlinespace")
        lines.append(rf"\multicolumn{{4}}{{l}}{{\textbf{{{section}}}}} \\")
        for r in rows.itertuples(index=False):
            cells = [_latex_escape(r.rule), _latex_escape(r.paper)]
            for status, text in ((r.s12_status, r.s12), (r.s34_status, r.s34)):
                cells.append(_entry(status, _latex_escape(text), italic))
            lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabularx}"]
    return "\n".join(lines) + "\n"


def _count(x):
    return "" if pd.isna(x) else f"{x:,.0f}"


def counts_markdown(counts):
    """Markdown tables of the counts, one per quarter, one header row per section."""
    header = [f"{s.upper()} {c}" for s in SOURCES for c in COUNTS]
    lines = []
    for quarter, table in counts.groupby("quarter", sort=True):
        lines += [
            f"### {quarter}",
            "",
            "| Step | " + " | ".join(header) + " |",
            "|---|" + "---:|" * len(header),
        ]
        for section, rows in table.groupby("section", sort=False):
            lines.append(f"| **{section}** |" + " |" * len(header))
            for r in rows.to_dict("records"):
                cells = [_count(r[f"{s}_{c}"]) for s in SOURCES for c in COUNTS]
                lines.append(f"| {r['step']} | " + " | ".join(cells) + " |")
        lines.append("")
    return "\n".join(lines)


def counts_latex(counts):
    """LaTeX table of the counts (booktabs), S12 and S34 side by side."""
    lines = [
        r"\begin{tabular}{>{\raggedright\arraybackslash}p{4.6cm}rrrrrr}",
        r"\toprule",
        r" & \multicolumn{3}{c}{S12} & \multicolumn{3}{c}{S34} \\",
        r"\cmidrule(lr){2-4} \cmidrule(lr){5-7}",
        r"Step & Holdings & Investors & Firms & Holdings & Investors & Firms \\",
        r"\midrule",
    ]
    for i, (section, rows) in enumerate(counts.groupby("section", sort=False)):
        if i:
            lines.append(r"\addlinespace")
        lines.append(rf"\multicolumn{{7}}{{l}}{{\textit{{{section}}}}} \\")
        for r in rows.to_dict("records"):
            cells = [_count(r[f"{s}_{c}"]) for s in SOURCES for c in COUNTS]
            lines.append(_latex_escape(r["step"]) + " & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def write_outputs(rules, counts, out_dir=OUT_DIR, latex_quarter=QUARTER):
    """Write both tables as Parquet, Markdown and LaTeX.

    The LaTeX counts table shows latex_quarter, or the last quarter if the counts
    do not include it.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rules.to_parquet(out_dir / "sample_rules.parquet", index=False)
    (out_dir / "sample_rules.md").write_text(rules_markdown(rules), encoding="utf-8")
    for name, sections in RULE_TABLES.items():
        part = rules[rules["section"].isin(sections)]
        (out_dir / f"{name}.tex").write_text(rules_latex(part), encoding="utf-8")
    counts.to_parquet(out_dir / "sample_counts.parquet", index=False)
    (out_dir / "sample_counts.md").write_text(counts_markdown(counts), encoding="utf-8")
    if latex_quarter not in set(counts["quarter"]):
        latex_quarter = max(counts["quarter"])
    one_quarter = counts[counts["quarter"].eq(latex_quarter)]
    (out_dir / "sample_counts.tex").write_text(
        counts_latex(one_quarter), encoding="utf-8"
    )


def main(quarters=QUARTERS, data_dir=DATA_DIR, out_dir=OUT_DIR):
    """Build both tables for the quarters, write them and print the counts."""
    rules = rules_table()
    counts = []
    for quarter in quarters:
        table = counts_table(load_logs(quarter, data_dir))
        table.insert(0, "quarter", str(pd.Period(quarter, freq="Q")))
        counts.append(table)
    counts = pd.concat(counts, ignore_index=True)
    write_outputs(rules, counts, out_dir)
    for quarter, table in counts.groupby("quarter", sort=True):
        shown = table.drop(columns=["quarter", "section"]).set_index("step")
        print(f"{quarter}:")
        print(shown.map(_count).to_string())


if __name__ == "__main__":
    main()
