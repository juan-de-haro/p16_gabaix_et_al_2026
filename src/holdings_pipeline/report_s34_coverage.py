"""Data validation table for S34: what remains after each filter.

Panel A: S34 holdings cleaning (clean_s34.py), from clean/s34/filter_log_s34.parquet.
Panel B: the firm universe, steps 1a-1d of preprocess.py (paper, Appendix D.1.2).
Panel C: the holdings filters of preprocess.py, steps 2a-2d (universe, 75%
    concentration, iterated 20x20), applied to the S34 holdings.

Panels B and C run preprocess.preprocess_quarter on the S34 tables, so S34 goes
through the same code as the rest of the pipeline; no filter is
reimplemented here.

Outputs in OUTPUT_DIR/s34_coverage/:
    step_counts.parquet  quarter, panel, step, label, n_obs, n_investors, n_firms
    filter_steps.tex     LaTeX table with its note
    filter_steps.md      Markdown version with the same note
    coverage_over_time.png / .pdf  firms, investors, and holdings by year,
                         with the firm universe as a reference
    coverage_over_time.md  caption and note for the figure

Every output is built from the pipeline's own data.

Usage (from the project root):

    uv run python src/holdings_pipeline/report_s34_coverage.py
"""

import sys
from pathlib import Path

# settings.py lives in src/, one level up from this folder
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
from matplotlib.figure import Figure

from holdings_pipeline.preprocess import preprocess_quarter
from settings import PAPER_CROSS_SECTION_QUARTER, config

DATA_DIR = Path(config("DATA_DIR"))
OUT_DIR = Path(config("OUTPUT_DIR")) / "s34_coverage"
# Thomson coverage gap after its 2011 feed migration (WRDS regenerated-data note)
GAP = (pd.Timestamp("2011-03-31"), pd.Timestamp("2017-09-30"))
# The quarter of the filter table: the paper's cross section, fixed in settings.py
TABLE_QUARTER = pd.Period(PAPER_CROSS_SECTION_QUARTER, freq="Q").end_time.normalize()
COUNT_COLS = ["n_obs", "n_investors", "n_firms"]

HOLDINGS_STEPS = {
    "2a": "Clean holdings",
    "2b": "Holdings of firms in the universe",
    "2c": "Excluding concentrated investors (one position > 75%)",
    "2d": "Iterated 20×20 filter (final sample)",
}
# Steps shown in the table, keyed by the prefix of the step name in the logs
LABELS = {
    "A": {
        "1": "Downloaded (first vintage of each report)",
        "2": "Matched to CRSP (CUSIP valid on report date)",
        "2b": "Duplicate manager-security links removed",
        "3": "Ordinary common shares",
        "4": "Priced and listed on NYSE, AMEX, or Nasdaq",
        "5": "Aggregated to firms (PERMCO)",
    },
    "B": {
        "1a": "JKP firms (PERMCO)",
        "1b": "Excluding micro and nano caps",
        "1c": "Positive book equity",
        "1d": "Non-missing characteristics",
    },
    "C": dict(HOLDINGS_STEPS),
}
PANELS = {
    "A": "Panel A. S34 holdings",
    "B": "Panel B. Firm universe (paper, Appendix D)",
    "C": "Panel C. Sample filters (paper, Appendix D)",
}
N_STEPS = sum(len(steps) for steps in LABELS.values())


# ---- Counts ---------------------------------------------------------------


def _from_log(log, panel):
    """Rows of a filter log for the steps of one panel."""
    log = log.assign(quarter=pd.to_datetime(log["quarter"]), panel=panel)
    log["step"] = log["step"].str.split("_").str[0]
    log = log[log["step"].isin(LABELS[panel])].copy()
    if panel == "B":
        # One row per firm, so the observation count repeats the firm count
        log["n_obs"] = float("nan")
    return log[["quarter", "panel", "step", *COUNT_COLS]]


def _s34_preprocess_logs(quarters, firms, data_dir):
    """preprocess.py's filter log for each S34 quarter, computed in memory."""
    logs = []
    for q in quarters:
        label = str(pd.Period(q, "Q"))
        folder = Path(data_dir) / "clean" / "s34" / label
        holdings = pd.read_parquet(folder / "holdings_s34.parquet")
        investors = pd.read_parquet(folder / "investors_s34.parquet")
        firms_q = firms[firms["quarter"] == q]
        # Only the firm screens and the holdings filters matter here; the full
        # characteristics and firm names just need to list the same firms.
        stub = firms_q[["quarter", "permco"]]
        tables = preprocess_quarter(
            holdings, investors, firms_q, stub, stub[["permco"]], label
        )
        logs.append(tables["filter_log"])
    return pd.concat(logs, ignore_index=True)


def build_counts(data_dir=DATA_DIR):
    """Counts for every quarter and step of the three panels."""
    data_dir = Path(data_dir)
    s34 = pd.read_parquet(data_dir / "clean" / "s34" / "filter_log_s34.parquet")
    firms = pd.read_parquet(data_dir / "clean" / "jkp" / "firm_quarterly_jkp.parquet")
    firms["quarter"] = pd.to_datetime(firms["quarter"])
    quarters = sorted(set(pd.to_datetime(s34["quarter"])) & set(firms["quarter"]))

    s34_pre = _s34_preprocess_logs(quarters, firms, data_dir)
    counts = pd.concat(
        [
            _from_log(s34, "A"),
            _from_log(s34_pre, "B"),
            _from_log(s34_pre, "C"),
        ],
        ignore_index=True,
    )
    counts = counts[counts["quarter"].isin(quarters)]
    order = {key: i for i, key in enumerate((p, s) for p in LABELS for s in LABELS[p])}
    keys = list(zip(counts["panel"], counts["step"], strict=True))
    counts = counts.assign(
        label=[LABELS[p][s] for p, s in keys], order=[order[k] for k in keys]
    )
    return counts.sort_values(["order", "quarter"]).reset_index(drop=True)


def complete_quarters(counts):
    """Quarters whose logs contain every step shown in the table."""
    per_quarter = counts.groupby("quarter")["order"].nunique()
    return per_quarter.index[per_quarter == N_STEPS]


def filter_table(counts, quarter=TABLE_QUARTER):
    """One row per step: counts in `quarter` and averages over complete quarters.

    Averaging only over quarters that log every step keeps each column on the
    same set of quarters, so averages cannot rise from one step to the next.
    """
    complete = complete_quarters(counts)
    if quarter not in complete:
        raise ValueError(f"{quarter.date()} does not log every step")
    at_q = counts[counts["quarter"] == quarter].set_index("order")[COUNT_COLS]
    full = counts[counts["quarter"].isin(complete)]
    avg = full.groupby("order")[COUNT_COLS].mean()
    meta = counts.drop_duplicates("order").set_index("order")[["panel", "label"]]
    return meta.join(at_q.add_prefix("q_")).join(avg.add_prefix("avg_")).sort_index()


# ---- Output ---------------------------------------------------------------


def _period(counts):
    """Range and number of complete quarters, and how many were left out."""
    qs = sorted(complete_quarters(counts))
    first, last = pd.Period(qs[0], "Q"), pd.Period(qs[-1], "Q")
    excluded = counts["quarter"].nunique() - len(qs)
    return f"{first}–{last}", len(qs), excluded


def _quarters(n):
    return f"{n} quarter" + ("" if n == 1 else "s")


def _final(table, panel):
    """Row of the final sample (step 2d) of a panel, or None if it is missing."""
    rows = table[(table["panel"] == panel) & (table["label"] == HOLDINGS_STEPS["2d"])]
    return rows.iloc[0] if len(rows) else None


def table_note(table, counts, quarter=TABLE_QUARTER):
    period, n_q, excluded = _period(counts)
    q = pd.Period(quarter, "Q")
    final = _final(table, "C")
    return (
        "Observations are manager–firm positions, investors are 13F institutions "
        "(Thomson Reuters manager numbers), and firms are CRSP PERMCOs. "
        "Panel A follows the cleaning in clean_s34.py. Panels B and C are the "
        "steps of preprocess.py, which applies the sample filters of the paper's "
        "Appendix D: Panel B is the firm universe, so it has no holdings or "
        "investors; Panel C keeps holdings of firms in the universe, drops "
        "investors with one position above 75% of their portfolio, and iterates a "
        "filter keeping investors with at least 20 stocks and stocks with at least "
        "20 investors. "
        f"Columns {q} report one quarter; the average columns are means over "
        f"{_quarters(n_q)} ({period})"
        + (
            f", excluding {_quarters(excluded)} whose logs lack a step. "
            if excluded
            else ". "
        )
        + f"The final sample in {q} has {final.q_n_obs:,.0f} positions held by "
        f"{final.q_n_investors:,.0f} institutions in {final.q_n_firms:,.0f} firms."
    )


def _fmt(x, dash):
    return dash if pd.isna(x) else f"{x:,.0f}"


def _tex_escape(s):
    for a, b in [("%", r"\%"), ("&", r"\&"), (">", "$>$"), ("×", r"$\times$")]:
        s = s.replace(a, b)
    return s.replace("–", "--")


def to_latex(table, counts, quarter=TABLE_QUARTER):
    period, n_q, _ = _period(counts)
    q = pd.Period(quarter, "Q")
    cols = [f"q_{c}" for c in COUNT_COLS] + [f"avg_{c}" for c in COUNT_COLS]
    lines = [
        r"\begin{table}[htbp]",
        r"\centering\small",
        r"\caption{S34 sample construction: observations after each filter}",
        r"\label{tab:s34_filter_steps}",
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        rf" & \multicolumn{{3}}{{c}}{{{q}}} & \multicolumn{{3}}{{c}}"
        rf"{{Average, {_tex_escape(period)} ({_quarters(n_q)})}} \\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
        r"Step & Holdings & Investors & Firms & Holdings & Investors & Firms \\",
        r"\midrule",
    ]
    for panel, rows in table.groupby("panel", sort=False):
        lines.append(rf"\multicolumn{{7}}{{l}}{{\textit{{{PANELS[panel]}}}}} \\")
        for _, r in rows.iterrows():
            cells = " & ".join(_fmt(r[c], "---") for c in cols)
            lines.append(rf"\quad {_tex_escape(r['label'])} & {cells} \\")
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\par\medskip",
        rf"\parbox{{\linewidth}}{{\footnotesize \textit{{Note.}} "
        rf"{_tex_escape(table_note(table, counts, quarter))}}}",
        r"\end{table}",
    ]
    return "\n".join(lines) + "\n"


def to_markdown(table, counts, quarter=TABLE_QUARTER):
    q = pd.Period(quarter, "Q")
    cols = [f"q_{c}" for c in COUNT_COLS] + [f"avg_{c}" for c in COUNT_COLS]
    lines = [
        "**S34 sample construction: observations after each filter**",
        "",
        f"| Step | Holdings ({q}) | Investors ({q}) | Firms ({q}) | Holdings (avg) "
        "| Investors (avg) | Firms (avg) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for panel, rows in table.groupby("panel", sort=False):
        lines.append(f"| *{PANELS[panel]}* | | | | | | |")
        for _, r in rows.iterrows():
            cells = " | ".join(_fmt(r[c], "—") for c in cols)
            lines.append(f"| {r['label']} | {cells} |")
    lines += ["", f"*Note.* {table_note(table, counts, quarter)}"]
    return "\n".join(lines) + "\n"


# ---- Figure -----------------------------------------------------------------


def _series(counts, panel, step, col):
    rows = counts[(counts["panel"] == panel) & (counts["step"] == step)]
    return rows.set_index("quarter")[col]


def annual_coverage(counts):
    """Annual means of quarterly counts."""
    q = pd.DataFrame(
        {
            "n_firms": _series(counts, "C", "2d", "n_firms"),
            "n_investors": _series(counts, "C", "2d", "n_investors"),
            "n_obs": _series(counts, "C", "2d", "n_obs"),
            "universe_firms": _series(counts, "B", "1d", "n_firms"),
        }
    )
    return q.groupby(q.index.year).mean()


def gap_summary(counts):
    """Universe firms dropped by the S34 filters: range in the gap, median before.

    The baseline is 2005-2010, before both Thomson issues, so later quarters
    affected by the historical-CUSIP fallback do not raise it.
    """
    dropped = _series(counts, "B", "1d", "n_firms") - _series(
        counts, "C", "2d", "n_firms"
    )
    inside = (dropped.index >= GAP[0]) & (dropped.index <= GAP[1])
    before = dropped.index < GAP[0]
    return dropped[inside].min(), dropped[inside].max(), dropped[before].median()


def coverage_figure(annual):
    """Three panels: firms (with the firm universe), investors, holdings."""
    # A bare Figure needs no GUI backend, so the report runs the same everywhere
    fig = Figure(figsize=(12, 3.6))
    axes = fig.subplots(1, 3)
    panels = [
        ("n_firms", "Firms", 1),
        ("n_investors", "Investors", 1),
        ("n_obs", "Holdings (thousands)", 1e-3),
    ]
    for ax, (col, title, scale) in zip(axes, panels, strict=True):
        ax.axvspan(2010.5, 2017.5, color="0.9", zorder=0, label="Thomson coverage gap")
        ax.axvline(2022.5, color="0.5", lw=0.8, ls="-.", label="Update period")
        s34 = annual[col].dropna()
        ax.plot(s34.index, s34 * scale, marker="o", ms=3, label="S34 sample")
        if col == "n_firms":
            u = annual["universe_firms"].dropna()
            ax.plot(u.index, u, color="0.4", lw=1, ls=":", label="Firm universe")
        ax.set_title(title)
        ax.set_ylim(bottom=0)
        ax.grid(alpha=0.3)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels))
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    return fig


def figure_note(counts):
    lo, hi, before = gap_summary(counts)
    period, _, _ = _period(counts)
    gap_counts = (
        f"In these quarters the S34 filters drop {lo:,.0f}-{hi:,.0f} universe "
        f"firms per quarter, against a median of {before:,.0f} in 2005-2010. "
        if pd.notna(lo) and pd.notna(before)
        else ""
    )
    return (
        "Annual means of quarterly counts. S34 sample: Thomson Reuters 13F "
        "holdings after the paper's Appendix D filters (preprocess.py; Panel C of "
        "the filter table). Firm universe: JKP firms after the firm screens "
        "(Panel B). Shaded: 2011Q1-2017Q3, when Thomson's raw data lack the "
        "holdings of some widely held firms after its 2011 feed migration (WRDS, "
        f"S12/S34 Regenerated Data 2010-2016). {gap_counts}Years after the "
        f"dash-dotted line are the update period. Sample: {period}."
    )


if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    counts = build_counts()
    counts.to_parquet(OUT_DIR / "step_counts.parquet", index=False)
    _, n_q, excluded = _period(counts)
    if excluded:
        print(
            f"Warning: {_quarters(excluded)} without every step "
            "left out of the averages"
        )
    table = filter_table(counts)
    (OUT_DIR / "filter_steps.tex").write_text(to_latex(table, counts), encoding="utf-8")
    (OUT_DIR / "filter_steps.md").write_text(
        to_markdown(table, counts), encoding="utf-8"
    )
    fig = coverage_figure(annual_coverage(counts))
    for ext in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"coverage_over_time.{ext}", dpi=200)
    (OUT_DIR / "coverage_over_time.md").write_text(
        f"**S34 coverage over time**\n\n*Note.* {figure_note(counts)}\n",
        encoding="utf-8",
    )
    print(table.to_string())
    print(f"Saved to {OUT_DIR}")
