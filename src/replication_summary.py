"""The summary tables of the Replication Approach section of the report.

For each figure of the paper we replicate, the conclusion the paper draws from
it, whether our scores support it, and how close they are to the paper's. Two
tables, as LaTeX tabulars, and the macros their captions quote:

    OUTPUT_DIR/tables/replication_summary/replication_summary.tex
        Replication: does the conclusion hold, the rank correlation of the
        models' scores with the paper's, and the largest gap to the paper.
    OUTPUT_DIR/tables/update_summary/update_summary.tex
        Update (benchmark figures only): does the conclusion hold again, the
        rank correlation with our replication, and the largest change.
    OUTPUT_DIR/tables/replication_summary/replication_summary_macros.tex

The rule. A comparison between two models counts only if it is significant at
5%, by the paired test on the same test firms (return comovement) or test funds
(managed portfolio) that the benchmark saves. Relative valuation saves no
paired test, and Figures 3 and 4 have no standard errors: there, a comparison
goes by its direction. Every conclusion is also checked on the paper's own
values, by direction, so a conclusion the paper's figure does not show cannot
enter the table.

The rank correlation is Spearman's, over the bars of a figure other than the
placebo, whose last place says nothing; line figures have none. The gaps and
changes are the largest absolute differences over the points the paper reports
(non-placebo bars, or line points).

Usage, from the project root:

    uv run python src/replication_summary.py
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from settings import PERIODS, config, output_name

OUTPUT_DIR = Path(config("OUTPUT_DIR"))
DATA_DIR = Path(config("DATA_DIR"))
TABLES = OUTPUT_DIR / "tables"
RC_DIFFERENCES = DATA_DIR / "benchmarks/return_comovement/summary/differences.parquet"
MP_DIFFERENCES = DATA_DIR / "benchmarks/managed_portfolio/differences"

RS = ("rs_binary", "rs_ranks", "rs_l_0", "rs_l_min", "rs_l")
FIG3_MODELS = ("RS-Binary", "RS-Ranks", "RS-L-0", "RS-L-Min")
Z_CRITICAL = 1.96  # two-sided 5%


def read(name, period="replication"):
    folder = output_name(name, period)
    return pd.read_csv(OUTPUT_DIR / "figures" / folder / f"{folder}.csv")


def value(table, column, **where):
    rows = table
    for key, v in where.items():
        rows = rows[rows[key].eq(v)]
    if len(rows) != 1:
        raise ValueError(f"Expected one row for {where}, got {len(rows)}")
    return float(rows[column].iloc[0])


# ------------------------------------------------------------ paired tests


def rc_z(period, a, b):
    """z of the RC difference a - b (each (model, spec, n_dimensions))."""
    d = pd.read_parquet(RC_DIFFERENCES)
    d = d[d["window"].eq(period)]
    for (x, y), sign in (((a, b), 1), ((b, a), -1)):
        rows = d[
            d["model_a"].eq(x[0])
            & d["spec_a"].eq(x[1])
            & d["n_dimensions_a"].eq(x[2])
            & d["model_b"].eq(y[0])
            & d["spec_b"].eq(y[1])
            & d["n_dimensions_b"].eq(y[2])
        ]
        if len(rows) == 1:
            return sign * float(rows["z"].iloc[0])
    raise ValueError(f"No paired RC test of {a} against {b}, {period}")


def mp_z(period, a, b):
    """z of the MP difference a - b (each (model, n_dimensions))."""
    quarter = PERIODS[period]["cross_section"]
    d = pd.read_parquet(MP_DIFFERENCES / f"{quarter}.parquet")
    for (x, y), sign in (((a, b), 1), ((b, a), -1)):
        rows = d[
            d["model_a"].eq(x[0])
            & d["n_dimensions_a"].eq(x[1])
            & d["model_b"].eq(y[0])
            & d["n_dimensions_b"].eq(y[1])
        ]
        if len(rows) == 1:
            return sign * float(rows["z"].iloc[0])
    raise ValueError(f"No paired MP test of {a} against {b}, {period}")


def above(z):
    """a is significantly above b."""
    return z > Z_CRITICAL


# ------------------------------------------------------------ conclusions
# Each takes the period and the source, "ours" or "paper", and says whether
# the conclusion holds. On the paper's values, comparisons go by direction.


def fig3(period, source):
    t = read("figure03_rs_variance_explained", period)
    cols = {m: (m if source == "ours" else f"Paper {m}") for m in FIG3_MODELS}
    best = t[cols["RS-L-Min"]]
    return all((best > t[cols[m]]).all() for m in FIG3_MODELS if m != "RS-L-Min")


def fig4(period, source):
    t = read("figure04_variance_explained_chars_text", period)
    column = "r2" if source == "ours" else "paper_r2"
    t = t[t["target"].eq("holdings")].dropna(subset=[column])
    wide = t.pivot(index="dimension", columns="method", values=column)
    others = wide.drop(columns="holdings")
    return bool((wide["holdings"] > others.max(axis=1)).all())


def fig5(period, source):
    t = read("figure05_relative_valuation", period)
    column = "rv" if source == "ours" else "paper_approx"
    chars = value(t, column, model="chars")
    return all(
        value(t, column, model=m, bar="base") > chars
        and value(t, column, model=m, bar="large")
        > value(t, column, model=m, bar="base")
        for m in RS
    )


def fig6(period, source):
    t = read("figure06_relative_valuation_emb_plus_chars", period)
    column = "rv" if source == "ours" else "paper_approx"
    return all(
        value(t, column, model=m, bar="plus_chars")
        > value(t, column, model=m, bar="embeddings")
        for m in RS
    )


def fig7(period, source):
    t = read("figure07_relative_valuation_text", period)
    column = "rv" if source == "ours" else "paper_approx"
    text = t[t["model"].isin(["cohere", "openai"])][column].max()
    return bool(text < t[t["model"].isin(RS)][column].min())


def fig9(period, source):
    t = read("figure09_return_comovement", period)
    if source == "paper":
        chars = value(t, "paper_approx", model="chars")
        return bool(t[t["model"].isin(RS)]["paper_approx"].max() < chars)
    chars = ("chars", "embeddings", 6)
    return all(
        above(rc_z(period, chars, (m, "embeddings", k))) for m in RS for k in (6, 10)
    )


def fig10(period, source):
    t = read("figure10_return_comovement_emb_plus_chars", period)
    if source == "paper":
        chars = value(t, "paper_approx", model="chars")
        plus = t[t["model"].isin(RS) & t["bar"].eq("plus_chars")]["paper_approx"]
        return bool((plus > chars).all())
    chars = ("chars", "embeddings", 6)
    return all(above(rc_z(period, (m, "plus_chars", 10), chars)) for m in RS)


def fig11(period, source):
    t = read("figure11_return_comovement_high_dim", period)
    if source == "paper":
        chars = value(read("figure09_return_comovement"), "paper_approx", model="chars")
        return bool((t["paper_rs_l_min_approx"] > chars).any())
    chars = ("chars", "embeddings", 6)
    return any(
        above(rc_z(period, ("rs_l_min", "embeddings", int(k)), chars))
        for k in t["n_dimensions"]
    )


def fig12(period, source):
    t = read("figure12_managed_portfolio", period)
    if source == "paper":
        chars = value(t, "paper_approx", model="chars")
        return bool(t[t["model"].isin(RS)]["paper_approx"].max() < chars)
    return not any(
        above(mp_z(period, (m, k), ("chars", 6))) for m in RS for k in (6, 10)
    )


def fig13(period, source):
    t = read("figure13_managed_portfolio_high_dim", period)
    if source == "paper":
        twelve = read("figure12_managed_portfolio")
        chars = value(twelve, "paper_approx", model="chars")
        return bool((t["paper_approx"] < chars).all())
    return not any(
        above(mp_z(period, ("rs_l_min", int(k)), ("chars", 6)))
        for k in t["n_dimensions"]
    )


# ------------------------------------------------------------ closeness

# Bar figures: the score column and the keys of a bar.
BARS = {
    "figure05_relative_valuation": ("rv", ["model", "bar"]),
    "figure06_relative_valuation_emb_plus_chars": ("rv", ["model", "bar"]),
    "figure07_relative_valuation_text": ("rv", ["model", "bar"]),
    "figure09_return_comovement": ("rc", ["model", "size"]),
    "figure10_return_comovement_emb_plus_chars": ("rc", ["model", "bar"]),
    "figure12_managed_portfolio": ("mp", ["model", "size"]),
}
# Line figures: our column, the paper's column and the keys of a point.
LINES = {
    "figure11_return_comovement_high_dim": ("rc", "paper_rs_l_min_approx"),
    "figure13_managed_portfolio_high_dim": ("mp", "paper_approx"),
}


def bars(name, period):
    column, keys = BARS[name]
    t = read(name, period)
    if "drawn" in t:
        t = t[t["drawn"]]
    return t[~t["model"].eq("placebo")], column, keys


def spearman(a, b):
    return float(pd.Series(list(a)).corr(pd.Series(list(b)), method="spearman"))


def against_paper(name):
    """(rank correlation or None, largest gap) of the replication."""
    if name == "figure03_rs_variance_explained":
        t = read(name)
        gap = max((t[m] - t[f"Paper {m}"]).abs().max() for m in FIG3_MODELS)
        return None, gap
    if name == "figure04_variance_explained_chars_text":
        t = read(name).dropna(subset=["paper_r2"])
        return None, (t["r2"] - t["paper_r2"]).abs().max()
    if name in LINES:
        ours, paper = LINES[name]
        t = read(name)
        return None, (t[ours] - t[paper]).abs().max()
    t, column, _ = bars(name, "replication")
    t = t.dropna(subset=["paper_approx"])
    gap = (t[column] - t["paper_approx"]).abs().max()
    return spearman(t[column], t["paper_approx"]), gap


def against_replication(name):
    """(rank correlation or None, largest change) of the update."""
    if name in LINES:
        column = LINES[name][0]
        rep, upd = read(name), read(name, "update")
        both = rep.merge(upd, on="n_dimensions", suffixes=("", "_u"))
        return None, (both[f"{column}_u"] - both[column]).abs().max()
    rep, column, keys = bars(name, "replication")
    upd, _, _ = bars(name, "update")
    both = rep.merge(upd, on=keys, suffixes=("", "_u"))
    change = (both[f"{column}_u"] - both[column]).abs().max()
    return spearman(both[column], both[f"{column}_u"]), change


# ------------------------------------------------------------ the tables

# Figure number, its name, the paper's conclusion, its check, and whether it
# has an update (the benchmarks; Figures 3 and 4 are the embeddings section).
FIGURES = [
    (3, "figure03_rs_variance_explained",
     "RS-L-Min explains the most variation in holdings, at every dimension.",
     fig3, False),
    (4, "figure04_variance_explained_chars_text",
     "Holdings embeddings explain holdings better than characteristics or "
     "text, at every dimension.", fig4, False),
    (5, "figure05_relative_valuation",
     "Every RS embedding explains valuations better than the characteristics, "
     "and its large model better than its base one.", fig5, True),
    (6, "figure06_relative_valuation_emb_plus_chars",
     "Adding the characteristics raises every RS embedding's score.", fig6, True),
    (7, "figure07_relative_valuation_text",
     "Text embeddings explain valuations less well than any RS embedding.",
     fig7, True),
    (9, "figure09_return_comovement",
     "The characteristics explain returns better than any RS embedding alone.",
     fig9, True),
    (10, "figure10_return_comovement_emb_plus_chars",
     "Adding any RS embedding to the characteristics raises the score.",
     fig10, True),
    (11, "figure11_return_comovement_high_dim",
     "With enough dimensions, RS-L-Min explains returns better than the "
     "characteristics.", fig11, True),
    (12, "figure12_managed_portfolio",
     "No RS embedding predicts holdings better than the characteristics.",
     fig12, True),
    (13, "figure13_managed_portfolio_high_dim",
     "RS-L-Min predicts holdings no better than the characteristics, at any "
     "dimension.", fig13, True),
]  # fmt: skip


# The figures of the managed portfolio benchmark.
MANAGED_PORTFOLIO = {12, 13}


def yes(flag):
    return "Yes" if flag else "No"


def rank(r):
    return "--" if r is None else f"{r:.2f}"


def tabular(header, rows):
    lines = [
        "\\begin{tabularx}{\\linewidth}{r>{\\raggedright\\arraybackslash}Xcrr}",
        "\\toprule",
        " & ".join(header) + " \\\\",
        "\\midrule",
        *[" & ".join(row) + " \\\\" for row in rows],
        "\\bottomrule",
        "\\end{tabularx}",
    ]
    return (
        "% Written by src/replication_summary.py. Do not edit.\n"
        + "\n".join(lines)
        + "\n"
    )


def figures_list(numbers):
    """ "Figure~12" or "Figures~12 and~13"; "none" if empty."""
    numbers = [str(n) for n in numbers]
    if not numbers:
        return "none"
    if len(numbers) == 1:
        return f"Figure~{numbers[0]}"
    return f"Figures~{', '.join(numbers[:-1])} and~{numbers[-1]}"


def build():
    rep_rows, upd_rows = [], []
    rep_failed, upd_failed = [], []
    rep_ranks, upd_ranks = [], []
    n_update = 0
    for number, name, text, holds, has_update in FIGURES:
        if not holds("replication", "paper"):
            raise ValueError(f"Figure {number}: the paper's values do not show {text}")
        ok = holds("replication", "ours")
        r, gap = against_paper(name)
        if r is not None:
            rep_ranks.append(r)
        rep_rows.append([str(number), text, yes(ok), rank(r), f"{gap:.3f}"])
        if not ok:
            rep_failed.append(number)
        if has_update:
            n_update += 1
            ok = holds("update", "ours")
            r, change = against_replication(name)
            if r is not None:
                upd_ranks.append(r)
            upd_rows.append([str(number), text, yes(ok), rank(r), f"{change:.3f}"])
            if not ok:
                upd_failed.append(number)
    # The captions say every failure is in the managed portfolio benchmark.
    outside = sorted(set(rep_failed + upd_failed) - MANAGED_PORTFOLIO)
    if outside:
        raise ValueError(f"A conclusion fails outside managed portfolio: {outside}")
    replication = tabular(
        ["Figure", "The paper's conclusion", "Holds", "Rank corr.", "Largest gap"],
        rep_rows,
    )
    update = tabular(
        ["Figure", "The paper's conclusion", "Holds", "Rank corr.", "Largest change"],
        upd_rows,
    )
    macros = {
        "SummaryReplicationCount": str(len(FIGURES)),
        "SummaryReplicationHeld": str(len(FIGURES) - len(rep_failed)),
        "SummaryReplicationFailed": figures_list(rep_failed),
        "SummaryUpdateCount": str(n_update),
        "SummaryUpdateHeld": str(n_update - len(upd_failed)),
        "SummaryUpdateFailed": figures_list(upd_failed),
        "SummaryReplicationRankLow": f"{min(rep_ranks):.2f}",
        "SummaryReplicationRankHigh": f"{max(rep_ranks):.2f}",
        "SummaryUpdateRankLow": f"{min(upd_ranks):.2f}",
        "SummaryUpdateRankHigh": f"{max(upd_ranks):.2f}",
    }
    macro_text = "% Written by src/replication_summary.py. Do not edit.\n" + "".join(
        f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in macros.items()
    )
    return replication, update, macro_text


def main():
    replication, update, macro_text = build()
    for name, text in (
        ("replication_summary", replication),
        ("update_summary", update),
    ):
        folder = TABLES / name
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{name}.tex").write_text(text)
    (TABLES / "replication_summary" / "replication_summary_macros.tex").write_text(
        macro_text
    )
    print(replication, update, macro_text, sep="\n")


if __name__ == "__main__":
    main()
