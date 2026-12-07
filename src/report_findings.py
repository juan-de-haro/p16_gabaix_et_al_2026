"""The macros of the main findings in the introduction of the report.

Reads the values plotted in the figures of the assignment (the CSV next to each
figure, replication and update), the relative valuation summary (for the
128-dimensional model, which no figure shows) and writes one LaTeX macro per
number the introduction quotes, to OUTPUT_DIR/findings_macros.tex.

The replication is judged by the paper's conclusions, not by a numerical
tolerance. Each conclusion the introduction states is checked here, in both
periods, and the script stops if one does not hold, so the text cannot
outlive the result:

    relative valuation  every RS embedding scores above the characteristics,
                        and adding the characteristics raises every one;
    return comovement   the characteristics score above every RS embedding
                        alone, and adding an embedding to them raises the
                        score;
    managed portfolio   the best RS embedding scores at least as well as the
                        characteristics (in the paper, every RS embedding
                        scores below them).

The ranking of the models is compared with Spearman's rank correlation, over
the bars of a figure other than the placebo, whose last place says nothing.

Usage, from the project root:

    uv run python src/report_findings.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from settings import config, output_name

OUTPUT_DIR = Path(config("OUTPUT_DIR"))
DATA_DIR = Path(config("DATA_DIR"))
MACROS = OUTPUT_DIR / "findings_macros.tex"
RV_SUMMARY = DATA_DIR / "benchmarks/relative_valuation/summary/results.parquet"
MP_DIFFERENCES = DATA_DIR / "benchmarks/managed_portfolio/differences"

RS_MODELS = ("rs_binary", "rs_ranks", "rs_l_0", "rs_l_min", "rs_l")
FIG3_MODELS = ("RS-Binary", "RS-Ranks", "RS-L-0", "RS-L-Min")
# The bars whose ranking is compared, and the column of their score.
RANKED = {
    "figure05_relative_valuation": ("rv", ["model", "bar"]),
    "figure06_relative_valuation_emb_plus_chars": ("rv", ["model", "bar"]),
    "figure09_return_comovement": ("rc", ["model", "size"]),
    "figure12_managed_portfolio": ("mp", ["model", "size"]),
}
# |z| above which a paired difference is significant, at 5%.
Z_CRITICAL = 1.96


def read(name, period="replication"):
    """The plotted values of a figure in a period."""
    folder = output_name(name, period)
    return pd.read_csv(OUTPUT_DIR / "figures" / folder / f"{folder}.csv")


def score(table, column, model, **where):
    """The single score of a model in a figure's table."""
    rows = table[table["model"].eq(model)]
    for key, value in where.items():
        rows = rows[rows[key].eq(value)]
    if len(rows) != 1:
        raise ValueError(f"Expected one row for {model} {where}, got {len(rows)}")
    return float(rows[column].iloc[0])


def check(condition, message):
    if not condition:
        raise ValueError(f"A finding of the introduction no longer holds: {message}")


def rank_correlation(a, b):
    return float(pd.Series(a).corr(pd.Series(b), method="spearman"))


def variance_gaps():
    """Largest gap to the paper in Figures 3 and 4, over every point it gives."""
    fig3 = read("figure03_rs_variance_explained")
    gap3 = max((fig3[m] - fig3[f"Paper {m}"]).abs().max() for m in FIG3_MODELS)
    fig4 = read("figure04_variance_explained_chars_text").dropna(subset=["paper_r2"])
    gap4 = (fig4["r2"] - fig4["paper_r2"]).abs().max()
    return {"FindFigThreeMaxGap": gap3, "FindFigFourMaxGap": gap4}


def relative_valuation():
    out = {}
    for period in ("replication", "update"):
        five = read("figure05_relative_valuation", period)
        six = read("figure06_relative_valuation_emb_plus_chars", period)
        chars = score(five, "rv", "chars")
        rs = five[five["model"].isin(RS_MODELS)]
        check(rs["rv"].min() > chars, f"RV: an embedding below chars, {period}")
        for m in RS_MODELS:
            alone = score(six, "rv", m, bar="embeddings")
            plus = score(six, "rv", m, bar="plus_chars")
            check(plus > alone, f"RV: chars do not raise {m}, {period}")
        if period == "replication":
            gap = rs["paper_approx"] - rs["rv"]
            check((gap > 0).all(), "RV: an embedding at or above the paper")
            out |= {
                "FindRVChars": chars,
                "FindRVWeakest": rs["rv"].min(),
                "FindRVGapLow": gap.min(),
                "FindRVGapHigh": gap.max(),
                "FindRVMinBase": score(five, "rv", "rs_l_min", bar="base"),
                "FindRVMinBasePaper": score(
                    five, "paper_approx", "rs_l_min", bar="base"
                ),
            }
        else:
            out["FindRVCharsUpdate"] = chars
    rep = read("figure05_relative_valuation")
    upd = read("figure05_relative_valuation", "update")
    both = rep.merge(upd, on=["model", "bar"], suffixes=("", "_u"))
    both = both[both["model"].isin(RS_MODELS)]
    check((both["rv_u"] > both["rv"]).all(), "RV: an embedding fell in the update")
    summary = pd.read_parquet(RV_SUMMARY)
    high = summary[
        summary["model"].eq("rs_l_min")
        & summary["spec"].eq("embeddings")
        & summary["n_dimensions"].eq(128)
    ].set_index("window")["rv"]
    out["FindRVMinHigh"] = high["replication"]
    out["FindRVMinHighUpdate"] = high["update"]
    return out


def return_comovement():
    out = {}
    for period in ("replication", "update"):
        nine = read("figure09_return_comovement", period)
        ten = read("figure10_return_comovement_emb_plus_chars", period)
        chars = score(nine, "rc", "chars")
        rs = nine[nine["model"].isin(RS_MODELS)]
        check(rs["rc"].max() < chars, f"RC: an embedding above chars, {period}")
        for m in RS_MODELS:
            plus = score(ten, "rc", m, bar="plus_chars")
            check(plus > chars, f"RC: {m} does not add to chars, {period}")
        if period == "replication":
            out |= {
                "FindRCChars": chars,
                "FindRCBest": rs["rc"].max(),
                "FindRCMaxGap": (rs["rc"] - rs["paper_approx"]).abs().max(),
            }
    # Every score of the update within Z_CRITICAL standard errors of the
    # replication (independent samples: the update has its own quarters).
    rep = read("figure09_return_comovement")
    upd = read("figure09_return_comovement", "update")
    both = rep.merge(upd, on=["model", "size"], suffixes=("", "_u"))
    both = both[~both["model"].eq("placebo")]
    z = (both["rc_u"] - both["rc"]) / np.hypot(both["rc_se"], both["rc_se_u"])
    check((z.abs() < Z_CRITICAL).all(), "RC: an update score moved significantly")
    return out


def managed_portfolio():
    out = {}
    for period, quarter in (("replication", "2022Q4"), ("update", "2025Q4")):
        twelve = read("figure12_managed_portfolio", period)
        chars = score(twelve, "mp", "chars")
        rs = twelve[twelve["model"].isin(RS_MODELS)]
        best = rs.loc[rs["mp"].idxmax()]
        check(best["mp"] >= chars, f"MP: no embedding reaches chars, {period}")
        # The paired difference, chars minus the best embedding, on the same
        # test funds.
        diff = pd.read_parquet(MP_DIFFERENCES / f"{quarter}.parquet")
        pair = diff[
            diff["model_a"].eq("chars")
            & diff["model_b"].eq(best["model"])
            & diff["n_dimensions_b"].eq(best["n_dimensions"])
        ]
        check(len(pair) == 1, f"MP: no paired difference for the best, {period}")
        check(
            pair["z"].iloc[0] < -Z_CRITICAL,
            f"MP: best embedding not significantly above chars, {period}",
        )
        if period == "replication":
            check(
                rs["paper_approx"].max() < score(twelve, "paper_approx", "chars"),
                "MP: in the paper, an RS embedding reaches chars",
            )
            out |= {
                "FindMPChars": chars,
                "FindMPCharsPaper": score(twelve, "paper_approx", "chars"),
                "FindMPBest": best["mp"],
                "FindMPBestPaper": rs["paper_approx"].max(),
                "FindMPGapHigh": (rs["mp"] - rs["paper_approx"]).abs().max(),
            }
    rep = read("figure12_managed_portfolio")
    upd = read("figure12_managed_portfolio", "update")
    both = rep.merge(upd, on=["model", "size"], suffixes=("", "_u"))
    rise = (both["mp_u"] - both["mp"])[both["model"].isin(RS_MODELS + ("chars",))]
    check((rise > 0).all(), "MP: a score did not rise in the update")
    out |= {"FindMPRiseLow": rise.min(), "FindMPRiseHigh": rise.max()}
    return out


def rankings():
    """Rank correlations, ours against the paper's and update against ours."""
    paper, update = [], []
    for name, (column, keys) in RANKED.items():
        rep = read(name)
        upd = read(name, "update")
        both = rep.merge(upd, on=keys, suffixes=("", "_u"))
        both = both[~both["model"].eq("placebo")]
        paper.append(rank_correlation(both[column], both["paper_approx"]))
        update.append(rank_correlation(both[column], both[f"{column}_u"]))
    return {
        "FindRankPaperLow": min(paper),
        "FindRankPaperHigh": max(paper),
        "FindRankUpdateLow": min(update),
        "FindRankUpdateHigh": max(update),
    }


def macros():
    values = (
        variance_gaps()
        | relative_valuation()
        | return_comovement()
        | managed_portfolio()
    )
    text = {name: f"{value:.3f}" for name, value in values.items()}
    text |= {name: f"{value:.2f}" for name, value in rankings().items()}
    return (
        "% Written by src/report_findings.py from the figures' CSVs. Do not edit.\n"
        + "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in text.items())
    )


def main():
    MACROS.parent.mkdir(parents=True, exist_ok=True)
    MACROS.write_text(macros())
    print(f"Wrote {MACROS}")


if __name__ == "__main__":
    main()
