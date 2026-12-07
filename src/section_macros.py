"""The macros of the takeaways and comparisons in the benchmark sections.

The numbers that the captions and the comparison paragraphs of the embeddings
(Sec. 4), return comovement (6) and managed portfolio (7) sections, and of the
update of relative valuation (5), quote. Reads the figures' CSVs, Table 2 and
the benchmarks' paired tests, and writes OUTPUT_DIR/section_macros.tex.

Every qualitative claim those texts make is checked here, and the script stops
if one no longer holds. A comparison between two models counts as in
replication_summary.py: significant at 5% by the paired test where the
benchmark saves one, by its direction otherwise.

Usage, from the project root:

    uv run python src/section_macros.py
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from embeddings.make_table2 import display_name
from replication_summary import (
    FIG3_MODELS,
    RS,
    Z_CRITICAL,
    mp_z,
    rc_z,
    read,
    spearman,
    value,
)
from settings import config

OUTPUT_DIR = Path(config("OUTPUT_DIR"))
MACROS = OUTPUT_DIR / "section_macros.tex"
TABLE2 = OUTPUT_DIR / "tables/table02_openai_nearest_firms"
LABELS = {
    "rs_binary": "RS-Binary",
    "rs_ranks": "RS-Ranks",
    "rs_l_0": "RS-L-0",
    "rs_l_min": "RS-L-Min",
    "rs_l": "RS-L",
}
TEXT = ("cohere", "openai")
CHARS_RC = ("chars", "embeddings", 6)
CHARS_MP = ("chars", 6)


def check(condition, message):
    if not condition:
        raise ValueError(f"A claim of a benchmark section no longer holds: {message}")


def f3(x):
    return f"{x:.3f}"


def dims_list(dims):
    dims = [str(d) for d in dims]
    return dims[0] if len(dims) == 1 else f"{', '.join(dims[:-1])} and {dims[-1]}"


# ------------------------------------------------------------ embeddings


def embeddings():
    t = read("figure03_rs_variance_explained")
    gaps = {m: t[m] - t[f"Paper {m}"] for m in FIG3_MODELS}
    check((gaps["RS-L-0"] > 0).all(), "Fig 3: RS-L-0 not above the paper everywhere")
    others = max(gaps[m].abs().max() for m in FIG3_MODELS if m != "RS-L-0")
    check(others < gaps["RS-L-0"].max(), "Fig 3: RS-L-0 is not the furthest curve")

    t = read("figure04_variance_explained_chars_text")
    for target in t["target"].unique():
        wide = t[t["target"].eq(target)].pivot(
            index="dimension", columns="method", values="r2"
        )
        own = "holdings" if target == "holdings" else target
        check(
            (wide[own] > wide.drop(columns=own).max(axis=1)).all(),
            f"Fig 4: {target} not best explained by its own representation",
        )
    k4 = t[t["target"].eq("holdings") & t["dimension"].eq(4)].set_index("method")
    paper = t.dropna(subset=["paper_r2"])
    gap = (paper["r2"] - paper["paper_r2"]).abs()
    worst = paper.loc[gap.idxmax()]
    check(
        (worst["target"], worst["method"]) == ("holdings", "jkp")
        and worst["r2"] > worst["paper_r2"],
        "Fig 4: the largest gap is not characteristics explaining holdings",
    )

    n = pd.read_csv(TABLE2 / "table02_openai_nearest_firms.csv")
    found = n["paper_rank"].notna()
    exact = [
        target
        for target, rows in n.groupby("target")
        if rows["paper_rank"].eq(rows["rank"]).all()
    ]
    check(
        sorted(exact) == ["CITIGROUP INC", "WALMART INC"],
        "Table 2: not exactly Citigroup and Walmart in the paper's order",
    )
    apple = n[n["target"].eq("APPLE INC")]
    new = apple[apple["paper_rank"].isna()]
    check(len(new) == 1, "Table 2: Apple does not have exactly one new neighbour")
    from embeddings.make_table2 import PAPER_TABLE2, name_key

    kept = {name_key(x) for x in apple["name"]}
    dropped = [x for x in PAPER_TABLE2["APPLE INC"] if name_key(x) not in kept]
    check(len(dropped) == 1, "Table 2: Apple does not lose exactly one neighbour")
    return {
        "EmbLZeroGapLow": f3(gaps["RS-L-0"].min()),
        "EmbLZeroGapHigh": f3(gaps["RS-L-0"].max()),
        "EmbOtherGap": f3(others),
        "EmbHoldOwn": f3(k4.loc["holdings", "r2"]),
        "EmbHoldChars": f3(k4.loc["jkp", "r2"]),
        "EmbHoldText": f3(k4.loc[list(TEXT), "r2"].max()),
        "EmbFigFourGapDim": str(int(worst["dimension"])),
        "EmbTableTwoFound": str(int(found.sum())),
        "EmbTableTwoTotal": str(len(n)),
        "EmbTableTwoNew": display_name(new["name"].iloc[0]),
        "EmbTableTwoNewRank": str(int(new["rank"].iloc[0])),
        "EmbTableTwoDropped": dropped[0],
    }


# ------------------------------------------------------------ return comovement


def first_significant(period, figure_period=None):
    """The dimensions at which RS-L-Min is significantly above the chars."""
    t = read("figure11_return_comovement_high_dim", figure_period or period)
    return [
        int(k)
        for k in t["n_dimensions"]
        if rc_z(period, ("rs_l_min", "embeddings", int(k)), CHARS_RC) > Z_CRITICAL
    ]


def return_comovement():
    out = {}
    for period, tag in (("replication", ""), ("update", "Update")):
        nine = read("figure09_return_comovement", period)
        ten = read("figure10_return_comovement_emb_plus_chars", period)
        eleven = read("figure11_return_comovement_high_dim", period)
        rs = nine[nine["model"].isin(RS)]
        for m in RS:
            check(
                value(nine, "rc", model=m, size="large")
                > value(nine, "rc", model=m, size="base"),
                f"Fig 9: {m} large not above base, {period}",
            )
        best = rs.loc[rs["rc"].idxmax()]
        plus = ten[ten["model"].isin(RS) & ten["bar"].eq("plus_chars")]
        sig = first_significant(period)
        check(sig and sig == sorted(sig), f"Fig 11: no crossing, {period}")
        check(
            sig == [k for k in eleven["n_dimensions"] if k >= sig[0]],
            f"Fig 11: RS-L-Min not above chars at every dimension past {sig[0]}",
        )
        out |= {
            f"RC{tag}Chars": f3(value(nine, "rc", model="chars")),
            f"RC{tag}Best": f3(best["rc"]),
            f"RC{tag}BestLabel": LABELS[best["model"]],
            f"RC{tag}PlusLow": f3(plus["rc"].min()),
            f"RC{tag}PlusHigh": f3(plus["rc"].max()),
            f"RC{tag}Cross": str(sig[0]),
            f"RC{tag}HighTop": f3(value(eleven, "rc", n_dimensions=128)),
        }
    eleven = read("figure11_return_comovement_high_dim")
    out["RCHighTopPaper"] = f3(value(eleven, "paper_rs_l_min_approx", n_dimensions=128))
    rep, upd = (
        read("figure09_return_comovement"),
        read("figure09_return_comovement", "update"),
    )
    both = rep.merge(upd, on=["model", "size"], suffixes=("", "_u"))
    both = both[~both["model"].eq("placebo")]
    out["RCUpdateRank"] = f"{spearman(both['rc'], both['rc_u']):.2f}"
    return out


# ------------------------------------------------------------ managed portfolio


def managed_portfolio():
    out = {}
    for period, tag in (("replication", ""), ("update", "Update")):
        twelve = read("figure12_managed_portfolio", period)
        thirteen = read("figure13_managed_portfolio_high_dim", period)
        rs = twelve[twelve["model"].isin(RS)]
        best = rs.loc[rs["mp"].idxmax()]
        z = mp_z(period, (best["model"], int(best["n_dimensions"])), CHARS_MP)
        check(z > Z_CRITICAL, f"Fig 12: best not significantly above chars, {period}")
        above = [
            int(k)
            for k in thirteen["n_dimensions"]
            if mp_z(period, ("rs_l_min", int(k)), CHARS_MP) > Z_CRITICAL
        ]
        out |= {
            f"MP{tag}Chars": f3(value(twelve, "mp", model="chars")),
            f"MP{tag}Best": f3(best["mp"]),
            f"MP{tag}BestLabel": LABELS[best["model"]],
            f"MP{tag}BestDims": str(int(best["n_dimensions"])),
            f"MP{tag}BestZ": f"{z:.1f}",
            f"MP{tag}HighFour": f3(value(thirteen, "mp", n_dimensions=4)),
            f"MP{tag}HighPeak": f3(thirteen["mp"].max()),
            f"MP{tag}HighTop": f3(value(thirteen, "mp", n_dimensions=128)),
        }
        if period == "replication":
            check(not above, "Fig 13: RS-L-Min significantly above chars")
            peak = int(thirteen.loc[thirteen["mp"].idxmax(), "n_dimensions"])
            check(
                value(thirteen, "mp", n_dimensions=8) - thirteen["mp"].min() > 0
                and thirteen["mp"].max() - value(thirteen, "mp", n_dimensions=8)
                < thirteen["mp_se"].max(),
                "Fig 13: RS-L-Min does not level off after 8 dimensions",
            )
            out["MPHighPeakDims"] = str(peak)
            out["MPPsBertLow"] = f3(thirteen["paper_ps_bert_approx"].min())
            out["MPPsBertHigh"] = f3(thirteen["paper_ps_bert_approx"].max())
        else:
            check(above, "Fig 13 update: RS-L-Min never above chars")
            out["MPUpdateHighAbove"] = dims_list(above)
    rep = read("figure12_managed_portfolio")
    upd = read("figure12_managed_portfolio", "update")
    both = rep.merge(upd, on=["model", "size"], suffixes=("", "_u"))
    both = both[~both["model"].eq("placebo")]
    out["MPUpdateRank"] = f"{spearman(both['mp'], both['mp_u']):.2f}"
    return out


# ------------------------------------------------------------ relative valuation


def relative_valuation_update():
    five = read("figure05_relative_valuation", "update")
    rep5 = read("figure05_relative_valuation")
    six_r = read("figure06_relative_valuation_emb_plus_chars")
    six_u = read("figure06_relative_valuation_emb_plus_chars", "update")
    seven = read("figure07_relative_valuation_text", "update")
    seven_r = read("figure07_relative_valuation_text")

    def rank(rep, upd):
        both = rep.merge(upd, on=["model", "bar"], suffixes=("", "_u"))
        both = both[~both["model"].eq("placebo")]
        return f"{spearman(both['rv'], both['rv_u']):.2f}"

    chars7 = value(seven, "rv", model="chars")
    text = seven[seven["model"].isin(TEXT)]
    for m in TEXT:
        for bar in ("base", "large"):
            check(
                value(seven, "rv", model=m, bar=bar)
                < value(seven_r, "rv", model=m, bar=bar),
                f"Fig 7: {m} {bar} did not fall in the update",
            )
    check(text["rv"].max() < chars7, "Fig 7: a text embedding reaches chars")
    return {
        "RVUpdateQuarters": str(int(five["n_quarters"].iloc[0])),
        "RVUpdateMinLarge": f3(value(five, "rv", model="rs_l_min", bar="large")),
        "RVUpdateRankFive": rank(rep5, five),
        "RVUpdateRankSix": rank(six_r, six_u),
        "RVTextUpdateChars": f3(chars7),
        "RVTextUpdateHigh": f3(text["rv"].max()),
        "RVTextUpdateTest": str(int(seven["n_test"].iloc[0])),
    }


def main():
    values = (
        embeddings()
        | return_comovement()
        | managed_portfolio()
        | relative_valuation_update()
    )
    MACROS.write_text(
        "% Written by src/section_macros.py. Do not edit.\n"
        + "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in values.items())
    )
    print(MACROS.read_text())


if __name__ == "__main__":
    main()
