"""Extension, part 3: relative valuation with S12-only and S34-only embeddings.

Footnote 10 of the paper reports that an earlier version, built on 13F
institution-level holdings, did well on the benchmarks but worse than fund-level
holdings. This module compares the two Thomson Reuters sources on that
benchmark. It scores the RS embeddings estimated on S12 fund holdings and those
estimated on S34 13F holdings with the replication's relative valuation
benchmark (benchmarks/relative_valuation), on equal terms:

- the same firms: those in both preprocessed samples, whose JKP values are the
  same in both (checked);
- the same valuation target, train/test split (seed 32800) and placebo;
- the same RS variants, at K = 4, 10 and 128.

For each quarter of QUARTERS (preprocess_s34.py), it records the RV of both
sources and their difference, with paired bootstrap standard errors. These
resample the test firms with the fitted embeddings and ridge models held fixed,
so they are conditional on the fitted models and on the held-out firms: they
leave out the uncertainty of estimating the embeddings, fitting the ridge
models and drawing the split.

The quarters are those of preprocess_s34.py: the four sample quarters of the
year of the paper's cross section, 2022Q1-2022Q4. The summary averages them, as
eq. (15) does.
Each average of S12 - S34 has up to two standard errors. difference_se
combines the quarters' paired bootstrap SEs as if the quarters were
independent. difference_se_nw is the Newey-West SE of the mean of the quarterly
differences, from how much they move from quarter to quarter: it also reflects
what the bootstrap holds fixed (the embeddings, the ridge models and the split,
which are drawn again each quarter) and allows for the correlation of adjacent
quarters. It needs MIN_NW_QUARTERS quarters, so the four quarters of 2022 have
none. s12_ahead is the share of quarters in which S12 scores higher. The
Markdown output also shows S12 - S34 quarter by quarter, so one can see whether
a few quarters drive an average. The placebo,
Beta and the four characteristics are scored once: they use no embeddings, so
they are the same for both sources.

S12 covers mutual funds, at the fund level; S34 covers every 13F institution
(banks, insurers, pension funds and hedge funds as well as fund managers), at
the filer level; and Thomson Reuters reports them differently. The comparison
therefore measures the effect of the source as a whole.

Inputs, for each quarter:
    S12: the files run_relative_valuation.load_inputs reads (the preprocessed
         tables and the RS and placebo embeddings, with their provenance checks)
    S34: DATA_DIR/preprocessed_s34/{firm_quarterly,holdings}/<YYYYQn>.parquet
         DATA_DIR/embeddings_s34/<model>/{asset,metadata}/<YYYYQn>.*
Outputs, in OUTPUT_DIR/data_comparison/:
    source_comparison.parquet          one row per quarter, model and K
    source_comparison_summary.parquet  the average over the quarters, by model and K
    source_comparison.md               the summary table, then S12 - S34 by quarter
    source_comparison.tex              the summary table, one column group per K
    source_comparison_note.tex         its note, which names the quarters
    source_comparison_span.tex         the quarters averaged, for the captions
    source_comparison_findings.tex     a sentence for the report: in what share
                                       of quarters S12 scores higher, by K
    source_comparison.png, .pdf        S12 and S34 bars by RS variant, at every K

Usage (from the project root):

    uv run python src/data_comparison/source_comparison.py
"""

import json
import sys
from pathlib import Path

# settings.py lives in src/, one level up from this folder
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import statsmodels.api as sm
from matplotlib.figure import Figure
from threadpoolctl import threadpool_limits

from benchmarks.relative_valuation.compare_embeddings import compare
from benchmarks.relative_valuation.relative_valuation import CHARS, KEY
from benchmarks.relative_valuation.run_relative_valuation import (
    DIMENSIONS,
    LABELS,
    RS_VARIANTS,
    SEED,
    load_inputs,
)
from data_comparison.s34_embeddings import output_paths as s34_embedding_paths
from embeddings.make_rs_embeddings import file_sha256
from holdings_pipeline.preprocess_s34 import QUARTERS
from settings import PAPER_SAMPLE_QUARTERS, config

DATA_DIR = Path(config("DATA_DIR"))
OUT_DIR = Path(config("OUTPUT_DIR")) / "data_comparison"
NAME = "source_comparison"
OUTPUT_FILES = (
    f"{NAME}.parquet",
    f"{NAME}_summary.parquet",
    f"{NAME}.md",
    f"{NAME}.tex",
    f"{NAME}_note.tex",
    f"{NAME}_span.tex",
    f"{NAME}_findings.tex",
    f"{NAME}.png",
    f"{NAME}.pdf",
)
N_BOOT = 1000
MIN_NW_QUARTERS = 8  # with fewer quarters, no Newey-West SE
FIRM_COLUMNS = KEY + ["me", "be"] + CHARS
BASELINES = {"placebo_": "placebo", "beta": "beta", "characteristics_4": "chars"}


def s34_input_paths(quarter, data_dir=DATA_DIR):
    """The S34 files of one quarter: preprocessed tables and RS embeddings."""
    pre = Path(data_dir) / "preprocessed_s34"
    return {
        "firm_quarterly": pre / "firm_quarterly" / f"{quarter}.parquet",
        "holdings": pre / "holdings" / f"{quarter}.parquet",
        "embeddings": {
            m: s34_embedding_paths(quarter, m, Path(data_dir) / "embeddings_s34")
            for m in RS_VARIANTS
        },
    }


def load_s34(quarter, data_dir=DATA_DIR):
    """S34 firms and RS embeddings, checked against the holdings they came from."""
    paths = s34_input_paths(quarter, data_dir)
    firms = pd.read_parquet(paths["firm_quarterly"])
    holdings_hash = file_sha256(paths["holdings"])
    vectors = {}
    for model, files in paths["embeddings"].items():
        meta = json.loads(Path(files["metadata"]).read_text())
        if meta["input"]["file_sha256"] != holdings_hash:
            raise ValueError(
                f"{quarter} {model}: the S34 embeddings come from other holdings; "
                "rerun `uv run doit rs_embeddings_s34`"
            )
        if meta["outputs"]["asset"]["sha256"] != file_sha256(files["asset"]):
            raise ValueError(f"{quarter} {model}: the S34 asset file has changed")
        vectors[model] = pd.read_parquet(files["asset"])
    return firms, vectors


def common_firms(s12_firms, s34_firms):
    """The S12 firm table restricted to the firms of both samples.

    Both tables come from the same JKP data, so a common firm must have the same
    values in both; anything else means the two samples were built differently.
    """
    common = set(s12_firms["permco"]) & set(s34_firms["permco"])
    if not common:
        raise ValueError("S12 and S34 have no firm in common")
    a, b = (
        f.loc[f["permco"].isin(common), FIRM_COLUMNS]
        .sort_values(KEY)
        .reset_index(drop=True)
        for f in (s12_firms, s34_firms)
    )
    try:
        pd.testing.assert_frame_equal(a, b, check_dtype=False)
    except AssertionError as error:
        raise ValueError("S12 and S34 disagree on the JKP values of a firm") from error
    return s12_firms[s12_firms["permco"].isin(common)].reset_index(drop=True)


def paired_bootstrap(observed, pred_a, pred_b, n_boot=N_BOOT, seed=SEED):
    """Bootstrap standard errors of RV_a, RV_b and RV_a - RV_b.

    Resamples the test firms with replacement and recomputes RV = 1 -
    Var(error) / Var(target) for both predictions on the same draw, so the
    standard error of the difference accounts for their correlation. The
    predictions are held fixed, so the standard errors are conditional on the
    fitted models and on the held-out firms.
    """
    y = np.asarray(observed, dtype=float)
    errors_a = y - np.asarray(pred_a, dtype=float)
    errors_b = y - np.asarray(pred_b, dtype=float)
    draws = np.random.default_rng(seed).integers(0, len(y), size=(n_boot, len(y)))
    variance = y[draws].var(axis=1)
    rv_a = 1 - errors_a[draws].var(axis=1) / variance
    rv_b = 1 - errors_b[draws].var(axis=1) / variance
    return rv_a.std(ddof=1), rv_b.std(ddof=1), (rv_a - rv_b).std(ddof=1)


def _baseline_name(metric_model):
    """placebo, beta or chars for a baseline row of compare()'s metrics, else None."""
    for prefix, name in BASELINES.items():
        if metric_model.startswith(prefix):
            return name
    return None


def compare_sources(
    quarter, firms, s12, s34, placebo, dimensions=DIMENSIONS, seed=SEED, n_boot=N_BOOT
):
    """RV of both sources for every RS variant and K, plus the baselines."""
    rows = []
    for k in dimensions:
        models = {f"{source}_{m}": v[m] for source, v in (("s12", s12), ("s34", s34))
                  for m in RS_VARIANTS}  # fmt: skip
        metrics, predictions, meta = compare(
            firms, models, placebo, quarter, k, seed, repeat_baselines=False
        )
        rv = metrics.set_index(["embedding_method", "model"])["paper_rv_variance_ratio"]
        for m in RS_VARIANTS:
            a, b = predictions[f"s12_{m}"], predictions[f"s34_{m}"]
            test = a["split"].eq("test")
            se = paired_bootstrap(
                a.loc[test, "valuation_residual"],
                a.loc[test, "embeddings"],
                b.loc[test, "embeddings"],
                n_boot,
                seed,
            )
            s12_rv = rv[(f"s12_{m}", "embeddings")]
            s34_rv = rv[(f"s34_{m}", "embeddings")]
            rows.append(
                {
                    "quarter": quarter,
                    "model": m,
                    "n_dimensions": k,
                    "s12_rv": s12_rv,
                    "s34_rv": s34_rv,
                    "difference": s12_rv - s34_rv,
                    "s12_se": se[0],
                    "s34_se": se[1],
                    "difference_se": se[2],
                    "n_firms": meta["common_firms"],
                    "n_test": int(test.sum()),
                }
            )
        first = next(iter(models))
        for r in metrics[metrics["embedding_method"].eq(first)].itertuples():
            name = _baseline_name(r.model)
            if name is None or (name != "placebo" and k != dimensions[0]):
                continue  # embedding rows, or Beta and Chars already recorded
            rows.append(
                {
                    "quarter": quarter,
                    "model": name,
                    "n_dimensions": k if name == "placebo" else r.n_features,
                    "s12_rv": r.paper_rv_variance_ratio,
                    "s34_rv": r.paper_rv_variance_ratio,
                    "difference": 0.0,
                    "n_firms": meta["common_firms"],
                    "n_test": r.n_test,
                }
            )
    return pd.DataFrame(rows)


def newey_west_lags(n_quarters):
    """Newey and West's (1994) rule for the number of lags: floor(4 (T/100)^(2/9))."""
    return int(np.floor(4 * (n_quarters / 100) ** (2 / 9)))


def newey_west_se(values):
    """Newey-West SE of the mean of a quarterly series, given in time order.

    NaN with fewer than MIN_NW_QUARTERS values, or with a missing value.
    """
    y = np.asarray(values, dtype=float)
    if len(y) < MIN_NW_QUARTERS or np.isnan(y).any():
        return np.nan
    lags = newey_west_lags(len(y))
    fit = sm.OLS(y, np.ones(len(y))).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return float(fit.bse[0])


def _average(rows):
    """One summary row: the average of one model and K over the quarters."""
    rows = rows.sort_values("quarter")
    rs = rows["model"].iloc[0] in RS_VARIANTS
    se = rows["difference_se"]
    return {
        "first_quarter": rows["quarter"].iloc[0],
        "last_quarter": rows["quarter"].iloc[-1],
        "model": rows["model"].iloc[0],
        "n_dimensions": rows["n_dimensions"].iloc[0],
        "s12_rv": rows["s12_rv"].mean(),
        "s34_rv": rows["s34_rv"].mean(),
        "difference": rows["difference"].mean(),
        "difference_se": (
            np.sqrt((se**2).sum()) / len(se) if rs and se.notna().all() else np.nan
        ),
        "difference_se_nw": newey_west_se(rows["difference"]) if rs else np.nan,
        "s12_ahead": rows["difference"].gt(0).mean() if rs else np.nan,
        "n_firms": rows["n_firms"].mean(),
        "n_quarters": len(rows),
    }


def summarize(results):
    """The average over the quarters, one row per model and K (see the module
    docstring)."""
    if "difference_se" not in results:
        results = results.assign(difference_se=np.nan)
    groups = results.groupby(["model", "n_dimensions"], sort=False)
    return pd.DataFrame([_average(group) for _, group in groups])


def _fmt(x):
    """Three decimals, without a minus sign on a value that rounds to zero."""
    text = f"{x:.3f}"
    return "0.000" if text == "-0.000" else text


def _difference(difference, se, se_nw=np.nan):
    """S12 - S34 (SE) [Newey-West SE], blank for the baselines, which have no SE."""
    if np.isnan(se):
        return ""
    nw = "" if np.isnan(se_nw) else f" [{_fmt(se_nw)}]"
    return f"{_fmt(difference)} ({_fmt(se)}){nw}"


def _ahead(share):
    return "" if np.isnan(share) else f"{share:.0%}"


def _cells(row):
    return [
        LABELS.get(row.model, row.model),
        str(int(row.n_dimensions)),
        _fmt(row.s12_rv),
        _fmt(row.s34_rv),
        _difference(row.difference, row.difference_se, row.difference_se_nw),
        _ahead(row.s12_ahead),
    ]


HEADER = ["Model", "K", "S12", "S34", "S12 - S34 (SE) [NW SE]", "S12 ahead"]
AHEAD = " S12 ahead: the share of quarters in which S12 scores higher."
BY_QUARTER_NOTE = (
    "S12 - S34 in each quarter, with its paired bootstrap SE over the test firms, "
    "conditional on the fitted embeddings and ridge models."
)


def note(quarters, ahead=True):
    """The note of the summary table, naming the quarters that it averages; with
    ahead, it also explains the S12 ahead column."""
    first, last = min(quarters), max(quarters)
    n = len(quarters)
    span = first if first == last else f"the {n} quarters {first} to {last}"
    nw = (
        "; in brackets, the Newey-West SE of the mean of the quarterly differences "
        f"({newey_west_lags(n)} lags), which also reflects estimating the embeddings, "
        "fitting the ridge models and drawing the split in each quarter"
        if n >= MIN_NW_QUARTERS
        else ""
    )
    return (
        f"Average over {span}. SE in parentheses: paired bootstrap over the test "
        "firms, conditional on the fitted embeddings and ridge models; the average "
        f"over quarters treats them as independent{nw}.{AHEAD if ahead else ''} "
        "Besides granularity (funds versus 13F "
        "filers), the sources differ in coverage and in how Thomson Reuters builds "
        "them, so S12 - S34 is the effect of the source as a whole."
    )


def by_quarter(results):
    """S12 - S34 (SE): one row per K and quarter, one column per RS variant."""
    rs = results[results["model"].isin(RS_VARIANTS)]
    cell = [_difference(d, se) for d, se in zip(rs["difference"], rs["difference_se"])]
    table = rs.assign(cell=cell).pivot(
        index=["n_dimensions", "quarter"], columns="model", values="cell"
    )
    return table[list(RS_VARIANTS)].sort_index()


def _markdown_table(header, rows):
    """A Markdown table, the first column left-aligned and the others right."""
    lines = ["| " + " | ".join(header) + " |", "|---|" + "---:|" * (len(header) - 1)]
    return lines + ["| " + " | ".join(row) + " |" for row in rows]


def _blocks(table):
    """The rows of a by-K table, with a bold K = ... row before each block."""
    rows = []
    for k, block in table.groupby(level="n_dimensions", sort=True):
        rows.append([f"**K = {k}**"] + [""] * len(RS_VARIANTS))
        rows += [
            [label, *cells] for (_, label), cells in zip(block.index, block.to_numpy())
        ]
    return rows


def to_markdown(summary, results):
    """The summary table, then S12 - S34 by quarter, one block per K."""
    quarters = sorted(results["quarter"].unique())
    variants = [LABELS[m] for m in RS_VARIANTS]
    lines = ["### Average over the quarters", ""]
    lines += _markdown_table(HEADER, [_cells(r) for r in summary.itertuples()])
    lines += ["", f"*{note(quarters)}*", "", "### S12 - S34 by quarter", ""]
    lines += _markdown_table(["Quarter", *variants], _blocks(by_quarter(results)))
    lines += ["", f"*{BY_QUARTER_NOTE}*"]
    return "\n".join(lines) + "\n"


def to_latex(summary):
    """The summary as a LaTeX tabular (booktabs), one column group per K.

    Under S12 - S34 come its paired bootstrap SE, in parentheses, and its
    Newey-West SE, in brackets. Beta and Chars, which do not depend on K, come
    last. The note is a file of its own (NAME_note.tex), so that the report can
    set it under the table at the full width.
    """
    ks = sorted(
        summary.loc[summary["model"].isin(RS_VARIANTS), "n_dimensions"].unique()
    )
    cells = summary.set_index(["model", "n_dimensions"])
    groups = " & ".join(rf"\multicolumn{{3}}{{c}}{{$K = {k}$}}" for k in ks)
    lines = [
        r"\begin{tabular}{l" + "rrr" * len(ks) + "}",
        r"\toprule",
        rf" & {groups} \\",
        " ".join(rf"\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(len(ks))),
        "Model & " + " & ".join([r"S12 & S34 & S12 $-$ S34"] * len(ks)) + r" \\",
        r"\midrule",
    ]
    for model in [*RS_VARIANTS, "placebo"]:
        values, ses, nws = [LABELS.get(model, model)], [""], [""]
        for k in ks:
            if (model, k) not in cells.index:
                values += ["", "", ""]
                ses += ["", "", ""]
                nws += ["", "", ""]
                continue
            r = cells.loc[(model, k)]
            has_se = not np.isnan(r["difference_se"])
            has_nw = not np.isnan(r["difference_se_nw"])
            values += [
                _fmt(r["s12_rv"]),
                _fmt(r["s34_rv"]),
                _fmt(r["difference"]) if has_se else "",
            ]
            ses += ["", "", f"({_fmt(r['difference_se'])})" if has_se else ""]
            nws += ["", "", f"[{_fmt(r['difference_se_nw'])}]" if has_nw else ""]
        lines.append(" & ".join(values) + r" \\")
        extra = [row for row in (ses, nws) if any(row[1:])]
        for i, row in enumerate(extra):
            lines.append(
                " & ".join(row) + (r" \\[2pt]" if i == len(extra) - 1 else r" \\")
            )
    baselines = summary[summary["model"].isin(["beta", "chars"])]
    if not baselines.empty:
        lines.append(r"\midrule")
        for r in baselines.itertuples():
            label = f"{LABELS.get(r.model, r.model)} ({int(r.n_dimensions)})"
            rest = [""] * (3 * len(ks) - 2)
            values = [label, _fmt(r.s12_rv), _fmt(r.s34_rv), *rest]
            lines.append(" & ".join(values) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def latex_note(quarters):
    """The note of the LaTeX summary table, which has no S12 ahead column."""
    return note(quarters, ahead=False).replace("S12 - S34", r"S12 $-$ S34") + "\n"


def span_latex(quarters):
    """The quarters averaged, for the report's captions, e.g. "the 72 quarters
    2005Q1--2022Q4, the paper's sample period". It ends with % so that no space
    follows it where the report inputs it."""
    first, last = min(quarters), max(quarters)
    text = first if first == last else f"the {len(quarters)} quarters {first}--{last}"
    if (first, last) == tuple(PAPER_SAMPLE_QUARTERS):
        text += ", the paper's sample period"
    return text + "%\n"


def findings(summary):
    """A sentence for the report, from the data: in what share of the quarter and
    RS variant pairs S12 scores higher than S34, by K, over the compared quarters."""
    rs = summary[summary["model"].isin(RS_VARIANTS)]
    if rs.empty:
        return ""
    shares = [
        (k, f"{share:.0%}".replace("%", r"\%"))
        for k, share in rs.groupby("n_dimensions")["s12_ahead"].mean().items()
    ]
    parts = [f"{shares[0][1]} of the quarter--variant pairs at $K = {shares[0][0]}$"]
    parts += [f"{share} at $K = {k}$" for k, share in shares[1:]]
    text = parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]
    n = int(rs["n_quarters"].max())
    quarters = f"{n} compared quarter" + ("" if n == 1 else "s")
    return f"Over the {quarters}, S12 scores higher than S34 in {text}."


def figure(summary):
    """Bars of S12 and S34 by RS variant, one panel per K (4, 10 and 128)."""
    fig = Figure(figsize=(12, 3.6))
    axes = fig.subplots(1, len(DIMENSIONS), sharey=True)
    chars = summary.loc[summary["model"].eq("chars"), "s12_rv"]
    x = np.arange(len(RS_VARIANTS))
    for ax, k in zip(axes, DIMENSIONS):
        rows = summary[summary["n_dimensions"].eq(k)].set_index("model")
        rows = rows.reindex(list(RS_VARIANTS))
        ax.bar(x - 0.2, rows["s12_rv"], 0.4, label="S12 (fund level)")
        ax.bar(x + 0.2, rows["s34_rv"], 0.4, label="S34 (13F level)")
        if not chars.empty:
            ax.axhline(chars.iloc[0], color="grey", linestyle="--", label="Chars")
        ax.set_xticks(x, [LABELS[m] for m in RS_VARIANTS])
        ax.set_title(f"K = {k}")
        ax.axhline(0, color="black", linewidth=0.5)
    axes[0].set_ylabel("RV benchmark")
    axes[0].legend(loc="upper left", fontsize="small")
    fig.tight_layout()
    return fig


def write_outputs(results, summary, out_dir=OUT_DIR):
    """Write the results, the summary tables and the figure."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results.to_parquet(out_dir / f"{NAME}.parquet", index=False)
    summary.to_parquet(out_dir / f"{NAME}_summary.parquet", index=False)
    quarters = sorted(results["quarter"].unique())
    outputs = {
        f"{NAME}.md": to_markdown(summary, results),
        f"{NAME}.tex": to_latex(summary),
        f"{NAME}_note.tex": latex_note(quarters),
        f"{NAME}_span.tex": span_latex(quarters),
        f"{NAME}_findings.tex": findings(summary) + "\n",
    }
    for name, text in outputs.items():
        (out_dir / name).write_text(text, encoding="utf-8")
    fig = figure(summary)
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"{NAME}.{ext}", dpi=150)


def main(quarters=QUARTERS, data_dir=DATA_DIR, out_dir=OUT_DIR, dimensions=DIMENSIONS):
    """Compare the two sources in every quarter, write the outputs, print the table."""
    results = []
    with threadpool_limits(limits=1):  # small ridge regressions: one thread is faster
        for q in quarters:
            s12_firms, s12, _ = load_inputs(q, data_dir)
            s34_firms, s34 = load_s34(q, data_dir)
            firms = common_firms(s12_firms, s34_firms)
            results.append(
                compare_sources(q, firms, s12, s34, s12["placebo"], dimensions)
            )
    results = pd.concat(results, ignore_index=True)
    summary = summarize(results)
    write_outputs(results, summary, out_dir)
    print(to_markdown(summary, results))


if __name__ == "__main__":
    main()
