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
models and drawing the split. The summary averages the quarters, as eq. (15)
does, and its standard error treats the quarters as independent. The tables
name the quarters they average, and S12 - S34 is also shown quarter by quarter,
so one can see whether a single quarter drives the average. The placebo,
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
    source_comparison_summary.parquet  the average over the quarters
    source_comparison.md               the summary table, then S12 - S34 by quarter
    source_comparison.tex              the summary table, one column group per K
    source_comparison_note.tex         its note, which names the quarters
    source_comparison_by_quarter.tex   S12 - S34 by quarter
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
from settings import config

DATA_DIR = Path(config("DATA_DIR"))
OUT_DIR = Path(config("OUTPUT_DIR")) / "data_comparison"
NAME = "source_comparison"
OUTPUT_FILES = (
    f"{NAME}.parquet",
    f"{NAME}_summary.parquet",
    f"{NAME}.md",
    f"{NAME}.tex",
    f"{NAME}_note.tex",
    f"{NAME}_by_quarter.tex",
    f"{NAME}.png",
    f"{NAME}.pdf",
)
N_BOOT = 1000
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


def summarize(results):
    """Average over the quarters; the difference's SE assumes independent quarters."""
    group = results.groupby(["model", "n_dimensions"], sort=False)
    summary = group[["s12_rv", "s34_rv", "difference", "n_firms"]].mean()
    summary["difference_se"] = group["difference_se"].apply(
        lambda s: np.sqrt((s**2).sum()) / len(s) if s.notna().all() else np.nan
    )
    summary["n_quarters"] = group.size()
    return summary.reset_index()


def _difference(difference, se):
    """S12 - S34 with its SE, blank for the baselines, which have no SE."""
    return "" if np.isnan(se) else f"{difference:.3f} ({se:.3f})"


def _cells(row):
    return [
        LABELS.get(row.model, row.model),
        str(int(row.n_dimensions)),
        f"{row.s12_rv:.3f}",
        f"{row.s34_rv:.3f}",
        _difference(row.difference, row.difference_se),
    ]


HEADER = ["Model", "K", "S12", "S34", "S12 - S34 (SE)"]
BY_QUARTER_NOTE = (
    "S12 - S34 in each quarter, with its paired bootstrap SE over the test firms, "
    "conditional on the fitted embeddings and ridge models."
)


def note(quarters):
    """The note of the summary table, naming the quarters that it averages."""
    first, last = min(quarters), max(quarters)
    span = first if first == last else f"the {len(quarters)} quarters {first} to {last}"
    return (
        f"Average over {span}. SE: paired bootstrap over the test firms, "
        "conditional on the fitted embeddings and ridge models; the average over "
        "quarters treats them as independent. Besides granularity (funds versus 13F "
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


def to_markdown(summary, results):
    """The summary table, then S12 - S34 by quarter, one block per K."""
    quarters = sorted(results["quarter"].unique())
    lines = ["### Average over the quarters", ""]
    lines += _markdown_table(HEADER, [_cells(r) for r in summary.itertuples()])
    lines += ["", f"*{note(quarters)}*", "", "### S12 - S34 by quarter", ""]
    table = by_quarter(results)
    rows = []
    for k, block in table.groupby(level="n_dimensions", sort=True):
        rows.append([f"**K = {k}**"] + [""] * len(RS_VARIANTS))
        rows += [[q, *cells] for (_, q), cells in zip(block.index, block.to_numpy())]
    header = ["Quarter", *(LABELS[m] for m in RS_VARIANTS)]
    lines += _markdown_table(header, rows)
    lines += ["", f"*{BY_QUARTER_NOTE}*"]
    return "\n".join(lines) + "\n"


def by_quarter_latex(results):
    """S12 - S34 by quarter as a LaTeX tabular (booktabs), one block per K."""
    table = by_quarter(results)
    n_columns = 1 + len(RS_VARIANTS)
    lines = [
        r"\begin{tabular}{l" + "r" * len(RS_VARIANTS) + "}",
        r"\toprule",
        "Quarter & " + " & ".join(LABELS[m] for m in RS_VARIANTS) + r" \\",
        r"\midrule",
    ]
    for i, (k, block) in enumerate(table.groupby(level="n_dimensions", sort=True)):
        if i:
            lines.append(r"\addlinespace")
        lines.append(rf"\multicolumn{{{n_columns}}}{{l}}{{\textit{{$K = {k}$}}}} \\")
        for (_, q), cells in zip(block.index, block.to_numpy()):
            lines.append(" & ".join([q, *cells]) + r" \\")
    footnote = rf"\footnotesize {BY_QUARTER_NOTE}"
    lines += [
        r"\bottomrule",
        rf"\multicolumn{{{n_columns}}}{{p{{10cm}}}}{{{footnote}}} \\",
        r"\end{tabular}",
    ]
    return "\n".join(lines) + "\n"


def to_latex(summary):
    """The summary as a LaTeX tabular (booktabs), one column group per K.

    The SE of S12 - S34 is on the line below it, and Beta and Chars, which do
    not depend on K, come last. The note is a file of its own (NAME_note.tex),
    so that the report can set it under the table at the full width.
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
        values, ses = [LABELS.get(model, model)], [""]
        for k in ks:
            if (model, k) not in cells.index:
                values += ["", "", ""]
                ses += ["", "", ""]
                continue
            r = cells.loc[(model, k)]
            has_se = not np.isnan(r["difference_se"])
            values += [
                f"{r['s12_rv']:.3f}",
                f"{r['s34_rv']:.3f}",
                f"{r['difference']:.3f}" if has_se else "",
            ]
            ses += ["", "", f"({r['difference_se']:.3f})" if has_se else ""]
        lines.append(" & ".join(values) + r" \\")
        if any(ses[1:]):
            lines.append(" & ".join(ses) + r" \\[2pt]")
    baselines = summary[summary["model"].isin(["beta", "chars"])]
    if not baselines.empty:
        lines.append(r"\midrule")
        for r in baselines.itertuples():
            label = f"{LABELS.get(r.model, r.model)} ({int(r.n_dimensions)})"
            rest = [""] * (3 * len(ks) - 2)
            values = [label, f"{r.s12_rv:.3f}", f"{r.s34_rv:.3f}", *rest]
            lines.append(" & ".join(values) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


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
    """Write the results, the summary table and the figure."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results.to_parquet(out_dir / f"{NAME}.parquet", index=False)
    summary.to_parquet(out_dir / f"{NAME}_summary.parquet", index=False)
    quarters = sorted(results["quarter"].unique())
    outputs = {
        f"{NAME}.md": to_markdown(summary, results),
        f"{NAME}.tex": to_latex(summary),
        f"{NAME}_note.tex": note(quarters) + "\n",
        f"{NAME}_by_quarter.tex": by_quarter_latex(results),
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
