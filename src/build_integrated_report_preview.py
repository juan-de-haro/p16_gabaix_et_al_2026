"""Stage verified historical valuation and validation inputs for a report preview.

This opt-in preview combines the historical figures snapshot with committed
S12 and frozen-valuation aggregates. It never writes into the source snapshot
or the project's output folder, and is not a substitute for the release build.
"""

import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

from benchmarks.relative_valuation.convert_legacy_report import convert
from benchmarks.relative_valuation.figure7_report_macros import (
    generate as figure7_macros,
)
from data_comparison.coverage_history import main as coverage_history
from data_comparison.sample_comparison import RULE_TABLES, rules_latex, rules_table
from holdings_pipeline.brookfield_report import paragraph as brookfield_paragraph
from holdings_pipeline.s12_validation_report import render as s12_macros
from plots.frozen_valuation_update import build as frozen_figure
from settings import PERIODS

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build(source, destination):
    """Validate inputs, stage selected outputs, and compile a marked preview."""
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if destination.exists() or destination == source or source in destination.parents:
        raise ValueError("Preview destination must be new and outside the source")
    destination.mkdir(parents=True)
    report_dir = destination / "reports"
    shutil.copytree(ROOT / "reports", report_dir)
    report_tex = report_dir / "report.tex"
    text = report_tex.read_text(encoding="utf-8")
    marker = r"\begin{document}"
    if text.count(marker) != 1:
        raise ValueError("Expected one report document start")
    report_tex.write_text(
        text.replace(
            marker,
            marker
            + "\n"
            + r"\noindent\textbf{DRAFT PREVIEW: incomplete inputs and results.}\par",
            1,
        ),
        encoding="utf-8",
    )
    output = destination / "_output"
    converted = destination / "legacy_conversion"
    convert(source, converted)
    names = (
        "figure05_relative_valuation",
        "figure06_relative_valuation_emb_plus_chars",
    )
    for name in names:
        folder = output / "figures" / name
        folder.mkdir(parents=True)
        shutil.copyfile(converted / f"{name}.pdf", folder / f"{name}.pdf")
    shutil.copyfile(
        converted / "relative_valuation_macros.tex",
        output / "figures" / names[0] / "relative_valuation_macros.tex",
    )

    rv = source / "_data/benchmarks/relative_valuation"
    fig7_source = source / "_output/figures/figure07_relative_valuation_text"
    fig7 = output / "figures/figure07_relative_valuation_text"
    fig7.mkdir(parents=True)
    figure7_inputs = {
        "figure": fig7_source / "figure07_relative_valuation_text.csv",
        "results": rv / "results/text_2022Q4.parquet",
        "split": rv / "split/text_2022Q4.parquet",
        "predictions": rv / "predictions/text_2022Q4.parquet",
        "metadata": rv / "metadata/text_2022Q4.json",
    }
    macros = figure7_macros(**figure7_inputs)
    (fig7 / "figure7_report_macros.tex").write_text(macros, encoding="utf-8")
    figure7_pdf = fig7_source / "figure07_relative_valuation_text.pdf"
    shutil.copyfile(figure7_pdf, fig7 / figure7_pdf.name)

    (output / "s12_validation_macros.tex").write_text(
        s12_macros(ROOT / "design/s12_history/pytest_validation/quarterly_results.csv"),
        encoding="utf-8",
    )
    (output / "brookfield_result.tex").write_text(
        brookfield_paragraph(ROOT / "design/s12_history/brookfield"), encoding="utf-8"
    )
    frozen_figure(
        ROOT / "design/frozen_valuation_update/quarterly_results.csv",
        output / "figures/frozen_valuation_update",
    )
    coverage_history(out_dir=output / "data_comparison")
    rules = rules_table()
    for name, sections in RULE_TABLES.items():
        part = rules.loc[rules["section"].isin(sections)]
        (output / "data_comparison" / f"{name}.tex").write_text(
            rules_latex(part), encoding="utf-8"
        )
    replication, update = PERIODS["replication"], PERIODS["update"]
    period_values = {
        "ReplicationPeriod": "--".join(replication["quarters"]),
        "PaperQuarter": replication["cross_section"],
        "UpdatePeriod": "--".join(update["quarters"]),
        "UpdateQuarter": update["cross_section"],
    }
    (output / "sample_period_macros.tex").write_text(
        "".join(
            f"\\newcommand{{\\{name}}}{{{value}}}\n"
            for name, value in period_values.items()
        ),
        encoding="utf-8",
    )
    build_dir = destination / "build"
    build_dir.mkdir()
    with (build_dir / "preview.log").open("w", encoding="utf-8") as log:
        subprocess.run(
            [
                "latexmk",
                "-xelatex",
                "-interaction=nonstopmode",
                "-halt-on-error",
                "report.tex",
            ],
            cwd=report_dir,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )
    shutil.copyfile(report_dir / "report.pdf", build_dir / "report.pdf")
    receipt = {
        "status": "preview only; full pipeline and missing outputs not validated",
        "figure7_inputs": {name: digest(path) for name, path in figure7_inputs.items()},
        "figure7_pdf_sha256": digest(figure7_pdf),
        "report_sha256": digest(build_dir / "report.pdf"),
        "legacy_receipt": "legacy_conversion/conversion_receipt.json",
        "limitations": [
            "Figure 5–7 PDFs were copied, not independently regenerated.",
            "Other report figures, tables, citations and results may be missing.",
            "The source training runs recorded uncommitted changes.",
            "This preview does not run the full doit pipeline or retrieve data.",
        ],
    }
    (build_dir / "preview_receipt.json").write_text(
        json.dumps(receipt, indent=2) + "\n", encoding="utf-8"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    args = parser.parse_args()
    build(args.source, args.destination)


if __name__ == "__main__":
    main()
