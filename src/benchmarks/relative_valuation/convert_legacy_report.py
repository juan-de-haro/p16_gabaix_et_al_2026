"""Convert a verified historical paper-window snapshot to the report schema.

This copies only the historical replication outputs into a new directory. It
does not create update results or change any scores. The source metadata's
original code and input records are retained, and a separate receipt identifies
the original and converted files. The original files are never modified.
"""

import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path

import pandas as pd

from benchmarks.relative_valuation.report_macros import generate
from chart_html import write_chart_html


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def convert(source, destination):
    """Validate a legacy snapshot and write an isolated, labelled conversion."""
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if destination == source or source in destination.parents or destination.exists():
        raise ValueError("Destination must be a new directory outside the source")
    summary_dir = source / "_data/benchmarks/relative_valuation/summary"
    summary, metadata = summary_dir / "results.parquet", summary_dir / "metadata.json"
    fig_dir = source / "_output/figures"
    names = (
        "figure05_relative_valuation",
        "figure06_relative_valuation_emb_plus_chars",
    )
    files = {name: fig_dir / name / f"{name}.csv" for name in names}
    meta = json.loads(metadata.read_text(encoding="utf-8"))
    if sha256(summary) != meta["outputs"]["results"]["sha256"]:
        raise ValueError("Legacy metadata does not match its summary hash")
    quarters = meta["windows"]["paper"]
    expected = [f"{year}Q{q}" for year in range(2005, 2023) for q in range(1, 5)]
    if quarters != expected:
        raise ValueError("Legacy paper window is not the complete 2005Q1–2022Q4")
    table = pd.read_parquet(summary)
    table = table.loc[table["window"].eq("paper")].copy()
    if table.empty:
        raise ValueError("Legacy summary has no paper window")
    table["window"] = "replication"
    for name, path in files.items():
        fig = pd.read_csv(path)
        if fig.empty or not fig["window"].eq("paper").all():
            raise ValueError(f"{name} is not exclusively the legacy paper window")

    destination.mkdir(parents=True)
    try:
        converted_summary = destination / "results.parquet"
        table.to_parquet(converted_summary, index=False)
        converted_figures = []
        for name, path in files.items():
            out = destination / f"{name}.csv"
            with path.open(newline="", encoding="utf-8") as original:
                reader = csv.DictReader(original)
                with out.open("w", newline="", encoding="utf-8") as converted:
                    writer = csv.DictWriter(converted, fieldnames=reader.fieldnames)
                    writer.writeheader()
                    for row in reader:
                        row["window"] = "replication"
                        writer.writerow(row)
            converted_figures.append(out)
            for extension in (".pdf", ".png"):
                shutil.copyfile(
                    path.with_suffix(extension), destination / f"{name}{extension}"
                )
            write_chart_html(destination / f"{name}.png")
        meta["windows"] = {"replication": quarters}
        meta["left_out"] = {"replication": meta["left_out"]["paper"]}
        meta["outputs"]["results"]["file"] = "results.parquet"
        meta["outputs"]["results"]["sha256"] = sha256(converted_summary)
        converted_meta = destination / "metadata.json"
        converted_meta.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        macros = generate(*converted_figures, converted_summary, converted_meta)
        (destination / "relative_valuation_macros.tex").write_text(
            macros, encoding="utf-8"
        )
        inputs = [
            summary,
            metadata,
            *files.values(),
            *(p.with_suffix(ext) for p in files.values() for ext in (".pdf", ".png")),
        ]
        receipt = {
            "description": (
                "Legacy paper window renamed replication; scores unchanged; "
                "no update results generated."
            ),
            "source_files": {str(p.relative_to(source)): sha256(p) for p in inputs},
            "output_files": {p.name: sha256(p) for p in sorted(destination.iterdir())},
            "original_code": meta.get("code"),
        }
        (destination / "conversion_receipt.json").write_text(
            json.dumps(receipt, indent=2) + "\n", encoding="utf-8"
        )
    except Exception:
        shutil.rmtree(destination)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    args = parser.parse_args()
    convert(args.source, args.destination)


if __name__ == "__main__":
    main()
