"""Generate report macros from checked Figures 5 and 6 and their metadata.

Example: python -m benchmarks.relative_valuation.report_macros --figure5 PATH
--figure6 PATH --summary PATH --metadata PATH --output PATH. The parent should
input the resulting file before the relative valuation section. The figure
CSVs and metadata must come from the same run; the final build must also depend
on the corresponding source results and figure PDFs.
"""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import pandas as pd


def rows(path):
    with Path(path).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def generate(figure5, figure6, summary, metadata):
    """Reject inconsistent windows or findings before emitting LaTeX."""
    five, six = rows(figure5), rows(figure6)
    meta = json.loads(Path(metadata).read_text(encoding="utf-8"))
    digest = hashlib.sha256(Path(summary).read_bytes()).hexdigest()
    if digest != meta["outputs"]["results"]["sha256"]:
        raise ValueError("Summary parquet hash disagrees with metadata")
    summary_rows = pd.read_parquet(summary).to_dict("records")
    quarters = meta["windows"]["replication"]
    if not quarters:
        raise ValueError("The replication window is empty")
    for row in five + six:
        if (
            row["window"],
            row["first_quarter"],
            row["last_quarter"],
            int(row["n_quarters"]),
        ) != ("replication", quarters[0], quarters[-1], len(quarters)):
            raise ValueError("Figure window disagrees with metadata")

    def get(table, model, spec, k):
        matches = [
            r
            for r in table
            if r["model"] == model and r["spec"] == spec and int(r["n_dimensions"]) == k
        ]
        if len(matches) != 1:
            raise ValueError(f"Expected one {model}/{spec}/K={k} row")
        value = float(matches[0]["rv"])
        if not math.isfinite(value):
            raise ValueError("Non-finite score")
        return value

    for row in five + six:
        matches = [
            s
            for s in summary_rows
            if s["window"] == row["window"]
            and s["model"] == row["model"]
            and s["spec"] == row["spec"]
            and int(s["n_dimensions"]) == int(row["n_dimensions"])
        ]
        if len(matches) != 1 or not math.isclose(
            float(row["rv"]), float(matches[0]["rv"]), rel_tol=1e-10, abs_tol=1e-12
        ):
            raise ValueError("Figure score disagrees with the summary")

    variants = ("rs_binary", "rs_ranks", "rs_l_0", "rs_l_min", "rs_l")
    for model in variants:
        base = get(five, model, "embeddings", 4)
        large = get(five, model, "embeddings", 10)
        same = get(six, model, "embeddings", 10)
        plus = get(six, model, "plus_chars", 10)
        if not (large > base and plus > same and abs(large - same) < 1e-10):
            raise ValueError(f"Report findings do not hold for {model}")
    omitted = meta["left_out"]["replication"]
    if not all(
        any(
            r["model"] == "word2vec"
            and r["n_dimensions"] == k
            and r["n_quarters_scored"] == 0
            for r in omitted
        )
        for k in (4, 10)
    ):
        raise ValueError("Word2Vec omission statement needs review")
    values = {
        "RVWindow": f"{quarters[0]}--{quarters[-1]}",
        "RVQuarterCount": str(len(quarters)),
        "RVCharsScore": f"{get(five, 'chars', 'embeddings', 4):.3f}",
        "RVMinBaseScore": f"{get(five, 'rs_l_min', 'embeddings', 4):.3f}",
        "RVMinLargeScore": f"{get(five, 'rs_l_min', 'embeddings', 10):.3f}",
        "RVMinPlusScore": f"{get(six, 'rs_l_min', 'plus_chars', 10):.3f}",
    }
    return "".join(
        f"\\newcommand{{\\{name}}}{{{value}}}\n" for name, value in values.items()
    )


def main():
    """Read the run's outputs and write a LaTeX macro file."""
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("figure5", "figure6", "summary", "metadata", "output"):
        parser.add_argument(f"--{option}", required=True)
    args = parser.parse_args()
    result = generate(args.figure5, args.figure6, args.summary, args.metadata)
    Path(args.output).write_text(result, encoding="utf-8")


if __name__ == "__main__":
    main()
