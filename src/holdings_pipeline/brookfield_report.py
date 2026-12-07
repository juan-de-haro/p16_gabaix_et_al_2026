"""Render the Brookfield S12 sensitivity paragraph from quarterly aggregates."""

import argparse
import csv
import hashlib
import json
import math
from io import StringIO
from pathlib import Path
from statistics import fmean


def paragraph(source):
    """Build a LaTeX paragraph from the checked baseline and exclusion scores."""
    receipt = json.loads((source / "provenance.json").read_text(encoding="utf-8"))
    # Universal newline handling keeps the committed CSV digest stable on Windows.
    text = (source / "quarterly_scores.csv").read_text(encoding="utf-8")
    if (
        hashlib.sha256(text.encode("utf-8")).hexdigest()
        != receipt["score_table_sha256"]
    ):
        raise ValueError("Quarterly scores differ from the archived receipt")
    if (
        receipt["saved_baseline_asset_parquet_sha256"]
        != receipt["replayed_baseline_asset_parquet_sha256"]
    ):
        raise ValueError("Baseline refit does not match the saved asset fingerprint")
    rows = list(csv.DictReader(StringIO(text)))
    expected = [f"{y}Q{q}" for y in range(2023, 2026) for q in range(1, 5)]
    if [row["quarter"] for row in rows] != expected:
        raise ValueError("Expected the twelve quarters of the archived sensitivity run")
    base = 100 * fmean(float(r["baseline_rs_binary_r2"]) for r in rows)
    alt = 100 * fmean(float(r["refit_without_brookfield_rs_binary_r2"]) for r in rows)
    clean = receipt["clean_ownership_pct"]
    training = receipt["training_ownership_pct"]
    if not all(math.isfinite(v) for v in (base, alt, clean, training)):
        raise ValueError("Brookfield inputs contain a nonfinite result")
    return (
        f"Brookfield's measured ownership fell from {clean:.2f}\\% in the clean "
        f"S12 data to {training:.2f}\\% among the funds used to train the "
        f"{receipt['training_quarter']} RS-Binary model. The replay of that model "
        "reproduced the SHA-256 hash of the saved asset file. Removing Brookfield "
        "before preprocessing and retraining, then excluding it from the later "
        f"evaluation quarters, changed mean held-out valuation $R^2$ from "
        f"{base:.2f}\\% to {alt:.2f}\\% ({alt - base:+.2f} percentage points across "
        f"the {len(rows)} quarters). This measures the influence of this company "
        "on this model. The original fit recorded uncommitted changes, so the "
        "matching saved artifacts establish provenance for this replay only.\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = paragraph(args.source)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(result, encoding="utf-8", newline="\n")
