"""Reconcile final S12 holdings before and after the five-day report window."""

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from holdings_pipeline.pull_s12 import MAX_REPORT_AGE_DAYS
from holdings_pipeline.s12_history import quarter_result

KEYS = ["investor_id", "permco"]
COMPANY_TOTALS = {"ownership_total_s12", "ownership_flag"}
EXCEPTION_FIELDS = (
    "quarter",
    "name_source",
    "permco",
    "company",
    "status",
    "ownership_pct_before",
    "ownership_pct_after",
    "funds_before",
    "funds_after",
)


def compare_quarter(quarter, before, after, reports, source):
    """Compare one quarter using the same mapping on both sides."""
    new_path = after / quarter / "holdings_s12.parquet"
    old, new = [
        pl.read_parquet(p).sort(KEYS)
        for p in (before / quarter / new_path.name, new_path)
    ]
    if old.schema != new.schema or any(
        df.select(KEYS).n_unique() != len(df) for df in (old, new)
    ):
        raise ValueError(f"{quarter}: schema mismatch or duplicate fund-company keys")
    age = (pl.col("quarter") - pl.col("rdate")).dt.total_days()
    recent = age.is_between(0, MAX_REPORT_AGE_DAYS)
    kept, removed = old.filter(recent), old.filter(~recent)
    invariant = [col for col in old.columns if col not in COMPANY_TOTALS]
    if len(kept) + len(removed) != len(old) or not kept.select(invariant).equals(
        new.select(invariant)
    ):
        raise ValueError(f"{quarter}: a retained holding or its value differs")
    report_path = reports / quarter / "validation.json"
    coverage, checks = quarter_result(quarter, new_path, report_path)
    summary = json.loads(report_path.read_text(encoding="utf-8"))["summary"]
    if summary.get("name_source", "crspm.msenames") != source:
        raise ValueError(f"{quarter}: mapping disagrees with the validation report")
    funds = [df["investor_id"].n_unique() for df in (old, new, removed)]
    usd = [math.fsum(df["dollar_holding"].to_numpy()) for df in (old, new, removed)]
    if funds[0] != funds[1] + funds[2] or abs(usd[0] - usd[1] - usd[2]) > 0.01:
        raise ValueError(f"{quarter}: fund counts or dollar amounts do not reconcile")
    flag_sets = [
        set(df.filter(pl.col("ownership_flag"))["permco"].unique()) for df in (old, new)
    ]
    if flag_sets[1] - flag_sets[0]:
        raise ValueError(f"{quarter}: removing positions introduced an ownership flag")
    row = dict(
        quarter=quarter,
        name_source=source,
        funds_before=funds[0],
        funds_after=funds[1],
        funds_removed=funds[2],
        positions_before=len(old),
        positions_after=len(new),
        positions_removed=len(removed),
        holdings_usd_before=f"{usd[0]:.2f}",
        holdings_usd_after=f"{usd[1]:.2f}",
        holdings_usd_removed=f"{usd[2]:.2f}",
        holdings_pct_removed=f"{100 * usd[2] / usd[0]:.4f}",
        firms_before=old["permco"].n_unique(),
        firms_after=coverage["firms"],
        max_retained_age_days=new.select(age.max()).item(),
        checks_passed=coverage["checks_passed"],
        checks_run=coverage["checks_run"],
        ownership_flags_before=len(flag_sets[0]),
        ownership_flags_after=len(flag_sets[1]),
    )
    exceptions = []
    if flag_sets[0]:
        names = pl.read_parquet(before / quarter / "firm_names_s12.parquet")
        for permco in sorted(flag_sets[0]):
            a, b = [df.filter(pl.col("permco") == permco) for df in (old, new)]
            status = (
                "Still above 100%" if permco in flag_sets[1] else "Now at or below 100%"
            )
            exceptions.append(
                dict(
                    quarter=quarter,
                    name_source=source,
                    permco=permco,
                    company=names.filter(pl.col("permco") == permco)["name"].item(),
                    status=status if len(b) else "Firm fully excluded",
                    ownership_pct_before=100 * a["ownership_total_s12"][0],
                    ownership_pct_after=100 * b["ownership_total_s12"][0]
                    if len(b)
                    else None,
                    funds_before=len(a),
                    funds_after=len(b),
                )
            )
    return row, {"quarter": quarter, "name_source": source, **checks}, exceptions


def write_csv(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--panel",
        nargs=6,
        action="append",
        required=True,
        metavar=(
            "FIRST_YEAR",
            "LAST_YEAR",
            "NAME_SOURCE",
            "BEFORE",
            "AFTER",
            "REPORTS",
        ),
        help="Repeat for separately stored years or mapping sources.",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    results = {}
    for first, last, source, before, after, reports in args.panel:
        if int(first) > int(last):
            parser.error("FIRST_YEAR must precede or equal LAST_YEAR")
        for year in range(int(first), int(last) + 1):
            for i in range(1, 5):
                quarter = f"{year}Q{i}"
                if quarter in results:
                    parser.error(f"Duplicate quarter: {quarter}")
                results[quarter] = compare_quarter(
                    quarter, Path(before), Path(after), Path(reports), source
                )
    rows, checks, flags = zip(*(results[q] for q in sorted(results)))
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "quarterly_comparison.csv", rows, rows[0])
    write_csv(args.output / "validation_by_quarter.csv", checks, checks[0])
    write_csv(
        args.output / "ownership_exceptions.csv",
        [flag for group in flags for flag in group],
        EXCEPTION_FIELDS,
    )


if __name__ == "__main__":
    main()
