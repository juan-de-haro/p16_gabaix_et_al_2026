"""Compare final holdings in two clean/s12 directories for the overlapping quarters."""

import argparse
from pathlib import Path

import pandas as pd
import polars as pl

KEY = ["quarter", "investor_id", "permco"]


def compare_quarter(q, archived, current):
    tables = [
        pl.read_parquet(root / q / "holdings_s12.parquet").sort(KEY)
        for root in (archived, current)
    ]
    left, right = tables
    if any(df.select(KEY).n_unique() != len(df) for df in tables):
        raise ValueError(f"{q}: duplicate holdings keys")
    if left.schema != right.schema:
        raise ValueError(f"{q}: holdings schema changed")
    if left.select(KEY).equals(right.select(KEY)):
        removed = added = 0
    else:
        common = left.select(KEY).join(right.select(KEY), on=KEY, how="inner")
        removed, added = len(left) - len(common), len(right) - len(common)
        left, right = (df.join(common, on=KEY, how="semi").sort(KEY) for df in tables)
    differences = {
        col: ~left[col].eq_missing(right[col]) for col in left.columns if col not in KEY
    }
    different = (
        pl.DataFrame(differences).select(pl.any_horizontal(pl.all()).sum()).item()
    )
    return {
        "quarter": q,
        "archived_rows": len(tables[0]),
        "current_rows": len(tables[1]),
        "removed_keys": removed,
        "added_keys": added,
        "changed_common_rows": different,
        "changed_fields": ", ".join(k for k, v in differences.items() if v.any()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archived", type=Path)
    parser.add_argument("current", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    periods = sorted(
        p.parent.name for p in args.archived.glob("*/holdings_s12.parquet")
    )
    if not periods:
        raise ValueError(f"No archived quarters in {args.archived}")
    rows = [compare_quarter(q, args.archived, args.current) for q in periods]
    pd.DataFrame(rows).to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
