"""Summarize the clean S34 data quarter by quarter, as s12_history.py does for S12.

For every sample quarter (START_DATE to END_DATE in settings.py), reads the
filter log and the holdings that clean_s34.py saved and writes one row to
OUTPUT_DIR/s34_history/quarterly_coverage.csv:

    quarter                 YYYYQn
    managers_reported       13F managers with a report (its first vintage)
    holdings_reported       their positions with positive shares
    cusip_match_pct         percent of those positions linked to one CRSP security
    managers                managers left after cleaning
    firms                   firms (PERMCO) they hold
    manager_firm_positions  manager x firm positions
    holdings_usd            total dollar value of those positions

The pipeline builds the sample quarters only. design/s34_history/ keeps the same
table for the full history, 2005Q1-2025Q4, with how it was made.

Usage (from the project root):

    uv run python src/holdings_pipeline/s34_history.py
    uv run python src/holdings_pipeline/s34_history.py \\
        --out design/s34_history/quarterly_coverage.csv

The second command writes the full-history table when the sample in
settings.py is 2005Q1-2025Q4.
"""

import argparse
import sys
from pathlib import Path

# settings.py lives in src/, one level up from this folder
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from holdings_pipeline.clean_s34 import quarter_file
from holdings_pipeline.pull_s34 import (
    add_quarter_args,
    quarter_rdate,
    quarters_from_args,
    sample_quarters,
)
from settings import config

DATA_DIR = Path(config("DATA_DIR"))
OUT_DIR = Path(config("OUTPUT_DIR")) / "s34_history"
OUTPUT_FILE = "quarterly_coverage.csv"
COLUMNS = [
    "quarter",
    "managers_reported",
    "holdings_reported",
    "cusip_match_pct",
    "managers",
    "firms",
    "manager_firm_positions",
    "holdings_usd",
]


def quarter_row(quarter, data_dir=DATA_DIR):
    """The summary row of one quarter, from its saved filter log and holdings."""
    rdate = quarter_rdate(quarter)
    s34_dir = Path(data_dir) / "clean" / "s34"
    log = pd.read_parquet(quarter_file(rdate, "log", s34_dir)).set_index("step")
    value = pd.read_parquet(
        quarter_file(rdate, "holdings", s34_dir), columns=["dollar_holding"]
    )["dollar_holding"].sum()
    reported = log.loc["1_download"]
    matched = log.loc["2_match_cusip"]
    final = log.loc["5_aggregate_permco"]
    return {
        "quarter": str(pd.Period(quarter, freq="Q")),
        "managers_reported": int(reported["n_investors"]),
        "holdings_reported": int(reported["n_obs"]),
        "cusip_match_pct": round(100 * matched["n_obs"] / reported["n_obs"], 2),
        "managers": int(final["n_investors"]),
        "firms": int(final["n_firms"]),
        "manager_firm_positions": int(final["n_obs"]),
        "holdings_usd": round(float(value), 2),
    }


def summarize(quarters=None, data_dir=DATA_DIR):
    """One row per quarter, by default the sample quarters."""
    quarters = sample_quarters() if quarters is None else quarters
    return pd.DataFrame([quarter_row(q, data_dir) for q in quarters], columns=COLUMNS)


def main(argv=None, data_dir=DATA_DIR):
    """Write the summary of some quarters (by default the sample) to a CSV file."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    add_quarter_args(parser)
    parser.add_argument("--out", help=f"CSV path (default: {OUT_DIR / OUTPUT_FILE}).")
    args = parser.parse_args(argv)
    table = summarize(quarters_from_args(args), data_dir)
    path = Path(args.out) if args.out else OUT_DIR / OUTPUT_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
