"""Layer 1: pull Thomson Reuters 13F holdings (S34) and supporting CRSP tables.

Downloads the source tables as delivered, without filters, merges, or new
columns (design/01_data_ingestion.md). The only restrictions are the report
date and the requested columns. All processing happens in clean_s34.py, which
reads these tables only through the load_ functions below.

For each report date (rdate), in DATA_DIR/raw/s34/<YYYYQn>/:
    s34type1.parquet  every vintage (fdate) of every manager report with this
                      rdate: mgrno, mgrname, typecode, fdate, rdate
    s34type3.parquet  the holdings of those report vintages: mgrno, fdate,
                      cusip, shares
    msf_v2.parquet    CRSP monthly prices, cumulative split factors, and
                      primary exchanges for the rdate month and every fdate
                      month of those reports
Once for all quarters:
    DATA_DIR/raw/crsp/stocknames_v2.parquet  CRSP security names, CUSIPs,
                      and security attributes with their date ranges

TR carries reports forward for several quarters, so a manager-rdate pair can
appear under several fdates; keeping all of them here lets the cleaning step
choose the vintage.

The quarters are those of the sample, START_DATE to END_DATE in settings.py, as
for S12. doit runs one task per quarter (s34_pull:<YYYYQn>) and one for the
names (s34_pull:names), so it downloads only what is missing or out of date.

Usage (from the project root), outside doit:

    uv run python src/holdings_pipeline/pull_s34.py --names
    uv run python src/holdings_pipeline/pull_s34.py --quarter 2022Q4
    uv run python src/holdings_pipeline/pull_s34.py           # every sample quarter

--quarter accepts only quarters of the sample. To pull another range, such as
the full history behind design/s34_history/, change START_DATE and END_DATE in
settings.py. CRSP currently ends in 2025-12.
"""

import argparse
import sys
from pathlib import Path

# settings.py lives in src/, one level up from this folder
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from settings import config

DATA_DIR = Path(config("DATA_DIR"))
RAW_DIR = DATA_DIR / "raw" / "s34"
NAMES_PATH = DATA_DIR / "raw" / "crsp" / "stocknames_v2.parquet"
RAW_TABLES = ("s34type1", "s34type3", "msf_v2")


def sample_quarters(start=None, end=None):
    """Full quarters from start to end, by default START_DATE to END_DATE in
    settings.py, as labels such as '2022Q4'."""
    start = pd.Timestamp(config("START_DATE") if start is None else start)
    end = pd.Timestamp(config("END_DATE") if end is None else end)
    return [
        str(p)
        for p in pd.period_range(start, end, freq="Q")
        if p.start_time >= start and p.end_time.normalize() <= end
    ]


def quarter_rdate(quarter):
    """Report date of a quarter label: '2022Q4' -> '2022-12-31'."""
    return f"{pd.Period(quarter, freq='Q').end_time:%Y-%m-%d}"


def add_quarter_args(parser):
    """The --quarter option, shared with clean_s34.py and s34_history.py."""
    parser.add_argument(
        "--quarter",
        action="append",
        help="A quarter of the sample, such as 2022Q4; repeatable.",
    )


def quarters_from_args(args):
    """--quarter if given, else every sample quarter.

    The sample is fixed in settings.py, so a quarter outside it is an error.
    """
    sample = sample_quarters()
    if not args.quarter:
        return sample
    quarters = [str(pd.Period(q, freq="Q")) for q in args.quarter]
    outside = [q for q in quarters if q not in sample]
    if outside:
        raise SystemExit(
            f"{', '.join(outside)} not in the sample ({sample[0]} to {sample[-1]}). "
            "The sample is START_DATE to END_DATE in src/settings.py."
        )
    return quarters


def raw_quarter_dir(rdate, raw_dir=RAW_DIR):
    """Raw folder for one report date, e.g. .../raw/s34/2022Q4."""
    return Path(raw_dir) / str(pd.Period(rdate, freq="Q"))


def raw_file(rdate, table, raw_dir=RAW_DIR):
    """Path of one raw table: s34type1, s34type3, or msf_v2."""
    if table not in RAW_TABLES:
        raise ValueError(f"Unknown raw S34 table: {table}")
    return raw_quarter_dir(rdate, raw_dir) / f"{table}.parquet"


def pull_names(db):
    """CRSP stock names: one row per security and name-history interval."""
    return db.raw_sql(
        """
        SELECT permno, permco, cusip, hdrcusip, namedt, nameenddt, sharetype,
               securitytype, securitysubtype, usincflg, issuertype
        FROM crsp.stocknames_v2
        """,
        date_cols=["namedt", "nameenddt"],
    )


def pull_quarter(db, rdate):
    """Raw S34 and CRSP tables for one report date."""
    type1 = db.raw_sql(
        f"""
        SELECT mgrno, mgrname, typecode, fdate, rdate
        FROM tr_13f.s34type1 WHERE rdate = '{rdate}'
        """,
        date_cols=["fdate", "rdate"],
    )
    # The join only restricts type3 to the report vintages of this rdate
    type3 = db.raw_sql(
        f"""
        SELECT h.mgrno, h.fdate, h.cusip, h.shares
        FROM tr_13f.s34type3 AS h
        INNER JOIN (
            SELECT DISTINCT mgrno, fdate
            FROM tr_13f.s34type1 WHERE rdate = '{rdate}'
        ) AS m ON h.mgrno = m.mgrno AND h.fdate = m.fdate
        """,
        date_cols=["fdate"],
    )
    months = {pd.Timestamp(rdate).strftime("%Y%m")}
    months |= set(type1["fdate"].dt.strftime("%Y%m"))
    msf = db.raw_sql(
        f"""
        SELECT permno, yyyymm, mthprc, mthcumfacshr, primaryexch
        FROM crsp.msf_v2 WHERE yyyymm IN ({", ".join(sorted(months))})
        """
    )
    return {"s34type1": type1, "s34type3": type3, "msf_v2": msf}


def pull_s34(db, quarters, raw_dir=RAW_DIR):
    """Download and save the raw tables for each report date."""
    for q in quarters:
        tables = pull_quarter(db, q)
        raw_quarter_dir(q, raw_dir).mkdir(parents=True, exist_ok=True)
        for name, frame in tables.items():
            frame.to_parquet(raw_file(q, name, raw_dir), index=False)
        print(q, {name: len(frame) for name, frame in tables.items()})


def load_raw_s34(rdate, table, data_dir=DATA_DIR):
    """Load one raw table for one report date."""
    return pd.read_parquet(raw_file(rdate, table, Path(data_dir) / "raw" / "s34"))


def load_crsp_names(data_dir=DATA_DIR):
    return pd.read_parquet(Path(data_dir) / "raw" / "crsp" / "stocknames_v2.parquet")


def main(argv=None, connect=None):
    """Download the CRSP names (--names) or the raw tables of some quarters."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--names", action="store_true", help="Download only the CRSP names table."
    )
    add_quarter_args(parser)
    args = parser.parse_args(argv)
    # Check the quarters before connecting to WRDS.
    rdates = [] if args.names else [quarter_rdate(q) for q in quarters_from_args(args)]
    if connect is None:
        import wrds

        def connect():
            return wrds.Connection(wrds_username=config("WRDS_USERNAME"))

    db = connect()
    if args.names:
        NAMES_PATH.parent.mkdir(parents=True, exist_ok=True)
        pull_names(db).to_parquet(NAMES_PATH, index=False)
    else:
        pull_s34(db, rdates, raw_dir=RAW_DIR)
    db.close()


if __name__ == "__main__":
    main()
