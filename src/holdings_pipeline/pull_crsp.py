"""Pull the CRSP tables that the holdings pipeline reads, independently of S12.

Outputs, in DATA_DIR/raw/crsp/:

    msf_v2/<year>.parquet        monthly prices, shares outstanding, cumulative
                                 split factors and share-type fields
    names/msenames.parquet       CUSIP history used for report years through 2024
    names/stocknames_v2.parquet  CUSIP history used for report years from 2025
    cache.json                   WRDS date bounds of these tables and the files
                                 written

The monthly files start in the first sample year and run through the later of
the last sample year and the last year CRSP covers. clean_s12.py takes the
split factor of each S12 position in the month of its file date (FDATE), which
can fall after the sample ends, so the months after the sample are needed too.
No S12 table is read here.

Usage, from the project root (or `uv run doit crsp`):

    uv run python src/holdings_pipeline/pull_crsp.py
"""

import argparse
import json
import sys
from datetime import date
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from holdings_pipeline.pull_s12 import (
    cache_lock,
    export_query,
    file_hash,
    wrds_session,
    write_json,
)
from settings import config

RAW_CRSP = Path(config("DATA_DIR")) / "raw" / "crsp"
MANIFEST = RAW_CRSP / "cache.json"
MONTHLY_TABLE = "crspm.msf_v2"
MONTHLY = """SELECT permno, permco, mthcaldt, mthprc, mthprcdt, shrout,
       mthcumfacshr, mthret, cusip, issuernm, securitytype, securitysubtype,
       sharetype, usincflg, issuertype, primaryexch, tradingstatusflg, conditionaltype
FROM crspm.msf_v2 WHERE mthcaldt BETWEEN %(start)s AND %(end)s"""

# Name history tables: (WRDS table, CUSIP column, name end-date column, extra
# columns). crspm.msenames ends in December 2024, so 2025 uses stocknames_v2.
MAPPINGS = {
    "msenames": ("crspm.msenames", "ncusip", "nameendt", "comnam, shrcd, exchcd"),
    "stocknames_v2": (
        "crsp.stocknames_v2",
        "cusip",
        "nameenddt",
        "sharetype, securitytype, securitysubtype, issuertype, primaryexch",
    ),
}


def mapping_for_year(year):
    """Name history table used to link the S12 reports of one year."""
    return "stocknames_v2" if year >= 2025 else "msenames"


def names_path(mapping):
    # S34 keeps its own projection at raw/crsp/stocknames_v2.parquet.
    return RAW_CRSP / "names" / f"{mapping}.parquet"


def monthly_path(year):
    return RAW_CRSP / "msf_v2" / f"{year}.parquet"


def sample_mappings(first_year, last_year):
    return {mapping_for_year(y) for y in range(first_year, last_year + 1)}


def source_bounds(connection, mappings):
    """First and last dates of the monthly file and the requested name tables."""
    tables = [(MONTHLY_TABLE, "mthcaldt", "mthcaldt")] + [
        (MAPPINGS[m][0], "namedt", MAPPINGS[m][2]) for m in sorted(mappings)
    ]
    bounds = {}
    with connection.cursor() as cursor:
        for table, first, last in tables:
            cursor.execute(f"SELECT min({first}), max({last}) FROM {table}")
            low, high = cursor.fetchone()
            if low is None or high is None:
                raise ValueError(f"No dated WRDS rows in {table}")
            bounds[table] = [low.isoformat(), high.isoformat()]
    connection.rollback()
    return bounds


def monthly_years(first_year, last_year, monthly_end):
    """Sample years plus every later year CRSP covers, for split factors."""
    return range(first_year, max(last_year, monthly_end.year) + 1)


def pull(first=None, end=None, mapping=None):
    """Cache the CRSP name histories and monthly files for the sample."""
    with cache_lock(RAW_CRSP):
        _pull(first, end, mapping)


def _pull(first, end, mapping):
    first = first or config("START_DATE").date()
    end = end or config("END_DATE").date()
    mappings = {mapping} if mapping else sample_mappings(first.year, end.year)
    with wrds_session() as conn:
        bounds = source_bounds(conn, mappings)
        for name in sorted(mappings):
            table, cusip, end_date, attributes = MAPPINGS[name]
            sql = (
                f"SELECT permno, permco, {cusip} AS ncusip, namedt, "
                f"{end_date} AS nameendt, {attributes} FROM {table}"
            )
            path = names_path(name)
            expected = min(end, date.fromisoformat(bounds[table][1]))
            refresh = (
                path.exists()
                and pl.scan_parquet(path)
                .select(pl.col("nameendt").max())
                .collect()
                .item()
                < expected
            )
            export_query(conn, sql, {}, path, force=refresh)
        # Keep past monthly partitions when the sample end moves forward.
        monthly_end = date.fromisoformat(bounds[MONTHLY_TABLE][1])
        for year in monthly_years(first.year, end.year, monthly_end):
            params = dict(start=f"{year}-01-01", end=f"{year}-12-31")
            path = monthly_path(year)
            through = min(date(year, 12, 31), monthly_end)
            refresh = False
            if path.exists():
                last = (
                    pl.scan_parquet(path)
                    .select(pl.col("mthcaldt").max())
                    .collect()
                    .item()
                )
                refresh = not last or (last.year, last.month) < (
                    through.year,
                    through.month,
                )
            export_query(conn, MONTHLY, params, path, force=refresh)

    files = sorted((RAW_CRSP / "msf_v2").glob("*.parquet"))
    write_json(
        MANIFEST,
        {
            "source_bounds": bounds,
            "names": sorted(m for m in MAPPINGS if names_path(m).is_file()),
            "months": {f.name: f.stat().st_size for f in files},
        },
    )


def files_present():
    """The manifest lists every file the sample needs and each matches its hash."""
    try:
        info = json.loads(MANIFEST.read_text())
        years = range(config("START_DATE").year, config("END_DATE").year + 1)
        mappings = sample_mappings(years[0], years[-1])
        if not mappings <= set(info["names"]):
            return False
        months = info["months"]
        if any(f"{y}.parquet" not in months for y in years):
            return False
        files = [RAW_CRSP / "msf_v2" / name for name in months] + [
            names_path(m) for m in mappings
        ]
        for path in files:
            meta = json.loads(path.with_suffix(".json").read_text())
            if (
                path.stat().st_size != meta["bytes"]
                or file_hash(path) != meta["sha256"]
            ):
                return False
        return True
    except (OSError, KeyError, ValueError, TypeError, IndexError):
        return False


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mapping", choices=MAPPINGS)
    args = parser.parse_args()
    pull(mapping=args.mapping)
