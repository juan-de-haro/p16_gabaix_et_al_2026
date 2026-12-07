"""Pull an annual S12 sample using the Appendix D.1.1 timing rule in WRDS SQL."""

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from holdings_pipeline.pull_crsp import MAPPINGS, mapping_for_year
from holdings_pipeline.pull_s12 import (
    MAX_REPORT_AGE_DAYS,
    cache_lock,
    export_query,
    file_hash,
    wrds_session,
    write_json,
)
from settings import config

RAW = Path(config("DATA_DIR")) / "raw"
COVERAGE = RAW / "s12/source_coverage.json"

SELECTED = """
WITH chosen AS MATERIALIZED (
    SELECT DISTINCT ON (fundno, date_trunc('quarter', rdate))
           fundno, rdate, fdate
    FROM tfn.s12type1
    WHERE rdate BETWEEN %(start)s AND %(end)s
      AND fundno IS NOT NULL AND fdate >= rdate
    ORDER BY fundno, date_trunc('quarter', rdate), rdate DESC, fdate ASC
), codes AS MATERIALIZED (
    SELECT DISTINCT upper(btrim({cusip})) AS cusip
    FROM {table} WHERE {cusip} IS NOT NULL
)
"""
ALL_CANDIDATES = """
 FROM tfn.s12 h
 JOIN chosen USING (fundno, rdate, fdate)
 JOIN codes ON codes.cusip = upper(btrim(h.cusip))
 WHERE h.rdate BETWEEN %(start)s AND %(end)s
"""
QUARTER_END = "(date_trunc('quarter', h.rdate) + interval '3 months')::date - 1"
IN_WINDOW = f"h.rdate >= ({QUARTER_END}) - {MAX_REPORT_AGE_DAYS}"
SOURCE = ALL_CANDIDATES + f" AND {IN_WINDOW}\n"
POSITION_COLUMNS = "SELECT h.fdate,h.rdate,h.fundno,h.cusip,h.shares "

# Count candidates on both sides of the timing screen without transferring the
# excluded positions. Firm counts use date-valid, unambiguous security links.
WINDOW_AUDIT = (
    SELECTED
    + f"""
, candidates AS MATERIALIZED (
    SELECT extract(quarter from h.rdate)::int AS q, h.fundno, h.rdate,
           upper(btrim(h.cusip)) AS cusip, {IN_WINDOW} AS keep
    {ALL_CANDIDATES}
), totals AS (
    SELECT q, count(*) AS rows_before, count(*) FILTER (WHERE keep) AS rows_after,
           count(DISTINCT fundno) AS funds_before,
           count(DISTINCT fundno) FILTER (WHERE keep) AS funds_after
    FROM candidates GROUP BY q
), dated_codes AS MATERIALIZED (
    SELECT DISTINCT q, rdate, cusip, keep FROM candidates
), links AS (
    SELECT d.q, d.keep, (array_agg(n.permco ORDER BY n.namedt DESC))[1] AS permco
    FROM dated_codes d JOIN {{table}} n
      ON upper(btrim(n.{{cusip}})) = d.cusip
     AND d.rdate BETWEEN n.namedt AND n.{{end_date}}
    GROUP BY d.q, d.keep, d.rdate, d.cusip
    HAVING count(DISTINCT n.permno) = 1
), firm_totals AS (
    SELECT q, count(DISTINCT permco) AS firms_before,
           count(DISTINCT permco) FILTER (WHERE keep) AS firms_after
    FROM links GROUP BY q
)
SELECT t.*, coalesce(f.firms_before, 0), coalesce(f.firms_after, 0)
FROM totals t LEFT JOIN firm_totals f USING (q)
"""
)
HEADERS = "SELECT * FROM tfn.s12type1 WHERE rdate BETWEEN %(start)s AND %(end)s"


def source_coverage():
    bounds = {}
    with wrds_session() as conn, conn.cursor() as cur:
        for table, first, last in [
            ("tfn.s12", "rdate", "rdate"),
            ("tfn.s12type1", "rdate", "rdate"),
            ("crspm.msf_v2", "mthcaldt", "mthcaldt"),
            ("crspm.msenames", "namedt", "nameendt"),
            ("crsp.stocknames_v2", "namedt", "nameenddt"),
        ]:
            cur.execute(f"SELECT min({first}), max({last}) FROM {table}")
            a, b = cur.fetchone()
            if a is None or b is None:
                raise ValueError(f"No dated WRDS rows in {table}")
            bounds[table] = [a.isoformat(), b.isoformat()]
    with cache_lock(COVERAGE.parent):
        write_json(COVERAGE, bounds)


def missing_sources(q, bounds, mapping=None):
    table = MAPPINGS[mapping or mapping_for_year(int(q[:4]))][0]
    required = ("tfn.s12", "tfn.s12type1", "crspm.msf_v2", table)
    period = pd.Period(q, freq="Q")
    quarter_end = period.end_time.normalize()
    window_start = quarter_end - pd.Timedelta(days=MAX_REPORT_AGE_DAYS)
    month_start = quarter_end.replace(day=1)
    missing = []
    for name in required:
        if name not in bounds:
            missing.append(name)
            continue
        first, last = map(pd.Timestamp, bounds[name])
        # Monthly data use the last trading date; names must cover calendar-end dates.
        earliest_last = (
            quarter_end
            if name == table
            else (month_start if name == "crspm.msf_v2" else window_start)
        )
        if first > quarter_end or last < earliest_last:
            missing.append(name)
    return missing


def require_coverage(quarters, mapping=None):
    bounds = json.loads(COVERAGE.read_text())
    missing = [
        f"{q}: {', '.join(missing_sources(q, bounds, mapping))}"
        for q in quarters
        if missing_sources(q, bounds, mapping)
    ]
    if missing:
        raise ValueError("Missing WRDS source coverage: " + "; ".join(missing))


def coverage_available(quarters):
    """Reuse a WRDS bounds receipt that already spans the fixed sample."""
    try:
        require_coverage(quarters)
    except (OSError, ValueError, TypeError, KeyError, IndexError):
        return False
    return True


def annual_dir(year):
    return RAW / "s12" / str(year)


def positions_query(mapping):
    table, cusip, end_date, _ = MAPPINGS[mapping]
    return (SELECTED + POSITION_COLUMNS + SOURCE).format(
        table=table, cusip=cusip, end_date=end_date
    )


def verified_year_counts(year, directory, mapping):
    receipt = json.loads((directory / "source_row_counts.json").read_text())
    if (
        receipt["year"] != year
        or receipt["name_source"] != MAPPINGS[mapping][0]
        or receipt["max_report_age_days"] != MAX_REPORT_AGE_DAYS
    ):
        raise ValueError(f"{year}: annual receipt has different selection rules")
    counts = receipt["rows_by_report_quarter"]
    if (
        set(counts) != set("1234")
        or min(counts.values()) <= 0
        or sum(counts.values()) != receipt["total_rows"]
    ):
        raise ValueError(f"{year}: incomplete quarterly WRDS counts")
    if any(receipt["report_window"][q]["after"][0] != counts[q] for q in counts):
        raise ValueError(f"{year}: timing audit and quarterly WRDS counts disagree")
    params = {"start": f"{year}-01-01", "end": f"{year}-12-31"}
    for name, query in (
        ("raw_s12_holdings", positions_query(mapping)),
        ("s12type1", HEADERS),
    ):
        path = directory / f"{name}.parquet"
        meta = json.loads(path.with_suffix(".json").read_text())
        if (
            meta["params"] != params
            or meta["query"] != query
            or file_hash(path) != meta["sha256"]
        ):
            raise ValueError(f"{year}: {name} cache provenance mismatch")
        if name == "raw_s12_holdings" and meta["rows"] != sum(counts.values()):
            raise ValueError(f"{year}: WRDS counts disagree with the position manifest")
    return counts


def year_cache_valid(year):
    try:
        verified_year_counts(year, annual_dir(year), mapping_for_year(year))
        return True
    except (OSError, KeyError, ValueError, TypeError, IndexError):
        return False


def pull_year(year, mapping=None):
    """Download selected positions and reconcile them to an independent SQL count."""
    mapping = mapping or mapping_for_year(year)
    require_coverage([f"{year}Q{i}" for i in range(1, 5)], mapping)
    table, cusip, end_date, _ = MAPPINGS[mapping]
    names = {"table": table, "cusip": cusip, "end_date": end_date}
    params = {"start": f"{year}-01-01", "end": f"{year}-12-31"}
    directory = annual_dir(year)
    with cache_lock(directory):
        _fetch_year(year, mapping, names, params, directory)


def _fetch_year(year, mapping, names, params, directory):
    table = MAPPINGS[mapping][0]
    if (directory / "source_row_counts.json").is_file():
        try:
            verified_year_counts(year, directory, mapping)
        except (OSError, KeyError, ValueError, TypeError, IndexError):
            # Reconcile counts again. The writer also checks each manifest.
            pass
        else:
            print(f"S12 {year}: verified cached positions and headers", flush=True)
            return
    started = time.perf_counter()
    with wrds_session() as connection:
        with connection.cursor() as cursor:
            audit_start = time.perf_counter()
            cursor.execute("SET LOCAL enable_nestloop=off")
            cursor.execute(WINDOW_AUDIT.format(**names), params)
            audit = {
                str(q): {"before": [rb, fb, cb], "after": [ra, fa, ca]}
                for q, rb, ra, fb, fa, cb, ca in cursor.fetchall()
            }
        audit_seconds = time.perf_counter() - audit_start
        counts = {q: entry["after"][0] for q, entry in audit.items()}
        if set(counts) != set("1234") or min(counts.values()) <= 0:
            raise ValueError(f"Incomplete selected S12 data for {year}: {counts}")
        headers = directory / "s12type1.parquet"
        export_query(connection, HEADERS, params, headers)
        target = directory / "raw_s12_holdings.parquet"
        query = positions_query(mapping)
        with connection.cursor() as cursor:
            cursor.execute("SET LOCAL cursor_tuple_fraction=1.0")
            cursor.execute("SET LOCAL enable_nestloop=off")
        previous = (SELECTED + POSITION_COLUMNS + ALL_CANDIDATES).format(**names)
        export_query(connection, query, params, target, previous_queries=(previous,))
        local = (
            pl.scan_parquet(target)
            .group_by(pl.col("rdate").dt.quarter())
            .len()
            .collect()
        )
        if {str(q): n for q, n in local.iter_rows()} != counts:
            raise ValueError(f"Downloaded counts disagree with WRDS for {year}")

    receipt = {
        "year": year,
        "name_source": table,
        "max_report_age_days": MAX_REPORT_AGE_DAYS,
        "report_window": audit,
        "rows_by_report_quarter": counts,
        "total_rows": sum(counts.values()),
    }
    write_json(directory / "source_row_counts.json", receipt)
    print(
        f"S12 {year}: SQL audit {audit_seconds:.1f}s; "
        f"annual pull {time.perf_counter() - started:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--year", type=int, required=True)
    parser.add_argument("--mapping", choices=MAPPINGS)
    args = parser.parse_args()
    # The sample is START_DATE to END_DATE in settings.py, never an argument.
    years = range(config("START_DATE").year, config("END_DATE").year + 1)
    if args.year not in years:
        raise SystemExit(
            f"{args.year} is not a year of the sample ({years[0]}-{years[-1]}), "
            "START_DATE to END_DATE in src/settings.py."
        )
    source_coverage()
    pull_year(args.year, args.mapping)
