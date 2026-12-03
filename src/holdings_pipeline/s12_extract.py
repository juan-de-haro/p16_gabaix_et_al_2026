"""Pull an annual S12 sample using the Appendix D.1.1 timing rule in WRDS SQL."""

import argparse
import json
import sys
from contextlib import closing
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from holdings_pipeline.pull_s12 import MAX_REPORT_AGE_DAYS, connect_wrds, export_query
from settings import config

RAW = Path(config("DATA_DIR")) / "raw"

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
MONTHLY = """SELECT permno, permco, mthcaldt, mthprc, mthprcdt, shrout,
       mthcumfacshr, mthret, cusip, issuernm, securitytype, securitysubtype,
       sharetype, usincflg, issuertype, primaryexch, tradingstatusflg, conditionaltype
FROM crspm.msf_v2 WHERE mthcaldt BETWEEN %(start)s AND %(end)s"""

MAPPINGS = {
    "msenames": ("crspm.msenames", "ncusip", "nameendt", "comnam, shrcd, exchcd"),
    "stocknames_v2": (
        "crsp.stocknames_v2",
        "cusip",
        "nameenddt",
        "sharetype, securitytype, securitysubtype, issuertype, primaryexch",
    ),
}


def annual_dir(year):
    return RAW / "s12" / str(year)


def pull_year(year, mapping):
    """Download selected positions and reconcile them to an independent SQL count."""
    table, cusip, end_date, attributes = MAPPINGS[mapping]
    names = {"table": table, "cusip": cusip, "end_date": end_date}
    params = {"start": f"{year}-01-01", "end": f"{year}-12-31"}
    directory = annual_dir(year)
    with closing(connect_wrds()) as connection:
        with connection.cursor() as cursor:
            cursor.execute(f"SELECT min(namedt), max({end_date}) FROM {table}")
            first, last = cursor.fetchone()
            if (
                not first
                or first.isoformat() > params["start"]
                or last.isoformat() < params["end"]
            ):
                raise ValueError(f"{table} does not cover {year}: {first} to {last}")
            cursor.execute("SET LOCAL enable_nestloop=off")
            cursor.execute(WINDOW_AUDIT.format(**names), params)
            audit = {
                str(q): {"before": [rb, fb, cb], "after": [ra, fa, ca]}
                for q, rb, ra, fb, fa, cb, ca in cursor.fetchall()
            }
        counts = {q: entry["after"][0] for q, entry in audit.items()}
        if set(counts) != set("1234") or min(counts.values()) <= 0:
            raise ValueError(f"Incomplete selected S12 data for {year}: {counts}")
        headers = directory / "s12type1.parquet"
        export_query(connection, HEADERS, params, headers)
        target = directory / "raw_s12_holdings.parquet"
        query = (SELECTED + POSITION_COLUMNS + SOURCE).format(**names)
        with connection.cursor() as cursor:
            cursor.execute("SET LOCAL cursor_tuple_fraction=1.0")
            cursor.execute("SET LOCAL enable_nestloop=off")
        export_query(connection, query, params, target)
        local = (
            pl.scan_parquet(target)
            .group_by(pl.col("rdate").dt.quarter())
            .len()
            .collect()
        )
        if {str(q): n for q, n in local.iter_rows()} != counts:
            raise ValueError(f"Downloaded counts disagree with WRDS for {year}")

        names_sql = (
            f"SELECT permno, permco, {cusip} AS ncusip, namedt, "
            f"{end_date} AS nameendt, {attributes} FROM {table}"
        )
        export_query(connection, names_sql, {}, RAW / "crsp" / f"{mapping}.parquet")
        # A report's earliest eligible vintage can fall in a later calendar year.
        last_vintage = (
            pl.scan_parquet(headers).select(pl.col("fdate").max()).collect().item()
        )
        for market_year in range(year, max(year, last_vintage.year) + 1):
            months = {"start": f"{market_year}-01-01", "end": f"{market_year}-12-31"}
            export_query(
                connection,
                MONTHLY,
                months,
                RAW / "crsp/msf_v2" / f"{market_year}.parquet",
            )

    receipt = {
        "year": year,
        "name_source": table,
        "max_report_age_days": MAX_REPORT_AGE_DAYS,
        "report_window": audit,
        "rows_by_report_quarter": counts,
        "total_rows": sum(counts.values()),
    }
    target = directory / "source_row_counts.json"
    temp = target.with_suffix(".json.part")
    temp.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    temp.replace(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--year", type=int, required=True)
    parser.add_argument("--mapping", choices=MAPPINGS, default="msenames")
    args = parser.parse_args()
    pull_year(args.year, args.mapping)
