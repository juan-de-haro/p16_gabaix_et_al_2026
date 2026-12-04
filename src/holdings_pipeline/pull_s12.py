"""Cache unmodified S12 reports and the CRSP inputs needed to value them.

The sample is selected on RDATE, not FDATE. All available vintages of those
reports are retained. Selection of the first vintage belongs to clean_s12.py.
PostgreSQL server-side cursors keep the download's memory use bounded.

This module also holds the WRDS helpers that s12_extract.py and pull_crsp.py
share: the streaming Parquet writer, the connection slots and the cache locks.
"""

import argparse
import hashlib
import json
import sqlite3
import sys
import time
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import psycopg2
import pyarrow as pa
import pyarrow.parquet as pq

from settings import config

MAX_REPORT_AGE_DAYS = 5


def sample_dates(start=None, end=None):
    start = pd.Timestamp(start if start is not None else config("START_DATE"))
    end = pd.Timestamp(end if end is not None else config("END_DATE"))
    if start > end:
        raise ValueError("The start date must not be after the end date.")
    return start, end


def raw_directory(start=None, end=None, data_dir=None):
    start, end = sample_dates(start, end)
    tag = f"{start:%Y%m%d}_{end:%Y%m%d}"
    return Path(data_dir or config("DATA_DIR")) / "raw" / "s12" / tag


def load_raw_table(name, start=None, end=None, data_dir=None, filters=None):
    allowed = {"s12_holdings", "crsp_monthly", "crsp_names"}
    if name not in allowed:
        raise ValueError(f"Unknown S12 input: {name}")
    return pd.read_parquet(
        raw_directory(start, end, data_dir) / f"raw_{name}.parquet",
        filters=filters,
    )


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def arrow_type(column):
    """Preserve PostgreSQL values, including exact decimals and date types."""
    types = {
        16: pa.bool_(),
        20: pa.int64(),
        21: pa.int16(),
        23: pa.int32(),
        700: pa.float32(),
        701: pa.float64(),
        1082: pa.date32(),
        1114: pa.timestamp("us"),
        1184: pa.timestamp("us", tz="UTC"),
        18: pa.string(),
        19: pa.string(),
        25: pa.string(),
        1042: pa.string(),
        1043: pa.string(),
    }
    if column.type_code == 1700:
        return pa.decimal128(column.precision or 38, column.scale or 0)
    if column.type_code not in types:
        raise TypeError(
            f"Unsupported PostgreSQL type {column.type_code}: {column.name}"
        )
    return types[column.type_code]


def export_query(
    connection, query, params, target, force=False, *, previous_queries=()
):
    """Atomically stream one source query to Parquet with a provenance sidecar."""
    target = Path(target)
    manifest_path = target.with_suffix(".json")
    if target.exists() and manifest_path.exists() and not force:
        metadata = json.loads(manifest_path.read_text(encoding="utf-8"))
        same_query = metadata["query"] == query and metadata["params"] == params
        if same_query and metadata["sha256"] == file_hash(target):
            print(f"Cached {target.name}: {metadata['rows']:,} rows", flush=True)
            return metadata
        known_previous = (
            metadata["query"] in previous_queries and metadata["params"] == params
        )
        if not (same_query or known_previous):
            raise ValueError(
                f"Cache provenance mismatch for {target}; use a separate data root."
            )
        # Re-fetch interrupted files and known prior query versions from WRDS.
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".parquet.part")
    rows_written = 0
    writer = None
    fetch_time = arrow_time = parquet_time = 0.0
    started = perf_counter()
    try:
        with connection.cursor(name="s12_export") as cursor:
            cursor.itersize = 100_000
            now = perf_counter()
            cursor.execute(query, params)
            fetch_time += perf_counter() - now
            while True:
                now = perf_counter()
                rows = cursor.fetchmany(100_000)
                fetch_time += perf_counter() - now
                if writer is None:
                    schema = pa.schema(
                        [
                            pa.field(column.name, arrow_type(column))
                            for column in cursor.description
                        ]
                    )
                    writer = pq.ParquetWriter(temporary, schema, compression="zstd")
                if not rows:
                    break
                now = perf_counter()
                arrays = [
                    pa.array(values, type=field.type)
                    for values, field in zip(zip(*rows), schema)
                ]
                batch = pa.Table.from_arrays(arrays, schema=schema)
                arrow_time += perf_counter() - now
                now = perf_counter()
                writer.write_table(batch)
                parquet_time += perf_counter() - now
                rows_written += len(rows)
                print(f"{target.name}: {rows_written:,} rows", flush=True)
        writer.close()
        writer = None
        temporary.replace(target)
    finally:
        if writer is not None:
            writer.close()
        if temporary.exists():
            temporary.unlink()
        connection.rollback()
    metadata = {
        "query": query,
        "params": params,
        "rows": rows_written,
        "columns": schema.names,
        "sha256": file_hash(target),
        "bytes": target.stat().st_size,
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "timing_seconds": {
            "execute_fetch": fetch_time,
            "arrow": arrow_time,
            "parquet": parquet_time,
            "wall": perf_counter() - started,
        },
        "selection": "See the recorded SQL and bound parameters for source selection.",
    }
    part_manifest = manifest_path.with_suffix(".json.part")
    part_manifest.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    part_manifest.replace(manifest_path)
    return metadata


def connect_wrds():
    # pgpass is used by libpq; passwords are never put in code or manifests.
    return psycopg2.connect(
        host="wrds-pgdata.wharton.upenn.edu",
        port=9737,
        dbname="wrds",
        user=config("WRDS_USERNAME"),
        sslmode="require",
        connect_timeout=30,
        application_name="p16_s12_pull",
        options="-c default_transaction_read_only=on -c statement_timeout=600000",
    )


CONNECTION_DIRECTORY = Path(config("DATA_DIR")) / "raw" / ".wrds_connections"


@contextmanager
def wrds_session():
    """Limit simultaneous WRDS connections across doit workers sharing a data root."""
    locks = CONNECTION_DIRECTORY
    locks.mkdir(parents=True, exist_ok=True)
    while True:
        for slot in range(3):
            with closing(sqlite3.connect(locks / f"{slot}.sqlite", timeout=0)) as lock:
                try:
                    lock.execute("BEGIN EXCLUSIVE")
                except sqlite3.OperationalError as exc:
                    if exc.sqlite_errorcode not in (
                        sqlite3.SQLITE_BUSY,
                        sqlite3.SQLITE_LOCKED,
                    ):
                        raise
                    continue
                with closing(connect_wrds()) as connection:
                    yield connection
                return
        time.sleep(0.5)


@contextmanager
def cache_lock(directory):
    """Lock one cache across writers, including recovery after interruption."""
    directory.mkdir(parents=True, exist_ok=True)
    with closing(
        sqlite3.connect(directory / ".cache_lock.sqlite", timeout=1800)
    ) as lock:
        lock.execute("BEGIN EXCLUSIVE")
        yield


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and json.loads(path.read_text()) == value:
        return
    tmp = path.with_suffix(".json.part")
    tmp.write_text(json.dumps(value, indent=2), encoding="utf-8")
    tmp.replace(path)


def pull(start=None, end=None, force=False, *, count_year=False):
    """Cache source tables and optionally return independent quarterly row counts."""
    start, end = sample_dates(start, end)
    if count_year and (
        start.year != end.year
        or (start.month, start.day, end.month, end.day) != (1, 1, 12, 31)
    ):
        raise ValueError("Source count receipts require one complete calendar year.")
    directory = raw_directory(start, end)
    params = {"start": start.date().isoformat(), "end": end.date().isoformat()}
    connection = connect_wrds()
    try:
        receipt = None
        if count_year:
            with connection.cursor() as cursor:
                cursor.execute(
                    """SELECT extract(quarter FROM rdate)::int, count(*)
                       FROM tfn.s12 WHERE rdate BETWEEN %(start)s AND %(end)s
                       GROUP BY 1 ORDER BY 1""",
                    params,
                )
                counts = {str(q): n for q, n in cursor.fetchall()}
            connection.rollback()
            if set(counts) != set("1234"):
                raise ValueError(f"Incomplete WRDS quarter counts for {start.year}")
            receipt = {
                "year": start.year,
                "rows_by_report_quarter": counts,
                "total_rows": sum(counts.values()),
            }
        export_query(
            connection,
            """
            SELECT fdate, rdate, fundno, fundname, cusip, shares, country, ioc
            FROM tfn.s12
            WHERE rdate BETWEEN %(start)s AND %(end)s
        """,
            params,
            directory / "raw_s12_holdings.parquet",
            force,
        )
        # A report can be repeated in later FDATE vintages. Fetch split factors
        # through the last vintage without dropping those raw observations.
        with connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT min(fdate), max(fdate) FROM tfn.s12type1
                WHERE rdate BETWEEN %(start)s AND %(end)s
            """,
                params,
            )
            first_vintage, last_vintage = cursor.fetchone()
        connection.rollback()
        if first_vintage is None:
            raise ValueError("No S12 reports exist for the requested date range.")
        crsp_params = {
            "start": min(start.date(), first_vintage).isoformat(),
            "end": max(end.date(), last_vintage).isoformat(),
        }
        export_query(
            connection,
            """
            SELECT permno, permco, mthcaldt, mthprc, mthprcdt, shrout,
                   mthcumfacshr, mthret, cusip, issuernm, securitytype,
                   securitysubtype, sharetype, usincflg, issuertype,
                   primaryexch, tradingstatusflg, conditionaltype
            FROM crspm.msf_v2
            WHERE mthcaldt BETWEEN %(start)s AND %(end)s
        """,
            crsp_params,
            directory / "raw_crsp_monthly.parquet",
            force,
        )
        export_query(
            connection,
            """
            SELECT permno, permco, ncusip, namedt, nameendt, comnam, shrcd, exchcd
            FROM crspm.msenames
            WHERE nameendt >= %(start)s AND namedt <= %(end)s
        """,
            crsp_params,
            directory / "raw_crsp_names.parquet",
            force,
        )
    finally:
        connection.close()
    print(f"Raw inputs saved to {directory}", flush=True)
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start-date")
    parser.add_argument("--end-date")
    parser.add_argument("--force", action="store_true")
    arguments = parser.parse_args()
    pull(arguments.start_date, arguments.end_date, arguments.force)
