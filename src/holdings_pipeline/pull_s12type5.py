"""Layer 1: pull the Thomson Reuters S12 fund-to-manager mapping (S12TYPE5).

S12TYPE5 links each S12 fund (FUNDNO) to the S34 13F manager that files for it
(MGRCOCD, the same code as S34's MGRNO), with one snapshot per file date
(FDATE). The data comparison extension uses it to measure how much the S12 fund
holdings and the S34 manager holdings can overlap.

The table is downloaded as delivered (design/01_data_ingestion.md): the only
restrictions are the file dates and the columns. The snapshots run from the
year before to the year after the paper's cross section
(PAPER_CROSS_SECTION_QUARTER in settings.py), 2021Q1-2023Q4 for 2022Q4, so the
audit can check how stable the links are around that quarter. One file per
snapshot quarter:

    DATA_DIR/raw/s12type5/<YYYYQn>.parquet   fdate, fundno, mgrcocd,
                                              fundname, mgrco

The exploratory audit read the same five columns from tr_mutualfunds.s12type5.
This read tfn.s12type5 instead, for two reasons. The audit joins the mapping to
the S12 holdings on FUNDNO, and those holdings come from tfn (pull_s12.py), so
taking both from the same library keeps them on the same version of the data.

The 2022Q4 snapshot from tfn has the counts the exploratory audit recorded from
tr_mutualfunds: 17,906 funds and 966 managers.

Usage (from the project root):

    uv run python src/holdings_pipeline/pull_s12type5.py
"""

import sys
from pathlib import Path

# settings.py lives in src/, one level up from this folder
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from settings import PAPER_CROSS_SECTION_QUARTER, config

DATA_DIR = Path(config("DATA_DIR"))
RAW_DIR = DATA_DIR / "raw" / "s12type5"
TABLE = "tfn.s12type5"
COLUMNS = ("fdate", "fundno", "mgrcocd", "fundname", "mgrco")


def snapshot_window(quarter=PAPER_CROSS_SECTION_QUARTER):
    """First and last file date of the snapshots: the year before to the year after."""
    year = pd.Period(quarter, freq="Q").year
    return f"{year - 1}-01-01", f"{year + 1}-12-31"


def snapshot_quarters(quarter=PAPER_CROSS_SECTION_QUARTER):
    """Every quarter of the snapshot window, e.g. 2021Q1, ..., 2023Q4."""
    start, end = snapshot_window(quarter)
    return [str(q) for q in pd.period_range(start, end, freq="Q")]


def raw_file(quarter, raw_dir=RAW_DIR):
    """Path of one snapshot, e.g. .../raw/s12type5/2022Q4.parquet."""
    return Path(raw_dir) / f"{pd.Period(quarter, freq='Q')}.parquet"


def query(start, end):
    """SQL for the snapshots with a file date between start and end (inclusive)."""
    return f"""
        SELECT {", ".join(COLUMNS)}
        FROM {TABLE}
        WHERE fdate BETWEEN '{start}' AND '{end}'
        """


def pull_s12type5(db, start, end):
    """Download the mapping snapshots with a file date between start and end."""
    return db.raw_sql(query(start, end), date_cols=["fdate"])


def save_by_quarter(mapping, quarters, raw_dir=RAW_DIR):
    """Write one file per snapshot quarter; stop if a quarter has no snapshot."""
    period = mapping["fdate"].dt.to_period("Q").astype(str)
    missing = [q for q in quarters if not (period == q).any()]
    if missing:
        raise ValueError(f"{TABLE} has no snapshot for {', '.join(missing)}")
    Path(raw_dir).mkdir(parents=True, exist_ok=True)
    for q in quarters:
        mapping[period == q].to_parquet(raw_file(q, raw_dir), index=False)


def load_s12type5(quarter, data_dir=DATA_DIR):
    """Load the mapping snapshot of one quarter."""
    return pd.read_parquet(raw_file(quarter, Path(data_dir) / "raw" / "s12type5"))


if __name__ == "__main__":
    import wrds

    start, end = snapshot_window()
    db = wrds.Connection(wrds_username=config("WRDS_USERNAME"))
    mapping = pull_s12type5(db, start, end)
    db.close()
    save_by_quarter(mapping, snapshot_quarters())
    counts = mapping.groupby("fdate").agg(
        funds=("fundno", "nunique"), managers=("mgrcocd", "nunique")
    )
    print(counts.to_string())
