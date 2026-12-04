"""Build firm_monthly: the monthly return and market cap of every CRSP firm.

Layer 2 (design/02_data_processing.md, "firm_monthly"). Reads the raw CRSP
monthly files of the sample years, DATA_DIR/raw/crsp/msf_v2/<year>.parquet
(written by pull_crsp.py), and writes one table of every month x firm:

    DATA_DIR/clean/crsp/firm_monthly.parquet

    month                 month-end date
    permco                firm
    ret                   monthly total return of the firm: the mean of the
                          mthret of its securities, weighted by each one's
                          market cap at the end of the previous month (the
                          current month's for a security with no previous one)
    me                    market cap at the month end, millions of USD, summed
                          over the securities
    n_securities          securities of the firm in the month
    n_return_securities   securities with a return, the ones ret averages

Securities: the CRSP common stocks of clean_s12.py (`common_stock_mask`:
EQTY, COM, NS shares of CORP or ACOR issuers listed on NYSE, NYSE American or
Nasdaq), the same securities the holdings were linked to. In the CRSP v2
(CIZ) files, `mthret` already includes the delisting return in a security's
last month, so no delisting adjustment is made here.

The table keeps every firm, not only the quarterly universe: the return
comovement benchmark (layer 4) selects the firms of the universe of quarter
t - 1 for its returns in quarter t. A firm with no return in a month (`ret`
missing) is kept, with `n_return_securities` = 0.

Usage, from the project root (or `uv run doit firm_monthly`):

    uv run python src/holdings_pipeline/clean_firm_monthly.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from holdings_pipeline.clean_s12 import common_stock_mask
from holdings_pipeline.pull_crsp import monthly_path
from settings import config

DATA_DIR = Path(config("DATA_DIR"))
OUT_PATH = DATA_DIR / "clean" / "crsp" / "firm_monthly.parquet"
COLUMNS = [
    "permno",
    "permco",
    "mthcaldt",
    "mthprc",
    "shrout",
    "mthret",
    "securitytype",
    "securitysubtype",
    "sharetype",
    "issuertype",
    "primaryexch",
]


def sample_years():
    return range(config("START_DATE").year, config("END_DATE").year + 1)


def load_monthly(years, path_of=monthly_path):
    """The raw CRSP monthly rows of the years, with the columns used here."""
    paths = [path_of(year) for year in years]
    missing = [str(p) for p in paths if not Path(p).exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing raw CRSP monthly files: {missing}. Run `uv run doit crsp`."
        )
    return pd.concat(
        [pd.read_parquet(p, columns=COLUMNS) for p in paths], ignore_index=True
    )


def security_months(monthly):
    """Common stock security-months with market cap and the previous month's."""
    frame = monthly.loc[common_stock_mask(monthly)].copy()
    for column in ("mthprc", "shrout", "mthret"):
        frame[column] = pd.to_numeric(frame[column], errors="raise")
    frame["month"] = pd.to_datetime(frame["mthcaldt"]) + pd.offsets.MonthEnd(0)
    if frame.duplicated(["permno", "month"]).any():
        raise ValueError("CRSP has more than one row for a security-month")
    # shrout is in thousands of shares: me in millions of USD, as in JKP.
    frame["me"] = frame["mthprc"].abs() * frame["shrout"] / 1000
    frame.loc[~(np.isfinite(frame["me"]) & frame["me"].gt(0)), "me"] = np.nan
    frame = frame.sort_values(["permno", "month"])
    previous = frame.groupby("permno")["month"].shift()
    lagged = frame.groupby("permno")["me"].shift()
    # The previous row is the previous month only if no month is skipped.
    consecutive = previous.eq(frame["month"] - pd.offsets.MonthEnd(1))
    frame["lag_me"] = lagged.where(consecutive)
    frame["weight"] = frame["lag_me"].fillna(frame["me"])
    return frame[["month", "permno", "permco", "mthret", "me", "weight"]]


def firm_months(securities):
    """Aggregate the security-months to firm-months (permco)."""
    frame = securities.copy()
    ok = frame["mthret"].notna() & frame["weight"].gt(0)
    frame["w"] = frame["weight"].where(ok, 0.0)
    frame["wr"] = (frame["mthret"] * frame["w"]).where(ok, 0.0)
    frame["has_ret"] = ok.astype(int)
    firm = frame.groupby(["month", "permco"], as_index=False).agg(
        wr=("wr", "sum"),
        w=("w", "sum"),
        me=("me", lambda s: s.sum(min_count=1)),
        n_securities=("permno", "size"),
        n_return_securities=("has_ret", "sum"),
    )
    firm["ret"] = (firm["wr"] / firm["w"]).where(firm["w"] > 0)
    firm["permco"] = firm["permco"].astype("int64")
    columns = ["month", "permco", "ret", "me", "n_securities", "n_return_securities"]
    return firm[columns].sort_values(["month", "permco"]).reset_index(drop=True)


def check(firm):
    if firm.duplicated(["month", "permco"]).any():
        raise ValueError("(month, permco) is not unique")
    finite = firm["ret"].dropna()
    if not np.isfinite(finite).all() or (finite < -1).any():
        raise ValueError("A firm return is not finite or is below -100%")


def build(years=None, path_of=monthly_path):
    monthly = load_monthly(sample_years() if years is None else years, path_of)
    firm = firm_months(security_months(monthly))
    check(firm)
    return firm


def run(out_path=OUT_PATH):
    firm = build()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    firm.to_parquet(out_path, index=False)
    return firm


if __name__ == "__main__":
    firm = run()
    print(
        f"firm_monthly: {len(firm):,} firm-months, {firm['permco'].nunique():,} "
        f"firms, {firm['month'].min():%Y-%m} to {firm['month'].max():%Y-%m}, "
        f"{firm['ret'].isna().sum():,} without a return"
    )
