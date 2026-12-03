"""Apply the paper's common sample filters to the clean tables, one quarter at a time.

The preprocessed layer sits between the clean tables and the model and
benchmark inputs. It applies only the filters that every model and benchmark
shares (Gabaix, Koijen, Richmond and Yogo, Appendix D.1.2-D.1.3, p. 63):

    1. Firm universe: keep firms with at least one small-cap-or-larger stock,
       positive (non-missing) book equity, and no missing characteristics
       (D.1.2).
    2. Drop investors with a single holding above 75% of the portfolio (D.1.3),
       measured on the portfolio restricted to the firm universe of step 1.
       Applied once, before step 3.
    3. Keep investors with at least 20 firms and firms with at least 20
       investors, iterating until nothing changes (D.1.3).
    4. Recompute portfolio weights on the remaining portfolio.
    5. Restrict the firm and investor tables to the final universe, so that
       every table of a quarter has exactly the same firms and investors.

Not done here, because only some models or benchmarks use them: centering and
winsorizing log dollar holdings (only the RS-L recommender systems), and
winsorizing firm characteristics (only the benchmarks). Characteristics are
written unwinsorized. Train/test splits are also made downstream.

Inputs are the clean S12 tables in DATA_DIR/clean/s12/YYYYQn/ and the JKP firm
tables in DATA_DIR/clean/jkp/. Outputs, one Parquet file per quarter:

    DATA_DIR/preprocessed/holdings/YYYYQn.parquet
    DATA_DIR/preprocessed/investors/YYYYQn.parquet
    DATA_DIR/preprocessed/firm_quarterly/YYYYQn.parquet
    DATA_DIR/preprocessed/firm_quarterly_jkp_full/YYYYQn.parquet
    DATA_DIR/preprocessed/firm_names/YYYYQn.parquet
    DATA_DIR/preprocessed/filter_log/YYYYQn.parquet

Usage, from the project root (default: every quarter with S12 and JKP inputs):

    uv run python src/holdings_pipeline/preprocess.py
    uv run python src/holdings_pipeline/preprocess.py --quarter 2022Q4
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from settings import config

DATA_DIR = Path(config("DATA_DIR"))
CLEAN_DIR = DATA_DIR / "clean"
OUT_DIR = DATA_DIR / "preprocessed"

FIRM_CHARS = [
    "me",
    "be",
    "log_be_me",
    "at_gr1",
    "gp_at",
    "ret_12_1",
    "div_at",
    "beta_60m",
]
KEEP_SIZE = ["small", "large", "mega"]
MAX_WEIGHT = 0.75
MIN_DEGREE = 20
TABLES = (
    "holdings",
    "investors",
    "firm_quarterly",
    "firm_quarterly_jkp_full",
    "firm_names",
    "filter_log",
)
LOG_COLUMNS = ["quarter", "step", "n_obs", "n_investors", "n_firms"]


def quarter_end(quarter):
    """Quarter-end date of a quarter label such as '2022Q4'."""
    return pd.Period(quarter, freq="Q").end_time.normalize()


def _log_holdings(step, holdings, end):
    return {
        "quarter": end,
        "step": step,
        "n_obs": len(holdings),
        "n_investors": holdings["investor_id"].nunique(),
        "n_firms": holdings["permco"].nunique(),
    }


def _log_firms(step, firms, end):
    return {
        "quarter": end,
        "step": step,
        "n_obs": len(firms),
        "n_investors": np.nan,
        "n_firms": firms["permco"].nunique(),
    }


def firm_universe(firms, end):
    """Apply the D.1.2 firm screens. Returns (eligible firms, log rows)."""
    log = [_log_firms("1a_firms_all", firms, end)]
    f = firms[firms["size_grp"].isin(KEEP_SIZE)]
    log.append(_log_firms("1b_firms_drop_micro_nano", f, end))
    f = f[f["be"] > 0]
    log.append(_log_firms("1c_firms_drop_nonpositive_or_missing_be", f, end))
    f = f.dropna(subset=FIRM_CHARS)
    log.append(_log_firms("1d_firms_drop_missing_chars", f, end))
    return f, log


def portfolio_weights(holdings):
    """Dollar holding divided by the investor's total dollar holdings."""
    total = holdings.groupby("investor_id")["dollar_holding"].transform("sum")
    return holdings["dollar_holding"] / total


def drop_concentrated(holdings, max_weight=MAX_WEIGHT):
    """Drop investors whose largest position exceeds max_weight of the portfolio."""
    largest = portfolio_weights(holdings).groupby(holdings["investor_id"]).max()
    keep = largest.index[largest <= max_weight]
    return holdings[holdings["investor_id"].isin(keep)]


def degree_filter(holdings, min_degree=MIN_DEGREE):
    """Iterate the investor and firm minimum-degree screens until convergence.

    Returns (holdings, number of passes, including the final unchanged pass).
    """
    h = holdings
    passes = 0
    while True:
        passes += 1
        before = len(h)
        h = h[h.groupby("investor_id")["permco"].transform("size") >= min_degree]
        h = h[h.groupby("permco")["investor_id"].transform("size") >= min_degree]
        if len(h) == before:
            return h, passes


def preprocess_quarter(
    holdings,
    investors,
    firms,
    firms_full,
    firm_names,
    quarter,
    max_weight=MAX_WEIGHT,
    min_degree=MIN_DEGREE,
):
    """Build the aligned preprocessed tables of one quarter.

    holdings, investors and firm_names are the clean tables of the quarter;
    firms and firms_full are the JKP tables (any quarters; this one is used).
    max_weight=None skips the concentration rule. Returns a dict of tables.
    """
    end = quarter_end(quarter)
    for name, frame in {"holdings": holdings, "investors": investors}.items():
        if not frame["quarter"].eq(end).all():
            raise ValueError(f"{name} must contain only {quarter}")

    firms_q = firms[firms["quarter"] == end]
    if firms_q.empty:
        raise ValueError(f"The JKP firm table has no rows for {quarter}")
    eligible, log = firm_universe(firms_q, end)

    h = holdings
    log.append(_log_holdings("2a_holdings_clean", h, end))
    h = h[h["permco"].isin(eligible["permco"])]
    log.append(_log_holdings("2b_holdings_in_firm_universe", h, end))
    if max_weight is not None:
        h = drop_concentrated(h, max_weight)
    log.append(_log_holdings("2c_holdings_drop_concentrated", h, end))
    h, _ = degree_filter(h, min_degree)
    log.append(_log_holdings("2d_holdings_min_degree", h, end))
    if h.empty:
        raise ValueError(f"No holdings remain in {quarter} after the filters")

    h = h.copy()
    h["portfolio_weight"] = portfolio_weights(h)
    h = h.sort_values(["investor_id", "permco"]).reset_index(drop=True)

    permcos = pd.Index(h["permco"].unique())
    ids = pd.Index(h["investor_id"].unique())

    inv = investors[investors["investor_id"].isin(ids)].copy()
    totals = h.groupby("investor_id").agg(
        n_holdings=("permco", "size"), aum=("dollar_holding", "sum")
    )
    inv["n_holdings"] = inv["investor_id"].map(totals["n_holdings"])
    inv["aum"] = inv["investor_id"].map(totals["aum"])

    def restrict(frame):
        out = frame[frame["permco"].isin(permcos)].copy()
        out["permco"] = out["permco"].astype("int64")
        return out.sort_values("permco").reset_index(drop=True)

    tables = {
        "holdings": h,
        "investors": inv.sort_values("investor_id").reset_index(drop=True),
        "firm_quarterly": restrict(eligible),
        "firm_quarterly_jkp_full": restrict(firms_full[firms_full["quarter"] == end]),
        "firm_names": restrict(firm_names),
        "filter_log": pd.DataFrame(log, columns=LOG_COLUMNS),
    }
    check_alignment(tables)
    return tables


def check_alignment(tables):
    """Every table of the quarter has exactly the same firms and investors."""
    firms = set(tables["holdings"]["permco"])
    for name in ("firm_quarterly", "firm_quarterly_jkp_full", "firm_names"):
        frame = tables[name]
        if frame["permco"].duplicated().any():
            raise ValueError(f"{name} has duplicate permco")
        if set(frame["permco"]) != firms:
            raise ValueError(f"{name} does not have the same firms as holdings")
    investors = tables["investors"]["investor_id"]
    if investors.duplicated().any():
        raise ValueError("investors has duplicate investor_id")
    if set(investors) != set(tables["holdings"]["investor_id"]):
        raise ValueError("investors does not have the same investors as holdings")


def load_quarter(quarter, clean_dir=CLEAN_DIR):
    """Read the clean inputs of one quarter."""
    s12 = Path(clean_dir) / "s12" / quarter
    jkp = Path(clean_dir) / "jkp"
    return {
        "holdings": pd.read_parquet(s12 / "holdings_s12.parquet"),
        "investors": pd.read_parquet(s12 / "investors_s12.parquet"),
        "firm_names": pd.read_parquet(s12 / "firm_names_s12.parquet"),
        "firms": pd.read_parquet(jkp / "firm_quarterly_jkp.parquet"),
        "firms_full": pd.read_parquet(jkp / "firm_quarterly_jkp_full.parquet"),
    }


def available_quarters(clean_dir=CLEAN_DIR):
    """Quarters that have clean S12 holdings and JKP firm data."""
    s12 = sorted(
        p.parent.name for p in Path(clean_dir).glob("s12/*/holdings_s12.parquet")
    )
    jkp = Path(clean_dir) / "jkp" / "firm_quarterly_jkp.parquet"
    if not jkp.exists():
        return []
    have = set(pd.read_parquet(jkp, columns=["quarter"])["quarter"])
    return [q for q in s12 if quarter_end(q) in have]


def save_quarter(tables, quarter, out_dir=OUT_DIR):
    for name in TABLES:
        path = Path(out_dir) / name / f"{quarter}.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        tables[name].to_parquet(path, index=False)


def run(quarter, out_dir=OUT_DIR):
    inputs = load_quarter(quarter)
    tables = preprocess_quarter(quarter=quarter, **inputs)
    save_quarter(tables, quarter, out_dir)
    return tables


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--quarter",
        action="append",
        help="Quarter such as 2022Q4; repeat for several. Default: all available.",
    )
    args = parser.parse_args()
    quarters = args.quarter or available_quarters()
    if not quarters:
        raise SystemExit("No quarter has both clean S12 holdings and JKP firm data.")
    for q in quarters:
        log = run(q)["filter_log"].set_index("step")
        print(f"{q}:")
        print(log[["n_obs", "n_investors", "n_firms"]].to_string())
