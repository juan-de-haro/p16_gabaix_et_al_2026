"""Build the JKP firm tables from raw JKP data.

Only aggregates JKP from PERMNO to PERMCO (step 5 of
design/02_data_processing.md). No firms are dropped and nothing is winsorized
here: the firm universe filters run in layer 3 (design/03_preprocessing.md) and
the characteristic winsorizing (Appendix D.1.2) in layer 4.

Aggregation from PERMNO to PERMCO:
    me              sum over PERMNOs (equals JKP me_company and CRSP mthcap)
    be              book_equity counted once per gvkey, then summed over gvkeys
                    (Berkshire A/B share one gvkey; Liberty Media tracking
                    stocks have separate gvkeys)
    log_be_me       recomputed as log(be) - log(me), not JKP be_me, because
                    JKP be_me divides a tracking stock's book equity by the
                    whole company's market equity
    other ratios    market-equity weighted average over PERMNOs
    size_grp        the largest JKP size group among the firm's PERMNOs, so
                    "keep firms with at least one small-or-larger stock" is
                    size_grp in {small, large, mega}
    log_be          missing when be <= 0 (so log_be_me is missing too)

Kept as is, for the preprocessed layer: micro/nano firms, firms with
non-positive book equity, firms with missing characteristics, and the raw
(unwinsorized) characteristics.

Units: me and be are in millions of USD.

Outputs (Parquet, in DATA_DIR/clean/jkp/):
    firm_quarterly_jkp.parquet       quarter x permco, all aggregated firms
    firm_quarterly_jkp_full.parquet  quarter x permco, 153 characteristics, same
                                     firms as firm_quarterly_jkp
    filter_log_jkp.parquet           quarter, step, n_obs, n_investors, n_firms
                                     (only the PERMCO aggregation step)

The names carry "_jkp" because these are the JKP source tables. The final
firm_quarterly of design/02 is built in the preprocessed layer.

Usage (after pull_jkp.py):

    uv run python src/holdings_pipeline/clean_jkp.py
"""

import sys
from pathlib import Path

# settings.py lives in src/, one level up from this folder
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from holdings_pipeline.pull_jkp import load_chars153, load_jkp_full_raw, load_jkp_raw
from settings import config

DATA_DIR = Path(config("DATA_DIR"))
CLEAN_DIR = DATA_DIR / "clean" / "jkp"
FQ_PATH = CLEAN_DIR / "firm_quarterly_jkp.parquet"
FULL_PATH = CLEAN_DIR / "firm_quarterly_jkp_full.parquet"
LOG_PATH = CLEAN_DIR / "filter_log_jkp.parquet"

CHARS = ["at_gr1", "gp_at", "div_at", "ret_12_1", "beta_60m"]
SIZE_ORDER = {"nano": 0, "micro": 1, "small": 2, "large": 3, "mega": 4}


def _me_weighted_mean(df, keys, cols):
    """Market-equity weighted mean of cols within keys, ignoring missing values."""
    x, w = {}, {}
    for c in cols:
        ok = df[c].notna() & df["me"].notna()
        x[c] = (df[c] * df["me"]).where(ok)
        w[c] = df["me"].where(ok)
    xs = pd.concat([df[keys], pd.DataFrame(x)], axis=1).groupby(keys).sum(min_count=1)
    ws = pd.concat([df[keys], pd.DataFrame(w)], axis=1).groupby(keys).sum(min_count=1)
    return xs / ws


def build_firm_quarterly(jkp):
    """Aggregate JKP to PERMCO, keeping every firm and the raw characteristics.

    Returns (firm_quarterly, filter_log).
    """
    keys = ["eom", "permco"]

    me = jkp.groupby(keys)["me"].sum(min_count=1)
    be = (
        jkp.drop_duplicates(subset=keys + ["gvkey"])
        .groupby(keys)["book_equity"]
        .sum(min_count=1)
    )
    wavg = _me_weighted_mean(jkp, keys, CHARS)

    rev = {v: k for k, v in SIZE_ORDER.items()}
    r = jkp["size_grp"].map(SIZE_ORDER)
    size_grp = r.groupby([jkp[k] for k in keys]).max().map(rev)

    firm = (
        pd.concat({"me": me, "be": be, "size_grp": size_grp}, axis=1)
        .join(wavg)
        .reset_index()
    )
    firm["permco"] = firm["permco"].astype(int)
    firm["log_me"] = np.log(firm["me"])
    firm["log_be"] = np.log(firm["be"].where(firm["be"] > 0))
    firm["log_be_me"] = firm["log_be"] - firm["log_me"]

    log = (
        firm.groupby("eom")
        .size()
        .rename("n_firms")
        .reset_index()
        .rename(columns={"eom": "quarter"})
        .assign(step="5a_aggregate_permco")
    )
    log["n_obs"] = log["n_firms"]
    log["n_investors"] = np.nan
    log = log[["quarter", "step", "n_obs", "n_investors", "n_firms"]]

    firm = firm.rename(columns={"eom": "quarter"})
    cols_out = [
        "quarter",
        "permco",
        "me",
        "log_me",
        "be",
        "log_be",
        "log_be_me",
        "at_gr1",
        "gp_at",
        "ret_12_1",
        "div_at",
        "beta_60m",
        "size_grp",
    ]
    return firm[cols_out].reset_index(drop=True), log


def build_jkp_full(df, universe, chars153):
    """Aggregate the 153 characteristics to PERMCO for the firms in universe."""
    keys = ["eom", "permco"]
    ratio_chars = [c for c in chars153 if c != "market_equity"]

    out = _me_weighted_mean(df, keys, ratio_chars)
    out["market_equity"] = df.groupby(keys)["market_equity"].sum(min_count=1)
    out = out.reset_index().rename(columns={"eom": "quarter"})
    out["permco"] = out["permco"].astype(int)

    out = out.merge(universe[["quarter", "permco"]], on=["quarter", "permco"])
    return out[["quarter", "permco"] + chars153]


def load_firm_quarterly_jkp(data_dir=DATA_DIR):
    return pd.read_parquet(
        Path(data_dir) / "clean" / "jkp" / "firm_quarterly_jkp.parquet"
    )


def load_firm_quarterly_jkp_full(data_dir=DATA_DIR):
    path = Path(data_dir) / "clean" / "jkp" / "firm_quarterly_jkp_full.parquet"
    return pd.read_parquet(path)


def load_filter_log_jkp(data_dir=DATA_DIR):
    return pd.read_parquet(Path(data_dir) / "clean" / "jkp" / "filter_log_jkp.parquet")


if __name__ == "__main__":
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    fq, log = build_firm_quarterly(load_jkp_raw())
    fq.to_parquet(FQ_PATH, index=False)
    log.to_parquet(LOG_PATH, index=False)
    print("firm_quarterly_jkp:", fq.shape)

    chars153 = load_chars153()
    raw = load_jkp_full_raw()
    full = pd.concat(
        [build_jkp_full(g, fq, chars153) for _, g in raw.groupby(raw["eom"].dt.year)],
        ignore_index=True,
    )
    full.to_parquet(FULL_PATH, index=False)
    print("firm_quarterly_jkp_full:", full.shape)
