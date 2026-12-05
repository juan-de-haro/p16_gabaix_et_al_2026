"""Layer 3 for S34: apply the common sample filters to the clean S34 tables.

preprocess.py builds the common sample from S12. The data comparison extension
also needs the same sample built from S34 alone, so that the embedding and
benchmark code can run on S12 and on S34 separately. This module passes the
clean S34 tables of one quarter to preprocess.preprocess_quarter, unchanged, and
writes the same six tables to a parallel folder:

    DATA_DIR/preprocessed_s34/<table>/<YYYYQn>.parquet
        holdings, investors, firm_quarterly, firm_quarterly_jkp_full,
        firm_names, filter_log

It builds only the paper's cross section (PAPER_CROSS_SECTION_QUARTER, 2022Q4),
the one quarter the S34 pull downloads. Two inputs differ from S12:

- log_h, the log dollar holding, is added to the holdings: the S12 cleaning
  writes it, the S34 cleaning does not, and the RS embeddings need it.
- S34 has no firm names (pull_s34.py does not download them), so firm_names
  lists the firms of the quarter with an empty name. The text embeddings use
  the S12 names.

Usage (from the project root):

    uv run python src/holdings_pipeline/preprocess_s34.py
"""

import sys
from pathlib import Path

# settings.py lives in src/, one level up from this folder
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from holdings_pipeline.preprocess import (
    MIN_DEGREE,
    preprocess_quarter,
    quarter_end,
    save_quarter,
)
from settings import PAPER_CROSS_SECTION_QUARTER, config

DATA_DIR = Path(config("DATA_DIR"))
OUT_DIR = DATA_DIR / "preprocessed_s34"
QUARTER = str(pd.Period(PAPER_CROSS_SECTION_QUARTER, freq="Q"))
# The quarters this module builds, and so the quarters of the S12/S34 comparison.
# For now only the paper's cross section; every sample quarter once S34 follows
# the sample period in settings.py.
QUARTERS = (QUARTER,)


def input_files(quarter=QUARTER, data_dir=DATA_DIR):
    """Paths of the clean S34 and JKP inputs for one quarter."""
    clean = Path(data_dir) / "clean"
    s34 = clean / "s34" / str(pd.Period(quarter, freq="Q"))
    return {
        "holdings": s34 / "holdings_s34.parquet",
        "investors": s34 / "investors_s34.parquet",
        "firms": clean / "jkp" / "firm_quarterly_jkp.parquet",
        "firms_full": clean / "jkp" / "firm_quarterly_jkp_full.parquet",
    }


def load_quarter(quarter=QUARTER, data_dir=DATA_DIR):
    """The inputs of preprocess_quarter, built from the clean S34 tables."""
    files = input_files(quarter, data_dir)
    holdings = pd.read_parquet(files["holdings"])
    holdings["log_h"] = np.log(holdings["dollar_holding"])
    firms = pd.read_parquet(files["firms"])
    names = firms.loc[firms["quarter"] == quarter_end(quarter), ["quarter", "permco"]]
    names = names.assign(name=pd.Series(pd.NA, index=names.index, dtype="string"))
    return {
        "holdings": holdings,
        "investors": pd.read_parquet(files["investors"]),
        "firms": firms,
        "firms_full": pd.read_parquet(files["firms_full"]),
        "firm_names": names,
    }


def run(quarter=QUARTER, data_dir=DATA_DIR, out_dir=OUT_DIR, min_degree=MIN_DEGREE):
    """Preprocess one S34 quarter and save its tables; returns them."""
    quarter = str(pd.Period(quarter, freq="Q"))
    inputs = load_quarter(quarter, data_dir)
    tables = preprocess_quarter(quarter=quarter, min_degree=min_degree, **inputs)
    save_quarter(tables, quarter, out_dir)
    return tables


if __name__ == "__main__":
    log = run()["filter_log"].set_index("step")
    print(f"S34 {QUARTER}:")
    print(log[["n_obs", "n_investors", "n_firms"]].to_string())
