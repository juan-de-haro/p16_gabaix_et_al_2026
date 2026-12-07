"""Prepare private 2023Q1–2025Q4 firm tables for the frozen valuation update.

Uses the same JKP company aggregation and S12 common-sample filters as the
standard preprocessing pipeline. Skip this step if the quarterly Parquet
files already exist under DATA_DIR/preprocessed/firm_quarterly.
"""

import argparse
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

# Support running this script from the repository root by its file path.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from holdings_pipeline import clean_jkp, preprocess, pull_jkp

QUARTERS = tuple(str(q) for q in pd.period_range("2023Q1", "2025Q4", freq="Q"))
S12_FILES = {
    "holdings": "holdings_s12.parquet",
    "investors": "investors_s12.parquet",
    "firm_names": "firm_names_s12.parquet",
}
SCORE_COLUMNS = ("me", "be", "beta_60m", "at_gr1", "gp_at", "div_at")
MANUAL_DIR = Path(__file__).resolve().parents[2] / "data_manual"


def prepare_quarter(data_dir, quarter, *, jkp_projection=None):
    """Return the screened cross section for one quarter from licensed local files."""
    end = preprocess.quarter_end(quarter)
    clean = Path(data_dir) / "clean"
    if jkp_projection is None:
        jkp = clean / "jkp"
        dates = [("quarter", "==", end)]
        firms, firms_full = (
            pd.read_parquet(jkp / path, filters=dates)
            for path in (
                "firm_quarterly_jkp.parquet",
                "firm_quarterly_jkp_full.parquet",
            )
        )
    else:
        chars = pull_jkp.load_chars153(MANUAL_DIR)
        small = pull_jkp.BASE_COLS + pull_jkp.CHAR_COLS
        full = ["permco", "eom", "me", *chars]
        rows = pd.read_parquet(
            jkp_projection,
            columns=list(dict.fromkeys(small + full)),
            filters=[("eom", "==", end)],
        )
        if rows.empty:
            raise ValueError(f"JKP projection has no observations for {quarter}")
        firms, _ = clean_jkp.build_firm_quarterly(rows[small])
        firms_full = clean_jkp.build_jkp_full(rows[full], firms, chars)

    s12 = {
        key: pd.read_parquet(clean / "s12" / quarter / name)
        for key, name in S12_FILES.items()
    }
    # The shared preprocessor also checks that the resulting table aligns with
    # the final S12 investor and firm universes after the concentration/degree screens.
    tables = preprocess.preprocess_quarter(
        **s12, firms=firms, firms_full=firms_full, quarter=quarter
    )
    result = tables["firm_quarterly"]
    if (
        result.empty
        or not result["quarter"].eq(end).all()
        or result["permco"].isna().any()
        or not result["permco"].is_unique
        or not result[["me", "be"]].gt(0).all().all()
        or not np.isfinite(result.loc[:, SCORE_COLUMNS].to_numpy()).all()
    ):
        raise ValueError(f"Invalid quarterly valuation inputs for {quarter}")
    return result


def prepare_inputs(data_dir, output_dir, *, jkp_projection=None):
    """Build the fixed 12-quarter sample and leave existing inputs untouched."""
    dest = Path(output_dir)
    if dest.exists():
        raise FileExistsError(f"Use a new output directory: {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as temporary:
        stage = Path(temporary) / "firm_quarterly"
        stage.mkdir()
        for q in QUARTERS:
            frame = prepare_quarter(data_dir, q, jkp_projection=jkp_projection)
            frame.to_parquet(stage / f"{q}.parquet", index=False)
            print(f"{q}: {len(frame):,} eligible firms", flush=True)
        stage.rename(dest)


def main():
    """Parse local input and output paths and generate the twelve private tables."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir", type=Path, required=True, help="Data root with clean/s12 and JKP."
    )
    parser.add_argument(
        "--output-dir", type=Path, required=True, help="New private firm-table folder."
    )
    parser.add_argument(
        "--jkp-projection",
        type=Path,
        help=(
            "Optional US CRSP quarter-end WRDS Parquet containing both standard "
            "JKP column sets. Omit to use clean/jkp under the data root."
        ),
    )
    args = parser.parse_args()
    prepare_inputs(args.data_dir, args.output_dir, jkp_projection=args.jkp_projection)


if __name__ == "__main__":
    main()
