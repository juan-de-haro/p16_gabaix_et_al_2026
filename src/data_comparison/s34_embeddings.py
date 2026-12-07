"""Extension, part 3: the RS embeddings of the S34-only sample.

Runs the RS recommender systems of make_rs_embeddings.py, unchanged, on the S34
preprocessed holdings (preprocess_s34.py) instead of the S12 ones, and saves the
results in the same layout, with the same metadata:

    DATA_DIR/embeddings_s34/<model>/asset/<YYYYQn>.parquet
    DATA_DIR/embeddings_s34/<model>/investor/<YYYYQn>.parquet
    DATA_DIR/embeddings_s34/<model>/components/<YYYYQn>.parquet
    DATA_DIR/embeddings_s34/<model>/metadata/<YYYYQn>.json

Usage (from the project root):

    uv run python src/data_comparison/s34_embeddings.py --quarter 2022Q4 \\
        --model rs_l_min
"""

import argparse
import sys
from pathlib import Path

# settings.py lives in src/, one level up from this folder
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from embeddings import make_rs_embeddings as rs
from holdings_pipeline.preprocess_s34 import OUT_DIR as PREPROCESSED_S34
from settings import config

DATA_DIR = Path(config("DATA_DIR"))
IN_DIR = PREPROCESSED_S34 / "holdings"
OUT_DIR = DATA_DIR / "embeddings_s34"
MODELS = rs.MODELS


def output_paths(quarter, model, out_dir=OUT_DIR):
    """The files that one run writes: the three tables and the metadata."""
    base = Path(out_dir) / model
    paths = {name: base / name / f"{quarter}.parquet" for name in rs.TABLES}
    paths[rs.METADATA] = base / rs.METADATA / f"{quarter}.json"
    return paths


def run(quarter, model, in_dir=IN_DIR, out_dir=OUT_DIR, **options):
    """Estimate one RS variant on the S34 holdings of one quarter and save it."""
    return rs.run(quarter, model, in_dir=in_dir, out_dir=out_dir, **options)


def main(argv=None):
    """Estimate one RS variant for one quarter."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--quarter", required=True, help="Quarter such as 2022Q4")
    parser.add_argument("--model", required=True, choices=MODELS)
    args = parser.parse_args(argv)
    tables = run(args.quarter, args.model)
    print(
        f"S34 {args.model} {args.quarter}: {len(tables['investor']):,} investors x "
        f"{len(tables['asset']):,} firms"
    )


if __name__ == "__main__":
    main()
