"""Draw the placebo asset embeddings, one quarter.

The placebo of Gabaix, Koijen, Richmond and Yogo, Section 5.2 and Table 1:
random N(0, 1) vectors with the dimension of the other models, which carry no
information. Every benchmark should score it near 0, so it checks for leakage
between the training and test samples.

Each firm of DATA_DIR/preprocessed/holdings/YYYYQn.parquet gets K = 128
independent standard normal draws. They are drawn one dimension at a time, so
the base (4 or 6) and large (10) models are the first columns, as in the PCA
models, whatever K the run uses. The draws are not normalized again.

Seeds. ROOT_SEED (32800) is the root of every draw. Each quarter has its own
stream, np.random.SeedSequence(ROOT_SEED, spawn_key=(year, quarter)), so a
quarter's draws do not depend on which other quarters were run, or in which
order. Within a quarter, firms are sorted by permco before drawing, so the
result does not depend on the row order of the input either.

Writes the common format of design/04_models_and_benchmarks.md:

    DATA_DIR/embeddings/placebo/asset/YYYYQn.parquet     quarter, permco, emb_*
    DATA_DIR/embeddings/placebo/metadata/YYYYQn.json     what the run used

There are no investor or components tables: the placebo embeds firms only, and
is not a PCA.

Usage, from the project root:

    uv run python src/embeddings/make_placebo_embeddings.py --quarter 2022Q4
"""

import argparse
import hashlib
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import pyarrow

from embeddings.make_rs_embeddings import embedding_table, file_sha256, git_state
from settings import config

DATA_DIR = Path(config("DATA_DIR"))
IN_DIR = DATA_DIR / "preprocessed" / "holdings"
OUT_DIR = DATA_DIR / "embeddings"

MODEL = "placebo"
N_DIMENSIONS = 128
# A nod to FINM 32800. Change it only on purpose: every placebo result follows
# from it.
ROOT_SEED = 32800
TABLES = ("asset",)
METADATA = "metadata"
INPUT_COLUMNS = ["quarter", "permco"]


def quarter_seed(quarter, root_seed=ROOT_SEED):
    """Seed sequence of one quarter, such as 2022Q4, derived from the root seed."""
    period = pd.Period(quarter, freq="Q")
    return np.random.SeedSequence(root_seed, spawn_key=(period.year, period.quarter))


def firm_universe(holdings):
    """Sorted unique permcos of one quarter's holdings; raises unless valid."""
    missing = set(INPUT_COLUMNS) - set(holdings.columns)
    if missing:
        raise ValueError(f"Holdings lack columns: {sorted(missing)}")
    if holdings.empty:
        raise ValueError("Holdings are empty")
    if holdings[INPUT_COLUMNS].isna().any().any():
        raise ValueError("Holdings have missing values")
    if holdings["quarter"].nunique() != 1:
        raise ValueError("Holdings must cover exactly one quarter")
    return np.sort(holdings["permco"].unique())


def firms_sha256(firms):
    """Hash of the sorted permcos the placebo was drawn for."""
    return hashlib.sha256(np.asarray(firms, dtype=np.int64).tobytes()).hexdigest()


def draw_quarter(holdings, quarter, n_dimensions=N_DIMENSIONS, root_seed=ROOT_SEED):
    """Placebo asset embeddings of one quarter: firms x K standard normals."""
    if n_dimensions < 1:
        raise ValueError("n_dimensions must be at least 1")
    firms = firm_universe(holdings)
    rng = np.random.default_rng(quarter_seed(quarter, root_seed))
    # One dimension at a time (rows of a K x A draw), so the first k columns do
    # not depend on K: a run with K = 4 gives the first 4 columns of K = 128.
    draws = rng.standard_normal((n_dimensions, len(firms))).T
    date = holdings["quarter"].iloc[0]
    return {"asset": embedding_table("permco", firms, draws, date)}


def save_quarter(tables, quarter, out_dir=OUT_DIR):
    """Write the tables and return their paths."""
    paths = {}
    for name in TABLES:
        path = Path(out_dir) / MODEL / name / f"{quarter}.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        tables[name].to_parquet(path, index=False)
        paths[name] = path
    return paths


def run_metadata(firms, quarter, input_path, output_paths, n_dimensions, root_seed):
    """What one run used and wrote, to check that two runs match."""
    input_path = Path(input_path)
    try:
        shown_path = str(input_path.resolve().relative_to(DATA_DIR.resolve()))
    except ValueError:
        shown_path = input_path.name
    seed = quarter_seed(quarter, root_seed)
    return {
        "model": MODEL,
        "quarter": quarter,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "input": {
            "path": shown_path,
            "file_sha256": file_sha256(input_path),
            "firms_sha256": firms_sha256(firms),
            "n_firms": len(firms),
        },
        "parameters": {
            "n_dimensions": n_dimensions,
            "distribution": "standard normal",
            "root_seed": root_seed,
            "spawn_key": list(seed.spawn_key),
            "bit_generator": "PCG64",
        },
        "code": {"script": "src/embeddings/make_placebo_embeddings.py", **git_state()},
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "pyarrow": pyarrow.__version__,
        },
        "outputs": {
            name: {"file": path.name, "sha256": file_sha256(path)}
            for name, path in output_paths.items()
        },
    }


def run(
    quarter,
    n_dimensions=N_DIMENSIONS,
    in_dir=IN_DIR,
    out_dir=OUT_DIR,
    root_seed=ROOT_SEED,
):
    input_path = Path(in_dir) / f"{quarter}.parquet"
    holdings = pd.read_parquet(input_path, columns=INPUT_COLUMNS)
    expected = pd.Period(quarter, freq="Q").end_time.normalize()
    if not (holdings["quarter"] == expected).all():
        raise ValueError(f"Holdings file for {quarter} has other quarter dates")
    tables = draw_quarter(holdings, quarter, n_dimensions, root_seed)
    paths = save_quarter(tables, quarter, out_dir)
    meta = run_metadata(
        tables["asset"]["permco"].to_numpy(),
        quarter,
        input_path,
        paths,
        n_dimensions,
        root_seed,
    )
    meta_path = Path(out_dir) / MODEL / METADATA / f"{quarter}.json"
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    return tables


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--quarter", required=True, help="Quarter such as 2022Q4")
    parser.add_argument("--dimensions", type=int, default=N_DIMENSIONS)
    args = parser.parse_args()

    start = time.perf_counter()
    tables = run(args.quarter, args.dimensions)
    print(
        f"{MODEL} {args.quarter}: {len(tables['asset']):,} firms, "
        f"K = {args.dimensions}, root seed {ROOT_SEED}, "
        f"{time.perf_counter() - start:.1f}s"
    )
