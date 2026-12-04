"""Estimate recommender system (RS) embeddings by PCA, one quarter and one variant.

Implements the four PCA variants of Gabaix, Koijen, Richmond and Yogo, Section
3.2 (pp. 12-13), equation (7), as specified in design/04_models_and_benchmarks.md:

    rs_binary  1 for a held position, 0 otherwise
    rs_ranks   percentile rank of the position within the investor, 0 otherwise
    rs_l_0     centered log dollar holding, 0 otherwise
    rs_l_min   centered log dollar holding, the investor's smallest one otherwise

Steps for one quarter:

    1. Build the investor x firm matrix H in memory (never written to disk).
    2. Center log holdings (rs_l_0, rs_l_min) on held positions, following
       Appendix D.1.3: subtract the median by investor, then by firm; winsorize
       at the 2.5th and 97.5th percentiles; subtract the mean by investor, then
       by firm.
    3. Subtract each column's mean (the asset fixed effect delta_a).
    4. Exact thin SVD, H_c = U S V'.
    5. Normalize so that x'x / A = I (Appendix B, step 4): x = sqrt(A) V,
       lambda = U S / sqrt(A), so that H_c ~ lambda x'.
    6. Make the largest asset embedding of each dimension (in absolute value)
       positive.

Reads DATA_DIR/preprocessed/holdings/YYYYQn.parquet only. Writes:

    DATA_DIR/embeddings/{model}/asset/YYYYQn.parquet       quarter, permco, emb_*
    DATA_DIR/embeddings/{model}/investor/YYYYQn.parquet    quarter, investor_id, emb_*
    DATA_DIR/embeddings/{model}/components/YYYYQn.parquet  explained variance by k
    DATA_DIR/embeddings/{model}/metadata/YYYYQn.json       what the run used

The metadata records the input (file and content hashes, counts), the
parameters, the git commit, the library versions and the hashes of the written
files, so two runs can be checked to have used the same data and code.

Usage, from the project root:

    uv run python src/embeddings/make_rs_embeddings.py --quarter 2022Q4 --model rs_l_min
"""

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import pyarrow
from threadpoolctl import threadpool_limits

from settings import config

DATA_DIR = Path(config("DATA_DIR"))
IN_DIR = DATA_DIR / "preprocessed" / "holdings"
OUT_DIR = DATA_DIR / "embeddings"

MODELS = ("rs_binary", "rs_ranks", "rs_l_0", "rs_l_min")
N_DIMENSIONS = 128
MIN_DEGREE = 20
WINSOR_QUANTILES = (0.025, 0.975)
TABLES = ("asset", "investor", "components")
METADATA = "metadata"
INPUT_COLUMNS = ["quarter", "investor_id", "permco", "dollar_holding", "log_h"]
# OpenBLAS starts one thread per core. On Apple Silicon (performance plus
# efficiency cores) that makes the SVD about 50 times slower than with 8 threads.
BLAS_THREADS = min(8, os.cpu_count() or 1)


def check_holdings(holdings, min_degree=MIN_DEGREE):
    """Raise unless the holdings meet the layer 3 guarantees."""
    missing = set(INPUT_COLUMNS) - set(holdings.columns)
    if missing:
        raise ValueError(f"Holdings lack columns: {sorted(missing)}")
    if holdings.empty:
        raise ValueError("Holdings are empty")
    if holdings[INPUT_COLUMNS].isna().any().any():
        raise ValueError("Holdings have missing values")
    if holdings["quarter"].nunique() != 1:
        raise ValueError("Holdings must cover exactly one quarter")
    if holdings.duplicated(["investor_id", "permco"]).any():
        raise ValueError("(investor_id, permco) is not unique")
    dollars = holdings["dollar_holding"].to_numpy(dtype=float)
    if not (np.isfinite(dollars).all() and (dollars > 0).all()):
        raise ValueError("dollar_holding must be positive and finite")
    if not np.allclose(holdings["log_h"].to_numpy(dtype=float), np.log(dollars)):
        raise ValueError("log_h is not log(dollar_holding)")
    if holdings.groupby("investor_id").size().min() < min_degree:
        raise ValueError(f"Some investors hold fewer than {min_degree} firms")
    if holdings.groupby("permco").size().min() < min_degree:
        raise ValueError(f"Some firms have fewer than {min_degree} investors")


def percentile_ranks(holdings):
    """Rank of each position within its investor divided by |N_i|.

    The largest position gets 1 and the smallest 1/|N_i|. Ties get the average
    rank.
    """
    by_investor = holdings.groupby("investor_id")["dollar_holding"]
    return by_investor.rank(method="average") / by_investor.transform("size")


def centered_log_holdings(holdings, quantiles=WINSOR_QUANTILES):
    """Centered, winsorized log dollar holdings (Appendix D.1.3)."""
    h = holdings["log_h"].astype(float)
    investor = holdings["investor_id"]
    firm = holdings["permco"]
    h = h - h.groupby(investor).transform("median")
    h = h - h.groupby(firm).transform("median")
    low, high = np.quantile(h, quantiles)
    h = h.clip(low, high)
    h = h - h.groupby(investor).transform("mean")
    h = h - h.groupby(firm).transform("mean")
    return h


def build_matrix(holdings, model):
    """Dense investor x firm matrix of one variant, before column centering.

    Rows are sorted by investor_id and columns by permco. Returns the matrix,
    the row labels and the column labels.
    """
    if model not in MODELS:
        raise ValueError(f"Unknown model {model!r}; choose from {MODELS}")
    rows, investors = pd.factorize(holdings["investor_id"], sort=True)
    cols, firms = pd.factorize(holdings["permco"], sort=True)

    if model == "rs_binary":
        values = np.ones(len(holdings))
    elif model == "rs_ranks":
        values = percentile_ranks(holdings).to_numpy()
    else:
        values = centered_log_holdings(holdings).to_numpy()

    if model == "rs_l_min":
        row_min = np.full(len(investors), np.inf)
        np.minimum.at(row_min, rows, values)
        matrix = np.repeat(row_min[:, None], len(firms), axis=1)
    else:
        matrix = np.zeros((len(investors), len(firms)))
    matrix[rows, cols] = values
    return matrix, investors, firms


def pca_embeddings(matrix, n_dimensions=N_DIMENSIONS):
    """Asset and investor embeddings of the column-centered matrix.

    Returns asset embeddings (A x K), investor embeddings (I x K) and every
    singular value of the centered matrix, largest first.
    """
    n_investors, n_firms = matrix.shape
    # Column centering removes one degree of freedom across investors.
    rank_bound = min(n_investors - 1, n_firms)
    if not 0 < n_dimensions <= rank_bound:
        raise ValueError(
            f"n_dimensions must be between 1 and {rank_bound} for a "
            f"{n_investors} x {n_firms} matrix"
        )
    centered = matrix - matrix.mean(axis=0)
    with threadpool_limits(limits=BLAS_THREADS, user_api="blas"):
        u, s, vt = np.linalg.svd(centered, full_matrices=False)
    assets = np.sqrt(n_firms) * vt[:n_dimensions].T
    investors = u[:, :n_dimensions] * s[:n_dimensions] / np.sqrt(n_firms)

    largest = np.abs(assets).argmax(axis=0)
    signs = np.sign(assets[largest, np.arange(n_dimensions)])
    return assets * signs, investors * signs, s


def components_table(singular_values, quarter, n_dimensions=N_DIMENSIONS):
    """Explained variance of the first K dimensions.

    k is the dimension number (1 = emb_0). The denominator is the total variance
    of the centered matrix, so cumulative_explained_variance at k is the share
    explained by a model with k dimensions.
    """
    variance = singular_values**2
    ratio = variance / variance.sum()
    return pd.DataFrame(
        {
            "quarter": quarter,
            "k": np.arange(1, n_dimensions + 1),
            "singular_value": singular_values[:n_dimensions],
            "explained_variance_ratio": ratio[:n_dimensions],
            "cumulative_explained_variance": np.cumsum(ratio)[:n_dimensions],
        }
    )


def embedding_table(key, labels, embeddings, quarter):
    columns = [f"emb_{k}" for k in range(embeddings.shape[1])]
    table = pd.DataFrame(embeddings, columns=columns)
    table.insert(0, key, np.asarray(labels))
    table.insert(0, "quarter", quarter)
    return table


def estimate_quarter(holdings, model, n_dimensions=N_DIMENSIONS, min_degree=MIN_DEGREE):
    """Estimate one variant on one quarter's preprocessed holdings."""
    check_holdings(holdings, min_degree)
    quarter = holdings["quarter"].iloc[0]
    matrix, investors, firms = build_matrix(holdings, model)
    assets, investor_emb, singular_values = pca_embeddings(matrix, n_dimensions)
    tables = {
        "asset": embedding_table("permco", firms, assets, quarter),
        "investor": embedding_table("investor_id", investors, investor_emb, quarter),
        "components": components_table(singular_values, quarter, n_dimensions),
    }
    for name in ("asset", "investor"):
        emb = tables[name].filter(like="emb_").to_numpy()
        if not np.isfinite(emb).all():
            raise ValueError(f"{model} {name} embeddings have nonfinite values")
    return tables


def save_quarter(tables, model, quarter, out_dir=OUT_DIR):
    """Write the tables and return their paths."""
    paths = {}
    for name in TABLES:
        path = Path(out_dir) / model / name / f"{quarter}.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        tables[name].to_parquet(path, index=False)
        paths[name] = path
    return paths


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def content_sha256(holdings):
    """Hash of the holdings the model uses, independent of row order and format.

    Unlike the file hash, it does not change when the same data is written by
    another Parquet version or in another row order.
    """
    keys = ["investor_id", "permco"]
    data = holdings[keys + ["dollar_holding"]].sort_values(keys)
    hashed = pd.util.hash_pandas_object(data, index=False).to_numpy()
    return hashlib.sha256(hashed.tobytes()).hexdigest()


def git_state():
    """Current commit, and whether tracked files differ from it."""
    root = Path(__file__).resolve().parents[2]

    def git(*args):
        result = subprocess.run(
            ["git", *args], cwd=root, capture_output=True, text=True, check=True
        )
        return result.stdout.strip()

    try:
        commit = git("rev-parse", "HEAD")
        dirty = bool(git("status", "--porcelain", "--untracked-files=no"))
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}
    return {"commit": commit, "dirty": dirty}


def run_metadata(
    holdings, model, quarter, input_path, output_paths, n_dimensions, min_degree
):
    """What one run used and wrote, to check that two runs match."""
    input_path = Path(input_path)
    try:
        shown_path = str(input_path.resolve().relative_to(DATA_DIR.resolve()))
    except ValueError:
        shown_path = input_path.name
    return {
        "model": model,
        "quarter": quarter,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "input": {
            "path": shown_path,
            "file_sha256": file_sha256(input_path),
            "content_sha256": content_sha256(holdings),
            "n_positions": len(holdings),
            "n_investors": int(holdings["investor_id"].nunique()),
            "n_firms": int(holdings["permco"].nunique()),
        },
        "parameters": {
            "n_dimensions": n_dimensions,
            "min_degree": min_degree,
            "winsor_quantiles": list(WINSOR_QUANTILES),
            "blas_threads": BLAS_THREADS,
        },
        "code": {"script": "src/embeddings/make_rs_embeddings.py", **git_state()},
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
    model,
    n_dimensions=N_DIMENSIONS,
    in_dir=IN_DIR,
    out_dir=OUT_DIR,
    min_degree=MIN_DEGREE,
):
    input_path = Path(in_dir) / f"{quarter}.parquet"
    holdings = pd.read_parquet(input_path, columns=INPUT_COLUMNS)
    expected = pd.Period(quarter, freq="Q").end_time.normalize()
    if not (holdings["quarter"] == expected).all():
        raise ValueError(f"Holdings file for {quarter} has other quarter dates")
    tables = estimate_quarter(holdings, model, n_dimensions, min_degree)
    paths = save_quarter(tables, model, quarter, out_dir)
    meta = run_metadata(
        holdings, model, quarter, input_path, paths, n_dimensions, min_degree
    )
    meta_path = Path(out_dir) / model / METADATA / f"{quarter}.json"
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    return tables


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--quarter", required=True, help="Quarter such as 2022Q4")
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--dimensions", type=int, default=N_DIMENSIONS)
    args = parser.parse_args()

    start = time.perf_counter()
    tables = run(args.quarter, args.model, args.dimensions)
    cumulative = tables["components"].set_index("k")["cumulative_explained_variance"]
    shown = [k for k in (4, 6, 10, args.dimensions) if k <= args.dimensions]
    print(
        f"{args.model} {args.quarter}: {len(tables['investor']):,} investors x "
        f"{len(tables['asset']):,} firms, K = {args.dimensions}, "
        f"{time.perf_counter() - start:.1f}s"
    )
    print(
        "  cumulative explained variance: "
        + ", ".join(f"K={k}: {cumulative[k]:.1%}" for k in dict.fromkeys(shown))
    )
