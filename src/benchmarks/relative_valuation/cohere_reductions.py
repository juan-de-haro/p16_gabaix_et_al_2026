"""The Cohere embeddings of Figure 7 reduced to K dimensions, and their scores.

Helpers of src/notebooks/02_umap_cohere_embeddings.ipynb.py: load the
benchmark universe and its Cohere vectors (1,024 dimensions), reduce them by
truncation, PCA or UMAP (reduce_text and UMAP_PARAMS of
run_relative_valuation.py, the ones of Figure 7), and score each in the
relative valuation benchmark, on its firms, target, split and ridge.
"""

import warnings

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from benchmarks.relative_valuation import relative_valuation as rel
from benchmarks.relative_valuation import run_relative_valuation as rv
from settings import PAPER_CROSS_SECTION_QUARTER

K_VALUES = rv.TEXT_DIMENSIONS  # (4, 10)
METHODS = {"Truncation": "truncate", "PCA": "pca", "UMAP": "umap"}


def load_cohere(quarter=PAPER_CROSS_SECTION_QUARTER):
    """The benchmark universe of the quarter and its Cohere vectors.

    Returns firms (the benchmark's firm table), placebo (its placebo
    embeddings), `names` (the firm names, in the order of the rows of
    `cohere`), and `cohere` (firms x 1,024, sorted by permco).
    """
    firms, vectors, _ = rv.load_inputs(quarter)
    permcos = np.sort(pd.to_numeric(firms["permco"]).unique())
    cohere = rv.load_text(quarter, permcos)[0]["cohere"]
    names = pd.read_parquet(rv.text_names_path(quarter)).set_index("permco")
    return firms, vectors["placebo"], names.loc[permcos, "name"], cohere


def rv_score(array, firms, placebo, quarter=PAPER_CROSS_SECTION_QUARTER):
    """RV of eq. (15) of firms x K embeddings, in the order of load_cohere."""
    permcos = np.sort(pd.to_numeric(firms["permco"]).unique())
    table = pd.DataFrame(array, columns=[f"emb_{i}" for i in range(array.shape[1])])
    table.insert(0, "permco", permcos)
    table.insert(0, "quarter", rv.quarter_date(quarter))
    with threadpool_limits(limits=1):
        metrics, _, _ = rel.evaluate(
            firms,
            quarter,
            table,
            rv.SEED,
            placebo_embeddings=placebo,
            baselines=False,
        )
    return float(
        metrics.set_index("model").loc["embeddings", "paper_rv_variance_ratio"]
    )


def fit_umap(data, k):
    """A k-dimensional UMAP of the firms, with UMAP_PARAMS and seed SEED."""
    # umap-learn warns that a fixed seed forces one thread: that is intended.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="n_jobs value", category=UserWarning)
        return rv.reduce_text(data, "umap", k)


def reduction_scores(cohere, firms, placebo):
    """RV of each reduction (METHODS) at each K, and of all 1,024 dimensions."""
    rows = []
    for k in K_VALUES:
        for label, method in METHODS.items():
            reduced = (
                fit_umap(cohere, k)
                if method == "umap"
                else rv.reduce_text(cohere, method, k)
            )
            rows.append(
                {"method": label, "K": k, "rv": rv_score(reduced, firms, placebo)}
            )
    rows.append(
        {
            "method": "All dimensions",
            "K": cohere.shape[1],
            "rv": rv_score(cohere, firms, placebo),
        }
    )
    return pd.DataFrame(rows)
