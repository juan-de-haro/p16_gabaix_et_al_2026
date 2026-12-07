"""The OpenAI embeddings of Figure 7 at K dimensions: API, truncation, PCA.

Helpers of src/notebooks/03_openai_embedding_dimensions.ipynb.py. Figure 7
needs the OpenAI embeddings (3,072 dimensions) at K = 4 and 10. Three ways to
get them:

    API          ask text-embedding-3-large for K dimensions (the paper);
                 saved by embeddings/check_openai_dimensions.py, an opt-in
                 task: without its files, the API is left out (api is None)
    Truncation   the first K of the saved 3,072 dimensions, rescaled to unit
                 length (make_text_embeddings_k.reduce_text, Figure 7)
    PCA          the first K principal components across the firms (the
                 diagnostic `openai_pca` of the Figure 7 run)
"""

import numpy as np
import pandas as pd

from benchmarks.relative_valuation import run_relative_valuation as rv
from benchmarks.relative_valuation.cohere_reductions import rv_score
from embeddings import check_openai_dimensions as check
from embeddings import make_text_embeddings_k as text_k
from embeddings.make_openai_embeddings import N_DIMENSIONS
from settings import PAPER_CROSS_SECTION_QUARTER

K_VALUES = text_k.DIMENSIONS  # (4, 10)
METHODS = ("API", "Truncation", "PCA")


def load_openai(quarter=PAPER_CROSS_SECTION_QUARTER):
    """The benchmark universe and its OpenAI vectors, sorted by permco.

    Returns firms, placebo (the benchmark's), names, saved (firms x 3,072,
    the vectors Figure 7 uses) and api ({K: firms x K}, the API's answers at
    K = 4, 10 and 3,072, from one later session; None if the check of
    check_openai_dimensions.py has not been run).
    """
    firms, vectors, _ = rv.load_inputs(quarter)
    permcos = np.sort(pd.to_numeric(firms["permco"]).unique())
    saved = text_k.load_sources(quarter, permcos, sources=("openai",))[1]["openai"]
    api = None
    if check.available(quarter):
        api, api_permcos = check.load(quarter)
        if not np.array_equal(api_permcos, permcos):
            raise ValueError("The API check embedded other firms than the benchmark")
    names = pd.read_parquet(rv.text_names_path(quarter)).set_index("permco")
    return firms, vectors["placebo"], names.loc[permcos, "name"], saved, api


def reduce(saved, api, k):
    """{method: firms x k} for the ways of METHODS (without "API" if api is None)."""
    reduced = {} if api is None else {"API": api[k]}
    reduced["Truncation"] = text_k.reduce_text(saved, "truncate", k)
    reduced["PCA"] = text_k.reduce_text(saved, "pca", k)
    return reduced


def one_minus_cosine(a, b):
    """1 - cosine similarity of each firm's vector in a with its vector in b."""
    cos = np.sum(a * b, axis=1) / (
        np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    )
    return 1 - cos


def agreement(saved, api, identical=1e-5):
    """How close the API's K-dimensional vectors are to the truncated ones.

    One row per comparison: the median over firms of 1 - cosine similarity,
    and the share of firms whose two vectors are identical up to `identical`.
    The last row compares two identical full-size requests: how much the API
    itself varies from one call to the next.
    """
    pairs = {}
    for k in K_VALUES:
        pairs[(f"API vs truncation of the same session's {N_DIMENSIONS:,}", k)] = (
            api[k],
            text_k.reduce_text(api[N_DIMENSIONS], "truncate", k),
        )
        pairs[(f"API vs truncation of the saved {N_DIMENSIONS:,} (Figure 7)", k)] = (
            api[k],
            text_k.reduce_text(saved, "truncate", k),
        )
    pairs[(f"two identical {N_DIMENSIONS:,}-dimension requests", N_DIMENSIONS)] = (
        api[N_DIMENSIONS],
        saved,
    )
    rows = []
    for (label, k), (a, b) in pairs.items():
        gap = one_minus_cosine(a, b)
        rows.append(
            {
                "comparison": label,
                "K": k,
                "median 1 − cosine": np.median(gap),
                "firms identical": np.mean(gap < identical),
            }
        )
    return pd.DataFrame(rows).set_index(["comparison", "K"])


def reduction_scores(saved, api, firms, placebo):
    """RV of each way of METHODS at each K."""
    return pd.DataFrame(
        [
            {"method": method, "K": k, "rv": rv_score(array, firms, placebo)}
            for k in K_VALUES
            for method, array in reduce(saved, api, k).items()
        ]
    )
