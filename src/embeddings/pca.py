"""Principal components of firm-level data, across the firms of a quarter.

Used to reduce a firms x M data matrix to its first K factors: the JKP
characteristics and the text embeddings of Figure 4 (src/plots/plot_figure4.py),
and the diagnostic PCA reduction of the text embeddings in the relative
valuation benchmark (Figure 7, make_text_embeddings_k.reduce_text).
"""

import os

import numpy as np
from threadpoolctl import threadpool_limits

# OpenBLAS threads for the decompositions on these matrices. They are small
# (about 2,000 x 2,000): eigh takes 0.8s with 4 threads but 14s with 8 on Apple
# Silicon, so this is lower than make_rs_embeddings.BLAS_THREADS.
BLAS_THREADS = min(4, os.cpu_count() or 1)


def principal_components(data, n_components):
    """First principal components (firms x K) of a firms x M data matrix.

    The columns are ordered by variance, largest first, and scaled by the
    square root of their eigenvalue. Uses the eigenvectors of the firms x firms
    Gram matrix, which are the left singular vectors of the centered data. With
    M = 3,072 (OpenAI) this takes about a second, where a full SVD of the data
    takes over a minute.
    """
    data = np.asarray(data, dtype=float)
    centered = data - data.mean(axis=0)
    with threadpool_limits(limits=BLAS_THREADS, user_api="blas"):
        eigenvalues, eigenvectors = np.linalg.eigh(centered @ centered.T)
    # eigh sorts in ascending order; take the largest first.
    eigenvalues = eigenvalues[::-1][:n_components]
    eigenvectors = eigenvectors[:, ::-1][:, :n_components]
    if len(eigenvalues) < n_components or eigenvalues[-1] <= 1e-10 * eigenvalues[0]:
        raise ValueError(f"Data have fewer than {n_components} principal components")
    return eigenvectors * np.sqrt(eigenvalues)
