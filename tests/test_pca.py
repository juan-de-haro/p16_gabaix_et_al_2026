"""Tests for src/embeddings/pca.py.

uv run pytest tests/test_pca.py
"""

import numpy as np
import pytest

from embeddings.pca import principal_components


def _data(n=150, m=30, seed=0):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, m)) * np.linspace(3, 0.5, m) + 5.0


def test_components_match_an_svd_of_the_centered_data():
    data = _data()
    components = principal_components(data, 5)
    assert components.shape == (150, 5)
    centered = data - data.mean(axis=0)
    u, s, _ = np.linalg.svd(centered, full_matrices=False)
    np.testing.assert_allclose(np.abs(components), np.abs(u[:, :5] * s[:5]))


def test_components_are_centered_uncorrelated_and_ordered():
    components = principal_components(_data(), 8)
    np.testing.assert_allclose(components.mean(axis=0), 0.0, atol=1e-9)
    cov = np.cov(components, rowvar=False)
    np.testing.assert_allclose(cov - np.diag(np.diag(cov)), 0.0, atol=1e-8)
    assert (np.diff(np.diag(cov)) <= 1e-12).all()


def test_too_many_components_fail():
    with pytest.raises(ValueError, match="fewer than 40"):
        principal_components(_data(m=30), 40)
