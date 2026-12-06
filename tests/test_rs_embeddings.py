"""Tests for make_rs_embeddings.py.

Unit tests use small synthetic holdings with a low minimum degree. Output tests
check the saved embeddings in DATA_DIR/embeddings against the preprocessed
holdings and are skipped when they do not exist yet.

    uv run pytest tests/test_rs_embeddings.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.decomposition import PCA

from embeddings.make_rs_embeddings import (
    METADATA,
    MODELS,
    N_DIMENSIONS,
    TABLES,
    build_matrix,
    centered_log_holdings,
    check_holdings,
    content_sha256,
    estimate_quarter,
    file_sha256,
    pca_embeddings,
    percentile_ranks,
    run,
)
from settings import config

Q = pd.Timestamp("2022-12-31")


def _holdings(n_investors=30, n_firms=12, density=0.6, seed=0):
    """Random holdings where every investor and firm has at least 3 positions."""
    rng = np.random.default_rng(seed)
    held = rng.random((n_investors, n_firms)) < density
    for i in range(n_investors):
        held[i, rng.choice(n_firms, 3, replace=False)] = True
    for a in range(n_firms):
        held[rng.choice(n_investors, 3, replace=False), a] = True
    rows, cols = np.nonzero(held)
    dollars = np.exp(rng.normal(10, 2, len(rows)))
    return pd.DataFrame(
        {
            "quarter": Q,
            "investor_id": [f"s12_{i:03d}" for i in rows],
            "permco": 1000 + cols,
            "dollar_holding": dollars,
            "log_h": np.log(dollars),
        }
    )


# ---------------------------------------------------------------- input checks


def test_check_holdings_accepts_valid_input():
    check_holdings(_holdings(), min_degree=3)


@pytest.mark.parametrize(
    "corrupt, message",
    [
        (lambda h: pd.concat([h, h.iloc[[0]]]), "not unique"),
        (lambda h: h.assign(dollar_holding=-h.dollar_holding), "positive"),
        (lambda h: h.assign(log_h=h.log_h + 1), "log_h"),
        (lambda h: h.drop(columns="log_h"), "lack columns"),
        (
            lambda h: h.assign(
                quarter=[Q] * (len(h) - 1) + [Q - pd.offsets.QuarterEnd()]
            ),
            "one quarter",
        ),
    ],
)
def test_check_holdings_rejects_bad_input(corrupt, message):
    with pytest.raises(ValueError, match=message):
        check_holdings(corrupt(_holdings()), min_degree=3)


def test_check_holdings_enforces_min_degree():
    with pytest.raises(ValueError, match="fewer than"):
        check_holdings(_holdings(), min_degree=1000)


# ---------------------------------------------------------------- cell values


def test_percentile_ranks():
    h = pd.DataFrame(
        {
            "investor_id": ["a"] * 4 + ["b"] * 2,
            "dollar_holding": [10.0, 40.0, 20.0, 20.0, 5.0, 1.0],
        }
    )
    expected = [1 / 4, 4 / 4, 2.5 / 4, 2.5 / 4, 2 / 2, 1 / 2]
    np.testing.assert_allclose(percentile_ranks(h), expected)


def test_centered_log_holdings_removes_firm_means_and_is_bounded():
    h = _holdings()
    hat = centered_log_holdings(h)
    firm_means = hat.groupby(h["permco"]).mean()
    np.testing.assert_allclose(firm_means, 0, atol=1e-12)
    # Winsorizing bounds the spread before the final recentering.
    raw = h["log_h"] - h.groupby("investor_id")["log_h"].transform("median")
    assert hat.max() - hat.min() < raw.max() - raw.min()


def test_build_matrix_layout_and_zero_fill():
    h = _holdings()
    n_inv, n_firm = h.investor_id.nunique(), h.permco.nunique()
    held = np.zeros((n_inv, n_firm), dtype=bool)
    for model in MODELS:
        matrix, investors, firms = build_matrix(h, model)
        assert matrix.shape == (n_inv, n_firm)
        assert list(investors) == sorted(h.investor_id.unique())
        assert list(firms) == sorted(h.permco.unique())
        if model == "rs_binary":
            held = matrix == 1
            assert held.sum() == len(h)
            assert set(np.unique(matrix)) == {0.0, 1.0}
        elif model == "rs_ranks":
            assert (matrix[~held] == 0).all()
            np.testing.assert_allclose(matrix.max(axis=1), 1)
        elif model == "rs_l_0":
            assert (matrix[~held] == 0).all()
        else:
            row_min = np.where(held, matrix, np.inf).min(axis=1)
            fill = np.where(held, np.nan, matrix)
            np.testing.assert_allclose(
                np.nanmax(fill, axis=1), row_min, equal_nan=False
            )
            np.testing.assert_allclose(
                np.nanmin(fill, axis=1), row_min, equal_nan=False
            )


def test_build_matrix_rejects_unknown_model():
    with pytest.raises(ValueError, match="Unknown model"):
        build_matrix(_holdings(), "rs_l")


# ---------------------------------------------------------------- PCA


def test_pca_embeddings_normalization_and_reconstruction():
    matrix, _, _ = build_matrix(_holdings(), "rs_l_min")
    n_inv, n_firm = matrix.shape
    k = n_firm  # full rank: the reconstruction is exact
    assets, investors, s = pca_embeddings(matrix, k)
    assert assets.shape == (n_firm, k) and investors.shape == (n_inv, k)
    np.testing.assert_allclose(assets.T @ assets / n_firm, np.eye(k), atol=1e-10)
    centered = matrix - matrix.mean(axis=0)
    np.testing.assert_allclose(investors @ assets.T, centered, atol=1e-10)
    # Investor embeddings are orthogonal and mean zero after column centering.
    gram = investors.T @ investors
    np.testing.assert_allclose(gram, np.diag(np.diag(gram)), atol=1e-8)
    np.testing.assert_allclose(investors.mean(axis=0), 0, atol=1e-10)


def test_pca_embeddings_sign_rule():
    matrix, _, _ = build_matrix(_holdings(), "rs_ranks")
    assets, _, _ = pca_embeddings(matrix, 5)
    largest = assets[np.abs(assets).argmax(axis=0), np.arange(5)]
    assert (largest > 0).all()


def test_pca_embeddings_match_sklearn():
    matrix, _, _ = build_matrix(_holdings(), "rs_binary")
    k = 5
    assets, _, s = pca_embeddings(matrix, k)
    pca = PCA(n_components=k, svd_solver="full").fit(matrix)
    np.testing.assert_allclose(s[:k], pca.singular_values_)
    np.testing.assert_allclose(
        (s**2 / (s**2).sum())[:k], pca.explained_variance_ratio_, rtol=1e-10
    )
    # Same directions up to sign.
    loadings = pca.components_.T * np.sqrt(matrix.shape[1])
    np.testing.assert_allclose(np.abs(assets), np.abs(loadings), atol=1e-8)


def test_pca_embeddings_rejects_too_many_dimensions():
    matrix, _, _ = build_matrix(_holdings(n_investors=30, n_firms=12), "rs_binary")
    with pytest.raises(ValueError, match="n_dimensions"):
        pca_embeddings(matrix, 13)


# ---------------------------------------------------------------- tables


def test_estimate_quarter_tables():
    h = _holdings()
    k = 6
    tables = estimate_quarter(h, "rs_l_0", n_dimensions=k, min_degree=3)
    emb = [f"emb_{j}" for j in range(k)]
    asset, investor, comp = (tables[t] for t in TABLES)
    assert list(asset.columns) == ["quarter", "permco"] + emb
    assert list(investor.columns) == ["quarter", "investor_id"] + emb
    assert set(asset.permco) == set(h.permco)
    assert set(investor.investor_id) == set(h.investor_id)
    assert (asset.quarter == Q).all() and (investor.quarter == Q).all()
    assert list(comp.k) == list(range(1, k + 1))
    assert comp.explained_variance_ratio.is_monotonic_decreasing
    np.testing.assert_allclose(
        comp.cumulative_explained_variance, comp.explained_variance_ratio.cumsum()
    )
    assert comp.cumulative_explained_variance.iloc[-1] <= 1


def test_estimate_quarter_is_deterministic():
    h = _holdings()
    first = estimate_quarter(h, "rs_ranks", n_dimensions=4, min_degree=3)
    second = estimate_quarter(h.sample(frac=1, random_state=1), "rs_ranks", 4, 3)
    for name in TABLES:
        pd.testing.assert_frame_equal(first[name], second[name])


# ---------------------------------------------------------------- metadata


def test_content_sha256_ignores_row_order_and_detects_changes():
    h = _holdings()
    assert content_sha256(h) == content_sha256(h.sample(frac=1, random_state=2))
    changed = h.copy()
    changed.loc[changed.index[0], "dollar_holding"] *= 1.01
    assert content_sha256(changed) != content_sha256(h)


def test_run_writes_metadata(tmp_path):
    h = _holdings()
    (tmp_path / "in").mkdir()
    h.to_parquet(tmp_path / "in" / "2022Q4.parquet", index=False)
    run("2022Q4", "rs_l_0", 4, tmp_path / "in", tmp_path / "out", min_degree=3)

    model_dir = tmp_path / "out" / "rs_l_0"
    meta = json.loads((model_dir / METADATA / "2022Q4.json").read_text())
    assert meta["model"] == "rs_l_0" and meta["quarter"] == "2022Q4"
    assert meta["input"]["file_sha256"] == file_sha256(
        tmp_path / "in" / "2022Q4.parquet"
    )
    assert meta["input"]["content_sha256"] == content_sha256(h)
    assert meta["input"]["n_positions"] == len(h)
    assert meta["input"]["n_investors"] == h.investor_id.nunique()
    assert meta["input"]["n_firms"] == h.permco.nunique()
    assert meta["parameters"]["n_dimensions"] == 4
    assert set(meta["code"]) >= {"commit", "dirty"}
    for name in TABLES:
        path = model_dir / name / "2022Q4.parquet"
        assert meta["outputs"][name]["sha256"] == file_sha256(path)


# ---------------------------------------------------------------- saved outputs

DATA_DIR = Path(config("DATA_DIR"))
# Only the PCA variants: RS-L (rs_l_k*) has no components table and is checked
# in tests/test_rs_l_embeddings.py.
SAVED = sorted(
    path
    for model in MODELS
    for path in DATA_DIR.glob(f"embeddings/{model}/asset/*.parquet")
)


@pytest.mark.skipif(not SAVED, reason="no saved RS embeddings")
# ids as a list, not a function: with no saved files pytest would call the
# function on a placeholder and fail at collection (as on CI, which has no data).
@pytest.mark.parametrize(
    "asset_path", SAVED, ids=[f"{p.parts[-3]}-{p.stem}" for p in SAVED]
)
def test_saved_embeddings_match_preprocessed_universe(asset_path):
    quarter, model_dir = asset_path.stem, asset_path.parents[1]
    holdings = pd.read_parquet(
        DATA_DIR / "preprocessed" / "holdings" / f"{quarter}.parquet",
        columns=["investor_id", "permco"],
    )
    asset = pd.read_parquet(asset_path)
    investor = pd.read_parquet(model_dir / "investor" / f"{quarter}.parquet")
    comp = pd.read_parquet(model_dir / "components" / f"{quarter}.parquet")

    assert set(asset.permco) == set(holdings.permco)
    assert set(investor.investor_id) == set(holdings.investor_id)
    assert asset.permco.is_unique and investor.investor_id.is_unique
    emb = [c for c in asset.columns if c.startswith("emb_")]
    assert len(emb) == len(comp) == N_DIMENSIONS
    for table in (asset, investor):
        assert np.isfinite(table[emb].to_numpy()).all()
    x = asset[emb].to_numpy()
    np.testing.assert_allclose(x.T @ x / len(x), np.eye(len(emb)), atol=1e-8)


@pytest.mark.skipif(not SAVED, reason="no saved RS embeddings")
@pytest.mark.parametrize(
    "asset_path", SAVED, ids=[f"{p.parts[-3]}-{p.stem}" for p in SAVED]
)
def test_saved_metadata_matches_current_files(asset_path):
    """Fails when the embeddings are older than their preprocessed input."""
    quarter, model_dir = asset_path.stem, asset_path.parents[1]
    meta_path = model_dir / METADATA / f"{quarter}.json"
    assert meta_path.exists(), f"{meta_path} missing: rerun the embeddings"
    meta = json.loads(meta_path.read_text())
    holdings = DATA_DIR / "preprocessed" / "holdings" / f"{quarter}.parquet"
    assert meta["input"]["file_sha256"] == file_sha256(holdings), (
        "preprocessed holdings changed since the embeddings were estimated"
    )
    for name in TABLES:
        path = model_dir / name / f"{quarter}.parquet"
        assert meta["outputs"][name]["sha256"] == file_sha256(path)
