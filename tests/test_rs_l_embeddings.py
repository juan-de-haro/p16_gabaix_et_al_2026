"""Tests for make_rs_l_embeddings.py.

Unit tests use small synthetic holdings drawn from a low-rank model with a low
minimum degree. Output tests check the saved embeddings in DATA_DIR/embeddings
against the preprocessed holdings and are skipped when they do not exist yet.

    uv run pytest tests/test_rs_l_embeddings.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from embeddings.make_rs_embeddings import build_matrix, content_sha256, file_sha256
from embeddings.make_rs_embeddings import pca_embeddings as rs_pca_embeddings
from embeddings.make_rs_l_embeddings import (
    METADATA,
    TABLES,
    als,
    assign_folds,
    choose_eta,
    cross_validate,
    estimate_quarter,
    model_name,
    normalize,
    positions,
    predict,
    quarter_seed,
    rs_l_0_init,
    run,
)
from settings import config

Q = pd.Timestamp("2022-12-31")
QUARTER = "2022Q4"
GRID = (0.03, 0.3, 3.0)


def _holdings(n_investors=80, n_firms=40, density=0.5, rank=2, noise=0.3, seed=0):
    """Holdings whose log dollar values follow a rank-2 model plus noise.

    Every investor holds at least 12 firms and every firm has at least 12
    investors, so every investor keeps training positions in each of 4 folds.
    """
    rng = np.random.default_rng(seed)
    held = rng.random((n_investors, n_firms)) < density
    for i in range(n_investors):
        held[i, rng.choice(n_firms, 12, replace=False)] = True
    for a in range(n_firms):
        held[rng.choice(n_investors, 12, replace=False), a] = True
    rows, cols = np.nonzero(held)
    lam = rng.normal(0, 1, (n_investors, rank))
    x = rng.normal(0, 1, (n_firms, rank))
    log_h = (
        10
        + (lam[rows] * x[cols]).sum(axis=1)
        + rng.normal(0, 0.5, n_investors)[rows]
        + rng.normal(0, 0.5, n_firms)[cols]
        + rng.normal(0, noise, len(rows))
    )
    dollars = np.exp(log_h)
    return pd.DataFrame(
        {
            "quarter": Q,
            "investor_id": [f"s12_{i:03d}" for i in rows],
            "permco": 1000 + cols,
            "dollar_holding": dollars,
            "log_h": np.log(dollars),
        }
    )


def _data_and_init(k=2, **kwargs):
    data = positions(_holdings(**kwargs))
    n_inv, n_firm = len(data["investors"]), len(data["firms"])
    init = rs_l_0_init(data["rows"], data["cols"], data["h"], n_inv, n_firm, k)
    return data, init, n_inv, n_firm


# ---------------------------------------------------------------- folds


def test_assign_folds_balanced_within_investor():
    data = positions(_holdings())
    rows, n_inv = data["rows"], len(data["investors"])
    folds = assign_folds(rows, n_inv, 4, quarter_seed(QUARTER))
    assert set(np.unique(folds)) == {0, 1, 2, 3}
    counts = pd.crosstab(rows, folds).to_numpy()
    assert (counts.max(axis=1) - counts.min(axis=1) <= 1).all()


def test_assign_folds_reproducible_and_ignore_row_order():
    h = _holdings()
    a = positions(h)
    b = positions(h.sample(frac=1, random_state=3))
    seed = quarter_seed(QUARTER)
    fa = assign_folds(a["rows"], len(a["investors"]), 4, seed)
    fb = assign_folds(b["rows"], len(b["investors"]), 4, quarter_seed(QUARTER))
    np.testing.assert_array_equal(fa, fb)
    other = assign_folds(a["rows"], len(a["investors"]), 4, quarter_seed("2022Q3"))
    assert (fa != other).any()


# ---------------------------------------------------------------- RS-L-0 start


def test_rs_l_0_init_matches_rs_l_0_on_full_sample():
    h = _holdings()
    data, init, _, _ = _data_and_init(k=3)
    matrix, _, _ = build_matrix(h, "rs_l_0")
    x, lam, _ = rs_pca_embeddings(matrix, 3)
    np.testing.assert_allclose(init["x"], x, atol=1e-10)
    np.testing.assert_allclose(init["lam"], lam, atol=1e-10)
    # h has firm means zero, so the asset fixed effect of RS-L-0 is zero.
    np.testing.assert_allclose(init["delta_a"], 0, atol=1e-12)
    assert (init["delta_i"] == 0).all()


# ---------------------------------------------------------------- ALS


def test_als_lowers_objective_and_converges():
    data, init, n_inv, n_firm = _data_and_init()
    args = (data["rows"], data["cols"], data["h"], n_inv, n_firm)
    one = als(*args, init, 0.1, 0.1, max_iter=1)
    fit = als(*args, init, 0.1, 0.1)
    assert fit["converged"] and fit["objective"] <= one["objective"]
    # Rank-2 data with small noise: the model explains most of h.
    resid = data["h"] - predict(fit, data["rows"], data["cols"])
    assert 1 - resid.var() / data["h"].var() > 0.8


def test_als_satisfies_first_order_conditions():
    """At the converged fit, one more investor step (B4) or asset step changes nothing.

    The asset step solves (B7), summing only over the investors that hold the
    firm. (B8) as printed sums lambda_bar'lambda_bar over every investor, which
    does not solve (B7).
    """
    data, init, n_inv, n_firm = _data_and_init()
    rows, cols, h = data["rows"], data["cols"], data["h"]
    eta = 0.5
    fit = als(rows, cols, h, n_inv, n_firm, init, eta, eta, tol=1e-13, max_iter=5000)
    k = fit["x"].shape[1]
    ridge = eta * len(h) * h.var() / (n_inv * k)
    for i in range(n_inv):
        mask = rows == i
        x_bar = np.hstack([fit["x"][cols[mask]], np.ones((mask.sum(), 1))])
        target = h[mask] - fit["delta_a"][cols[mask]]
        penalty = np.diag([ridge] * k + [0.0])
        b = np.linalg.solve(x_bar.T @ x_bar + penalty, x_bar.T @ target)
        np.testing.assert_allclose(b[:k], fit["lam"][i], atol=1e-5)
        np.testing.assert_allclose(b[k], fit["delta_i"][i], atol=1e-5)
    ridge_x = eta * len(h) * h.var() / (n_firm * k)
    for a in range(n_firm):
        mask = cols == a
        lam_bar = np.hstack([fit["lam"][rows[mask]], np.ones((mask.sum(), 1))])
        target = h[mask] - fit["delta_i"][rows[mask]]
        penalty = np.diag([ridge_x] * k + [0.0])
        b = np.linalg.solve(lam_bar.T @ lam_bar + penalty, lam_bar.T @ target)
        np.testing.assert_allclose(b[:k], fit["x"][a], atol=1e-5)
        np.testing.assert_allclose(b[k], fit["delta_a"][a], atol=1e-5)


def test_als_depends_on_etas_through_their_product():
    data, init, n_inv, n_firm = _data_and_init()
    args = (data["rows"], data["cols"], data["h"], n_inv, n_firm, init)
    kw = {"tol": 1e-12, "max_iter": 5000}
    equal = als(*args, 0.4, 0.4, **kw)
    skewed = als(*args, 1.6, 0.1, **kw)
    np.testing.assert_allclose(
        predict(equal, data["rows"], data["cols"]),
        predict(skewed, data["rows"], data["cols"]),
        atol=1e-4,
    )


def test_als_rejects_firm_without_positions():
    data, init, n_inv, n_firm = _data_and_init()
    keep = data["cols"] != 0
    with pytest.raises(ValueError, match="firms have no positions"):
        als(
            data["rows"][keep],
            data["cols"][keep],
            data["h"][keep],
            n_inv,
            n_firm,
            init,
            0.1,
            0.1,
        )


# ---------------------------------------------------------------- CV


def test_cross_validate_table_and_choice():
    data, _, n_inv, _ = _data_and_init()
    folds = assign_folds(data["rows"], n_inv, 4, quarter_seed(QUARTER))
    cv = cross_validate(data, 2, folds, GRID)
    assert len(cv) == 4 * len(GRID)
    assert set(cv.fold) == {0, 1, 2, 3} and set(cv.eta) == set(GRID)
    assert (cv.mse > 0).all() and cv.converged.all()
    assert choose_eta(cv) in GRID


def test_choose_eta_picks_smallest_mean_error():
    cv = pd.DataFrame(
        {"fold": [0, 1, 0, 1], "eta": [0.1, 0.1, 1.0, 1.0], "mse": [3, 1, 2, 1.5]}
    )
    assert choose_eta(cv) == 1.0


# ---------------------------------------------------------------- normalization


def test_normalize():
    rng = np.random.default_rng(1)
    lam, x = rng.normal(size=(50, 3)), rng.normal(size=(20, 3)) * [3, 1, 0.2]
    lam_n, x_n = normalize(lam, x)
    np.testing.assert_allclose(x_n.T @ x_n / 20, np.eye(3), atol=1e-12)
    np.testing.assert_allclose(lam_n @ x_n.T, lam @ x.T, atol=1e-12)
    gram = lam_n.T @ lam_n
    np.testing.assert_allclose(gram, np.diag(np.diag(gram)), atol=1e-10)
    assert (np.diff(np.diag(gram)) <= 0).all()
    largest = x_n[np.abs(x_n).argmax(axis=0), np.arange(3)]
    assert (largest > 0).all()


# ---------------------------------------------------------------- tables


def _estimate(h=None, k=2):
    return estimate_quarter(
        _holdings() if h is None else h,
        QUARTER,
        k,
        min_degree=3,
        n_folds=4,
        eta_grid=GRID,
    )


def test_estimate_quarter_tables():
    h = _holdings()
    tables, est = _estimate(h)
    emb = ["emb_0", "emb_1"]
    asset, investor = tables["asset"], tables["investor"]
    assert list(asset.columns) == ["quarter", "permco"] + emb
    assert list(investor.columns) == ["quarter", "investor_id"] + emb
    assert set(asset.permco) == set(h.permco) and asset.permco.is_unique
    assert set(investor.investor_id) == set(h.investor_id)
    assert (asset.quarter == Q).all() and (investor.quarter == Q).all()
    x = asset[emb].to_numpy()
    np.testing.assert_allclose(x.T @ x / len(x), np.eye(2), atol=1e-10)
    assert est["eta_lambda"] == est["eta_x"] and est["eta_lambda"] in GRID
    assert [row["eta"] for row in est["cv"]] == list(GRID)
    assert est["converged"] and est["r2_in_sample"] > 0.8


def test_estimate_quarter_is_deterministic():
    h = _holdings()
    first, _ = _estimate(h)
    second, _ = _estimate(h.sample(frac=1, random_state=1))
    for name in TABLES:
        pd.testing.assert_frame_equal(first[name], second[name])


def test_estimate_quarter_rejects_too_many_dimensions():
    with pytest.raises(ValueError, match="n_dimensions"):
        _estimate(k=40)


# ---------------------------------------------------------------- run


def test_run_writes_tables_and_metadata(tmp_path):
    h = _holdings()
    (tmp_path / "in").mkdir()
    h.to_parquet(tmp_path / "in" / f"{QUARTER}.parquet", index=False)
    run(
        QUARTER,
        2,
        tmp_path / "in",
        tmp_path / "out",
        min_degree=3,
        n_folds=4,
        eta_grid=GRID,
    )

    model_dir = tmp_path / "out" / model_name(2)
    assert model_dir.name == "rs_l_k2"
    meta = json.loads((model_dir / METADATA / f"{QUARTER}.json").read_text())
    assert meta["model"] == "rs_l_k2" and meta["quarter"] == QUARTER
    assert meta["input"]["file_sha256"] == file_sha256(
        tmp_path / "in" / f"{QUARTER}.parquet"
    )
    assert meta["input"]["content_sha256"] == content_sha256(h)
    assert meta["parameters"]["n_dimensions"] == 2
    assert meta["parameters"]["n_folds"] == 4
    assert meta["parameters"]["eta_grid"] == list(GRID)
    assert meta["estimation"]["eta_lambda"] in GRID
    assert set(meta["code"]) >= {"commit", "dirty"}
    for name in TABLES:
        path = model_dir / name / f"{QUARTER}.parquet"
        assert meta["outputs"][name]["sha256"] == file_sha256(path)
    assert not (model_dir / "components").exists()


def test_run_rejects_file_of_other_quarter(tmp_path):
    (tmp_path / "in").mkdir()
    _holdings().to_parquet(tmp_path / "in" / "2022Q3.parquet", index=False)
    with pytest.raises(ValueError, match="other quarter"):
        run("2022Q3", 2, tmp_path / "in", tmp_path / "out", min_degree=3)


# ---------------------------------------------------------------- saved outputs

DATA_DIR = Path(config("DATA_DIR"))
SAVED = sorted(DATA_DIR.glob("embeddings/rs_l_k*/asset/*.parquet"))


@pytest.mark.skipif(not SAVED, reason="no saved RS-L embeddings")
# ids as a list, not a function: with no saved files pytest would call the
# function on a placeholder and fail at collection (as on CI, which has no data).
@pytest.mark.parametrize(
    "asset_path", SAVED, ids=[f"{p.parts[-3]}-{p.stem}" for p in SAVED]
)
def test_saved_rs_l_matches_preprocessed_universe(asset_path):
    quarter, model_dir = asset_path.stem, asset_path.parents[1]
    k = int(model_dir.name.removeprefix("rs_l_k"))
    holdings = pd.read_parquet(
        DATA_DIR / "preprocessed" / "holdings" / f"{quarter}.parquet",
        columns=["investor_id", "permco"],
    )
    asset = pd.read_parquet(asset_path)
    investor = pd.read_parquet(model_dir / "investor" / f"{quarter}.parquet")

    assert set(asset.permco) == set(holdings.permco)
    assert set(investor.investor_id) == set(holdings.investor_id)
    assert asset.permco.is_unique and investor.investor_id.is_unique
    emb = [f"emb_{j}" for j in range(k)]
    assert [c for c in asset.columns if c.startswith("emb_")] == emb
    for table in (asset, investor):
        assert np.isfinite(table[emb].to_numpy()).all()
    x = asset[emb].to_numpy()
    np.testing.assert_allclose(x.T @ x / len(x), np.eye(k), atol=1e-8)


@pytest.mark.skipif(not SAVED, reason="no saved RS-L embeddings")
@pytest.mark.parametrize(
    "asset_path", SAVED, ids=[f"{p.parts[-3]}-{p.stem}" for p in SAVED]
)
def test_saved_rs_l_metadata_matches_current_files(asset_path):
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
