"""Tests for make_placebo_embeddings.py.

Unit tests use small synthetic holdings. Output tests check the saved placebo
embeddings in DATA_DIR/embeddings/placebo against the preprocessed holdings and
are skipped when they do not exist yet.

    uv run pytest tests/test_placebo_embeddings.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from embeddings.make_placebo_embeddings import (
    METADATA,
    MODEL,
    N_DIMENSIONS,
    ROOT_SEED,
    TABLES,
    draw_quarter,
    firm_universe,
    firms_sha256,
    quarter_seed,
    run,
)
from embeddings.make_rs_embeddings import file_sha256
from settings import config

Q = pd.Timestamp("2022-12-31")


def _holdings(n_investors=30, n_firms=12, seed=0):
    """Holdings where every investor holds a random subset of firms."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_investors):
        for a in rng.choice(n_firms, rng.integers(3, n_firms), replace=False):
            rows.append((f"s12_{i:03d}", 1000 + int(a)))
    frame = pd.DataFrame(rows, columns=["investor_id", "permco"])
    frame.insert(0, "quarter", Q)
    return frame


# ---------------------------------------------------------------- input checks


def test_firm_universe_is_sorted_and_unique():
    h = _holdings()
    firms = firm_universe(h.sample(frac=1, random_state=3))
    assert list(firms) == sorted(h.permco.unique())


@pytest.mark.parametrize(
    "change",
    [
        lambda h: h.drop(columns="permco"),
        lambda h: h.iloc[:0],
        lambda h: h.assign(permco=h.permco.astype(float).where(h.index > 0)),
        lambda h: h.assign(quarter=np.where(h.index == 0, Q - pd.Timedelta("1D"), Q)),
    ],
    ids=["missing column", "empty", "missing value", "two quarters"],
)
def test_firm_universe_rejects_bad_input(change):
    with pytest.raises(ValueError):
        firm_universe(change(_holdings()))


# ---------------------------------------------------------------- draws


def test_draw_quarter_shape_and_columns():
    h = _holdings()
    asset = draw_quarter(h, "2022Q4", n_dimensions=5)["asset"]
    assert list(asset.columns) == ["quarter", "permco"] + [f"emb_{k}" for k in range(5)]
    assert list(asset.permco) == sorted(h.permco.unique())
    assert (asset.quarter == Q).all()
    assert np.isfinite(asset.filter(like="emb_").to_numpy()).all()


def test_draws_are_reproducible_and_ignore_row_order():
    h = _holdings()
    first = draw_quarter(h, "2022Q4", 8)["asset"]
    second = draw_quarter(h.sample(frac=1, random_state=1), "2022Q4", 8)["asset"]
    pd.testing.assert_frame_equal(first, second)


def test_draws_follow_from_root_seed_and_quarter():
    h = _holdings()
    base = draw_quarter(h, "2022Q4", 8)["asset"].filter(like="emb_").to_numpy()
    expected = (
        np.random.default_rng(np.random.SeedSequence(ROOT_SEED, spawn_key=(2022, 4)))
        .standard_normal(base.shape[::-1])
        .T
    )
    np.testing.assert_array_equal(base, expected)

    other_quarter = draw_quarter(h, "2022Q3", 8)["asset"].filter(like="emb_")
    other_seed = draw_quarter(h, "2022Q4", 8, root_seed=1)["asset"].filter(like="emb_")
    assert not np.allclose(base, other_quarter.to_numpy())
    assert not np.allclose(base, other_seed.to_numpy())


def test_fewer_dimensions_are_the_first_columns():
    h = _holdings()
    large = draw_quarter(h, "2022Q4", 10)["asset"]
    small = draw_quarter(h, "2022Q4", 4)["asset"]
    pd.testing.assert_frame_equal(small, large.iloc[:, : 2 + 4])


def test_quarter_seed_uses_year_and_quarter():
    assert quarter_seed("2022Q4").spawn_key == (2022, 4)
    assert quarter_seed("2005Q1").entropy == ROOT_SEED


def test_draws_are_standard_normal():
    h = pd.DataFrame({"quarter": Q, "permco": np.arange(4000)})
    x = draw_quarter(h, "2022Q4", 128)["asset"].filter(like="emb_").to_numpy()
    assert abs(x.mean()) < 0.01
    assert abs(x.std() - 1) < 0.01
    corr = np.corrcoef(x, rowvar=False)
    assert np.abs(corr[np.triu_indices(128, 1)]).max() < 0.1


def test_draw_quarter_rejects_zero_dimensions():
    with pytest.raises(ValueError):
        draw_quarter(_holdings(), "2022Q4", 0)


# ---------------------------------------------------------------- run and metadata


def test_run_writes_tables_and_metadata(tmp_path):
    h = _holdings()
    (tmp_path / "in").mkdir()
    h.to_parquet(tmp_path / "in" / "2022Q4.parquet", index=False)
    run("2022Q4", 4, tmp_path / "in", tmp_path / "out")

    model_dir = tmp_path / "out" / MODEL
    meta = json.loads((model_dir / METADATA / "2022Q4.json").read_text())
    assert meta["model"] == MODEL and meta["quarter"] == "2022Q4"
    assert meta["input"]["file_sha256"] == file_sha256(
        tmp_path / "in" / "2022Q4.parquet"
    )
    assert meta["input"]["firms_sha256"] == firms_sha256(sorted(h.permco.unique()))
    assert meta["input"]["n_firms"] == h.permco.nunique()
    assert meta["parameters"]["n_dimensions"] == 4
    assert meta["parameters"]["root_seed"] == ROOT_SEED
    assert meta["parameters"]["spawn_key"] == [2022, 4]
    assert set(meta["code"]) >= {"commit", "dirty"}
    for name in TABLES:
        path = model_dir / name / "2022Q4.parquet"
        assert meta["outputs"][name]["sha256"] == file_sha256(path)


def test_run_rejects_file_of_other_quarter(tmp_path):
    (tmp_path / "in").mkdir()
    _holdings().to_parquet(tmp_path / "in" / "2022Q3.parquet", index=False)
    with pytest.raises(ValueError, match="other quarter dates"):
        run("2022Q3", 4, tmp_path / "in", tmp_path / "out")


# ---------------------------------------------------------------- saved outputs

DATA_DIR = Path(config("DATA_DIR"))
SAVED = sorted(DATA_DIR.glob(f"embeddings/{MODEL}/asset/*.parquet"))


@pytest.mark.skipif(not SAVED, reason="no saved placebo embeddings")
# ids as a list, not a function: with no saved files pytest would call the
# function on a placeholder and fail at collection (as on CI, which has no data).
@pytest.mark.parametrize("asset_path", SAVED, ids=[p.stem for p in SAVED])
def test_saved_placebo_matches_preprocessed_universe(asset_path):
    quarter = asset_path.stem
    holdings = pd.read_parquet(
        DATA_DIR / "preprocessed" / "holdings" / f"{quarter}.parquet",
        columns=["permco"],
    )
    asset = pd.read_parquet(asset_path)
    assert set(asset.permco) == set(holdings.permco)
    assert asset.permco.is_unique
    emb = [c for c in asset.columns if c.startswith("emb_")]
    assert len(emb) == N_DIMENSIONS
    assert np.isfinite(asset[emb].to_numpy()).all()


@pytest.mark.skipif(not SAVED, reason="no saved placebo embeddings")
@pytest.mark.parametrize("asset_path", SAVED, ids=[p.stem for p in SAVED])
def test_saved_placebo_metadata_matches_current_files(asset_path):
    """Fails when the placebo is older than its preprocessed input."""
    quarter, model_dir = asset_path.stem, asset_path.parents[1]
    meta_path = model_dir / METADATA / f"{quarter}.json"
    assert meta_path.exists(), f"{meta_path} missing: rerun the placebo"
    meta = json.loads(meta_path.read_text())
    holdings = DATA_DIR / "preprocessed" / "holdings" / f"{quarter}.parquet"
    assert meta["input"]["file_sha256"] == file_sha256(holdings), (
        "preprocessed holdings changed since the placebo was drawn"
    )
    for name in TABLES:
        path = model_dir / name / f"{quarter}.parquet"
        assert meta["outputs"][name]["sha256"] == file_sha256(path)
