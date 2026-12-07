"""Test embedding dimensions, common firm samples and placebos using synthetic firms."""

import numpy as np
import pandas as pd
import pytest

from benchmarks.relative_valuation.compare_embeddings import compare, select_dimensions


def sample_firms(n=60):
    rng = np.random.default_rng(91)
    log_be = rng.normal(5, 1, n)
    signal = rng.normal(size=n)
    return pd.DataFrame(
        {
            "quarter": pd.Timestamp("2022-12-31"),
            "permco": np.arange(n) + 1,
            "be": np.exp(log_be),
            "me": np.exp(0.8 * log_be + 0.5 * signal),
            "beta_60m": signal,
            "at_gr1": rng.normal(size=n),
            "gp_at": rng.normal(size=n),
            "div_at": rng.normal(size=n),
        }
    )


def vectors(firms, seed=8):
    rng = np.random.default_rng(seed)
    values = rng.normal(size=(len(firms), 12))
    return pd.concat(
        [
            firms[["quarter", "permco"]].reset_index(drop=True),
            pd.DataFrame(values, columns=[f"emb_{i}" for i in range(12)]),
        ],
        axis=1,
    )


def test_numeric_dimension_order_and_missing_dimension():
    firms = sample_firms()
    emb = vectors(firms)
    emb["emb_11"] = np.nan  # An unselected feature must not affect K=4 coverage.
    result = select_dimensions(emb, "2022Q4", 4, "rs")
    assert list(result.columns) == [
        "quarter",
        "permco",
        "emb_0",
        "emb_1",
        "emb_2",
        "emb_3",
    ]
    with pytest.raises(ValueError, match="required dimensions"):
        select_dimensions(emb, "2022Q4", 13, "rs")


def test_models_share_intersection_split_and_external_placebo():
    firms = sample_firms()
    a, b, placebo = vectors(firms), vectors(firms, 9), vectors(firms, 10)
    b = b[b.permco != 1].copy()
    placebo.loc[placebo.permco.eq(2), "emb_0"] = np.nan
    with pytest.raises(ValueError, match="common intersection"):
        compare(firms, {"a": a, "b": b}, placebo, "2022Q4")
    metrics, preds, meta = compare(
        firms, {"a": a, "b": b}, placebo, "2022Q4", allow_intersection=True
    )
    assert meta["excluded_permcos"] == [1, 2]
    assert meta["coverage"]["b"]["missing_or_nonfinite_permcos"] == [1]
    assert meta["coverage"]["__placebo__"]["missing_or_nonfinite_permcos"] == [2]
    pd.testing.assert_frame_equal(
        preds["a"][["quarter", "permco", "split", "valuation_residual"]],
        preds["b"][["quarter", "permco", "split", "valuation_residual"]],
    )
    pd.testing.assert_series_equal(preds["a"]["placebo_4"], preds["b"]["placebo_4"])
    assert set(metrics.loc[metrics.model.eq("embeddings"), "n_features"]) == {4}
    assert meta["per_model"]["a"]["placebo_source"] == "external"


def test_duplicate_keys_rejected_before_comparison():
    firms = sample_firms()
    data = vectors(firms)
    with pytest.raises(ValueError, match="duplicate keys"):
        compare(firms, {"rs": pd.concat([data, data.iloc[[0]]])}, data, "2022Q4")


def test_placebo_matches_requested_model_dimension():
    firms = sample_firms()
    inputs = vectors(firms)
    metrics, _, meta = compare(firms, {"rs": inputs}, inputs, "2022Q4", dimensions=10)
    counts = metrics.set_index("model").n_features
    assert counts["placebo_10"] == counts["embeddings"] == 10
    assert meta["placebo_dimensions"] == 10
