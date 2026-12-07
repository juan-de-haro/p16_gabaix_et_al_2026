"""Tests for the return comovement benchmark, on synthetic firms and returns.

uv run pytest tests/test_return_comovement.py
"""

import json

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge

from benchmarks import return_comovement as rc
from benchmarks.return_comovement import (
    CHARACTERISTICS,
    TABLES,
    benchmark_quarters,
    bootstrap_r2,
    cv_folds,
    cv_r2,
    embedding_quarter,
    evaluate,
    in_period_returns,
    load_characteristics,
    load_embeddings,
    month_scores,
    output_path,
    quarter_months,
    r2_var,
    return_quarters,
    ridge_fit,
    run,
    split_firms,
    summarize,
)

QUARTER = "2022Q4"  # return quarter t; embeddings of 2022Q3
N_FIRMS = 400
SYNTHETIC_MODELS = {
    "placebo": (6, 10),
    "beta": (1,),
    "chars": (6,),
    "rs_binary": (6, 10),
    "rs_l_min": (4, 6, 16),
    "rs_l": (6, 10),
}


def _quiet(*_):
    pass


def _firms(n=N_FIRMS):
    return np.arange(1000, 1000 + 7 * n, 7)


def _firm_quarterly(quarter, firms, seed=1):
    rng = np.random.default_rng(seed)
    n = len(firms)
    frame = pd.DataFrame(
        {
            "quarter": pd.Period(quarter, freq="Q").end_time.normalize(),
            "permco": firms,
            "beta_60m": rng.normal(1, 0.4, n),
            "log_me": rng.normal(8, 1.5, n),
            "log_be_me": rng.normal(-0.7, 0.6, n),
            "at_gr1": rng.normal(0.08, 0.2, n),
            "gp_at": rng.normal(0.3, 0.15, n),
            "ret_12_1": rng.normal(0.05, 0.3, n),
        }
    )
    return frame


def _embedding_table(quarter, firms, k, seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(len(firms), k))
    table = pd.DataFrame(x, columns=[f"emb_{j}" for j in range(k)])
    table.insert(0, "permco", firms)
    table.insert(0, "quarter", pd.Period(quarter, freq="Q").end_time.normalize())
    return table


def _embeddings(quarter, firms):
    """Saved asset tables of the embedding quarter, keyed as evaluate expects."""
    s = embedding_quarter(quarter)
    return {
        ("placebo", 10): _embedding_table(s, firms, 10, seed=11),
        ("rs_binary", 10): _embedding_table(s, firms, 10, seed=12),
        ("rs_l_min", 16): _embedding_table(s, firms, 16, seed=13),
    }


def _firm_monthly(quarter, firms, embeddings, seed=2, noise=0.08):
    """Returns with a factor structure on the RS-L-Min embeddings: r = x f + e."""
    rng = np.random.default_rng(seed)
    x = embeddings[("rs_l_min", 16)].set_index("permco").loc[firms].to_numpy()[:, 1:4]
    rows = []
    for month in quarter_months(quarter):
        f = rng.normal(0, 0.03, 3)
        r = 0.01 + x.astype(float) @ f + rng.normal(0, noise, len(firms))
        rows.append(pd.DataFrame({"month": month, "permco": firms, "ret": r}))
    return pd.concat(rows, ignore_index=True)


@pytest.fixture
def synthetic():
    firms = _firms()
    s = embedding_quarter(QUARTER)
    embeddings = _embeddings(QUARTER, firms)
    return {
        "firms": firms,
        "firm_quarterly": _firm_quarterly(s, firms),
        "embeddings": embeddings,
        "firm_monthly": _firm_monthly(QUARTER, firms, embeddings),
    }


def _evaluate(data, models=SYNTHETIC_MODELS, **changes):
    inputs = {**data, **changes}
    with pytest.warns(UserWarning):
        return evaluate(
            QUARTER,
            inputs["firm_quarterly"],
            inputs["firm_monthly"],
            inputs["embeddings"],
            models,
            log=_quiet,
        )


# ---------------------------------------------------------------- quarters


def test_return_quarters_need_the_previous_quarter_in_the_sample():
    start, end = pd.Timestamp("2022-01-01"), pd.Timestamp("2022-12-31")
    assert return_quarters(start, end) == ["2022Q2", "2022Q3", "2022Q4"]
    # A partial first or last quarter is not in the sample.
    assert return_quarters(pd.Timestamp("2022-02-01"), end) == ["2022Q3", "2022Q4"]
    assert embedding_quarter("2023Q1") == "2022Q4"


def test_return_quarters_of_each_period():
    # t - 1 and t must both be in the period.
    assert not in_period_returns("2005Q1", "replication")
    assert in_period_returns("2005Q2", "replication")
    assert in_period_returns("2022Q4", "replication")
    assert not in_period_returns("2023Q1", "replication")
    assert not in_period_returns("2023Q1", "update")
    assert in_period_returns("2023Q2", "update")
    assert in_period_returns("2025Q4", "update")
    assert not in_period_returns("2026Q1", "update")


def test_benchmark_quarters_skip_the_first_quarter_of_each_period(monkeypatch):
    monkeypatch.setattr(
        "benchmarks.return_comovement.config",
        lambda name: {"START_DATE": "2005-01-01", "END_DATE": "2025-12-31"}[name],
    )
    quarters = benchmark_quarters()
    assert quarters[0] == "2005Q2" and quarters[-1] == "2025Q4"
    assert "2022Q4" in quarters and "2023Q1" not in quarters and "2023Q2" in quarters
    assert len(quarters) == (18 * 4 - 1) + (3 * 4 - 1)


def test_quarter_months_are_month_ends():
    assert quarter_months("2022Q4") == [
        pd.Timestamp("2022-10-31"),
        pd.Timestamp("2022-11-30"),
        pd.Timestamp("2022-12-31"),
    ]


# ---------------------------------------------------------------- split


def test_split_is_80_20_deterministic_and_order_free():
    firms = _firms()
    split = split_firms(firms, QUARTER)
    again = split_firms(firms[::-1], QUARTER)
    pd.testing.assert_frame_equal(split, again)
    assert split["split"].eq("test").sum() == round(0.2 * len(firms))
    assert split["permco"].is_unique


def test_cv_folds_cover_ten_folds_evenly():
    folds = cv_folds(1000, QUARTER)
    assert np.array_equal(np.bincount(folds), np.full(10, 100))
    assert np.array_equal(folds, cv_folds(1000, QUARTER))


# ---------------------------------------------------------------- regression


def test_ridge_fit_matches_sklearn_with_unpenalized_intercept():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(200, 5))
    y = x @ rng.normal(size=5) + 0.3 + rng.normal(size=200)
    slopes, intercepts = ridge_fit(x, y, [0.5, 50.0])
    for j, alpha in enumerate([0.5, 50.0]):
        model = Ridge(alpha=alpha).fit(x, y)
        np.testing.assert_allclose(slopes[:, j], model.coef_, atol=1e-10)
        np.testing.assert_allclose(intercepts[j], model.intercept_, atol=1e-10)


def test_r2_var_is_eq_17_column_by_column():
    rng = np.random.default_rng(0)
    r = rng.normal(size=50)
    fitted = np.column_stack([r, np.full(50, 3.0), r + 1.0, np.zeros(50)])
    out = r2_var(r, fitted)
    assert out.shape == (4,)
    # Perfect, constant, perfect up to a constant (Var ignores the mean), zero.
    np.testing.assert_allclose(out, [1.0, 0.0, 1.0, 0.0], atol=1e-12)


def test_cv_r2_is_positive_with_signal_and_not_without():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(500, 3))
    folds = rng.permutation(500) % 10
    signal = x @ rng.normal(size=(3, 3)) + rng.normal(size=(500, 3))
    noise = rng.normal(size=(500, 3))
    alphas = np.logspace(-2, 6, 17)
    assert cv_r2(x, signal, folds, alphas).max() > 0.3
    cv = cv_r2(x, noise, folds, alphas)
    assert cv.max() < 0.01
    # Noise is best fitted by shrinking the slopes to 0, the top of the grid.
    assert np.argmax(cv) >= len(alphas) - 3


def test_bootstrap_with_every_firm_once_equals_the_point_estimate():
    rng = np.random.default_rng(0)
    r = rng.normal(size=(60, 3))
    r[5, 1] = np.nan
    fitted = np.where(np.isfinite(r), 0.5 * np.nan_to_num(r), np.nan)
    point, _ = month_scores(r, fitted)
    draws = np.vstack([np.arange(60), rng.permutation(60)])
    boot = bootstrap_r2(r, fitted, draws)
    np.testing.assert_allclose(boot[0], point, atol=1e-12)
    np.testing.assert_allclose(boot[1], point, atol=1e-12)


# ---------------------------------------------------------------- inputs


def test_characteristics_are_winsorized_except_beta_and_size():
    firms = _firms()
    frame = _firm_quarterly("2022Q3", firms)
    frame.loc[0, ["beta_60m", "log_me", "at_gr1"]] = [50.0, 50.0, 50.0]
    chars = load_characteristics(frame, firms)
    assert chars.shape == (len(firms), len(CHARACTERISTICS))
    assert chars[0, 0] == 50.0 and chars[0, 1] == 50.0
    assert chars[0, 3] < 50.0
    # log market-to-book is minus log book-to-market, then winsorized.
    low, high = (-frame["log_be_me"]).quantile([0.01, 0.99])
    np.testing.assert_allclose(chars[:, 2], (-frame["log_be_me"]).clip(low, high))


def test_load_embeddings_raises_on_a_missing_firm_or_dimension():
    firms = _firms(30)
    table = _embedding_table("2022Q3", firms, 6, seed=0)
    with pytest.raises(ValueError, match="lack embeddings"):
        load_embeddings(table.iloc[1:], firms, 6)
    with pytest.raises(ValueError, match="fewer than 10"):
        load_embeddings(table, firms, 10)


# ---------------------------------------------------------------- evaluate


def test_evaluate_scores_signal_above_placebo(synthetic):
    tables, checks = _evaluate(synthetic)
    results = tables["results"].set_index(["model", "spec", "n_dimensions"])
    signal = results.loc[("rs_l_min", "embeddings", 16), "rc"]
    placebo = results.loc[("placebo", "embeddings", 10), "rc"]
    assert signal > 0.1
    assert abs(placebo) < 0.01
    assert checks["failures"] == []
    # The placebo's penalty shrinks it: CV puts it near the top of the grid.
    assert results.loc[("placebo", "embeddings", 10), "alpha"] >= 1e3


def test_evaluate_leaves_out_models_without_saved_embeddings(synthetic):
    tables, checks = _evaluate(synthetic)
    assert "rs_l" not in set(tables["results"]["model"])
    assert "rs_l" in checks["skipped"]
    assert any("RS-L not estimated" in w for w in checks["warnings"])


def test_evaluate_writes_plus_chars_for_the_large_models(synthetic):
    tables, _ = _evaluate(synthetic)
    plus = tables["results"][tables["results"]["spec"].eq("plus_chars")]
    assert set(plus["model"]) == {"placebo", "rs_binary"}
    assert (plus["n_regressors"] == 10 + len(CHARACTERISTICS)).all()
    assert set(plus["size"]) == {"plus_chars"}


def test_sizes_label_the_bars_of_figures_9_and_11(synthetic):
    tables, _ = _evaluate(synthetic)
    sizes = tables["results"].set_index(["model", "spec", "n_dimensions"])["size"]
    assert sizes[("beta", "embeddings", 1)] == "base"
    assert sizes[("chars", "embeddings", 6)] == "base"
    assert sizes[("rs_binary", "embeddings", 6)] == "base"
    assert sizes[("rs_binary", "embeddings", 10)] == "large"
    assert sizes[("rs_l_min", "embeddings", 16)] == "high_dim"


def test_test_returns_do_not_reach_the_fit(synthetic):
    """Changing the test firms' returns moves neither alpha nor the training fit."""
    tables, _ = _evaluate(synthetic)
    split = tables["split"]
    test = split.loc[split["split"].eq("test"), "permco"]
    shocked = synthetic["firm_monthly"].copy()
    is_test = shocked["permco"].isin(test)
    shocked.loc[is_test, "ret"] = np.random.default_rng(9).normal(0, 1.0, is_test.sum())
    other, _ = _evaluate(synthetic, firm_monthly=shocked)
    pd.testing.assert_frame_equal(tables["alpha_cv"], other["alpha_cv"])
    columns = ["model", "spec", "n_dimensions", "month", "alpha", "intercept"]
    pd.testing.assert_frame_equal(tables["monthly"][columns], other["monthly"][columns])
    # The scores do move: they are computed on the test firms.
    assert not np.allclose(tables["monthly"]["r2"], other["monthly"]["r2"])


def test_a_firm_without_a_return_drops_out_of_that_month_only(synthetic):
    monthly = synthetic["firm_monthly"].copy()
    months = quarter_months(QUARTER)
    gone = monthly["month"].eq(months[1]) & monthly["permco"].isin(
        synthetic["firms"][:40]
    )
    monthly = monthly[~gone]
    tables, checks = _evaluate(synthetic, firm_monthly=monthly)
    assert checks["firms_with_return_by_month"] == [N_FIRMS, N_FIRMS - 40, N_FIRMS]
    month_table = tables["monthly"][tables["monthly"]["model"].eq("beta")]
    counts = (month_table["n_train_firms"] + month_table["n_test_firms"]).tolist()
    assert counts == [N_FIRMS, N_FIRMS - 40, N_FIRMS]


def test_evaluate_raises_when_a_month_has_no_returns(synthetic):
    monthly = synthetic["firm_monthly"]
    monthly = monthly[monthly["month"].ne(quarter_months(QUARTER)[2])]
    with pytest.raises(ValueError, match="is firm_monthly built"):
        evaluate(
            QUARTER,
            synthetic["firm_quarterly"],
            monthly,
            synthetic["embeddings"],
            SYNTHETIC_MODELS,
            log=_quiet,
        )


def test_every_model_is_scored_on_the_same_sample(synthetic):
    tables, _ = _evaluate(synthetic)
    assert tables["results"]["sample_sha256"].nunique() == 1
    predictions = tables["predictions"]
    firms = predictions.groupby(["model", "spec", "n_dimensions"])["permco"].apply(
        lambda s: tuple(sorted(s))
    )
    assert firms.nunique() == 1


# ---------------------------------------------------------------- run, summary


def _write_inputs(data_dir, quarter, data):
    s = embedding_quarter(quarter)
    fq = data_dir / "preprocessed" / "firm_quarterly" / f"{s}.parquet"
    fq.parent.mkdir(parents=True, exist_ok=True)
    data["firm_quarterly"].to_parquet(fq, index=False)
    holdings = data_dir / "preprocessed" / "holdings" / f"{s}.parquet"
    holdings.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {"investor_id": ["s12_1"], "permco": [data["firm_quarterly"].permco.iloc[0]]}
    ).to_parquet(holdings, index=False)
    investors = data_dir / "preprocessed" / "investors" / f"{s}.parquet"
    investors.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "investor_id": ["s12_1"],
            "fdate": [pd.Period(s, freq="Q").end_time.normalize()],
        }
    ).to_parquet(investors, index=False)
    for (model, k), table in data["embeddings"].items():
        path = rc.embedding_path(model, k, s, data_dir)
        path.parent.mkdir(parents=True, exist_ok=True)
        table.to_parquet(path, index=False)
        meta = path.parent.parent / "metadata" / f"{s}.json"
        meta.parent.mkdir(parents=True, exist_ok=True)
        meta.write_text(
            json.dumps(
                {
                    "input": {"file_sha256": rc.file_sha256(holdings)},
                    "outputs": {"asset": {"sha256": rc.file_sha256(path)}},
                }
            )
        )


def test_stale_embedding_rejected(tmp_path):
    quarter = "2022Q4"
    firms = _firms()
    _write_inputs(
        tmp_path,
        quarter,
        {
            "firm_quarterly": _firm_quarterly("2022Q3", firms),
            "embeddings": _embeddings(quarter, firms),
        },
    )
    inputs = rc.input_paths(quarter, tmp_path, SYNTHETIC_MODELS)
    used = {key: p for key, p in inputs["embeddings"].items() if p.exists()}
    rc.validate_embedding_provenance(inputs, used)
    inputs["holdings"].write_bytes(b"changed")
    with pytest.raises(ValueError, match="stale holdings"):
        rc.validate_embedding_provenance(inputs, used)


@pytest.mark.parametrize(
    "missing", ["input", "file_sha256", "outputs", "asset", "sha256"]
)
def test_incomplete_embedding_metadata_names_missing_hash(tmp_path, missing):
    quarter = "2022Q4"
    firms = _firms()
    _write_inputs(
        tmp_path,
        quarter,
        {
            "firm_quarterly": _firm_quarterly("2022Q3", firms),
            "embeddings": _embeddings(quarter, firms),
        },
    )
    inputs = rc.input_paths(quarter, tmp_path, SYNTHETIC_MODELS)
    key = ("rs_binary", 10)
    asset = inputs["embeddings"][key]
    meta_path = asset.parent.parent / "metadata" / f"{embedding_quarter(quarter)}.json"
    meta = json.loads(meta_path.read_text())
    if missing == "input":
        del meta["input"]
    elif missing == "file_sha256":
        del meta["input"]["file_sha256"]
    elif missing == "outputs":
        del meta["outputs"]
    elif missing == "asset":
        del meta["outputs"]["asset"]
    else:
        del meta["outputs"]["asset"]["sha256"]
    meta_path.write_text(json.dumps(meta))
    expected = (
        "input.file_sha256"
        if missing in ("input", "file_sha256")
        else "outputs.asset.sha256"
    )
    with pytest.raises(ValueError) as error:
        rc.validate_embedding_provenance(inputs, {key: asset})
    assert "rs_binary" in str(error.value) and expected in str(error.value)


def test_missing_metadata_and_modified_asset_rejected(tmp_path):
    quarter = "2022Q4"
    firms = _firms()
    _write_inputs(
        tmp_path,
        quarter,
        {
            "firm_quarterly": _firm_quarterly("2022Q3", firms),
            "embeddings": _embeddings(quarter, firms),
        },
    )
    inputs = rc.input_paths(quarter, tmp_path, SYNTHETIC_MODELS)
    key = ("rs_binary", 10)
    asset = inputs["embeddings"][key]
    metadata = asset.parent.parent / "metadata" / f"{embedding_quarter(quarter)}.json"
    backup = metadata.read_text()
    metadata.unlink()
    with pytest.raises(
        FileNotFoundError, match="rs_binary.*missing embedding metadata"
    ):
        rc.validate_embedding_provenance(inputs, {key: asset})
    metadata.write_text(backup)
    asset.write_bytes(b"modified")
    with pytest.raises(ValueError, match="rs_binary.*asset output hash mismatch"):
        rc.validate_embedding_provenance(inputs, {key: asset})


def test_vintage_warning_threshold_and_missing():
    data = {
        "status": "available",
        "n_investors": 100,
        "missing_fdate": 0,
        "after_embedding_quarter": 20,
        "after_return_quarter": 1,
    }
    assert rc.vintage_warning(data) is None  # exactly 1%, not greater
    assert "exceeds 1%" in rc.vintage_warning({**data, "after_return_quarter": 2})
    assert "missing" in rc.vintage_warning({**data, "missing_fdate": 1})
    assert "unavailable" in rc.vintage_warning({"status": "unavailable"})
    assert "no retained" in rc.vintage_warning({**data, "n_investors": 0})


def test_vintage_diagnostic_counts_late_and_missing(tmp_path):
    h = tmp_path / "holdings.parquet"
    i = tmp_path / "investors.parquet"
    pd.DataFrame({"investor_id": ["a", "b", "c"]}).to_parquet(h)
    pd.DataFrame(
        {
            "investor_id": ["a", "b"],
            "fdate": pd.to_datetime(["2022-09-30", "2023-06-30"]),
        }
    ).to_parquet(i)
    result = rc.vintage_diagnostic("2022Q4", h, i)
    assert (
        result["after_embedding_quarter"],
        result["after_return_quarter"],
        result["missing_fdate"],
    ) == (1, 1, 1)


def _write_firm_monthly(data_dir, frames):
    path = data_dir / "clean" / "crsp" / "firm_monthly.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(frames, ignore_index=True).to_parquet(path, index=False)


@pytest.fixture
def two_quarters(tmp_path):
    """Saved results of 2022Q3 and 2022Q4 in tmp_path."""
    data_dir, out_dir = tmp_path / "data", tmp_path / "out"
    firms = _firms()
    monthly = []
    for i, quarter in enumerate(("2022Q3", "2022Q4")):
        s = embedding_quarter(quarter)
        embeddings = _embeddings(quarter, firms)
        data = {
            "firm_quarterly": _firm_quarterly(s, firms, seed=i),
            "embeddings": embeddings,
        }
        _write_inputs(data_dir, quarter, data)
        monthly.append(_firm_monthly(quarter, firms, embeddings, seed=10 + i))
    _write_firm_monthly(data_dir, monthly)
    for quarter in ("2022Q3", "2022Q4"):
        with pytest.warns(UserWarning):
            run(quarter, data_dir, out_dir, SYNTHETIC_MODELS, log=_quiet)
    return data_dir, out_dir


def test_run_writes_every_table_and_the_metadata(two_quarters):
    data_dir, out_dir = two_quarters
    for table in TABLES:
        assert output_path(table, "2022Q4", out_dir).exists()
    meta = json.loads((out_dir / "metadata" / "2022Q4.json").read_text())
    assert meta["embedding_quarter"] == "2022Q3"
    assert meta["input"]["firm_quarterly"]["path"] == (
        "preprocessed/firm_quarterly/2022Q3.parquet"
    )
    assert set(meta["outputs"]) == set(TABLES)
    assert meta["checks"]["test_firms_in_training_sample"] == 0


def test_summary_averages_every_month_and_pairs_the_draws(two_quarters):
    _, out_dir = two_quarters
    tables = summarize(["2022Q3", "2022Q4"], out_dir, log=_quiet)
    results = tables["results"]
    sample = results[results["window"].eq("replication")].set_index(
        ["model", "spec", "n_dimensions"]
    )
    monthly = pd.concat(
        pd.read_parquet(output_path("monthly", q, out_dir))
        for q in ("2022Q3", "2022Q4")
    )
    beta = monthly[monthly["model"].eq("beta")]["r2"]
    assert sample.loc[("beta", "embeddings", 1), "rc"] == pytest.approx(beta.mean())
    assert sample.loc[("beta", "embeddings", 1), "n_months"] == 6
    assert (sample["rc_se"] > 0).all()
    diff = tables["differences"]
    row = diff[
        diff["window"].eq("replication")
        & diff["model_a"].eq("placebo")
        & diff["model_b"].eq("rs_l_min")
        & diff["n_dimensions_a"].eq(6)
        & diff["n_dimensions_b"].eq(16)
    ].iloc[0]
    expected = (
        sample.loc[("placebo", "embeddings", 6), "rc"]
        - sample.loc[("rs_l_min", "embeddings", 16), "rc"]
    )
    assert row["rc_diff"] == pytest.approx(expected)
    # Paired: the SE is that of the per-draw differences of the pooled RC (the
    # mean over every month of the window), recomputed here from the saved
    # bootstrap tables.
    boot = pd.concat(
        pd.read_parquet(output_path("bootstrap", q, out_dir))
        for q in ("2022Q3", "2022Q4")
    )
    pooled = boot.groupby(["model", "n_dimensions", "spec", "draw"])["r2"].mean()
    a = pooled.loc[("placebo", 6, "embeddings")]
    b = pooled.loc[("rs_l_min", 16, "embeddings")]
    assert row["rc_diff_se"] == pytest.approx((a - b).std(ddof=1))
    assert (out_dir / "summary" / "metadata.json").exists()


def test_summary_keeps_only_results_scored_in_every_quarter(two_quarters):
    _, out_dir = two_quarters
    path = output_path("monthly", "2022Q3", out_dir)
    monthly = pd.read_parquet(path)
    monthly[~monthly["model"].eq("rs_binary")].to_parquet(path, index=False)
    with pytest.warns(UserWarning, match="rs_binary embeddings K=6"):
        tables = summarize(["2022Q3", "2022Q4"], out_dir, log=_quiet)
    assert "rs_binary" not in set(tables["results"]["model"])


def test_summary_raises_on_a_quarter_without_results(two_quarters):
    _, out_dir = two_quarters
    with pytest.raises(FileNotFoundError, match="2022Q2"):
        summarize(["2022Q2", "2022Q3"], out_dir, log=_quiet)
