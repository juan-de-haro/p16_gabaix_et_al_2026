"""Check the twelve-quarter runner, its common sample and aggregate exports."""

import json

import numpy as np
import pandas as pd
import pytest

from benchmarks.relative_valuation import frozen_update as update


@pytest.fixture
def layout(tmp_path):
    data = tmp_path / "data"
    firms = tmp_path / "firm_tables"
    paths = [data / "preprocessed/holdings/2022Q4.parquet"]
    paths.extend(firms / f"{q}.parquet" for q in update.QUARTERS)
    for model in update.MODELS:
        base = data / "embeddings" / model
        paths += [base / "asset/2022Q4.parquet", base / "metadata/2022Q4.json"]
    for p in paths:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.touch()
    return data, firms, tmp_path / "output"


def pilot_result(firms, asset, metadata, holdings, *, eval_quarter, dimensions, seed):
    """Deterministic pilot-shaped inputs for the multi-quarter aggregation tests."""
    assert firms.stem == eval_quarter
    assert asset.stem == metadata.stem == holdings.stem == "2022Q4"
    assert dimensions == 4 and seed == 32800
    model = asset.parent.parent.name
    assert metadata.parent.parent.name == model
    index = update.QUARTERS.index(eval_quarter)
    n = 4 + index
    pc = update.MODELS.index(model) / 100
    scores = pd.DataFrame(
        {
            "model": [
                *update.BASELINES.values(),
                "embeddings",
                "embeddings_plus_characteristics",
            ],
            update.METRIC: [0.0, 0.01, 0.1, 0.28 + index / 100 + pc, 0.35 + pc],
        }
    )
    predictions = pd.DataFrame(
        {
            "permco": np.arange(n),
            "split": ["train"] * (n - 1) + ["test"],
            "valuation_residual": np.arange(n) / n,
            **{k: [np.nan] * (n - 1) + [0.05] for k in update.BASELINES.values()},
        }
    )
    meta = {
        "embedding_model": model,
        "evaluation_quarter": eval_quarter,
        "embedding_training_quarter": "2022Q4",
        "embedding_dimensions": dimensions,
        "evaluation": {"seed": seed},
        "input_sha256": {
            "firm_table": f"firm hash {index}",
            "embedding": f"asset hash {model}",
            "embedding_metadata": f"metadata hash {model}",
            "training_holdings": "common holdings hash",
        },
        "coverage": {
            "eligible_evaluation_firms": n + 1,
            "matched_firms": n,
            "excluded_evaluation_firms": 1,
            "match_fraction": n / (n + 1),
            "training_firms_not_in_evaluation": 1,
        },
    }
    return scores, predictions, meta


def test_full_window_and_equal_weight_annual_means(layout, monkeypatch):
    data, firms, out = layout
    monkeypatch.setattr(update, "run_pilot", pilot_result)
    update.run_update(data, out, firms)
    assert {p.name for p in out.iterdir()} == {
        "quarterly_results.csv",
        "annual_means.csv",
        "run_manifest.json",
    }
    q = pd.read_csv(out / "quarterly_results.csv")
    assert list(q.quarter) == list(update.QUARTERS)
    assert q.n_train.add(q.n_test).equals(q.matched_firms)
    assert q.coverage.to_numpy() == pytest.approx(q.matched_firms / q.eligible_firms)
    a = pd.read_csv(out / "annual_means.csv").set_index("year")
    assert list(a.index) == [2023, 2024, 2025]
    assert a.loc[2023, "rs_binary"] == pytest.approx(0.295)
    assert a.loc[2023, "coverage"] == pytest.approx(q.coverage.iloc[:4].mean())
    assert a.loc[2023, "coverage"] != pytest.approx(
        q.matched_firms.iloc[:4].sum() / q.eligible_firms.iloc[:4].sum()
    )
    for col in ("permco", "split", "valuation_residual"):
        assert col not in q.columns
        assert col not in a.columns
    manifest = json.loads((out / "run_manifest.json").read_text("utf8"))
    assert set(manifest["frozen_input_sha256"]) == set(update.MODELS)
    assert manifest["embedding_training_quarter"] == "2022Q4"
    assert list(manifest["firm_table_sha256"]) == list(update.QUARTERS)
    with pytest.raises(FileExistsError):
        update.run_update(data, out, firms)


@pytest.mark.parametrize("fault", ["split", "target", "baseline", "model", "hash"])
def test_incompatible_models_or_moving_inputs_are_rejected(layout, monkeypatch, fault):
    data, firms, out = layout

    def changed(*args, **kwargs):
        scores, pred, meta = pilot_result(*args, **kwargs)
        if (
            meta["embedding_model"] == "rs_ranks"
            and meta["evaluation_quarter"] == "2023Q2"
        ):
            if fault == "split":
                pred["split"] = pred["split"].iloc[::-1].to_list()
            if fault == "target":
                pred.loc[0, "valuation_residual"] += 0.01
            if fault == "baseline":
                scores.loc[scores.model.eq("beta"), update.METRIC] += 1.0
            if fault == "model":
                meta["embedding_model"] = "rs_binary"
            if fault == "hash":
                meta["input_sha256"]["embedding"] = "changed file"
        return scores, pred, meta

    monkeypatch.setattr(update, "run_pilot", changed)
    with pytest.raises(ValueError, match="2023Q2 rs_ranks"):
        update.run_update(data, out, firms)
    assert not out.exists()


def test_missing_last_quarter_is_reported_before_fitting(layout, monkeypatch):
    data, firms, out = layout
    (firms / "2025Q4.parquet").unlink()
    monkeypatch.setattr(update, "run_pilot", lambda *_: pytest.fail("unexpected fit"))
    with pytest.raises(FileNotFoundError, match="2025Q4.parquet"):
        update.run_update(data, out, firms)
    assert not out.exists()
