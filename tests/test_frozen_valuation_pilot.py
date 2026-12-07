"""Check frozen-vector valuation against synthetic, disjoint quarter data."""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from benchmarks.relative_valuation.frozen_pilot import run_pilot, sha256


@pytest.fixture
def inputs(tmp_path):
    """A later universe with three new firms and one departed training firm."""
    rng = np.random.default_rng(42)
    n = 48
    book = rng.normal(5, 0.5, n)
    firms = pd.DataFrame(
        {
            "quarter": pd.Timestamp("2023-03-31"),
            "permco": np.arange(1, n + 1),
            "be": np.exp(book),
            "me": np.exp(book + rng.normal(0, 0.3, n)),
            "beta_60m": rng.normal(size=n),
            "at_gr1": rng.normal(size=n),
            "gp_at": rng.normal(size=n),
            "div_at": rng.uniform(0, 0.1, size=n),
        }
    )
    ids = list(range(1, 46)) + [101]
    embeddings = pd.DataFrame(
        {
            "quarter": pd.Timestamp("2022-12-31"),
            "permco": ids,
            **{f"emb_{k}": rng.normal(size=len(ids)) for k in range(4)},
        }
    )
    holdings = pd.DataFrame({"quarter": [pd.Timestamp("2022-12-31")], "permco": [1]})
    paths = [
        tmp_path / name
        for name in ("firms.parquet", "asset.parquet", "meta.json", "holdings.parquet")
    ]
    firms.to_parquet(paths[0], index=False)
    embeddings.to_parquet(paths[1], index=False)
    holdings.to_parquet(paths[3], index=False)
    paths[2].write_text(
        json.dumps(
            {
                "quarter": "2022Q4",
                "model": "rs_binary",
                "input": {"file_sha256": sha256(paths[3])},
                "outputs": {"asset": {"sha256": sha256(paths[1])}},
                "code": {"commit": "synthetic", "dirty": False},
            }
        )
    )
    return paths


def test_freezes_vectors_and_scores_one_common_cross_section(inputs):
    scores, predictions, meta = run_pilot(*inputs, eval_quarter="2023Q1")
    assert meta["embedding_training_quarter"] == "2022Q4"
    assert meta["evaluation_quarter"] == "2023Q1"
    assert meta["coverage"] == {
        "eligible_evaluation_firms": 48,
        "matched_firms": 45,
        "excluded_evaluation_firms": 3,
        "match_fraction": 45 / 48,
        "training_firms_not_in_evaluation": 1,
    }
    assert set(predictions.permco) == set(range(1, 46))
    assert set(scores.model) == {
        "placebo_4",
        "beta",
        "characteristics_4",
        "embeddings",
        "embeddings_plus_characteristics",
    }
    assert scores.n_train.nunique() == scores.n_test.nunique() == 1
    assert np.isfinite(scores.paper_rv_variance_ratio).all()
    assert predictions.loc[predictions.split.eq("train"), "embeddings"].isna().all()
    assert predictions.loc[predictions.split.eq("test"), "embeddings"].notna().all()
    held_out = predictions.loc[predictions.split.eq("test")]
    y = held_out.valuation_residual.to_numpy()
    predicted = held_out.embeddings.to_numpy()
    independently_scored = 1 - np.var(y - predicted) / np.var(y)
    actual = scores.set_index("model").loc["embeddings", "paper_rv_variance_ratio"]
    assert actual == pytest.approx(independently_scored)
    assert sha256(inputs[1]) == meta["input_sha256"]["embedding"]


def test_rejects_evaluation_in_training_period(inputs):
    with pytest.raises(ValueError, match="after 2022Q4"):
        run_pilot(*inputs, eval_quarter="2022Q4")


def test_rejects_stale_or_modified_source(inputs):
    meta = json.loads(inputs[2].read_text())
    meta["input"]["file_sha256"] = "0" * 64
    inputs[2].write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="Training holdings hash"):
        run_pilot(*inputs, eval_quarter="2023Q1")


def test_rejects_later_embedding_labeled_as_training(inputs):
    asset = pd.read_parquet(inputs[1])
    asset.loc[0, "quarter"] = pd.Timestamp("2023-03-31")
    asset.to_parquet(inputs[1], index=False)
    meta = json.loads(inputs[2].read_text())
    meta["outputs"]["asset"]["sha256"] = sha256(inputs[1])
    inputs[2].write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="Embedding rows must all"):
        run_pilot(*inputs, eval_quarter="2023Q1")


def test_rejects_duplicate_firm_keys(inputs):
    asset = pd.read_parquet(inputs[1])
    pd.concat([asset, asset.iloc[[0]]]).to_parquet(inputs[1], index=False)
    meta = json.loads(inputs[2].read_text())
    meta["outputs"]["asset"]["sha256"] = sha256(inputs[1])
    inputs[2].write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="duplicate keys"):
        run_pilot(*inputs, eval_quarter="2023Q1")


def test_rejects_no_common_firms(inputs):
    firms = pd.read_parquet(inputs[0])
    firms["permco"] += 1000
    firms.to_parquet(inputs[0], index=False)
    with pytest.raises(ValueError, match="No firms remain"):
        run_pilot(*inputs, eval_quarter="2023Q1")


def test_rejects_mislabeled_evaluation_table(inputs):
    with pytest.raises(ValueError, match="2023Q2 firm table"):
        run_pilot(*inputs, eval_quarter="2023Q2")


def test_cli_writes_a_separate_run_and_refuses_to_overwrite(inputs, tmp_path):
    root = Path(__file__).resolve().parents[1]
    out = tmp_path / "pilot output"
    command = [
        sys.executable,
        "-m",
        "benchmarks.relative_valuation.frozen_pilot",
        "--firm-table",
        str(inputs[0]),
        "--embedding",
        str(inputs[1]),
        "--embedding-metadata",
        str(inputs[2]),
        "--training-holdings",
        str(inputs[3]),
        "--evaluation-quarter",
        "2023Q1",
        "--output-dir",
        str(out),
    ]
    env = {**os.environ, "PYTHONPATH": str(root / "src")}
    first = subprocess.run(command, cwd=root, env=env, capture_output=True, text=True)
    assert first.returncode == 0, first.stderr
    assert {p.name for p in out.iterdir()} == {
        "scores.parquet",
        "predictions.parquet",
        "metadata.json",
    }
    original = (out / "scores.parquet").read_bytes()
    second = subprocess.run(command, cwd=root, env=env, capture_output=True, text=True)
    assert second.returncode != 0
    assert "FileExistsError" in second.stderr
    assert (out / "scores.parquet").read_bytes() == original
