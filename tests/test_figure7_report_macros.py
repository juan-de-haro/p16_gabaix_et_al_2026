"""Figure 7 report checks use identical firms and the recorded scores."""

import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from benchmarks.relative_valuation.figure7_report_macros import generate


@pytest.fixture
def inputs(tmp_path):
    quarter = pd.Timestamp("2022-12-31")
    split = pd.DataFrame(
        {
            "quarter": quarter,
            "permco": range(12),
            "split": ["train"] * 8 + ["test"] * 4,
            "valuation_residual": np.arange(12, dtype=float),
        }
    )
    records, predictions, bars = [], [], []
    for model, k, scale in [
        ("chars", 4, 0.5),
        ("cohere", 4, 0.1),
        ("cohere", 10, 0.2),
        ("openai", 4, 0.1),
        ("openai", 10, 0.2),
    ]:
        target = split.tail(4).valuation_residual
        score = 1 - np.var(target * (1 - scale)) / np.var(target)
        records.append(
            dict(
                quarter=quarter,
                model=model,
                spec="embeddings",
                n_dimensions=k,
                rv=score,
                n_train=8,
                n_test=4,
            )
        )
        bars.append(dict(quarter="2022Q4", model=model, n_dimensions=k, rv=score))
        predictions.extend(
            dict(
                quarter=quarter,
                model=model,
                spec="embeddings",
                n_dimensions=k,
                permco=i,
                prediction=i * scale,
            )
            for i in range(8, 12)
        )
    paths = {
        x: tmp_path / (x + ".parquet") for x in ("results", "split", "predictions")
    }
    for name, frame in [
        ("results", pd.DataFrame(records)),
        ("split", split),
        ("predictions", pd.DataFrame(predictions)),
    ]:
        frame.to_parquet(paths[name], index=False)
    figure = tmp_path / "figure.csv"
    pd.DataFrame(bars).to_csv(figure, index=False)
    meta = tmp_path / "metadata.json"
    meta.write_text(
        json.dumps(
            {
                "quarter": "2022Q4",
                "outputs": {
                    k: {"sha256": hashlib.sha256(v.read_bytes()).hexdigest()}
                    for k, v in paths.items()
                },
                "models": {
                    "left_out": [
                        {"model": "word2vec", "n_dimensions": k} for k in (4, 10)
                    ]
                },
            }
        )
    )
    return figure, paths["results"], paths["split"], paths["predictions"], meta


def test_accepts_common_sample(inputs):
    assert r"\newcommand{\RVSevenTest}{4}" in generate(*inputs)


def test_rejects_changed_figure(inputs):
    figure, *rest = inputs
    table = pd.read_csv(figure)
    table.loc[0, "rv"] = 0.99
    table.to_csv(figure, index=False)
    with pytest.raises(ValueError, match="Figure 7 values"):
        generate(figure, *rest)


def test_rejects_changed_predictions(inputs):
    figure, results, split, predictions, metadata = inputs
    frame = pd.read_parquet(predictions)
    frame.loc[0, "permco"] = 99
    frame.to_parquet(predictions, index=False)
    meta = json.loads(metadata.read_text())
    meta["outputs"]["predictions"]["sha256"] = hashlib.sha256(
        predictions.read_bytes()
    ).hexdigest()
    metadata.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="test firms"):
        generate(figure, results, split, predictions, metadata)
