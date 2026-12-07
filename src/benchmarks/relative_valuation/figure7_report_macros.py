"""Validate Figure 7 artifacts and generate report macros from their scores."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd


def generate(figure, results, split, predictions, metadata):
    """Check output provenance, common test firms, scores and figure values."""
    meta = json.loads(Path(metadata).read_text())
    if meta["quarter"] != "2022Q4":
        raise ValueError("Figure 7 must use 2022Q4")
    for name, path in [
        ("results", results),
        ("split", split),
        ("predictions", predictions),
    ]:
        if (
            hashlib.sha256(Path(path).read_bytes()).hexdigest()
            != meta["outputs"][name]["sha256"]
        ):
            raise ValueError(f"{name} hash disagrees with metadata")
    result = pd.read_parquet(results)
    assignment = pd.read_parquet(split)
    pred = pd.read_parquet(predictions)
    bars = pd.read_csv(figure)
    if assignment.permco.duplicated().any() or set(assignment["split"]) != {
        "train",
        "test",
    }:
        raise ValueError("Invalid firm split")
    if not (
        pd.to_datetime(assignment.quarter).eq(pd.Timestamp("2022-12-31")).all()
        and pd.to_datetime(result.quarter).eq(pd.Timestamp("2022-12-31")).all()
        and pd.to_datetime(pred.quarter).eq(pd.Timestamp("2022-12-31")).all()
        and bars.quarter.eq("2022Q4").all()
    ):
        raise ValueError("Inconsistent quarter")
    test = assignment.loc[
        assignment["split"].eq("test"), ["permco", "valuation_residual"]
    ]
    if (
        not np.isfinite(test.valuation_residual).all()
        or test.valuation_residual.var() <= 0
    ):
        raise ValueError("Invalid test target")
    keys = ["model", "spec", "n_dimensions"]
    if result.duplicated(keys).any() or pred.duplicated(keys + ["permco"]).any():
        raise ValueError("Duplicate scores or predictions")
    if set(map(tuple, result[keys].to_numpy())) != set(
        map(tuple, pred[keys].to_numpy())
    ):
        raise ValueError("Result and prediction models differ")
    firm_ids = set(test.permco)
    for key, group in pred.groupby(keys):
        if set(group.permco) != firm_ids or not np.isfinite(group.prediction).all():
            raise ValueError("Models do not share finite predictions on the test firms")
        pair = group.merge(test, on="permco", validate="one_to_one")
        score = 1 - np.var(pair.valuation_residual - pair.prediction) / np.var(
            pair.valuation_residual
        )
        row = result.set_index(keys).loc[key]
        if (
            int(row.n_test) != len(test)
            or int(row.n_train) != len(assignment) - len(test)
            or not math.isclose(float(row.rv), score, abs_tol=1e-10)
        ):
            raise ValueError("Scores disagree with predictions or split")
    if bars.duplicated(["model", "n_dimensions"]).any():
        raise ValueError("Duplicate Figure 7 bars")
    selected = bars.merge(
        result[result.spec.eq("embeddings")],
        on=["model", "n_dimensions"],
        suffixes=("_figure", "_result"),
        validate="one_to_one",
    )
    if len(selected) != len(bars) or not np.allclose(
        selected.rv_figure, selected.rv_result, rtol=1e-10, atol=1e-12
    ):
        raise ValueError("Figure 7 values disagree with results")
    omitted = meta["models"]["left_out"]
    if not all(
        any(x["model"] == "word2vec" and x["n_dimensions"] == k for x in omitted)
        for k in (4, 10)
    ):
        raise ValueError("Word2Vec omission needs review")

    def score(model, k):
        row = selected[(selected.model == model) & (selected.n_dimensions == k)]
        if len(row) != 1:
            raise ValueError(f"Missing {model} K={k} figure bar")
        return float(row.rv_figure.iloc[0])

    chars = score("chars", 4)
    cohere4, cohere10 = score("cohere", 4), score("cohere", 10)
    openai4, openai10 = score("openai", 4), score("openai", 10)
    if not all(x < chars for x in (cohere4, cohere10, openai4, openai10)):
        raise ValueError("Text-versus-characteristics finding needs review")
    values = {
        "RVSevenFirms": str(len(assignment)),
        "RVSevenTrain": str(len(assignment) - len(test)),
        "RVSevenTest": str(len(test)),
        "RVSevenChars": f"{chars:.3f}",
        "RVSevenCohereFour": f"{cohere4:.3f}",
        "RVSevenCohereTen": f"{cohere10:.3f}",
        "RVSevenOpenAIFour": f"{openai4:.3f}",
        "RVSevenOpenAITen": f"{openai10:.3f}",
    }
    return "".join(
        f"\\newcommand{{\\{key}}}{{{value}}}\n" for key, value in values.items()
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("figure", "results", "split", "predictions", "metadata", "output"):
        parser.add_argument(f"--{option}", required=True)
    a = parser.parse_args()
    Path(a.output).write_text(
        generate(a.figure, a.results, a.split, a.predictions, a.metadata)
    )


if __name__ == "__main__":
    main()
