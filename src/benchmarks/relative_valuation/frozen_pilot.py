"""Score a fixed 2022Q4 asset embedding on one later firm cross section.

This pilot freezes the asset vectors, not the quarter-specific target, clipping,
ridge coefficients or firm split. It is a later cross-sectional evaluation of
old vectors, not a fully frozen point-in-time forecasting model. It writes a
separate output directory and never modifies input data or the main benchmark.
"""

import argparse
import hashlib
import inspect
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from benchmarks.relative_valuation.compare_embeddings import select_dimensions
from benchmarks.relative_valuation.relative_valuation import evaluate

TRAIN_QUARTER = "2022Q4"


def sha256(path):
    """Hash an input in chunks without loading it into memory."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run_pilot(
    firms,
    embedding,
    source_metadata,
    training_holdings,
    *,
    eval_quarter,
    dimensions=4,
    seed=32800,
):
    """Return scores, firm-level diagnostic output and audited run metadata."""
    quarter = pd.Period(eval_quarter, freq="Q")
    if quarter <= pd.Period(TRAIN_QUARTER, freq="Q"):
        raise ValueError("Evaluation quarter must be after 2022Q4")
    paths = {
        "firm_table": Path(firms),
        "embedding": Path(embedding),
        "embedding_metadata": Path(source_metadata),
        "training_holdings": Path(training_holdings),
    }
    hashes = {name: sha256(path) for name, path in paths.items()}
    provenance = json.loads(paths["embedding_metadata"].read_text(encoding="utf-8"))
    if provenance.get("quarter") != TRAIN_QUARTER:
        raise ValueError("Embedding metadata must identify 2022Q4")
    if provenance["input"]["file_sha256"] != hashes["training_holdings"]:
        raise ValueError("Training holdings hash does not match embedding metadata")
    if provenance["outputs"]["asset"]["sha256"] != hashes["embedding"]:
        raise ValueError("Embedding hash does not match its metadata")
    training_dates = pd.read_parquet(paths["training_holdings"], columns=["quarter"])
    source_date = pd.Period(TRAIN_QUARTER, freq="Q").end_time.normalize()
    if (
        training_dates.empty
        or not pd.to_datetime(training_dates.quarter).eq(source_date).all()
    ):
        raise ValueError("Training holdings must contain only 2022Q4")
    raw = pd.read_parquet(paths["embedding"])
    if (
        raw.empty
        or "quarter" not in raw
        or not pd.to_datetime(raw.quarter).eq(source_date).all()
    ):
        raise ValueError("Embedding rows must all be dated 2022Q4")
    frozen = select_dimensions(raw, TRAIN_QUARTER, dimensions, "frozen embedding")
    if frozen.empty:
        raise ValueError("No 2022Q4 asset embeddings")
    # The shared scorer joins on (quarter, permco). Change the join key only on
    # this in-memory copy; source provenance remains 2022Q4 in the metadata.
    frozen["quarter"] = quarter.end_time.normalize()
    firm_data = pd.read_parquet(paths["firm_table"])
    with threadpool_limits(limits=1):
        scores, predictions, details = evaluate(
            firm_data,
            str(quarter),
            frozen,
            seed=seed,
            allow_partial_embeddings=True,
            placebo_dimensions=dimensions,
        )
    coverage = details["embedding_coverage"]
    eligible = coverage["n_firms_before_embedding_match"]
    matched = details["n_firms"]
    scores.insert(0, "evaluation_quarter", str(quarter))
    scores.insert(0, "embedding_training_quarter", TRAIN_QUARTER)
    scores.insert(2, "embedding_model", provenance.get("model", "unknown"))
    metadata = {
        "pilot": "frozen_asset_embedding_later_cross_section",
        "embedding_training_quarter": TRAIN_QUARTER,
        "evaluation_quarter": str(quarter),
        "embedding_model": provenance.get("model", "unknown"),
        "embedding_dimensions": dimensions,
        "input_sha256": hashes,
        "source_code": provenance.get("code"),
        "source_parameters": provenance.get("parameters"),
        "scoring_code_sha256": {
            "frozen_pilot.py": sha256(__file__),
            "relative_valuation.py": sha256(inspect.getfile(evaluate)),
            "compare_embeddings.py": sha256(inspect.getfile(select_dimensions)),
        },
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
        "evaluation": details,
        "coverage": {
            "eligible_evaluation_firms": eligible,
            "matched_firms": matched,
            "excluded_evaluation_firms": coverage["n_firms_excluded"],
            "match_fraction": matched / eligible,
            "training_firms_not_in_evaluation": coverage["n_extra_embedding_firms"],
        },
        "interpretation": (
            "Fixed 2022Q4 asset embeddings; target, clipping, split and ridge "
            "are re-estimated in the later cross section. Not a fully frozen "
            "forecast or a verified point-in-time backtest."
        ),
    }
    assert np.isfinite(scores["paper_rv_variance_ratio"]).all()
    return scores, predictions, metadata


def main():
    """Run an isolated pilot using explicit, already available input files."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--firm-table", required=True, type=Path)
    parser.add_argument("--embedding", required=True, type=Path)
    parser.add_argument("--embedding-metadata", required=True, type=Path)
    parser.add_argument("--training-holdings", required=True, type=Path)
    parser.add_argument("--evaluation-quarter", required=True)
    parser.add_argument("--dimensions", type=int, default=4)
    parser.add_argument("--seed", type=int, default=32800)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    scores, predictions, metadata = run_pilot(
        args.firm_table,
        args.embedding,
        args.embedding_metadata,
        args.training_holdings,
        eval_quarter=args.evaluation_quarter,
        dimensions=args.dimensions,
        seed=args.seed,
    )
    # Do not overwrite existing runs, including a failed or incomplete one.
    args.output_dir.mkdir(parents=True, exist_ok=False)
    scores.to_parquet(args.output_dir / "scores.parquet", index=False)
    predictions.to_parquet(args.output_dir / "predictions.parquet", index=False)
    (args.output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(
        f"Saved pilot to {args.output_dir}: {metadata['coverage']['matched_firms']} "
        f"of {metadata['coverage']['eligible_evaluation_firms']} firms matched"
    )


if __name__ == "__main__":
    main()
