"""Compare named embedding models on a single audited firm universe.

Example: python -m benchmarks.relative_valuation.compare_embeddings \
  --firm-table firms.parquet \
  --model rs_binary=binary.parquet --model rs_l_min=level.parquet \
  --placebo placebo.parquet --dimensions 4 --output-dir /path/to/new/run
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from benchmarks.relative_valuation.relative_valuation import KEY, evaluate


def select_dimensions(table, quarter, dimensions, name):
    """Select numeric dimensions by index, validate identifiers, and sort keys."""
    if dimensions < 1:
        raise ValueError("dimensions must be positive")
    cols = [f"emb_{i}" for i in range(dimensions)]
    if set(KEY + cols) - set(table.columns):
        raise ValueError(f"{name}: missing keys or required dimensions {cols}")
    result = table[KEY + cols].copy()
    result["quarter"] = pd.to_datetime(result.quarter, errors="raise")
    if result[KEY].isna().any().any():
        raise ValueError(f"{name}: null keys")
    ids = pd.to_numeric(result.permco, errors="raise")
    if not np.isfinite(ids).all() or (ids <= 0).any() or (ids % 1 != 0).any():
        raise ValueError(f"{name}: permco must be positive integers")
    result["permco"] = ids.astype("int64")
    if result.duplicated(KEY).any():
        raise ValueError(f"{name}: duplicate keys")
    result = result.loc[result.quarter.eq(pd.Period(quarter, "Q").end_time.normalize())]
    for c in cols:
        result[c] = pd.to_numeric(result[c], errors="raise")
    return result.sort_values(KEY).reset_index(drop=True)


def compare(
    firms,
    models,
    placebo,
    quarter,
    dimensions=4,
    seed=32800,
    allow_intersection=False,
    repeat_baselines=True,
):
    """Evaluate every model with one common universe, target, placebo and split.

    repeat_baselines=False scores the placebo, beta and characteristics with the
    first model only (they are the same for every model, on the shared split).
    """
    if not models:
        raise ValueError("At least one named embedding model is required")
    if "__placebo__" in models:
        raise ValueError("__placebo__ is a reserved model name")
    if not all(isinstance(n, str) and n.strip() for n in models):
        raise ValueError("Model names must be nonempty strings")
    # Check the entire candidate firm table before selecting any intersection.
    from benchmarks.relative_valuation.relative_valuation import prepare_inputs

    initial, _, _, _ = prepare_inputs(firms, quarter)
    initial_ids = set(initial.permco)
    selected = {
        n: select_dimensions(t, quarter, dimensions, n) for n, t in models.items()
    }
    external = select_dimensions(placebo, quarter, dimensions, "placebo")
    available, coverage = {}, {}
    for name, table in list(selected.items()) + [("__placebo__", external)]:
        cols = [c for c in table if c.startswith("emb_")]
        valid = np.isfinite(table[cols].to_numpy(dtype=float)).all(axis=1)
        ids = set(table.loc[valid, "permco"])
        available[name] = ids
        coverage[name] = {
            "missing_or_nonfinite_permcos": sorted(initial_ids - ids),
            "extra_permcos": sorted(ids - initial_ids),
        }
    common = set.intersection(initial_ids, *available.values())
    excluded = sorted(initial_ids - common)
    if excluded and not allow_intersection:
        raise ValueError(
            "Models and placebo must cover the firm universe; "
            "explicitly enable the common intersection"
        )
    if not common:
        raise ValueError("No firms remain in the common sample")
    chosen = firms.loc[pd.to_numeric(firms.permco).isin(common)].copy()
    all_metrics, all_predictions, per_model = [], {}, {}
    split_reference = None
    for i, (name, table) in enumerate(selected.items()):
        metrics, predictions, meta = evaluate(
            chosen,
            quarter,
            table,
            seed,
            placebo_embeddings=external,
            placebo_dimensions=dimensions,
            baselines=repeat_baselines or i == 0,
        )
        keys = predictions[KEY + ["split", "valuation_residual"]]
        if split_reference is None:
            split_reference = keys
        elif not keys.equals(split_reference):
            raise ValueError("Models do not share an identical target and split")
        all_metrics.append(metrics.assign(embedding_method=name))
        all_predictions[name] = predictions
        per_model[name] = meta
    meta = {
        "quarter": str(pd.Period(quarter, "Q")),
        "dimensions": dimensions,
        "placebo_dimensions": dimensions,
        "seed": seed,
        "initial_firms": len(initial_ids),
        "common_firms": len(common),
        "excluded_permcos": excluded,
        "allow_intersection": allow_intersection,
        "coverage": coverage,
        "per_model": per_model,
    }
    return pd.concat(all_metrics, ignore_index=True), all_predictions, meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--firm-table", required=True, type=Path)
    parser.add_argument("--model", action="append", required=True, metavar="NAME=PATH")
    parser.add_argument("--placebo", required=True, type=Path)
    parser.add_argument("--quarter", required=True, help="Such as 2022Q4.")
    parser.add_argument("--dimensions", type=int, default=4)
    parser.add_argument("--seed", type=int, default=32800)
    parser.add_argument("--allow-intersection", action="store_true")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    paths = {}
    for item in args.model:
        name, separator, filename = item.partition("=")
        if not separator or not name or not filename or name in paths:
            parser.error("--model must be a unique NAME=PATH")
        paths[name] = Path(filename)
    metrics, predictions, meta = compare(
        pd.read_parquet(args.firm_table),
        {name: pd.read_parquet(path) for name, path in paths.items()},
        pd.read_parquet(args.placebo),
        args.quarter,
        args.dimensions,
        args.seed,
        args.allow_intersection,
    )
    inputs = {
        "firm_table": args.firm_table,
        "placebo": args.placebo,
        **{f"model:{name}": path for name, path in paths.items()},
    }
    meta["inputs"] = {
        name: {
            "path": str(path.resolve()),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
        for name, path in inputs.items()
    }
    args.output_dir.mkdir(parents=True, exist_ok=False)
    metrics.to_csv(args.output_dir / "metrics.csv", index=False)
    # Keep arbitrary model names out of filesystem paths.
    pd.concat(
        [p.assign(embedding_method=name) for name, p in predictions.items()],
        ignore_index=True,
    ).to_parquet(args.output_dir / "predictions.parquet", index=False)
    (args.output_dir / "metadata.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )
    print(metrics.to_string(index=False))


if __name__ == "__main__":
    main()
