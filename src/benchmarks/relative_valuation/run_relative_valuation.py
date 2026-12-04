"""Run relative valuation on the saved preprocessed and RS outputs.

Outputs are created in a new run directory. No raw data or API calls occur here.
"""

import argparse
import hashlib
import json
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd

from benchmarks.relative_valuation.compare_embeddings import compare
from benchmarks.relative_valuation.plot_comparison import plot

MODELS = ("rs_binary", "rs_ranks", "rs_l_0", "rs_l_min")


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_inputs(data_dir, quarter):
    root = Path(data_dir)
    holdings = root / "preprocessed/holdings" / f"{quarter}.parquet"
    firm_path = root / "preprocessed/firm_quarterly" / f"{quarter}.parquet"
    firms = pd.read_parquet(firm_path)
    keys = pd.read_parquet(holdings, columns=["quarter", "permco"])
    if set(keys.permco) != set(firms.permco):
        raise ValueError(f"{quarter}: preprocessed holdings and firms differ")
    input_hash = sha(holdings)
    outputs, metadata = {}, {}
    for model in (*MODELS, "placebo"):
        path = root / "embeddings" / model / "asset" / f"{quarter}.parquet"
        meta_path = root / "embeddings" / model / "metadata" / f"{quarter}.json"
        meta = json.loads(meta_path.read_text())
        if meta["input"]["file_sha256"] != input_hash:
            raise ValueError(f"{quarter} {model}: stale holdings input")
        if meta["outputs"]["asset"]["sha256"] != sha(path):
            raise ValueError(f"{quarter} {model}: asset output hash mismatch")
        outputs[model] = pd.read_parquet(path)
        metadata[model] = {"asset_sha256": sha(path), "metadata_sha256": sha(meta_path)}
    metadata["holdings_sha256"] = input_hash
    metadata["firm_sha256"] = sha(firm_path)
    return firms, outputs, metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    destination = parser.add_mutually_exclusive_group(required=True)
    destination.add_argument("--output-dir", type=Path)
    destination.add_argument("--output-root", type=Path)
    parser.add_argument(
        "--quarters", nargs="+", default=["2022Q1", "2022Q2", "2022Q3", "2022Q4"]
    )
    parser.add_argument("--dimensions", nargs="+", type=int, default=[4, 128])
    args = parser.parse_args()
    if len(set(args.quarters)) != len(args.quarters) or len(
        set(args.dimensions)
    ) != len(args.dimensions):
        parser.error("quarters and dimensions must be unique")
    if args.output_root:
        args.output_root.mkdir(parents=True, exist_ok=True)
        run_id = (
            datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            + "_"
            + uuid.uuid4().hex[:8]
        )
        args.output_dir = args.output_root / run_id
    args.output_dir.mkdir(parents=True, exist_ok=False)
    results = []
    for quarter in args.quarters:
        firms, vectors, provenance = load_inputs(args.data_dir, quarter)
        for k in args.dimensions:
            metrics, predictions, meta = compare(
                firms, {n: vectors[n] for n in MODELS}, vectors["placebo"], quarter, k
            )
            dest = args.output_dir / quarter / f"k{k}"
            dest.mkdir(parents=True)
            metrics.to_csv(dest / "metrics.csv", index=False)
            pd.concat(
                [df.assign(embedding_method=name) for name, df in predictions.items()],
                ignore_index=True,
            ).to_parquet(dest / "predictions.parquet", index=False)
            meta["provenance"] = provenance
            (dest / "metadata.json").write_text(
                json.dumps(meta, indent=2), encoding="utf-8"
            )
            plot(metrics, dest / "figures", quarter)
            results.append(metrics.assign(quarter=quarter, dimensions=k))
            print(f"{quarter} K={k}: {meta['common_firms']} firms", flush=True)
    combined = pd.concat(results, ignore_index=True)
    combined.to_csv(args.output_dir / "all_quarters.csv", index=False)
    if len(args.quarters) > 1:
        averages = combined.groupby(
            ["dimensions", "embedding_method", "model"], as_index=False
        ).agg(
            mean_variance_score=("paper_rv_variance_ratio", "mean"),
            n_quarters=("quarter", "nunique"),
        )
        averages.to_csv(args.output_dir / "mean_by_model.csv", index=False)
        for k in args.dimensions:
            annual = averages.loc[averages.dimensions.eq(k)].rename(
                columns={"mean_variance_score": "paper_rv_variance_ratio"}
            )
            plot(
                annual, args.output_dir / "annual_mean" / f"k{k}", "2022 quarterly mean"
            )

    if args.output_root:
        pointer = args.output_root / "latest.json"
        temp = args.output_root / f".latest_{uuid.uuid4().hex}.tmp"
        temp.write_text(
            json.dumps(
                {
                    "run_directory": args.output_dir.name,
                    "quarters": args.quarters,
                    "dimensions": args.dimensions,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        temp.replace(pointer)


if __name__ == "__main__":
    main()
