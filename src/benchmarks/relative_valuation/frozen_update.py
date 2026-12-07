"""Evaluate four saved 2022Q4 RS embeddings on twelve later valuation cross sections."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from benchmarks.relative_valuation.frozen_pilot import TRAIN_QUARTER, run_pilot

MODELS = ("rs_binary", "rs_ranks", "rs_l_0", "rs_l_min")
QUARTERS = tuple(str(q) for q in pd.period_range("2023Q1", "2025Q4", freq="Q"))
K = 4
SEED = 32800
METRIC = "paper_rv_variance_ratio"
BASELINES = {
    "placebo": "placebo_4",
    "beta": "beta",
    "characteristics": "characteristics_4",
}
COMMON = ["split", "valuation_residual", *BASELINES.values()]


def run_update(data_dir, output_dir, firm_dir=None):
    """Score the full update and write only aggregate tables and input fingerprints."""
    data_dir = Path(data_dir)
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f"Choose a new output directory: {output_dir}")
    firm_dir = (
        Path(firm_dir)
        if firm_dir is not None
        else data_dir / "preprocessed/firm_quarterly"
    )
    holdings = data_dir / "preprocessed/holdings" / f"{TRAIN_QUARTER}.parquet"
    sources = {}
    for model in MODELS:
        base = data_dir / "embeddings" / model
        sources[model] = (
            base / "asset" / f"{TRAIN_QUARTER}.parquet",
            base / "metadata" / f"{TRAIN_QUARTER}.json",
        )
    firm_tables = {q: firm_dir / f"{q}.parquet" for q in QUARTERS}
    for path in [
        holdings,
        *firm_tables.values(),
        *(p for pair in sources.values() for p in pair),
    ]:
        if not path.is_file():
            raise FileNotFoundError(path)

    rows = []
    sources_checked = {}
    firm_hashes = {}
    for q, firms in firm_tables.items():
        reference = None
        row = {"quarter": q}
        for name, (asset, source_json) in sources.items():
            scores, predictions, meta = run_pilot(
                firms,
                asset,
                source_json,
                holdings,
                eval_quarter=q,
                dimensions=K,
                seed=SEED,
            )
            if (
                meta["embedding_model"] != name
                or meta["evaluation_quarter"] != q
                or meta["embedding_training_quarter"] != TRAIN_QUARTER
                or meta["embedding_dimensions"] != K
                or meta["evaluation"]["seed"] != SEED
            ):
                raise ValueError(
                    f"{q} {name}: unexpected model, date, dimension or seed"
                )
            hashes = meta["input_sha256"]
            frozen = {
                k: hashes[k]
                for k in ("embedding", "embedding_metadata", "training_holdings")
            }
            if sources_checked.setdefault(name, frozen) != frozen:
                raise ValueError(f"{q} {name}: frozen input files changed between runs")
            if firm_hashes.setdefault(q, hashes["firm_table"]) != hashes["firm_table"]:
                raise ValueError(
                    f"{q} {name}: evaluation firm table changed between models"
                )

            panel = predictions.set_index("permco", verify_integrity=True)[
                COMMON
            ].sort_index()
            coverage = meta["coverage"]
            metrics = scores.set_index("model", verify_integrity=True)[METRIC]
            baselines = metrics.loc[list(BASELINES.values())]
            if reference is None:
                reference = (panel, coverage, baselines)
                row.update(
                    eligible_firms=coverage["eligible_evaluation_firms"],
                    matched_firms=coverage["matched_firms"],
                    excluded_firms=coverage["excluded_evaluation_firms"],
                    coverage=coverage["match_fraction"],
                    n_train=int(panel.split.eq("train").sum()),
                    n_test=int(panel.split.eq("test").sum()),
                )
                if (
                    row["n_train"] + row["n_test"] != row["matched_firms"]
                    or row["excluded_firms"] + row["matched_firms"]
                    != row["eligible_firms"]
                ):
                    raise ValueError(f"{q}: counts disagree with the matched sample")
                row.update(
                    {col: float(metrics[label]) for col, label in BASELINES.items()}
                )
            else:
                same_panel, same_coverage, same_baselines = reference
                if not panel.equals(same_panel) or coverage != same_coverage:
                    raise ValueError(
                        f"{q} {name}: matched firms, split, targets or baselines differ"
                    )
                if not np.allclose(baselines, same_baselines, rtol=1e-12, atol=1e-12):
                    raise ValueError(f"{q} {name}: baseline scores differ")
            if not np.isfinite(metrics).all():
                raise ValueError(f"{q} {name}: nonfinite valuation score")
            row[name] = float(metrics.at["embeddings"])
            row[f"{name}_plus_chars"] = float(
                metrics.at["embeddings_plus_characteristics"]
            )
        rows.append(row)
        print(
            f"{q}: {row['matched_firms']}/{row['eligible_firms']} firms matched",
            flush=True,
        )

    if len({v["training_holdings"] for v in sources_checked.values()}) != 1:
        raise ValueError(
            "The four models did not use the same frozen training holdings"
        )
    quarterly = pd.DataFrame(rows)
    # The fixed input list supplies all four quarters with equal weight in each year.
    values = [
        "coverage",
        *BASELINES,
        *(c for m in MODELS for c in (m, f"{m}_plus_chars")),
    ]
    annual = quarterly.groupby(quarterly.quarter.str[:4].rename("year"))[values].mean()
    output_dir.mkdir(parents=True, exist_ok=False)
    quarterly.to_csv(output_dir / "quarterly_results.csv", index=False)
    annual.to_csv(output_dir / "annual_means.csv")
    manifest = {
        "embedding_training_quarter": TRAIN_QUARTER,
        "dimensions": K,
        "seed": SEED,
        "metric": METRIC,
        "evaluation_quarters": list(QUARTERS),
        "frozen_input_sha256": sources_checked,
        "firm_table_sha256": firm_hashes,
    }
    (output_dir / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )


def main():
    """Run the twelve-quarter frozen-embedding relative valuation benchmark."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir", required=True, type=Path, help="Local project data directory."
    )
    parser.add_argument(
        "--firm-dir",
        type=Path,
        help="Override the preprocessed/firm_quarterly directory.",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        type=Path,
        help="New directory for aggregate results.",
    )
    args = parser.parse_args()
    run_update(args.data_dir, args.output_dir, args.firm_dir)


if __name__ == "__main__":
    main()
