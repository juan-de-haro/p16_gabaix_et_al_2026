"""Plot Q4 valuation scores produced by valuation.compare_embeddings."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def plot(metrics, output_dir, quarter):
    """Generate separate benchmark and embedding-plus-characteristics figures."""
    dest = Path(output_dir)
    dest.mkdir(parents=True, exist_ok=True)
    required = {"embedding_method", "model", "paper_rv_variance_ratio"}
    if (
        required - set(metrics.columns)
        or metrics.duplicated(["embedding_method", "model"]).any()
    ):
        raise ValueError("Expected unique named comparison metrics")
    baseline = metrics.drop_duplicates("model").set_index("model")
    placebo_models = [name for name in baseline.index if name.startswith("placebo_")]
    if len(placebo_models) != 1:
        raise ValueError("Expected exactly one placebo dimension")
    for score, filename in [
        ("embeddings", "relative_valuation"),
        ("embeddings_plus_characteristics", "relative_valuation_plus_chars"),
    ]:
        selected = metrics.loc[metrics.model.eq(score)]
        if selected.empty:
            raise ValueError(f"No {score} results")
        labels = [
            "Placebo",
            "Beta",
            "Characteristics",
        ] + selected.embedding_method.tolist()
        values = [
            baseline.loc[n, "paper_rv_variance_ratio"]
            for n in (placebo_models[0], "beta", "characteristics_4")
        ] + selected.paper_rv_variance_ratio.tolist()
        fig, ax = plt.subplots(figsize=(max(8, len(labels) * 1.15), 4.8))
        ax.bar(
            labels,
            [100 * v for v in values],
            color=["#bdbdbd"] * 3 + ["#2878b5"] * len(selected),
        )
        ax.axhline(0, color="black", linewidth=0.7)
        ax.set_ylabel("Variance score (%)")
        ax.set_title(f"{quarter} relative valuation: {score.replace('_', ' ')}")
        ax.tick_params(axis="x", labelrotation=25)
        ax.grid(axis="y", alpha=0.2)
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(dest / f"{filename}.{ext}", dpi=180, bbox_inches="tight")
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--quarter", default="2022Q4")
    args = parser.parse_args()
    plot(pd.read_csv(args.metrics), args.output_dir, args.quarter)


if __name__ == "__main__":
    main()
