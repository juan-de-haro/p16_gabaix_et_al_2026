"""Check the report rejects inconsistent benchmark and figure inputs."""

import hashlib
import json

import pandas as pd
import pytest

from benchmarks.relative_valuation.report_macros import generate


@pytest.fixture
def report_inputs(tmp_path):
    """Build a small internally consistent historical-run fixture."""
    records = []
    for model in ("rs_binary", "rs_ranks", "rs_l_0", "rs_l_min", "rs_l"):
        for spec, k, value in (
            ("embeddings", 4, 0.2),
            ("embeddings", 10, 0.4),
            ("plus_chars", 10, 0.5),
        ):
            records.append(
                dict(
                    window="replication",
                    model=model,
                    spec=spec,
                    n_dimensions=k,
                    rv=value,
                    first_quarter="2022Q1",
                    last_quarter="2022Q1",
                    n_quarters=1,
                )
            )
    records.append(
        dict(
            window="replication",
            model="chars",
            spec="embeddings",
            n_dimensions=4,
            rv=0.1,
            first_quarter="2022Q1",
            last_quarter="2022Q1",
            n_quarters=1,
        )
    )
    results = pd.DataFrame(records)
    summary = tmp_path / "results.parquet"
    results.to_parquet(summary, index=False)
    figure5, figure6 = tmp_path / "fig5.csv", tmp_path / "fig6.csv"
    results[results.spec.eq("embeddings")].to_csv(figure5, index=False)
    results[(results.n_dimensions.eq(10))].to_csv(figure6, index=False)
    metadata = tmp_path / "metadata.json"
    metadata.write_text(
        json.dumps(
            {
                "windows": {"replication": ["2022Q1"]},
                "outputs": {
                    "results": {
                        "sha256": hashlib.sha256(summary.read_bytes()).hexdigest()
                    }
                },
                "left_out": {
                    "replication": [
                        {"model": "word2vec", "n_dimensions": k, "n_quarters_scored": 0}
                        for k in (4, 10)
                    ]
                },
            }
        )
    )
    return figure5, figure6, summary, metadata


def test_generates_checked_numbers(report_inputs):
    """The emitted numbers come from the checked figure rows."""
    output = generate(*report_inputs)
    assert r"\newcommand{\RVMinLargeScore}{0.400}" in output
    assert r"\newcommand{\RVQuarterCount}{1}" in output


def test_rejects_figure_summary_mismatch(report_inputs):
    """A changed figure cannot silently be used with an old summary."""
    figure5, figure6, summary, metadata = report_inputs
    table = pd.read_csv(figure5)
    table.loc[table.model.eq("chars"), "rv"] = 0.9
    table.to_csv(figure5, index=False)
    with pytest.raises(ValueError, match="Figure score disagrees"):
        generate(figure5, figure6, summary, metadata)


def test_rejects_summary_hash_mismatch(report_inputs):
    """Metadata must describe the actual parquet supplied to the report."""
    figure5, figure6, summary, metadata = report_inputs
    record = json.loads(metadata.read_text())
    record["outputs"]["results"]["sha256"] = "0" * 64
    metadata.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="hash disagrees"):
        generate(figure5, figure6, summary, metadata)
