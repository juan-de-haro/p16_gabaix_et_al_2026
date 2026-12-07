"""Validate the frozen-valuation tables without reading private data."""

import csv
import math
import os
from pathlib import Path

import pytest

RESULTS = Path(__file__).resolve().parents[1] / "design" / "frozen_valuation_update"
MODELS = ("rs_binary", "rs_ranks", "rs_l_0", "rs_l_min")
SCORES = ["placebo", "beta", "characteristics"] + [
    col for model in MODELS for col in [model, f"{model}_plus_chars"]
]
COUNTS = ["eligible_firms", "matched_firms", "excluded_firms"]
QTR_HEADER = ["quarter", *COUNTS, "coverage", "n_train", "n_test", *SCORES]
ANNUAL_HEADER = ["year", "coverage", *SCORES]


def read_table(directory, name, expected_header):
    with (directory / name).open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        assert reader.fieldnames == expected_header
        rows = list(reader)
        assert all(set(row) == set(expected_header) for row in rows)
        return rows


def test_quarterly_results_cover_all_12_quarters_and_count_each_firm_once():
    rows = read_table(RESULTS, "quarterly_results.csv", QTR_HEADER)
    assert [r["quarter"] for r in rows] == [
        f"{year}Q{q}" for year in range(2023, 2026) for q in range(1, 5)
    ]
    for r in rows:
        eligible, matched, excluded = (int(r[c]) for c in COUNTS)
        train, test = int(r["n_train"]), int(r["n_test"])
        assert 0 < matched <= eligible
        assert matched + excluded == eligible
        assert train + test == matched
        assert test == math.ceil(0.2 * matched)
        assert float(r["coverage"]) == pytest.approx(
            matched / eligible, rel=0, abs=1e-12
        )
        # Equation (15) has an upper bound of one and can be negative.
        for col in SCORES:
            value = float(r[col])
            assert math.isfinite(value) and value <= 1 + 1e-12


def test_annual_means_give_each_quarter_equal_weight():
    quarters = read_table(RESULTS, "quarterly_results.csv", QTR_HEADER)
    annual = read_table(RESULTS, "annual_means.csv", ANNUAL_HEADER)
    assert [r["year"] for r in annual] == ["2023", "2024", "2025"]
    for row in annual:
        members = [r for r in quarters if r["quarter"][:4] == row["year"]]
        assert len(members) == 4
        for col in ANNUAL_HEADER[1:]:
            mean = math.fsum(float(r[col]) for r in members) / 4
            assert float(row[col]) == pytest.approx(mean, rel=0, abs=1e-12)


@pytest.mark.parametrize(
    "q,eligible,matched,binary,characteristics,combined",
    [
        ("2023Q1", 2000, 1957, 0.225200, 0.163800, 0.370400),
        ("2025Q4", 1882, 1515, 0.199600, 0.226800, 0.378600),
    ],
)
def test_reviewed_endpoint_scores(
    q, eligible, matched, binary, characteristics, combined
):
    """Protect the rounded headline values for this particular historical snapshot."""
    rows = read_table(RESULTS, "quarterly_results.csv", QTR_HEADER)
    row = next(r for r in rows if r["quarter"] == q)
    assert (int(row["eligible_firms"]), int(row["matched_firms"])) == (
        eligible,
        matched,
    )
    for col, expected in [
        ("rs_binary", binary),
        ("characteristics", characteristics),
        ("rs_binary_plus_chars", combined),
    ]:
        # The published endpoint scores are rounded to 0.01 percentage point.
        assert float(row[col]) == pytest.approx(expected, rel=0, abs=0.00005)


def test_optional_local_regeneration_matches_reviewed_aggregates():
    """Compare every cell of a local rerun when its output directory is supplied."""
    local = os.environ.get("FROZEN_UPDATE_RESULTS_DIR")
    if not local:
        pytest.skip("set FROZEN_UPDATE_RESULTS_DIR to compare a local rerun")
    for filename, header in [
        ("quarterly_results.csv", QTR_HEADER),
        ("annual_means.csv", ANNUAL_HEADER),
    ]:
        reference = read_table(RESULTS, filename, header)
        actual = read_table(Path(local), filename, header)
        assert len(actual) == len(reference)
        for new, old in zip(actual, reference, strict=True):
            for col in header:
                if col in {"quarter", "year"}:
                    assert new[col] == old[col]
                elif col in [*COUNTS, "n_train", "n_test"]:
                    assert int(new[col]) == int(old[col])
                else:
                    assert float(new[col]) == pytest.approx(
                        float(old[col]), rel=1e-10, abs=1e-12
                    )
