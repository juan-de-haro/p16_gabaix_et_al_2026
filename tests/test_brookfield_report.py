"""Check the report's archived Brookfield sensitivity on public aggregates."""

import shutil
from pathlib import Path

import pytest

from holdings_pipeline.brookfield_report import paragraph

SOURCE = Path(__file__).resolve().parents[1] / "design/s12_history/brookfield"


@pytest.mark.parametrize("end", [b"\n", b"\r\n"])
def test_reported_aggregate_with_checkout_newlines(tmp_path, end):
    shutil.copy(SOURCE / "provenance.json", tmp_path)
    csv = (SOURCE / "quarterly_scores.csv").read_text(encoding="utf-8")
    (tmp_path / "quarterly_scores.csv").write_bytes(
        csv.replace("\n", end.decode()).encode()
    )
    result = paragraph(tmp_path)
    assert r"114.69\%" in result and r"100.62\%" in result
    assert r"19.56\% to 19.71\% (+0.15 percentage points" in result


def test_modified_quarterly_scores_fail_the_receipt(tmp_path):
    shutil.copy(SOURCE / "provenance.json", tmp_path)
    (tmp_path / "quarterly_scores.csv").write_text("different\n", encoding="utf-8")
    with pytest.raises(ValueError, match="receipt"):
        paragraph(tmp_path)
