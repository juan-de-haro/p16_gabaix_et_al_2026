"""Check that missing extension exhibits cannot be mistaken for ready outputs."""

import pytest

from data_comparison.check_report_exhibits import check


def test_missing_empty_and_duplicate_references(tmp_path):
    section = tmp_path / "section.tex"
    section.write_text(
        r"\DCInput{counts.tex}\DCInput{counts.tex}\DCIncludeFigure{history.pdf}",
        encoding="utf-8",
    )
    output = tmp_path / "output"
    output.mkdir()
    (output / "counts.tex").write_text("", encoding="utf-8")
    assert check(section, output) == ["counts.tex", "history.pdf"]
    (output / "counts.tex").write_text("table", encoding="utf-8")
    (output / "history.pdf").write_bytes(b"pdf")
    assert check(section, output) == []


def test_no_recognized_inputs_fails_closed(tmp_path):
    section = tmp_path / "section.tex"
    section.write_text("no inputs", encoding="utf-8")
    with pytest.raises(ValueError, match="No literal"):
        check(section, tmp_path)
