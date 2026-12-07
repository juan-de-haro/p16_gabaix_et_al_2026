"""Exercise the actual LaTeX build with competing output directories."""

import shutil
from pathlib import Path

import pytest


@pytest.fixture
def dodo_module(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    import dodo

    return dodo


@pytest.mark.skipif(
    not shutil.which("latexmk") or not shutil.which("xelatex"),
    reason="LaTeX unavailable",
)
def test_compile_report_uses_configured_output(tmp_path, monkeypatch, dodo_module):
    dodo = dodo_module
    reports = tmp_path / "reports"
    reports.mkdir()
    selected = tmp_path / "selected output"
    selected.mkdir()
    default = tmp_path / "_output"
    default.mkdir()
    (default / "marker.tex").write_text(r"\errmessage{WRONG OUTPUT DIRECTORY}")
    (selected / "marker.tex").write_text(r"\def\testmarker{Selected output}")
    (default / "data_comparison").mkdir()
    (selected / "data_comparison").mkdir()
    (default / "data_comparison/marker.tex").write_text(
        r"\errmessage{WRONG EXTENSION DIRECTORY}"
    )
    (selected / "data_comparison/marker.tex").write_text(
        r"\def\dcmarker{Selected extension}"
    )
    report_header = (
        Path(dodo.__file__)
        .parent.joinpath("reports/report.tex")
        .read_text()
        .splitlines()[2]
    )
    extension = (
        Path(dodo.__file__).parent / "reports/sections/data_comparison.tex"
    ).read_text()
    extension = extension.split(r"\section{", 1)[0]
    (reports / "report.tex").write_text(
        report_header
        + "\n"
        + r"\documentclass{article}"
        + "\n"
        + r"\begin{document}\input{\PathToOutput/marker.tex}\testmarker"
        + extension
        + r"\DCInput{marker.tex}\dcmarker\end{document}"
    )
    monkeypatch.chdir(tmp_path)
    dodo.compile_report(selected)
    assert (reports / "report.pdf").is_file()


def test_compile_report_rejects_unsafe_path(tmp_path, dodo_module):
    with pytest.raises(ValueError, match="unsupported"):
        dodo_module.compile_report(tmp_path / 'bad"path')


def test_windows_default_and_custom_paths(dodo_module):
    assert dodo_module.tex_output_path(r"C:\project\_output") == "C:/project/_output"
    assert (
        dodo_module.tex_output_path(r"D:\my project\results") == "D:/my project/results"
    )
