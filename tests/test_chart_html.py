"""Tests for chart_html.py.

uv run pytest tests/test_chart_html.py
"""

import base64

from chart_html import write_chart_html

# A 1x1 PNG: the bytes only need to round-trip.
PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII="
)


def test_writes_html_next_to_png_with_the_image_inside(tmp_path):
    png = tmp_path / "figure99_test.png"
    png.write_bytes(PNG)

    out = write_chart_html(png)

    assert out == tmp_path / "figure99_test.html"
    page = out.read_text(encoding="utf-8")
    assert f'src="data:image/png;base64,{base64.b64encode(PNG).decode()}"' in page
    assert "<title>figure99_test</title>" in page
    assert not (tmp_path / "figure99_test.html.part").exists()


def test_title_is_escaped_and_path_can_be_given(tmp_path):
    png = tmp_path / "a.png"
    png.write_bytes(PNG)

    out = write_chart_html(png, tmp_path / "b.html", title="R² <K>")

    assert out == tmp_path / "b.html"
    assert "<title>R² &lt;K&gt;</title>" in out.read_text(encoding="utf-8")
