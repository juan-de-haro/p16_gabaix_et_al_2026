"""Write an HTML page that shows a figure's PNG, for the ChartBook site.

ChartBook shows a chart by embedding its HTML file in the chart's page (an
iframe), so a chart declared in chartbook.toml must be HTML. The figures of the
paper are matplotlib PNGs. This module writes, next to each PNG, an HTML file
with the PNG inside (base64), so the page needs no other file once ChartBook
copies it to the site or to a snapshot.

dodo.py runs it after each figure script (task_figures). Usage on its own:

    uv run python src/chart_html.py _output/figures/<name>/<name>.png
"""

import base64
import html
import sys
from pathlib import Path


def write_chart_html(png_path, html_path=None, title=None):
    """Write html_path (default: png_path with .html) showing the PNG.

    The image keeps its aspect ratio and fits the width and the height of the
    window, so it is whole in the chart's frame on the site.
    """
    png_path = Path(png_path)
    html_path = Path(html_path) if html_path else png_path.with_suffix(".html")
    title = html.escape(title or png_path.stem)
    data = base64.b64encode(png_path.read_bytes()).decode("ascii")
    page = (
        "<!DOCTYPE html>\n"
        '<html lang="en">\n'
        "<head>\n"
        '<meta charset="utf-8">\n'
        f"<title>{title}</title>\n"
        "<style>\n"
        "html, body { margin: 0; height: 100%; background: #fff; }\n"
        "img { display: block; margin: 0 auto; max-width: 100%;"
        " max-height: 100vh; object-fit: contain; }\n"
        "</style>\n"
        "</head>\n"
        "<body>\n"
        f'<img src="data:image/png;base64,{data}" alt="{title}">\n'
        "</body>\n"
        "</html>\n"
    )
    # Write to a temporary file first, so a failed run leaves no partial page.
    tmp = html_path.with_suffix(".html.part")
    tmp.write_text(page, encoding="utf-8")
    tmp.replace(html_path)
    return html_path


if __name__ == "__main__":
    for path in sys.argv[1:]:
        print(write_chart_html(path))
