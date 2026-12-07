"""Check the built ChartBook before copying its entire directory to GitHub Pages."""

import hashlib
import json
import tomllib
from pathlib import Path

import jupytext

SECTIONS = {
    "Dataframe": "dataframes",
    "Chart": "charts",
    "Notebook": "notebooks",
    "File": "files",
    "Model": "models",
}
DIAGNOSTICS = "_static/diagnostics/chartbook_metadata_diagnostics.csv"
WEB_ASSETS = {
    ".js",
    ".css",
    ".map",
    ".svg",
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".ico",
    ".woff",
    ".woff2",
    ".ttf",
    ".eot",
    ".mo",
    ".po",
}
ROOT_FILES = {
    ".buildinfo",
    ".chartbook-built",
    ".nojekyll",
    "index.json",
    "llms.txt",
    "objects.inv",
    "searchindex.js",
    "index.html",
    "search.html",
    "genindex.html",
    "_sources/index.md",
    "overview.html",
    "_sources/overview.md",
    DIAGNOSTICS,
    "_static/sbt-webpack-macros.html",
    "_static/webpack-macros.html",
    "_static/scripts/bootstrap.js.LICENSE.txt",
    "_static/scripts/fontawesome.js.LICENSE.txt",
}


def _cell_sources(notebook):
    return [(c["cell_type"], "".join(c["source"]).strip()) for c in notebook["cells"]]


def _reject_internal_catalog(manifest):
    # The public inventory in chartbook.toml is reviewed. Also detect someone
    # building/publishing from an internal copy installed as that root manifest.
    if manifest.get("files") or manifest.get("models"):
        raise ValueError("Internal file previews and models cannot be published.")
    restricted = {"holdings_s12", "investors_s12", "firm_monthly", "s12_exceptions"}
    prefixes = ("embeddings_", "preprocessed_", "firm_quarterly_jkp", "table02_")
    for kind in SECTIONS.values():
        for name, info in manifest.get(kind, {}).items():
            parts = set(Path(info["path"].replace("\\", "/")).parts)
            if (
                name in restricted
                or name.startswith(prefixes)
                or (
                    "_data" in parts
                    and parts & {"raw", "clean", "preprocessed", "embeddings"}
                )
            ):
                raise ValueError(
                    f"Internal asset registered in public chartbook.toml: {name}"
                )


def validate_public_site(site, project):
    """Check index registrations, page/download paths and notebook sources, offline."""
    site, project = Path(site), Path(project)
    manifest = tomllib.loads((project / "chartbook.toml").read_text(encoding="utf-8"))
    _reject_internal_catalog(manifest)
    index = json.loads((site / "index.json").read_bytes())
    root = index["root"]
    slug = root.replace("/", "--")
    expected = {
        kind: set(manifest.get(plural, {})) for kind, plural in SECTIONS.items()
    }
    found = {kind: set() for kind in expected}
    chart_hashes = {}
    for rec in index["records"]:
        kind = rec["kind"]
        if kind == "Pipeline" and rec["id"] == root:
            continue
        ref = rec.get("ref", {})
        name = ref.get("name")
        if kind == "Series":
            if name in expected["Dataframe"] and rec["dataframe"] == f"{root}:{name}":
                continue
        elif kind in found and name in expected[kind] and rec.get("pipeline") == root:
            found[kind].add(name)
            if kind == "Chart":
                chart_hashes[Path(manifest["charts"][name]["path"]).name] = rec.get(
                    "content_hash"
                )
            continue
        raise ValueError(f"Unexpected public index record: {rec['id']}")
    if found != expected:
        raise ValueError(
            "index.json does not match the public chartbook.toml; rebuild the site."
        )

    pages = set(ROOT_FILES)
    required = {"index.html", "index.json", "searchindex.js"}
    for page in (project / "docs_src/site").rglob("*.md"):
        relative = page.relative_to(project / "docs_src/site")
        pages.update(
            {
                relative.with_suffix(".html").as_posix(),
                "_sources/" + relative.as_posix(),
            }
        )
    for kind, names in expected.items():
        collection = SECTIONS[kind]
        for name in names:
            if kind == "Chart":
                stem = f"cb/charts/{slug}.{name}"
            else:
                stem = f"cb/{collection}/{slug}/{name}"
            pages.add(stem + ".html")
            pages.add("_sources/" + stem + (".ipynb" if kind == "Notebook" else ".md"))
            if kind == "Notebook":
                # Old Figure 7 downloads contain firm-level plots under the same IDs.
                # Verify their source cells in the notebook that Sphinx actually serves.
                path = site / ("_sources/" + stem + ".ipynb")
                source = project / "src/notebooks" / (name + ".ipynb.py")
                current = _cell_sources(jupytext.read(source))
                emitted = _cell_sources(json.loads(path.read_bytes()))
                heading = ("markdown", "# " + manifest[collection][name]["name"])
                if emitted != current and emitted != [heading, *current]:
                    raise ValueError(
                        f"Stale downloadable notebook: {name}; rebuild it from source."
                    )
                required.add(stem + ".html")

    for p in site.rglob("*"):
        rel = p.relative_to(site)
        key = rel.as_posix()
        if p.is_symlink():
            raise ValueError(f"Unexpected symbolic link in the public site: {key}")
        if not p.is_file():
            continue
        if key in pages:
            continue
        if (
            (rel.parts[0] == "_downloads" or rel.parts[:2] == ("_static", slug))
            and len(rel.parts) == 3
            and p.name in chart_hashes
        ):
            if (
                chart_hashes[p.name]
                != "sha256:" + hashlib.sha256(p.read_bytes()).hexdigest()
            ):
                raise ValueError(f"Stale chart download in the public site: {key}")
            continue
        if (
            rel.parts[0] in {"_static", "_images", "_sphinx_design_static"}
            and p.suffix.lower() in WEB_ASSETS
        ):
            continue
        # Sphinx/ablog generates chart category, tag, archive and year pages.
        if key in {"cb/charts.html", "_sources/cb/charts.md", "cb/charts/index.html"}:
            continue
        if key.startswith("cb/charts/index/") and p.suffix == ".html":
            continue
        raise ValueError(f"Unexpected file in the public site: {key}")
    if any(not (site / path).is_file() for path in required):
        raise ValueError("The public site is incomplete; rebuild it before publishing.")

    # Old search postings can survive the removal of the corresponding HTML.
    js = (site / "searchindex.js").read_text(encoding="utf-8").strip()
    begin = "Search.setIndex("
    if not js.startswith(begin) or not js.rstrip(";").endswith(")"):
        raise ValueError("Unrecognized Sphinx search index.")
    search = json.loads(js[len(begin) :].rstrip(";")[:-1])
    for docname in search["docnames"]:
        target = site / (docname + ".html")
        if not target.resolve().is_relative_to(site.resolve()) or not target.is_file():
            raise ValueError(f"Stale document in the public search index: {docname}")


if __name__ == "__main__":
    import argparse

    project = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("site", type=Path, nargs="?", default=project / "docs")
    args = parser.parse_args()
    validate_public_site(args.site, project)
    print("Public ChartBook checks passed.")
