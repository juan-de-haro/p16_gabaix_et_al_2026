"""A public site must pass the offline check before the Pages mirror is opened."""

import json

import jupytext
import nbformat
import pytest

import publish_site
from public_site_check import validate_public_site

PIPELINE = "team/example"
NOTEBOOK = "02_authorized"
NOTEBOOK_PATH = f"cb/notebooks/team--example/{NOTEBOOK}"


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


@pytest.fixture
def built(tmp_path):
    project = tmp_path / "project"
    site = project / "docs"
    write(
        project / "chartbook.toml",
        '[dataframes.summary]\npath="summary.csv"\n'
        f'[notebooks.{NOTEBOOK}]\nname="Aggregate"\npath="{NOTEBOOK}.ipynb"\n',
    )
    index = {
        "root": PIPELINE,
        "records": [{"kind": "Pipeline", "id": PIPELINE}],
    }
    for kind, name, key in [
        ("Dataframe", "summary", "summary"),
        ("Notebook", NOTEBOOK, "notebook/" + NOTEBOOK),
    ]:
        index["records"].append(
            {
                "kind": kind,
                "id": PIPELINE + ":" + key,
                "pipeline": PIPELINE,
                "ref": {"name": name},
            }
        )
    write(site / "index.json", json.dumps(index))
    write(site / "index.html", "<html>Summary</html>")
    write(site / (NOTEBOOK_PATH + ".html"), "<html>Dataset schema</html>")
    source = write(
        project / "src/notebooks" / (NOTEBOOK + ".ipynb.py"),
        "# %% [markdown]\n# # Aggregate\n\n# %%\nprint('Coverage')\n",
    )
    write(
        site / ("_sources/" + NOTEBOOK_PATH + ".ipynb"),
        nbformat.writes(jupytext.read(source)),
    )
    write(site / "searchindex.js", 'Search.setIndex({"docnames":["index"]});')
    return site, project


def test_current_public_render_passes_offline(built):
    validate_public_site(*built)


def test_internal_catalog_is_rejected(built):
    site, project = built
    path = site / "index.json"
    index = json.loads(path.read_text())
    index["records"].append(
        {
            "kind": "Dataframe",
            "id": PIPELINE + ":holdings_s12",
            "pipeline": PIPELINE,
            "ref": {"name": "holdings_s12"},
        }
    )
    write(path, json.dumps(index))
    with pytest.raises(ValueError, match="Unexpected public index record"):
        validate_public_site(site, project)


@pytest.mark.parametrize(
    "name",
    [
        "cb/dataframes/team--example/holdings_s12.html",
        "_sources/cb/dataframes/team--example/preprocessed_holdings.md",
        "cb/notebooks/team--example/01_example_notebook_interactive.html",
        "_downloads/ab/holdings.parquet",
        "_static/backup.csv",
        "debug.json",
        "_downloads/cd/old-case-list.html",
    ],
)
def test_private_or_retired_files_rejected_even_with_public_index(built, name):
    site, project = built
    write(site / name, "fictional row")
    with pytest.raises(ValueError, match="Unexpected file"):
        validate_public_site(site, project)


def test_outdated_notebook_source_rejected(built):
    site, project = built
    path = site / ("_sources/" + NOTEBOOK_PATH + ".ipynb")
    notebook = json.loads(path.read_text())
    notebook["cells"][-1]["source"] = ["print(private_firm_name)"]
    write(path, json.dumps(notebook))
    with pytest.raises(ValueError, match="Stale downloadable notebook"):
        validate_public_site(site, project)


def test_internal_catalog_used_to_build_and_publish_still_fails(built):
    site, project = built
    path = project / "chartbook.toml"
    write(
        path,
        path.read_text()
        + '\n[dataframes.holdings_s12]\npath="_data/clean/s12/test.parquet"\n',
    )
    path = site / "index.json"
    index = json.loads(path.read_bytes())
    index["records"].append(
        {
            "kind": "Dataframe",
            "id": PIPELINE + ":holdings_s12",
            "pipeline": PIPELINE,
            "ref": {"name": "holdings_s12"},
        }
    )
    write(path, json.dumps(index))
    with pytest.raises(ValueError, match="Internal asset registered"):
        validate_public_site(site, project)


def test_search_index_cannot_keep_removed_page(built):
    site, project = built
    write(
        site / "searchindex.js",
        'Search.setIndex({"docnames":["cb/dataframes/team--example/holdings_s12"]})',
    )
    with pytest.raises(ValueError, match="Stale document"):
        validate_public_site(site, project)


def test_publisher_stops_before_cloning(built, monkeypatch):
    site, project = built
    write(site / "raw.parquet", "private")
    monkeypatch.setattr(publish_site, "BASE_DIR", project)
    monkeypatch.setattr(publish_site, "DOCS_DIR", site)
    monkeypatch.setattr(
        publish_site, "git", lambda *a, **kw: pytest.fail("network call")
    )
    with pytest.raises(SystemExit, match="before any push"):
        publish_site.main()
