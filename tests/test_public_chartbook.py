"""End-to-end check of the public ChartBook with every excluded input present."""

import json
import os
import re
import shutil
import subprocess
import sys
import sysconfig
import tomllib
from pathlib import Path

import jupytext
import nbformat
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
INTERNAL = Path("config/chartbook-internal.toml")
KINDS = ("dataframes", "charts", "notebooks", "files", "models")
FIGURES = {
    f"{base}{suffix}"
    for base in (
        "figure03_rs_variance_explained",
        "figure04_variance_explained_chars_text",
        "figure05_relative_valuation",
        "figure06_relative_valuation_emb_plus_chars",
        "figure07_relative_valuation_text",
        "figure09_return_comovement",
        "figure10_return_comovement_emb_plus_chars",
        "figure11_return_comovement_high_dim",
        "figure12_managed_portfolio",
        "figure13_managed_portfolio_high_dim",
    )
    for suffix in ("", "_update")
}
PUBLIC_TABLES = FIGURES | {
    "s12_quarterly_coverage",
    "s12_validation_by_quarter",
    "return_comovement_results",
    "relative_valuation_results",
    "managed_portfolio_results",
    "managed_portfolio_results_update",
    "frozen_valuation_quarterly",
}
ROW_LEVEL_TABLES = {
    "holdings_s12",
    "investors_s12",
    "preprocessed_holdings",
    "preprocessed_investors",
    "firm_monthly",
}
EXAMPLE = "01_example_notebook_interactive"
PUBLIC_MARKER = "publicaggregatefixture07"
PRIVATE_PATTERN = re.compile(rb"privatefixture[0-9]+z")


def _catalog(path):
    with path.open("rb") as stream:
        return tomllib.load(stream)


def _assets(catalog):
    return {
        (kind, name): entry
        for kind in KINDS
        for name, entry in catalog.get(kind, {}).items()
    }


def test_public_catalog_is_limited_to_reviewed_outputs():
    public = _catalog(ROOT / "chartbook.toml")
    internal = _catalog(ROOT / INTERNAL)
    assert set(public["dataframes"]) == PUBLIC_TABLES
    assert set(public["charts"]) == FIGURES | {"frozen_valuation_update"}
    assert not public.get("files") and not public.get("models")
    assert ROW_LEVEL_TABLES <= internal["dataframes"].keys()
    assert EXAMPLE not in internal.get("notebooks", {})
    assert EXAMPLE not in public.get("notebooks", {})
    for (kind, name), entry in _assets(public).items():
        assert entry["path"] == internal[kind][name]["path"]


def _materialize(project, kind, entry, marker):
    """Write only invented inputs. Resolve globs as a single example quarter."""
    path = project / entry["path"].replace("*", "2022Q4")
    assert path.resolve().is_relative_to(project)
    path.parent.mkdir(exist_ok=True, parents=True)
    if kind == "dataframes":
        # The marker is a row value. A schema-only description cannot expose it.
        values = {"model": [marker], "score": [0.25]}
        if marker != PUBLIC_MARKER:
            values = {"investor_id": [marker], "permco": [900001], "shares": [13]}
        if date_col := entry.get("date_col"):
            values[date_col] = pd.to_datetime(["2022-12-31"])
        table = pd.DataFrame(values)
        if path.suffix == ".parquet":
            table.to_parquet(path, index=False)
        else:
            assert path.suffix == ".csv", path
            table.to_csv(path, index=False)
    elif kind == "notebooks" and marker == PUBLIC_MARKER:
        # Use the checked-in notebook source. The mock project has no WRDS
        # credentials and does not execute notebook cells or call external APIs.
        name = path.name + ".py"
        source = project / "src" / "notebooks" / name
        source.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(ROOT / "src" / "notebooks" / name, source)
        nbformat.write(jupytext.read(source, as_version=4), path)
    elif kind == "notebooks":
        notebook = {
            "nbformat": 4,
            "nbformat_minor": 5,
            "metadata": {"language_info": {"name": "python"}},
            "cells": [
                {
                    "cell_type": "markdown",
                    "id": "fixture",
                    "source": [marker],
                    "metadata": {},
                }
            ],
        }
        path.write_text(json.dumps(notebook), encoding="utf-8")
    elif path.suffix == ".html":
        path.write_text(f"<html><body>{marker}</body></html>", encoding="utf-8")
    else:
        # Internal per-model metadata directories are registered with no suffix.
        assert kind == "files" and not path.suffix, path
        path.mkdir(exist_ok=True)
        (path / "metadata.json").write_text(json.dumps({"run": marker}), "utf-8")


def test_real_public_site_excludes_every_internal_asset(tmp_path):
    project = tmp_path / "pipeline"
    project.mkdir()
    public = _assets(_catalog(ROOT / "chartbook.toml"))
    internal = _assets(_catalog(ROOT / INTERNAL))
    excluded = sorted(internal.keys() - public.keys())
    assert ROW_LEVEL_TABLES <= {name for kind, name in excluded if kind == "dataframes"}
    markers = {
        f"privatefixture{i:03d}z": key for i, key in enumerate(excluded, start=1)
    }
    shutil.copytree(ROOT / "docs_src", project / "docs_src")
    shutil.copyfile(ROOT / "chartbook.toml", project / "chartbook.toml")
    shutil.copyfile(ROOT / "README.md", project / "README.md")
    (project / INTERNAL.parent).mkdir()
    shutil.copyfile(ROOT / INTERNAL, project / INTERNAL)
    for (kind, _), entry in public.items():
        _materialize(project, kind, entry, PUBLIC_MARKER)
    for marker, (kind, name) in markers.items():
        _materialize(project, kind, internal[kind, name], marker)
    # Also leave an obsolete executed template in the inputs, as on an existing
    # developer checkout. The public builder must not pick it up by discovery.
    old_template = {"path": f"_output/notebooks/{EXAMPLE}.ipynb"}
    _materialize(project, "notebooks", old_template, "privatefixture000z")
    markers["privatefixture000z"] = ("notebooks", EXAMPLE)

    # Run the installed ChartBook (the same version as the pytest interpreter).
    env = dict(os.environ)
    env["PATH"] = sysconfig.get_path("scripts") + os.pathsep + env.get("PATH", "")
    env["PYTHONUTF8"] = "1"
    env["NO_COLOR"] = "1"
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from chartbook.cli import main; main()",
            "docs",
            "build",
        ],
        cwd=project,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=300,
    )
    (tmp_path / "chartbook-build.log").write_text(result.stdout, encoding="utf-8")
    assert result.returncode == 0, result.stdout[-8000:]
    site = project / "docs"
    assert (site / "index.html").is_file() and (site / "searchindex.js").is_file()
    records = json.loads((site / "index.json").read_text("utf-8"))["records"]
    tables = {
        record["id"].rsplit(":", 1)[1]: record
        for record in records
        if record.get("kind") == "Dataframe"
    }
    assert tables.keys() == PUBLIC_TABLES
    assert PUBLIC_MARKER in str(tables["relative_valuation_results"]["glimpse"])
    leaked = []
    for path in site.rglob("*"):
        if not path.is_file():
            continue
        rel = path.relative_to(site).as_posix()
        assert path.suffix.lower() not in {".parquet", ".arrow", ".feather"}, rel
        assert EXAMPLE not in rel.lower(), rel
        for match in set(PRIVATE_PATTERN.findall(path.read_bytes().lower())):
            leaked.append((markers[match.decode()], rel))
    assert not leaked, f"Excluded asset content was rendered: {leaked}"
