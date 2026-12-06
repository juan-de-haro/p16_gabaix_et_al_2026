"""Tests for check_openai_dimensions.py, with a fake OpenAI client (no API calls).

uv run pytest tests/test_check_openai_dimensions.py
"""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from test_text_embeddings import FakeOpenAI, Q, _limiter, _names, _vector, _write_names

from embeddings import check_openai_dimensions as check
from embeddings import make_openai_embeddings as oa
from embeddings import text_embeddings as te


class MatryoshkaOpenAI(FakeOpenAI):
    """Returns, at K dimensions, the first K of the full vector at unit length:
    what the real API is documented to do."""

    def __init__(self):
        super().__init__()
        self.dimensions = []

    def create(self, model, input, dimensions, encoding_format):
        self.dimensions.append(dimensions)
        response = super().create(model, input, oa.N_DIMENSIONS, encoding_format)
        for d in response.data:
            v = np.asarray(d.embedding)[:dimensions]
            d.embedding = (v / np.linalg.norm(v)).tolist()
        return response


def _run(tmp_path, names, client, **kwargs):
    names_dir = tmp_path / "firm_names"
    if not names_dir.exists():
        names_dir = _write_names(tmp_path, names)
    else:
        names.to_parquet(names_dir / f"{Q}.parquet", index=False)
    limiter, _ = _limiter(oa.RATE_LIMITS)
    check.run(Q, client, limiter, names_dir, tmp_path / "out", **kwargs)
    return names_dir


def test_requests_every_dimension_and_saves_them(tmp_path):
    names = _names()
    fake = MatryoshkaOpenAI()
    _run(tmp_path, names, fake)
    assert sorted(set(fake.dimensions)) == sorted(check.DIMENSIONS)

    arrays, permcos = check.load(Q, tmp_path / "out")
    assert list(permcos) == sorted(names.permco)
    for k in check.DIMENSIONS:
        assert arrays[k].shape == (len(names), k)
    # The firm order follows permco, and each row is the vector of its name.
    first = names.set_index("permco").name[permcos[0]]
    expected = np.asarray(_vector(first, oa.N_DIMENSIONS))
    np.testing.assert_allclose(
        arrays[oa.N_DIMENSIONS][0], expected / np.linalg.norm(expected)
    )

    meta = json.loads(check.output_paths(Q, tmp_path / "out")[1].read_text())
    assert meta["input"]["content_sha256"] == te.names_sha256(names)
    assert set(meta["api"]) == {f"k{k}" for k in check.DIMENSIONS}


def test_truncation_matches_a_matryoshka_api(tmp_path):
    from benchmarks.relative_valuation.run_relative_valuation import reduce_text

    _run(tmp_path, _names(), MatryoshkaOpenAI())
    arrays, _ = check.load(Q, tmp_path / "out")
    for k in (4, 10):
        np.testing.assert_allclose(
            reduce_text(arrays[oa.N_DIMENSIONS], "truncate", k), arrays[k], atol=1e-12
        )


def test_no_api_call_when_up_to_date(tmp_path):
    names = _names()
    _run(tmp_path, names, MatryoshkaOpenAI())
    again = MatryoshkaOpenAI()
    _run(tmp_path, names, again)
    assert again.calls == []
    _run(tmp_path, names, again, refresh=True)
    assert again.calls


def test_calls_again_when_the_names_change(tmp_path):
    names = _names()
    _run(tmp_path, names, MatryoshkaOpenAI())
    renamed = names.assign(name=names["name"].str.replace("INC", "CORP"))
    again = MatryoshkaOpenAI()
    _run(tmp_path, renamed, again)
    assert again.calls


def test_load_rejects_files_with_other_firms(tmp_path):
    _run(tmp_path, _names(), MatryoshkaOpenAI())
    tables, _ = check.output_paths(Q, tmp_path / "out")
    frame = pd.read_parquet(tables[4])
    frame.iloc[::-1].to_parquet(tables[4], index=False)
    try:
        check.load(Q, tmp_path / "out")
    except ValueError as error:
        assert "k4.parquet" in str(error)
    else:
        raise AssertionError("load accepted files in another firm order")


def test_available_only_when_every_file_exists(tmp_path):
    out = tmp_path / "out"
    assert not check.available(Q, out)
    _run(tmp_path, _names(), MatryoshkaOpenAI())
    assert check.available(Q, out)
    tables, _ = check.output_paths(Q, out)
    tables[10].unlink()
    assert not check.available(Q, out)


def test_reduce_leaves_out_the_api_without_the_check():
    from benchmarks.relative_valuation import openai_reductions as oar

    rng = np.random.default_rng(0)
    saved = rng.normal(size=(30, oa.N_DIMENSIONS))
    assert list(oar.reduce(saved, None, 4)) == ["Truncation", "PCA"]
    api = {4: saved[:, :4]}
    assert list(oar.reduce(saved, api, 4)) == ["API", "Truncation", "PCA"]


def test_default_build_never_runs_the_check():
    """Not a default task, and notebook 03 does not list its files as file_dep
    (doit would run the check, and call the API, to build the notebook).

    dodo.py is imported in a subprocess: it changes os.environ and reads paths
    relative to the project root.
    """
    root = Path(__file__).resolve().parents[1]
    code = """
import dodo
from embeddings.check_openai_dimensions import output_paths
from settings import PAPER_CROSS_SECTION_QUARTER as q

assert "openai_dimension_check" not in dodo.DOIT_CONFIG["default_tasks"]
names = [t["name"] for t in dodo.task_text_embeddings()]
assert not any("dimension_check" in n for n in names), names
tables, meta_path = output_paths(q)
outputs = {str(p) for p in [*tables.values(), meta_path]}
for task in dodo.task_run_notebooks():
    deps = {str(d) for d in task["file_dep"]}
    assert not outputs & deps, task["name"]
print("ok")
"""
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=root, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip().endswith("ok")
