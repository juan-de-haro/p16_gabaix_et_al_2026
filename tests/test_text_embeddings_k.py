"""Tests for make_text_embeddings_k.py: the text-based embeddings reduced to
K = 4 and 10 (Figure 7), on synthetic data.

uv run pytest tests/test_text_embeddings_k.py
"""

import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from embeddings import make_text_embeddings_k as text_k
from embeddings.text_embeddings import names_sha256

Q = "2022Q4"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _vectors(n=200, m=40, seed=0):
    rng = np.random.default_rng(seed)
    # Columns of decreasing scale, so the principal components are distinct.
    return rng.normal(size=(n, m)) * np.linspace(3, 0.5, m)


def write_sources(data_dir, permcos, m=40):
    """Synthetic firm names and full-size text embeddings, in reversed permco
    order, with the metadata load_sources checks."""
    date = pd.Period(Q, freq="Q").end_time.normalize()
    names = pd.DataFrame(
        {"quarter": date, "permco": permcos, "name": [f"FIRM {p} INC" for p in permcos]}
    )
    names_path = text_k.names_path(Q, data_dir)
    names_path.parent.mkdir(parents=True, exist_ok=True)
    names.to_parquet(names_path)
    sources = text_k.source_paths(Q, data_dir)
    for i, files in enumerate(sources.values()):
        emb = pd.DataFrame(
            _vectors(len(permcos), m, seed=i), columns=[f"emb_{j}" for j in range(m)]
        )
        emb.insert(0, "permco", permcos)
        emb.insert(0, "quarter", date)
        emb = emb.iloc[::-1]
        for path in files.values():
            path.parent.mkdir(parents=True, exist_ok=True)
        emb.to_parquet(files["asset"], index=False)
        files["metadata"].write_text(
            json.dumps(
                {
                    "input": {"content_sha256": names_sha256(names)},
                    "outputs": {"asset": {"sha256": sha(files["asset"])}},
                }
            )
        )
    return names_path, sources


# ---------------------------------------------------------------- reduction


def test_truncation_keeps_the_first_dimensions_at_unit_length():
    vectors = _vectors()
    reduced = text_k.reduce_text(vectors, "truncate", 4)
    assert reduced.shape == (200, 4)
    np.testing.assert_allclose(np.linalg.norm(reduced, axis=1), 1.0)
    # The same direction as the first four dimensions.
    ratio = vectors[:, :4] / reduced
    np.testing.assert_allclose(ratio, ratio[:, :1] * np.ones((1, 4)))


def test_pca_gives_k_components_ordered_by_variance():
    vectors = _vectors()
    reduced = text_k.reduce_text(vectors, "pca", 10)
    assert reduced.shape == (200, 10)
    variance = reduced.var(axis=0)
    assert (np.diff(variance) <= 1e-12).all()
    # Uncorrelated, centered components.
    np.testing.assert_allclose(reduced.mean(axis=0), 0.0, atol=1e-10)
    cov = np.cov(reduced, rowvar=False)
    np.testing.assert_allclose(cov - np.diag(np.diag(cov)), 0.0, atol=1e-8)
    # Nested: the first 4 components at K = 10 are the components at K = 4.
    np.testing.assert_allclose(
        np.abs(text_k.reduce_text(vectors, "pca", 4)), np.abs(reduced[:, :4])
    )


def test_umap_gives_k_finite_dimensions_and_is_reproducible():
    vectors = _vectors(n=120, m=20)
    reduced = text_k.reduce_text(vectors, "umap", 4)
    assert reduced.shape == (120, 4)
    assert np.isfinite(reduced).all()
    np.testing.assert_allclose(text_k.reduce_text(vectors, "umap", 4), reduced)


def test_unknown_reduction_fails():
    with pytest.raises(ValueError, match="Unknown reduction"):
        text_k.reduce_text(_vectors(), "tsne", 4)


def test_every_reduction_is_a_known_method_of_a_source():
    assert {source for source, _ in text_k.REDUCTIONS.values()} == set(text_k.SOURCES)
    assert {method for _, method in text_k.REDUCTIONS.values()} == {
        "umap",
        "truncate",
        "pca",
    }
    assert text_k.model_name("cohere_pca", 10) == "cohere/pca_k10"
    assert text_k.model_name("openai", 4) == "openai/truncate_k4"
    paths = text_k.output_paths("cohere", 4, Q, "data")
    assert (
        paths["asset"].as_posix()
        == "data/embeddings/cohere/umap_k4/asset/2022Q4.parquet"
    )


# ---------------------------------------------------------------- inputs


def test_sources_are_loaded_sorted_by_permco(tmp_path):
    permcos = np.arange(1, 41)
    write_sources(tmp_path, permcos)
    order, vectors, hashes = text_k.load_sources(Q, data_dir=tmp_path)
    assert order.tolist() == permcos.tolist()
    # The first firm's row: the last one written.
    np.testing.assert_allclose(vectors["cohere"][0], _vectors(40, 40, seed=0)[0])
    assert set(hashes) >= {"firm_names", "cohere:asset", "openai:metadata"}


def test_sources_of_other_names_are_rejected(tmp_path):
    names_path, _ = write_sources(tmp_path, np.arange(1, 41))
    names = pd.read_parquet(names_path)
    names.loc[names.permco == 3, "name"] = "RENAMED CORP"
    names.to_parquet(names_path)
    with pytest.raises(ValueError, match="stale firm names"):
        text_k.load_sources(Q, data_dir=tmp_path)


def test_changed_source_file_is_rejected(tmp_path):
    _, sources = write_sources(tmp_path, np.arange(1, 41))
    table = pd.read_parquet(sources["cohere"]["asset"])
    table.iloc[:5].to_parquet(sources["cohere"]["asset"], index=False)
    with pytest.raises(ValueError, match="hash mismatch"):
        text_k.load_sources(Q, data_dir=tmp_path)


def test_sources_must_cover_the_given_firms(tmp_path):
    write_sources(tmp_path, np.arange(1, 41))
    with pytest.raises(ValueError, match="cover other firms"):
        text_k.load_sources(Q, np.arange(1, 42), data_dir=tmp_path)


# ---------------------------------------------------------------- run


def test_run_saves_each_model_and_k_with_its_provenance(tmp_path):
    permcos = np.arange(1, 41)
    names_path, sources = write_sources(tmp_path, permcos)
    names = ("openai", "openai_pca", "cohere_pca")  # no UMAP fit: fast
    paths = text_k.run(Q, names, data_dir=tmp_path, log=lambda *_: None)
    assert set(paths) == {text_k.model_name(n, k) for n in names for k in (4, 10)}
    _, vectors, _ = text_k.load_sources(Q, data_dir=tmp_path)
    for name in names:
        source, method = text_k.REDUCTIONS[name]
        for k in text_k.DIMENSIONS:
            files = paths[text_k.model_name(name, k)]
            table = pd.read_parquet(files["asset"])
            assert list(table.columns) == ["quarter", "permco"] + [
                f"emb_{i}" for i in range(k)
            ]
            assert table["permco"].tolist() == permcos.tolist()
            assert (table["quarter"] == pd.Timestamp("2022-12-31")).all()
            np.testing.assert_allclose(
                table.filter(like="emb_").to_numpy(),
                text_k.reduce_text(vectors[source], method, k),
            )
            meta = json.loads(files["metadata"].read_text())
            assert meta["model"] == text_k.model_name(name, k)
            assert meta["parameters"] == {
                "source": source,
                "reduction": method,
                "n_dimensions": k,
            }
            assert meta["input"][f"{source}:asset"]["file_sha256"] == sha(
                sources[source]["asset"]
            )
            assert meta["input"]["firm_names"]["file_sha256"] == sha(names_path)
            assert meta["outputs"]["asset"]["sha256"] == sha(files["asset"])


def test_umap_parameters_are_in_the_metadata():
    params = text_k.parameters("cohere", 4)
    assert params["umap"] == {**text_k.UMAP_PARAMS, "random_state": text_k.SEED}
    assert "umap" not in text_k.parameters("openai", 4)
