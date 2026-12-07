"""Test valuation inputs, quarterly results and sample summaries with synthetic data."""

import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from benchmarks.relative_valuation import run_relative_valuation as rv

DIMS = (4, 10)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_quarter(data_dir, quarter, n=60, seed=0):
    """Synthetic preprocessed tables and embeddings of one quarter, with the
    metadata the runner checks."""
    rng = np.random.default_rng(seed)
    date = rv.quarter_date(quarter)
    permco = np.arange(n) + 1
    log_be = rng.normal(5, 1, n)
    signal = rng.normal(size=n)
    firms = pd.DataFrame(
        {
            "quarter": date,
            "permco": permco,
            "be": np.exp(log_be),
            "me": np.exp(0.8 * log_be + 0.5 * signal),
            "beta_60m": rng.normal(size=n),
            "at_gr1": rng.normal(size=n),
            "gp_at": rng.normal(size=n),
            "div_at": rng.normal(size=n),
        }
    )
    paths = rv.input_paths(quarter, data_dir)
    for key in ("firm_quarterly", "holdings"):
        paths[key].parent.mkdir(parents=True, exist_ok=True)
    firms.to_parquet(paths["firm_quarterly"])
    pd.DataFrame(
        {"quarter": date, "permco": permco, "investor_id": 1, "dollar_holding": 1.0}
    ).to_parquet(paths["holdings"])
    digest = sha(paths["holdings"])
    for i, model in enumerate(rv.EMBEDDINGS):
        values = rng.normal(size=(n, 12))
        if model != "placebo":
            values[:, 0] += signal  # the RS models carry the valuation signal
        emb = pd.DataFrame(values, columns=[f"emb_{j}" for j in range(12)])
        emb.insert(0, "permco", permco)
        emb.insert(0, "quarter", date)
        asset = paths["embeddings"][model]
        meta = paths["embedding_metadata"][model]
        asset.parent.mkdir(parents=True, exist_ok=True)
        meta.parent.mkdir(parents=True, exist_ok=True)
        emb.to_parquet(asset)
        meta.write_text(
            json.dumps(
                {
                    "input": {"file_sha256": digest},
                    "outputs": {"asset": {"sha256": sha(asset)}},
                }
            )
        )
    return paths


def test_stale_holdings_are_rejected(tmp_path):
    paths = write_quarter(tmp_path, "2022Q4")
    rv.load_inputs("2022Q4", tmp_path)
    changed = pd.read_parquet(paths["holdings"])
    changed["extra"] = 42
    changed.to_parquet(paths["holdings"])
    with pytest.raises(ValueError, match="stale holdings input"):
        rv.load_inputs("2022Q4", tmp_path)


def test_changed_asset_file_is_rejected(tmp_path):
    paths = write_quarter(tmp_path, "2022Q4")
    asset = paths["embeddings"]["rs_ranks"]
    changed = pd.read_parquet(asset)
    changed["emb_0"] += 1
    changed.to_parquet(asset)
    with pytest.raises(ValueError, match="rs_ranks: asset output hash mismatch"):
        rv.load_inputs("2022Q4", tmp_path)


def test_holdings_and_firms_must_have_the_same_firms(tmp_path):
    paths = write_quarter(tmp_path, "2022Q4")
    firms = pd.read_parquet(paths["firm_quarterly"])
    firms.iloc[1:].to_parquet(paths["firm_quarterly"])
    with pytest.raises(ValueError, match="holdings and firms differ"):
        rv.load_inputs("2022Q4", tmp_path)


def test_run_writes_one_table_per_quarter(tmp_path):
    write_quarter(tmp_path, "2022Q4")
    out = tmp_path / "out"
    tables, checks = rv.run("2022Q4", tmp_path, out, DIMS, log=lambda *_: None)
    for table in rv.TABLES:
        assert rv.output_path(table, "2022Q4", out).is_file()
    meta = json.loads((out / rv.METADATA / "2022Q4.json").read_text())
    assert meta["parameters"]["dimensions"] == list(DIMS)
    assert set(meta["outputs"]) == set(rv.TABLES)
    assert "commit" in meta["code"]

    results = tables["results"]
    assert not results.duplicated(rv.RESULT_KEY).any()
    # Beta and the characteristics once; the placebo and every RS model at
    # every K; the RS models also with the characteristics.
    assert results.query("model == 'beta'").n_dimensions.tolist() == [1]
    assert results.query("model == 'chars'").n_dimensions.tolist() == [4]
    assert sorted(results.query("model == 'placebo'").n_dimensions) == list(DIMS)
    for model in rv.RS_VARIANTS:
        rows = results[results.model.eq(model)]
        assert sorted(zip(rows.spec, rows.n_dimensions)) == [
            ("embeddings", 4),
            ("embeddings", 10),
            ("plus_chars", 4),
            ("plus_chars", 10),
        ]
    assert (results.query("model == 'rs_binary'").rv > 0.2).all()

    split = tables["split"]
    assert split.split.value_counts().to_dict() == {"train": 48, "test": 12}
    test = set(split.loc[split.split.eq("test"), "permco"])
    predictions = tables["predictions"]
    assert set(predictions.permco) == test
    assert predictions.groupby(rv.RESULT_KEY).size().eq(len(test)).all()
    assert len(predictions.groupby(rv.RESULT_KEY)) == len(results)


# ---------------------------------------------------------------- per-K models


def write_per_k(data_dir, quarter, name, k, n=60, seed=2):
    """A saved per-K estimate (rs_l_k4), estimated on the holdings on disk."""
    paths = rv.input_paths(quarter, data_dir)
    files = paths["per_k"][name]
    rng = np.random.default_rng(seed)
    emb = pd.DataFrame(rng.normal(size=(n, k)), columns=[f"emb_{j}" for j in range(k)])
    emb.insert(0, "permco", np.arange(n) + 1)
    emb.insert(0, "quarter", rv.quarter_date(quarter))
    for path in files.values():
        path.parent.mkdir(parents=True, exist_ok=True)
    emb.to_parquet(files["asset"])
    files[rv.METADATA].write_text(
        json.dumps(
            {
                "input": {"file_sha256": sha(paths["holdings"])},
                "outputs": {"asset": {"sha256": sha(files["asset"])}},
            }
        )
    )
    return files


def test_missing_per_k_models_are_reported_not_required(tmp_path):
    write_quarter(tmp_path, "2022Q4")
    out = tmp_path / "out"
    logged = []
    tables, _ = rv.run("2022Q4", tmp_path, out, DIMS, log=logged.append)
    assert not tables["results"].model.isin(list(rv.PER_K)).any()
    meta = json.loads((out / rv.METADATA / "2022Q4.json").read_text())
    expected = ["rs_l_k4", "rs_l_k10", "word2vec_k4", "word2vec_k10"]
    assert meta["models"]["not_saved"] == expected
    assert "rs_l" not in meta["models"]["scored"]
    # One entry per result left out, for the figures.
    assert {
        (e["model"], e["spec"], e["n_dimensions"]) for e in meta["models"]["left_out"]
    } == {(m, s, k) for m in rv.PER_K for k in (4, 10) for s in rv.SPECS}
    assert any("not saved, left out: rs_l_k4" in line for line in logged)
    # The benchmark reports what is missing; it does not tell to run anything.
    assert not any("doit" in line for line in logged)


def test_saved_per_k_estimates_are_scored_at_their_k(tmp_path):
    write_quarter(tmp_path, "2022Q4")
    write_per_k(tmp_path, "2022Q4", "rs_l_k4", 4)
    write_per_k(tmp_path, "2022Q4", "rs_l_k10", 10)
    out = tmp_path / "out"
    tables, _ = rv.run("2022Q4", tmp_path, out, DIMS, log=lambda *_: None)
    rows = tables["results"].query("model == 'rs_l'")
    assert sorted(zip(rows.spec, rows.n_dimensions)) == [
        ("embeddings", 4),
        ("embeddings", 10),
        ("plus_chars", 4),
        ("plus_chars", 10),
    ]
    assert (rows.label == "RS-L").all()
    meta = json.loads((out / rv.METADATA / "2022Q4.json").read_text())
    assert "rs_l" in meta["models"]["scored"]
    assert meta["models"]["not_saved"] == ["word2vec_k4", "word2vec_k10"]
    assert {"rs_l_k4:asset", "rs_l_k10:metadata"} <= set(meta["input"])


def test_only_the_saved_k_of_a_per_k_model_is_scored(tmp_path):
    write_quarter(tmp_path, "2022Q4")
    write_per_k(tmp_path, "2022Q4", "rs_l_k4", 4)
    tables, _ = rv.run("2022Q4", tmp_path, tmp_path / "out", DIMS, log=lambda *_: None)
    rows = tables["results"].query("model == 'rs_l'")
    assert set(rows.n_dimensions) == {4}
    meta = json.loads(rv.metadata_path("2022Q4", tmp_path / "out").read_text())
    left_out = {
        (e["model"], e["n_dimensions"]): e["reason"] for e in meta["models"]["left_out"]
    }
    assert left_out == {
        ("rs_l", 10): "not saved",
        ("word2vec", 4): "not saved",
        ("word2vec", 10): "not saved",
    }


def test_stale_per_k_estimate_is_rejected(tmp_path):
    paths = write_quarter(tmp_path, "2022Q4")
    write_per_k(tmp_path, "2022Q4", "rs_l_k4", 4)
    changed = pd.read_parquet(paths["holdings"])
    changed["extra"] = 42
    changed.to_parquet(paths["holdings"])
    # Re-record the new holdings in the required models, so only RS-L is stale.
    for model in rv.EMBEDDINGS:
        meta_path = paths["embedding_metadata"][model]
        meta = json.loads(meta_path.read_text())
        meta["input"]["file_sha256"] = sha(paths["holdings"])
        meta_path.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="rs_l_k4: stale holdings input"):
        rv.load_inputs("2022Q4", tmp_path)


def test_per_k_asset_without_metadata_is_rejected(tmp_path):
    write_quarter(tmp_path, "2022Q4")
    files = write_per_k(tmp_path, "2022Q4", "rs_l_k4", 4)
    files[rv.METADATA].unlink()
    with pytest.raises(ValueError, match="rs_l_k4: asset file without metadata"):
        rv.load_inputs("2022Q4", tmp_path)


def test_summary_averages_quarters_by_window(tmp_path):
    out = tmp_path / "out"
    for i, q in enumerate(("2022Q3", "2022Q4", "2023Q1")):
        write_quarter(tmp_path, q, seed=i)
        rv.run(q, tmp_path, out, DIMS, log=lambda *_: None)
    summary = rv.summarize(["2022Q3", "2022Q4", "2023Q1"], out, log=lambda *_: None)
    assert set(summary.window) == {"replication", "update"}
    paper = summary[summary.window.eq("replication")]
    # The replication ends in 2022Q4; the update starts in 2023Q1.
    assert set(paper.n_quarters) == {2}
    assert set(paper.last_quarter) == {"2022Q4"}
    update = summary[summary.window.eq("update")]
    assert set(update.n_quarters) == {1}
    assert set(update.first_quarter) == {"2023Q1"}
    per_quarter = pd.concat(
        pd.read_parquet(rv.output_path("results", q, out)) for q in ("2022Q3", "2022Q4")
    )
    expected = per_quarter.query("model == 'rs_l_min' and n_dimensions == 10")
    expected = expected.groupby("spec").rv.mean()
    got = paper.query("model == 'rs_l_min' and n_dimensions == 10").set_index("spec").rv
    pd.testing.assert_series_equal(
        got.sort_index(), expected.sort_index(), check_names=False
    )
    assert (out / "summary" / "metadata.json").is_file()


def test_summary_lists_the_results_left_out_by_window(tmp_path):
    out = tmp_path / "out"
    quarters = ("2022Q3", "2022Q4")
    for i, q in enumerate(quarters):
        write_quarter(tmp_path, q, seed=i)
    # RS-L at K = 4 in one quarter of two; never at K = 10.
    write_per_k(tmp_path, "2022Q4", "rs_l_k4", 4)
    for q in quarters:
        rv.run(q, tmp_path, out, DIMS, log=lambda *_: None)
    with pytest.warns(UserWarning, match="rs_l embeddings K=4"):
        summary = rv.summarize(list(quarters), out, log=lambda *_: None)
    assert not summary.model.eq("rs_l").any()
    meta = json.loads(rv.summary_metadata_path(out).read_text())
    left_out = {
        (e["model"], e["spec"], e["n_dimensions"]): e["reason"]
        for e in meta["left_out"]["replication"]
    }
    assert left_out[("rs_l", "embeddings", 4)] == "scored in 1 of 2 quarters"
    assert left_out[("rs_l", "plus_chars", 10)] == "not saved in any quarter"
    assert left_out[("word2vec", "embeddings", 10)] == "not saved in any quarter"
    assert len(left_out) == len(rv.PER_K) * 2 * len(rv.SPECS)


def test_summary_needs_every_quarter(tmp_path):
    with pytest.raises(FileNotFoundError, match="2022Q4"):
        rv.summarize(["2022Q4"], tmp_path, log=lambda *_: None)


def test_sample_quarters_are_whole_quarters(monkeypatch):
    monkeypatch.setattr(
        rv,
        "sample_dates",
        lambda: (pd.Timestamp("2024-02-01"), pd.Timestamp("2025-06-30")),
    )
    assert rv.sample_quarters() == ["2024Q2", "2024Q3", "2024Q4", "2025Q1", "2025Q2"]


def test_the_text_quarter_of_each_period():
    assert rv.text_quarter("replication") == "2022Q4"
    assert rv.text_quarter("update") == "2025Q4"


# ---------------------------------------------------------------- text inputs


def write_sources(data_dir, quarter, permcos, m=8, seed=1):
    """Synthetic firm names and full-size text embeddings of one quarter, with
    the metadata make_text_embeddings_k.load_sources checks."""
    from embeddings.text_embeddings import names_sha256

    rng = np.random.default_rng(seed)
    date = pd.Period(quarter, freq="Q").end_time.normalize()
    names = pd.DataFrame(
        {"quarter": date, "permco": permcos, "name": [f"FIRM {p} INC" for p in permcos]}
    )
    names_path = rv.text_names_path(quarter, data_dir)
    names_path.parent.mkdir(parents=True, exist_ok=True)
    names.to_parquet(names_path)
    paths = rv.text_source_paths(quarter, data_dir)
    for files in paths.values():
        emb = pd.DataFrame(
            rng.normal(size=(len(permcos), m)), columns=[f"emb_{j}" for j in range(m)]
        )
        emb.insert(0, "permco", permcos)
        emb.insert(0, "quarter", date)
        for path in files.values():
            path.parent.mkdir(parents=True, exist_ok=True)
        emb.to_parquet(files["asset"])
        files["metadata"].write_text(
            json.dumps(
                {
                    "input": {"content_sha256": names_sha256(names)},
                    "outputs": {"asset": {"sha256": sha(files["asset"])}},
                }
            )
        )
    return names_path, paths


def write_text(data_dir, quarter, permcos, m=8, seed=1):
    """write_sources, and the reduced models the --text run reads, saved as
    make_text_embeddings_k.py saves them (random vectors: no UMAP fit), in
    reversed permco order."""
    from embeddings import make_text_embeddings_k as text_k

    names_path, sources = write_sources(data_dir, quarter, permcos, m, seed)
    _, _, hashes = text_k.load_sources(quarter, data_dir=data_dir)
    rng = np.random.default_rng(seed + 1)
    date = pd.Period(quarter, freq="Q").end_time.normalize()
    rows = np.asarray(permcos)[::-1]
    for k in rv.TEXT_DIMENSIONS:
        for name in rv.TEXT_MODELS:
            table = text_k.embedding_table(
                "permco", rows, rng.normal(size=(len(rows), k)), date
            )
            text_k.save(quarter, name, k, table, hashes, data_dir)
    return names_path, sources


def test_reduced_text_models_are_loaded_by_k_in_permco_order(tmp_path):
    permcos = np.arange(1, 21)
    names_path, _ = write_text(tmp_path, "2022Q4", permcos)
    models, hashes = rv.load_text("2022Q4", permcos, tmp_path)
    assert set(models) == set(rv.TEXT_DIMENSIONS)
    for k, tables in models.items():
        assert set(tables) == set(rv.TEXT_MODELS)
        for table in tables.values():
            assert table["permco"].tolist() == permcos.tolist()
            assert list(table.filter(like="emb_").columns) == [
                f"emb_{i}" for i in range(k)
            ]
    assert hashes["firm_names"] == sha(names_path)
    assert "cohere/umap_k4:asset" in hashes and "openai/pca_k10:metadata" in hashes


def test_missing_reduced_model_says_how_to_make_it(tmp_path):
    permcos = np.arange(1, 21)
    write_text(tmp_path, "2022Q4", permcos)
    rv.text_input_paths("2022Q4", tmp_path)["cohere/umap_k10"]["asset"].unlink()
    with pytest.raises(FileNotFoundError, match="doit text_embeddings_k"):
        rv.load_text("2022Q4", permcos, tmp_path)


def test_renamed_firm_with_the_same_permco_is_rejected(tmp_path):
    permcos = np.arange(1, 21)
    names_path, _ = write_text(tmp_path, "2022Q4", permcos)
    names = pd.read_parquet(names_path)
    names.loc[names.permco == 5, "name"] = "RENAMED CORP"
    names.to_parquet(names_path)
    with pytest.raises(ValueError, match="stale firm names"):
        rv.load_text("2022Q4", permcos, tmp_path)


def test_same_names_in_another_row_order_are_accepted(tmp_path):
    # The check compares the (permco, name) pairs, not the bytes of the file.
    permcos = np.arange(1, 21)
    names_path, _ = write_text(tmp_path, "2022Q4", permcos)
    names = pd.read_parquet(names_path)
    names.iloc[::-1].to_parquet(names_path)
    rv.load_text("2022Q4", permcos, tmp_path)


def test_model_reduced_from_another_source_file_is_rejected(tmp_path):
    permcos = np.arange(1, 21)
    _, sources = write_text(tmp_path, "2022Q4", permcos)
    table = pd.read_parquet(sources["openai"]["asset"])
    table["emb_0"] += 1.0
    table.to_parquet(sources["openai"]["asset"])
    with pytest.raises(ValueError, match="stale source"):
        rv.load_text("2022Q4", permcos, tmp_path)


@pytest.mark.parametrize(
    "attr, value",
    [
        ("UMAP_PARAMS", {"n_neighbors": 50, "min_dist": 0.0, "metric": "euclidean"}),
        ("SEED", 1),
    ],
)
def test_model_reduced_with_other_settings_is_rejected(
    tmp_path, monkeypatch, attr, value
):
    # Saved with the settings of make_text_embeddings_k.py, then the settings
    # change: the saved UMAP reduction is stale and must not be scored.
    from embeddings import make_text_embeddings_k as text_k

    permcos = np.arange(1, 21)
    write_text(tmp_path, "2022Q4", permcos)
    monkeypatch.setattr(text_k, attr, value)
    with pytest.raises(ValueError, match="stale settings"):
        rv.load_text("2022Q4", permcos, tmp_path)


def test_reduced_model_of_other_firms_is_rejected(tmp_path):
    permcos = np.arange(1, 21)
    write_text(tmp_path, "2022Q4", permcos)
    with pytest.raises(ValueError, match="covers other firms"):
        rv.load_text("2022Q4", np.arange(1, 22), tmp_path)
