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


def test_summary_averages_quarters_by_window(tmp_path):
    out = tmp_path / "out"
    for i, q in enumerate(("2022Q3", "2022Q4", "2023Q1")):
        write_quarter(tmp_path, q, seed=i)
        rv.run(q, tmp_path, out, DIMS, log=lambda *_: None)
    summary = rv.summarize(["2022Q3", "2022Q4", "2023Q1"], out, log=lambda *_: None)
    assert set(summary.window) == {"paper", "sample"}
    paper = summary[summary.window.eq("paper")]
    # The paper's window ends in 2022Q4.
    assert set(paper.n_quarters) == {2}
    assert set(paper.last_quarter) == {"2022Q4"}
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


# ---------------------------------------------------------------- text inputs


def write_text(data_dir, quarter, permcos, m=8, seed=1):
    """Synthetic firm names and text embeddings of one quarter, with the
    metadata load_text checks."""
    from embeddings.text_embeddings import names_sha256

    rng = np.random.default_rng(seed)
    date = pd.Period(quarter, freq="Q").end_time.normalize()
    names = pd.DataFrame(
        {"quarter": date, "permco": permcos, "name": [f"FIRM {p} INC" for p in permcos]}
    )
    names_path = rv.text_names_path(quarter, data_dir)
    names_path.parent.mkdir(parents=True, exist_ok=True)
    names.to_parquet(names_path)
    paths = rv.text_input_paths(quarter, data_dir)
    for model, files in paths.items():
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


def test_text_embeddings_of_the_current_names_are_loaded(tmp_path):
    permcos = np.arange(1, 21)
    names_path, _ = write_text(tmp_path, "2022Q4", permcos)
    vectors, hashes = rv.load_text("2022Q4", permcos, tmp_path)
    assert set(vectors) == set(rv.TEXT_MODELS)
    assert all(v.shape == (20, 8) for v in vectors.values())
    assert hashes["firm_names"] == sha(names_path)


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
