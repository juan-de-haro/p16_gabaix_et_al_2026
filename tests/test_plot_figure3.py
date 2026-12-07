"""Tests for plot_figure3.py, on synthetic components tables.

uv run pytest tests/test_plot_figure3.py
"""

import numpy as np
import pandas as pd
import pytest

from embeddings.make_rs_embeddings import MODELS
from plots.plot_figure3 import (
    OUT_NAME,
    average_curves,
    load_components,
    run,
)


def _write_components(root, quarters, models=MODELS, n=8):
    for j, model in enumerate(models):
        for q in quarters:
            ratio = np.full(n, 0.05 + 0.01 * j)
            frame = pd.DataFrame(
                {
                    "quarter": pd.Period(q, freq="Q").end_time.normalize(),
                    "k": np.arange(1, n + 1),
                    "explained_variance_ratio": ratio,
                    "cumulative_explained_variance": ratio.cumsum(),
                }
            )
            path = root / model / "components" / f"{q}.parquet"
            path.parent.mkdir(parents=True, exist_ok=True)
            frame.to_parquet(path, index=False)


def test_average_curves(tmp_path):
    _write_components(tmp_path, ["2022Q1", "2022Q2"])
    curves = average_curves(load_components(tmp_path))
    assert list(curves.columns) == list(MODELS)
    assert curves.index.min() == 4 and curves.index.max() == 8
    np.testing.assert_allclose(curves.loc[4, "rs_binary"], 4 * 0.05)


def test_load_components_requires_same_quarters(tmp_path):
    _write_components(tmp_path, ["2022Q1", "2022Q2"])
    _write_components(tmp_path, ["2022Q3"], models=["rs_l_min"])
    with pytest.raises(ValueError, match="different quarters"):
        load_components(tmp_path)


def test_load_components_keeps_the_period(tmp_path):
    _write_components(tmp_path, ["2004Q4", "2005Q1", "2022Q4", "2023Q1", "2025Q4"])
    components = load_components(tmp_path)
    assert sorted(components["label"].unique()) == ["2005Q1", "2022Q4"]
    update = load_components(tmp_path, period="update")
    assert sorted(update["label"].unique()) == ["2023Q1", "2025Q4"]


def test_load_components_ignores_coverage_outside_window(tmp_path):
    _write_components(tmp_path, ["2022Q3", "2022Q4"])
    _write_components(tmp_path, ["2023Q1"], models=["rs_l_min"])
    components = load_components(tmp_path)
    assert sorted(components["label"].unique()) == ["2022Q3", "2022Q4"]


def test_load_components_requires_the_period(tmp_path):
    _write_components(tmp_path, ["2023Q1", "2023Q2"])
    with pytest.raises(ValueError, match="replication period"):
        load_components(tmp_path)


def test_run_writes_outputs(tmp_path):
    _write_components(tmp_path / "emb", ["2022Q4"])
    run(tmp_path / "emb", tmp_path / "out")
    for ext in ("png", "pdf", "csv"):
        assert (tmp_path / "out" / f"{OUT_NAME}.{ext}").exists()


def test_run_names_the_update_after_its_period(tmp_path):
    _write_components(tmp_path / "emb", ["2025Q4"])
    run(tmp_path / "emb", tmp_path / "out", period="update")
    for ext in ("png", "pdf", "csv"):
        assert (tmp_path / "out" / f"{OUT_NAME}_update.{ext}").exists()
