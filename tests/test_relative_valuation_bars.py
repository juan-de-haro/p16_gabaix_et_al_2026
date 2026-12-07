"""Tests for src/plots/relative_valuation_bars.py: the bars of Figures 5-7 when
a result is missing, on synthetic data.

uv run pytest tests/test_relative_valuation_bars.py
"""

import json
import warnings

import numpy as np
import pandas as pd
import pytest

from plots import relative_valuation_bars as rvb

BARS = (
    rvb.Bar("chars", "single", "embeddings", None),
    rvb.Bar("rs_binary", "base", "embeddings", 4),
    rvb.Bar("rs_binary", "large", "embeddings", 10),
    rvb.Bar("rs_l", "base", "embeddings", 4),
    rvb.Bar("rs_l", "large", "embeddings", 10),
    rvb.Bar("word2vec", "base", "embeddings", 4),
    rvb.Bar("word2vec", "large", "embeddings", 10),
)
LABELS = {"chars": "Chars", "rs_binary": "RS-Binary", "rs_l": "RS-L", "word2vec": "W2V"}
PARTS = {"base": "K = 4", "large": "K = 10"}


def results(rows=None):
    rows = rows or [
        ("chars", 4),
        ("rs_binary", 4),
        ("rs_binary", 10),
        ("rs_l", 4),
        ("rs_l", 10),
        ("word2vec", 4),
        ("word2vec", 10),
    ]
    return pd.DataFrame(
        [(m, "embeddings", k, 0.1 + i / 100) for i, (m, k) in enumerate(rows)],
        columns=["model", "spec", "n_dimensions", "rv"],
    )


def not_saved(*keys):
    return {(m, "embeddings", k): "not saved" for m, k in keys}


def table(found):
    return pd.DataFrame(
        [{"model": b.model, "bar": b.bar, "rv": row["rv"]} for b, row in found]
    )


def test_complete_pair_draws_every_bar_without_a_warning():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        found = rvb.select(results(), BARS, {}, LABELS, PARTS, "Figure 5")
    assert [b for b, _ in found] == list(BARS)
    assert rvb.omitted_labels(table(found), BARS, LABELS, PARTS) == []


def test_one_missing_dimension_leaves_out_that_bar_only():
    # Issue #57: RS-L saved at K = 4 only.
    partial = results().query("not (model == 'rs_l' and n_dimensions == 10)")
    with pytest.warns(UserWarning, match=r"RS-L \(K = 10\): not saved"):
        found = rvb.select(
            partial, BARS, not_saved(("rs_l", 10)), LABELS, PARTS, "Figure 7"
        )
    drawn = [(b.model, b.bar) for b, _ in found]
    assert ("rs_l", "base") in drawn and ("rs_l", "large") not in drawn
    assert len(drawn) == len(BARS) - 1
    assert rvb.omitted_labels(table(found), BARS, LABELS, PARTS) == ["RS-L (K = 10)"]


def test_a_model_with_no_result_is_named_alone():
    gone = results().query("model != 'word2vec'")
    left_out = not_saved(("word2vec", 4), ("word2vec", 10))
    with pytest.warns(UserWarning, match="W2V: not saved"):
        found = rvb.select(gone, BARS, left_out, LABELS, PARTS, "Figure 5")
    assert rvb.omitted_labels(table(found), BARS, LABELS, PARTS) == ["W2V"]


def test_missing_result_not_reported_by_the_benchmark_raises():
    partial = results().query("not (model == 'rs_binary' and n_dimensions == 10)")
    with pytest.raises(ValueError, match="does not report it as left out"):
        # Only RS-L is reported: the missing RS-Binary bar is bad data.
        rvb.select(partial, BARS, not_saved(("rs_l", 10)), LABELS, PARTS, "Figure 5")


def test_duplicate_result_raises_even_if_reported():
    doubled = pd.concat([results(), results().query("model == 'rs_l'")])
    with pytest.raises(ValueError, match="2 results for rs_l embeddings K=4"):
        rvb.select(doubled, BARS, not_saved(("rs_l", 4)), LABELS, PARTS, "Figure 5")


def test_non_finite_rv_raises():
    bad = results()
    bad.loc[bad.model.eq("rs_l") & bad.n_dimensions.eq(4), "rv"] = np.nan
    with pytest.raises(ValueError, match="not finite"):
        rvb.select(bad, BARS, {}, LABELS, PARTS, "Figure 5")


def test_bars_of_other_samples_raise():
    rows = pd.DataFrame({"model": ["a", "b"], "n_quarters": [72, 71]})
    with pytest.raises(ValueError, match="do not share their sample"):
        rvb.check_common(rows, ("n_quarters",), "Figure 5")
    rvb.check_common(rows.assign(n_quarters=72), ("n_quarters",), "Figure 5")


def test_left_out_is_read_from_a_run_and_from_a_summary(tmp_path):
    entry = {"model": "rs_l", "spec": "embeddings", "n_dimensions": 10}
    run = tmp_path / "run.json"
    run.write_text(json.dumps({"models": {"left_out": [entry | {"reason": "x"}]}}))
    assert rvb.load_left_out(run) == {("rs_l", "embeddings", 10): "x"}
    summary = tmp_path / "summary.json"
    summary.write_text(
        json.dumps(
            {"left_out": {"replication": [entry | {"reason": "y"}], "update": []}}
        )
    )
    assert rvb.load_left_out(summary, "replication") == {
        ("rs_l", "embeddings", 10): "y"
    }
    assert rvb.load_left_out(summary, "update") == {}


def test_metadata_of_an_older_benchmark_says_to_rerun(tmp_path):
    old = tmp_path / "old.json"
    old.write_text(json.dumps({"models": {"scored": [], "not_saved": []}}))
    with pytest.raises(ValueError, match="doit relative_valuation"):
        rvb.load_left_out(old)
    with pytest.raises(FileNotFoundError, match="doit relative_valuation"):
        rvb.load_left_out(tmp_path / "missing.json")
