"""Tests for preprocess_s34.py on small hand-made data.

Three managers hold four firms; firm 4 is a micro cap, so the firm screen drops
it. A minimum degree of 2 stands in for the paper's 20.
"""

import numpy as np
import pandas as pd
import pytest

from embeddings.make_rs_embeddings import check_holdings
from holdings_pipeline import preprocess_s34 as p
from holdings_pipeline.preprocess import (
    FIRM_CHARS,
    LOG_COLUMNS,
    TABLES,
    check_alignment,
)

Q, END = "2022Q4", pd.Timestamp("2022-12-31")


def _firms():
    rows = []
    for permco in (1, 2, 3, 4):
        row = {"quarter": END, "permco": permco, "size_grp": "large"}
        row.update({c: 1.0 for c in FIRM_CHARS})
        rows.append(row)
    rows[-1]["size_grp"] = "micro"
    return pd.DataFrame(rows)


@pytest.fixture
def out(tmp_path):
    """Write hand-made clean S34 and JKP inputs, run the module, return its folder."""
    holdings = pd.DataFrame(
        [
            {"quarter": END, "investor_id": f"s34_{m}", "permco": f, "shares": 1.0,
             "dollar_holding": float(10 * m + f)}
            for m in (1, 2, 3)
            for f in (1, 2, 3, 4)
        ]
    )  # fmt: skip
    investors = pd.DataFrame(
        {
            "quarter": END,
            "investor_id": ["s34_1", "s34_2", "s34_3"],
            "source": "s34",
            "source_id": [1, 2, 3],
            "name": ["A", "B", "C"],
            "investor_type": "13f",
            "n_holdings": 4,
            "aum": 0.0,
        }
    )
    firms = _firms()
    inputs = {
        "holdings": holdings,
        "investors": investors,
        "firms": firms,
        "firms_full": firms,
    }
    for name, path in p.input_files(Q, tmp_path).items():
        path.parent.mkdir(parents=True, exist_ok=True)
        inputs[name].to_parquet(path, index=False)
    p.run(Q, data_dir=tmp_path, out_dir=tmp_path / "pre", min_degree=2)
    return tmp_path / "pre"


def _read(out, table):
    return pd.read_parquet(out / table / f"{Q}.parquet")


def test_writes_the_six_tables_in_the_s12_layout(out):
    for table in TABLES:
        assert (out / table / f"{Q}.parquet").exists(), table


def test_applies_the_same_filter_steps_as_s12(out):
    log = _read(out, "filter_log")
    assert list(log.columns) == LOG_COLUMNS
    steps = "1a 1b 1c 1d 2a 2b 2c 2d".split()
    assert log["step"].str[:2].tolist() == steps
    holdings = _read(out, "holdings")
    assert set(holdings["permco"]) == {1, 2, 3}  # the micro cap is gone
    assert np.allclose(holdings.groupby("investor_id")["portfolio_weight"].sum(), 1)


def test_holdings_work_with_the_rs_embeddings(out):
    holdings = _read(out, "holdings")
    assert np.allclose(holdings["log_h"], np.log(holdings["dollar_holding"]))
    check_holdings(holdings, min_degree=2)


def test_firm_names_list_the_firms_without_names(out):
    names = _read(out, "firm_names")
    assert set(names["permco"]) == set(_read(out, "holdings")["permco"])
    assert names["name"].isna().all()


def _saved(quarter):
    return {table: p.OUT_DIR / table / f"{quarter}.parquet" for table in TABLES}


@pytest.mark.parametrize("quarter", p.QUARTERS)
def test_saved_tables_meet_the_layer_3_guarantees(quarter):
    saved = _saved(quarter)
    if not all(path.exists() for path in saved.values()):
        pytest.skip("requires the S34 preprocessed tables built from WRDS data")
    tables = {table: pd.read_parquet(path) for table, path in saved.items()}
    check_alignment(tables)
    check_holdings(tables["holdings"])  # the paper's 20x20 minimum degree


def test_the_compared_quarters_are_the_sample_quarters_in_the_paper_window():
    from holdings_pipeline.pull_s34 import sample_quarters

    assert p.QUARTERS, "no sample quarter is inside the paper's window"
    assert set(p.QUARTERS) <= set(sample_quarters())
    assert all(p.in_paper_window(q) for q in p.QUARTERS)
    outside = [q for q in sample_quarters() if q not in p.QUARTERS]
    assert not any(p.in_paper_window(q) for q in outside)
