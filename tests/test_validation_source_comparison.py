"""Validation of the S12/S34 comparison on the real data.

The tests skip when the outputs are missing, e.g. in CI.
"""

import pandas as pd
import pytest

from benchmarks.relative_valuation.run_relative_valuation import (
    BASE_K,
    DIMENSIONS,
    LARGE_K,
    RS_VARIANTS,
    output_path,
)
from data_comparison.source_comparison import OUT_DIR, QUARTERS

RESULTS = OUT_DIR / "source_comparison.parquet"
TEAM = [output_path("results", q) for q in QUARTERS]
# Fixed before looking at the results: restricting S12 to the firms it shares
# with S34, and drawing a new split, may move its RV, but by no more than this.
TEAM_TOLERANCE = 0.10

pytestmark = pytest.mark.skipif(
    not RESULTS.exists() or not all(p.exists() for p in TEAM),
    reason="requires the S12/S34 comparison and the team's relative valuation",
)


def test_s12_scores_reconcile_with_the_team_benchmark():
    ours = pd.read_parquet(RESULTS)
    for quarter, path in zip(QUARTERS, TEAM):
        team = pd.read_parquet(path)
        team = team[team["spec"].eq("embeddings")].set_index(["model", "n_dimensions"])
        rows = ours[ours["quarter"].eq(quarter) & ours["model"].isin(RS_VARIANTS)]
        for r in rows[rows["n_dimensions"].isin([BASE_K, LARGE_K])].itertuples():
            gap = abs(r.s12_rv - team.loc[(r.model, r.n_dimensions), "rv"])
            assert gap <= TEAM_TOLERANCE, (quarter, r.model, r.n_dimensions, gap)


def test_difference_standard_errors_are_finite_and_positive():
    ours = pd.read_parquet(RESULTS)
    se = ours.loc[ours["model"].isin(RS_VARIANTS), "difference_se"]
    assert se.notna().all() and (se > 0).all()


def test_every_quarter_model_and_k_was_compared():
    # Without this, a file left by an earlier one-quarter run would pass the
    # reconciliation test above for the quarters it does not have.
    ours = pd.read_parquet(RESULTS)
    rs = ours[ours["model"].isin(RS_VARIANTS)]
    found = set(zip(rs["quarter"], rs["model"], rs["n_dimensions"]))
    expected = {(q, m, k) for q in QUARTERS for m in RS_VARIANTS for k in DIMENSIONS}
    assert found == expected
