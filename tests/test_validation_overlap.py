"""Validation of the S12TYPE5 snapshots and the overlap audit on the real data."""

import pandas as pd
import pytest

from data_comparison.overlap_audit import OUT_DIR, QUARTERS
from holdings_pipeline.pull_s12type5 import raw_file, snapshot_quarters
from settings import PAPER_CROSS_SECTION_QUARTER

# Counts the exploratory audit recorded from tr_mutualfunds.s12type5 for the
# 2022-12-31 snapshot (unique FUNDNO and unique MGRCOCD), before we pulled
# tfn.s12type5. Matching them shows that the two libraries agree.
EXPLORATORY_COUNTS = {"funds": 17_906, "managers": 966}

SNAPSHOTS = [raw_file(q) for q in snapshot_quarters()]
AUDIT = OUT_DIR / "overlap_audit.parquet"

needs_snapshots = pytest.mark.skipif(
    not all(path.exists() for path in SNAPSHOTS),
    reason="requires the S12TYPE5 snapshots pulled from WRDS",
)
needs_audit = pytest.mark.skipif(
    not AUDIT.exists(), reason="requires the overlap audit built from WRDS data"
)


@needs_snapshots
def test_snapshot_reconciles_with_the_exploratory_pull():
    snapshot = pd.read_parquet(raw_file(PAPER_CROSS_SECTION_QUARTER))
    assert snapshot["fundno"].nunique() == EXPLORATORY_COUNTS["funds"]
    assert snapshot["mgrcocd"].nunique() == EXPLORATORY_COUNTS["managers"]


@needs_snapshots
def test_each_fund_has_one_manager_per_snapshot():
    for path in SNAPSHOTS:
        snapshot = pd.read_parquet(path, columns=["fdate", "fundno"])
        assert not snapshot.duplicated(["fdate", "fundno"]).any(), path.name


@needs_audit
def test_audit_shares_lie_between_0_and_1():
    # Every numerator is a subset of its denominator, so a share above one
    # means a join counted holdings twice.
    shares = pd.read_parquet(AUDIT)["share"].dropna()
    assert shares.between(0, 1).all()


@needs_audit
def test_audit_covers_every_quarter():
    # Without this, an audit file left by an earlier one-quarter run would pass.
    assert set(pd.read_parquet(AUDIT)["quarter"]) == set(QUARTERS)
