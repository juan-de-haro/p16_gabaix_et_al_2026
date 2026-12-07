"""Check both local preparation paths and output safety with synthetic holdings."""

import numpy as np
import pandas as pd
import pytest

from holdings_pipeline import clean_jkp, prepare_frozen_valuation_inputs, pull_jkp

Q1 = pd.Timestamp("2023-03-31")
PREP = prepare_frozen_valuation_inputs


@pytest.fixture
def data(tmp_path):
    s12 = tmp_path / "clean" / "s12" / "2023Q1"
    jkp = tmp_path / "clean" / "jkp"
    s12.mkdir(parents=True)
    jkp.mkdir(parents=True)
    # Every one of the 20 funds holds the first 20 firms. Firm 21 is a microcap.
    # Firm 22 is held by 19 funds and fails the iterative degree filter.
    holdings = pd.DataFrame(
        [
            (Q1, i, p, float(i + p))
            for i in range(1, 21)
            for p in range(1, 23)
            if (i, p) != (20, 22)
        ],
        columns=["quarter", "investor_id", "permco", "dollar_holding"],
    )
    holdings.to_parquet(s12 / PREP.S12_FILES["holdings"], index=False)
    holdings[["quarter", "investor_id"]].drop_duplicates().to_parquet(
        s12 / PREP.S12_FILES["investors"], index=False
    )
    holdings[["quarter", "permco"]].drop_duplicates().to_parquet(
        s12 / PREP.S12_FILES["firm_names"], index=False
    )

    chars = pull_jkp.load_chars153(PREP.MANUAL_DIR)
    raw = pd.DataFrame(
        {c: np.linspace(0.1, 1.1, 22) for c in set(chars + pull_jkp.CHAR_COLS)}
    )
    raw = raw.assign(
        eom=Q1,
        permno=np.arange(101, 123),
        permco=np.arange(1, 23),
        gvkey=np.arange(1001, 1023),
        size_grp=["large"] * 20 + ["micro", "large"],
        me=np.arange(1, 23) * 4.0,
        book_equity=np.arange(1, 23) * 2.0,
    )
    # A previous snapshot must not influence this cross section.
    raw = pd.concat(
        [raw, raw.assign(eom=pd.Timestamp("2022-12-31"), me=10000.0)],
        ignore_index=True,
    )
    projection = tmp_path / "projection.parquet"
    raw.to_parquet(projection, index=False)
    small, _ = clean_jkp.build_firm_quarterly(raw)
    full = clean_jkp.build_jkp_full(raw, small, chars)
    small.to_parquet(jkp / "firm_quarterly_jkp.parquet", index=False)
    full.to_parquet(jkp / "firm_quarterly_jkp_full.parquet", index=False)
    return tmp_path, projection


def test_projection_and_standard_clean_routes_match(data):
    root, projection = data
    clean = PREP.prepare_quarter(root, "2023Q1")
    projected = PREP.prepare_quarter(root, "2023Q1", jkp_projection=projection)
    pd.testing.assert_frame_equal(clean, projected)
    assert list(clean.permco) == list(range(1, 21))
    assert clean.quarter.eq(Q1).all()
    np.testing.assert_allclose(clean.me, 4 * clean.permco)


def test_incomplete_projection_publishes_no_partial_quarters(data):
    root, projection = data
    target = root / "new_outputs"
    with pytest.raises(ValueError, match="no observations for 2023Q2"):
        PREP.prepare_inputs(root, target, jkp_projection=projection)
    assert not target.exists()


def test_output_guard_preserves_existing_files(tmp_path):
    dest = tmp_path / "prior"
    dest.mkdir()
    saved = dest / "2023Q1.parquet"
    saved.write_bytes(b"existing")
    with pytest.raises(FileExistsError):
        PREP.prepare_inputs(tmp_path, dest)
    assert saved.read_bytes() == b"existing"
