"""Check the aggregate CSVs and reproduce a small synthetic cohort."""

import shutil

import pandas as pd
import pytest
from check_outputs import HERE, verify
from reproduce_cohort import DIMS, MODELS, QUARTERS, audit


def test_hashes_and_changed_csv(tmp_path):
    dest = tmp_path / "design" / "frozen_valuation_update"
    dest.mkdir(parents=True)
    for filename in ("quarterly_results.csv", "annual_means.csv"):
        shutil.copyfile(HERE.parent / filename, dest / filename)
    verify(tmp_path)
    with (dest / "quarterly_results.csv").open("ab") as changed:
        changed.write(b"changed")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify(tmp_path)


def test_cohort_on_synthetic_quarters(tmp_path):
    firm_dir = tmp_path / "firms"
    firm_dir.mkdir()
    for model in MODELS:
        directory = tmp_path / "embeddings" / model / "asset"
        directory.mkdir(parents=True)
        vectors = pd.DataFrame(
            {"quarter": pd.Timestamp("2022-12-31"), "permco": [1, 2, 3, 4]}
        )
        for name in DIMS:
            vectors[name] = [0.1, 0.2, 0.3, float("nan")]
        vectors.to_parquet(directory / "2022Q4.parquet", index=False)
    for i, quarter in enumerate(QUARTERS):
        # Synthetic 1 persists. 2 drops out in intermediate quarters.
        members = [1, 2, 4] if i in (0, len(QUARTERS) - 1) else [1, 3, 4]
        eligible = pd.DataFrame(
            {"quarter": quarter.end_time.normalize(), "permco": members}
        )
        eligible.to_parquet(firm_dir / f"{quarter}.parquet", index=False)
    result = audit(tmp_path, firm_dir)
    assert result["matched_every_quarter"] == 1
    assert result["matched_first_and_last"] == 2
    assert result["matched_in_at_least_one_quarter"] == 3
    assert result["by_quarter"]["2025Q4"] == {"eligible": 3, "matched": 2}
    assert result["private_prediction_files_checked"] == 0
