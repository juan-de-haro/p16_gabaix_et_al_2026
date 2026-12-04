import hashlib
import json

import pandas as pd
import pytest

from benchmarks.relative_valuation.run_relative_valuation import MODELS, load_inputs


def test_stale_model_inputs_are_rejected(tmp_path):
    holdings = tmp_path / "preprocessed/holdings/2022Q4.parquet"
    firms = tmp_path / "preprocessed/firm_quarterly/2022Q4.parquet"
    for p in (holdings, firms):
        p.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(
            {"quarter": [pd.Timestamp("2022-12-31")], "permco": [1]}
        ).to_parquet(p)
    digest = hashlib.sha256(holdings.read_bytes()).hexdigest()
    for model in (*MODELS, "placebo"):
        asset = tmp_path / "embeddings" / model / "asset/2022Q4.parquet"
        metadata = tmp_path / "embeddings" / model / "metadata/2022Q4.json"
        asset.parent.mkdir(parents=True)
        metadata.parent.mkdir(parents=True)
        pd.DataFrame({"permco": [1]}).to_parquet(asset)
        metadata.write_text(
            json.dumps(
                {
                    "input": {"file_sha256": digest},
                    "outputs": {
                        "asset": {
                            "sha256": hashlib.sha256(asset.read_bytes()).hexdigest()
                        }
                    },
                }
            )
        )
    load_inputs(tmp_path, "2022Q4")
    changed = pd.read_parquet(holdings)
    changed["extra"] = 42
    changed.to_parquet(holdings)
    with pytest.raises(ValueError, match="stale holdings input"):
        load_inputs(tmp_path, "2022Q4")
