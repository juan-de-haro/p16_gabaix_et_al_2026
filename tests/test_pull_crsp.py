"""Test CRSP year ranges, name tables and cache integrity without connecting to WRDS."""

import json
from datetime import date

from holdings_pipeline import pull_crsp
from holdings_pipeline.pull_s12 import file_hash
from settings import config


def test_monthly_years_reach_the_last_crsp_year():
    # S12 reports of 2025Q4 are filed in 2026, so their split factors need 2026.
    assert list(pull_crsp.monthly_years(2024, 2025, date(2026, 10, 30))) == [
        2024,
        2025,
        2026,
    ]
    # CRSP ending before the sample does not shorten the sample years.
    assert list(pull_crsp.monthly_years(2024, 2025, date(2024, 12, 31))) == [
        2024,
        2025,
    ]


def test_name_table_by_report_year():
    assert pull_crsp.mapping_for_year(2024) == "msenames"
    assert pull_crsp.mapping_for_year(2025) == "stocknames_v2"
    assert pull_crsp.sample_mappings(2024, 2025) == {"msenames", "stocknames_v2"}


def test_files_present_checks_manifest_and_hashes(tmp_path, monkeypatch):
    monkeypatch.setattr(pull_crsp, "RAW_CRSP", tmp_path)
    monkeypatch.setattr(pull_crsp, "MANIFEST", tmp_path / "cache.json")
    years = range(config("START_DATE").year, config("END_DATE").year + 1)
    mappings = pull_crsp.sample_mappings(years[0], years[-1])
    files = [pull_crsp.monthly_path(y) for y in years] + [
        pull_crsp.names_path(m) for m in mappings
    ]
    assert not pull_crsp.files_present()
    for path in files:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(path.name.encode())
        meta = {"bytes": path.stat().st_size, "sha256": file_hash(path)}
        path.with_suffix(".json").write_text(json.dumps(meta))
    pull_crsp.MANIFEST.write_text(
        json.dumps(
            {
                "names": sorted(mappings),
                "months": {f"{y}.parquet": 0 for y in years},
            }
        )
    )
    assert pull_crsp.files_present()
    files[0].write_bytes(b"corrupt")
    assert not pull_crsp.files_present()
