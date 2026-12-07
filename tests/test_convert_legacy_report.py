"""Exercise the isolated historical-valuation conversion and safety gates."""

import base64
import hashlib
import json
import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path

import pandas as pd
import pytest

from benchmarks.relative_valuation.convert_legacy_report import convert


@pytest.fixture
def legacy(tmp_path):
    source = tmp_path / "source"
    summary_dir = source / "_data/benchmarks/relative_valuation/summary"
    summary_dir.mkdir(parents=True)
    records = []
    for model in ("rs_binary", "rs_ranks", "rs_l_0", "rs_l_min", "rs_l"):
        for spec, k, rv in (
            ("embeddings", 4, 0.2),
            ("embeddings", 10, 0.4),
            ("plus_chars", 10, 0.5),
        ):
            records.append(
                dict(
                    window="paper",
                    model=model,
                    spec=spec,
                    n_dimensions=k,
                    rv=rv,
                    first_quarter="2005Q1",
                    last_quarter="2022Q4",
                    n_quarters=72,
                )
            )
    records.append(
        dict(
            window="paper",
            model="chars",
            spec="embeddings",
            n_dimensions=4,
            rv=0.1,
            first_quarter="2005Q1",
            last_quarter="2022Q4",
            n_quarters=72,
        )
    )
    frame = pd.DataFrame(records)
    summary = summary_dir / "results.parquet"
    frame.to_parquet(summary, index=False)
    metadata = {
        "windows": {
            "paper": [f"{y}Q{q}" for y in range(2005, 2023) for q in range(1, 5)]
        },
        "left_out": {
            "paper": [
                {"model": "word2vec", "n_dimensions": k, "n_quarters_scored": 0}
                for k in (4, 10)
            ]
        },
        "outputs": {
            "results": {"sha256": hashlib.sha256(summary.read_bytes()).hexdigest()}
        },
        "code": {"dirty": True},
    }
    (summary_dir / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    for name, rows in (
        ("figure05_relative_valuation", frame[frame.spec.eq("embeddings")]),
        (
            "figure06_relative_valuation_emb_plus_chars",
            frame[frame.n_dimensions.eq(10)],
        ),
    ):
        folder = source / "_output/figures" / name
        folder.mkdir(parents=True)
        rows.to_csv(folder / f"{name}.csv", index=False)
        (folder / f"{name}.pdf").write_bytes(b"example")
        (folder / f"{name}.png").write_bytes(f"PNG fixture for {name}".encode())
    return source


def test_conversion_validates_and_records_provenance(legacy, tmp_path):
    destination = tmp_path / "out"
    convert(legacy, destination)
    assert "{72}" in (destination / "relative_valuation_macros.tex").read_text()
    receipt = json.loads((destination / "conversion_receipt.json").read_text())
    assert receipt["original_code"]["dirty"] is True
    assert set(pd.read_parquet(destination / "results.parquet")["window"]) == {
        "replication"
    }
    assert (
        "paper"
        in (
            legacy / "_data/benchmarks/relative_valuation/summary/metadata.json"
        ).read_text()
    )
    original = pd.read_csv(
        legacy
        / "_output/figures/figure05_relative_valuation/figure05_relative_valuation.csv",
        dtype=str,
    )
    converted = pd.read_csv(destination / "figure05_relative_valuation.csv", dtype=str)
    original["window"] = "replication"
    pd.testing.assert_frame_equal(original, converted)


def test_conversion_rejects_changed_summary_and_existing_output(legacy, tmp_path):
    destination = tmp_path / "out"
    destination.mkdir()
    with pytest.raises(ValueError, match="new directory"):
        convert(legacy, destination)
    (
        legacy / "_data/benchmarks/relative_valuation/summary/results.parquet"
    ).write_bytes(b"tampered")
    with pytest.raises(ValueError, match="summary hash"):
        convert(legacy, tmp_path / "fresh")
    assert not (tmp_path / "fresh").exists()


def test_conversion_rejects_mismatched_figure(legacy, tmp_path):
    path = (
        legacy
        / "_output/figures/figure05_relative_valuation/figure05_relative_valuation.csv"
    )
    figure = pd.read_csv(path)
    figure.loc[figure.model.eq("chars"), "rv"] = 0.9
    figure.to_csv(path, index=False)
    destination = tmp_path / "out"
    with pytest.raises(ValueError, match="Figure score disagrees"):
        convert(legacy, destination)
    assert not destination.exists()


def test_doit_historical_mode_and_collision_protection(legacy, tmp_path):
    """Install both ChartBook pages and detect conflicting outputs on a rerun."""
    root = Path(__file__).resolve().parents[1]
    names = (
        "figure05_relative_valuation",
        "figure06_relative_valuation_emb_plus_chars",
    )
    output = tmp_path / "_output"
    env = os.environ.copy()
    env.update(
        {
            "P16_LEGACY_FIGURES_DIR": str(legacy),
            "OUTPUT_DIR": str(output),
            "DATA_DIR": str(tmp_path / "data"),
            "MPLCONFIGDIR": str(tmp_path / "mpl"),
            "PYTHONPATH": os.pathsep.join(
                (str(root / "src"), env.get("PYTHONPATH", ""))
            ),
        }
    )
    args = [
        sys.executable,
        "-m",
        "doit",
        "--db-file",
        str(tmp_path / "doit.sqlite"),
        *(f"figures:{name}" for name in names),
        "relative_valuation_macros",
    ]
    subprocess.run(args, cwd=root, env=env, check=True, capture_output=True, text=True)
    assert (
        output / "figures/figure05_relative_valuation/relative_valuation_macros.tex"
    ).is_file()
    charts = tomllib.loads((root / "chartbook.toml").read_text(encoding="utf-8"))[
        "charts"
    ]
    for name in names:
        page = tmp_path / charts[name]["path"]
        (payload,) = re.findall(
            r'src="data:image/png;base64,([^"]+)"', page.read_text(encoding="utf-8")
        )
        original_png = legacy / "_output" / "figures" / name / f"{name}.png"
        assert base64.b64decode(payload, validate=True) == original_png.read_bytes()

    for installed in (
        output / "figures" / names[0] / f"{names[0]}.pdf",
        tmp_path / charts[names[1]]["path"],
    ):
        original = installed.read_bytes()
        installed.write_bytes(b"replaced after install")
        result = subprocess.run(args, cwd=root, env=env, capture_output=True, text=True)
        assert result.returncode != 0
        assert "Refusing to replace a different output" in result.stderr + result.stdout
        assert installed.read_bytes() == b"replaced after install"
        installed.write_bytes(original)
    collision_output = tmp_path / "other_output"
    figure = (
        collision_output
        / "figures/figure05_relative_valuation/figure05_relative_valuation.pdf"
    )
    figure.parent.mkdir(parents=True)
    figure.write_bytes(b"other result")
    env["OUTPUT_DIR"] = str(collision_output)
    args[args.index(str(tmp_path / "doit.sqlite"))] = str(tmp_path / "fresh.sqlite")
    result = subprocess.run(args, cwd=root, env=env, capture_output=True, text=True)
    assert result.returncode != 0
    assert "Refusing to replace a different output" in result.stderr + result.stdout
    assert figure.read_bytes() == b"other result"
