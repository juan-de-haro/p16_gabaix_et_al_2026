"""Tests for overlap_audit.py on small hand-made data.

Five mapped funds: 11 and 12 file through manager 1, 13 through manager 2, 16
through manager 3, and 14 through manager 9, which is not in S34. Fund 15 holds
stocks but is not mapped, and fund 16 is mapped but holds nothing in S12.
"""

import re

import numpy as np
import pandas as pd
import pytest

from data_comparison import overlap_audit as oa

END = pd.Timestamp("2022-12-31")


def _holdings(rows):
    return pd.DataFrame(rows, columns=["investor_id", "permco", "dollar_holding"])


def _inputs():
    mapping = pd.DataFrame(
        {
            "fdate": END,
            "fundno": [11, 12, 13, 14, 16],
            "mgrcocd": [1, 1, 2, 9, 3],
            "fundname": list("abcde"),
            "mgrco": list("vvwxy"),
        }
    )
    s12 = _holdings(
        [
            ("s12_11", 100, 30.0),
            ("s12_11", 200, 10.0),
            ("s12_12", 100, 20.0),
            ("s12_13", 300, 80.0),
            ("s12_15", 100, 40.0),
        ]
    )
    s34 = _holdings(
        [
            ("s34_1", 100, 200.0),
            ("s34_1", 400, 100.0),
            ("s34_2", 300, 50.0),
            ("s34_3", 100, 150.0),
        ]
    )
    return {"s12": s12, "s34": s34, "mapping": mapping}


# Worked out by hand. Manager-firm groups from the linked funds: (1, 100) = 30 +
# 20, (1, 200) = 10 and (2, 300) = 80; the first and last are also in S34, with
# 200 and 50, so the smaller values sum to 50 + 50 = 100.
EXPECTED = [
    ("snapshot_funds", 5, None),
    ("snapshot_managers", 4, None),
    ("snapshot_managers_in_s34", 3, 4),
    ("snapshot_funds_manager_in_s34", 4, 5),
    ("s12_funds_in_snapshot", 3, 4),
    ("s12_funds_linked", 3, 4),
    ("s12_value_linked", 140, 180),
    ("s34_managers_linked", 3, 3),
    ("s34_value_linked", 500, 500),
    ("s34_managers_linked_to_s12", 2, 3),
    ("s34_value_linked_to_s12", 350, 500),
    ("groups_from_s12", 3, None),
    ("groups_common", 2, 3),
    ("common_s12_value", 130, 180),
    ("common_s34_value", 250, 500),
    ("smaller_value_of_s12", 100, 180),
    ("smaller_value_of_s34", 100, 500),
    ("groups_s12_above_s34", 1, 2),
    ("firms_both_of_s12", 2, 3),
    ("firms_both_of_s34", 2, 3),
]


@pytest.mark.parametrize("key, numerator, denominator", EXPECTED)
def test_statistic_matches_hand_count(key, numerator, denominator):
    row = oa.overlap_statistics(**_inputs()).set_index("key").loc[key]
    assert row.numerator == pytest.approx(numerator)
    if denominator is None:
        assert np.isnan(row.denominator) and np.isnan(row.share)
    else:
        assert row.denominator == pytest.approx(denominator)
        assert row.share == pytest.approx(numerator / denominator)


def test_value_ratio_quantiles():
    # Common groups have S12/S34 ratios 50/200 = 0.25 and 80/50 = 1.6.
    stats = oa.overlap_statistics(**_inputs()).set_index("key")["numerator"]
    assert stats["ratio_median"] == pytest.approx(0.925)
    assert stats["ratio_p25"] == pytest.approx(0.5875)
    assert stats["ratio_p75"] == pytest.approx(1.2625)


def _wrong_date(d):
    d["mapping"]["fdate"] = pd.Timestamp("2022-09-30")


def _missing_manager(d):
    d["mapping"].loc[0, "mgrcocd"] = np.nan


def _two_managers(d):
    d["mapping"] = pd.concat([d["mapping"], d["mapping"].head(1).assign(mgrcocd=2)])


def _duplicate_position(d):
    d["s12"] = pd.concat([d["s12"], d["s12"].head(1)])


def _zero_value(d):
    d["s34"].loc[0, "dollar_holding"] = 0.0


@pytest.mark.parametrize(
    "corrupt, message",
    [
        (_wrong_date, "snapshot only"),
        (_missing_manager, "missing fund or manager"),
        (_two_managers, "more than one manager"),
        (_duplicate_position, "S12 has duplicate"),
        (_zero_value, "S34 holdings must be finite and positive"),
    ],
)
def test_check_inputs_rejects_bad_input(corrupt, message):
    data = _inputs()
    oa.check_inputs(**data, quarter="2022Q4")
    corrupt(data)
    with pytest.raises(ValueError, match=message):
        oa.check_inputs(**data, quarter="2022Q4")


def test_main_writes_the_three_outputs(tmp_path):
    data = _inputs()
    files = oa.input_files("2022Q4", tmp_path)
    for name, path in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        data[name].to_parquet(path, index=False)
    out = tmp_path / "out"
    oa.main(["2022Q4"], data_dir=tmp_path, out_dir=out)

    stats = pd.read_parquet(out / "overlap_audit.parquet")
    assert len(stats) == len(EXPECTED) + 3  # plus the three ratio quantiles
    assert (stats["quarter"] == "2022Q4").all()

    markdown = (out / "overlap_audit.md").read_text(encoding="utf-8")
    assert "| **Mapping snapshot** | | | |" in markdown
    assert "| Funds in the S12TYPE5 snapshot | 5 |  |  |" in markdown

    latex = (out / "overlap_audit.tex").read_text(encoding="utf-8")
    assert r"\textit{Manager-firm groups}" in latex
    assert "Smaller of S12 and S34 value in common groups (of S12 value)" in latex
    assert "Funds in the S12TYPE5 snapshot" not in latex  # the key statistics only
    # Every dollar and percent sign is escaped.
    assert not re.search(r"(?<!\\)[$%]", latex)


def test_partial_shares_are_not_rounded_to_0_or_100_percent():
    assert oa._share(4994 / 4995) == ">99.9%"
    assert oa._share(1.0) == "100.0%"
    assert oa._share(0.0004) == "<0.1%"
    assert oa._share(0.394) == "39.4%"
