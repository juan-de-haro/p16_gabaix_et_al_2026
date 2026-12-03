"""Reproduce the exploratory Q4 S12/S34 overlap audit from local inputs.

The mapping is a WRDS S12TYPE5 snapshot selected on FDATE=2022-12-31.
Associations and common manager-company positions are not proven duplicates.
Run from the project root; inputs and output must remain local and git-ignored.
"""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

m = pd.read_parquet("_data/raw/overlap/2022Q4/s12type5_q4.parquet")
h = pd.read_parquet(
    "_data/clean/s12/2022Q4/holdings_s12.parquet",
    columns=["investor_id", "permco", "dollar_holding"],
)
s = pd.read_parquet("_data/clean/s34/2022Q4/holdings_s34.parquet")
i = pd.read_parquet("_data/clean/s34/2022Q4/investors_s34.parquet")
inputs = [
    Path("_data/raw/overlap/2022Q4/s12type5_q4.parquet"),
    Path("_data/clean/s12/2022Q4/holdings_s12.parquet"),
    Path("_data/clean/s34/2022Q4/holdings_s34.parquet"),
    Path("_data/clean/s34/2022Q4/investors_s34.parquet"),
]
for path in inputs:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    print("input sha256:", path, digest.hexdigest())
if not m.fdate.eq(pd.Timestamp("2022-12-31")).all():
    raise ValueError("Expected Q4 mapping snapshot only")
if m[["fundno", "mgrcocd"]].isna().any().any() or m.fundno.duplicated().any():
    raise ValueError("Mapping requires non-null unique fund IDs")
for data in (h, s):
    if data.duplicated(["investor_id", "permco"]).any():
        raise ValueError("Duplicate investor-company positions")
    if not (np.isfinite(data.dollar_holding) & (data.dollar_holding > 0)).all():
        raise ValueError("Holdings must be finite and positive")
if i.investor_id.duplicated().any() or set(s.investor_id) != set(i.investor_id):
    raise ValueError("S34 manager universe is inconsistent")
m["fundno"] = m.fundno.astype("int64")
m["mgrcocd"] = m.mgrcocd.astype("int64")
m["investor_id"] = "s12_" + m.fundno.astype(str)
m["s34_id"] = "s34_" + m.mgrcocd.astype(str)
ids = set(i.investor_id)
funds = set(h.investor_id)
valid = m.s34_id.isin(ids)
in_h = m.investor_id.isin(funds)
print(
    "mapped manager matched:",
    m.loc[valid, "mgrcocd"].nunique(),
    "/",
    m.mgrcocd.nunique(),
)
print("mapped funds manager matched:", valid.sum(), "/", len(m), valid.mean())
print("S12 funds found in mapping:", len(funds & set(m.investor_id)), "/", len(funds))
print(
    "S12 mapped funds linked to available s34:",
    len(funds & set(m.loc[valid, "investor_id"])),
    "/",
    len(funds),
)
print(
    "mapping among S12 present:",
    in_h.sum(),
    "of which s34 matched:",
    (valid & in_h).sum(),
)
for label, manager in [
    ("all_mapping", set(m.loc[valid, "s34_id"])),
    ("matched_clean_s12", set(m.loc[valid & in_h, "s34_id"])),
]:
    subset = s[s.investor_id.isin(manager)]
    print(
        label,
        "mgr",
        len(manager),
        "positions",
        len(subset),
        "value_pct",
        subset.dollar_holding.sum() / s.dollar_holding.sum() * 100,
    )
linked = h.merge(
    m[["investor_id", "s34_id"]], on="investor_id", how="inner", validate="many_to_one"
)
linked = linked[linked.s34_id.isin(ids)]
g = linked.groupby(["s34_id", "permco"], as_index=False).agg(
    s12_value=("dollar_holding", "sum"), s12_funds=("investor_id", "nunique")
)
s = s.rename(columns={"investor_id": "s34_id", "dollar_holding": "s34_value"})
x = g.merge(
    s[["s34_id", "permco", "s34_value"]],
    on=["s34_id", "permco"],
    how="inner",
    validate="one_to_one",
)
print(
    "linked holdings",
    len(linked),
    "funds",
    linked.investor_id.nunique(),
    "managers",
    linked.s34_id.nunique(),
    "value",
    linked.dollar_holding.sum(),
)
print(
    "manager firm groups",
    len(g),
    "common groups",
    len(x),
    "managers",
    x.s34_id.nunique(),
    "companies",
    x.permco.nunique(),
)
print(
    "S12 linked value common pct",
    x.s12_value.sum() / g.s12_value.sum() * 100,
    "of all S12",
    x.s12_value.sum() / h.dollar_holding.sum() * 100,
)
print("S34 value common pct all", x.s34_value.sum() / s.s34_value.sum() * 100)
print(
    "sum min common",
    np.minimum(x.s12_value, x.s34_value).sum(),
    "of S12 total",
    np.minimum(x.s12_value, x.s34_value).sum() / h.dollar_holding.sum() * 100,
    "of s34 total",
    np.minimum(x.s12_value, x.s34_value).sum() / s.s34_value.sum() * 100,
)
print(
    "common groups s12 > s34",
    int((x.s12_value > x.s34_value * 1.01).sum()),
    "fraction",
    float((x.s12_value > x.s34_value * 1.01).mean()),
)
print(
    "common permco",
    len(set(h.permco) & set(s.permco)),
    "s12 permco",
    h.permco.nunique(),
    "s34 permco",
    s.permco.nunique(),
)
