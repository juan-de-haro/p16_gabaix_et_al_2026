"""Audit snapshot coverage, vintage timing and same-security overlap.

Run from project root with locally cached WRDS data; output only aggregate statistics.
These diagnostics do not establish legal ownership or identify duplicates.
"""

import hashlib
from pathlib import Path

import pandas as pd

paths = [
    Path("_data/raw/overlap/2022Q4/s12type5_2021_2023.parquet"),
    Path("_data/clean/s12/2022Q4/investors_s12.parquet"),
    Path("_data/clean/s12/2022Q4/holdings_s12_security.parquet"),
    Path("_data/clean/s34/2022Q4/investors_s34.parquet"),
    Path("_data/clean/s34/2022Q4/holdings_s34_security.parquet"),
]
for path in paths:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    print("input sha256:", path, digest.hexdigest())
m = pd.read_parquet("_data/raw/overlap/2022Q4/s12type5_2021_2023.parquet")
i = pd.read_parquet("_data/clean/s12/2022Q4/investors_s12.parquet")
s34 = pd.read_parquet("_data/clean/s34/2022Q4/investors_s34.parquet")
if m[["fdate", "fundno", "mgrcocd"]].isna().any().any():
    raise ValueError("Snapshot includes null mapping keys")
if m.duplicated(["fdate", "fundno"]).any():
    raise ValueError("Snapshot includes ambiguous fund-date mappings")
if i.source_id.duplicated().any() or s34.source_id.duplicated().any():
    raise ValueError("Investor keys are not unique")
m["fundno"] = m.fundno.astype("int64")
m["mgrcocd"] = m.mgrcocd.astype("int64")
i["fundno"] = i.source_id.astype("int64")
q = pd.Timestamp("2022-12-31")
snap = m[m.fdate.eq(q)].set_index("fundno")
i["map_q4"] = i.fundno.isin(snap.index)
i["mgr_q4"] = i.fundno.map(snap.mgrcocd)
i["manager_in_s34"] = i.mgr_q4.isin(s34.source_id)
print("rdate total", i.rdate.value_counts().sort_index().to_dict())
print("fdate total", i.fdate.value_counts().sort_index().to_dict())
print("summary mapped by fdate")
print(
    i.groupby("fdate")
    .agg(funds=("fundno", "size"), mapped=("map_q4", "sum"), aum=("aum", "sum"))
    .to_string()
)
print("summary mapped by rdate")
print(
    i.groupby("rdate")
    .agg(funds=("fundno", "size"), mapped=("map_q4", "sum"), aum=("aum", "sum"))
    .to_string()
)
print(
    "aum coverage mapped/unmapped",
    i.groupby("map_q4")
    .agg(funds=("fundno", "size"), aum=("aum", "sum"), n_holdings=("n_holdings", "sum"))
    .to_string(),
)
print(
    "ioc",
    i.groupby(["ioc", "map_q4"], dropna=False).size().unstack(fill_value=0).to_string(),
)
for date in [
    "2021-12-31",
    "2022-03-31",
    "2022-06-30",
    "2022-09-30",
    "2022-12-31",
    "2023-03-31",
    "2023-06-30",
    "2023-09-30",
    "2023-12-31",
]:
    a = m[m.fdate.eq(pd.Timestamp(date))]
    print(
        "snap",
        date,
        "funds_in_clean",
        i.fundno.isin(a.fundno).sum(),
        "of previous unmatched",
        i.loc[~i.map_q4, "fundno"].isin(a.fundno).sum(),
    )
i["ever"] = i.fundno.isin(m.fundno)
print(
    "ever 2021-23",
    i.ever.sum(),
    "additional",
    ((~i.map_q4) & i.ever).sum(),
    "never",
    (~i.ever).sum(),
)
exact = i.merge(
    m[["fdate", "fundno", "mgrcocd"]],
    on=["fdate", "fundno"],
    how="left",
    validate="many_to_one",
)
print(
    "exact vintage maps",
    exact.mgrcocd.notna().sum(),
    "new over q4",
    ((~exact.map_q4) & exact.mgrcocd.notna()).sum(),
)
print(
    "both q4 and exact",
    ((exact.mgr_q4.notna()) & exact.mgrcocd.notna()).sum(),
    "different",
    (
        (exact.mgr_q4.notna()) & exact.mgrcocd.notna() & (exact.mgr_q4 != exact.mgrcocd)
    ).sum(),
)
for a, b in [
    ("2022-09-30", "2022-12-31"),
    ("2022-12-31", "2023-03-31"),
    ("2022-12-31", "2023-06-30"),
    ("2022-12-31", "2023-09-30"),
]:
    x = m[m.fdate.eq(pd.Timestamp(a))][["fundno", "mgrcocd"]].merge(
        m[m.fdate.eq(pd.Timestamp(b))][["fundno", "mgrcocd"]],
        on="fundno",
        suffixes=("_a", "_b"),
        validate="one_to_one",
    )
    x = x[x.fundno.isin(i.fundno)]
    print("common change", a, b, len(x), (x.mgrcocd_a != x.mgrcocd_b).sum())
sec = pd.read_parquet(
    "_data/clean/s12/2022Q4/holdings_s12_security.parquet",
    columns=["fundno", "permno", "rdate", "fdate", "shares_adjusted", "dollar_holding"],
)
sec = sec[sec.rdate.eq(q) & sec.fdate.eq(q)].merge(
    snap[["mgrcocd"]],
    left_on="fundno",
    right_index=True,
    how="inner",
    validate="many_to_one",
)
sec = sec[sec.mgrcocd.isin(s34.source_id)]
g = sec.groupby(["mgrcocd", "permno"], as_index=False).agg(
    s12_shares=("shares_adjusted", "sum"),
    s12_value=("dollar_holding", "sum"),
    n_funds=("fundno", "nunique"),
)
t = pd.read_parquet("_data/clean/s34/2022Q4/holdings_s34_security.parquet")
t = (
    t.groupby(["mgrno", "permno"], as_index=False)
    .agg(s34_shares=("shares_adj", "sum"), s34_value=("dollar_holding", "sum"))
    .rename(columns={"mgrno": "mgrcocd"})
)
x = g.merge(t, on=["mgrcocd", "permno"], how="inner", validate="one_to_one")
rat = x.s12_shares / x.s34_shares
print(
    "quarter end report and vintage security",
    len(g),
    "common",
    len(x),
    "managers",
    x.mgrcocd.nunique(),
    "funds positions",
    len(sec),
    "values",
    x.s12_value.sum(),
    x.s34_value.sum(),
)
for a, b in [(0.99, 1.01), (0.95, 1.05), (0.9, 1.1)]:
    print(
        "ratio",
        a,
        b,
        "groups",
        int(rat.between(a, b).sum()),
        "value s12",
        float(x.loc[rat.between(a, b), "s12_value"].sum() / x.s12_value.sum()),
    )
print(
    "greater 1.01",
    int((rat > 1.01).sum()),
    "smaller 0.99",
    int((rat < 0.99).sum()),
    "share quantiles",
    rat.quantile([0.1, 0.25, 0.5, 0.75, 0.9]).to_dict(),
)
print(
    "exact row unique fund counts",
    x.loc[rat.between(0.99, 1.01), "n_funds"].value_counts().head(5).to_dict(),
)


# Matching exact normalized names is only a diagnostic; names do not establish identity.
def norm(v):
    return (
        v.fillna("").astype(str).str.upper().str.replace(r"[^A-Z0-9]", "", regex=True)
    )


qnames = m.loc[m.fdate.eq(q)].copy()
qnames["normalized_name"] = norm(qnames.fundname)
qnames = qnames.loc[qnames.normalized_name.ne("")]
counts = qnames.groupby("normalized_name").fundno.nunique()
unmatched = i.loc[~i.map_q4].copy()
unmatched["normalized_name"] = norm(unmatched["name"])
unmatched = unmatched.loc[unmatched.normalized_name.ne("")]
print(
    "unmatched exact normalized names in snapshot",
    unmatched.normalized_name.isin(counts.index).sum(),
    "unique-name candidates",
    (unmatched.normalized_name.map(counts) == 1).sum(),
    "denominator",
    len(unmatched),
)
