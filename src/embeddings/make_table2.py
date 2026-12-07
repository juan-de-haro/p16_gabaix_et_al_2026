"""Table 2: the ten closest firms to Apple, Citigroup and Walmart, text embeddings.

Reproduces Table 2 of Gabaix, Koijen, Richmond and Yogo (Section 7.1): the ten
firms closest to Apple, Citigroup and Walmart by the cosine similarity of their
OpenAI text embeddings (Appendix D.2: "we use cosine similarity to measure firm
similarity"), in the cross section of a period of the report (--period, PERIODS
in settings.py): PAPER_CROSS_SECTION_QUARTER (2022Q4) for the replication, and
UPDATE_CROSS_SECTION_QUARTER (2025Q4) for the update.

Each firm is compared with every other firm of the preprocessed sample of the
quarter, so the neighbors depend on that sample: a firm that is not in the
paper's sample can enter the table, and push out one of the paper's.

Reads DATA_DIR/embeddings/{model}/asset/YYYYQn.parquet (make_openai_embeddings.py
or make_cohere_embeddings.py) and DATA_DIR/preprocessed/firm_names/YYYYQn.parquet.
Writes, in TABLE_DIR = OUTPUT_DIR/tables/table02_openai_nearest_firms/ (the
update: table02_openai_nearest_firms_update/, and "_update" added to each file):

    table02_{model}_nearest_firms.csv   long format, with similarities
                                        and the rank in the paper
    table02_{model}_nearest_firms.tex   the table, laid out as the paper

The Cohere version is not in the paper; it goes in the same folder.

Usage, from the project root:

    uv run python src/embeddings/make_table2.py                   # OpenAI, as the paper
    uv run python src/embeddings/make_table2.py --model cohere    # same table, Cohere
    uv run python src/embeddings/make_table2.py --period update   # 2025Q4
"""

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from settings import PERIODS, config, output_name

DATA_DIR = Path(config("DATA_DIR"))
OUTPUT_DIR = Path(config("OUTPUT_DIR"))
EMBEDDINGS_DIR = DATA_DIR / "embeddings"
# The folder of the table in OUTPUT_DIR/tables/ and the stem of its files.
OUT_NAME = "table02_openai_nearest_firms"
TABLE_DIR = OUTPUT_DIR / "tables" / OUT_NAME
NAMES_DIR = DATA_DIR / "preprocessed" / "firm_names"

MODELS = ("openai", "cohere")
N_NEIGHBORS = 10
# permco and CRSP name of the three firms of Table 2. The name is checked, so a
# wrong permco cannot go unnoticed.
TARGETS = {7: "APPLE INC", 20483: "CITIGROUP INC", 21880: "WALMART INC"}

# Table 2 of the paper (OpenAI), as printed.
PAPER_TABLE2 = {
    "APPLE INC": [
        "Appian Corp",
        "Adobe Inc",
        "Interdigital Inc",
        "Microsoft Corp",
        "Gopro Inc",
        "Netapp Inc",
        "Intel Corp",
        "Alphabet Inc",
        "Autodesk Inc",
        "Appfolio Inc",
    ],
    "CITIGROUP INC": [
        "Citizens Financial Group Inc",
        "Goldman Sachs Group Inc",
        "American International Group Inc",
        "Comerica Inc",
        "Cigna Corp New",
        "Capital One Financial Corp",
        "Caci International Inc",
        "Capital City Bank Group",
        "C N O Financial Group Inc",
        "JP Morgan Chase & Co",
    ],
    "WALMART INC": [
        "Walgreens Boots Alliance Inc",
        "Home Depot Inc",
        "Murphy USA Inc",
        "Amazon Com Inc",
        "Qurate Retail Inc",
        "Big Lots Inc",
        "Burlington Stores Inc",
        "Dollar Tree Inc",
        "Nordstrom Inc",
        "Kohls Corp",
    ],
}


def name_key(name):
    """Name without case, spaces or punctuation: 'JP Morgan' == 'JPMORGAN'."""
    return re.sub(r"[^A-Z0-9]", "", str(name).upper())


def display_name(name):
    """CRSP names are upper case; the paper prints them in title case."""
    return str(name).title()


def load(model, quarter, embeddings_dir=EMBEDDINGS_DIR, names_dir=NAMES_DIR):
    """Unit-length embeddings indexed by permco, and the firm names."""
    asset = pd.read_parquet(
        Path(embeddings_dir) / model / "asset" / f"{quarter}.parquet"
    )
    names = pd.read_parquet(
        Path(names_dir) / f"{quarter}.parquet", columns=["permco", "name"]
    ).set_index("permco")["name"]
    asset = asset.set_index("permco")
    missing = set(asset.index) - set(names.index)
    if missing:
        raise ValueError(f"{len(missing)} embedded firms have no name")
    vectors = asset.filter(like="emb_").to_numpy(dtype=float)
    vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    return pd.DataFrame(vectors, index=asset.index), names


def nearest_firms(vectors, names, targets=TARGETS, n=N_NEIGHBORS):
    """The n firms with the highest cosine similarity to each target, itself excluded.

    `vectors` must have unit-length rows indexed by permco. Ties are broken by
    permco, so the result does not depend on row order.
    """
    rows = []
    for permco, expected in targets.items():
        if permco not in vectors.index:
            raise ValueError(f"{expected} (permco {permco}) is not in the sample")
        if names[permco] != expected:
            raise ValueError(f"permco {permco} is {names[permco]!r}, not {expected!r}")
        similarity = vectors.to_numpy() @ vectors.loc[permco].to_numpy()
        ranked = pd.DataFrame(
            {"permco": vectors.index, "cosine_similarity": similarity}
        )
        ranked = ranked[ranked.permco != permco].sort_values(
            ["cosine_similarity", "permco"], ascending=[False, True]
        )
        top = ranked.head(n).reset_index(drop=True)
        rows.append(
            top.assign(
                target=expected,
                rank=np.arange(1, len(top) + 1),
                name=top.permco.map(names).to_numpy(),
            )
        )
    table = pd.concat(rows, ignore_index=True)
    return table[["target", "rank", "permco", "name", "cosine_similarity"]]


def add_paper_ranks(table, paper=PAPER_TABLE2):
    """Rank of each neighbor in the paper's Table 2, or missing if not there."""

    def paper_rank(row):
        keys = [name_key(name) for name in paper.get(row.target, [])]
        key = name_key(row["name"])
        return keys.index(key) + 1 if key in keys else pd.NA

    return table.assign(paper_rank=table.apply(paper_rank, axis=1).astype("Int64"))


def latex_escape(text):
    return re.sub(r"([&%$#_{}])", r"\\\1", text)


def to_latex(table, model, quarter):
    """Rank x target table, as Table 2 of the paper."""
    wide = table.pivot(index="rank", columns="target", values="name")
    targets = [t for t in TARGETS.values() if t in wide.columns]
    label = {"openai": "OpenAI", "cohere": "Cohere"}[model]
    header = " & ".join(["Rank"] + [latex_escape(display_name(t)) for t in targets])
    lines = [
        "\\begin{tabular}{r" + "l" * len(targets) + "}",
        "\\toprule",
        header + " \\\\",
        "\\midrule",
    ]
    for rank, row in wide[targets].iterrows():
        cells = [latex_escape(display_name(row[t])) for t in targets]
        lines.append(" & ".join([str(rank)] + cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    caption = (
        f"% Table 2: the ten closest firms by the cosine similarity of the "
        f"{label} text embeddings, {quarter}.\n"
    )
    return caption + "\n".join(lines) + "\n"


def run(model="openai", period="replication", output_dir=None):
    """Make the table for the period (a key of PERIODS), in its cross section, in
    OUTPUT_DIR/tables/<name>/, where name is OUT_NAME with the suffix of the
    period. The paper's ranks are those of 2022Q4, in both periods."""
    quarter = PERIODS[period]["cross_section"]
    if output_dir is None:
        output_dir = OUTPUT_DIR / "tables" / output_name(OUT_NAME, period)
    vectors, names = load(model, quarter)
    table = nearest_firms(vectors, names)
    if model == "openai":
        table = add_paper_ranks(table)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = output_dir / output_name(f"table02_{model}_nearest_firms", period)
    table.to_csv(f"{stem}.csv", index=False)
    Path(f"{stem}.tex").write_text(to_latex(table, model, quarter))
    return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", default="openai", choices=MODELS)
    parser.add_argument("--period", choices=tuple(PERIODS), default="replication")
    args = parser.parse_args()
    table = run(args.model, args.period)
    for target, group in table.groupby("target", sort=False):
        line = f"{display_name(target)}: " + ", ".join(
            f"{display_name(n)} ({s:.2f})"
            for n, s in zip(group["name"], group.cosine_similarity)
        )
        print(line)
        if "paper_rank" in group:
            same = group.paper_rank.notna().sum()
            in_order = (group.paper_rank == group["rank"]).fillna(False).sum()
            print(f"  in the paper's top {N_NEIGHBORS}: {same}, same rank: {in_order}")
