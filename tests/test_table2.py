"""Tests for make_table2.py.

Unit tests use small synthetic embeddings. The output test checks the saved
OpenAI embeddings against Table 2 of the paper and is skipped when they do not
exist yet.

    uv run pytest tests/test_table2.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from embeddings.make_table2 import (
    PAPER_TABLE2,
    TARGETS,
    add_paper_ranks,
    display_name,
    load,
    name_key,
    nearest_firms,
    to_latex,
)
from settings import PAPER_CROSS_SECTION_QUARTER, config


def _unit(rows):
    v = np.asarray(rows, dtype=float)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def _example():
    """Target 1 and four other firms at known angles from it."""
    vectors = pd.DataFrame(
        _unit([[1, 0], [1, 0.1], [1, 1], [0, 1], [-1, 0]]), index=[1, 2, 3, 4, 5]
    )
    names = pd.Series(
        ["TARGET INC", "NEAR", "MID", "FAR", "OPPOSITE"], index=[1, 2, 3, 4, 5]
    )
    return vectors, names


def test_nearest_firms_orders_by_cosine_and_excludes_itself():
    vectors, names = _example()
    table = nearest_firms(vectors, names, {1: "TARGET INC"}, n=3)
    assert list(table.name) == ["NEAR", "MID", "FAR"]
    assert list(table["rank"]) == [1, 2, 3]
    np.testing.assert_allclose(table.cosine_similarity.iloc[1], np.sqrt(0.5))
    assert 1 not in set(table.permco)


def test_nearest_firms_does_not_depend_on_row_order():
    vectors, names = _example()
    first = nearest_firms(vectors, names, {1: "TARGET INC"}, n=4)
    shuffled = vectors.sample(frac=1, random_state=0)
    second = nearest_firms(shuffled, names, {1: "TARGET INC"}, n=4)
    pd.testing.assert_frame_equal(first, second)


def test_nearest_firms_checks_the_target_name():
    vectors, names = _example()
    with pytest.raises(ValueError, match="not 'APPLE INC'"):
        nearest_firms(vectors, names, {1: "APPLE INC"})
    with pytest.raises(ValueError, match="not in the sample"):
        nearest_firms(vectors, names, {99: "MISSING"})


def test_name_key_matches_the_papers_spelling():
    assert name_key("JPMORGAN CHASE & CO") == name_key("JP Morgan Chase & Co")
    assert name_key("C N O FINANCIAL GROUP INC") == name_key(
        "C N O Financial Group Inc"
    )
    assert display_name("GOPRO INC") == "Gopro Inc"


def test_add_paper_ranks():
    table = pd.DataFrame(
        {"target": "WALMART INC", "rank": [1, 2], "name": ["KOHLS CORP", "ACME INC"]}
    )
    ranks = add_paper_ranks(table).paper_rank
    assert ranks.iloc[0] == 10 and pd.isna(ranks.iloc[1])


def test_to_latex_layout():
    table = pd.DataFrame(
        {
            "target": ["APPLE INC", "CITIGROUP INC", "WALMART INC"],
            "rank": [1, 1, 1],
            "name": ["ADOBE INC", "JPMORGAN CHASE & CO", "KOHLS CORP"],
        }
    )
    tex = to_latex(table, "openai", "2022Q4")
    assert "Rank & Apple Inc & Citigroup Inc & Walmart Inc \\\\" in tex
    assert "1 & Adobe Inc & Jpmorgan Chase \\& Co & Kohls Corp \\\\" in tex


# ---------------------------------------------------------------- saved outputs

DATA_DIR = Path(config("DATA_DIR"))
SAVED = (
    DATA_DIR
    / "embeddings"
    / "openai"
    / "asset"
    / f"{PAPER_CROSS_SECTION_QUARTER}.parquet"
)


@pytest.mark.skipif(not SAVED.exists(), reason="no saved OpenAI embeddings")
def test_saved_openai_embeddings_reproduce_table2():
    """At least 9 of the paper's 10 neighbors of each firm (2022Q4, 2026-12-03:
    9, 10 and 10; Apple gains BlackBerry, which pushes Appfolio to 11th)."""
    vectors, names = load("openai", PAPER_CROSS_SECTION_QUARTER)
    table = add_paper_ranks(nearest_firms(vectors, names))
    for target in TARGETS.values():
        found = table[table.target == target].paper_rank.notna().sum()
        assert found >= 9, f"{target}: only {found} of the paper's neighbors"
    assert set(PAPER_TABLE2) == set(TARGETS.values())
