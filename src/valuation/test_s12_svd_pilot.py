import numpy as np
import pandas as pd
import pytest

from valuation.s12_svd_pilot import build_embeddings


def sample():
    holdings = pd.DataFrame(
        [
            ("2022-12-31", f"s12_{i}", j, float(i + j + 1))
            for i in range(12)
            for j in range(1, 9)
            if (i + j) % 5 != 0
        ],
        columns=["quarter", "investor_id", "permco", "dollar_holding"],
    )
    firms = pd.DataFrame({"quarter": ["2022-12-31"] * 7, "permco": range(1, 8)})
    return holdings, firms


def test_embedding_selection_is_reproducible_and_dollar_scale_invariant():
    h, f = sample()
    emb, selected, audit = build_embeddings(h, f, dimensions=2, min_degree=2)
    h2 = h.sample(frac=1, random_state=42).copy()
    h2["dollar_holding"] *= 10
    emb2, _, _ = build_embeddings(
        h2, f.sample(frac=1, random_state=7), dimensions=2, min_degree=2
    )
    np.testing.assert_allclose(
        emb.filter(like="emb_").to_numpy(),
        emb2.filter(like="emb_").to_numpy(),
        atol=1e-10,
    )
    assert list(emb.permco) == list(selected.permco) == list(range(1, 8))
    assert audit["raw"]["firms"] == 8
    assert audit["after_iterative_degree_filter"]["firms"] == 7


def test_filter_validation_rejects_duplicates_and_wrong_sources():
    h, f = sample()
    with pytest.raises(ValueError, match="Duplicate"):
        build_embeddings(pd.concat([h, h.iloc[[0]]]), f, min_degree=2)
    h.loc[h.index[0], "investor_id"] = "s34_1"
    with pytest.raises(ValueError, match="S12-prefixed"):
        build_embeddings(h, f, min_degree=2)


def test_iterative_filter_repeats_until_stable():
    h = pd.DataFrame(
        [
            ("2022-12-31", investor, firm, 1.0)
            for investor, firm in [
                ("s12_a", 1),
                ("s12_a", 2),
                ("s12_b", 1),
                ("s12_b", 2),
                ("s12_c", 2),
                ("s12_c", 3),
            ]
        ],
        columns=["quarter", "investor_id", "permco", "dollar_holding"],
    )
    f = pd.DataFrame({"quarter": ["2022-12-31"] * 3, "permco": [1, 2, 3]})
    emb, _, audit = build_embeddings(h, f, dimensions=1, min_degree=2)
    assert set(emb.permco) == {1, 2}
    assert audit["after_iterative_degree_filter"]["investors"] == 2
    assert audit["after_iterative_degree_filter"]["iterations"] >= 2


def test_centered_pca_reconstructs_centered_binary_matrix_at_full_rank():
    h, f = sample()
    emb, _, _, inv, selected = build_embeddings(
        h,
        f,
        dimensions=4,
        min_degree=2,
        method="binary_centered_pca",
        return_details=True,
    )
    matrix = (
        selected.assign(held=1)
        .pivot(index="investor_id", columns="permco", values="held")
        .fillna(0)
        .reindex(index=inv.investor_id, columns=emb.permco)
        .to_numpy()
    )
    centered = matrix - matrix.mean(axis=0)
    reconstructed = (
        inv.filter(like="emb_").to_numpy() @ emb.filter(like="emb_").to_numpy().T
    )
    np.testing.assert_allclose(reconstructed, centered, atol=1e-9)
    assert set(selected.columns) == {
        "quarter",
        "investor_id",
        "permco",
        "dollar_holding",
    }
    assert not inv.duplicated(["quarter", "investor_id"]).any()


def test_rejects_unknown_method():
    h, f = sample()
    with pytest.raises(ValueError, match="Unknown binary method"):
        build_embeddings(h, f, method="other", min_degree=2)
