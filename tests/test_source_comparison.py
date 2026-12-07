"""Tests for s34_embeddings.py and source_comparison.py on hand-made data.

In the synthetic firms, the valuation target is a signal that the S12
embeddings carry and the S34 embeddings do not, so S12 must score higher.
"""

import numpy as np
import pandas as pd
import pytest

from benchmarks.relative_valuation.run_relative_valuation import RS_VARIANTS
from data_comparison import s34_embeddings
from data_comparison import source_comparison as sc

Q, END = "2022Q4", pd.Timestamp("2022-12-31")
RNG = np.random.default_rng(0)
N_FIRMS = 80


def _firms(permcos=range(1, N_FIRMS + 1), signal=None):
    permcos = list(permcos)
    be = np.exp(RNG.normal(size=len(permcos)))
    signal = RNG.normal(size=len(permcos)) if signal is None else signal
    firms = pd.DataFrame(
        {
            "quarter": END,
            "permco": permcos,
            "me": be * np.exp(signal),
            "be": be,
            **{c: RNG.normal(size=len(permcos)) for c in sc.CHARS},
        }
    )
    return firms, signal


def _embeddings(permcos, columns):
    table = pd.DataFrame({f"emb_{i}": col for i, col in enumerate(columns)})
    table.insert(0, "permco", list(permcos))
    table.insert(0, "quarter", END)
    return table


def _noise():
    return RNG.normal(size=N_FIRMS)


@pytest.fixture(scope="module")
def results():
    firms, signal = _firms()
    permcos = firms["permco"]
    s12 = {m: _embeddings(permcos, [signal + 0.1 * _noise(), _noise()])
           for m in RS_VARIANTS}  # fmt: skip
    s34 = {m: _embeddings(permcos, [_noise(), _noise()]) for m in RS_VARIANTS}
    placebo = _embeddings(permcos, [_noise(), _noise()])
    return sc.compare_sources(
        Q, firms, s12, s34, placebo, dimensions=(1, 2), n_boot=200
    )


def test_both_sources_are_scored_on_the_same_test_firms(results):
    variants = results[results["model"].isin(RS_VARIANTS)]
    assert len(variants) == len(RS_VARIANTS) * 2  # every variant at K = 1 and 2
    assert results["n_test"].nunique() == 1 and results["n_firms"].eq(N_FIRMS).all()
    assert (variants["s12_rv"] > variants["s34_rv"] + 0.5).all()
    assert np.allclose(variants["difference"], variants["s12_rv"] - variants["s34_rv"])
    assert (variants["difference_se"] > 0).all()


def test_baselines_are_recorded_once(results):
    baselines = results[~results["model"].isin(RS_VARIANTS)]
    assert sorted(baselines["model"]) == ["beta", "chars", "placebo", "placebo"]
    assert baselines["difference"].eq(0).all()


def test_paired_bootstrap():
    y, pred = RNG.normal(size=100), RNG.normal(size=100)
    se_a, se_b, se_diff = sc.paired_bootstrap(y, pred, pred, n_boot=200)
    assert se_a == se_b and se_diff == 0
    assert sc.paired_bootstrap(y, pred, y, n_boot=200) == sc.paired_bootstrap(
        y, pred, y, n_boot=200
    )


def test_common_firms_need_the_same_jkp_values():
    s12, signal = _firms(range(1, 6))
    s34 = pd.concat([s12.iloc[2:], _firms(range(6, 8))[0]], ignore_index=True)
    assert sc.common_firms(s12, s34)["permco"].tolist() == [3, 4, 5]
    s34.loc[s34["permco"].eq(4), "me"] *= 2
    with pytest.raises(ValueError, match="JKP values"):
        sc.common_firms(s12, s34)


def test_s34_embeddings_and_their_provenance_check(tmp_path):
    pre = tmp_path / "preprocessed_s34"
    pairs = [(i, f) for i in range(6) for f in range(1, 7)]
    holdings = pd.DataFrame(
        {
            "quarter": END,
            "investor_id": [f"s34_{i}" for i, _ in pairs],
            "permco": [f for _, f in pairs],
            "dollar_holding": [float(1 + i * f) for i, f in pairs],
        }
    )
    holdings["log_h"] = np.log(holdings["dollar_holding"])
    for table, frame in (
        ("holdings", holdings),
        ("firm_quarterly", _firms(range(1, 7))[0]),
    ):
        (pre / table).mkdir(parents=True)
        frame.to_parquet(pre / table / f"{Q}.parquet", index=False)
    out = tmp_path / "embeddings_s34"
    for model in RS_VARIANTS:
        s34_embeddings.run(Q, model, in_dir=pre / "holdings", out_dir=out,
                           n_dimensions=2, min_degree=2)  # fmt: skip
        assert all(
            p.exists() for p in s34_embeddings.output_paths(Q, model, out).values()
        )
    firms, vectors = sc.load_s34(Q, tmp_path)
    assert set(vectors) == set(RS_VARIANTS) and len(firms) == 6
    pd.DataFrame({"permco": [1]}).to_parquet(pre / "holdings" / f"{Q}.parquet")
    with pytest.raises(ValueError, match="other holdings"):
        sc.load_s34(Q, tmp_path)


def test_outputs(results, tmp_path):
    summary = sc.summarize(results)
    assert summary["n_quarters"].eq(1).all()
    sc.write_outputs(results, summary, tmp_path)
    assert sorted(f.name for f in tmp_path.iterdir()) == sorted(sc.OUTPUT_FILES)
    assert "| RS-L-Min | 2 |" in (tmp_path / "source_comparison.md").read_text()


def test_the_latex_summary_has_one_column_group_per_k(results):
    latex = sc.to_latex(sc.summarize(results))
    rs = results[results["model"].isin(sc.RS_VARIANTS)]
    assert latex.count(r"\multicolumn{3}{c}") == rs["n_dimensions"].nunique()
    assert "Placebo" in latex and "Chars" in latex
