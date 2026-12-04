"""Tests for the managed portfolio benchmark, on synthetic holdings.

uv run pytest tests/test_managed_portfolio.py
"""

import json
import os
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from benchmarks import managed_portfolio as mp
from benchmarks.managed_portfolio import (
    CHARACTERISTICS,
    MASK_RANK,
    CaseSet,
    bootstrap_draws,
    bootstrap_se,
    cases_sha256,
    check_disjoint,
    cv_alpha,
    cv_groups,
    evaluate,
    fold_in,
    load_characteristics,
    log_probabilities,
    make_cases,
    mp_score,
    rank_positions,
    rs_asset_embeddings,
    split_investors,
)

QUARTER = pd.Timestamp("2022-12-31")
SYNTHETIC_MODELS = {
    "placebo": (6, 10),
    "beta": (1,),
    "chars": (6,),
    "rs_binary": (6, 10),
    "rs_l_min": (4, 6, 16),
    "rs_l": (6, 10),
    "word2vec": (6, 10),
}


def _quiet(*_):
    pass


def _no_estimator(model):
    return None, f"{model} disabled in the tests"


@pytest.fixture(autouse=True)
def no_estimators(monkeypatch):
    """The tests never run a real outside estimator (RS-L, Word2Vec)."""
    monkeypatch.setattr(mp, "estimator", _no_estimator)


def _market(n_investors=300, n_firms=60, n_factors=3, min_positions=25, seed=0):
    """Holdings with a planted factor structure: investors hold the firms whose
    factors match their tastes, in amounts that rise with the match."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n_firms, n_factors))
    lam = rng.standard_normal((n_investors, n_factors))
    size = rng.normal(0, 0.5, n_firms)
    utility = lam @ x.T + size + 0.3 * rng.standard_normal((n_investors, n_firms))
    rows = []
    for i in range(n_investors):
        n = rng.integers(min_positions, n_firms - 5)
        for a in np.argsort(-utility[i])[:n]:
            rows.append((f"s12_{i}", 1000 + a, float(np.exp(2 * utility[i, a]))))
    holdings = pd.DataFrame(rows, columns=["investor_id", "permco", "dollar_holding"])
    holdings["dollar_holding"] *= 1e6
    holdings["log_h"] = np.log(holdings["dollar_holding"])
    holdings.insert(0, "quarter", QUARTER)
    return holdings, _firm_quarterly(np.arange(1000, 1000 + n_firms), seed)


def _firm_quarterly(permcos, seed=0):
    rng = np.random.default_rng(seed + 1)
    frame = pd.DataFrame({"permco": permcos, "quarter": QUARTER})
    for col in ["beta_60m", "log_me", "log_be_me", "at_gr1", "gp_at", "ret_12_1"]:
        frame[col] = rng.standard_normal(len(permcos))
    return frame


def _placebo(permcos, k=10, seed=0):
    rng = np.random.default_rng(seed + 2)
    frame = pd.DataFrame(
        rng.standard_normal((len(permcos), k)), columns=[f"emb_{j}" for j in range(k)]
    )
    frame.insert(0, "permco", permcos)
    return frame


def _tiny():
    """Two investors with known ranks, including a tie at rank 2."""
    return pd.DataFrame(
        {
            "quarter": QUARTER,
            "investor_id": ["a"] * 4 + ["b"] * 3,
            "permco": [4, 3, 2, 1, 7, 6, 5],
            "dollar_holding": [10.0, 5.0, 5.0, 1.0, 9.0, 8.0, 7.0],
        }
    ).assign(log_h=lambda d: np.log(d["dollar_holding"]))


def _case_set(n_cases=5, n_firms=12, seed=0):
    """A small set of cases with random contexts and log holdings."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_cases):
        held = rng.choice(n_firms, size=rng.integers(3, 6), replace=False)
        rows += [(i, int(a), float(rng.normal())) for a in held]
    context = pd.DataFrame(rows, columns=["row", "col", "log_h"])
    target = []
    for i in range(n_cases):
        free = np.setdiff1d(np.arange(n_firms), context.loc[context.row.eq(i), "col"])
        target.append(int(free[0]))
    cases = pd.DataFrame(
        {
            "investor_id": [f"i{i}" for i in range(n_cases)],
            "target_col": target,
            "n_context": context.groupby("row").size().to_numpy(),
        }
    )
    cases["n_candidates"] = n_firms - cases["n_context"]
    return CaseSet(cases, context, n_firms)


def _write_inputs(data, holdings, firm_quarterly):
    paths = mp.input_paths("2022Q4", data)
    for path in paths.values():
        path.parent.mkdir(parents=True, exist_ok=True)
    holdings.to_parquet(paths["holdings"], index=False)
    firm_quarterly.to_parquet(paths["firm_quarterly"], index=False)
    firms = np.sort(holdings["permco"].unique())
    _placebo(firms).to_parquet(paths["placebo"], index=False)


# ---------------------------------------------------------------- split and cases


def test_split_is_deterministic_and_matches_the_pilot():
    from sklearn.model_selection import train_test_split

    holdings, _ = _market()
    a = split_investors(holdings)
    b = split_investors(holdings.sample(frac=1, random_state=1))
    pd.testing.assert_frame_equal(a, b)
    assert a["investor_id"].is_unique
    assert set(a["investor_id"]) == set(holdings["investor_id"])
    investors = sorted(holdings["investor_id"].unique())
    _, test = train_test_split(investors, test_size=0.1, random_state=32800)
    assert set(a.loc[a["split"].eq("test"), "investor_id"]) == set(test)
    assert a["split"].eq("test").sum() == int(np.ceil(0.1 * len(a)))


def test_rank_breaks_ties_by_permco():
    # Investor a: 10 (permco 4) is 1; 5 and 5 tie, so permco 2 comes before 3.
    assert rank_positions(_tiny()).tolist() == [1, 3, 2, 4, 1, 2, 3]


def test_cases_mask_rank_two_and_exclude_it_from_the_context():
    holdings = _tiny()
    split = pd.DataFrame({"investor_id": ["a", "b"], "split": ["test", "test"]})
    firms = np.arange(1, 9)
    cases, context = make_cases(holdings, split, firms)
    target = cases.set_index("investor_id")["target_permco"]
    assert target.to_dict() == {"a": 2, "b": 6}
    tie = cases.set_index("investor_id")["tie_at_mask"].to_dict()
    assert tie == {"a": True, "b": False}
    for investor, t in target.items():
        held = context.loc[context["investor_id"].eq(investor), "permco"]
        assert t not in held.tolist()
        assert len(held) == holdings["investor_id"].eq(investor).sum() - 1
    assert (cases["n_candidates"] == len(firms) - cases["n_context"]).all()
    # The context keeps only identities and log dollar holdings.
    assert set(context.columns) == {"investor_id", "permco", "log_h", "col", "row"}


def test_only_test_investors_have_cases():
    holdings, _ = _market()
    split = split_investors(holdings)
    firms = np.sort(holdings["permco"].unique())
    cases, _ = make_cases(holdings, split, firms)
    test = set(split.loc[split["split"].eq("test"), "investor_id"])
    assert set(cases["investor_id"]) == test


def test_candidates_are_the_complement_of_the_context():
    holdings, _ = _market()
    firms = np.sort(holdings["permco"].unique())
    cases, context = make_cases(holdings, split_investors(holdings), firms)
    case_set = CaseSet(cases, context, len(firms))
    assert not case_set.held[np.arange(case_set.n), case_set.target].any()
    n_held = case_set.held.sum(axis=1)
    np.testing.assert_array_equal(n_held, case_set.cases["n_context"])
    np.testing.assert_allclose(case_set.log_uniform, -np.log(len(firms) - n_held))


# ---------------------------------------------------------------- scores


def test_uniform_scores_give_zero_and_perfect_scores_give_one():
    case_set = _case_set()
    uniform = np.zeros((case_set.n, case_set.n_firms))
    log_p = log_probabilities(uniform, case_set)
    np.testing.assert_allclose(log_p, case_set.log_uniform)
    assert mp_score(log_p, case_set.log_uniform) == pytest.approx(0, abs=1e-12)

    perfect = np.zeros_like(uniform)
    perfect[np.arange(case_set.n), case_set.target] = 1e4
    log_p = log_probabilities(perfect, case_set)
    assert mp_score(log_p, case_set.log_uniform) == pytest.approx(1)


def test_probabilities_sum_to_one_over_the_candidates():
    case_set = _case_set()
    scores = np.random.default_rng(3).normal(0, 50, (case_set.n, case_set.n_firms))
    logits = np.where(case_set.held, -np.inf, scores)
    probs = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    np.testing.assert_allclose(probs.sum(axis=1), 1)
    assert (probs[case_set.held] == 0).all()
    np.testing.assert_allclose(
        np.log(probs[np.arange(case_set.n), case_set.target]),
        log_probabilities(scores, case_set),
    )


def test_score_is_a_ratio_of_sums():
    log_u = np.array([-2.0, -2.0])
    assert mp_score(np.array([-1.0, -3.0]), log_u) == pytest.approx(0)
    assert mp_score(np.array([-1.0, -1.0]), log_u) == pytest.approx(0.5)


def test_fold_in_is_a_ridge_regression_on_the_held_positions():
    case_set = _case_set()
    x = np.random.default_rng(4).standard_normal((case_set.n_firms, 3))
    alpha = 0.7
    scores = fold_in(x, case_set, alpha)
    for i in range(case_set.n):
        cols, y = case_set.context(i)
        xc = x[cols] - x[cols].mean(axis=0)
        lam = np.linalg.solve(xc.T @ xc + alpha * np.eye(3), xc.T @ (y - y.mean()))
        np.testing.assert_allclose(scores[i], x @ lam)


def test_fold_in_ignores_the_level_of_holdings():
    """The intercept absorbs an investor's size: only relative holdings matter."""
    x = np.random.default_rng(5).standard_normal((12, 2))
    case_set, shifted = _case_set(), _case_set()
    shifted.log_h = shifted.log_h + 7.0
    np.testing.assert_allclose(fold_in(x, case_set, 1.0), fold_in(x, shifted, 1.0))


def test_fold_in_works_with_more_dimensions_than_positions():
    case_set = _case_set()
    x = np.random.default_rng(5).standard_normal((case_set.n_firms, 9))
    assert np.isfinite(fold_in(x, case_set, 0.1)).all()
    # A large penalty shrinks lambda to 0: every candidate equally likely.
    log_p = log_probabilities(fold_in(x, case_set, 1e6), case_set)
    assert mp_score(log_p, case_set.log_uniform) == pytest.approx(0, abs=1e-3)


def test_fold_in_rejects_a_zero_penalty():
    case_set = _case_set()
    with pytest.raises(ValueError, match="positive"):
        fold_in(np.ones((case_set.n_firms, 1)), case_set, 0.0)


def test_cross_validation_is_the_fold_in_regression():
    """cv_alpha predicts each held-out fold with the estimator of fold_in: x and
    y demeaned on the fit folds, the intercept unpenalized."""
    rng = np.random.default_rng(6)
    x = rng.standard_normal((30, 3))
    cols = rng.choice(30, 20, replace=False)
    y = x[cols] @ np.array([1.0, -0.5, 0.2]) + 3 + rng.normal(0, 0.5, 20)
    fold = np.arange(20) % 4
    alphas = np.array([0.1, 5.0])
    expected = []
    for alpha in alphas:
        sse = 0.0
        for f in range(4):
            fit, out = fold != f, fold == f
            xm, ym = x[cols][fit].mean(axis=0), y[fit].mean()
            xc = x[cols][fit] - xm
            lam = np.linalg.solve(xc.T @ xc + alpha * np.eye(3), xc.T @ (y[fit] - ym))
            sse += ((y[out] - ym - (x[cols][out] - xm) @ lam) ** 2).sum()
        expected.append(sse / 20)
    got = cv_alpha(x, [(cols, y, fold)], alphas, n_folds=4)
    np.testing.assert_allclose(got, expected)


def test_cross_validation_prefers_more_penalty_for_noise():
    holdings, _ = _market()
    firms = np.sort(holdings["permco"].unique())
    groups, _ = cv_groups(holdings, firms, "2022Q4", n_investors=100)
    noise = np.random.default_rng(0).standard_normal((len(firms), 10))
    cv = cv_alpha(noise, groups, np.array([0.01, 1.0, 1e4]))
    assert np.argmin(cv) == 2


def test_bootstrap_draws_are_reproducible():
    a = bootstrap_draws(50, "2022Q4", n_draws=10)
    np.testing.assert_array_equal(a, bootstrap_draws(50, "2022Q4", n_draws=10))
    assert a.shape == (10, 50) and a.max() < 50


def test_bootstrap_se_is_the_sd_of_resampled_scores():
    rng = np.random.default_rng(8)
    log_u = -np.log(rng.integers(100, 200, 40))
    log_p = log_u + rng.normal(0.5, 1, 40)
    draws = bootstrap_draws(40, "2022Q4", n_draws=200)
    direct = [1 - log_p[d].sum() / log_u[d].sum() for d in draws]
    assert bootstrap_se(log_p, log_u, draws) == pytest.approx(np.std(direct, ddof=1))
    assert bootstrap_se(log_p, log_u, draws) > 0


def test_paired_differences_use_the_same_draws():
    case_set = _case_set(n_cases=30, n_firms=40, seed=2)
    rng = np.random.default_rng(9)
    a = case_set.log_uniform + rng.normal(0.5, 1, 30)
    b = a + rng.normal(0.05, 0.1, 30)  # b tracks a: the difference is precise
    draws = bootstrap_draws(30, "2022Q4", n_draws=300)
    table = mp.paired_differences({("a", 1): a, ("b", 1): b}, case_set, draws)
    assert len(table) == 1
    row = table.iloc[0]
    lu = case_set.log_uniform
    assert row["mp_diff"] == pytest.approx(mp_score(a, lu) - mp_score(b, lu))
    direct = [
        (1 - a[d].sum() / lu[d].sum()) - (1 - b[d].sum() / lu[d].sum()) for d in draws
    ]
    assert row["mp_diff_se"] == pytest.approx(np.std(direct, ddof=1))
    assert row["mp_diff_se"] < bootstrap_se(a, lu, draws)


# ---------------------------------------------------------------- inputs


def test_characteristics_are_winsorized_and_in_order():
    permcos = np.arange(1, 201)
    frame = _firm_quarterly(permcos)
    frame.loc[0, "gp_at"] = 1e6
    frame.loc[0, "log_me"] = 1e6
    chars = load_characteristics(frame, permcos)
    assert chars.shape == (200, len(CHARACTERISTICS))
    assert chars[0, CHARACTERISTICS.index("gp_at")] < 1e6  # winsorized
    assert chars[0, CHARACTERISTICS.index("log_me")] == 1e6  # size is not
    low, high = frame["log_be_me"].quantile([0.01, 0.99])
    np.testing.assert_allclose(
        chars[:, CHARACTERISTICS.index("log_me_be")],
        (-frame["log_be_me"]).clip(-high, -low),
    )


def test_characteristics_raise_on_a_missing_firm():
    frame = _firm_quarterly(np.arange(1, 11))
    with pytest.raises(ValueError, match="lack characteristics"):
        load_characteristics(frame, np.arange(1, 12))


def test_rs_embeddings_need_every_firm_in_the_sample():
    holdings, _ = _market()
    firms = np.sort(holdings["permco"].unique())
    sample = holdings[holdings["permco"].ne(firms[0])]
    with pytest.raises(ValueError, match="no holder"):
        rs_asset_embeddings(sample, "rs_binary", firms, 3)


# ---------------------------------------------------------------- benchmark


@pytest.fixture(scope="module")
def synthetic_run():
    holdings, firm_quarterly = _market(seed=7)
    placebo = _placebo(np.sort(holdings["permco"].unique()))
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(mp, "estimator", _no_estimator)
        tables, checks = evaluate(
            holdings, firm_quarterly, placebo, models=SYNTHETIC_MODELS, log=_quiet
        )
    return holdings, firm_quarterly, placebo, tables, checks


def test_every_model_is_scored_on_the_same_cases(synthetic_run):
    holdings, *_, tables, checks = synthetic_run
    results = tables["results"]
    estimated = results[results["status"].eq("estimated")]
    assert set(estimated["model"]) == set(SYNTHETIC_MODELS) - set(mp.ESTIMATORS)
    assert (estimated["n_cases"] == checks["n_test_cases"]).all()
    assert (estimated["mp_se"] > 0).all()
    # The hash is that of the saved cases and their contexts.
    firms = np.sort(holdings["permco"].unique())
    cases, context = make_cases(holdings, tables["split"], firms)
    pd.testing.assert_frame_equal(
        cases.drop(columns="target_col"), tables["cases"], check_dtype=False
    )
    assert results["cases_sha256"].iloc[0] == cases_sha256(cases, context)


def test_the_cases_hash_tracks_the_contexts(synthetic_run):
    holdings, *_, tables, _ = synthetic_run
    firms = np.sort(holdings["permco"].unique())
    cases, context = make_cases(holdings, tables["split"], firms)
    shuffled = make_cases(
        holdings.sample(frac=1, random_state=2), tables["split"], firms
    )
    assert cases_sha256(*shuffled) == cases_sha256(cases, context)
    assert cases_sha256(cases, context.iloc[1:]) != cases_sha256(cases, context)


def test_test_investors_must_be_outside_the_estimation_samples(synthetic_run):
    holdings, *_, tables, checks = synthetic_run
    assert checks["test_investors_in_training_sample"] == 0
    cases = tables["cases"]
    with pytest.raises(ValueError, match="training sample"):
        check_disjoint(holdings, cases, [])
    train = holdings[~holdings["investor_id"].isin(cases["investor_id"])]
    with pytest.raises(ValueError, match="cross-validation"):
        check_disjoint(train, cases, cases["investor_id"].iloc[:1])


def test_differences_cover_every_pair_of_scored_results(synthetic_run):
    *_, tables, _ = synthetic_run
    results = tables["results"]
    scored = results
    n = len(scored)
    diffs = tables["differences"]
    assert len(diffs) == n * (n - 1) // 2
    mp_by = scored.set_index(["model", "n_dimensions"])["mp"]
    for _, row in diffs.iterrows():
        a = mp_by[(row["model_a"], row["n_dimensions_a"])]
        b = mp_by[(row["model_b"], row["n_dimensions_b"])]
        assert row["mp_diff"] == pytest.approx(a - b)
    assert (diffs["mp_diff_se"] > 0).all()


def test_planted_factors_beat_the_placebo(synthetic_run):
    *_, tables, _ = synthetic_run
    mp_by = tables["results"].set_index(["model", "n_dimensions"])["mp"]
    assert abs(mp_by[("placebo", 6)]) < 0.02
    assert mp_by[("rs_l_min", 6)] > mp_by[("placebo", 6)] + 0.05
    assert mp_by[("rs_binary", 6)] > mp_by[("placebo", 6)] + 0.05


@pytest.mark.parametrize("model", ["rs_l", "word2vec"])
def test_a_model_without_its_module_is_left_out_with_a_warning(synthetic_run, model):
    *_, tables, checks = synthetic_run
    assert not tables["results"]["model"].eq(model).any()
    assert checks["estimators"][model] == _no_estimator(model)[1]
    label = mp.LABELS[model]
    assert any(
        w.startswith(f"{label} not estimated") and _no_estimator(model)[1] in w
        for w in checks["warnings"]
    )


@pytest.mark.parametrize("model", ["rs_l", "word2vec"])
def test_a_broken_module_is_reported_not_raised(monkeypatch, model):
    monkeypatch.undo()  # the real estimator, with a module that fails to load
    monkeypatch.setattr(mp.importlib.util, "find_spec", lambda name: object())

    def broken(name):
        raise ModuleNotFoundError("No module named 'numba'")

    monkeypatch.setattr(mp.importlib, "import_module", broken)
    module, note = mp.estimator(model)
    assert module is None and "numba" in note
    assert mp.ESTIMATORS[model]["module"] in note


@pytest.mark.parametrize(
    "model, kwargs", [("rs_l", {"min_degree": 1}), ("word2vec", {})]
)
def test_outside_models_are_estimated_on_training_investors_only(
    synthetic_run, monkeypatch, model, kwargs
):
    holdings, firm_quarterly, placebo, tables, _ = synthetic_run
    test_ids = set(tables["split"].query("split == 'test'")["investor_id"])
    firms = np.sort(holdings["permco"].unique())
    calls = []

    def estimate_quarter(sample, quarter, n_dimensions, **given):
        calls.append((set(sample["investor_id"]), n_dimensions, given))
        assets, _ = rs_asset_embeddings(sample, "rs_binary", firms, n_dimensions)
        return {"asset": mp.embedding_table("permco", firms, assets, QUARTER)}, {}

    fake = SimpleNamespace(estimate_quarter=estimate_quarter)
    monkeypatch.setattr(mp, "estimator", lambda m: (fake, f"fake {m}"))
    new_tables, checks = evaluate(
        holdings, firm_quarterly, placebo, {model: (3, 6)}, log=_quiet
    )
    assert [(k, g) for _, k, g in calls] == [(3, kwargs), (6, kwargs)]
    assert all(ids and not (ids & test_ids) for ids, _, _ in calls)
    rows = new_tables["results"].query("model == @model")
    assert rows["status"].eq("estimated").all() and rows["mp"].notna().all()
    assert rows["embedding_sample"].eq("train").all()
    assert checks["estimators"] == {model: f"fake {model}"}


def test_alpha_is_the_cross_validation_minimum(synthetic_run):
    *_, tables, _ = synthetic_run
    cv = tables["alpha_cv"]
    best = cv.loc[cv.groupby(["model", "n_dimensions"])["cv_mse"].idxmin()]
    results = tables["results"]
    chosen = results[results["status"].eq("estimated")].set_index(
        ["model", "n_dimensions"]
    )["alpha"]
    for _, row in best.iterrows():
        assert chosen[(row["model"], row["n_dimensions"])] == row["alpha"]


def test_nested_dimensions_are_the_first_columns(synthetic_run):
    holdings, *_ = synthetic_run
    firms = np.sort(holdings["permco"].unique())
    full, _ = rs_asset_embeddings(holdings, "rs_l_min", firms, 16)
    small, _ = rs_asset_embeddings(holdings, "rs_l_min", firms, 4)
    np.testing.assert_allclose(full[:, :4], small, atol=1e-8)


CANARY_MODELS = {
    **{m: dims for m, dims in SYNTHETIC_MODELS.items() if m not in mp.ESTIMATORS},
    "rs_ranks": (6,),
    "rs_l_0": (6,),
}


def test_test_holdings_do_not_change_the_estimates():
    """Leakage canary: rescale every test investor's holdings, drop its smallest
    position and add one it did not hold. The train-only embeddings, the
    cross-validation and the chosen penalties must not move."""
    holdings, firm_quarterly = _market(seed=7)
    placebo = _placebo(np.sort(holdings["permco"].unique()))
    tables, _ = evaluate(holdings, firm_quarterly, placebo, CANARY_MODELS, log=_quiet)
    test_ids = tables["split"].query("split == 'test'")["investor_id"]
    is_test = holdings["investor_id"].isin(test_ids)

    rng = np.random.default_rng(11)
    perturbed = holdings.copy()
    perturbed.loc[is_test, "dollar_holding"] *= rng.uniform(0.1, 10, is_test.sum())
    smallest = perturbed[is_test].groupby("investor_id")["dollar_holding"].idxmin()
    perturbed = perturbed.drop(index=smallest)
    firms = np.sort(holdings["permco"].unique())
    added = []
    for investor in test_ids:
        held = set(perturbed.loc[perturbed["investor_id"].eq(investor), "permco"])
        free = [a for a in firms if a not in held]
        added.append((QUARTER, investor, free[0], 1.0))
    added = pd.DataFrame(
        added, columns=["quarter", "investor_id", "permco", "dollar_holding"]
    )
    perturbed = pd.concat([perturbed, added], ignore_index=True)
    perturbed["quarter"] = perturbed["quarter"].astype(holdings["quarter"].dtype)
    perturbed["log_h"] = np.log(perturbed["dollar_holding"])

    new_tables, _ = evaluate(
        perturbed, firm_quarterly, placebo, CANARY_MODELS, log=_quiet
    )
    pd.testing.assert_frame_equal(new_tables["split"], tables["split"])
    pd.testing.assert_frame_equal(new_tables["alpha_cv"], tables["alpha_cv"])
    assert set(tables["embeddings"]) == {"rs_binary", "rs_ranks", "rs_l_0", "rs_l_min"}
    for model, table in tables["embeddings"].items():
        pd.testing.assert_frame_equal(new_tables["embeddings"][model], table)
    assert not tables["cases"].equals(new_tables["cases"])  # the cases did change


def test_rs_estimation_never_sees_a_test_investor(synthetic_run, monkeypatch):
    holdings, firm_quarterly, placebo, tables, _ = synthetic_run
    test_ids = set(tables["split"].query("split == 'test'")["investor_id"])
    seen = {}
    original = mp.build_matrix

    def spy(sample, variant):
        seen[variant] = set(sample["investor_id"])
        return original(sample, variant)

    monkeypatch.setattr(mp, "build_matrix", spy)
    models = {v: (3,) for v in mp.RS_VARIANTS}
    evaluate(holdings, firm_quarterly, placebo, models, log=_quiet)
    assert set(seen) == set(mp.RS_VARIANTS)
    assert all(ids and not (ids & test_ids) for ids in seen.values())


def test_popularity_counts_training_holders_only(synthetic_run):
    holdings, *_, tables, _ = synthetic_run
    firms = np.sort(holdings["permco"].unique())
    train = holdings[~holdings["investor_id"].isin(tables["cases"]["investor_id"])]
    cases, context = make_cases(holdings, tables["split"], firms)
    case_set = CaseSet(cases, context, len(firms))
    counts = train.groupby("permco").size().reindex(firms).to_numpy()
    scores = np.broadcast_to(np.log(counts), (case_set.n, len(firms)))
    expected = mp_score(log_probabilities(scores, case_set), case_set.log_uniform)
    row = tables["results"].query("model == 'popularity'")
    assert row["mp"].item() == pytest.approx(expected)


def test_leaky_columns_are_ignored(synthetic_run, monkeypatch):
    holdings, firm_quarterly, placebo, tables, _ = synthetic_run
    poisoned = holdings.assign(
        portfolio_weight=np.random.default_rng(0).random(len(holdings)),
        ownership_share=1.0,
    )
    columns = []
    original = mp.build_matrix

    def spy(sample, variant):
        columns.append(set(sample.columns))
        return original(sample, variant)

    monkeypatch.setattr(mp, "build_matrix", spy)
    models = {m: SYNTHETIC_MODELS[m] for m in ("placebo", "beta", "chars", "rs_binary")}
    new_tables, _ = evaluate(poisoned, firm_quarterly, placebo, models, log=_quiet)
    assert columns and all(c <= set(mp.HOLDINGS_COLUMNS) for c in columns)
    old = tables["results"].set_index(["model", "n_dimensions"])["mp"]
    new = new_tables["results"].set_index(["model", "n_dimensions"])["mp"]
    for key in new.index:
        assert new[key] == old[key]


def test_diagnostics_are_reported_but_not_primary(synthetic_run):
    holdings, *_, tables, checks = synthetic_run
    results = tables["results"].set_index(["model", "n_dimensions"])
    assert results.loc[("popularity", 0), "status"] == "diagnostic"
    assert results.loc[("popularity", 0), "size"] == "diagnostic"
    assert np.isfinite(results.loc[("rs_binary", 6), "mp_delta_colmean"])
    assert np.isfinite(results.loc[("rs_l_min", 6), "mp_ols"])
    assert np.isnan(results.loc[("rs_l_min", 16), "mp_ols"])
    # The oracle logit scale is fitted on the test cases, so it cannot score lower.
    scored = results[results["status"].eq("estimated")]
    assert (scored["mp_tau_oracle"] >= scored["mp"] - 1e-9).all()
    # Eq. (19) as printed, from the saved sums and context sizes.
    n_context = tables["cases"]["n_context"].to_numpy()
    for _, row in scored.iterrows():
        printed = row["sum_log_p"] / -np.log(n_context).sum() - 1
        assert row["mp_eq19_printed"] == pytest.approx(printed)
    assert "placebo_alpha_on_grid_edge" in checks


def test_delta_diagnostic_is_not_reported_for_rs_l_0(synthetic_run):
    """The RS-L-0 matrix is demeaned by firm: its column means, delta, are 0."""
    holdings, firm_quarterly, placebo, *_ = synthetic_run
    firms = np.sort(holdings["permco"].unique())
    _, delta = rs_asset_embeddings(holdings, "rs_l_0", firms, 3)
    np.testing.assert_allclose(delta, 0, atol=1e-12)
    tables, _ = evaluate(
        holdings, firm_quarterly, placebo, {"rs_l_0": (3,)}, log=_quiet
    )
    assert tables["results"].query("model == 'rs_l_0'")["mp_delta_colmean"].isna().all()


def test_leakage_diagnostic_uses_the_saved_embeddings(synthetic_run):
    holdings, firm_quarterly, placebo, *_ = synthetic_run
    leaky = _placebo(np.sort(holdings["permco"].unique()), k=6, seed=9)
    tables, _ = evaluate(
        holdings, firm_quarterly, placebo, {"placebo": (6,)}, leaky, _quiet
    )
    row = tables["results"].query("model == 'rs_l_min_all_investors'")
    assert len(row) == 1 and row["embedding_sample"].iloc[0] == "all_investors"


def test_run_writes_every_table_and_the_metadata(tmp_path):
    holdings, firm_quarterly = _market(n_investors=150, seed=3)
    _write_inputs(tmp_path / "data", holdings, firm_quarterly)
    out = tmp_path / "out"
    models = {"placebo": (6,), "chars": (6,), "rs_ranks": (6,)}
    mp.run("2022Q4", tmp_path / "data", out, models=models, log=_quiet)
    for table in mp.TABLES:
        assert (out / table / "2022Q4.parquet").exists()
    assert mp.audit_path("rs_ranks", "2022Q4", out).exists()
    meta = json.loads((out / "metadata" / "2022Q4.json").read_text())
    assert set(meta) >= {"input", "parameters", "checks", "code", "outputs"}
    assert meta["parameters"]["mask_rank"] == MASK_RANK
    assert "leaky" not in meta["input"]
    assert meta["input"]["holdings"]["path"] == "preprocessed/holdings/2022Q4.parquet"
    for name, entry in meta["outputs"].items():
        path = (
            mp.audit_path(name.split("/")[1], "2022Q4", out)
            if "/" in name
            else (mp.output_path(name, "2022Q4", out))
        )
        assert entry["sha256"] == mp.file_sha256(path)


def test_metadata_keeps_the_table_names_under_symlinks(tmp_path):
    """_data/preprocessed and _data/embeddings may be links (shared worktrees)."""
    holdings, firm_quarterly = _market(n_investors=150, seed=3)
    _write_inputs(tmp_path / "real", holdings, firm_quarterly)
    data = tmp_path / "data"
    data.mkdir()
    for folder in ("preprocessed", "embeddings"):
        os.symlink(tmp_path / "real" / folder, data / folder)
    mp.run("2022Q4", data, data / "out", {"placebo": (6,)}, log=_quiet)
    meta = json.loads((data / "out" / "metadata" / "2022Q4.json").read_text())
    assert meta["input"]["holdings"]["path"] == "preprocessed/holdings/2022Q4.parquet"
    assert meta["input"]["placebo"]["path"] == "embeddings/placebo/asset/2022Q4.parquet"


def test_run_raises_after_saving_when_a_check_fails(tmp_path, monkeypatch):
    holdings, firm_quarterly = _market(n_investors=150, seed=3)
    _write_inputs(tmp_path / "data", holdings, firm_quarterly)
    monkeypatch.setattr(mp, "PLACEBO_FAIL", -1.0)
    out = tmp_path / "out"
    with pytest.raises(RuntimeError, match="placebo"), pytest.warns(UserWarning):
        mp.run("2022Q4", tmp_path / "data", out, {"placebo": (6,)}, log=_quiet)
    assert mp.output_path("results", "2022Q4", out).exists()


# ---------------------------------------------------------------- saved outputs


RESULTS = mp.output_path("results", "2022Q4")


@pytest.mark.skipif(not RESULTS.exists(), reason="no saved benchmark results")
def test_saved_results_pass_the_sanity_checks():
    results = pd.read_parquet(RESULTS)
    scored = results[results["status"].eq("estimated")].set_index(
        ["model", "n_dimensions"]
    )
    assert (scored["n_cases"] == 1067).all()
    assert (scored["mp_se"] > 0).all()
    assert (scored.loc["placebo", "mp"].abs() < mp.PLACEBO_FAIL).all()
    assert scored.loc[("beta", 1), "mp"] < scored.loc[("chars", 6), "mp"]
    for model in mp.RS_VARIANTS:
        assert scored.loc[model, "mp"].between(0, 1).all()
    meta = json.loads((RESULTS.parent.parent / "metadata" / "2022Q4.json").read_text())
    assert not meta["checks"]["failures"]
    holdings = mp.input_paths("2022Q4")["holdings"]
    assert meta["input"]["holdings"]["file_sha256"] == mp.file_sha256(holdings)
    for entry in meta["outputs"].values():
        assert entry["sha256"] == mp.file_sha256(mp.DATA_DIR / entry["file"])
