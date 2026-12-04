"""Managed portfolio (MP) benchmark on one cross section (Figures 12 and 13).

Implements the managed portfolio benchmark of Gabaix, Koijen, Richmond and Yogo,
Section 4.3 (eqs. 18-19) and Section 7.3, as specified in
design/04_models_and_benchmarks.md ("Managed portfolio benchmark"). Each model
must predict the second largest position of an investor it has never seen, from
the investor's other positions.

Steps for one quarter:

    1. Split the investors once, for every model: 90% train, 10% test
       (train_test_split of the sorted ids, seed 32800: the pilot's split).
    2. Mask the second largest position (dollar_holding, ties by ascending
       permco) of every test investor. The model sees the other positions (the
       context) and their log dollar holdings, nothing else.
    3. Asset embeddings x_a of each model, estimated without the test
       investors: the recommender systems (PCA, make_rs_embeddings.py) on the
       training investors only, and so are RS-L and Word2Vec, by their own
       modules (ESTIMATORS), when they are on this branch; a model whose module
       is missing is left out, with a warning. The characteristics and the
       placebo use no holdings. Every x_a is standardized across firms.
    4. Investor embedding of a test investor, eq. (6) on its context: a ridge
       regression of log dollar holdings on [1, x_a] over the held positions,
       lambda_i = argmin sum_a (h_ia - c_i - lambda'x_a)^2 + alpha |lambda|^2.
       The same estimator for every model, so models differ only in x_a.
    5. alpha: ten-fold cross-validation of that regression on training
       investors (held-out positions, pooled squared error), as the paper does
       for the ridge regressions of the other two benchmarks.
    6. Eq. (18): Pr(masked = a) = softmax of lambda_i'x_a over the candidates,
       every firm of the quarter except the context (so the target is one).
       The logit scale is 1 (eq. 6 is in log dollars); c_i cancels, and there is
       no asset fixed effect delta_a (see the design doc for why).
    7. Eq. (19), with the sign of the authors' 2024 draft:
       MP = 1 - sum_i ln Pr(target_i) / sum_i ln(1 / C_i), C_i = candidates,
       0 for a uniform guess and 1 for a perfect one.

The results also report diagnostics that are not the paper's specification:
unpenalized OLS, an asset fixed effect added to the RS scores, the logit scale
that best fits the test cases (an oracle), eq. (19) as printed, popularity
alone, and RS-L-Min with the saved all-investor embeddings (a leakage check).
Every model is scored on the same cases and the same bootstrap draws, so the
differences table gives the paired standard error of each difference in MP.

The split, the masking and the scorer follow the pilot of Shuxin Zhang
(origin/shuxin/managed-portfolio-benchmark, src/valuation/managed_portfolio.py),
including the 2024-draft form of eq. (19) that her notes document.

Reads, for the quarter:

    DATA_DIR/preprocessed/holdings/YYYYQn.parquet
    DATA_DIR/preprocessed/firm_quarterly/YYYYQn.parquet
    DATA_DIR/embeddings/placebo/asset/YYYYQn.parquet
    DATA_DIR/embeddings/rs_l_min/asset/YYYYQn.parquet  (leakage diagnostic only)

Writes, in DATA_DIR/benchmarks/managed_portfolio/:

    split/YYYYQn.parquet         investor_id, split (train, test)
    cases/YYYYQn.parquet         the masked case of each test investor
    alpha_cv/YYYYQn.parquet      cross-validated error of each model, K and alpha
    case_scores/YYYYQn.parquet   log probability of each test target, by model
    results/YYYYQn.parquet       MP of each model and dimension (Figures 12, 13)
    differences/YYYYQn.parquet   MP differences of every pair, paired bootstrap SE
    embeddings/{model}/asset/YYYYQn.parquet  train-only RS embeddings at the
                                 largest K of the model (audit)
    metadata/YYYYQn.json         what the run used and wrote

Usage, from the project root:

    uv run python src/benchmarks/managed_portfolio.py --quarter 2022Q4
"""

import argparse
import hashlib
import importlib
import importlib.util
import json
import os
import platform
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import pyarrow
import scipy
import sklearn
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

from embeddings.make_rs_embeddings import (
    BLAS_THREADS,
    build_matrix,
    content_sha256,
    embedding_table,
    file_sha256,
    git_state,
    pca_embeddings,
)
from settings import PAPER_CROSS_SECTION_QUARTER, config

DATA_DIR = Path(config("DATA_DIR"))
OUT_DIR = DATA_DIR / "benchmarks" / "managed_portfolio"
TABLES = ("split", "cases", "alpha_cv", "case_scores", "results", "differences")
METADATA = "metadata"

# The split of the pilot: 10% of the sorted investor ids, seed 32800.
SEED = 32800
TEST_SIZE = 0.1
# k = 2 in Section 4.3: the second largest position is masked.
MASK_RANK = 2

# Dimensions: base = the six characteristics, large = 10 (Section 7.3), and the
# high-dimensional RS-L-Min of Figure 13.
BASE_K = 6
LARGE_K = 10
HIGH_DIMS = (4, 8, 16, 32, 64, 128)

# Ridge penalty of the fold-in, chosen by CV_FOLDS-fold cross-validation over
# the held positions of CV_INVESTORS training investors. No zero: with K + 1
# parameters and as few as 19 positions the regression can be singular.
ALPHA_GRID = tuple(float(a) for a in np.logspace(-2, 5, 15))
CV_FOLDS = 10
CV_INVESTORS = 2000
# Unpenalized OLS, reported as a diagnostic where it is well posed (K <= 10).
OLS_ALPHA = 1e-8
# Bounds of log(tau) for the oracle logit scale (diagnostic).
LOG_TAU_BOUNDS = (-5.0, 5.0)
N_BOOTSTRAP = 1000

# Characteristics of the MP benchmark (Table 1, Section 7.3), in this order;
# Beta is the first one alone. log_me_be = -log_be_me (log market-to-book).
CHARACTERISTICS = ("beta_60m", "log_me", "log_me_be", "at_gr1", "gp_at", "ret_12_1")
# Appendix D.1.2 winsorizes log B/M, asset growth, profitability and momentum at
# the 1st and 99th percentiles; beta and size are not winsorized.
WINSORIZED = ("log_me_be", "at_gr1", "gp_at", "ret_12_1")
WINSOR_QUANTILES = (0.01, 0.99)

# The only holdings columns read. portfolio_weight, ownership_share and the like
# are computed with the masked position, so they would leak it.
HOLDINGS_COLUMNS = ["quarter", "investor_id", "permco", "dollar_holding", "log_h"]

RS_VARIANTS = ("rs_binary", "rs_ranks", "rs_l_0", "rs_l_min")
# Every model, in the order of Figure 12, with the dimensions it is scored at.
# RS-L-Min is also scored at the dimensions of Figure 13.
MODELS = {
    "placebo": (BASE_K, LARGE_K),
    "beta": (1,),
    "chars": (len(CHARACTERISTICS),),
    "rs_binary": (BASE_K, LARGE_K),
    "rs_ranks": (BASE_K, LARGE_K),
    "rs_l_0": (BASE_K, LARGE_K),
    "rs_l_min": tuple(sorted({BASE_K, LARGE_K, *HIGH_DIMS})),
    "rs_l": (BASE_K, LARGE_K),
    "word2vec": (BASE_K, LARGE_K),
}
LABELS = {
    "placebo": "Placebo",
    "beta": "Beta",
    "chars": "Chars",
    "rs_binary": "RS-Binary",
    "rs_ranks": "RS-Ranks",
    "rs_l_0": "RS-L-0",
    "rs_l_min": "RS-L-Min",
    "rs_l": "RS-L",
    "word2vec": "Word2Vec",
    "popularity": "Popularity (diagnostic)",
    "rs_l_min_all_investors": "RS-L-Min, all-investor embeddings (diagnostic)",
}
# Models estimated by a module of their own, on the training holdings only:
# the benchmark calls module.estimate_quarter(train, quarter, K, **kwargs), which
# returns ({"asset": table, ...}, metadata). Until a module exists, its model is
# left out of the results (no rows) and the run warns. RS-L is on the branch
# juan/rs-l-embeddings; Word2Vec has no module yet.
ESTIMATORS = {
    "rs_l": {"module": "embeddings.make_rs_l_embeddings", "kwargs": {"min_degree": 1}},
    "word2vec": {"module": "embeddings.make_word2vec_embeddings", "kwargs": {}},
}
# The leakage diagnostic: the saved RS-L-Min embeddings, estimated on every
# investor (test investors and their masked positions included).
LEAKY_MODEL, LEAKY_K = "rs_l_min", BASE_K

# Check of the scorer: the placebo uses no holdings, so it cannot detect leakage,
# and its CV penalty shrinks lambda to about 0. An MP away from 0 means the
# candidates and the held mask disagree (eq. 18 and the uniform benchmark of
# eq. 19 normalize over different sets). Leakage is checked directly: test
# investors must not be in the training or cross-validation samples.
PLACEBO_WARN = 0.01
PLACEBO_FAIL = 0.02


# ---------------------------------------------------------------- inputs


def check_holdings(holdings):
    """Raise unless the holdings are one quarter of unique, positive positions."""
    missing = set(HOLDINGS_COLUMNS) - set(holdings.columns)
    if missing:
        raise ValueError(f"Holdings lack columns: {sorted(missing)}")
    if holdings.empty or holdings[HOLDINGS_COLUMNS].isna().any().any():
        raise ValueError("Holdings are empty or have missing values")
    if holdings["quarter"].nunique() != 1:
        raise ValueError("Holdings must cover exactly one quarter")
    if holdings.duplicated(["investor_id", "permco"]).any():
        raise ValueError("(investor_id, permco) is not unique")
    dollars = holdings["dollar_holding"].to_numpy(dtype=float)
    if not (np.isfinite(dollars).all() and (dollars > 0).all()):
        raise ValueError("dollar_holding must be positive and finite")
    if not np.allclose(holdings["log_h"].to_numpy(dtype=float), np.log(dollars)):
        raise ValueError("log_h is not log(dollar_holding)")
    if holdings.groupby("investor_id").size().min() <= MASK_RANK:
        raise ValueError(f"Every investor needs more than {MASK_RANK} positions")


def load_characteristics(firm_quarterly, firms):
    """Winsorized characteristics of the firms, in CHARACTERISTICS order.

    Firm data only, so using every firm of the quarter leaks nothing about the
    investors. Raises if a firm or a value is missing.
    """
    frame = firm_quarterly.drop_duplicates("permco").set_index("permco")
    missing = pd.Index(firms).difference(frame.index)
    if len(missing):
        raise ValueError(f"{len(missing)} firms lack characteristics: {missing[:5]}")
    frame = frame.loc[firms].copy()
    frame["log_me_be"] = -frame["log_be_me"]
    chars = frame[list(CHARACTERISTICS)].astype(float)
    if chars.isna().any().any():
        raise ValueError("Characteristics have missing values")
    for col in WINSORIZED:
        low, high = chars[col].quantile(WINSOR_QUANTILES)
        chars[col] = chars[col].clip(low, high)
    return chars.to_numpy()


def load_embeddings(table, firms, n_dimensions):
    """First n_dimensions columns of an asset embeddings table, in firm order."""
    frame = table.set_index("permco")
    missing = pd.Index(firms).difference(frame.index)
    if len(missing):
        raise ValueError(f"{len(missing)} firms lack embeddings")
    columns = [f"emb_{k}" for k in range(n_dimensions)]
    return frame.loc[firms, columns].to_numpy(dtype=float)


def standardize(x):
    """Each column to mean 0 and variance 1 across firms."""
    x = np.asarray(x, dtype=float)
    sd = x.std(axis=0)
    if (sd == 0).any():
        raise ValueError("An embedding dimension is constant across firms")
    return (x - x.mean(axis=0)) / sd


# ---------------------------------------------------------------- split and cases


def split_investors(holdings, seed=SEED):
    """Assign each investor to train or test, the same for every model.

    The test investors are those of the pilot's split: train_test_split of the
    sorted investor ids, 10%, seed 32800.
    """
    investors = np.array(sorted(holdings["investor_id"].astype(str).unique()))
    if len(investors) < 10:
        raise ValueError("Too few investors to split")
    _, test = train_test_split(investors, test_size=TEST_SIZE, random_state=seed)
    split = pd.DataFrame({"investor_id": investors, "split": "train"})
    split.loc[split["investor_id"].isin(test), "split"] = "test"
    split.insert(0, "quarter", holdings["quarter"].iloc[0])
    return split


def rank_positions(holdings):
    """Rank of each position within its investor: 1 is the largest dollar holding.

    Ties are broken by ascending permco, so the ranks are deterministic.
    """
    ordered = holdings.sort_values(
        ["investor_id", "dollar_holding", "permco"], ascending=[True, False, True]
    )
    ranks = ordered.groupby("investor_id").cumcount() + 1
    return ranks.reindex(holdings.index)


def make_cases(holdings, split, firms):
    """Masked cases of the test investors.

    Returns the cases (one row per investor: target and counts) and the context
    (every other position, with its log dollar holding). Each case gets its row
    number, and each firm its column number in `firms`.
    """
    test_ids = split.loc[split["split"].eq("test"), "investor_id"]
    frame = holdings[holdings["investor_id"].isin(test_ids)]
    frame = frame[["investor_id", "permco", "dollar_holding", "log_h"]].copy()
    frame["rank"] = rank_positions(frame)
    is_target = frame["rank"].eq(MASK_RANK)

    cases = (
        frame[is_target][["investor_id", "permco", "dollar_holding"]]
        .rename(columns={"permco": "target_permco"})
        .sort_values("investor_id")
        .reset_index(drop=True)
    )
    # A tie at the masked rank: the target's dollar holding equals that of the
    # position ranked just above or below it, so the permco rule decided it.
    neighbors = frame[frame["rank"].isin([MASK_RANK - 1, MASK_RANK + 1])]
    tied = neighbors.merge(cases, on="investor_id")
    tied = tied.loc[
        tied["dollar_holding_x"].eq(tied["dollar_holding_y"]), "investor_id"
    ]
    cases["tie_at_mask"] = cases["investor_id"].isin(tied)
    cases = cases.drop(columns="dollar_holding")
    n_holdings = frame.groupby("investor_id").size()
    cases["n_holdings"] = cases["investor_id"].map(n_holdings).to_numpy()
    cases["n_context"] = cases["n_holdings"] - 1
    cases["n_candidates"] = len(firms) - cases["n_context"]
    cases.insert(0, "quarter", holdings["quarter"].iloc[0])

    context = frame[~is_target][["investor_id", "permco", "log_h"]].copy()
    column = pd.Series(np.arange(len(firms)), index=pd.Index(firms))
    context["col"] = column.reindex(context["permco"]).to_numpy()
    cases["target_col"] = column.reindex(cases["target_permco"]).to_numpy()
    if context["col"].isna().any() or cases["target_col"].isna().any():
        raise ValueError("A position is in a firm outside the universe")
    row = pd.Series(np.arange(len(cases)), index=cases["investor_id"])
    context["row"] = row.reindex(context["investor_id"]).to_numpy()
    context = context.sort_values(["row", "col"]).reset_index(drop=True)
    return cases, context


class CaseSet:
    """The test cases, laid out for the fold-in (positions grouped by case)."""

    def __init__(self, cases, context, n_firms):
        self.cases = cases.reset_index(drop=True)
        rows = context["row"].to_numpy().astype(np.int64)
        order = np.argsort(rows, kind="stable")
        self.cols = context["col"].to_numpy()[order].astype(np.int64)
        self.log_h = context["log_h"].to_numpy(dtype=float)[order]
        counts = np.bincount(rows, minlength=len(cases))
        self.ptr = np.concatenate([[0], np.cumsum(counts)])
        self.target = self.cases["target_col"].to_numpy().astype(np.int64)
        self.n_firms = n_firms
        self.n = len(self.cases)
        if (counts != self.cases["n_context"].to_numpy()).any():
            raise ValueError("Context counts do not match the cases")
        self.held = np.zeros((self.n, n_firms), dtype=bool)
        self.held[np.repeat(np.arange(self.n), counts), self.cols] = True
        if self.held[np.arange(self.n), self.target].any():
            raise ValueError("A target is in its own context")
        self.n_context = counts
        self.log_uniform = -np.log(n_firms - counts)

    def context(self, i):
        lo, hi = self.ptr[i], self.ptr[i + 1]
        return self.cols[lo:hi], self.log_h[lo:hi]


# ---------------------------------------------------------------- embeddings


def holders(sample, firms):
    """Number of investors in the sample holding each firm."""
    return sample.groupby("permco").size().reindex(firms, fill_value=0).to_numpy()


def rs_asset_embeddings(sample, variant, firms, n_dimensions):
    """PCA asset embeddings of one RS variant, estimated on the sample investors.

    Calls build_matrix and pca_embeddings of make_rs_embeddings.py, so the
    estimate is that of the saved embeddings, but on these investors only: the
    centering statistics of the log holdings (medians, winsorizing bounds,
    means) come from the sample. Returns the embeddings and the column means of
    the matrix (its asset fixed effect delta_a). Every firm needs a holder.
    """
    if (holders(sample, firms) == 0).any():
        raise ValueError("A firm has no holder in the estimation sample")
    matrix, _, sample_firms = build_matrix(sample, variant)
    if not np.array_equal(np.asarray(sample_firms), np.asarray(firms)):
        raise ValueError("The estimation sample does not cover the universe")
    assets, _, _ = pca_embeddings(matrix, n_dimensions)
    return assets, matrix.mean(axis=0)


def estimator(model):
    """(module, note): the estimator module of an outside model, or None.

    None, with the reason in note, if the module is not on this branch, fails to
    import (e.g. a missing dependency) or has no estimate_quarter. The model is
    then left out of the results with a warning, and the other models still run.
    """
    name = ESTIMATORS[model]["module"]
    try:
        found = importlib.util.find_spec(name) is not None
    except ModuleNotFoundError:
        found = False
    if not found:
        return None, f"{name} is not installed"
    try:
        module = importlib.import_module(name)
    except ImportError as error:
        return None, f"{name} failed to import: {error}"
    if not hasattr(module, "estimate_quarter"):
        return None, f"{name} has no estimate_quarter"
    return module, f"{name} (train-only estimate)"


def estimated_asset_embeddings(model, module, sample, firms, quarter, n_dimensions):
    """Asset embeddings of an outside model, fitted on the sample investors.

    One fit per K: neither RS-L nor Word2Vec is nested in K.
    """
    kwargs = ESTIMATORS[model]["kwargs"]
    tables, _ = module.estimate_quarter(sample, quarter, n_dimensions, **kwargs)
    return load_embeddings(tables["asset"], firms, n_dimensions)


def asset_embeddings(model, dims, train, firms, quarter, chars, placebo, module=None):
    """Asset embeddings of a model by dimension, without the test investors.

    Returns ({K: x}, delta, full): x standardized; delta the asset fixed effect
    of the RS matrix (None for other models), for a diagnostic; full the
    unstandardized train-only RS embeddings at the largest K, for the audit copy.
    """
    delta, full = None, None
    if model == "placebo":
        x = {k: placebo[:, :k] for k in dims}
    elif model == "beta":
        x = {k: chars[:, :1] for k in dims}
    elif model == "chars":
        x = {k: chars for k in dims}
    elif model in RS_VARIANTS:
        full, delta = rs_asset_embeddings(train, model, firms, max(dims))
        x = {k: full[:, :k] for k in dims}
        if model == "rs_l_0":
            # Its matrix is demeaned by firm over the holders and 0 elsewhere,
            # so the column means are 0 and the diagnostic would add nothing.
            delta = None
    elif model in ESTIMATORS:
        x = {
            k: estimated_asset_embeddings(model, module, train, firms, quarter, k)
            for k in dims
        }
    else:
        raise ValueError(f"Unknown model {model!r}")
    return {k: standardize(v) for k, v in x.items()}, delta, full


# ---------------------------------------------------------------- fold-in


def _ridge(xc, yc, alphas):
    """Ridge slopes of demeaned y on demeaned x, one column per alpha."""
    w, u = np.linalg.eigh(xc.T @ xc)
    r = u.T @ (xc.T @ yc)
    return u @ (r[:, None] / (w[:, None] + alphas[None, :]))


def fold_in(x, case_set, alpha):
    """Scores lambda_i'x_a of every test case and firm, at one ridge penalty.

    lambda_i is the ridge regression of the context log dollar holdings on
    [1, x_a], held positions only, with an unpenalized intercept.
    """
    if alpha <= 0:
        raise ValueError("The ridge penalty must be positive")
    alphas = np.array([alpha], dtype=float)
    scores = np.empty((case_set.n, case_set.n_firms))
    with threadpool_limits(limits=1, user_api="blas"):
        for i in range(case_set.n):
            cols, y = case_set.context(i)
            xi = x[cols]
            lam = _ridge(xi - xi.mean(axis=0), y - y.mean(), alphas)[:, 0]
            scores[i] = x @ lam
    if not np.isfinite(scores).all():
        raise ValueError("The fold-in gave nonfinite scores")
    return scores


def cv_groups(train, firms, quarter, n_investors=CV_INVESTORS, n_folds=CV_FOLDS):
    """Positions of the cross-validation investors, each with its folds.

    A fixed random subsample of the training investors (seeded by quarter);
    each investor's held positions are split at random into n_folds folds.
    """
    period = pd.Period(quarter, freq="Q")
    rng = np.random.default_rng(
        np.random.SeedSequence(SEED, spawn_key=(period.year, period.quarter, 1))
    )
    investors = np.sort(train["investor_id"].unique())
    chosen = rng.choice(investors, min(n_investors, len(investors)), replace=False)
    column = pd.Series(np.arange(len(firms)), index=pd.Index(firms))
    sample = train[train["investor_id"].isin(chosen)].sort_values(
        ["investor_id", "permco"]
    )
    groups = []
    for _, g in sample.groupby("investor_id", sort=True):
        cols = column.reindex(g["permco"]).to_numpy()
        fold = rng.permutation(len(g)) % n_folds
        groups.append((cols, g["log_h"].to_numpy(dtype=float), fold))
    return groups, chosen


def cv_alpha(x, groups, alphas=ALPHA_GRID, n_folds=CV_FOLDS):
    """Pooled held-out squared error of the fold-in regression, by alpha."""
    alphas = np.asarray(alphas, dtype=float)
    sse = np.zeros(len(alphas))
    with threadpool_limits(limits=1, user_api="blas"):
        for cols, y, fold in groups:
            xi = x[cols]
            for f in range(n_folds):
                fit, out = fold != f, fold == f
                if not out.any():
                    continue
                xm, ym = xi[fit].mean(axis=0), y[fit].mean()
                lam = _ridge(xi[fit] - xm, y[fit] - ym, alphas)
                pred = ym + (xi[out] - xm) @ lam
                sse += ((y[out, None] - pred) ** 2).sum(axis=0)
    n = sum(len(y) for _, y, _ in groups)
    return sse / n


# ---------------------------------------------------------------- scores


def log_probabilities(scores, case_set, tau=1.0):
    """Log probability of each case's target, eq. (18) over its candidates."""
    logits = np.where(case_set.held, -np.inf, scores / tau)
    target = logits[np.arange(case_set.n), case_set.target]
    log_p = target - logsumexp(logits, axis=1)
    if not np.isfinite(log_p).all():
        raise ValueError("A target has zero probability")
    return log_p


def mp_score(log_p, log_uniform):
    """Eq. (19), higher is better: 1 - sum ln p / sum ln(1 / C)."""
    return float(1 - np.sum(log_p) / np.sum(log_uniform))


def mp_printed(log_p, n_context):
    """Eq. (19) as printed: sum ln p / (-sum ln |A_i(k)|) - 1 (diagnostic)."""
    return float(np.sum(log_p) / -np.sum(np.log(n_context)) - 1)


def bootstrap_draws(n_cases, quarter, n_draws=N_BOOTSTRAP, seed=SEED):
    """Indices of the investor bootstrap, the same for every model (paired)."""
    period = pd.Period(quarter, freq="Q")
    sequence = np.random.SeedSequence(seed, spawn_key=(period.year, period.quarter))
    return np.random.default_rng(sequence).integers(0, n_cases, (n_draws, n_cases))


def bootstrap_mp(log_p, log_uniform, draws):
    """MP of each investor resample (one per row of draws)."""
    return 1 - log_p[draws].sum(axis=1) / log_uniform[draws].sum(axis=1)


def bootstrap_se(log_p, log_uniform, draws):
    """Standard error of MP across investor resamples."""
    return float(bootstrap_mp(log_p, log_uniform, draws).std(ddof=1))


def paired_differences(log_ps, case_set, draws):
    """MP difference of every pair of results, with its paired bootstrap SE.

    log_ps maps (model, K) to the test log probabilities, in result order. The
    models are scored on the same cases and draws, so the SE of a difference is
    that of the per-draw differences: much smaller than the SEs of the two MPs,
    because the case-level errors are correlated across models.
    """
    keys = list(log_ps)
    point = {key: mp_score(lp, case_set.log_uniform) for key, lp in log_ps.items()}
    boot = {
        key: bootstrap_mp(lp, case_set.log_uniform, draws) for key, lp in log_ps.items()
    }
    rows = []
    for i, a in enumerate(keys):
        for b in keys[i + 1 :]:
            diff = point[a] - point[b]
            se = float((boot[a] - boot[b]).std(ddof=1))
            rows.append(
                {
                    "model_a": a[0],
                    "n_dimensions_a": a[1],
                    "model_b": b[0],
                    "n_dimensions_b": b[1],
                    "mp_diff": diff,
                    "mp_diff_se": se,
                    "z": diff / se if se > 0 else np.nan,
                }
            )
    return pd.DataFrame(rows)


def fit_tau(scores, case_set):
    """Logit scale maximizing the likelihood of the cases (diagnostic)."""

    def loss(log_tau):
        return -log_probabilities(scores, case_set, np.exp(log_tau)).sum()

    best = minimize_scalar(loss, bounds=LOG_TAU_BOUNDS, method="bounded")
    return float(np.exp(best.x))


def result_stats(log_p, case_set, draws):
    return {
        "mp": mp_score(log_p, case_set.log_uniform),
        "mp_se": bootstrap_se(log_p, case_set.log_uniform, draws),
        "n_cases": len(log_p),
        "sum_log_p": float(np.sum(log_p)),
        "sum_log_uniform": float(np.sum(case_set.log_uniform)),
        "mean_log_p": float(np.mean(log_p)),
        "mean_log_uniform": float(np.mean(case_set.log_uniform)),
        "mp_eq19_printed": mp_printed(log_p, case_set.n_context),
    }


def oracle_tau(scores, case_set):
    tau = fit_tau(scores, case_set)
    log_p = log_probabilities(scores, case_set, tau)
    return {"tau_oracle": tau, "mp_tau_oracle": mp_score(log_p, case_set.log_uniform)}


def score_model(model, k, x, test, groups, draws, delta=None, alphas=ALPHA_GRID):
    """Choose alpha by cross-validation, then score the test cases.

    Returns the result row, the cross-validation rows and the test log
    probabilities.
    """
    cv = cv_alpha(x, groups, alphas)
    best = int(np.argmin(cv))
    alpha = float(alphas[best])
    scores = fold_in(x, test, alpha)
    log_p = log_probabilities(scores, test)
    row = {
        "model": model,
        "n_dimensions": k,
        "alpha": alpha,
        "alpha_on_grid_edge": best in (0, len(alphas) - 1),
        **result_stats(log_p, test, draws),
        **oracle_tau(scores, test),
    }
    if k <= LARGE_K:
        ols = log_probabilities(fold_in(x, test, OLS_ALPHA), test)
        row["mp_ols"] = mp_score(ols, test.log_uniform)
    row["mp_delta_colmean"] = np.nan
    if delta is not None:
        with_delta = log_probabilities(scores + delta[None, :], test)
        row["mp_delta_colmean"] = mp_score(with_delta, test.log_uniform)
    cv_table = pd.DataFrame(
        {"model": model, "n_dimensions": k, "alpha": alphas, "cv_mse": cv}
    )
    return row, cv_table, log_p


def score_popularity(train, firms, test, draws):
    """Diagnostic: log of the number of training holders, no investor model."""
    scores = np.broadcast_to(np.log(holders(train, firms)), (test.n, len(firms)))
    log_p = log_probabilities(scores, test)
    row = {
        "model": "popularity",
        "n_dimensions": 0,
        **result_stats(log_p, test, draws),
        **oracle_tau(scores, test),
    }
    return row, log_p


def size_of(model, k):
    """Figure 12 bar of a result: base, large, or high_dim (Figure 13 only)."""
    if model in ("beta", "chars") or k == BASE_K:
        return "base"
    if k == LARGE_K:
        return "large"
    return "high_dim"


def model_dimensions(models):
    """{model: dimensions} from a mapping, or from a list of names and MODELS."""
    if isinstance(models, dict):
        out = {m: tuple(dims) for m, dims in models.items()}
    else:
        out = {m: MODELS[m] for m in models}
    unknown = set(out) - set(MODELS)
    if unknown:
        raise ValueError(f"Unknown models: {sorted(unknown)}")
    return out


# ---------------------------------------------------------------- run


def evaluate(holdings, firm_quarterly, placebo, models=MODELS, leaky=None, log=print):
    """Run the benchmark on one quarter. Returns the tables and the run checks.

    models maps each model to its dimensions (default MODELS); a list of names
    takes their dimensions from MODELS. leaky is the saved all-investor
    RS-L-Min asset table, for the leakage diagnostic (skipped if None).
    """
    models = model_dimensions(models)
    check_holdings(holdings)
    holdings = holdings[HOLDINGS_COLUMNS].reset_index(drop=True)
    holdings["investor_id"] = holdings["investor_id"].astype(str)
    quarter_date = holdings["quarter"].iloc[0]
    quarter = str(pd.Period(quarter_date, freq="Q"))
    firms = np.sort(holdings["permco"].unique())
    for model, dims in models.items():
        if max(dims) > len(firms) - 1:
            raise ValueError(f"{model}: K = {max(dims)} for only {len(firms)} firms")

    split = split_investors(holdings)
    is_test = holdings["investor_id"].isin(
        split.loc[split["split"].eq("test"), "investor_id"]
    )
    train = holdings[~is_test].reset_index(drop=True)
    cases, context = make_cases(holdings, split, firms)
    test = CaseSet(cases, context, len(firms))
    groups, cv_ids = cv_groups(train, firms, quarter)
    draws = bootstrap_draws(test.n, quarter)
    check_disjoint(train, cases, cv_ids)

    chars = load_characteristics(firm_quarterly, firms)
    placebo_x = load_embeddings(placebo, firms, max(MODELS["placebo"]))
    found = {m: estimator(m) for m in ESTIMATORS if m in models}

    rows, cv_tables, scores, audit, log_ps = [], [], [], {}, {}
    for model, dims in models.items():
        module, note = found.get(model, (None, None))
        if model in ESTIMATORS and module is None:
            # No rows: Figure 12 then leaves the model out. run_checks warns.
            log(f"  {LABELS[model]}: skipped ({note})")
            continue
        start = time.perf_counter()
        x, delta, full = asset_embeddings(
            model, dims, train, firms, quarter, chars, placebo_x, module
        )
        if full is not None:
            audit[model] = embedding_table("permco", firms, full, quarter_date)
        for k in dims:
            row, cv_table, log_p = score_model(
                model, k, x[k], test, groups, draws, delta
            )
            rows.append({**row, "status": "estimated"})
            cv_tables.append(cv_table)
            scores.append(_case_scores(model, k, log_p, test))
            log_ps[(model, k)] = log_p
        log(
            f"  {LABELS[model]}: "
            + ", ".join(
                f"K={r['n_dimensions']} {r['mp']:.3f}"
                for r in rows
                if r["model"] == model
            )
            + f" ({time.perf_counter() - start:.0f}s)"
        )

    row, log_p = score_popularity(train, firms, test, draws)
    rows.append({**row, "status": "diagnostic"})
    scores.append(_case_scores("popularity", 0, log_p, test))
    log_ps[("popularity", 0)] = log_p
    if leaky is not None:
        x = standardize(load_embeddings(leaky, firms, LEAKY_K))
        row, cv_table, log_p = score_model(
            "rs_l_min_all_investors", LEAKY_K, x, test, groups, draws
        )
        rows.append({**row, "status": "diagnostic"})
        log_ps[("rs_l_min_all_investors", LEAKY_K)] = log_p

    results = pd.DataFrame(rows)
    results.insert(0, "quarter", quarter_date)
    results.insert(2, "label", results["model"].map(LABELS))
    results.insert(
        4,
        "size",
        [size_of(m, k) for m, k in zip(results["model"], results["n_dimensions"])],
    )
    results.loc[results["status"].eq("diagnostic"), "size"] = "diagnostic"
    results["embedding_sample"] = results["model"].map(_embedding_sample)
    results["cases_sha256"] = cases_sha256(cases, context)

    tables = {
        "split": split,
        "cases": cases.drop(columns="target_col"),
        "alpha_cv": pd.concat(cv_tables, ignore_index=True).assign(
            quarter=quarter_date
        ),
        "case_scores": pd.concat(scores, ignore_index=True).assign(
            quarter=quarter_date
        ),
        "results": results,
        "differences": paired_differences(log_ps, test, draws).assign(
            quarter=quarter_date
        ),
        "embeddings": audit,
    }
    skipped = {m: note for m, (module, note) in found.items() if module is None}
    checks = run_checks(results, train, firms, test, cases, cv_ids, skipped)
    checks["estimators"] = {m: note for m, (_, note) in found.items()}
    return tables, checks


def check_disjoint(train, cases, cv_ids):
    """Raise unless the test investors are outside the estimation samples."""
    train_ids = set(train["investor_id"])
    if train_ids & set(cases["investor_id"]):
        raise ValueError("A test investor is in the training sample")
    if not set(cv_ids) <= train_ids:
        raise ValueError("A cross-validation investor is not a training investor")


def _embedding_sample(model):
    if model in RS_VARIANTS or model in ESTIMATORS:
        return "train"
    if model == "rs_l_min_all_investors":
        return "all_investors"
    return "none"


def _case_scores(model, k, log_p, case_set):
    return pd.DataFrame(
        {
            "model": model,
            "n_dimensions": k,
            "investor_id": case_set.cases["investor_id"].to_numpy(),
            "log_p": log_p,
            "log_uniform": case_set.log_uniform,
            "n_candidates": case_set.cases["n_candidates"].to_numpy(),
        }
    )


def cases_sha256(cases, context):
    """Hash of the cases every model is scored on: targets and contexts."""
    parts = [
        cases[["investor_id", "target_permco"]].sort_values("investor_id"),
        context[["investor_id", "permco"]].sort_values(["investor_id", "permco"]),
    ]
    digest = hashlib.sha256()
    for part in parts:
        digest.update(pd.util.hash_pandas_object(part, index=False).to_numpy())
    return digest.hexdigest()


def run_checks(results, train, firms, test, cases, cv_ids, skipped=None):
    """Checks recorded in the metadata. Failures warn; run() raises after saving.

    skipped maps each model left out of the results to the reason, for a warning.
    """
    scored = results[results["status"].eq("estimated")].set_index(
        ["model", "n_dimensions"]
    )
    train_holders = holders(train, firms)
    checks = {
        "n_firms": len(firms),
        "n_train_investors": int(train["investor_id"].nunique()),
        "n_test_cases": int(test.n),
        "n_cv_investors": len(cv_ids),
        "mean_candidates": float(cases["n_candidates"].mean()),
        "min_context": int(cases["n_context"].min()),
        "n_ties_at_mask": int(cases["tie_at_mask"].sum()),
        "min_train_holders": int(train_holders.min()),
        "n_firms_below_20_train_holders": int((train_holders < 20).sum()),
        # check_disjoint raised otherwise.
        "test_investors_in_training_sample": 0,
        "warnings": [],
        "failures": [],
    }
    models = set(scored.index.get_level_values("model"))
    if "placebo" in models:
        worst = float(scored.loc["placebo", "mp"].abs().max())
        checks["placebo_max_abs_mp"] = worst
        # Expected: CV shrinks the placebo's lambda to about 0.
        checks["placebo_alpha_on_grid_edge"] = bool(
            scored.loc["placebo", "alpha_on_grid_edge"].astype(bool).all()
        )
        if worst > PLACEBO_FAIL:
            checks["failures"].append(f"placebo |MP| {worst:.4f} > {PLACEBO_FAIL}")
        elif worst > PLACEBO_WARN:
            checks["warnings"].append(f"placebo |MP| {worst:.4f} > {PLACEBO_WARN}")
    for model, reason in (skipped or {}).items():
        checks["warnings"].append(
            f"{LABELS[model]} not estimated, left out of the results: {reason}"
        )
    edges = scored[scored["alpha_on_grid_edge"].astype(bool)]
    edges = [f"{m} K={k}" for m, k in edges.index if m != "placebo"]
    if edges:
        checks["warnings"].append(f"alpha on the grid edge: {', '.join(edges)}")
    if {"beta", "chars"} <= models:
        beta = float(scored.loc["beta", "mp"].iloc[0])
        chars = float(scored.loc["chars", "mp"].iloc[0])
        if beta >= chars:
            checks["warnings"].append("Beta scores at least as high as Chars")
    for message in checks["warnings"] + checks["failures"]:
        warnings.warn(message, stacklevel=2)
    return checks


def output_path(table, quarter, out_dir=OUT_DIR):
    return Path(out_dir) / table / f"{quarter}.parquet"


def audit_path(model, quarter, out_dir=OUT_DIR):
    return Path(out_dir) / "embeddings" / model / "asset" / f"{quarter}.parquet"


def save(tables, quarter, out_dir=OUT_DIR):
    paths = {}
    for name in TABLES:
        path = output_path(name, quarter, out_dir)
        path.parent.mkdir(parents=True, exist_ok=True)
        tables[name].to_parquet(path, index=False)
        paths[name] = path
    for model, table in tables["embeddings"].items():
        path = audit_path(model, quarter, out_dir)
        path.parent.mkdir(parents=True, exist_ok=True)
        table.to_parquet(path, index=False)
        paths[f"embeddings/{model}"] = path
    return paths


def input_paths(quarter, data_dir=DATA_DIR):
    data_dir = Path(data_dir)
    return {
        "holdings": data_dir / "preprocessed" / "holdings" / f"{quarter}.parquet",
        "firm_quarterly": data_dir
        / "preprocessed"
        / "firm_quarterly"
        / f"{quarter}.parquet",
        "placebo": data_dir / "embeddings" / "placebo" / "asset" / f"{quarter}.parquet",
        "leaky": data_dir / "embeddings" / LEAKY_MODEL / "asset" / f"{quarter}.parquet",
    }


def run_metadata(holdings, quarter, inputs, paths, checks, models, data_dir):
    def shown(path):
        # Relative to data_dir without resolving symlinks (_data/preprocessed and
        # _data/embeddings may be links), so every input keeps its table name.
        try:
            relative = os.path.relpath(Path(path).absolute(), Path(data_dir).absolute())
        except ValueError:  # another drive on Windows
            return str(Path(path).absolute())
        return Path(relative).as_posix()

    return {
        "benchmark": "managed_portfolio",
        "quarter": quarter,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "input": {
            "holdings": {
                "path": shown(inputs["holdings"]),
                "file_sha256": file_sha256(inputs["holdings"]),
                "content_sha256": content_sha256(holdings),
                "n_positions": len(holdings),
                "n_investors": int(holdings["investor_id"].nunique()),
                "n_firms": int(holdings["permco"].nunique()),
            },
            **{
                name: {"path": shown(path), "file_sha256": file_sha256(path)}
                for name, path in inputs.items()
                if name != "holdings" and Path(path).exists()
            },
        },
        "parameters": {
            "seed": SEED,
            "test_size": TEST_SIZE,
            "mask_rank": MASK_RANK,
            "tie_rule": "dollar_holding descending, then permco ascending",
            "models": {m: list(dims) for m, dims in model_dimensions(models).items()},
            "fold_in": "ridge of context log_h on [1, standardized x], intercept "
            "unpenalized",
            "alpha_grid": list(ALPHA_GRID),
            "cv_folds": CV_FOLDS,
            "cv_investors": CV_INVESTORS,
            "tau": 1.0,
            "delta_a": 0.0,
            "characteristics": list(CHARACTERISTICS),
            "winsorized": list(WINSORIZED),
            "winsor_quantiles": list(WINSOR_QUANTILES),
            "n_bootstrap": N_BOOTSTRAP,
            "blas_threads": BLAS_THREADS,
            "estimators": ESTIMATORS,
        },
        "checks": checks,
        "code": {"script": "src/benchmarks/managed_portfolio.py", **git_state()},
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "pyarrow": pyarrow.__version__,
            "scipy": scipy.__version__,
            "scikit-learn": sklearn.__version__,
        },
        "outputs": {
            name: {"file": shown(path), "sha256": file_sha256(path)}
            for name, path in paths.items()
        },
    }


def run(
    quarter=PAPER_CROSS_SECTION_QUARTER,
    data_dir=DATA_DIR,
    out_dir=OUT_DIR,
    models=MODELS,
    log=print,
):
    """Run, save every table and the metadata, then raise if a check failed."""
    inputs = input_paths(quarter, data_dir)
    holdings = pd.read_parquet(inputs["holdings"], columns=HOLDINGS_COLUMNS)
    expected = pd.Period(quarter, freq="Q").end_time.normalize()
    if not (holdings["quarter"] == expected).all():
        raise ValueError(f"Holdings file for {quarter} has other quarter dates")
    firm_quarterly = pd.read_parquet(inputs["firm_quarterly"])
    placebo = pd.read_parquet(inputs["placebo"])
    leaky = pd.read_parquet(inputs["leaky"]) if inputs["leaky"].exists() else None
    tables, checks = evaluate(holdings, firm_quarterly, placebo, models, leaky, log)
    paths = save(tables, quarter, out_dir)
    meta = run_metadata(holdings, quarter, inputs, paths, checks, models, data_dir)
    meta_path = Path(out_dir) / METADATA / f"{quarter}.json"
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(meta, indent=2, default=_json_default) + "\n")
    if checks["failures"]:
        raise RuntimeError("Benchmark checks failed: " + "; ".join(checks["failures"]))
    return tables, checks


def _json_default(value):
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    raise TypeError(f"Not JSON serializable: {type(value)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--quarter", default=PAPER_CROSS_SECTION_QUARTER)
    parser.add_argument(
        "--models", nargs="+", choices=list(MODELS), default=list(MODELS)
    )
    args = parser.parse_args()

    start = time.perf_counter()
    print(f"Managed portfolio benchmark, {args.quarter}")
    tables, checks = run(args.quarter, models=args.models)
    results = tables["results"]
    columns = [
        "label",
        "n_dimensions",
        "mp",
        "mp_se",
        "alpha",
        "mp_ols",
        "mp_delta_colmean",
        "mp_tau_oracle",
    ]
    with pd.option_context("display.width", 200):
        print(
            results[[c for c in columns if c in results]]
            .round(4)
            .to_string(index=False)
        )
    print(
        f"{checks['n_test_cases']:,} test cases, mean {checks['mean_candidates']:,.0f} "
        f"candidates, {time.perf_counter() - start:.0f}s"
    )
    for message in checks["warnings"]:
        print(f"warning: {message}")
