"""Return comovement (RC) benchmark, one return quarter per run (Figure 9).

Retrospective association: quarter labels do not establish public availability.
S12 FDATE is a database vintage, not a verified release date. The run reports
late or missing FDATEs and validates embedding provenance; it does not rebuild
point-in-time embeddings or support a real-time trading claim.

Implements the return comovement benchmark of Gabaix, Koijen, Richmond and
Yogo, Section 4.2 (eqs. 16-17) and Section 7.2, as specified in
design/04_models_and_benchmarks.md ("Return comovement benchmark"). Do firms
that are close in embedding space move together? The asset embeddings of
quarter t - 1 explain the cross section of monthly returns in quarter t.

Steps for one return quarter t, with s = t - 1 the embedding quarter:

    1. Universe: the firms of the preprocessed tables of quarter s (those with
       embeddings and characteristics). Their returns in the three months of t
       come from firm_monthly (layer 2); a firm without a return in a month is
       left out of that month only.
    2. Split the firms once, for every model: 80% train, 20% test
       (train_test_split of the sorted permcos, seed 32800).
    3. Asset embeddings x_a of quarter s, standardized across the universe: the
       saved embeddings of each model (placebo, RS variants, and RS-L and
       Word2Vec when their files exist), Beta (beta_60m) or the six
       characteristics. A model with no saved embeddings is left out, with a
       warning. The embeddings use holdings only, never returns, so estimating
       them on every firm leaks nothing about the test returns.
    4. Eq. (16), month by month: a ridge regression of r_am on [1, x_a] on the
       training firms, intercept delta_m unpenalized.
    5. Ridge penalty: one per model, K and quarter ("in each quarter"), chosen
       by ten-fold cross-validation within the training firms (folds of firms,
       the same in the three months): the alpha of ALPHA_GRID with the highest
       cross-validated R2, the mean over the months of eq. (17) on the
       out-of-fold residuals.
    6. Eq. (17): R2_m = 1 - Var(r_am - beta_m'x_a - delta_m) / Var(r_am) over
       the test firms of month m. RC averages R2_m over the months.

The results also report diagnostics that are not the paper's specification:
the R2 with sums of squares instead of variances (so the error of delta_m
counts) and unpenalized OLS. Every model is scored on the same firms and the
same bootstrap draws of test firms, so the summary's differences table gives
the paired standard error of each difference in RC.

`summarize` pools the quarters: RC over every month of the window, one per
period of the report (PERIODS in settings.py), with the bootstrap and the
paired differences of the pooled score. A return quarter t is in a period if
t - 1 and t both are (in_period_returns): `replication`, return quarters
2005Q2-2022Q4, and `update`, 2023Q2-2025Q4. The quarters run are those of
sample_quarters in one of the periods (benchmark_quarters).

Reads, for return quarter t and embedding quarter s = t - 1:

    DATA_DIR/clean/crsp/firm_monthly.parquet           returns of the months of t
    DATA_DIR/preprocessed/firm_quarterly/<s>.parquet   universe, characteristics
    DATA_DIR/embeddings/{model}/asset/<s>.parquet      placebo and RS variants
    DATA_DIR/embeddings/rs_l_k{K}/asset/<s>.parquet    RS-L, if estimated
    DATA_DIR/embeddings/word2vec_k{K}/asset/<s>.parquet  Word2Vec, if estimated

Writes, in DATA_DIR/benchmarks/return_comovement/, named by return quarter t:

    split/<t>.parquet         permco, split (train, test)
    alpha_cv/<t>.parquet      cross-validated R2 of each model, K and alpha
    monthly/<t>.parquet       R2 of each model, K and month
    predictions/<t>.parquet   return and fitted value of each test firm-month
    bootstrap/<t>.parquet     R2 of each model, K, month and bootstrap draw
    results/<t>.parquet       RC of each model and K in the quarter
    metadata/<t>.json         what the run used and wrote

and, with --summary, summary/{results,differences}.parquet and
summary/metadata.json (Figure 9).

Usage, from the project root:

    uv run python src/benchmarks/return_comovement.py --quarter 2022Q4
    uv run python src/benchmarks/return_comovement.py --summary
"""

import argparse
import hashlib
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
import sklearn
from sklearn.model_selection import train_test_split

from embeddings.make_rs_embeddings import file_sha256, git_state
from settings import PERIODS, config, in_period

DATA_DIR = Path(config("DATA_DIR"))
OUT_DIR = DATA_DIR / "benchmarks" / "return_comovement"
FIRM_MONTHLY = DATA_DIR / "clean" / "crsp" / "firm_monthly.parquet"
TABLES = ("split", "alpha_cv", "monthly", "predictions", "bootstrap", "results")
SUMMARY_TABLES = ("results", "differences")
METADATA = "metadata"

SEED = 32800
TEST_SIZE = 0.2
CV_FOLDS = 10
# Ridge penalty grid, on standardized x with about 1,650 training firms (so the
# diagonal of x'x is about 1,650). The top of the grid shrinks the slopes to
# about 0 (the placebo's choice); no zero, so that OLS stays a diagnostic.
ALPHA_GRID = tuple(float(a) for a in np.logspace(-2, 6, 17))
OLS_ALPHA = 1e-8
N_BOOTSTRAP = 1000

# Dimensions: base = the six characteristics, large = 10 (Section 7.2), and the
# high-dimensional RS-L-Min of Figure 11.
BASE_K = 6
LARGE_K = 10
HIGH_DIMS = (4, 8, 16, 32, 64, 128)

# Characteristics of the RC benchmark (Table 1, Section 7.2), in this order;
# Beta is the first one alone. log_me_be = -log_be_me (log market-to-book).
CHARACTERISTICS = ("beta_60m", "log_me", "log_me_be", "at_gr1", "gp_at", "ret_12_1")
# Appendix D.1.2 winsorizes log B/M, asset growth, profitability and momentum at
# the 1st and 99th percentiles of each cross section; beta and size are not.
WINSORIZED = ("log_me_be", "at_gr1", "gp_at", "ret_12_1")
WINSOR_QUANTILES = (0.01, 0.99)

RS_VARIANTS = ("rs_binary", "rs_ranks", "rs_l_0", "rs_l_min")
# Every model, in the order of Figure 9, with the dimensions it is scored at.
# RS-L-Min is also scored at the dimensions of Figure 11.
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
}
# Models whose embeddings are not nested in K: one saved estimate per K, in
# DATA_DIR/embeddings/{prefix}{K}/ (RS-L: make_rs_l_embeddings.py, branch
# juan/rs-l-embeddings; Word2Vec: no module yet). Until the file of a quarter
# exists, the model is left out of that quarter (no rows) and the run warns.
PER_K = {"rs_l": "rs_l_k", "word2vec": "word2vec_k"}
# Figure 10: each large embedding model together with the six characteristics.
PLUS_CHARS = ("placebo", *RS_VARIANTS, "rs_l", "word2vec")
SPECS = ("embeddings", "plus_chars")

# The placebo has no information about returns: CV shrinks its slopes to about
# 0, which gives an R2 of about 0 under eq. (17). A clearly positive score
# would mean that the test returns reach the fit.
PLACEBO_WARN = 0.005
PLACEBO_FAIL = 0.01


# ---------------------------------------------------------------- quarters


def embedding_quarter(quarter):
    """The quarter s = t - 1 whose embeddings explain the returns of t."""
    return str(pd.Period(quarter, freq="Q") - 1)


def quarter_months(quarter):
    """Month-end dates of the three months of a quarter."""
    period = pd.Period(quarter, freq="Q")
    months = pd.period_range(period.start_time, period.end_time, freq="M")
    return [m.to_timestamp(how="end").normalize() for m in months]


def return_quarters(start, end):
    """Return quarters t with both t - 1 and t inside [start, end]."""
    periods = pd.period_range(start, end, freq="Q")
    inside = [
        p for p in periods if p.start_time >= start and p.end_time.normalize() <= end
    ]
    return [str(p) for p in inside[1:]]


def in_period_returns(quarter, period):
    """Whether return quarter t is in the period (a key of PERIODS).

    The returns of t are explained by the embeddings of t - 1, so both must be
    in the period: the paper's embeddings run from 2005Q1 to 2022Q4, so its
    return quarters run from 2005Q2 to 2022Q4 (Figures 9-11), and those of the
    update from 2023Q2 to 2025Q4.
    """
    t = pd.Period(quarter, freq="Q")
    return in_period(str(t - 1), period) and in_period(str(t), period)


def period_of_returns(quarter):
    """The period of return quarter t, or None if t - 1 and t are not both in
    one period."""
    return next((p for p in PERIODS if in_period_returns(quarter, p)), None)


# ---------------------------------------------------------------- inputs


def load_characteristics(firm_quarterly, firms):
    """Winsorized characteristics of the firms, in CHARACTERISTICS order.

    Raises if a firm or a value is missing.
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
    frame = table.drop_duplicates("permco").set_index("permco")
    if len(frame) != len(table):
        raise ValueError("permco is not unique in the embeddings")
    missing = pd.Index(firms).difference(frame.index)
    if len(missing):
        raise ValueError(f"{len(missing)} firms lack embeddings")
    columns = [f"emb_{k}" for k in range(n_dimensions)]
    absent = [c for c in columns if c not in frame.columns]
    if absent:
        raise ValueError(f"The embeddings have fewer than {n_dimensions} dimensions")
    x = frame.loc[firms, columns].to_numpy(dtype=float)
    if not np.isfinite(x).all():
        raise ValueError("The embeddings have nonfinite values")
    return x


def standardize(x):
    """Each column to mean 0 and variance 1 across the firms of the universe."""
    x = np.asarray(x, dtype=float)
    sd = x.std(axis=0)
    if (sd == 0).any():
        raise ValueError("An embedding dimension is constant across firms")
    return (x - x.mean(axis=0)) / sd


def return_matrix(firm_monthly, firms, quarter):
    """Returns of the firms (rows) in the months of the quarter (columns).

    NaN where a firm has no return in a month.
    """
    months = quarter_months(quarter)
    frame = firm_monthly[firm_monthly["month"].isin(months)]
    if frame.duplicated(["month", "permco"]).any():
        raise ValueError("firm_monthly has duplicate (month, permco)")
    wide = frame.pivot(index="permco", columns="month", values="ret")
    wide = wide.reindex(index=pd.Index(firms), columns=pd.Index(months))
    r = wide.to_numpy(dtype=float)
    if np.isinf(r).any():
        raise ValueError("A return is infinite")
    return r, months


def embedding_path(model, n_dimensions, quarter, data_dir=DATA_DIR):
    """Saved asset embeddings of a holdings-based model for a quarter."""
    name = f"{PER_K[model]}{n_dimensions}" if model in PER_K else model
    return Path(data_dir) / "embeddings" / name / "asset" / f"{quarter}.parquet"


def model_inputs(model, dims, quarter, data_dir=DATA_DIR):
    """{K: path} of the saved embeddings a model needs (none for Beta, Chars)."""
    if model in ("beta", "chars"):
        return {}
    if model in PER_K:
        return {k: embedding_path(model, k, quarter, data_dir) for k in dims}
    return {max(dims): embedding_path(model, max(dims), quarter, data_dir)}


def asset_embeddings(model, dims, firms, chars, tables):
    """{K: standardized x} of a model. tables maps K to its saved asset table."""
    if model == "beta":
        x = {k: chars[:, :1] for k in dims}
    elif model == "chars":
        x = {k: chars for k in dims}
    elif model in PER_K:
        x = {k: load_embeddings(tables[k], firms, k) for k in dims}
    elif model in MODELS:
        full = load_embeddings(tables[max(dims)], firms, max(dims))
        x = {k: full[:, :k] for k in dims}
    else:
        raise ValueError(f"Unknown model {model!r}")
    return {k: standardize(v) for k, v in x.items()}


# ---------------------------------------------------------------- split


def split_firms(firms, quarter, seed=SEED):
    """Assign each firm of the universe to train or test, for every model."""
    firms = np.sort(np.asarray(firms))
    if len(firms) < 20:
        raise ValueError("Too few firms to split")
    _, test = train_test_split(firms, test_size=TEST_SIZE, random_state=seed)
    split = pd.DataFrame({"permco": firms, "split": "train"})
    split.loc[split["permco"].isin(test), "split"] = "test"
    split.insert(0, "quarter", pd.Period(quarter, freq="Q").end_time.normalize())
    split.insert(1, "embedding_quarter", embedding_quarter(quarter))
    return split


def cv_folds(n_train, quarter, n_folds=CV_FOLDS, seed=SEED):
    """Fold of each training firm, the same for every model and month."""
    period = pd.Period(quarter, freq="Q")
    sequence = np.random.SeedSequence(seed, spawn_key=(period.year, period.quarter, 1))
    return np.random.default_rng(sequence).permutation(n_train) % n_folds


def bootstrap_draws(n_test, quarter, n_draws=N_BOOTSTRAP, seed=SEED):
    """Indices of the test-firm bootstrap, the same for every model and month."""
    period = pd.Period(quarter, freq="Q")
    sequence = np.random.SeedSequence(seed, spawn_key=(period.year, period.quarter, 2))
    return np.random.default_rng(sequence).integers(0, n_test, (n_draws, n_test))


# ---------------------------------------------------------------- ridge


def ridge_fit(x, y, alphas):
    """Ridge of y on [1, x], intercept unpenalized, one solution per alpha.

    Returns (slopes, intercepts): slopes K x n_alphas, intercepts n_alphas.
    """
    alphas = np.asarray(alphas, dtype=float)
    if (alphas <= 0).any():
        raise ValueError("The ridge penalty must be positive")
    xm, ym = x.mean(axis=0), y.mean()
    xc = x - xm
    w, u = np.linalg.eigh(xc.T @ xc)
    r = u.T @ (xc.T @ (y - ym))
    slopes = u @ (r[:, None] / (w[:, None] + alphas[None, :]))
    return slopes, ym - xm @ slopes


def r2_var(r, fitted):
    """Eq. (17) for one month: 1 - Var(residual) / Var(return).

    r: returns of the firms (n); fitted: fitted values, n x columns.
    """
    return 1 - np.var(r[:, None] - fitted, axis=0) / np.var(r)


def r2_sse(r, fitted):
    """Diagnostic: 1 - sum of squared residuals / sum of squares around the mean."""
    return 1 - ((r[:, None] - fitted) ** 2).sum(axis=0) / ((r - r.mean()) ** 2).sum()


def cv_r2(x, r, folds, alphas=ALPHA_GRID):
    """Cross-validated eq. (17), by alpha: the mean over months of the R2 of
    the out-of-fold predictions of the training firms.

    x: training firms x K; r: training firms x months (NaN = no return).
    """
    alphas = np.asarray(alphas, dtype=float)
    scores = []
    for j in range(r.shape[1]):
        valid = np.isfinite(r[:, j])
        pred = np.full((len(r), len(alphas)), np.nan)
        for f in np.unique(folds):
            fit = valid & (folds != f)
            out = valid & (folds == f)
            if not out.any():
                continue
            slopes, intercepts = ridge_fit(x[fit], r[fit, j], alphas)
            pred[out] = intercepts[None, :] + x[out] @ slopes
        y = r[valid, j]
        scores.append(1 - np.var(y[:, None] - pred[valid], axis=0) / np.var(y))
    return np.mean(scores, axis=0)


def fit_months(x_train, r_train, x_test, r_test, alpha):
    """Eq. (16) month by month at one alpha. Returns fitted test values (NaN
    where the firm has no return) and the slopes and intercepts of each month.
    """
    fitted = np.full(r_test.shape, np.nan)
    coefs = []
    for j in range(r_train.shape[1]):
        valid = np.isfinite(r_train[:, j])
        slopes, intercepts = ridge_fit(x_train[valid], r_train[valid, j], [alpha])
        has = np.isfinite(r_test[:, j])
        fitted[has, j] = intercepts[0] + x_test[has] @ slopes[:, 0]
        coefs.append((slopes[:, 0], float(intercepts[0])))
    return fitted, coefs


def month_scores(r_test, fitted):
    """Eq. (17) and the SSE diagnostic of each month, over test firms with a
    return."""
    var, sse = [], []
    for j in range(r_test.shape[1]):
        has = np.isfinite(r_test[:, j])
        y, f = r_test[has, j], fitted[has, j]
        var.append(float(r2_var(y, f[:, None])[0]))
        sse.append(float(r2_sse(y, f[:, None])[0]))
    return np.array(var), np.array(sse)


def bootstrap_r2(r_test, fitted, draws):
    """Eq. (17) of each month in each resample of test firms: draws x months.

    A firm drawn twice counts twice; firms without a return in a month drop
    out of that month.
    """
    n = r_test.shape[0]
    counts = np.zeros((len(draws), n))
    np.add.at(counts, (np.repeat(np.arange(len(draws)), n), draws.ravel()), 1)
    out = np.empty((len(draws), r_test.shape[1]))
    for j in range(r_test.shape[1]):
        has = np.isfinite(r_test[:, j])
        w = counts[:, has]
        y = r_test[has, j]
        e = y - fitted[has, j]
        total = w.sum(axis=1)

        def weighted_var(v):
            mean = w @ v / total
            return w @ (v**2) / total - mean**2

        out[:, j] = 1 - weighted_var(e) / weighted_var(y)
    return out


# ---------------------------------------------------------------- scoring


def score_model(model, spec, k, x, data, alphas=ALPHA_GRID):
    """Choose alpha by cross-validation, then score the test firms.

    data holds the split returns, folds and draws of the quarter. Returns the
    result row, the alpha_cv rows, the monthly rows, the predictions and the
    bootstrap R2 (draws x months).
    """
    train, test = data["train"], data["test"]
    x_train, x_test = x[train], x[test]
    r_train, r_test = data["r"][train], data["r"][test]
    cv = cv_r2(x_train, r_train, data["folds"], alphas)
    best = int(np.argmax(cv))
    alpha = float(alphas[best])
    fitted, coefs = fit_months(x_train, r_train, x_test, r_test, alpha)
    r2, r2s = month_scores(r_test, fitted)
    boot = bootstrap_r2(r_test, fitted, data["draws"])
    ols = np.nan
    if x.shape[1] <= LARGE_K + len(CHARACTERISTICS):
        ols_fit, _ = fit_months(x_train, r_train, x_test, r_test, OLS_ALPHA)
        ols = float(month_scores(r_test, ols_fit)[0].mean())
    key = {"model": model, "spec": spec, "n_dimensions": k}
    months = data["months"]
    row = {
        **key,
        "n_regressors": x.shape[1],
        "alpha": alpha,
        "alpha_on_grid_edge": best in (0, len(alphas) - 1),
        "rc": float(r2.mean()),
        "rc_se": float(boot.mean(axis=1).std(ddof=1)),
        "rc_sse": float(r2s.mean()),
        "rc_ols": ols,
        "cv_r2": float(cv[best]),
        "n_months": len(months),
        "n_train_firms": int(np.isfinite(r_train).sum(axis=0).mean()),
        "n_test_firms": int(np.isfinite(r_test).sum(axis=0).mean()),
    }
    cv_table = pd.DataFrame({**key, "alpha": alphas, "cv_r2": cv})
    monthly = pd.DataFrame(
        {
            **key,
            "month": months,
            "r2": r2,
            "r2_sse": r2s,
            "alpha": alpha,
            "n_train_firms": np.isfinite(r_train).sum(axis=0),
            "n_test_firms": np.isfinite(r_test).sum(axis=0),
            "intercept": [c[1] for c in coefs],
        }
    )
    firms = data["firms"][test]
    has = np.isfinite(r_test)
    rows, cols = np.nonzero(has)
    predictions = pd.DataFrame(
        {
            **key,
            "month": np.asarray(months)[cols],
            "permco": firms[rows],
            "ret": r_test[rows, cols],
            "fitted": fitted[rows, cols],
        }
    )
    return row, cv_table, monthly, predictions, boot


def size_of(model, spec, k):
    """Figure 9 bar of a result: base, large, high_dim (Figure 11), or
    plus_chars (Figure 10)."""
    if spec == "plus_chars":
        return "plus_chars"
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


def evaluate(
    quarter, firm_quarterly, firm_monthly, embeddings, models=MODELS, log=print
):
    """Run the benchmark on return quarter t. Returns the tables and the checks.

    firm_quarterly is the preprocessed table of t - 1 (the universe and its
    characteristics); embeddings maps (model, K) to the saved asset table of
    t - 1, as returned by model_inputs (a model whose tables are missing is
    left out, with a warning).
    """
    models = model_dimensions(models)
    firms = np.sort(firm_quarterly["permco"].unique())
    if len(firms) != len(firm_quarterly):
        raise ValueError("permco is not unique in firm_quarterly")
    for model, dims in models.items():
        if max(dims) > len(firms) - 1:
            raise ValueError(f"{model}: K = {max(dims)} for only {len(firms)} firms")
    split = split_firms(firms, quarter)
    is_test = split["split"].eq("test").to_numpy()
    train, test = np.flatnonzero(~is_test), np.flatnonzero(is_test)
    r, months = return_matrix(firm_monthly, firms, quarter)
    data = {
        "firms": firms,
        "train": train,
        "test": test,
        "r": r,
        "months": months,
        "folds": cv_folds(len(train), quarter),
        "draws": bootstrap_draws(len(test), quarter),
    }
    check_inputs(data)
    chars = load_characteristics(firm_quarterly, firms)
    chars_x = standardize(chars)

    rows, cv_tables, monthly, predictions, boots, skipped = [], [], [], [], [], {}
    for model, dims in models.items():
        needed = model_inputs(model, dims, embedding_quarter(quarter))
        tables = {k: embeddings.get((model, k)) for k in needed}
        absent = [k for k, t in tables.items() if t is None]
        if absent:
            skipped[model] = (
                f"no saved embeddings for {embedding_quarter(quarter)} in "
                + ", ".join(
                    f"embeddings/{needed[k].parent.parent.name}/" for k in absent
                )
            )
            log(f"  {LABELS[model]}: skipped ({skipped[model]})")
            continue
        start = time.perf_counter()
        x = asset_embeddings(model, dims, firms, chars, tables)
        runs = [("embeddings", k, x[k]) for k in dims]
        if model in PLUS_CHARS and LARGE_K in dims:
            runs.append(("plus_chars", LARGE_K, np.hstack([x[LARGE_K], chars_x])))
        for spec, k, xk in runs:
            row, cv_table, month_table, pred, boot = score_model(
                model, spec, k, xk, data
            )
            rows.append(row)
            cv_tables.append(cv_table)
            monthly.append(month_table)
            predictions.append(pred)
            boots.append(_boot_table(model, spec, k, boot, months))
        log(
            f"  {LABELS[model]}: "
            + ", ".join(
                f"K={r_['n_dimensions']}"
                + ("+chars" if r_["spec"] == "plus_chars" else "")
                + f" {r_['rc']:.4f}"
                for r_ in rows
                if r_["model"] == model
            )
            + f" ({time.perf_counter() - start:.0f}s)"
        )

    quarter_date = pd.Period(quarter, freq="Q").end_time.normalize()
    results = pd.DataFrame(rows)
    results.insert(0, "quarter", quarter_date)
    results.insert(1, "embedding_quarter", embedding_quarter(quarter))
    results.insert(3, "label", results["model"].map(LABELS))
    results.insert(
        5,
        "size",
        [
            size_of(m, s, k)
            for m, s, k in zip(
                results["model"], results["spec"], results["n_dimensions"]
            )
        ],
    )
    results["status"] = "estimated"
    results["sample_sha256"] = sample_sha256(split, data)
    tables = {
        "split": split,
        "alpha_cv": pd.concat(cv_tables, ignore_index=True).assign(
            quarter=quarter_date
        ),
        "monthly": pd.concat(monthly, ignore_index=True).assign(quarter=quarter_date),
        "predictions": pd.concat(predictions, ignore_index=True).assign(
            quarter=quarter_date
        ),
        "bootstrap": pd.concat(boots, ignore_index=True).assign(quarter=quarter_date),
        "results": results,
    }
    checks = run_checks(results, data, skipped)
    return tables, checks


def _boot_table(model, spec, k, boot, months):
    n_draws, n_months = boot.shape
    return pd.DataFrame(
        {
            "model": model,
            "spec": spec,
            "n_dimensions": k,
            "draw": np.repeat(np.arange(n_draws), n_months),
            "month": np.tile(np.asarray(months), n_draws),
            "r2": boot.ravel(),
        }
    )


def check_inputs(data):
    """Raise unless train and test are disjoint and every month has returns."""
    if np.intersect1d(data["train"], data["test"]).size:
        raise ValueError("A test firm is in the training sample")
    r = data["r"]
    for j, month in enumerate(data["months"]):
        for name in ("train", "test"):
            n = int(np.isfinite(r[data[name], j]).sum())
            if n < 2 * CV_FOLDS:
                raise ValueError(
                    f"Only {n} {name} firms have a return in {month:%Y-%m}: "
                    "is firm_monthly built for this quarter?"
                )


def sample_sha256(split, data):
    """Hash of what every model is scored on: the split and the returns."""
    digest = hashlib.sha256()
    digest.update(
        pd.util.hash_pandas_object(split[["permco", "split"]], index=False).to_numpy()
    )
    digest.update(np.nan_to_num(data["r"], nan=-999.0).tobytes())
    return digest.hexdigest()


def run_checks(results, data, skipped=None):
    """Checks recorded in the metadata. Failures warn; run() raises after saving."""
    r = data["r"]
    checks = {
        "n_firms": len(data["firms"]),
        "n_train_firms": len(data["train"]),
        "n_test_firms": len(data["test"]),
        "months": [f"{m:%Y-%m}" for m in data["months"]],
        "firms_with_return_by_month": [int(n) for n in np.isfinite(r).sum(axis=0)],
        "firms_without_any_return": int((~np.isfinite(r)).all(axis=1).sum()),
        # check_inputs raised otherwise.
        "test_firms_in_training_sample": 0,
        "warnings": [],
        "failures": [],
    }
    scored = results[results["spec"].eq("embeddings")].set_index(
        ["model", "n_dimensions"]
    )
    models = set(scored.index.get_level_values("model"))
    if "placebo" in models:
        worst = float(scored.loc["placebo", "rc"].max())
        checks["placebo_max_rc"] = worst
        checks["placebo_alpha_on_grid_edge"] = bool(
            scored.loc["placebo", "alpha_on_grid_edge"].astype(bool).all()
        )
        if worst > PLACEBO_FAIL:
            checks["failures"].append(f"placebo RC {worst:.4f} > {PLACEBO_FAIL}")
        elif worst > PLACEBO_WARN:
            checks["warnings"].append(f"placebo RC {worst:.4f} > {PLACEBO_WARN}")
    for model, reason in (skipped or {}).items():
        checks["warnings"].append(
            f"{LABELS[model]} not estimated, left out of the results: {reason}"
        )
    checks["skipped"] = dict(skipped or {})
    edges = results[results["alpha_on_grid_edge"].astype(bool)]
    edges = [
        f"{m} K={k}{'+chars' if s == 'plus_chars' else ''}"
        for m, s, k in zip(edges["model"], edges["spec"], edges["n_dimensions"])
        if m != "placebo" or s != "embeddings"
    ]
    if edges:
        checks["warnings"].append(f"alpha on the grid edge: {', '.join(edges)}")
    for message in checks["warnings"] + checks["failures"]:
        warnings.warn(message, stacklevel=2)
    return checks


def output_path(table, quarter, out_dir=OUT_DIR):
    return Path(out_dir) / table / f"{quarter}.parquet"


def summary_path(table, out_dir=OUT_DIR):
    return Path(out_dir) / "summary" / f"{table}.parquet"


def save(tables, quarter, out_dir=OUT_DIR):
    paths = {}
    for name in TABLES:
        path = output_path(name, quarter, out_dir)
        path.parent.mkdir(parents=True, exist_ok=True)
        tables[name].to_parquet(path, index=False)
        paths[name] = path
    return paths


def input_paths(quarter, data_dir=DATA_DIR, models=MODELS):
    """Paths the run of return quarter t reads; saved embeddings by (model, K)."""
    s = embedding_quarter(quarter)
    data_dir = Path(data_dir)
    embeddings = {}
    for model, dims in model_dimensions(models).items():
        for k, path in model_inputs(model, dims, s, data_dir).items():
            embeddings[(model, k)] = path
    return {
        "firm_monthly": data_dir / "clean" / "crsp" / "firm_monthly.parquet",
        "firm_quarterly": data_dir / "preprocessed" / "firm_quarterly" / f"{s}.parquet",
        "holdings": data_dir / "preprocessed" / "holdings" / f"{s}.parquet",
        "investors": data_dir / "preprocessed" / "investors" / f"{s}.parquet",
        "embeddings": embeddings,
    }


def validate_embedding_provenance(inputs, used):
    """Reject saved vectors built from other holdings or modified after creation."""
    holdings_hash = file_sha256(inputs["holdings"])
    metadata = {}
    for key, path in used.items():
        meta_path = path.parent.parent / "metadata" / (path.stem + ".json")
        if not meta_path.is_file():
            raise FileNotFoundError(f"{key}: missing embedding metadata: {meta_path}")
        meta = json.loads(meta_path.read_text())

        def required_hash(parts):
            value = meta
            for part in parts:
                if not isinstance(value, dict) or part not in value:
                    raise ValueError(
                        f"{key}: metadata has no {'.'.join(parts)}; rebuild embeddings"
                    )
                value = value[part]
            if not isinstance(value, str) or not value.strip():
                raise ValueError(
                    f"{key}: metadata has invalid {'.'.join(parts)}; rebuild embeddings"
                )
            return value

        if required_hash(("input", "file_sha256")) != holdings_hash:
            raise ValueError(f"{key}: stale holdings input; rebuild embeddings")
        if required_hash(("outputs", "asset", "sha256")) != file_sha256(path):
            raise ValueError(f"{key}: asset output hash mismatch; rebuild embeddings")
        metadata[key] = meta_path
    return metadata


VINTAGE_WARNING_THRESHOLD = 0.01


def vintage_warning(vintage, threshold=VINTAGE_WARNING_THRESHOLD):
    """Return a warning for unavailable dates or more than 1% late vintages.

    The threshold controls noise, not whether the sample is point-in-time.
    """
    if vintage["status"] != "available":
        return f"Holdings vintage diagnostic unavailable: {vintage}"
    if vintage["missing_fdate"]:
        return f"Holdings vintage dates missing: {vintage}"
    n = vintage["n_investors"]
    if not n:
        return "Holdings vintage diagnostic has no retained investors"
    if vintage["after_return_quarter"] / n > threshold:
        return (
            f"Holdings vintage after return quarter exceeds {threshold:.0%}: {vintage}"
        )
    return None


def vintage_diagnostic(quarter, holdings_path, investors_path):
    """Count retained funds with later TYPE vintage dates; not a release-date test."""
    if not Path(investors_path).is_file():
        return {"status": "unavailable", "reason": "investors table missing"}
    ids = pd.read_parquet(holdings_path, columns=["investor_id"])[
        "investor_id"
    ].unique()
    inv = pd.read_parquet(investors_path, columns=["investor_id", "fdate"])
    if inv["investor_id"].duplicated().any():
        raise ValueError("Duplicate S12 investor IDs in vintage diagnostic")
    inv = inv.set_index("investor_id").reindex(ids)
    dates = pd.to_datetime(inv["fdate"], errors="coerce")
    end = pd.Period(embedding_quarter(quarter), freq="Q").end_time.normalize()
    return {
        "status": "available",
        "n_investors": len(ids),
        "missing_fdate": int(dates.isna().sum()),
        "after_embedding_quarter": int((dates > end).sum()),
        "after_return_quarter": int(
            (dates > pd.Period(quarter, freq="Q").end_time.normalize()).sum()
        ),
        "note": "FDATE is a database vintage, not verified public availability; "
        "this is retrospective, not point-in-time validation.",
    }


def _shown(path, data_dir):
    # Relative to data_dir without resolving symlinks (_data/preprocessed and
    # _data/embeddings may be links), so every input keeps its table name.
    try:
        relative = os.path.relpath(Path(path).absolute(), Path(data_dir).absolute())
    except ValueError:  # another drive on Windows
        return str(Path(path).absolute())
    return Path(relative).as_posix()


def _versions():
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "pyarrow": pyarrow.__version__,
        "scikit-learn": sklearn.__version__,
    }


def run_metadata(
    quarter, inputs, used, paths, checks, models, data_dir, vintage, metadata
):
    return {
        "benchmark": "return_comovement",
        "quarter": quarter,
        "embedding_quarter": embedding_quarter(quarter),
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "input": {
            "firm_monthly": {
                "path": _shown(inputs["firm_monthly"], data_dir),
                "file_sha256": file_sha256(inputs["firm_monthly"]),
            },
            "firm_quarterly": {
                "path": _shown(inputs["firm_quarterly"], data_dir),
                "file_sha256": file_sha256(inputs["firm_quarterly"]),
            },
            "embeddings": {
                f"{m}:{k}": {"path": _shown(p, data_dir), "file_sha256": file_sha256(p)}
                for (m, k), p in used.items()
            },
        },
        "parameters": {
            "seed": SEED,
            "test_size": TEST_SIZE,
            "cv_folds": CV_FOLDS,
            "alpha_grid": list(ALPHA_GRID),
            "alpha_choice": "one per model, K and quarter: highest cross-validated "
            "eq. (17), mean over the months",
            "regression": "ridge of r_am on [1, standardized x], intercept "
            "unpenalized, one regression per month",
            "score": "eq. (17): 1 - Var(residual) / Var(return), test firms, mean "
            "over months",
            "models": {m: list(dims) for m, dims in model_dimensions(models).items()},
            "plus_chars": list(PLUS_CHARS),
            "characteristics": list(CHARACTERISTICS),
            "winsorized": list(WINSORIZED),
            "winsor_quantiles": list(WINSOR_QUANTILES),
            "n_bootstrap": N_BOOTSTRAP,
        },
        "checks": checks,
        "vintage_diagnostic": vintage,
        "embedding_metadata": {
            f"{m}:{k}": {"path": _shown(p, data_dir), "file_sha256": file_sha256(p)}
            for (m, k), p in metadata.items()
        },
        "code": {"script": "src/benchmarks/return_comovement.py", **git_state()},
        "versions": _versions(),
        "outputs": {
            name: {"file": _shown(path, data_dir), "sha256": file_sha256(path)}
            for name, path in paths.items()
        },
    }


def run(quarter, data_dir=DATA_DIR, out_dir=OUT_DIR, models=MODELS, log=print):
    """Run return quarter t, save every table and the metadata, then raise if a
    check failed."""
    inputs = input_paths(quarter, data_dir, models)
    firm_quarterly = pd.read_parquet(inputs["firm_quarterly"])
    expected = pd.Period(embedding_quarter(quarter), freq="Q").end_time.normalize()
    if not (firm_quarterly["quarter"] == expected).all():
        raise ValueError(
            f"firm_quarterly of {embedding_quarter(quarter)} has other dates"
        )
    if not Path(inputs["firm_monthly"]).exists():
        raise FileNotFoundError(
            f"No firm_monthly at {inputs['firm_monthly']}: "
            "run `uv run doit firm_monthly`"
        )
    firm_monthly = pd.read_parquet(inputs["firm_monthly"])
    used = {key: p for key, p in inputs["embeddings"].items() if Path(p).exists()}
    metadata = validate_embedding_provenance(inputs, used)
    vintage = vintage_diagnostic(quarter, inputs["holdings"], inputs["investors"])
    warning = vintage_warning(vintage)
    if warning:
        warnings.warn(f"{warning}; not a point-in-time backtest", stacklevel=2)
    embeddings = {key: pd.read_parquet(p) for key, p in used.items()}
    tables, checks = evaluate(
        quarter, firm_quarterly, firm_monthly, embeddings, models, log
    )
    paths = save(tables, quarter, out_dir)
    meta = run_metadata(
        quarter, inputs, used, paths, checks, models, data_dir, vintage, metadata
    )
    meta_path = Path(out_dir) / METADATA / f"{quarter}.json"
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(meta, indent=2, default=_json_default) + "\n")
    if checks["failures"]:
        raise RuntimeError("Benchmark checks failed: " + "; ".join(checks["failures"]))
    return tables, checks


# ---------------------------------------------------------------- summary


KEY = ["model", "spec", "n_dimensions"]


def summarize_window(monthly, bootstrap, quarters):
    """RC of every result over the months of the quarters, with paired SEs.

    Only results scored in every quarter are kept (the others are returned in
    `incomplete`), so every result averages the same months and the bootstrap
    draws pair up. Returns (results, differences, incomplete).
    """
    quarters = sorted(quarters)
    dates = [pd.Period(q, freq="Q").end_time.normalize() for q in quarters]
    monthly = monthly[monthly["quarter"].isin(dates)]
    coverage = monthly.groupby(KEY)["quarter"].nunique()
    complete = coverage[coverage.eq(len(quarters))].index
    incomplete = sorted(set(coverage.index) - set(complete))
    monthly = monthly.set_index(KEY).loc[complete].reset_index()
    boot = bootstrap[bootstrap["quarter"].isin(dates)].set_index(KEY)
    boot = boot.loc[boot.index.isin(complete)].reset_index()

    grouped = monthly.groupby(KEY)
    results = grouped.agg(
        rc=("r2", "mean"),
        rc_sse=("r2_sse", "mean"),
        n_months=("r2", "size"),
        rc_month_sd=("r2", "std"),
        n_test_firms=("n_test_firms", "mean"),
    ).reset_index()
    results["rc_se_months"] = results["rc_month_sd"] / np.sqrt(results["n_months"])
    # The bootstrap RC of a draw is the mean of its R2 over every month.
    pooled = boot.groupby(KEY + ["draw"])["r2"].mean().unstack("draw")
    results = results.merge(
        pooled.std(axis=1, ddof=1).rename("rc_se").reset_index(), on=KEY
    )
    alpha = monthly.groupby(KEY)["alpha"].median().rename("alpha_median")
    results = results.merge(alpha.reset_index(), on=KEY)
    order = {m: i for i, m in enumerate(MODELS)}
    results = results.sort_values(
        ["spec", "model", "n_dimensions"],
        key=lambda c: c.map(order) if c.name == "model" else c,
    ).reset_index(drop=True)
    results.insert(1, "label", results["model"].map(LABELS))
    results.insert(
        3,
        "size",
        [
            size_of(m, s, k)
            for m, s, k in zip(
                results["model"], results["spec"], results["n_dimensions"]
            )
        ],
    )
    results["first_quarter"] = quarters[0]
    results["last_quarter"] = quarters[-1]
    results["n_quarters"] = len(quarters)

    keys = [tuple(k) for k in results[KEY].to_numpy()]
    point = dict(zip(keys, results["rc"]))
    rows = []
    for i, a in enumerate(keys):
        for b in keys[i + 1 :]:
            diff = point[a] - point[b]
            se = float((pooled.loc[a] - pooled.loc[b]).std(ddof=1))
            rows.append(
                {
                    "model_a": a[0],
                    "spec_a": a[1],
                    "n_dimensions_a": a[2],
                    "model_b": b[0],
                    "spec_b": b[1],
                    "n_dimensions_b": b[2],
                    "rc_diff": diff,
                    "rc_diff_se": se,
                    "z": diff / se if se > 0 else np.nan,
                }
            )
    differences = pd.DataFrame(rows)
    return results, differences, incomplete


def sample_quarters():
    """Return quarters of the sample period: t - 1 and t both inside it."""
    return return_quarters(
        pd.Timestamp(config("START_DATE")), pd.Timestamp(config("END_DATE"))
    )


def benchmark_quarters():
    """The return quarters the benchmark runs: those of the sample in a period
    of the report (period_of_returns). Not scored: the first quarter of the
    update, 2023Q1, whose embeddings (2022Q4) are in the replication."""
    return [q for q in sample_quarters() if period_of_returns(q) is not None]


def summarize(quarters=None, out_dir=OUT_DIR, log=print):
    """Pool the saved quarters into the summary tables (Figure 9).

    One window per period (PERIODS): the return quarters given (default:
    benchmark_quarters) that are in the period (in_period_returns). A window
    with no quarter is skipped. Raises if a quarter has no saved results.
    """
    quarters = sorted(quarters if quarters is not None else benchmark_quarters())
    if not quarters:
        raise ValueError("No return quarter to summarize")
    missing = [q for q in quarters if not output_path("monthly", q, out_dir).exists()]
    if missing:
        raise FileNotFoundError(
            f"No return comovement results for {', '.join(missing)} in {out_dir}: "
            "run `uv run doit return_comovement`"
        )
    monthly = pd.concat(
        [pd.read_parquet(output_path("monthly", q, out_dir)) for q in quarters],
        ignore_index=True,
    )
    bootstrap = pd.concat(
        [pd.read_parquet(output_path("bootstrap", q, out_dir)) for q in quarters],
        ignore_index=True,
    )
    windows = {p: [q for q in quarters if in_period_returns(q, p)] for p in PERIODS}
    results, differences, notes = [], [], {}
    for window, qs in windows.items():
        if not qs:
            notes[window] = "no scored quarter in the window"
            continue
        res, diff, incomplete = summarize_window(monthly, bootstrap, qs)
        results.append(res.assign(window=window))
        differences.append(diff.assign(window=window))
        if incomplete:
            message = f"{window}: left out, not scored in every quarter: " + ", ".join(
                f"{m} {s} K={k}" for m, s, k in incomplete
            )
            notes[window] = message
            warnings.warn(message, stacklevel=2)
        log(f"  {window}: {qs[0]} to {qs[-1]}, {len(qs)} quarters")
    tables = {
        "results": pd.concat(results, ignore_index=True),
        "differences": pd.concat(differences, ignore_index=True),
    }
    paths = {}
    for name in SUMMARY_TABLES:
        path = summary_path(name, out_dir)
        path.parent.mkdir(parents=True, exist_ok=True)
        tables[name].to_parquet(path, index=False)
        paths[name] = path
    meta = {
        "benchmark": "return_comovement",
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "quarters": quarters,
        "windows": windows,
        "periods": {p: list(PERIODS[p]["quarters"]) for p in PERIODS},
        "notes": notes,
        "inputs": {
            q: {
                t: file_sha256(output_path(t, q, out_dir))
                for t in ("monthly", "bootstrap")
            }
            for q in quarters
        },
        "code": {"script": "src/benchmarks/return_comovement.py", **git_state()},
        "versions": _versions(),
        "outputs": {
            name: {"file": _shown(path, out_dir), "sha256": file_sha256(path)}
            for name, path in paths.items()
        },
    }
    meta_path = Path(out_dir) / "summary" / "metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2, default=_json_default) + "\n")
    return tables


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
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--quarter", help="return quarter t, such as 2022Q4")
    group.add_argument(
        "--summary", action="store_true", help="pool the saved quarters (Figure 9)"
    )
    parser.add_argument(
        "--quarters",
        nargs="+",
        help="with --summary: the return quarters to pool (default: the sample's)",
    )
    parser.add_argument(
        "--models", nargs="+", choices=list(MODELS), default=list(MODELS)
    )
    args = parser.parse_args()
    if args.quarters and not args.summary:
        parser.error("--quarters goes with --summary")

    start = time.perf_counter()
    columns = ["label", "spec", "n_dimensions", "rc", "rc_se", "alpha", "rc_sse"]
    if args.summary:
        print("Return comovement benchmark, summary")
        tables = summarize(args.quarters)
        results = tables["results"]
        columns = [
            "window",
            "label",
            "spec",
            "n_dimensions",
            "rc",
            "rc_se",
            "rc_se_months",
        ]
    else:
        print(
            f"Return comovement benchmark, returns {args.quarter}, embeddings "
            f"{embedding_quarter(args.quarter)}"
        )
        tables, checks = run(args.quarter, models=args.models)
        results = tables["results"]
        for message in checks["warnings"]:
            print(f"warning: {message}")
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(
            results[[c for c in columns if c in results]]
            .round(4)
            .to_string(index=False)
        )
    print(f"{time.perf_counter() - start:.0f}s")
