"""Estimate RS-L recommender system embeddings by ALS, one quarter and one dimension.

Implements RS-L of Gabaix, Koijen, Richmond and Yogo, Section 3.2 (p. 13):
equation (7) on log dollar holdings, summed over positive positions only (the
intensive margin), estimated by alternating least squares (Appendix B) with the
regularization parameters (eta_lambda, eta_x) chosen by ten-fold
cross-validation. Specified in design/04_application_inputs.md.

The objective is equation (B1) without the target task (phi = 0):

    phi_h * sum_i sum_{a in N_i} (h_ia - lambda_i'x_a - delta_i - delta_a)^2
        + eta_lambda / (I K) * sum_i lambda_i'lambda_i
        + eta_x / (A K) * sum_a x_a'x_a,

with phi_h = 1 / (N_h sigma_h^2), so the first term is the mean squared error
as a share of the variance of h. The fixed effects are not regularized.

Steps for one quarter and one dimension K:

    1. Centered, winsorized log dollar holdings h on the held positions
       (Appendix D.1.3), the same input as RS-L-0 and RS-L-Min.
    2. Initialize at the RS-L-0 estimates (Appendix B): the K-dimensional PCA
       of h with zeros at the positions not held, and its asset fixed effect
       (the column means, zero on the full sample). A truncated SVD of the
       sparse matrix gives the same K dimensions as the full SVD of
       make_rs_embeddings.py.
    3. Iterate the investor step (B4) and the asset step until the objective
       falls by less than TOL (CV_TOL in the cross-validation) in one
       iteration. The asset step solves (B7), summing over the investors that
       hold the firm; (B8) as printed sums over every investor, which does not
       solve (B7). Both steps are a ridge regression per investor or firm,
       compiled with numba and run in parallel over investors or firms; the
       result does not depend on the number of threads.
    4. Choose (eta_lambda, eta_x) by ten-fold cross-validation over the held
       positions, folds stratified by investor, minimizing the mean squared
       error of the held-out h. The fit depends on the two parameters only
       through their product (see choose_eta), so the search is over
       eta_lambda = eta_x = eta on ETA_GRID.
    5. Re-estimate on every held position at the chosen eta, from RS-L-0.
    6. Normalize (Appendix B, step 4): scale and rotate so that x'x / A = I,
       with the investor embeddings' second moments in decreasing order, so
       emb_0 is the most important dimension.
    7. Make the largest asset embedding of each dimension (in absolute value)
       positive, as for the PCA variants.

RS-L is not nested in K: the 4-dimensional model is not the first 4 columns of
the 10-dimensional one. Each K is a separate model, rs_l_k{K}, in the common
output format.

Reads DATA_DIR/preprocessed/holdings/YYYYQn.parquet only. Writes:

    DATA_DIR/embeddings/rs_l_k{K}/asset/YYYYQn.parquet       quarter, permco, emb_*
    DATA_DIR/embeddings/rs_l_k{K}/investor/YYYYQn.parquet    quarter, investor_id, emb_*
    DATA_DIR/embeddings/rs_l_k{K}/metadata/YYYYQn.json       what the run used

Usage, from the project root:

    uv run python src/embeddings/make_rs_l_embeddings.py --quarter 2022Q4 --dimensions 4
"""

import argparse
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numba
import numpy as np
import pandas as pd
import pyarrow
import scipy
import scipy.sparse.linalg as spla
from threadpoolctl import threadpool_limits

from embeddings.make_rs_embeddings import (
    BLAS_THREADS,
    INPUT_COLUMNS,
    MIN_DEGREE,
    WINSOR_QUANTILES,
    centered_log_holdings,
    check_holdings,
    content_sha256,
    embedding_table,
    file_sha256,
    git_state,
)
from settings import config

DATA_DIR = Path(config("DATA_DIR"))
IN_DIR = DATA_DIR / "preprocessed" / "holdings"
OUT_DIR = DATA_DIR / "embeddings"

# Base models of the benchmarks (4 for relative valuation, 6 for return
# comovement and managed portfolios) and the large model (10), Table 1.
DIMENSIONS = (4, 6, 10)
TABLES = ("asset", "investor")
METADATA = "metadata"
N_FOLDS = 10
# eta_lambda = eta_x = eta. No zero: on 2022Q4 with K = 10 the unregularized
# fit has a held-out error 40 times the variance of h (investors keep as few as
# 18 training positions for K + 1 parameters), and it is the slowest to fit.
# 0.01 brackets the minimum: in 2022Q3 with K = 4, 0.03 was the best of a grid
# that started there.
ETA_GRID = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0)
# Convergence: stop when the objective falls by less than this share in one
# iteration. The cross-validation fits use the looser CV_TOL: on 2022Q4 with
# K = 10, 1e-6 instead of 1e-5 moved the held-out errors by at most 0.3% of the
# variance of h, did not change their ranking, and took 2 to 3 times longer.
TOL = 1e-6
CV_TOL = 1e-5
MAX_ITER = 1000
# The ALS kernels are limited by memory, not arithmetic: on a 14-core Apple
# Silicon machine (10 performance, 4 efficiency cores) 10 threads ran an
# iteration in 10.8 ms and 14 threads in 12.9 ms, because the efficiency cores
# hold the others back. A lower NUMBA_NUM_THREADS in the environment still wins.
MAX_NUMBA_THREADS = 10
# Seeds the fold assignment. Change it only on purpose: the chosen eta follows
# from it. The same root as the placebo embeddings.
ROOT_SEED = 32800


def model_name(n_dimensions):
    return f"rs_l_k{n_dimensions}"


def quarter_seed(quarter, root_seed=ROOT_SEED):
    """Seed sequence of one quarter, such as 2022Q4, derived from the root seed."""
    period = pd.Period(quarter, freq="Q")
    return np.random.SeedSequence(root_seed, spawn_key=(period.year, period.quarter))


# ---------------------------------------------------------------- data


def positions(holdings):
    """Held positions as integer indices and centered log holdings.

    Investors and firms are numbered in sorted order. Returns a dict with rows
    (investor index), cols (firm index), h, and the investor and firm labels.
    """
    holdings = holdings.sort_values(["investor_id", "permco"], ignore_index=True)
    rows, investors = pd.factorize(holdings["investor_id"], sort=True)
    cols, firms = pd.factorize(holdings["permco"], sort=True)
    h = centered_log_holdings(holdings).to_numpy(dtype=float)
    return {
        "rows": rows,
        "cols": cols,
        "h": h,
        "investors": investors,
        "firms": firms,
    }


def assign_folds(rows, n_investors, n_folds, seed):
    """Fold of each position, stratified by investor.

    Shuffles each investor's positions and deals them to the folds in turn,
    starting at a random fold, so every investor has about 1/n_folds of its
    positions in each fold and keeps at least (1 - 1/n_folds) of them, rounded
    down, for training. Rows must be sorted.
    """
    rng = np.random.default_rng(seed)
    n = len(rows)
    order = np.lexsort((rng.random(n), rows))
    starts = np.searchsorted(rows[order], np.arange(n_investors))
    rank = np.arange(n) - starts[rows[order]]
    offset = rng.integers(0, n_folds, n_investors)
    folds = np.empty(n, dtype=int)
    folds[order] = (rank + offset[rows[order]]) % n_folds
    return folds


# ---------------------------------------------------------------- estimation


def layout(rows, cols, h, n_investors, n_firms):
    """The positions by investor and by firm, for the numba kernels.

    Built once per estimation sample and shared by the RS-L-0 start and every
    ALS fit on it. Rows must be sorted (as positions() returns them), and every
    investor and firm must have at least one position. Each side is cut into
    blocks of about the same number of positions, so the threads get the same
    work even though firm degrees range from 20 to several thousand.
    """
    rows = np.ascontiguousarray(rows, dtype=np.int64)
    cols = np.ascontiguousarray(cols, dtype=np.int64)
    h = np.ascontiguousarray(h, dtype=float)
    if (np.diff(rows) < 0).any():
        raise ValueError("Positions must be sorted by investor")
    by_investor = np.bincount(rows, minlength=n_investors)
    by_firm = np.bincount(cols, minlength=n_firms)
    if by_investor.min() == 0:
        raise ValueError("Some investors have no positions")
    if by_firm.min() == 0:
        raise ValueError("Some firms have no positions")
    # Stable, so each firm's positions stay in investor order.
    by_firm_order = np.argsort(cols, kind="stable")
    investor_ptr = np.concatenate([[0], np.cumsum(by_investor)])
    firm_ptr = np.concatenate([[0], np.cumsum(by_firm)])
    return {
        "n_investors": n_investors,
        "n_firms": n_firms,
        "rows": rows,
        "h": h,
        "investor_ptr": investor_ptr,
        "investor_firms": cols,
        "investor_blocks": _blocks(investor_ptr),
        "firm_ptr": firm_ptr,
        "firm_investors": rows[by_firm_order],
        "firm_h": h[by_firm_order],
        "firm_blocks": _blocks(firm_ptr),
    }


def _blocks(ptr):
    """Block boundaries (in rows) with about the same number of positions each."""
    n_blocks = 8 * numba.get_num_threads()
    targets = np.linspace(0, ptr[-1], n_blocks + 1)
    bounds = np.searchsorted(ptr, targets)
    return np.unique(np.concatenate([[0], bounds, [len(ptr) - 1]])).astype(np.int64)


@numba.njit(parallel=True, cache=True)
def _csr_matvec(blocks, ptr, idx, values, v, out):
    """out[e] = sum_j values[j] v[idx[j]] over the positions of row e."""
    for c in numba.prange(blocks.size - 1):
        for e in range(blocks[c], blocks[c + 1]):
            acc = 0.0
            for j in range(ptr[e], ptr[e + 1]):
                acc += values[j] * v[idx[j]]
            out[e] = acc


def rs_l_0_init(rows, cols, h, n_investors, n_firms, n_dimensions, lay=None):
    """RS-L-0 estimates on the given positions: the starting point of the ALS.

    The K-dimensional PCA of h with zeros at the positions not given, as in
    make_rs_embeddings.py, but by a truncated SVD (ARPACK) of the sparse matrix
    with its column means removed, never built dense: only K singular vectors
    are needed. The asset fixed effect is the column mean that the PCA removes
    (zero when every held position is given, since h has firm means zero); the
    investor fixed effect is zero.
    """
    if lay is None:
        lay = layout(rows, cols, h, n_investors, n_firms)
    means = np.bincount(lay["investor_firms"], weights=lay["h"], minlength=n_firms)
    means /= n_investors

    def matvec(v):
        out = np.empty(n_investors)
        v = np.ascontiguousarray(v, dtype=float).ravel()
        _csr_matvec(
            lay["investor_blocks"], lay["investor_ptr"], lay["investor_firms"],
            lay["h"], v, out,
        )  # fmt: skip
        return out - means @ v

    def rmatvec(u):
        out = np.empty(n_firms)
        u = np.ascontiguousarray(u, dtype=float).ravel()
        _csr_matvec(
            lay["firm_blocks"], lay["firm_ptr"], lay["firm_investors"],
            lay["firm_h"], u, out,
        )  # fmt: skip
        return out - means * u.sum()

    centered = spla.LinearOperator(
        (n_investors, n_firms), matvec=matvec, rmatvec=rmatvec, dtype=float
    )
    # A fixed start vector makes ARPACK deterministic.
    start = np.ones(min(n_investors, n_firms))
    u, s, vt = spla.svds(centered, k=n_dimensions, v0=start, tol=0)
    order = np.argsort(s)[::-1]
    u, s, vt = u[:, order], s[order], vt[order]
    # Normalization and sign rule of pca_embeddings in make_rs_embeddings.py.
    x = np.sqrt(n_firms) * vt.T
    lam = u * s / np.sqrt(n_firms)
    largest = np.abs(x).argmax(axis=0)
    signs = np.sign(x[largest, np.arange(n_dimensions)])
    return {
        "lam": lam * signs,
        "x": x * signs,
        "delta_i": np.zeros(n_investors),
        "delta_a": means,
    }


@numba.njit(parallel=True, cache=True)
def _ridge_step(
    blocks, ptr, other, h, other_offset, other_emb, ridge, emb_out, offset_out, sse_out
):
    """One half-step of the ALS: a ridge regression for each row of a CSR layout.

    Row e (an investor in step 1, a firm in step 3) has the positions
    ptr[e]:ptr[e + 1]; other[j] is the index of the other side of position j
    (a firm, or an investor). With z = (other_emb[o], 1), it solves

        (sum_j z z' + D(ridge)) b = sum_j z (h[j] - other_offset[o]),

    the first-order condition (B3) or (B7) divided by phi_h, and writes the
    first K elements of b to emb_out[e] and the last, the fixed effect, to
    offset_out[e]. If sse_out has a row per row of the layout, it also writes
    the sum of squared residuals of row e at the new values. Rows are
    independent, so the result does not depend on the number of threads or
    blocks. The (K + 1) x (K + 1) system is solved by Cholesky.
    """
    k = other_emb.shape[1]
    p = k + 1
    with_sse = sse_out.size == ptr.size - 1
    for c in numba.prange(blocks.size - 1):
        g = np.empty((p, p))
        b = np.empty(p)
        y = np.empty(p)
        for e in range(blocks[c], blocks[c + 1]):
            g[:] = 0.0
            b[:] = 0.0
            for j in range(ptr[e], ptr[e + 1]):
                o = other[j]
                r = h[j] - other_offset[o]
                for s in range(k):
                    zs = other_emb[o, s]
                    b[s] += zs * r
                    for t in range(s + 1):
                        g[s, t] += zs * other_emb[o, t]
                    g[k, s] += zs
                b[k] += r
                g[k, k] += 1.0
            for s in range(k):
                g[s, s] += ridge
            # Cholesky factor in the lower triangle of g.
            for s in range(p):
                d = g[s, s]
                for t in range(s):
                    d -= g[s, t] * g[s, t]
                d = np.sqrt(d) if d > 0 else np.nan
                g[s, s] = d
                for u in range(s + 1, p):
                    v = g[u, s]
                    for t in range(s):
                        v -= g[u, t] * g[s, t]
                    g[u, s] = v / d
            for s in range(p):
                v = b[s]
                for t in range(s):
                    v -= g[s, t] * y[t]
                y[s] = v / g[s, s]
            for s in range(p - 1, -1, -1):
                v = y[s]
                for t in range(s + 1, p):
                    v -= g[t, s] * y[t]
                y[s] = v / g[s, s]
            for s in range(k):
                emb_out[e, s] = y[s]
            offset_out[e] = y[k]
            if with_sse:
                acc = 0.0
                for j in range(ptr[e], ptr[e + 1]):
                    o = other[j]
                    pred = other_offset[o] + y[k]
                    for s in range(k):
                        pred += y[s] * other_emb[o, s]
                    r = h[j] - pred
                    acc += r * r
                sse_out[e] = acc


def predict(fit, rows, cols):
    lam, x = fit["lam"], fit["x"]
    return (
        np.einsum("nk,nk->n", lam[rows], x[cols])
        + fit["delta_i"][rows]
        + fit["delta_a"][cols]
    )


def als(
    rows,
    cols,
    h,
    n_investors,
    n_firms,
    init,
    eta_lambda,
    eta_x,
    tol=TOL,
    max_iter=MAX_ITER,
    lay=None,
):
    """Estimate equation (B1) without the target task by alternating least squares.

    Rows must be sorted (as positions() returns them), and every investor and
    firm must have at least one position. lay, from layout(), can be passed to
    reuse it across fits on the same positions. Returns the embeddings, the
    fixed effects, the objective, the number of iterations and whether the
    relative fall in the objective went below tol.
    """
    if lay is None:
        lay = layout(rows, cols, h, n_investors, n_firms)
    h = lay["h"]
    n_dimensions = init["x"].shape[1]
    n = len(h)
    variance = h.var()
    # Dividing the first-order conditions (B3) and (B7) by phi_h turns the
    # penalties eta / (I K) and eta / (A K) into these ridges.
    ridge_lambda = eta_lambda * n * variance / (n_investors * n_dimensions)
    ridge_x = eta_x * n * variance / (n_firms * n_dimensions)

    fit = {name: np.array(value, dtype=float) for name, value in init.items()}
    no_sse = np.empty(0)
    firm_sse = np.empty(n_firms)

    def objective(sse):
        return (
            sse / (n * variance)
            + eta_lambda / (n_investors * n_dimensions) * np.sum(fit["lam"] ** 2)
            + eta_x / (n_firms * n_dimensions) * np.sum(fit["x"] ** 2)
        )

    resid = h - predict(fit, lay["rows"], lay["investor_firms"])
    previous = objective(resid @ resid)
    converged = False
    for iteration in range(1, max_iter + 1):
        # Step 1, (B4): lambda_i and delta_i given x_a and delta_a.
        _ridge_step(
            lay["investor_blocks"], lay["investor_ptr"], lay["investor_firms"], h,
            fit["delta_a"], fit["x"], ridge_lambda, fit["lam"], fit["delta_i"],
            no_sse,
        )  # fmt: skip
        # Step 3, (B8) as implied by (B7): x_a and delta_a given lambda_i and
        # delta_i, summing over the investors that hold a. It also returns the
        # squared residuals of each firm at the new values, for the objective.
        _ridge_step(
            lay["firm_blocks"], lay["firm_ptr"], lay["firm_investors"],
            lay["firm_h"], fit["delta_i"], fit["lam"], ridge_x, fit["x"],
            fit["delta_a"], firm_sse,
        )  # fmt: skip
        current = objective(firm_sse.sum())
        if not np.isfinite(current):
            raise FloatingPointError(
                "ALS diverged: a ridge system was not positive definite"
            )
        if previous - current <= tol * previous:
            converged = True
            break
        previous = current
    fit.update(objective=float(current), n_iter=iteration, converged=converged)
    return fit


def cross_validate(
    data, n_dimensions, folds, eta_grid=ETA_GRID, tol=CV_TOL, max_iter=MAX_ITER
):
    """Held-out mean squared error of h for every fold and eta.

    Each fold is held out in turn. The model is estimated on the other
    positions, from the RS-L-0 estimates on those same positions, and predicts
    the held-out h. Every eta starts from RS-L-0: starting from the solution
    of the previous eta is faster but can get stuck where a large eta has
    shrunk the embeddings to zero. Returns one row per fold and eta.
    """
    rows, cols, h = data["rows"], data["cols"], data["h"]
    n_investors, n_firms = len(data["investors"]), len(data["firms"])
    results = []
    for fold in np.unique(folds):
        test = folds == fold
        train = ~test
        if np.bincount(cols[train], minlength=n_firms).min() == 0:
            raise ValueError(f"Fold {fold} holds out every position of some firm")
        sample = (rows[train], cols[train], h[train], n_investors, n_firms)
        lay = layout(*sample)
        init = rs_l_0_init(*sample, n_dimensions, lay)
        for eta in eta_grid:
            fit = als(*sample, init, eta, eta, tol, max_iter, lay)
            resid = h[test] - predict(fit, rows[test], cols[test])
            results.append(
                {
                    "fold": int(fold),
                    "eta": eta,
                    "mse": float(np.mean(resid**2)),
                    "n_iter": fit["n_iter"],
                    "converged": fit["converged"],
                }
            )
    return pd.DataFrame(results)


def choose_eta(cv):
    """The eta with the smallest mean held-out error across folds.

    Searching eta_lambda = eta_x loses nothing. Scaling lambda by c and x by
    1/c leaves the fit unchanged and turns the penalty into
    c^2 a + b / c^2, with a = eta_lambda / (I K) sum ||lambda_i||^2 and
    b = eta_x / (A K) sum ||x_a||^2. Its minimum over c, 2 sqrt(a b), depends on
    eta_lambda and eta_x only through their product, so every pair with the same
    product gives the same predictions as eta_lambda = eta_x = sqrt(product).
    """
    mean = cv.groupby("eta")["mse"].mean()
    return float(mean.idxmin())


def normalize(lam, x):
    """Scale and rotate so that x'x / A = I (Appendix B, step 4).

    Keeps lambda x' unchanged. Within the rotations that keep x'x / A = I,
    picks the one that makes lambda'lambda diagonal with decreasing elements,
    so emb_0 is the dimension that explains the most variance, as in PCA. Then
    makes the largest asset embedding of each dimension positive.
    """
    n_firms = len(x)
    w, q = np.linalg.eigh(x.T @ x / n_firms)
    if w.min() <= 0:
        raise ValueError("Asset embeddings are not of full rank")
    x = x @ (q / np.sqrt(w)) @ q.T
    lam = lam @ (q * np.sqrt(w)) @ q.T
    _, v = np.linalg.eigh(lam.T @ lam)
    v = v[:, ::-1]
    x, lam = x @ v, lam @ v
    largest = np.abs(x).argmax(axis=0)
    signs = np.sign(x[largest, np.arange(x.shape[1])])
    return lam * signs, x * signs


def estimate_quarter(
    holdings,
    quarter,
    n_dimensions,
    min_degree=MIN_DEGREE,
    n_folds=N_FOLDS,
    eta_grid=ETA_GRID,
    root_seed=ROOT_SEED,
    tol=TOL,
    cv_tol=CV_TOL,
    max_iter=MAX_ITER,
):
    """Estimate RS-L with K = n_dimensions on one quarter's preprocessed holdings.

    Returns the asset and investor tables and a dict describing the estimation
    (cross-validation results, chosen eta, convergence, fit).
    """
    check_holdings(holdings, min_degree)
    data = positions(holdings)
    rows, cols, h = data["rows"], data["cols"], data["h"]
    n_investors, n_firms = len(data["investors"]), len(data["firms"])
    if not 0 < n_dimensions < min(n_investors, n_firms):
        raise ValueError(
            f"n_dimensions must be between 1 and {min(n_investors, n_firms) - 1}"
        )

    with threadpool_limits(limits=BLAS_THREADS, user_api="blas"):
        folds = assign_folds(
            rows, n_investors, n_folds, quarter_seed(quarter, root_seed)
        )
        cv = cross_validate(data, n_dimensions, folds, eta_grid, cv_tol, max_iter)
        eta = choose_eta(cv)
        sample = (rows, cols, h, n_investors, n_firms)
        lay = layout(*sample)
        init = rs_l_0_init(*sample, n_dimensions, lay)
        fit = als(*sample, init, eta, eta, tol, max_iter, lay)
        lam, x = normalize(fit["lam"], fit["x"])

    resid = h - predict(fit, rows, cols)
    quarter_date = holdings["quarter"].iloc[0]
    tables = {
        "asset": embedding_table("permco", data["firms"], x, quarter_date),
        "investor": embedding_table(
            "investor_id", data["investors"], lam, quarter_date
        ),
    }
    for name in TABLES:
        emb = tables[name].filter(like="emb_").to_numpy()
        if not np.isfinite(emb).all():
            raise ValueError(f"RS-L {name} embeddings have nonfinite values")

    mean_cv = cv.groupby("eta").agg(
        mse=("mse", "mean"), mse_sd=("mse", "std"), n_iter=("n_iter", "mean")
    )
    estimation = {
        "eta_lambda": eta,
        "eta_x": eta,
        "eta_on_grid_edge": eta in (min(eta_grid), max(eta_grid)),
        "cv": [
            {"eta": float(e), **{k: float(v) for k, v in row.items()}}
            for e, row in mean_cv.iterrows()
        ],
        "cv_all_converged": bool(cv["converged"].all()),
        "n_iter": fit["n_iter"],
        "converged": fit["converged"],
        "objective": fit["objective"],
        "variance_h": float(h.var()),
        "r2_in_sample": float(1 - np.mean(resid**2) / h.var()),
    }
    return tables, estimation


# ---------------------------------------------------------------- output


def save_quarter(tables, n_dimensions, quarter, out_dir=OUT_DIR):
    """Write the tables and return their paths."""
    paths = {}
    for name in TABLES:
        path = Path(out_dir) / model_name(n_dimensions) / name / f"{quarter}.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        tables[name].to_parquet(path, index=False)
        paths[name] = path
    return paths


def run_metadata(
    holdings, quarter, input_path, output_paths, estimation, n_dimensions, settings
):
    """What one run used and wrote, to check that two runs match."""
    input_path = Path(input_path)
    try:
        shown_path = str(input_path.resolve().relative_to(DATA_DIR.resolve()))
    except ValueError:
        shown_path = input_path.name
    return {
        "model": model_name(n_dimensions),
        "quarter": quarter,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "input": {
            "path": shown_path,
            "file_sha256": file_sha256(input_path),
            "content_sha256": content_sha256(holdings),
            "n_positions": len(holdings),
            "n_investors": int(holdings["investor_id"].nunique()),
            "n_firms": int(holdings["permco"].nunique()),
        },
        "parameters": {
            "n_dimensions": n_dimensions,
            "min_degree": settings["min_degree"],
            "winsor_quantiles": list(WINSOR_QUANTILES),
            "n_folds": settings["n_folds"],
            "folds": "held positions, stratified by investor",
            "eta_grid": list(settings["eta_grid"]),
            "root_seed": settings["root_seed"],
            "tol": settings["tol"],
            "cv_tol": settings["cv_tol"],
            "max_iter": settings["max_iter"],
            "blas_threads": BLAS_THREADS,
            "numba_threads": numba.get_num_threads(),
        },
        "estimation": estimation,
        "code": {"script": "src/embeddings/make_rs_l_embeddings.py", **git_state()},
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "pyarrow": pyarrow.__version__,
            "scipy": scipy.__version__,
            "numba": numba.__version__,
        },
        "outputs": {
            name: {"file": path.name, "sha256": file_sha256(path)}
            for name, path in output_paths.items()
        },
    }


def run(
    quarter,
    n_dimensions,
    in_dir=IN_DIR,
    out_dir=OUT_DIR,
    min_degree=MIN_DEGREE,
    n_folds=N_FOLDS,
    eta_grid=ETA_GRID,
    root_seed=ROOT_SEED,
    tol=TOL,
    cv_tol=CV_TOL,
    max_iter=MAX_ITER,
):
    numba.set_num_threads(min(MAX_NUMBA_THREADS, numba.config.NUMBA_NUM_THREADS))
    settings = {
        "min_degree": min_degree,
        "n_folds": n_folds,
        "eta_grid": tuple(eta_grid),
        "root_seed": root_seed,
        "tol": tol,
        "cv_tol": cv_tol,
        "max_iter": max_iter,
    }
    input_path = Path(in_dir) / f"{quarter}.parquet"
    holdings = pd.read_parquet(input_path, columns=INPUT_COLUMNS)
    expected = pd.Period(quarter, freq="Q").end_time.normalize()
    if not (holdings["quarter"] == expected).all():
        raise ValueError(f"Holdings file for {quarter} has other quarter dates")
    tables, estimation = estimate_quarter(holdings, quarter, n_dimensions, **settings)
    paths = save_quarter(tables, n_dimensions, quarter, out_dir)
    meta = run_metadata(
        holdings, quarter, input_path, paths, estimation, n_dimensions, settings
    )
    meta_path = Path(out_dir) / model_name(n_dimensions) / METADATA / f"{quarter}.json"
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    return tables, estimation


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--quarter", required=True, help="Quarter such as 2022Q4")
    parser.add_argument(
        "--dimensions", type=int, required=True, help=f"K, such as {DIMENSIONS}"
    )
    args = parser.parse_args()

    start = time.perf_counter()
    tables, est = run(args.quarter, args.dimensions)
    print(
        f"{model_name(args.dimensions)} {args.quarter}: {len(tables['investor']):,} "
        f"investors x {len(tables['asset']):,} firms, "
        f"{time.perf_counter() - start:.0f}s"
    )
    print(
        "  held-out MSE by eta: "
        + ", ".join(f"{row['eta']:g}: {row['mse']:.4f}" for row in est["cv"])
    )
    print(
        f"  chosen eta = {est['eta_lambda']:g}; final fit: {est['n_iter']} iterations, "
        f"in-sample R2 = {est['r2_in_sample']:.3f}"
    )
    if est["eta_on_grid_edge"]:
        print("  WARNING: the chosen eta is on the edge of ETA_GRID; widen the grid")
    if not (est["converged"] and est["cv_all_converged"]):
        print(
            f"  WARNING: some fits stopped at MAX_ITER = {MAX_ITER} before converging"
        )
