"""Relative valuation benchmark on one quarter, based on the course's 2026 paper.

The scoring code of the benchmark. run_relative_valuation.py runs it on every
sample quarter, through compare_embeddings.py, which gives every model the same
firms, target, split and placebo.

The optional embedding table must have quarter, permco and numeric emb_* columns.
By default it must cover every firm. allow_partial_embeddings=True restricts all
models to the audited intersection before clipping, residualizing, and splitting.

Paper procedure: estimate log(me) on log(be) across the whole quarter, then
explain its residual using an 80/20 firm split and ridge with 10-fold training
CV. Score with equation (15), 1 - Var(test errors) / Var(test residuals).
The initial valuation regression and cross-sectional winsorization use the whole
quarter, so the test firms influence target construction; this is a cross-sectional
paper-style evaluation, not a fully isolated or forward-looking forecast.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import GridSearchCV, KFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

CHARS = ["beta_60m", "at_gr1", "gp_at", "div_at"]
KEY = ["quarter", "permco"]
ALPHAS = np.logspace(-4, 4, 25)


def prepare_inputs(
    firms, quarter="2022Q4", embeddings=None, allow_partial_embeddings=False
):
    """Validate the firm universe and apply the paper's cross-sectional clips."""
    qdate = pd.Period(quarter, freq="Q").end_time.normalize()
    required = KEY + ["me", "be"] + CHARS
    missing = set(required) - set(firms)
    if missing:
        raise ValueError(f"Firm table missing columns: {sorted(missing)}")
    frame = firms[required].copy()
    frame["quarter"] = pd.to_datetime(frame.quarter)
    if frame.empty or not frame.quarter.eq(qdate).all():
        raise ValueError(f"Expected nonempty {quarter} firm table only")
    if frame[KEY].isna().any().any() or frame.duplicated(KEY).any():
        raise ValueError("Firm keys must be non-null and unique")
    frame["permco"] = pd.to_numeric(frame.permco, errors="raise").astype("int64")
    for col in ["me", "be"] + CHARS:
        frame[col] = pd.to_numeric(frame[col], errors="raise")
    if not np.isfinite(frame[["me", "be"] + CHARS].to_numpy(dtype=float)).all():
        raise ValueError("Required firm values must be finite")
    if not frame[["me", "be"]].gt(0).all().all():
        raise ValueError("Market and book equity must be positive")
    frame = frame.sort_values(KEY).reset_index(drop=True)
    embedding_cols = []
    coverage = {
        "n_firms_before_embedding_match": len(frame),
        "n_firms_excluded": 0,
        "excluded_permcos": [],
        "n_extra_embedding_firms": 0,
        "partial_coverage_allowed": False,
    }
    if embeddings is not None:
        embedding_cols = sorted(c for c in embeddings if c.startswith("emb_"))
        if not embedding_cols or set(KEY) - set(embeddings):
            raise ValueError("Embeddings require quarter, permco, and emb_* columns")
        em = embeddings[KEY + embedding_cols].copy()
        em["quarter"] = pd.to_datetime(em.quarter)
        if em[KEY].isna().any().any() or em.duplicated(KEY).any():
            raise ValueError("Embedding keys must be non-null and unique")
        em["permco"] = pd.to_numeric(em.permco, errors="raise").astype("int64")
        em = em.loc[em.quarter.eq(qdate)]
        for col in embedding_cols:
            em[col] = pd.to_numeric(em[col], errors="raise")
        coverage["n_extra_embedding_firms"] = int((~em.permco.isin(frame.permco)).sum())
        frame = frame.merge(em, on=KEY, how="left", validate="one_to_one")
        valid = np.isfinite(frame[embedding_cols].to_numpy(dtype=float)).all(axis=1)
        excluded = frame.loc[~valid, "permco"].astype(int).tolist()
        coverage.update(
            {
                "n_firms_excluded": len(excluded),
                "excluded_permcos": excluded,
                "partial_coverage_allowed": bool(allow_partial_embeddings),
            }
        )
        if excluded and not allow_partial_embeddings:
            raise ValueError(
                "Embeddings must be finite and cover every firm in the comparison "
                "universe; "
                "pass allow_partial_embeddings=True to audit and use the common sample"
            )
        frame = frame.loc[valid].reset_index(drop=True)
        if frame.empty:
            raise ValueError("No firms remain in the embedding comparison sample")
    clip_bounds = {}
    for col in ["at_gr1", "gp_at"]:
        low, high = frame[col].quantile([0.01, 0.99])
        frame[col] = frame[col].clip(low, high)
        clip_bounds[col] = {"low": float(low), "high": float(high)}
    high = frame.div_at.quantile(0.99)
    frame["div_at"] = frame.div_at.clip(upper=high)
    clip_bounds["div_at"] = {"low": None, "high": float(high)}
    frame["log_me"] = np.log(frame.me)
    frame["log_be"] = np.log(frame.be)
    return frame, embedding_cols, clip_bounds, coverage


def evaluate(
    firms,
    quarter="2022Q4",
    embeddings=None,
    seed=32800,
    allow_partial_embeddings=False,
    placebo_embeddings=None,
    placebo_dimensions=4,
    baselines=True,
):
    """Return fixed split, predictions, model scores, and reproducibility metadata.

    baselines=False scores only the embeddings (alone and with the
    characteristics), not the placebo, beta and characteristics: they do not
    depend on the embeddings, so a comparison of several models on one split
    needs them once.
    """
    frame, emb_cols, clip_bounds, coverage = prepare_inputs(
        firms, quarter, embeddings, allow_partial_embeddings
    )
    if len(frame) < 20:
        raise ValueError(
            "At least 20 firms are required for an 80/20 split and 10-fold CV"
        )
    stage1 = LinearRegression().fit(frame[["log_be"]], frame.log_me)
    frame["valuation_residual"] = frame.log_me - stage1.predict(frame[["log_be"]])
    train, test = train_test_split(
        np.arange(len(frame)), test_size=0.2, random_state=seed
    )
    if len(train) < 10:
        raise ValueError("Training sample is too small for 10-fold CV")
    frame["split"] = "train"
    frame.loc[test, "split"] = "test"
    if placebo_dimensions < 1:
        raise ValueError("placebo_dimensions must be positive")
    placebo_cols = [f"placebo_{i}" for i in range(placebo_dimensions)]
    if placebo_embeddings is None:
        rng = np.random.default_rng(seed)
        frame[placebo_cols] = rng.standard_normal((len(frame), len(placebo_cols)))
    else:
        cols = [f"emb_{i}" for i in range(placebo_dimensions)]
        if set(KEY + cols) - set(placebo_embeddings):
            raise ValueError(
                "External placebo requires quarter, permco, and "
                "the requested embedding dimensions"
            )
        external = placebo_embeddings[KEY + cols].copy()
        external["quarter"] = pd.to_datetime(external.quarter, errors="raise")
        if external[KEY].isna().any().any() or external.duplicated(KEY).any():
            raise ValueError("External placebo keys must be unique and non-null")
        external["permco"] = pd.to_numeric(external.permco, errors="raise").astype(
            "int64"
        )
        external = external.rename(columns=dict(zip(cols, placebo_cols)))
        frame = frame.merge(
            external, on=KEY, how="left", validate="one_to_one", sort=False
        )
        if not np.isfinite(frame[placebo_cols].to_numpy(dtype=float)).all():
            raise ValueError(
                "External placebo must cover all comparison firms with finite values"
            )
    models = {}
    if baselines:
        models = {
            f"placebo_{placebo_dimensions}": placebo_cols,
            "beta": ["beta_60m"],
            "characteristics_4": CHARS,
        }
    if emb_cols:
        models["embeddings"] = emb_cols
        models["embeddings_plus_characteristics"] = emb_cols + CHARS
    y = frame.valuation_residual
    cv = KFold(n_splits=10, shuffle=True, random_state=seed)
    results = []
    predictions = frame[KEY + ["split", "valuation_residual"]].copy()
    for name, features in models.items():
        model = GridSearchCV(
            Pipeline([("scale", StandardScaler()), ("ridge", Ridge())]),
            {"ridge__alpha": ALPHAS},
            scoring="neg_mean_squared_error",
            cv=cv,
            refit=True,
            error_score="raise",
        )
        model.fit(frame.loc[train, features], y.iloc[train])
        pred = model.predict(frame.loc[test, features])
        observed = y.iloc[test].to_numpy()
        variance = np.var(observed)
        if variance <= 0:
            raise ValueError("Test target has zero variance")
        paper_rv = 1 - np.var(observed - pred) / variance
        predictions[name] = np.nan
        predictions.loc[test, name] = pred
        results.append(
            {
                "model": name,
                "n_features": len(features),
                "n_train": len(train),
                "n_test": len(test),
                "ridge_alpha": float(model.best_params_["ridge__alpha"]),
                "paper_rv_variance_ratio": float(paper_rv),
                "test_r2_sse": float(r2_score(observed, pred)),
                "cv_mse": float(-model.best_score_),
            }
        )
    metrics = pd.DataFrame(results)
    meta = {
        "quarter": str(pd.Period(quarter, freq="Q")),
        "n_firms": len(frame),
        "seed": seed,
        "train_fraction": 0.8,
        "cv_folds": 10,
        "embedding_coverage": coverage,
        "alpha_grid": ALPHAS.tolist(),
        "embedding_columns": emb_cols,
        "placebo_source": "external"
        if placebo_embeddings is not None
        else "internal_seeded",
        "stage1_log_be_slope": float(stage1.coef_[0]),
        "stage1_intercept": float(stage1.intercept_),
        "winsorization": clip_bounds,
        "stage1_sample": "all firms in quarter, before train/test split",
        "preprocessing": (
            "characteristics clipped on the quarter's common preprocessed S12 "
            "cross-section; scaling fitted within CV training folds"
        ),
        "score": "1 - variance(test residual - prediction) / variance(test residual)",
        "status": "within-quarter cross-sectional test; no temporal out-of-sample test",
        "paper": "https://finm-32800.github.io/_downloads/2bd761eb9fb9d2d6a30e958f837ff449/GabaixKoijenRichmondYogo2026AssetAndInvestorEmbeddings.pdf",
    }
    return metrics, predictions, meta
