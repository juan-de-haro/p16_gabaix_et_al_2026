"""Relative valuation (RV) benchmark, one quarter per run (Figures 5, 6 and 7).

Implements the relative valuation benchmark of Gabaix, Koijen, Richmond and
Yogo, Section 4.1 (eqs. 13-15) and Section 7.1. Do the asset embeddings explain
why some firms are valued higher than others in the same quarter? The scoring
is in relative_valuation.py (one model) and compare_embeddings.py (every model
on the same firms, target, split and placebo); this module runs it on the
saved tables of one quarter, saves the results, and pools the quarters.

Steps for one quarter:

    1. Universe: the firms of the preprocessed tables of the quarter
       (firm_quarterly and holdings have the same firms). Every model must
       cover all of them with finite values, or the run stops.
    2. Eq. (13): the valuation target is the residual of log market equity on
       log book equity, across every firm of the quarter.
    3. Split the firms once, for every model: 80% train, 20% test (seed 32800).
    4. Eq. (14): ridge regression of the target on the standardized
       embeddings, penalty chosen by ten-fold cross-validation on the training
       firms. Models: the placebo, Beta (beta_60m), the four characteristics,
       and each RS variant at K = 4 (base), 10 (large) and 128, alone and with
       the four characteristics (Figure 6).
    5. Eq. (15), for the quarter: RV = 1 - Var(test error) / Var(test target).

`summarize` pools the quarters: eq. (15) averages the RV of each quarter, over
one window per period of the report (PERIODS in settings.py): `replication`,
the quarters of REPLICATION_QUARTERS (2005Q1-2022Q4), and `update`, those of
UPDATE_QUARTERS (2023Q1-2025Q4), each with the quarters of the period that are
scored (Figures 5 and 6, and their update).

The ridge regressions are small (about 1,700 firms), so the run keeps BLAS to
one thread: with a thread per core, the threads compete and a quarter takes
minutes instead of seconds.

Reads, for the quarter:

    DATA_DIR/preprocessed/firm_quarterly/YYYYQn.parquet  universe, me, be, chars
    DATA_DIR/preprocessed/holdings/YYYYQn.parquet        only to check the inputs
    DATA_DIR/embeddings/{model}/asset/YYYYQn.parquet     RS variants and placebo
    DATA_DIR/embeddings/{model}/metadata/YYYYQn.json     their provenance
    DATA_DIR/embeddings/rs_l_k{K}/...                    RS-L, if saved
    DATA_DIR/embeddings/word2vec_k{K}/...                Word2Vec, if saved

and rejects an embedding whose metadata records other holdings, or another
asset file, than the files on disk.

RS-L and Word2Vec are optional (PER_K): their estimates take hours over the
whole sample, so the benchmark scores those of the quarter that are saved, at
K = 4 and 10, and reports the others as not saved in the log and in the
metadata (`models`). It never runs them: estimating them is a separate step.
`models.left_out` lists each result left out ({model, spec, n_dimensions,
reason}), and so does `left_out` of the summary metadata, by window, for the
results not scored in every quarter: the figures (src/plots/
relative_valuation_bars.py) leave out a bar only if it is listed there.

Writes, in DATA_DIR/benchmarks/relative_valuation/:

    split/YYYYQn.parquet        permco, split (train, test), valuation target
    predictions/YYYYQn.parquet  prediction of each test firm, by model and K
    results/YYYYQn.parquet      RV of each model and K in the quarter
    metadata/YYYYQn.json        what the run used and wrote

and, with --summary, summary/results.parquet and summary/metadata.json.

With --text, the text-based embeddings of Figure 7 (Section 7.1): Cohere and
OpenAI, scored in the single cross section of a period only (--period:
PAPER_CROSS_SECTION_QUARTER, 2022Q4, for the replication, and
UPDATE_CROSS_SECTION_QUARTER, 2025Q4, for the update), the quarter of their
snapshot, at K = 4 and 10 with the RS variants, on the same firms, target,
split and placebo. It reads them already reduced to K, as saved by
src/embeddings/make_text_embeddings_k.py (`uv run doit text_embeddings_k`):
OpenAI by its first K dimensions at unit length, which is what the paper
downloads (Appendix D.2: the API's `dimensions` option); Cohere by UMAP, as in
the paper (Appendix D.2); and the first K principal components of each, as
diagnostics (`cohere_pca`, `openai_pca`). It reads

    DATA_DIR/embeddings/{cohere,openai}/{method}_k{K}/{asset,metadata}/2022Q4.*
                                                     reduced models
    DATA_DIR/preprocessed/firm_names/2022Q4.parquet              to check them

The tables are those
of a quarter, named text_YYYYQn, so the other quarters and the summary never
see the text models: split/text_2022Q4.parquet, ..., metadata/text_2022Q4.json.
The run rejects a reduced model whose metadata records other firm names than
the file on disk (a name can change while its permco stays the same, and the
vector is that of the name), or another source file than the saved text
embeddings on disk.

Usage, from the project root (or `uv run doit relative_valuation`):

    SCRIPT=src/benchmarks/relative_valuation/run_relative_valuation.py
    uv run python $SCRIPT --quarter 2022Q4
    uv run python $SCRIPT --summary
    uv run python $SCRIPT --text                    # 2022Q4, the replication
    uv run python $SCRIPT --text --period update    # 2025Q4
"""

import argparse
import json
import os
import platform
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import pyarrow
import sklearn
from threadpoolctl import threadpool_limits

from benchmarks.relative_valuation.compare_embeddings import compare
from benchmarks.relative_valuation.relative_valuation import ALPHAS, CHARS, KEY
from embeddings import make_text_embeddings_k as text_k
from embeddings.make_rs_embeddings import file_sha256, git_state
from embeddings.text_embeddings import load_names, names_sha256
from holdings_pipeline.pull_s12 import sample_dates
from settings import PAPER_CROSS_SECTION_QUARTER, PERIODS, config, in_period

DATA_DIR = Path(config("DATA_DIR"))
OUT_DIR = DATA_DIR / "benchmarks" / "relative_valuation"
TABLES = ("split", "predictions", "results")
SUMMARY_TABLES = ("results",)
METADATA = "metadata"

SEED = 32800
# Base and large models of Figures 5 and 6 (Section 7.1), and a high-dimensional
# one (the dimension of Figure 8) as a diagnostic.
BASE_K = 4
LARGE_K = 10
HIGH_K = 128
DIMENSIONS = (BASE_K, LARGE_K, HIGH_K)

RS_VARIANTS = ("rs_binary", "rs_ranks", "rs_l_0", "rs_l_min")
EMBEDDINGS = (*RS_VARIANTS, "placebo")
# Models whose embeddings are not nested in K: one saved estimate per K, in
# DATA_DIR/embeddings/{prefix}{K}/ (RS-L: make_rs_l_embeddings.py; Word2Vec: no
# module yet). Optional: scored at each K of PER_K_DIMENSIONS whose estimate of
# the quarter is saved, and reported as not saved otherwise.
PER_K = {"rs_l": "rs_l_k", "word2vec": "word2vec_k"}
PER_K_DIMENSIONS = (BASE_K, LARGE_K)
# Every model, in the order of Figure 5.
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
    "cohere": "Cohere",
    "openai": "OpenAI",
    "cohere_pca": "Cohere (PCA)",
    "openai_pca": "OpenAI (PCA)",
}
RESULT_KEY = ["model", "spec", "n_dimensions"]
# The specifications of every embedding model: alone and with the characteristics.
SPECS = ("embeddings", "plus_chars")
# A placebo RV this far above zero means the target or the split leaks.
PLACEBO_WARN = 0.02

# The text-based embeddings of Figure 7, scored in the cross section of each
# period only, at K = 4 and 10, as reduced and saved by make_text_embeddings_k.py
# (text_k.REDUCTIONS: how each is reduced). The paper reduces Cohere by UMAP
# and downloads OpenAI at K dimensions (Appendix D.2).
TEXT_MODELS = tuple(text_k.REDUCTIONS)
TEXT_DIMENSIONS = text_k.DIMENSIONS
if TEXT_DIMENSIONS != (BASE_K, LARGE_K):
    raise ValueError("The text embeddings must be reduced to BASE_K and LARGE_K")


# ---------------------------------------------------------------- quarters


def quarter_date(quarter):
    return pd.Period(quarter, freq="Q").end_time.normalize()


def sample_quarters():
    """Quarters of the sample period, the ones task_preprocess builds: every
    quarter wholly inside START_DATE to END_DATE."""
    start, end = sample_dates()
    return [
        str(p)
        for p in pd.period_range(start, end, freq="Q")
        if p.start_time >= start and p.end_time.normalize() <= end
    ]


def text_quarter(period):
    """The quarter of the text-based embeddings in the period: its single cross
    section."""
    return PERIODS[period]["cross_section"]


# ---------------------------------------------------------------- paths


def input_paths(quarter, data_dir=DATA_DIR):
    data_dir = Path(data_dir)
    return {
        "firm_quarterly": data_dir
        / "preprocessed"
        / "firm_quarterly"
        / f"{quarter}.parquet",
        "holdings": data_dir / "preprocessed" / "holdings" / f"{quarter}.parquet",
        "embeddings": {
            m: data_dir / "embeddings" / m / "asset" / f"{quarter}.parquet"
            for m in EMBEDDINGS
        },
        "embedding_metadata": {
            m: data_dir / "embeddings" / m / "metadata" / f"{quarter}.json"
            for m in EMBEDDINGS
        },
        # Optional (see PER_K): read only where the asset file exists.
        "per_k": {
            per_k_name(model, k): {
                table: data_dir
                / "embeddings"
                / per_k_name(model, k)
                / table
                / f"{quarter}.{'json' if table == METADATA else 'parquet'}"
                for table in ("asset", METADATA)
            }
            for model in PER_K
            for k in PER_K_DIMENSIONS
        },
    }


def per_k_name(model, k):
    """Name, and folder in DATA_DIR/embeddings, of the K-dimensional estimate
    of a per-K model: rs_l_k4."""
    return f"{PER_K[model]}{k}"


def saved_per_k(quarter, data_dir=DATA_DIR):
    """{name: paths} of the per-K estimates of a quarter that are saved."""
    return {
        name: paths
        for name, paths in input_paths(quarter, data_dir)["per_k"].items()
        if paths["asset"].exists()
    }


def text_stem(quarter):
    """File stem of the text-based run of a quarter (Figure 7)."""
    return f"text_{quarter}"


def text_input_paths(quarter, data_dir=DATA_DIR, dimensions=TEXT_DIMENSIONS):
    """{"cohere/umap_k4": {"asset": path, "metadata": path}, ...}: the reduced
    text-based models the --text run reads (make_text_embeddings_k.py)."""
    return text_k.all_output_paths(quarter, data_dir, dimensions)


def text_source_paths(quarter, data_dir=DATA_DIR):
    """{cohere: {"asset": path, "metadata": path}, openai: ...}: the saved
    text embeddings at full size, the source of the reduced models."""
    return text_k.source_paths(quarter, data_dir)


def text_names_path(quarter, data_dir=DATA_DIR):
    """The firm names the text-based embeddings of a quarter embed."""
    return text_k.names_path(quarter, data_dir)


def output_path(table, quarter, out_dir=OUT_DIR):
    return Path(out_dir) / table / f"{quarter}.parquet"


def summary_path(table, out_dir=OUT_DIR):
    return Path(out_dir) / "summary" / f"{table}.parquet"


def metadata_path(stem, out_dir=OUT_DIR):
    """Metadata of the run of a quarter (2022Q4) or of the text run (text_2022Q4)."""
    return Path(out_dir) / METADATA / f"{stem}.json"


def summary_metadata_path(out_dir=OUT_DIR):
    return Path(out_dir) / "summary" / "metadata.json"


def _shown(path, data_dir):
    # Relative to data_dir without resolving symlinks, so every input keeps its
    # table name.
    try:
        relative = os.path.relpath(Path(path).absolute(), Path(data_dir).absolute())
    except ValueError:  # another drive on Windows
        return str(Path(path).absolute())
    return Path(relative).as_posix()


# ---------------------------------------------------------------- inputs


def load_inputs(quarter, data_dir=DATA_DIR):
    """Firms, embeddings and the hashes of every input of the quarter.

    vectors maps each model to its asset table; the saved per-K estimates are
    under their per_k_name (rs_l_k4), and the missing ones are absent.

    Raises if holdings and firm_quarterly have other firms, or if an embedding
    (also a saved per-K one) was estimated on other holdings or its asset file
    changed since.
    """
    paths = input_paths(quarter, data_dir)
    firms = pd.read_parquet(paths["firm_quarterly"])
    keys = pd.read_parquet(paths["holdings"], columns=["quarter", "permco"])
    if set(keys.permco) != set(firms.permco):
        raise ValueError(f"{quarter}: preprocessed holdings and firms differ")
    holdings_hash = file_sha256(paths["holdings"])
    hashes = {
        "firm_quarterly": file_sha256(paths["firm_quarterly"]),
        "holdings": holdings_hash,
    }
    vectors = {}
    for model in EMBEDDINGS:
        vectors[model] = _checked_embedding(
            quarter,
            model,
            paths["embeddings"][model],
            paths["embedding_metadata"][model],
            holdings_hash,
            hashes,
            "rerun `uv run doit rs_embeddings placebo_embeddings`",
        )
    for name, files in saved_per_k(quarter, data_dir).items():
        if not files[METADATA].exists():
            raise ValueError(
                f"{quarter} {name}: asset file without metadata ({files[METADATA]})"
            )
        vectors[name] = _checked_embedding(
            quarter, name, files["asset"], files[METADATA], holdings_hash, hashes
        )
    return firms, vectors, hashes


def _checked_embedding(
    quarter, name, path, meta_path, holdings_hash, hashes, remedy=None
):
    """Asset table of a saved embedding, after checking it against its
    metadata; records the hashes of both files in `hashes`."""
    meta = json.loads(Path(meta_path).read_text())
    if meta["input"]["file_sha256"] != holdings_hash:
        raise ValueError(
            f"{quarter} {name}: stale holdings input (estimated on other "
            "holdings than the preprocessed file on disk)"
            + (f"; {remedy}" if remedy else "")
        )
    asset_hash = file_sha256(path)
    if meta["outputs"]["asset"]["sha256"] != asset_hash:
        raise ValueError(f"{quarter} {name}: asset output hash mismatch")
    hashes[f"{name}:asset"] = asset_hash
    hashes[f"{name}:metadata"] = file_sha256(meta_path)
    return pd.read_parquet(path)


def models_not_saved(vectors, dimensions):
    """The per-K estimates the run would score at these K that are not saved."""
    return [
        per_k_name(model, k)
        for model in PER_K
        for k in PER_K_DIMENSIONS
        if k in dimensions and per_k_name(model, k) not in vectors
    ]


# ---------------------------------------------------------------- scoring


def _result_rows(metrics, k):
    """The rows of compare()'s metrics as (model, spec, n_dimensions)."""
    rows = []
    for row in metrics.to_dict("records"):
        name = row["model"]
        if name.startswith("placebo_"):
            key = ("placebo", "embeddings", k)
        elif name == "beta":
            key = ("beta", "embeddings", 1)
        elif name == "characteristics_4":
            key = ("chars", "embeddings", len(CHARS))
        elif name == "embeddings":
            key = (row["embedding_method"], "embeddings", k)
        elif name == "embeddings_plus_characteristics":
            key = (row["embedding_method"], "plus_chars", k)
        else:
            raise ValueError(f"Unknown model in the metrics: {name}")
        rows.append(
            dict(
                zip(RESULT_KEY, key),
                n_features=row["n_features"],
                rv=row["paper_rv_variance_ratio"],
                r2_sse=row["test_r2_sse"],
                alpha=row["ridge_alpha"],
                alpha_on_grid_edge=row["ridge_alpha"] in (ALPHAS[0], ALPHAS[-1]),
                cv_mse=row["cv_mse"],
                n_train=row["n_train"],
                n_test=row["n_test"],
                source=name,
            )
        )
    return rows


def evaluate(quarter, firms, vectors, dimensions=DIMENSIONS, log=print, extra=None):
    """Score every model at every K on one split. Returns (tables, per_k).

    The saved per-K estimates in vectors (load_inputs) are scored at their K,
    after the RS variants. extra maps K to more models to score at that K
    ({name: asset table}): the reduced text-based embeddings of Figure 7.
    """
    missing = models_not_saved(vectors, dimensions)
    if missing:
        log(f"  not saved, left out: {', '.join(missing)}")
    split, results, predictions, per_k = None, [], [], {}
    for k in dimensions:
        start = time.perf_counter()
        models = {m: vectors[m] for m in RS_VARIANTS}
        models.update(
            (model, vectors[per_k_name(model, k)])
            for model in PER_K
            if per_k_name(model, k) in vectors
        )
        models.update((extra or {}).get(k, {}))
        metrics, preds, meta = compare(
            firms,
            models,
            vectors["placebo"],
            quarter,
            k,
            SEED,
            repeat_baselines=False,
        )
        first = preds[RS_VARIANTS[0]]
        keys = first[KEY + ["split", "valuation_residual"]]
        if split is None:
            split = keys
        elif not keys.equals(split):
            raise ValueError(f"{quarter}: the split differs between K values")
        rows = _result_rows(metrics, k)
        if k != dimensions[0]:
            # Beta and the characteristics do not depend on K: keep them once.
            rows = [r for r in rows if r["model"] not in ("beta", "chars")]
        results.extend(rows)
        test = first["split"].eq("test")
        for row in rows:
            source = preds[row["model"] if row["model"] in preds else RS_VARIANTS[0]]
            predictions.append(
                source.loc[test, KEY].assign(
                    model=row["model"],
                    spec=row["spec"],
                    n_dimensions=row["n_dimensions"],
                    prediction=source.loc[test, row["source"]].to_numpy(),
                )
            )
        per_k[k] = {
            "seconds": round(time.perf_counter() - start, 1),
            "common_firms": meta["common_firms"],
            "excluded_permcos": meta["excluded_permcos"],
            "coverage": meta["coverage"],
            "per_model": meta["per_model"],
        }
        log(f"  K={k}: {meta['common_firms']} firms, {per_k[k]['seconds']:.0f}s")
    order = {m: i for i, m in enumerate(LABELS)}
    results = (
        pd.DataFrame(results)
        .drop(columns="source")
        .sort_values(
            ["spec", "model", "n_dimensions"],
            key=lambda c: c.map(order) if c.name == "model" else c,
        )
        .reset_index(drop=True)
    )
    results.insert(0, "quarter", quarter_date(quarter))
    results.insert(2, "label", results["model"].map(LABELS))
    tables = {
        "split": split.reset_index(drop=True),
        "predictions": pd.concat(predictions, ignore_index=True),
        "results": results,
    }
    return tables, per_k


def run_checks(results):
    """Warnings worth reading before the results."""
    checks = {"warnings": []}
    placebo = results[results["model"].eq("placebo")]
    worst = placebo["rv"].max()
    if worst > PLACEBO_WARN:
        checks["warnings"].append(f"placebo RV {worst:.4f} > {PLACEBO_WARN}")
    edges = results[results["alpha_on_grid_edge"] & results["model"].ne("placebo")]
    if not edges.empty:
        checks["warnings"].append(
            "alpha on the grid edge: "
            + ", ".join(
                f"{m} K={k}{' +chars' if s == 'plus_chars' else ''}"
                for m, s, k in zip(edges["model"], edges["spec"], edges["n_dimensions"])
            )
        )
    for message in checks["warnings"]:
        warnings.warn(message, stacklevel=2)
    return checks


def _versions():
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "pyarrow": pyarrow.__version__,
        "scikit-learn": sklearn.__version__,
    }


def model_report(results, vectors, dimensions):
    """The models a run scored, and the per-K estimates it left out because
    they are not saved."""
    order = {m: i for i, m in enumerate(LABELS)}
    return {
        "scored": sorted(results["model"].unique(), key=order.get),
        "not_saved": models_not_saved(vectors, dimensions),
        # The same, one entry per result the run would have: what the figures
        # may leave out (src/plots/relative_valuation_bars.py).
        "left_out": [
            {"model": model, "spec": spec, "n_dimensions": k, "reason": "not saved"}
            for model in PER_K
            for k in PER_K_DIMENSIONS
            if k in dimensions and per_k_name(model, k) not in vectors
            for spec in SPECS
        ],
    }


def run_metadata(
    quarter, hashes, per_k, paths, checks, dimensions, data_dir, seconds, models
):
    inputs = input_paths(quarter, data_dir)
    shown = {
        "firm_quarterly": inputs["firm_quarterly"],
        "holdings": inputs["holdings"],
        **{f"{m}:asset": p for m, p in inputs["embeddings"].items()},
        **{f"{m}:metadata": p for m, p in inputs["embedding_metadata"].items()},
    }
    # The per-K estimates that were saved, and so read.
    for name, files in inputs["per_k"].items():
        for table, path in files.items():
            if f"{name}:{table}" in hashes:
                shown[f"{name}:{table}"] = path
    return {
        "benchmark": "relative_valuation",
        "quarter": quarter,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seconds": round(seconds, 1),
        "models": models,
        "input": {
            name: {"path": _shown(path, data_dir), "file_sha256": hashes[name]}
            for name, path in shown.items()
        },
        "parameters": {
            "seed": SEED,
            "test_size": 0.2,
            "cv_folds": 10,
            "alpha_grid": ALPHAS.tolist(),
            "dimensions": list(dimensions),
            "rs_variants": list(RS_VARIANTS),
            "per_k_models": {
                model: {
                    "folder": f"{prefix}{{K}}",
                    "dimensions": list(PER_K_DIMENSIONS),
                }
                for model, prefix in PER_K.items()
            },
            "characteristics": list(CHARS),
            "target": "eq. (13): residual of log me on log be, every firm",
            "regression": "eq. (14): ridge on standardized x, penalty by ten-fold "
            "CV on the training firms",
            "score": "eq. (15): 1 - Var(test error) / Var(test target)",
        },
        "per_k": {str(k): v for k, v in per_k.items()},
        "checks": checks,
        "code": {
            "script": "src/benchmarks/relative_valuation/run_relative_valuation.py",
            **git_state(),
        },
        "versions": _versions(),
        "outputs": {
            name: {"file": _shown(path, data_dir), "sha256": file_sha256(path)}
            for name, path in paths.items()
        },
    }


def run(quarter, data_dir=DATA_DIR, out_dir=OUT_DIR, dimensions=DIMENSIONS, log=print):
    """Score one quarter and save every table and the metadata."""
    start = time.perf_counter()
    with threadpool_limits(limits=1):
        firms, vectors, hashes = load_inputs(quarter, data_dir)
        tables, per_k = evaluate(quarter, firms, vectors, dimensions, log)
    checks = run_checks(tables["results"])
    paths = {}
    for name in TABLES:
        path = output_path(name, quarter, out_dir)
        path.parent.mkdir(parents=True, exist_ok=True)
        tables[name].to_parquet(path, index=False)
        paths[name] = path
    meta = run_metadata(
        quarter,
        hashes,
        per_k,
        paths,
        checks,
        dimensions,
        data_dir,
        time.perf_counter() - start,
        model_report(tables["results"], vectors, dimensions),
    )
    meta_path = metadata_path(quarter, out_dir)
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(meta, indent=2, default=_json_default) + "\n")
    return tables, checks


# ---------------------------------------------------------------- text (Figure 7)


def check_text_quarter(quarter=PAPER_CROSS_SECTION_QUARTER, quarters=None):
    """Raise unless the quarter of the text-based embeddings is in the sample."""
    quarters = sample_quarters() if quarters is None else quarters
    if quarter not in quarters:
        raise ValueError(
            f"The text-based embeddings (Figure 7) are scored in {quarter} "
            "(the cross section of a period, PERIODS in settings.py), which is "
            "not in the sample period: set START_DATE and END_DATE in "
            "src/settings.py to include it."
        )


def load_text(quarter, permcos, data_dir=DATA_DIR, dimensions=TEXT_DIMENSIONS):
    """The reduced text-based models, by K ({k: {name: asset table}}, rows in
    the order of permcos), and the hashes of their files.

    Raises if a model is not saved, if it was reduced with other settings
    (source, method, K, UMAP parameters and seed) than
    make_text_embeddings_k.py gives now, if it was reduced from other firm names
    than the preprocessed ones on disk (a name can change while its permco
    stays the same) or from another file than the saved text embeddings on
    disk, if its asset file changed since its metadata was written, or if it
    does not cover exactly the firms of the benchmark universe.
    """
    permcos = np.asarray(permcos)
    names_path = text_names_path(quarter, data_dir)
    names_hash = names_sha256(load_names(quarter, names_path.parent))
    hashes = {"firm_names": file_sha256(names_path), "firm_names:content": names_hash}
    sources = {}
    for source, files in text_source_paths(quarter, data_dir).items():
        if not files["asset"].exists():
            raise FileNotFoundError(
                f"{quarter} {source}: no saved text embeddings ({files['asset']}); "
                "run `uv run doit text_embeddings text_embeddings_k`"
            )
        sources[source] = file_sha256(files["asset"])
    redo = "rerun `uv run doit text_embeddings_k`"
    models = {}
    for k in dimensions:
        models[k] = {}
        for name in TEXT_MODELS:
            label = text_k.model_name(name, k)
            paths = text_k.output_paths(name, k, quarter, data_dir)
            if not (paths["asset"].exists() and paths[METADATA].exists()):
                raise FileNotFoundError(
                    f"{quarter} {label}: the text embeddings at K = {k} are not "
                    f"saved ({paths['asset'].parent.parent}); run "
                    "`uv run doit text_embeddings_k`"
                )
            meta = json.loads(paths[METADATA].read_text())
            expected = text_k.parameters(name, k)
            if meta["parameters"] != expected:
                raise ValueError(
                    f"{quarter} {label}: reduced with other settings than "
                    f"make_text_embeddings_k.py gives now (saved "
                    f"{meta['parameters']}, now {expected}; stale settings); {redo}"
                )
            if meta["input"]["firm_names"]["content_sha256"] != names_hash:
                raise ValueError(
                    f"{quarter} {label}: reduced from other firm names than "
                    f"{names_path.name} on disk (stale firm names); "
                    "rerun `uv run doit text_embeddings text_embeddings_k`"
                )
            source = expected["source"]
            if meta["input"][f"{source}:asset"]["file_sha256"] != sources[source]:
                raise ValueError(
                    f"{quarter} {label}: reduced from another {source} file than "
                    f"the saved text embeddings on disk (stale source); {redo}"
                )
            asset_hash = file_sha256(paths["asset"])
            if meta["outputs"]["asset"]["sha256"] != asset_hash:
                raise ValueError(f"{quarter} {label}: asset output hash mismatch")
            table = pd.read_parquet(paths["asset"])
            if set(table["permco"]) != set(permcos) or len(table) != len(permcos):
                raise ValueError(
                    f"{quarter} {label}: covers other firms than the benchmark "
                    f"({len(table):,} vs {len(permcos):,}); {redo}"
                )
            columns = [f"emb_{i}" for i in range(k)]
            if list(table.filter(like="emb_").columns) != columns:
                raise ValueError(f"{quarter} {label}: not {k} dimensions; {redo}")
            order = pd.Index(table["permco"]).get_indexer(permcos)
            models[k][name] = table.iloc[order].reset_index(drop=True)
            hashes[f"{label}:asset"] = asset_hash
            hashes[f"{label}:metadata"] = file_sha256(paths[METADATA])
    return models, hashes


def run_text(
    quarter=PAPER_CROSS_SECTION_QUARTER,
    data_dir=DATA_DIR,
    out_dir=OUT_DIR,
    dimensions=TEXT_DIMENSIONS,
    log=print,
):
    """Score the text-based embeddings with the RS variants, and RS-L and
    Word2Vec where saved (Figure 7), and save the tables of the quarter as
    text_YYYYQn."""
    start = time.perf_counter()
    with threadpool_limits(limits=1):
        firms, vectors, hashes = load_inputs(quarter, data_dir)
        permcos = np.sort(pd.to_numeric(firms["permco"]).unique())
        extra, text_hashes = load_text(quarter, permcos, data_dir, dimensions)
        tables, per_k = evaluate(quarter, firms, vectors, dimensions, log, extra)
    checks = run_checks(tables["results"])
    stem = text_stem(quarter)
    paths = {}
    for name in TABLES:
        path = output_path(name, stem, out_dir)
        path.parent.mkdir(parents=True, exist_ok=True)
        tables[name].to_parquet(path, index=False)
        paths[name] = path
    meta = run_metadata(
        quarter,
        hashes,
        per_k,
        paths,
        checks,
        dimensions,
        data_dir,
        time.perf_counter() - start,
        model_report(tables["results"], vectors, dimensions),
    )
    for name, path in (
        (f"{model}:{kind}", path)
        for model, files in text_input_paths(quarter, data_dir, dimensions).items()
        for kind, path in files.items()
    ):
        meta["input"][name] = {
            "path": _shown(path, data_dir),
            "file_sha256": text_hashes[name],
        }
    meta["input"]["firm_names"] = {
        "path": _shown(text_names_path(quarter, data_dir), data_dir),
        "file_sha256": text_hashes["firm_names"],
        "content_sha256": text_hashes["firm_names:content"],
    }
    meta["parameters"]["text_models"] = {
        name: {
            "source": model,
            "reduction": method,
            "folder": f"{model}/{method}_k{{K}}",
        }
        for name, (model, method) in text_k.REDUCTIONS.items()
    }
    meta["parameters"]["text_reduction_note"] = (
        "reduced by src/embeddings/make_text_embeddings_k.py, whose metadata "
        "records the parameters (UMAP's among them). truncate: first K "
        "dimensions rescaled to unit length (the paper downloads OpenAI at K "
        "dimensions); umap: UMAP to K dimensions (the paper reduces Cohere by "
        "UMAP); pca: first K principal components across the firms (diagnostic)"
    )
    meta_path = metadata_path(stem, out_dir)
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(meta, indent=2, default=_json_default) + "\n")
    return tables, checks


# ---------------------------------------------------------------- summary


def left_out_of_window(coverage, n_quarters):
    """The results a window leaves out, as {model, spec, n_dimensions,
    n_quarters_scored, reason}: those scored in some quarters but not all, and
    the per-K ones (PER_K) saved in none."""
    expected = set(coverage.index) | {
        (model, spec, k) for model in PER_K for k in PER_K_DIMENSIONS for spec in SPECS
    }
    complete = set(coverage[coverage.eq(n_quarters)].index)
    order = {m: i for i, m in enumerate(LABELS)}
    left_out = []
    for model, spec, k in sorted(
        expected - complete, key=lambda key: (order.get(key[0], len(order)), *key[1:])
    ):
        scored = int(coverage.get((model, spec, k), 0))
        left_out.append(
            {
                "model": model,
                "spec": spec,
                "n_dimensions": int(k),
                "n_quarters_scored": scored,
                "reason": f"scored in {scored} of {n_quarters} quarters"
                if scored
                else "not saved in any quarter",
            }
        )
    return left_out


def summarize_window(results, quarters):
    """Eq. (15): the mean RV of each result over the quarters.

    Only results scored in every quarter are kept, so every mean is over the
    same quarters. Returns (pooled, left_out): left_out lists the others
    (left_out_of_window).
    """
    quarters = sorted(quarters)
    results = results[results["quarter"].isin([quarter_date(q) for q in quarters])]
    coverage = results.groupby(RESULT_KEY)["quarter"].nunique()
    complete = coverage[coverage.eq(len(quarters))].index
    left_out = left_out_of_window(coverage, len(quarters))
    results = results.set_index(RESULT_KEY).loc[complete].reset_index()
    pooled = (
        results.groupby(RESULT_KEY)
        .agg(
            rv=("rv", "mean"),
            rv_quarter_sd=("rv", "std"),
            n_quarters=("rv", "size"),
            r2_sse=("r2_sse", "mean"),
            alpha_median=("alpha", "median"),
            n_test_firms=("n_test", "mean"),
        )
        .reset_index()
    )
    pooled["rv_se_quarters"] = pooled["rv_quarter_sd"] / np.sqrt(pooled["n_quarters"])
    order = {m: i for i, m in enumerate(LABELS)}
    pooled = pooled.sort_values(
        ["spec", "model", "n_dimensions"],
        key=lambda c: c.map(order) if c.name == "model" else c,
    ).reset_index(drop=True)
    pooled.insert(1, "label", pooled["model"].map(LABELS))
    pooled["first_quarter"] = quarters[0]
    pooled["last_quarter"] = quarters[-1]
    return pooled, left_out


def summarize(quarters=None, out_dir=OUT_DIR, log=print):
    """Pool the saved quarters into the summary table (Figures 5 and 6).

    One window per period (PERIODS): the quarters given (default:
    sample_quarters) that are in the period. A window with no quarter is
    skipped. Raises if a quarter has no saved results.
    """
    quarters = sorted(quarters if quarters is not None else sample_quarters())
    if not quarters:
        raise ValueError("No quarter to summarize")
    missing = [q for q in quarters if not output_path("results", q, out_dir).exists()]
    if missing:
        raise FileNotFoundError(
            f"No relative valuation results for {', '.join(missing)} in {out_dir}: "
            "run `uv run doit relative_valuation`"
        )
    results = pd.concat(
        [pd.read_parquet(output_path("results", q, out_dir)) for q in quarters],
        ignore_index=True,
    )
    windows = {p: [q for q in quarters if in_period(q, p)] for p in PERIODS}
    pooled, notes, left_out = [], {}, {}
    for window, qs in windows.items():
        if not qs:
            notes[window] = "no scored quarter in the window"
            continue
        table, left_out[window] = summarize_window(results, qs)
        pooled.append(table.assign(window=window))
        incomplete = [e for e in left_out[window] if e["n_quarters_scored"]]
        if incomplete:
            message = f"{window}: left out, not scored in every quarter: " + ", ".join(
                f"{e['model']} {e['spec']} K={e['n_dimensions']}" for e in incomplete
            )
            notes[window] = message
            warnings.warn(message, stacklevel=2)
        log(f"  {window}: {qs[0]} to {qs[-1]}, {len(qs)} quarters")
    table = pd.concat(pooled, ignore_index=True)
    path = summary_path("results", out_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(path, index=False)
    meta = {
        "benchmark": "relative_valuation",
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "quarters": quarters,
        "windows": windows,
        "periods": {p: list(PERIODS[p]["quarters"]) for p in PERIODS},
        "score": "eq. (15): mean over the quarters of the RV of each quarter",
        "notes": notes,
        # By window, the results left out of the summary: what the figures may
        # leave out (src/plots/relative_valuation_bars.py).
        "left_out": left_out,
        "inputs": {
            q: file_sha256(output_path("results", q, out_dir)) for q in quarters
        },
        "code": {
            "script": "src/benchmarks/relative_valuation/run_relative_valuation.py",
            **git_state(),
        },
        "versions": _versions(),
        "outputs": {
            "results": {"file": _shown(path, out_dir), "sha256": file_sha256(path)}
        },
    }
    meta_path = summary_metadata_path(out_dir)
    meta_path.write_text(json.dumps(meta, indent=2, default=_json_default) + "\n")
    return table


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
    group.add_argument("--quarter", help="quarter to score, such as 2022Q4")
    group.add_argument(
        "--summary", action="store_true", help="pool the saved quarters (Figure 5)"
    )
    group.add_argument(
        "--text",
        action="store_true",
        help="score the text-based embeddings in the cross section of --period "
        "(Figure 7)",
    )
    parser.add_argument(
        "--period",
        choices=tuple(PERIODS),
        default="replication",
        help="with --text: the period, whose cross section is scored",
    )
    parser.add_argument(
        "--quarters",
        nargs="+",
        help="with --summary: the quarters to pool (default: the sample's)",
    )
    args = parser.parse_args()
    if args.quarters and not args.summary:
        parser.error("--quarters goes with --summary")
    if args.period != "replication" and not args.text:
        parser.error("--period goes with --text")

    start = time.perf_counter()
    if args.summary:
        print("Relative valuation benchmark, summary")
        results = summarize(args.quarters)
        columns = ["window", "label", "spec", "n_dimensions", "rv", "rv_se_quarters"]
    elif args.text:
        quarter = text_quarter(args.period)
        check_text_quarter(quarter)
        print(f"Relative valuation benchmark, text-based embeddings, {quarter}")
        tables, checks = run_text(quarter)
        results = tables["results"]
        columns = ["label", "spec", "n_dimensions", "rv", "alpha", "r2_sse"]
        for message in checks["warnings"]:
            print(f"warning: {message}")
    else:
        print(f"Relative valuation benchmark, {args.quarter}")
        tables, checks = run(args.quarter)
        results = tables["results"]
        columns = ["label", "spec", "n_dimensions", "rv", "alpha", "r2_sse"]
        for message in checks["warnings"]:
            print(f"warning: {message}")
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(results[columns].round(4).to_string(index=False))
    print(f"{time.perf_counter() - start:.0f}s")
