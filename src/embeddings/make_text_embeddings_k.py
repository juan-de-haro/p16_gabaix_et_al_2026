"""Reduce the text-based embeddings to K = 4 and 10 dimensions (Figure 7).

The relative valuation benchmark scores the text-based embeddings at the base
and large dimensions of the holdings-based ones (Section 7.1, Figure 7). The
saved vectors (text_embeddings.py) have 3,072 (OpenAI) and 1,024 (Cohere)
dimensions, so this step reduces them first, with no API call:

    openai       the first K dimensions, rescaled to unit length. For the
                 text-embedding-3 models this is the vector the API returns at
                 K dimensions, which the paper downloads (Appendix D.2);
                 src/notebooks/03_openai_embedding_dimensions.ipynb.py checks it
    cohere       a K-dimensional UMAP of the firms, as in the paper (Appendix
                 D.2), with UMAP_PARAMS (the paper gives none) and seed SEED;
                 src/notebooks/02_umap_cohere_embeddings.ipynb.py explains them
    openai_pca   the first K principal components across the firms, a
    cohere_pca   diagnostic (embeddings.pca.principal_components, as Figure 4)

UMAP and truncation are not nested in K (UMAP is a new fit for each K, and
truncation rescales), so each K is saved on its own, inside the folder of its
source, next to the full-size vectors, in a subfolder named by the reduction
and K ({method}_k{K}):

    DATA_DIR/embeddings/cohere/asset/YYYYQn.parquet        full size (1,024)
    DATA_DIR/embeddings/cohere/metadata/YYYYQn.json
    DATA_DIR/embeddings/cohere/umap_k4/asset/YYYYQn.parquet     quarter, permco, emb_*
    DATA_DIR/embeddings/cohere/umap_k4/metadata/YYYYQn.json     what the run used
    DATA_DIR/embeddings/cohere/{umap_k10,pca_k4,pca_k10}/...
    DATA_DIR/embeddings/openai/{truncate_k4,truncate_k10,pca_k4,pca_k10}/...

A reduced model is named after its folder: cohere/umap_k4 (model_name).

Reads DATA_DIR/embeddings/{openai,cohere}/{asset,metadata}/YYYYQn.* and
DATA_DIR/preprocessed/firm_names/YYYYQn.parquet, and stops if the saved text
embeddings were made from other firm names than the file on disk (a name can
change while its permco stays the same), or if their asset file changed since
their metadata was written. The firms are sorted by permco. The metadata
records the hashes of the source files and of the firm names, which the
benchmark checks (run_relative_valuation.load_text).

Only PAPER_CROSS_SECTION_QUARTER (settings.py) by default, the quarter of the
text embeddings.

Usage, from the project root (or `uv run doit text_embeddings_k`):

    uv run python src/embeddings/make_text_embeddings_k.py
    uv run python src/embeddings/make_text_embeddings_k.py --model cohere --dimensions 4
"""

import argparse
import json
import platform
import sys
import time
import warnings
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import pyarrow
import sklearn
from threadpoolctl import threadpool_limits

from embeddings.make_rs_embeddings import embedding_table, file_sha256, git_state
from embeddings.pca import principal_components
from embeddings.text_embeddings import load_names, names_sha256
from settings import PAPER_CROSS_SECTION_QUARTER, config

DATA_DIR = Path(config("DATA_DIR"))
SCRIPT = "src/embeddings/make_text_embeddings_k.py"

TABLES = ("asset",)
METADATA = "metadata"
SOURCES = ("cohere", "openai")
# The base and large dimensions of Figures 5-7 (BASE_K, LARGE_K of the
# relative valuation benchmark).
DIMENSIONS = (4, 10)
# Each reduced model: (source, reduction of reduce_text).
REDUCTIONS = {
    "cohere": ("cohere", "umap"),
    "openai": ("openai", "truncate"),
    "cohere_pca": ("cohere", "pca"),
    "openai_pca": ("openai", "pca"),
}
# The seed of the UMAP fits, the project's seed.
SEED = 32800
# UMAP of the Cohere vectors. The paper gives no parameters. With 100
# neighbours (the umap-learn default is 15) the layout keeps more of the
# global structure of the vectors, and the Cohere scores come close to the
# paper's (0.126 at K = 4, 0.110 at K = 10); min_dist 0 (default 0.1) lets
# neighbours sit together. The Euclidean metric (the default) ranks the
# unit-length Cohere vectors as cosine similarity does. With the fixed seed
# SEED the embedding is reproducible (umap-learn then runs on one thread).
# Documented in src/notebooks/02_umap_cohere_embeddings.ipynb.py.
UMAP_PARAMS = {"n_neighbors": 100, "min_dist": 0.0, "metric": "euclidean"}


# ---------------------------------------------------------------- paths


def folder_name(name, k):
    """Subfolder of a reduced model in the folder of its source: umap_k4."""
    return f"{REDUCTIONS[name][1]}_k{k}"


def model_name(name, k):
    """Name of a reduced model, its folder in DATA_DIR/embeddings: cohere/umap_k4."""
    return f"{REDUCTIONS[name][0]}/{folder_name(name, k)}"


def names_path(quarter, data_dir=DATA_DIR):
    """The firm names the text embeddings of a quarter embed."""
    return Path(data_dir) / "preprocessed" / "firm_names" / f"{quarter}.parquet"


def source_paths(quarter, data_dir=DATA_DIR):
    """{source: {"asset": path, "metadata": path}}: the saved text embeddings."""
    out = Path(data_dir) / "embeddings"
    return {
        source: {
            "asset": out / source / "asset" / f"{quarter}.parquet",
            METADATA: out / source / METADATA / f"{quarter}.json",
        }
        for source in SOURCES
    }


def output_paths(name, k, quarter, data_dir=DATA_DIR):
    """{"asset": path, "metadata": path} of a reduced model."""
    folder = Path(data_dir) / "embeddings" / REDUCTIONS[name][0] / folder_name(name, k)
    return {
        "asset": folder / "asset" / f"{quarter}.parquet",
        METADATA: folder / METADATA / f"{quarter}.json",
    }


def all_output_paths(quarter, data_dir=DATA_DIR, dimensions=DIMENSIONS):
    """{model_name: paths} of every reduced model at every K."""
    return {
        model_name(name, k): output_paths(name, k, quarter, data_dir)
        for k in dimensions
        for name in REDUCTIONS
    }


def _shown(path, data_dir):
    try:
        return Path(path).resolve().relative_to(Path(data_dir).resolve()).as_posix()
    except ValueError:
        return Path(path).name


# ---------------------------------------------------------------- inputs


def load_sources(quarter, permcos=None, data_dir=DATA_DIR, sources=SOURCES):
    """The saved text vectors of each source, and the hashes of their files.

    Returns (permcos, vectors, hashes): vectors maps each source to a
    firms x M array, in the order of permcos (default: the firms of the
    sources, sorted). Raises if a source embedded other firm names than the
    preprocessed ones on disk, if its asset file changed since its metadata
    was written, or if it covers other firms than permcos (or than the other
    source).
    """
    path = names_path(quarter, data_dir)
    names_hash = names_sha256(load_names(quarter, path.parent))
    hashes = {"firm_names": file_sha256(path), "firm_names:content": names_hash}
    tables = {}
    for source, files in source_paths(quarter, data_dir).items():
        if source not in sources:
            continue
        meta = json.loads(Path(files[METADATA]).read_text())
        if meta.get("input", {}).get("content_sha256") != names_hash:
            raise ValueError(
                f"{quarter} {source}: the text embeddings were made from other "
                f"firm names than {path.name} on disk (stale firm names); "
                "rerun `uv run doit text_embeddings`"
            )
        asset_hash = file_sha256(files["asset"])
        if meta["outputs"]["asset"]["sha256"] != asset_hash:
            raise ValueError(f"{quarter} {source}: asset output hash mismatch")
        tables[source] = pd.read_parquet(files["asset"]).set_index("permco")
        hashes[f"{source}:asset"] = asset_hash
        hashes[f"{source}:metadata"] = file_sha256(files[METADATA])
    if permcos is None:
        permcos = np.sort(next(iter(tables.values())).index.to_numpy())
    permcos = np.asarray(permcos)
    vectors = {}
    for source, table in tables.items():
        if set(table.index) != set(permcos):
            raise ValueError(
                f"{quarter} {source}: the text embeddings cover other firms "
                f"({len(table):,} vs {len(permcos):,}); rerun "
                "`uv run doit text_embeddings`"
            )
        vectors[source] = table.loc[permcos].filter(like="emb_").to_numpy(float)
    return permcos, vectors, hashes


# ---------------------------------------------------------------- reduction


def reduce_text(vectors, method, k):
    """Reduce firms x M text vectors to firms x k.

    truncate: the first k dimensions, rescaled to unit length. OpenAI's
        text-embedding-3 vectors are ordered so that this equals the vector
        the API returns at k dimensions (Appendix D.2 of the paper).
    umap: a k-dimensional UMAP embedding of the firms (UMAP_PARAMS, seed
        SEED), how the paper reduces the Cohere vectors (Appendix D.2). A new
        fit for each k: the dimensions at k = 4 are not the first 4 at k = 10.
    pca: the first k principal components across the firms, ordered by
        variance (embeddings.pca.principal_components, as Figure 4).
        Not standardized: the ridge standardizes every model.
    """
    vectors = np.asarray(vectors, dtype=float)
    if method == "truncate":
        part = vectors[:, :k]
        norms = np.linalg.norm(part, axis=1, keepdims=True)
        if (norms <= 0).any():
            raise ValueError("A text vector is zero in its first dimensions")
        return part / norms
    if method == "umap":
        import umap

        # umap-learn warns that a fixed seed forces one thread: that is intended.
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", message="n_jobs value", category=UserWarning
            )
            reducer = umap.UMAP(n_components=k, random_state=SEED, **UMAP_PARAMS)
            return reducer.fit_transform(vectors).astype(float)
    if method == "pca":
        return principal_components(vectors, k)
    raise ValueError(f"Unknown reduction: {method}")


def reduced_table(quarter, permcos, vectors, name, k):
    """The asset table of a reduced model: quarter, permco, emb_0 ... emb_{k-1}."""
    source, method = REDUCTIONS[name]
    reduced = reduce_text(vectors[source], method, k)
    if reduced.shape != (len(permcos), k) or not np.isfinite(reduced).all():
        raise ValueError(f"{quarter} {model_name(name, k)}: bad reduced vectors")
    date = pd.Period(quarter, freq="Q").end_time.normalize()
    return embedding_table("permco", permcos, reduced, date)


def parameters(name, k):
    """What a reduced model is: recorded in its metadata."""
    source, method = REDUCTIONS[name]
    out = {"source": source, "reduction": method, "n_dimensions": k}
    if method == "umap":
        out["umap"] = {**UMAP_PARAMS, "random_state": SEED}
    return out


# ---------------------------------------------------------------- output


def save(quarter, name, k, table, hashes, data_dir=DATA_DIR, seconds=None):
    """Write the asset table and its metadata; return their paths."""
    source, method = REDUCTIONS[name]
    paths = output_paths(name, k, quarter, data_dir)
    paths["asset"].parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(paths["asset"], index=False)
    sources = source_paths(quarter, data_dir)[source]
    versions = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "pyarrow": pyarrow.__version__,
        "scikit-learn": sklearn.__version__,
    }
    if method == "umap":
        versions["umap-learn"] = version("umap-learn")
    meta = {
        "model": model_name(name, k),
        "quarter": quarter,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seconds": None if seconds is None else round(seconds, 1),
        "input": {
            f"{source}:{kind}": {
                "path": _shown(path, data_dir),
                "file_sha256": hashes[f"{source}:{kind}"],
            }
            for kind, path in sources.items()
        }
        | {
            "firm_names": {
                "path": _shown(names_path(quarter, data_dir), data_dir),
                "file_sha256": hashes["firm_names"],
                "content_sha256": hashes["firm_names:content"],
                "n_firms": len(table),
            }
        },
        "parameters": parameters(name, k),
        "code": {"script": SCRIPT, **git_state()},
        "versions": versions,
        "outputs": {
            "asset": {
                "file": paths["asset"].name,
                "sha256": file_sha256(paths["asset"]),
            }
        },
    }
    paths[METADATA].parent.mkdir(parents=True, exist_ok=True)
    paths[METADATA].write_text(json.dumps(meta, indent=2) + "\n")
    return paths


def run(
    quarter=PAPER_CROSS_SECTION_QUARTER,
    names=tuple(REDUCTIONS),
    dimensions=DIMENSIONS,
    data_dir=DATA_DIR,
    log=print,
):
    """Reduce and save the given models at the given K; return their paths."""
    sources = {REDUCTIONS[name][0] for name in names}
    permcos, vectors, hashes = load_sources(quarter, data_dir=data_dir, sources=sources)
    out = {}
    # One BLAS thread, as the benchmark: the PCA does not depend on the cores.
    with threadpool_limits(limits=1):
        for k in dimensions:
            for name in names:
                start = time.perf_counter()
                table = reduced_table(quarter, permcos, vectors, name, k)
                seconds = time.perf_counter() - start
                out[model_name(name, k)] = save(
                    quarter, name, k, table, hashes, data_dir, seconds
                )
                log(f"  {model_name(name, k)}: {len(table):,} firms, {seconds:.0f}s")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--quarter", default=PAPER_CROSS_SECTION_QUARTER)
    parser.add_argument(
        "--model",
        choices=list(REDUCTIONS),
        nargs="+",
        default=list(REDUCTIONS),
        help="reduced models to write (default: all)",
    )
    parser.add_argument(
        "--dimensions",
        type=int,
        choices=list(DIMENSIONS),
        nargs="+",
        default=list(DIMENSIONS),
        help="K values to write (default: all)",
    )
    args = parser.parse_args()
    print(
        f"Text embeddings at K = {', '.join(map(str, args.dimensions))}, {args.quarter}"
    )
    run(args.quarter, tuple(args.model), tuple(args.dimensions))
