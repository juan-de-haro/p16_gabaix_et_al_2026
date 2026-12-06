"""Shared code of the text-based embeddings (Cohere and OpenAI).

Each provider has its own script, so the two downloads can run in parallel:

    make_openai_embeddings.py   text-embedding-3-large, 3,072 dimensions
    make_cohere_embeddings.py   embed-english-v3.0 (clustering), 1,024 dimensions

Both embed the CRSP company name of every firm in the preprocessed sample of one
quarter (Appendix D.2: "We use the list of CRSP company names to download the
embeddings as of 2022.Q4"). The name is `name` of
DATA_DIR/preprocessed/firm_names/YYYYQn.parquet: the CRSP `issuernm` of the
firm's largest share class at the quarter end, as is (upper case, not cleaned).

The text embeddings are current snapshots, so the paper uses them in a single
cross section, 2022Q4 (Section 5.2). The default quarter is
PAPER_CROSS_SECTION_QUARTER in settings.py, which stays 2022Q4 when the sample
period is extended, so the results compare with the paper.

Outputs follow the common format of design/04_models_and_benchmarks.md:

    DATA_DIR/embeddings/{model}/asset/YYYYQn.parquet     quarter, permco, emb_*
    DATA_DIR/embeddings/{model}/metadata/YYYYQn.json     what the run used

There are no investor or components tables: a text model embeds firms only, and
is not a PCA. The vectors are saved as the API returns them (not normalized
again); the metadata records the range of their L2 norms.

The APIs are called only when the saved output is missing or out of date (other
names, another provider model or a changed file). Pass --refresh to call them
again anyway. Saved embeddings are never replaced on their own: if they are
out of date, the script stops and keeps them (keep_saved), and only --refresh
replaces them.
"""

import hashlib
import json
import platform
import sys
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import pyarrow

from embeddings.make_rs_embeddings import embedding_table, file_sha256, git_state
from settings import PAPER_CROSS_SECTION_QUARTER, config

DATA_DIR = Path(config("DATA_DIR"))
NAMES_DIR = DATA_DIR / "preprocessed" / "firm_names"
OUT_DIR = DATA_DIR / "embeddings"

TABLES = ("asset",)
METADATA = "metadata"
TEXT_COLUMN = "name"
# Keep every rate limit at this share of the published value, as a margin for
# clock differences and for other use of the same key.
SAFETY = 0.8
DEFAULT_QUARTER = PAPER_CROSS_SECTION_QUARTER


class SetupError(RuntimeError):
    """Something a person must fix before the run: a missing key or input."""


# ---------------------------------------------------------------- input


def load_names(quarter, names_dir=NAMES_DIR):
    """Firm names of one quarter, sorted by permco; raises unless they are valid."""
    path = Path(names_dir) / f"{quarter}.parquet"
    if not path.exists():
        raise SetupError(
            f"No preprocessed firm names for {quarter} ({path}). Its quarter must "
            "be in the sample period (START_DATE to END_DATE in settings.py); "
            "then run `uv run doit preprocess`."
        )
    names = pd.read_parquet(path, columns=["quarter", "permco", TEXT_COLUMN])
    expected = pd.Period(quarter, freq="Q").end_time.normalize()
    if names.empty:
        raise ValueError(f"{path} is empty")
    if not (names["quarter"] == expected).all():
        raise ValueError(f"{path} has other quarter dates")
    if not names["permco"].is_unique:
        raise ValueError(f"{path}: permco is not unique")
    text = names[TEXT_COLUMN]
    if text.isna().any() or (text.astype(str).str.strip() == "").any():
        raise ValueError(f"{path} has missing or empty names")
    return names.sort_values("permco", ignore_index=True)


def names_sha256(names):
    """Hash of (permco, name), independent of row order and file format."""
    data = names[["permco", TEXT_COLUMN]].sort_values("permco")
    hashed = pd.util.hash_pandas_object(data, index=False).to_numpy()
    return hashlib.sha256(hashed.tobytes()).hexdigest()


def batches(items, size):
    """Consecutive slices of at most `size` items."""
    return [items[i : i + size] for i in range(0, len(items), size)]


# ---------------------------------------------------------------- rate limits


class RateLimiter:
    """Sliding one-minute window over several limits.

    `limits` maps a unit to its published limit per minute, for example
    {"requests": 100, "tokens": 40_000}. Each limit is scaled by `safety`.
    acquire() blocks until the next request fits under every limit, then
    records it.
    """

    WINDOW = 60.0

    def __init__(self, limits, safety=SAFETY, clock=time.monotonic, sleep=time.sleep):
        self.caps = {unit: limit * safety for unit, limit in limits.items()}
        self.clock = clock
        self.sleep = sleep
        self.events = deque()  # (time, {unit: amount})
        self.waited = 0.0

    def _used(self, unit):
        return sum(amounts.get(unit, 0) for _, amounts in self.events)

    def acquire(self, **amounts):
        for unit, amount in amounts.items():
            if unit not in self.caps:
                raise ValueError(f"No limit for {unit!r}")
            if amount > self.caps[unit]:
                raise ValueError(
                    f"One request needs {amount} {unit}, above the per-minute "
                    f"budget of {self.caps[unit]:.0f}: use smaller batches"
                )
        while True:
            now = self.clock()
            while self.events and now - self.events[0][0] >= self.WINDOW:
                self.events.popleft()
            if all(
                self._used(unit) + amount <= self.caps[unit]
                for unit, amount in amounts.items()
            ):
                self.events.append((now, dict(amounts)))
                return
            # Wait until the oldest request leaves the window.
            wait = self.WINDOW - (now - self.events[0][0])
            self.waited += wait
            self.sleep(wait)


# ---------------------------------------------------------------- output


def check_vectors(vectors, n_rows, n_dimensions):
    """Array of the vectors; raises unless the shape is right and all finite."""
    array = np.asarray(vectors, dtype=float)
    if array.shape != (n_rows, n_dimensions):
        raise ValueError(
            f"Expected {n_rows} x {n_dimensions} embeddings, got {array.shape}"
        )
    if not np.isfinite(array).all():
        raise ValueError("Embeddings have nonfinite values")
    return array


def output_paths(model, quarter, out_dir=OUT_DIR):
    model_dir = Path(out_dir) / model
    tables = {name: model_dir / name / f"{quarter}.parquet" for name in TABLES}
    return tables, model_dir / METADATA / f"{quarter}.json"


def has_saved(model, quarter, out_dir=OUT_DIR):
    """True if any file of a saved run of this model and quarter exists."""
    tables, meta_path = output_paths(model, quarter, out_dir)
    return meta_path.exists() or any(p.exists() for p in tables.values())


def keep_saved(model, quarter, script, out_dir=OUT_DIR):
    """Stop, without calling the API, if a saved run exists but is out of date.

    The saved embeddings are final: only --refresh replaces them. Call it after
    is_up_to_date returned False.
    """
    if not has_saved(model, quarter, out_dir):
        return
    _, meta_path = output_paths(model, quarter, out_dir)
    raise SetupError(
        f"the saved embeddings of {quarter} do not match the current firm "
        f"names, parameters or files (see {meta_path}). They are kept and "
        "not downloaded again. To replace them, run "
        f"`uv run python {script} --quarter {quarter} --refresh`."
    )


def is_up_to_date(model, quarter, names, parameters, out_dir=OUT_DIR):
    """True if the saved run embedded these names with these parameters."""
    tables, meta_path = output_paths(model, quarter, out_dir)
    if not meta_path.exists() or not all(p.exists() for p in tables.values()):
        return False
    meta = json.loads(meta_path.read_text())
    return (
        meta.get("input", {}).get("content_sha256") == names_sha256(names)
        and meta.get("parameters") == parameters
        and all(
            meta["outputs"][name]["sha256"] == file_sha256(path)
            for name, path in tables.items()
        )
    )


def save(
    model,
    quarter,
    names,
    vectors,
    *,
    parameters,
    api,
    script,
    sdk_versions,
    names_path,
    out_dir=OUT_DIR,
):
    """Write the asset table and the run metadata; return the asset table."""
    array = check_vectors(vectors, len(names), parameters["n_dimensions"])
    expected = pd.Period(quarter, freq="Q").end_time.normalize()
    table = embedding_table("permco", names["permco"], array, expected)
    tables, meta_path = output_paths(model, quarter, out_dir)
    tables["asset"].parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(tables["asset"], index=False)

    names_path = Path(names_path)
    try:
        shown_path = str(names_path.resolve().relative_to(DATA_DIR.resolve()))
    except ValueError:
        shown_path = names_path.name
    norms = np.linalg.norm(array, axis=1)
    meta = {
        "model": model,
        "quarter": quarter,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "input": {
            "path": shown_path,
            "text_column": TEXT_COLUMN,
            "file_sha256": file_sha256(names_path),
            "content_sha256": names_sha256(names),
            "n_firms": len(names),
        },
        "parameters": parameters,
        "api": api,
        "checks": {
            "l2_norm_min": float(norms.min()),
            "l2_norm_max": float(norms.max()),
        },
        "code": {"script": script, **git_state()},
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "pyarrow": pyarrow.__version__,
            **sdk_versions,
        },
        "outputs": {
            name: {"file": path.name, "sha256": file_sha256(path)}
            for name, path in tables.items()
        },
    }
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    return table


def api_key(name):
    """The key from .env or the environment; raises a clear error if missing."""
    key = config(name, default="")
    if not key:
        raise SetupError(f"{name} is not set: add it to .env (see .env.example)")
    return key
