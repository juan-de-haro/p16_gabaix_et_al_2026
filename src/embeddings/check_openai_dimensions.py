"""Download OpenAI embeddings of the firm names at K dimensions, to check truncation.

Figure 7 reduces the 3,072-dimensional OpenAI vectors to K = 4 and 10 by
keeping their first K dimensions and rescaling them to unit length
(run_relative_valuation.reduce_text). The paper instead asks the API for K
dimensions (Appendix D.2). This script makes the paper's request, so that
src/notebooks/03_openai_embedding_dimensions.ipynb.py can compare the two.

It asks text-embedding-3-large for every firm name of the quarter, in one
session, at:

    3,072 dimensions   again, to measure how much two calls differ anyway
    4 and 10           the paper's request for Figure 7

with the batching and rate limits of make_openai_embeddings.py. That is about
40,000 tokens (well under a cent) and about four minutes at the Free tier
limits.

Reads DATA_DIR/preprocessed/firm_names/YYYYQn.parquet. Writes, in
DATA_DIR/embeddings/openai_dimension_check/YYYYQn/:

    k3072.parquet, k4.parquet, k10.parquet   quarter, permco, emb_*, as returned
    metadata.json                            names hash, usage, when

These files are a check, not an input of any benchmark, and the saved
embeddings of make_openai_embeddings.py are never touched. The check is not
part of the default build: run it by name. The API is called only when its
files are missing or the firm names changed; --refresh calls it again.
Needs OPENAI_API_KEY in .env. Notebook 03 reads these files if they exist,
and skips the comparison with the API if not.

Usage, from the project root:

    uv run doit openai_dimension_check
    uv run python src/embeddings/check_openai_dimensions.py
"""

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from embeddings import make_openai_embeddings as oa
from embeddings import text_embeddings as te
from embeddings.make_rs_embeddings import embedding_table, file_sha256

OUT_DIR = te.OUT_DIR / "openai_dimension_check"
# The full request first: the reference for the call-to-call differences.
DIMENSIONS = (oa.N_DIMENSIONS, 4, 10)
SCRIPT = "src/embeddings/check_openai_dimensions.py"


def output_paths(quarter, out_dir=OUT_DIR):
    folder = Path(out_dir) / quarter
    tables = {k: folder / f"k{k}.parquet" for k in DIMENSIONS}
    return tables, folder / "metadata.json"


def available(quarter, out_dir=OUT_DIR):
    """True if the check of this quarter has been run (all its files exist)."""
    tables, meta_path = output_paths(quarter, out_dir)
    return meta_path.exists() and all(p.exists() for p in tables.values())


def load(quarter, out_dir=OUT_DIR):
    """{K: firms x K array} and the permcos, in the order of the saved files."""
    tables, _ = output_paths(quarter, out_dir)
    frames = {k: pd.read_parquet(path) for k, path in tables.items()}
    permcos = frames[oa.N_DIMENSIONS]["permco"].to_numpy()
    for k, frame in frames.items():
        if not (frame["permco"].to_numpy() == permcos).all():
            raise ValueError(f"k{k}.parquet has other firms or another order")
    return {
        k: f.filter(like="emb_").to_numpy(float) for k, f in frames.items()
    }, permcos


def is_up_to_date(quarter, names, out_dir=OUT_DIR):
    tables, meta_path = output_paths(quarter, out_dir)
    if not available(quarter, out_dir):
        return False
    meta = json.loads(meta_path.read_text())
    return meta["input"]["content_sha256"] == te.names_sha256(names) and all(
        meta["outputs"][f"k{k}"]["sha256"] == file_sha256(path)
        for k, path in tables.items()
    )


def run(
    quarter,
    client=None,
    limiter=None,
    names_dir=te.NAMES_DIR,
    out_dir=OUT_DIR,
    refresh=False,
):
    names = te.load_names(quarter, names_dir)
    if not refresh and is_up_to_date(quarter, names, out_dir):
        print(f"OpenAI dimension check {quarter}: up to date, no API call")
        return
    client = client or oa.make_client()
    limiter = limiter or te.RateLimiter(oa.RATE_LIMITS)
    tables, meta_path = output_paths(quarter, out_dir)
    tables[oa.N_DIMENSIONS].parent.mkdir(parents=True, exist_ok=True)
    date = pd.Period(quarter, freq="Q").end_time.normalize()
    texts = names[te.TEXT_COLUMN].tolist()
    usage = {}
    for k in DIMENSIONS:
        start = time.perf_counter()
        vectors, used = oa.embed(texts, client, limiter, dimensions=k)
        array = te.check_vectors(vectors, len(names), k)
        embedding_table("permco", names["permco"], array, date).to_parquet(
            tables[k], index=False
        )
        usage[f"k{k}"] = {**used, "seconds": round(time.perf_counter() - start, 1)}
        print(f"  K={k}: {used['requests']} requests, {used['total_tokens']:,} tokens")
    meta = {
        "quarter": quarter,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "provider_model": oa.PROVIDER_MODEL,
        "dimensions": list(DIMENSIONS),
        "input": {
            "file_sha256": file_sha256(Path(names_dir) / f"{quarter}.parquet"),
            "content_sha256": te.names_sha256(names),
            "n_firms": len(names),
        },
        "api": usage,
        "script": SCRIPT,
        "openai": oa._sdk_version(),
        "outputs": {
            f"k{k}": {"file": path.name, "sha256": file_sha256(path)}
            for k, path in tables.items()
        },
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    print(
        f"OpenAI dimension check {quarter}: {len(names):,} firms, "
        f"saved to {meta_path.parent}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--quarter", default=None, help="Quarter such as 2022Q4")
    parser.add_argument("--refresh", action="store_true", help="Call the API again")
    args = parser.parse_args()
    try:
        run(args.quarter or te.DEFAULT_QUARTER, refresh=args.refresh)
    except te.SetupError as error:
        sys.exit(f"openai_dimension_check: {error}")
