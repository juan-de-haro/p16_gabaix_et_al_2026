"""Download Cohere text embeddings of the firm names, one quarter.

Appendix D.2 of Gabaix, Koijen, Richmond and Yogo: embed-english-v3.0 with the
clustering embeddings ("since our application is to identify similar firms"),
1,024 dimensions.

API limits (checked 2026-12-03):

- Per call: at most 96 texts (https://docs.cohere.com/reference/embed); 512
  tokens per text for embed-english-v3.0 (https://docs.cohere.com/docs/cohere-embed).
- Per minute: 2,000 inputs for both trial and production keys
  (https://docs.cohere.com/docs/rate-limits).
- Trial keys: 1,000 API calls per month (same page). One run of ~2,100 names
  takes 22 calls.

The script stays at SAFETY (80%) of 2,000 inputs per minute, so ~2,100 names
take about a minute and a half. truncate="NONE" makes the API fail instead of
silently cutting a long text. On a 429 the SDK retries MAX_RETRIES times,
following Retry-After.

embed-english-v3.0 may be retired in 2027 (third-party trackers list
2027-02-15; Cohere's docs did not give a date on 2026-12-03). Download it once
and keep the file: the script does not call the API again while the output is
up to date.

Reads DATA_DIR/preprocessed/firm_names/YYYYQn.parquet. Writes
DATA_DIR/embeddings/cohere/{asset,metadata}/YYYYQn.* (see text_embeddings.py).
Needs COHERE_API_KEY in .env.

The saved embeddings are final: the script calls the API only when there are
none. If they no longer match the firm names (or the parameters, or a file
changed), it stops with a message and keeps them; --refresh replaces them.

Usage, from the project root:

    uv run python src/embeddings/make_cohere_embeddings.py  # 2022Q4, see settings.py
    uv run python src/embeddings/make_cohere_embeddings.py --quarter 2023Q4
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from embeddings import text_embeddings as te

MODEL = "cohere"
PROVIDER_MODEL = "embed-english-v3.0"
INPUT_TYPE = "clustering"
N_DIMENSIONS = 1024
BATCH_SIZE = 96
MAX_TEXTS_PER_CALL = 96
RATE_LIMITS = {"inputs": 2_000}
MAX_RETRIES = 5
KEY = "COHERE_API_KEY"
SCRIPT = "src/embeddings/make_cohere_embeddings.py"

PARAMETERS = {
    "provider": "cohere",
    "provider_model": PROVIDER_MODEL,
    "n_dimensions": N_DIMENSIONS,
    "input_type": INPUT_TYPE,
    "embedding_types": ["float"],
    "truncate": "NONE",
}


def embed(texts, client, limiter, batch_size=BATCH_SIZE):
    """Embed the texts in order; return the vectors and API usage."""
    if not 0 < batch_size <= MAX_TEXTS_PER_CALL:
        raise ValueError(f"batch_size must be between 1 and {MAX_TEXTS_PER_CALL}")
    vectors, input_tokens, calls = [], 0, 0
    for batch in te.batches(list(texts), batch_size):
        limiter.acquire(inputs=len(batch))
        response = client.embed(
            texts=batch,
            model=PROVIDER_MODEL,
            input_type=INPUT_TYPE,
            embedding_types=["float"],
            truncate="NONE",
        )
        calls += 1
        floats = response.embeddings.float_
        if floats is None or len(floats) != len(batch):
            raise ValueError("The response does not have one embedding per input")
        vectors.extend(floats)
        billed = getattr(getattr(response, "meta", None), "billed_units", None)
        input_tokens += int(getattr(billed, "input_tokens", None) or 0)
    return vectors, {"calls": calls, "billed_input_tokens": input_tokens}


def make_client():
    import cohere

    return cohere.ClientV2(api_key=te.api_key(KEY), max_retries=MAX_RETRIES)


def run(
    quarter,
    client=None,
    limiter=None,
    names_dir=te.NAMES_DIR,
    out_dir=te.OUT_DIR,
    refresh=False,
):
    """Embed the names of one quarter if there are no saved embeddings.

    Returns the asset table, or None if nothing had to be done. Raises
    SetupError, without calling the API, if saved embeddings exist but are out
    of date: they are replaced only with refresh=True.
    """
    names = te.load_names(quarter, names_dir)
    if not refresh and te.is_up_to_date(MODEL, quarter, names, PARAMETERS, out_dir):
        print(f"{MODEL} {quarter}: up to date, no API call (--refresh to redo)")
        return None
    if not refresh:
        te.keep_saved(MODEL, quarter, SCRIPT, out_dir)
    client = client or make_client()
    limiter = limiter or te.RateLimiter(RATE_LIMITS)
    start = time.perf_counter()
    vectors, usage = embed(names[te.TEXT_COLUMN].tolist(), client, limiter)
    usage["seconds"] = round(time.perf_counter() - start, 1)
    usage["rate_limit_wait_seconds"] = round(limiter.waited, 1)
    table = te.save(
        MODEL,
        quarter,
        names,
        vectors,
        parameters=PARAMETERS,
        api={
            **usage,
            "batch_size": BATCH_SIZE,
            "rate_limits_per_minute": RATE_LIMITS,
            "safety": te.SAFETY,
        },
        script=SCRIPT,
        sdk_versions={"cohere": _sdk_version()},
        names_path=Path(names_dir) / f"{quarter}.parquet",
        out_dir=out_dir,
    )
    print(
        f"{MODEL} {quarter}: {len(table):,} firms x {N_DIMENSIONS} dimensions, "
        f"{usage['calls']} calls, {usage['billed_input_tokens']:,} tokens, "
        f"{usage['seconds']}s"
    )
    return table


def _sdk_version():
    try:
        import cohere

        return cohere.__version__
    except ImportError:
        return None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--quarter", default=None, help="Quarter such as 2022Q4")
    parser.add_argument(
        "--refresh", action="store_true", help="Call the API even if up to date"
    )
    args = parser.parse_args()
    try:
        run(args.quarter or te.DEFAULT_QUARTER, refresh=args.refresh)
    except te.SetupError as error:
        sys.exit(f"{MODEL}: {error}")
