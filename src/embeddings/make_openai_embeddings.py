"""Download OpenAI text embeddings of the firm names, one quarter.

Appendix D.2 of Gabaix, Koijen, Richmond and Yogo: text-embedding-3-large,
the full 3,072 dimensions (Figure 4 uses M = 3,072). The 4 and 10 dimensional
versions of Figure 7 do not need another download: for the text-embedding-3
models, asking for fewer dimensions is the same as keeping the first ones and
normalizing again.

API limits (checked 2026-12-03):

- Per request: at most 2,048 inputs, 8,192 tokens per input, 300,000 tokens
  in total (https://developers.openai.com/api/reference/resources/embeddings/methods/create).
- Per minute, text-embedding-3-large, Free tier (the lowest): 100 requests and
  40,000 tokens (https://developers.openai.com/api/docs/models/text-embedding-3-large).

The script stays at SAFETY (80%) of the Free tier limits whatever the key's
tier. It bounds the tokens of a request by the UTF-8 bytes of its texts, which
is an upper bound for a byte-level BPE tokenizer, so it never needs tiktoken.
~2,100 names of ~19 characters take 5 requests and about a minute. On a 429 the
SDK retries MAX_RETRIES times, following Retry-After.

Reads DATA_DIR/preprocessed/firm_names/YYYYQn.parquet. Writes
DATA_DIR/embeddings/openai/{asset,metadata}/YYYYQn.* (see text_embeddings.py).
Needs OPENAI_API_KEY in .env.

The saved embeddings are final: the script calls the API only when there are
none. If they no longer match the firm names (or the parameters, or a file
changed), it stops with a message and keeps them; --refresh replaces them.

Usage, from the project root:

    uv run python src/embeddings/make_openai_embeddings.py  # 2022Q4, see settings.py
    uv run python src/embeddings/make_openai_embeddings.py --quarter 2023Q4
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from embeddings import text_embeddings as te

MODEL = "openai"
PROVIDER_MODEL = "text-embedding-3-large"
N_DIMENSIONS = 3072
BATCH_SIZE = 512
MAX_INPUTS_PER_REQUEST = 2048
MAX_TOKENS_PER_INPUT = 8192
MAX_TOKENS_PER_REQUEST = 300_000
RATE_LIMITS = {"requests": 100, "tokens": 40_000}
MAX_RETRIES = 5
KEY = "OPENAI_API_KEY"
SCRIPT = "src/embeddings/make_openai_embeddings.py"

PARAMETERS = {
    "provider": "openai",
    "provider_model": PROVIDER_MODEL,
    "n_dimensions": N_DIMENSIONS,
    "encoding_format": "float",
}


def token_bound(text):
    """Upper bound on the tokens of a text: each BPE token is at least one byte."""
    return len(text.encode("utf-8"))


def embed(texts, client, limiter, batch_size=BATCH_SIZE, dimensions=N_DIMENSIONS):
    """Embed the texts in order; return the vectors and API usage.

    dimensions is the API's `dimensions` option: N_DIMENSIONS for the saved
    embeddings, fewer only for check_openai_dimensions.py.
    """
    if not 0 < batch_size <= MAX_INPUTS_PER_REQUEST:
        raise ValueError(f"batch_size must be between 1 and {MAX_INPUTS_PER_REQUEST}")
    too_long = [t for t in texts if token_bound(t) > MAX_TOKENS_PER_INPUT]
    if too_long:
        raise ValueError(
            f"{len(too_long)} texts may exceed {MAX_TOKENS_PER_INPUT} tokens"
        )

    vectors, total_tokens, requests = [], 0, 0
    for batch in te.batches(list(texts), batch_size):
        tokens = sum(token_bound(t) for t in batch)
        if tokens > MAX_TOKENS_PER_REQUEST:
            raise ValueError("A batch may exceed the tokens of one request")
        limiter.acquire(requests=1, tokens=tokens)
        response = client.embeddings.create(
            model=PROVIDER_MODEL,
            input=batch,
            dimensions=dimensions,
            encoding_format="float",
        )
        requests += 1
        data = sorted(response.data, key=lambda d: d.index)
        if [d.index for d in data] != list(range(len(batch))):
            raise ValueError("The response does not have one embedding per input")
        if response.model and not response.model.startswith(PROVIDER_MODEL):
            raise ValueError(f"Asked for {PROVIDER_MODEL}, got {response.model}")
        vectors.extend(d.embedding for d in data)
        total_tokens += response.usage.total_tokens
    return vectors, {"requests": requests, "total_tokens": total_tokens}


def make_client():
    from openai import OpenAI

    return OpenAI(api_key=te.api_key(KEY), max_retries=MAX_RETRIES)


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
        sdk_versions={"openai": _sdk_version()},
        names_path=Path(names_dir) / f"{quarter}.parquet",
        out_dir=out_dir,
    )
    print(
        f"{MODEL} {quarter}: {len(table):,} firms x {N_DIMENSIONS} dimensions, "
        f"{usage['requests']} requests, {usage['total_tokens']:,} tokens, "
        f"{usage['seconds']}s"
    )
    return table


def _sdk_version():
    try:
        import openai

        return openai.__version__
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
