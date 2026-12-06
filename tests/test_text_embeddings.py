"""Tests for the text-based embeddings (OpenAI and Cohere).

Unit tests use fake API clients, so they never call the APIs or need keys.
Output tests check the saved embeddings in DATA_DIR/embeddings against the
preprocessed firm names and are skipped when they do not exist yet.

    uv run pytest tests/test_text_embeddings.py
"""

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from embeddings import make_cohere_embeddings as cohere_script
from embeddings import make_openai_embeddings as openai_script
from embeddings import text_embeddings as te
from settings import PAPER_CROSS_SECTION_QUARTER, config

Q = "2022Q4"
QDATE = pd.Timestamp("2022-12-31")
SCRIPTS = {"openai": openai_script, "cohere": cohere_script}


def _names(n=10):
    return pd.DataFrame(
        {
            "quarter": QDATE,
            "permco": np.arange(n)[::-1] + 100,  # unsorted on purpose
            "name": [f"FIRM {i} INC" for i in range(n)],
        }
    )


def _write_names(tmp_path, names):
    names_dir = tmp_path / "firm_names"
    names_dir.mkdir()
    names.to_parquet(names_dir / f"{Q}.parquet", index=False)
    return names_dir


def _vector(text, n_dimensions):
    """Deterministic vector of a text, so tests can check the row order."""
    seed = int.from_bytes(text.encode(), "little") % 2**32
    return np.random.default_rng(seed).standard_normal(n_dimensions).tolist()


class FakeOpenAI:
    def __init__(self):
        self.calls = []
        self.embeddings = self

    def create(self, model, input, dimensions, encoding_format):
        self.calls.append(list(input))
        data = [
            SimpleNamespace(index=i, embedding=_vector(t, dimensions))
            for i, t in enumerate(input)
        ]
        return SimpleNamespace(
            data=data[::-1],  # out of order on purpose: the script sorts by index
            model=model,
            usage=SimpleNamespace(total_tokens=3 * len(input)),
        )


class FakeCohere:
    def __init__(self):
        self.calls = []

    def embed(self, texts, model, input_type, embedding_types, truncate):
        assert input_type == "clustering" and truncate == "NONE"
        self.calls.append(list(texts))
        floats = [_vector(t, cohere_script.N_DIMENSIONS) for t in texts]
        return SimpleNamespace(
            embeddings=SimpleNamespace(float_=floats),
            meta=SimpleNamespace(billed_units=SimpleNamespace(input_tokens=len(texts))),
        )


class FakeClock:
    def __init__(self):
        self.now = 0.0
        self.sleeps = []

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds


def _limiter(limits):
    clock = FakeClock()
    return te.RateLimiter(limits, clock=clock, sleep=clock.sleep), clock


# ---------------------------------------------------------------- input


def test_load_names_sorts_by_permco(tmp_path):
    names = te.load_names(Q, _write_names(tmp_path, _names()))
    assert names.permco.is_monotonic_increasing
    assert list(names.columns) == ["quarter", "permco", "name"]


@pytest.mark.parametrize(
    "corrupt, message",
    [
        (lambda n: pd.concat([n, n.iloc[[0]]]), "not unique"),
        (lambda n: n.assign(name=[""] + list(n.name[1:])), "empty"),
        (lambda n: n.assign(quarter=pd.Timestamp("2022-09-30")), "quarter"),
    ],
)
def test_load_names_rejects_bad_input(tmp_path, corrupt, message):
    with pytest.raises(ValueError, match=message):
        te.load_names(Q, _write_names(tmp_path, corrupt(_names())))


def test_names_sha256_ignores_row_order_and_detects_changes():
    names = _names()
    assert te.names_sha256(names) == te.names_sha256(names.sample(frac=1))
    changed = names.assign(name=names.name.str.lower())
    assert te.names_sha256(changed) != te.names_sha256(names)


def test_default_quarter_is_the_papers_cross_section():
    """Fixed at 2022Q4, whatever the sample period, to compare with the paper."""
    assert PAPER_CROSS_SECTION_QUARTER == "2022Q4"
    assert te.DEFAULT_QUARTER == PAPER_CROSS_SECTION_QUARTER


def test_load_names_explains_a_missing_quarter(tmp_path):
    with pytest.raises(te.SetupError, match="sample period"):
        te.load_names("2030Q4", tmp_path)


# ---------------------------------------------------------------- rate limiter


def test_rate_limiter_waits_when_the_window_is_full():
    limiter, clock = _limiter({"inputs": 100})  # 80 with the safety margin
    limiter.acquire(inputs=50)
    clock.now = 10.0
    limiter.acquire(inputs=30)  # 80: still fits
    assert clock.sleeps == []
    limiter.acquire(inputs=1)  # must wait for the first request to leave
    assert clock.sleeps == [50.0] and clock.now == 60.0


def test_rate_limiter_checks_every_limit():
    limiter, clock = _limiter({"requests": 10, "tokens": 1_000})
    for _ in range(8):
        limiter.acquire(requests=1, tokens=1)
    assert clock.sleeps == []
    limiter.acquire(requests=1, tokens=1)  # 9 requests > 8 allowed
    assert len(clock.sleeps) == 1


def test_rate_limiter_rejects_a_request_above_the_budget():
    limiter, _ = _limiter({"tokens": 100})
    with pytest.raises(ValueError, match="smaller batches"):
        limiter.acquire(tokens=81)


def test_published_limits_are_respected_for_the_real_sample_size():
    """2,100 names never put more than the safe budget in one minute."""
    texts = [f"COMPANY NUMBER {i:04d} HOLDINGS INC" for i in range(2_100)]
    for script, fake in ((openai_script, FakeOpenAI()), (cohere_script, FakeCohere())):
        limiter, clock = _limiter(script.RATE_LIMITS)
        history = []
        acquire = limiter.acquire

        def record(**amounts):
            acquire(**amounts)
            history.append((clock.now, amounts))

        limiter.acquire = record
        script.embed(texts, fake, limiter)
        times = [t for t, _ in history]
        assert len(times) == len(fake.calls)
        assert clock.now > 0  # 2,100 inputs do not fit in one minute's budget
        for unit, cap in limiter.caps.items():
            used = [a.get(unit, 0) for _, a in history]
            for t in times:
                in_window = sum(u for s, u in zip(times, used) if t - 60 < s <= t)
                assert in_window <= cap


# ---------------------------------------------------------------- providers


def test_openai_batches_and_keeps_input_order():
    texts = [f"FIRM {i}" for i in range(7)]
    fake = FakeOpenAI()
    limiter, _ = _limiter(openai_script.RATE_LIMITS)
    vectors, usage = openai_script.embed(texts, fake, limiter, batch_size=3)
    assert [len(c) for c in fake.calls] == [3, 3, 1]
    assert usage == {"requests": 3, "total_tokens": 21}
    for text, vector in zip(texts, vectors):
        assert vector == _vector(text, openai_script.N_DIMENSIONS)


def test_openai_token_bound_is_bytes():
    assert openai_script.token_bound("AB") == 2
    assert openai_script.token_bound("Ñ") == 2


def test_cohere_respects_the_call_size():
    texts = [f"FIRM {i}" for i in range(200)]
    fake = FakeCohere()
    limiter, _ = _limiter(cohere_script.RATE_LIMITS)
    vectors, usage = cohere_script.embed(texts, fake, limiter)
    assert [len(c) for c in fake.calls] == [96, 96, 8]
    assert usage == {"calls": 3, "billed_input_tokens": 200}
    assert vectors[150] == _vector("FIRM 150", cohere_script.N_DIMENSIONS)
    with pytest.raises(ValueError, match="batch_size"):
        cohere_script.embed(texts, fake, limiter, batch_size=97)


# ---------------------------------------------------------------- run


@pytest.mark.parametrize("model", SCRIPTS)
def test_run_writes_common_format_and_metadata(tmp_path, model):
    script = SCRIPTS[model]
    names = _names()
    names_dir = _write_names(tmp_path, names)
    fake = FakeOpenAI() if model == "openai" else FakeCohere()
    limiter, _ = _limiter(script.RATE_LIMITS)
    table = script.run(Q, fake, limiter, names_dir, tmp_path / "out")

    emb = [f"emb_{k}" for k in range(script.N_DIMENSIONS)]
    asset = pd.read_parquet(tmp_path / "out" / model / "asset" / f"{Q}.parquet")
    pd.testing.assert_frame_equal(asset, table)
    assert list(asset.columns) == ["quarter", "permco"] + emb
    assert (asset.quarter == QDATE).all()
    assert asset.permco.is_monotonic_increasing
    assert set(asset.permco) == set(names.permco)
    # Each firm has the vector of its own name.
    by_permco = names.set_index("permco").name
    first = asset.iloc[0]
    expected = _vector(by_permco[first.permco], script.N_DIMENSIONS)
    np.testing.assert_allclose(first[emb].to_numpy(dtype=float), expected)

    meta = json.loads((tmp_path / "out" / model / "metadata" / f"{Q}.json").read_text())
    assert meta["model"] == model and meta["quarter"] == Q
    assert meta["parameters"] == script.PARAMETERS
    assert meta["input"]["content_sha256"] == te.names_sha256(names)
    assert meta["input"]["n_firms"] == len(names)
    assert meta["outputs"]["asset"]["sha256"] == te.file_sha256(
        tmp_path / "out" / model / "asset" / f"{Q}.parquet"
    )
    assert set(meta["code"]) >= {"commit", "dirty"}
    assert "api_key" not in json.dumps(meta).lower()


@pytest.mark.parametrize("model", SCRIPTS)
def test_run_skips_the_api_when_up_to_date(tmp_path, model):
    script = SCRIPTS[model]
    names_dir = _write_names(tmp_path, _names())
    make_fake = FakeOpenAI if model == "openai" else FakeCohere
    out = tmp_path / "out"
    limiter, _ = _limiter(script.RATE_LIMITS)
    script.run(Q, make_fake(), limiter, names_dir, out)

    second = make_fake()
    assert script.run(Q, second, limiter, names_dir, out) is None
    assert second.calls == []
    # --refresh calls the API again.
    script.run(Q, second, limiter, names_dir, out, refresh=True)
    assert second.calls


@pytest.mark.parametrize("model", SCRIPTS)
def test_keeps_saved_embeddings_when_the_names_change(tmp_path, model):
    """The saved embeddings are final: new names stop the script, with no API
    call and the files untouched, until --refresh."""
    script = SCRIPTS[model]
    make_fake = FakeOpenAI if model == "openai" else FakeCohere
    names_dir = _write_names(tmp_path, _names())
    out = tmp_path / "out"
    limiter, _ = _limiter(script.RATE_LIMITS)
    script.run(Q, make_fake(), limiter, names_dir, out)
    tables, meta_path = te.output_paths(model, Q, out)
    before = {p: p.read_bytes() for p in [*tables.values(), meta_path]}

    _names().assign(name=lambda n: n.name + " CORP").to_parquet(
        names_dir / f"{Q}.parquet", index=False
    )
    again = make_fake()
    with pytest.raises(te.SetupError, match="--refresh"):
        script.run(Q, again, limiter, names_dir, out)
    assert again.calls == []
    assert {p: p.read_bytes() for p in before} == before

    # A partial save counts as saved too.
    meta_path.unlink()
    with pytest.raises(te.SetupError, match="They are kept"):
        script.run(Q, again, limiter, names_dir, out)
    assert again.calls == []

    script.run(Q, again, limiter, names_dir, out, refresh=True)
    assert again.calls


def test_save_rejects_wrong_shape(tmp_path):
    names = _names(3)
    with pytest.raises(ValueError, match="Expected"):
        te.save(
            "openai",
            Q,
            names,
            [[0.0, 1.0]] * 2,
            parameters={"n_dimensions": 2},
            api={},
            script="x",
            sdk_versions={},
            names_path=_write_names(tmp_path, names) / f"{Q}.parquet",
            out_dir=tmp_path / "out",
        )


def test_missing_key_gives_a_clear_error(monkeypatch):
    monkeypatch.setattr(te, "config", lambda name, default=None: "")
    with pytest.raises(te.SetupError, match="OPENAI_API_KEY is not set"):
        te.api_key("OPENAI_API_KEY")


@pytest.mark.parametrize(
    "model, key", [("openai", "OPENAI_API_KEY"), ("cohere", "COHERE_API_KEY")]
)
def test_script_exits_with_a_clear_message(tmp_path, model, key):
    """Without a key or without input, the script fails in one line, no traceback.

    The key is set to empty, so the API is never called.
    """
    script = Path(__file__).resolve().parents[1] / "src" / "embeddings"
    script = script / f"make_{model}_embeddings.py"
    env = {**os.environ, "DATA_DIR": str(tmp_path), key: ""}

    def run():
        return subprocess.run(
            [sys.executable, str(script)], env=env, capture_output=True, text=True
        )

    missing_input = run()
    assert missing_input.returncode == 1
    assert "No preprocessed firm names for 2022Q4" in missing_input.stderr
    assert "Traceback" not in missing_input.stderr

    names_dir = tmp_path / "preprocessed" / "firm_names"
    names_dir.mkdir(parents=True)
    _names().to_parquet(names_dir / f"{Q}.parquet", index=False)
    missing_key = run()
    assert missing_key.returncode == 1
    assert f"{model}: {key} is not set" in missing_key.stderr
    assert "Traceback" not in missing_key.stderr


# ---------------------------------------------------------------- saved outputs

DATA_DIR = Path(config("DATA_DIR"))
SAVED = sorted(
    p for m in SCRIPTS for p in DATA_DIR.glob(f"embeddings/{m}/asset/*.parquet")
)


@pytest.mark.skipif(not SAVED, reason="no saved text embeddings")
@pytest.mark.parametrize(
    "asset_path", SAVED, ids=[f"{p.parts[-3]}-{p.stem}" for p in SAVED]
)
def test_saved_text_embeddings_match_preprocessed_firms(asset_path):
    quarter, model_dir = asset_path.stem, asset_path.parents[1]
    script = SCRIPTS[model_dir.name]
    names = te.load_names(quarter)
    asset = pd.read_parquet(asset_path)
    assert list(asset.permco) == list(names.permco)
    emb = [c for c in asset.columns if c.startswith("emb_")]
    assert len(emb) == script.N_DIMENSIONS
    assert np.isfinite(asset[emb].to_numpy()).all()

    meta = json.loads((model_dir / te.METADATA / f"{quarter}.json").read_text())
    assert meta["parameters"] == script.PARAMETERS
    assert meta["input"]["content_sha256"] == te.names_sha256(names), (
        "the firm names changed since the embeddings were downloaded"
    )
    assert meta["outputs"]["asset"]["sha256"] == te.file_sha256(asset_path)
