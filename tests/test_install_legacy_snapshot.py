"""Verify opt-in snapshot installation preserves existing outputs."""

import pytest

from benchmarks.relative_valuation.install_legacy_snapshot import install


def test_install_is_idempotent(tmp_path):
    source, target = tmp_path / "source", tmp_path / "target"
    source.mkdir()
    (source / "figure.pdf").write_bytes(b"verified figure")
    install(source, target, ["figure.pdf"])
    install(source, target, ["figure.pdf"])
    assert (target / "figure.pdf").read_bytes() == b"verified figure"


def test_collision_fails_before_writing_anything(tmp_path):
    source, target = tmp_path / "source", tmp_path / "target"
    source.mkdir()
    target.mkdir()
    (source / "new.csv").write_bytes(b"new")
    (source / "figure.pdf").write_bytes(b"verified")
    (target / "figure.pdf").write_bytes(b"existing")
    with pytest.raises(FileExistsError, match="Refusing to replace"):
        install(source, target, ["new.csv", "figure.pdf"])
    assert not (target / "new.csv").exists()
    assert (target / "figure.pdf").read_bytes() == b"existing"
