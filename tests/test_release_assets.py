"""Unit tests for release_assets split, reassemble, and SHA-256 verification."""

from pathlib import Path

import pytest

from sky_high_reasoning.reasoner.release_assets import (
    build_release_chunks,
    parse_sha256sums,
    reassemble_parts,
    sha256_file,
)


def test_split_reassemble_and_sha256_roundtrip(tmp_path: Path):
    src = tmp_path / "dummy.gguf"
    payload = b"SKYHIGH_GGUF_HEADER" * 5000
    src.write_bytes(payload)

    res = build_release_chunks(
        [src],
        parts_dir=tmp_path / "parts",
        sums_path=tmp_path / "SHA256SUMS.txt",
        chunk_size=30000,
    )
    parts = [Path(p) for p in res["parts"]]
    assert len(parts) >= 3

    sums = parse_sha256sums((tmp_path / "SHA256SUMS.txt").read_text(encoding="utf-8"))
    out = reassemble_parts(parts, tmp_path / "restored.gguf", expected_sha256=sums["dummy.gguf"])
    assert out.read_bytes() == payload
    assert sha256_file(out) == sums["dummy.gguf"]


def test_reassemble_detects_corrupted_hash(tmp_path: Path):
    p = tmp_path / "bad.gguf.part00"
    p.write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        reassemble_parts([p], tmp_path / "out.gguf", expected_sha256="0" * 64)
