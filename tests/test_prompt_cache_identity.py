"""Pure, offline tests for prompt-cache identity helpers.

These cover deterministic, side-effect-free helpers only: no registry, store,
filesystem, or network is involved.
"""
from __future__ import annotations

import pytest

from lms_agent_bench.prompt_cache_identity import (
    optional_sha256,
    require_sha256,
    sha256_bytes,
)

HASH_A = "a" * 64
PREFIXED_A = "sha256:" + HASH_A


def test_sha256_bytes_matches_known_vectors():
    assert sha256_bytes(b"") == "sha256:" + (
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    )
    assert sha256_bytes(b"abc") == "sha256:" + (
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    )


def test_require_sha256_normalizes_bare_and_prefixed_values():
    assert require_sha256(HASH_A.upper(), "tokenizer_sha256") == PREFIXED_A
    assert require_sha256(PREFIXED_A, "tokenizer_sha256") == PREFIXED_A


def test_require_sha256_rejects_non_sha256_values():
    with pytest.raises(ValueError, match="tokenizer_sha256"):
        require_sha256("not-a-sha256", "tokenizer_sha256")


def test_optional_sha256_treats_none_and_blank_as_none():
    assert optional_sha256(None, "adapter_sha256") is None
    assert optional_sha256("   ", "adapter_sha256") is None
    assert optional_sha256(HASH_A, "adapter_sha256") == PREFIXED_A
