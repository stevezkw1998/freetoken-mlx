from pathlib import Path

import pytest

from traces import ids_hash, load_trace, validate_checkpoint


def test_ids_hash_is_compact_ascii_sha256():
    assert ids_hash([1, 2, 3]) == "a615eeaee21de5179de080de8c3052c8da901138406ba71c38c032845f7d54f4"


@pytest.mark.parametrize("key", ["en", "zh", "code"])
def test_published_trace_is_32_tokens(key):
    trace = load_trace(key)
    assert len(trace["token_ids"]) == 32
    assert trace["token_ids_sha256"] == ids_hash(trace["token_ids"])
    assert trace["prompt_ids_sha256"] == ids_hash(trace["prompt_ids"])
    assert set(trace) == {"prompt_ids", "token_ids", "prompt_ids_sha256", "token_ids_sha256", "prompt_sha256", "source_sha256"}


def test_checkpoint_requires_directory(tmp_path: Path):
    with pytest.raises(ValueError, match="directory"):
        validate_checkpoint(tmp_path / "missing")
