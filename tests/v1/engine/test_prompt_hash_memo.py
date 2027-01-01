# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""GR prompt hash reuse preserves the native vLLM hashing contract."""

from collections import deque
from contextlib import nullcontext
from copy import copy
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock

import numpy as np
import pytest
from vllm.utils.hashing import sha256
from vllm.v1 import engine as native_engine
from vllm.v1.core import kv_cache_utils
from vllm.v1.engine.core import EngineCore

from tests.helpers.beam_requests import make_batch_request
from vllm_gr.v1.engine import prompt_hash_memo
from vllm_gr.v1.engine.core import GREngineCore
from vllm_gr.v1.engine.prompt_hash_memo import (
    _entry_charge,
    _hash_plain_blocks_pickle_v5,
    _PromptHashMemo,
    preprocess_gr_prompt,
)

pytestmark = [pytest.mark.l1, pytest.mark.cpu_test]

_BLOCK = 4
_SEED = b"a" * 32


class _Core:
    """Preprocessing and hashing remain native."""

    _prepare_gr_batch = GREngineCore._prepare_gr_batch
    _admit_gr_batch = GREngineCore._admit_gr_batch
    scheduler = SimpleNamespace(gr_trie_count=1, gr_batch_admission=lambda *_: nullcontext())

    def __init__(self) -> None:
        if not hasattr(native_engine, "PrefixHashConfig"):
            pytest.skip("native frontend prompt hashing is unavailable")
        self.vllm_config = SimpleNamespace(
            cache_config=SimpleNamespace(enable_prefix_caching=True),
            lora_config=None,
            watermark_config=None,
            aux_output_config=SimpleNamespace(object_key_prefix=None),
        )
        self.prefix_hash_config = native_engine.PrefixHashConfig("sha256", _BLOCK, _SEED)
        self.mm_receiver_cache = None
        self.hashed_blocks = 0
        self.preprocessed = 0
        original_hasher = kv_cache_utils.get_request_block_hasher(_BLOCK, sha256)

        def hash_request(request: Any) -> list[Any]:
            hashes = cast(list[Any], original_hasher(request))
            self.hashed_blocks += len(hashes)
            return hashes

        self.request_block_hasher: Any = hash_request
        self.batch_queue: deque[Any] = deque(maxlen=2)
        self.batch_queue_size = 2
        self.added: list[Any] = []
        self._gr_prompt_hash_memo: _PromptHashMemo | None = None

    def preprocess_add_request(self, request: Any) -> tuple[Any, int]:
        self.preprocessed += 1
        return cast(tuple[Any, int], EngineCore.preprocess_add_request(cast(Any, self), request))

    def add_request(self, request: Any, wave: int) -> None:
        self.added.append((request, wave))


def _core(monkeypatch: pytest.MonkeyPatch) -> _Core:
    monkeypatch.setattr(kv_cache_utils, "NONE_HASH", _SEED, raising=False)
    return _Core()


def _owned(tokens: list[int]) -> Any:
    request = copy(make_batch_request(prompt_token_ids=tokens).items[0].request)
    request.prompt_token_ids = request.prompt_token_ids.astype(np.int32)
    return request


_PROBE_BLOCKS = 6  # 4 single-block uniform/compact probes + 1 two-block full-mix probe


def _track_fast_hashes(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Count non-probe fast-hashed blocks without adding test-only state to production."""
    counts = [0]
    original = prompt_hash_memo._hash_plain_blocks_pickle_v5
    in_probe = [False]
    orig_verify = prompt_hash_memo._verify_fast_hasher

    def wrapped_verify(core: Any, block_size: int, seed: bytes) -> bool:
        in_probe[0] = True
        try:
            return cast(bool, orig_verify(core, block_size, seed))
        finally:
            in_probe[0] = False

    def wrapped_fast(tokens: Any, block_size: int, seed: bytes) -> list[bytes]:
        hashes = cast(list[bytes], original(tokens, block_size, seed))
        if not in_probe[0]:
            counts[0] += len(hashes)
        return hashes

    monkeypatch.setattr(prompt_hash_memo, "_verify_fast_hasher", wrapped_verify)
    monkeypatch.setattr(prompt_hash_memo, "_hash_plain_blocks_pickle_v5", wrapped_fast)
    return counts


def test_memo_reuses_exact_native_hashes_without_sharing_mutable_lists(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    core = _core(monkeypatch)
    fast_blocks = _track_fast_hashes(monkeypatch)
    tokens = [1, 2, 3, 4, 5, 6, 7, 8]
    reference, _ = core.preprocess_add_request(_owned(tokens))
    core.hashed_blocks = 0

    miss, _ = preprocess_gr_prompt(core, _owned(tokens))
    # Only the one-time parity probes hit native request_block_hasher.
    assert core.hashed_blocks == _PROBE_BLOCKS
    assert fast_blocks[0] == 2
    hit, _ = preprocess_gr_prompt(core, _owned(tokens))
    assert core.hashed_blocks == _PROBE_BLOCKS
    assert fast_blocks[0] == 2
    assert hit.block_hashes == miss.block_hashes == reference.block_hashes
    assert hit.block_hashes is not miss.block_hashes

    hit.block_hashes.clear()
    again, _ = preprocess_gr_prompt(core, _owned(tokens))
    assert again.block_hashes == reference.block_hashes
    assert core.hashed_blocks == _PROBE_BLOCKS
    assert fast_blocks[0] == 2


def test_partial_tail_and_incremental_native_hashing(monkeypatch: pytest.MonkeyPatch) -> None:
    core = _core(monkeypatch)
    fast_blocks = _track_fast_hashes(monkeypatch)
    first, _ = preprocess_gr_prompt(core, _owned([1, 2, 3, 4, 5]))
    hit_tokens = [1, 2, 3, 4, 6, 7, 8]
    hit, _ = preprocess_gr_prompt(core, _owned(hit_tokens))
    assert fast_blocks[0] == 1
    assert hit.block_hashes == first.block_hashes

    reference, _ = core.preprocess_add_request(_owned(hit_tokens))
    hit.append_output_token_ids(9)
    reference.append_output_token_ids(9)
    assert len(hit.block_hashes) == 2
    assert hit.block_hashes == reference.block_hashes
    assert len(first.block_hashes) == 1

    different, _ = preprocess_gr_prompt(core, _owned([1, 2, 3, 5]))
    assert different.block_hashes[0] != first.block_hashes[0]


def test_memo_is_core_local_and_seed_scoped(monkeypatch: pytest.MonkeyPatch) -> None:
    core = _core(monkeypatch)
    other = _Core()
    fast_blocks = _track_fast_hashes(monkeypatch)
    tokens = [1, 2, 3, 4]
    first, _ = preprocess_gr_prompt(core, _owned(tokens))
    assert fast_blocks[0] == 1
    second, _ = preprocess_gr_prompt(other, _owned(tokens))
    assert second.block_hashes == first.block_hashes
    assert fast_blocks[0] == 2
    assert core._gr_prompt_hash_memo is not other._gr_prompt_hash_memo

    # A new native hash domain cannot replay the previous domain's chain.
    seed = b"b" * 32
    monkeypatch.setattr(kv_cache_utils, "NONE_HASH", seed)
    core.prefix_hash_config.none_hash = seed
    third, _ = preprocess_gr_prompt(core, _owned(tokens))
    assert fast_blocks[0] == 3
    assert third.block_hashes != first.block_hashes

    # The process-global native seed can differ from a core's published seed.
    # In that case the optimization must defer to native hashing.
    native_before = other.hashed_blocks
    inconsistent, _ = preprocess_gr_prompt(other, _owned(tokens))
    assert other.hashed_blocks == native_before + 1
    assert inconsistent.block_hashes == third.block_hashes


def test_supplied_hashes_are_never_memoized(monkeypatch: pytest.MonkeyPatch) -> None:
    core = _core(monkeypatch)
    fast_blocks = _track_fast_hashes(monkeypatch)
    tokens = [1, 2, 3, 4]
    supplied = _owned(tokens)
    supplied.block_hashes = [b"s" * 32]
    external, _ = preprocess_gr_prompt(core, supplied)
    assert external.block_hashes == supplied.block_hashes
    assert core._gr_prompt_hash_memo is None
    native, _ = preprocess_gr_prompt(core, _owned(tokens))
    assert fast_blocks[0] == 1
    assert native.block_hashes != external.block_hashes


@pytest.mark.parametrize(  # type: ignore[misc]
    "field,value",
    [
        ("cache_salt", "salt"),
        ("mm_features", [object()]),
        ("lora_request", object()),
        ("prompt_embeds", object()),
        ("prompt_is_token_ids", [True] * 4),
        ("resumable", True),
        ("kv_hints", object()),
    ],
)
def test_special_requests_delegate(monkeypatch: pytest.MonkeyPatch, field: str, value: Any) -> None:
    core = _core(monkeypatch)
    request = _owned([1, 2, 3, 4])
    setattr(request, field, value)
    original = Mock(return_value=(object(), 1))
    monkeypatch.setattr(core, "preprocess_add_request", original)
    assert preprocess_gr_prompt(core, request) == original.return_value
    original.assert_called_once_with(request)
    assert request.block_hashes is None
    assert core._gr_prompt_hash_memo is None


@pytest.mark.parametrize(  # type: ignore[misc]
    "unsupported", ["disabled", "lookahead", "hash_algorithm", "missing_config"]
)
def test_unsupported_native_hash_contract_delegates(
    monkeypatch: pytest.MonkeyPatch, unsupported: str
) -> None:
    core = _core(monkeypatch)
    if unsupported == "disabled":
        core.vllm_config.cache_config.enable_prefix_caching = False
    elif unsupported == "lookahead":
        core.prefix_hash_config.num_lookahead_tokens = 1
    elif unsupported == "hash_algorithm":
        core.prefix_hash_config.hash_algo = "sha256_cbor"
    else:
        del core.prefix_hash_config
    request = _owned([1, 2, 3, 4])
    original = Mock(return_value=(object(), 1))
    monkeypatch.setattr(core, "preprocess_add_request", original)
    assert preprocess_gr_prompt(core, request) == original.return_value
    original.assert_called_once_with(request)
    assert core._gr_prompt_hash_memo is None


@pytest.mark.parametrize("limit_by", ["entries", "bytes"])  # type: ignore[misc]
def test_memo_enforces_each_bound(monkeypatch: pytest.MonkeyPatch, limit_by: str) -> None:
    core = _core(monkeypatch)
    fast_blocks = _track_fast_hashes(monkeypatch)
    one_block_charge = _entry_charge(4 * _BLOCK, 1)
    core._gr_prompt_hash_memo = _PromptHashMemo(
        (_BLOCK, _SEED),
        max_entries=1 if limit_by == "entries" else 8,
        max_bytes=one_block_charge if limit_by == "bytes" else one_block_charge * 8,
    )
    preprocess_gr_prompt(core, _owned([1, 2, 3]))
    assert fast_blocks[0] == 0
    preprocess_gr_prompt(core, _owned([1, 2, 3, 4]))
    preprocess_gr_prompt(core, _owned([5, 6, 7, 8]))
    preprocess_gr_prompt(core, _owned([1, 2, 3, 4]))
    assert fast_blocks[0] == 3


def test_memo_evicts_least_recently_used_prompt(monkeypatch: pytest.MonkeyPatch) -> None:
    core = _core(monkeypatch)
    fast_blocks = _track_fast_hashes(monkeypatch)
    core._gr_prompt_hash_memo = _PromptHashMemo((_BLOCK, _SEED), max_entries=2)

    first = [1, 2, 3, 4]
    second = [5, 6, 7, 8]
    third = [9, 10, 11, 12]
    preprocess_gr_prompt(core, _owned(first))
    preprocess_gr_prompt(core, _owned(second))
    preprocess_gr_prompt(core, _owned(first))
    preprocess_gr_prompt(core, _owned(third))
    # The intervening hit protects the first prompt, despite its older insertion.
    preprocess_gr_prompt(core, _owned(first))
    assert fast_blocks[0] == 3

    preprocess_gr_prompt(core, _owned(second))
    assert fast_blocks[0] == 4


def test_oversized_prompt_does_not_evict_existing_entry(monkeypatch: pytest.MonkeyPatch) -> None:
    core = _core(monkeypatch)
    fast_blocks = _track_fast_hashes(monkeypatch)
    core._gr_prompt_hash_memo = _PromptHashMemo(
        (_BLOCK, _SEED), max_bytes=_entry_charge(4 * _BLOCK, 1)
    )
    preprocess_gr_prompt(core, _owned([1, 2, 3, 4]))
    preprocess_gr_prompt(core, _owned([1, 2, 3, 4, 5, 6, 7, 8]))
    preprocess_gr_prompt(core, _owned([1, 2, 3, 4, 5, 6, 7, 8]))
    assert fast_blocks[0] == 5
    # Oversized requests do not evict an existing eligible entry.
    preprocess_gr_prompt(core, _owned([1, 2, 3, 4]))
    assert fast_blocks[0] == 5


def test_failed_preprocessing_does_not_publish_memo(monkeypatch: pytest.MonkeyPatch) -> None:
    core = _core(monkeypatch)
    fast_blocks = _track_fast_hashes(monkeypatch)
    with monkeypatch.context() as patch:
        patch.setattr(core, "preprocess_add_request", Mock(side_effect=RuntimeError("failed")))
        with pytest.raises(RuntimeError, match="failed"):
            preprocess_gr_prompt(core, _owned([1, 2, 3, 4]))
    assert core._gr_prompt_hash_memo is not None
    assert len(core._gr_prompt_hash_memo._entries) == 0
    assert fast_blocks[0] == 1
    preprocess_gr_prompt(core, _owned([1, 2, 3, 4]))
    assert len(core._gr_prompt_hash_memo._entries) == 1
    assert fast_blocks[0] == 2
    preprocess_gr_prompt(core, _owned([1, 2, 3, 4]))
    assert fast_blocks[0] == 2


def test_gr_admission_keeps_native_preprocessing_and_wire_request_ownership(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm_gr.config import execution
    from vllm_gr.v1.engine import beam_admission

    core = _core(monkeypatch)
    fast_blocks = _track_fast_hashes(monkeypatch)
    monkeypatch.setattr(execution, "require_beam_config", Mock())
    monkeypatch.setattr(execution, "validate_gr_execution_runtime", Mock())
    validate_device = Mock()
    monkeypatch.setattr("vllm_gr.v1.beam.admission.validate_gr_device_config", validate_device)
    monkeypatch.setattr(beam_admission, "validate_gr_request", Mock())
    batch = make_batch_request(prompt_token_ids=[1, 2, 3, 4])
    wire_request = batch.items[0].request
    assert wire_request.prompt_token_ids.dtype == np.int64

    GREngineCore.submit_gr_session(core, batch)
    GREngineCore.submit_gr_session(core, batch)
    assert validate_device.call_count == 2
    assert core.preprocessed == 2
    assert fast_blocks[0] == 1
    assert len(core.added) == 2
    assert core.added[0][0].block_hashes == core.added[1][0].block_hashes
    assert wire_request.block_hashes is None
    assert wire_request.prompt_token_ids.dtype == np.int64


@pytest.mark.parametrize("block_size", [4, 8, 16, 32, 64])  # type: ignore[misc]
@pytest.mark.parametrize(  # type: ignore[misc]
    "distribution",
    ["u8_only", "u16_only", "u32_only", "u8_u16_mix", "full_mix_with_boundaries"],
)
def test_fast_hash_matches_native_across_widths_and_block_sizes(
    monkeypatch: pytest.MonkeyPatch,
    block_size: int,
    distribution: str,
) -> None:
    monkeypatch.setattr(kv_cache_utils, "NONE_HASH", _SEED, raising=False)
    n_tokens = block_size * 5 + 3  # Include a partial tail block.
    rng = np.random.default_rng(123 + block_size)
    if distribution == "u8_only":
        tokens = rng.integers(0, 256, size=n_tokens, dtype=np.int32)
    elif distribution == "u16_only":
        tokens = rng.integers(256, 65536, size=n_tokens, dtype=np.int32)
    elif distribution == "u32_only":
        tokens = rng.integers(65536, 176384, size=n_tokens, dtype=np.int32)
        tokens[0] = -1
        tokens[1] = np.iinfo(np.int32).min
        tokens[2] = np.iinfo(np.int32).max
    elif distribution == "u8_u16_mix":
        tokens = rng.integers(0, 65536, size=n_tokens, dtype=np.int32)
        tokens[0] = 0
        tokens[1] = 255
        tokens[2] = 256
        tokens[3] = 65535
    else:
        tokens = rng.integers(0, 176384, size=n_tokens, dtype=np.int32)
        boundary = [0, 1, 255, 256, 65535, 65536, 176383, -1, -256, np.iinfo(np.int32).min]
        tokens[: len(boundary)] = boundary

    core = _Core()
    core.prefix_hash_config = native_engine.PrefixHashConfig("sha256", block_size, _SEED)
    core.request_block_hasher = kv_cache_utils.get_request_block_hasher(block_size, sha256)

    native_req, _ = core.preprocess_add_request(_owned(tokens.tolist()))
    fast_hashes = _hash_plain_blocks_pickle_v5(tokens, block_size, _SEED)
    assert fast_hashes == native_req.block_hashes

    gr_req, _ = preprocess_gr_prompt(core, _owned(tokens.tolist()))
    assert gr_req.block_hashes == native_req.block_hashes


def test_fast_hash_falls_back_to_native_when_probe_disagrees(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    core = _core(monkeypatch)
    fast_blocks = _track_fast_hashes(monkeypatch)
    custom_hashed_blocks = 0

    def custom_hasher(request: Any) -> list[bytes]:
        nonlocal custom_hashed_blocks
        start = len(request.block_hashes)
        n_blocks = request.num_tokens // _BLOCK
        if start >= n_blocks:
            return []
        hashes = [bytes([i & 0xFF]) * 32 for i in range(start, n_blocks)]
        custom_hashed_blocks += len(hashes)
        return hashes

    core.request_block_hasher = custom_hasher
    first, _ = preprocess_gr_prompt(core, _owned([1, 2, 3, 4, 5, 6, 7, 8]))
    # First single-block probe fails (1 block) and native fallback hashes the request (2 blocks).
    assert custom_hashed_blocks == 3
    assert fast_blocks[0] == 0
    assert first.block_hashes == [b"\x00" * 32, b"\x01" * 32]

    # Memo still caches the verified native hashes for subsequent identical prompts.
    second, _ = preprocess_gr_prompt(core, _owned([1, 2, 3, 4, 5, 6, 7, 8]))
    assert custom_hashed_blocks == 3
    assert second.block_hashes == first.block_hashes


def test_fast_hash_falls_back_for_small_block_size(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(kv_cache_utils, "NONE_HASH", _SEED, raising=False)
    fast_blocks = _track_fast_hashes(monkeypatch)
    core = _Core()
    core.prefix_hash_config = native_engine.PrefixHashConfig("sha256", 2, _SEED)
    original_hasher = kv_cache_utils.get_request_block_hasher(2, sha256)

    def hash_request(request: Any) -> list[Any]:
        hashes = cast(list[Any], original_hasher(request))
        core.hashed_blocks += len(hashes)
        return hashes

    core.request_block_hasher = hash_request
    req, _ = preprocess_gr_prompt(core, _owned([1, 2, 3, 4]))
    assert fast_blocks[0] == 0
    assert core.hashed_blocks == 2
    ref, _ = core.preprocess_add_request(_owned([1, 2, 3, 4]))
    assert req.block_hashes == ref.block_hashes


def test_parity_probe_rejects_mismatch_in_uniform_width_branch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    core = _core(monkeypatch)
    original = prompt_hash_memo._hash_plain_blocks_pickle_v5

    def corrupt_u8_only(tokens: Any, block_size: int, seed: bytes) -> list[bytes]:
        hashes = cast(list[bytes], original(tokens, block_size, seed))
        if int(tokens.view(np.uint32).max()) < 256:
            return [b"\xff" * 32 for _ in hashes]
        return hashes

    monkeypatch.setattr(prompt_hash_memo, "_hash_plain_blocks_pickle_v5", corrupt_u8_only)
    memo = _PromptHashMemo((_BLOCK, _SEED))
    assert memo.can_fast_hash(core) is False
