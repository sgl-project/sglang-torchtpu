# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for PP dynamic-chunk bucket skipping and step_limit rounding."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from sglang.test.ci.ci_register import register_cpu_ci
from sglang_tpu.compilation import compiled_forward_shim
from sglang_tpu.pp_chunk_scheduler import _step_limit_from_pending
from sglang_tpu.pp_chunks import (
    StepCostModel,
    filter_chunk_buckets,
    parse_skip_buckets,
    round_up_step_limit,
)

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

# Empirical Muse Spark PP8 v12.8 bucket linear times (ms) and attention slope.
# Notice 7168 (89.2 ms) sits above 8192 (88.8 ms) due to a SparseCore / MoE
# gather tile cliff across all 8 PP stages.
_V128_BUCKETS = [1024, 2048, 3072, 4096, 5120, 6144, 7168, 8192]
_V128_LINEAR_MS = {
    1024: 29.9,
    2048: 38.2,
    3072: 46.4,
    4096: 55.6,
    5120: 64.3,
    6144: 72.9,
    7168: 89.2,
    8192: 88.8,
}
_V128_ATTN_SLOPE = 1.42e-7  # ms per token-pair


@pytest.mark.parametrize(
    "raw, expected",
    [
        (None, frozenset()),
        ("", frozenset()),
        ("   ", frozenset()),
        ("None", frozenset()),
        ("7168", frozenset({7168})),
        (" 3072 , 7168 , ", frozenset({3072, 7168})),
    ],
)
def test_parse_skip_buckets_valid_values(raw, expected):
    assert parse_skip_buckets(raw, granularity=1024, max_tokens=8192) == expected


@pytest.mark.parametrize(
    "raw, match",
    [
        ("abc", "non-integer"),
        ("0", "must be positive"),
        ("-1024", "must be positive"),
        ("1024", "minimum granularity"),
        ("8192", "cannot skip top bucket"),
        ("9216", "cannot skip top bucket"),
        ("7000", "multiple of granularity"),
    ],
)
def test_parse_skip_buckets_rejects_invalid_entries(raw, match):
    with pytest.raises(ValueError, match=match):
        parse_skip_buckets(raw, granularity=1024, max_tokens=8192)


def test_filter_chunk_buckets_preserves_extremes_and_ordering():
    filtered = filter_chunk_buckets(
        [8192, 1024, 2048, 3072, 4096, 5120, 6144, 7168, 4096],
        frozenset({7168}),
        max_tokens=8192,
    )
    assert filtered == [1024, 2048, 3072, 4096, 5120, 6144, 8192]
    # Even if a caller passes the lowest or top bucket directly, protect them.
    protected = filter_chunk_buckets(
        [1024, 4096, 8192],
        frozenset({1024, 8192}),
        max_tokens=8192,
    )
    assert protected == [1024, 4096, 8192]


@pytest.mark.parametrize(
    "step_limit, expected",
    [
        (0, 0),
        (1024, 1024),
        (6144, 6144),
        (7168, 8192),
        (8192, 8192),
        (9216, 8192),
    ],
)
def test_round_up_step_limit_lifts_skipped_bucket_to_next_compiled_bucket(
    step_limit, expected
):
    buckets_without_7168 = [1024, 2048, 3072, 4096, 5120, 6144, 8192]
    assert round_up_step_limit(buckets_without_7168, step_limit) == expected


def test_step_limit_from_pending_and_chunk_do_not_drop_omitted_7168_to_6144():
    """Omitting 7168 must not silently clamp a step_limit=7168 step down to 6144."""
    buckets = [1024, 2048, 3072, 4096, 5120, 6144, 8192]
    linear = {b: _V128_LINEAR_MS[b] for b in buckets}
    cost = StepCostModel(
        buckets=buckets,
        linear_ms=linear,
        attn_ms_per_token_pair=_V128_ATTN_SLOPE,
        target_ms=180.0,
        granularity=1024,
        floor_counts_step=True,
    )
    # With pp_size=8, spread=1.0, granule=1024: pending=7*8*1024=57344 computes
    # step_limit = 7168. StepCostModel.chunk lifts the compiled bucket cap to
    # 8192 while still capping admitted tokens at step_limit=7168 (not 6144!).
    limit = _step_limit_from_pending(
        cost=cost,
        spread=1.0,
        chunked_prefill_size=8192,
        pp_size=8,
        pending=7 * 8 * 1024,
    )
    assert limit == 7168
    assert cost.chunk(0, 16384, 0, 0.0, 0.0, step_limit=limit) == 7168


def test_skipping_7168_vs_keeping_7168_depends_on_8192_linear_ms():
    """On v12.8 (linear[8192]=88.8 < linear[7168]=89.2), running 7168 real tokens
    padded in the 8192 bucket is strictly faster; on a stage where linear[8192]
    exceeds linear[7168] (e.g. 92.0 vs 89.2), keeping 7168 still lets ct=85k
    admit 7168 tokens under target_ms=180, which is why skipping stays opt-in."""
    prefix = 85_000
    # Empirical v12.8: 8192 is strictly cheaper than 7168, so skipping 7168
    # still admits 7168 tokens in the 8192 bucket at lower modeled ms.
    buckets_no_7168 = [b for b in _V128_BUCKETS if b != 7168]
    cost_v128_with = StepCostModel(
        buckets=list(_V128_BUCKETS),
        linear_ms=dict(_V128_LINEAR_MS),
        attn_ms_per_token_pair=_V128_ATTN_SLOPE,
        target_ms=180.0,
        granularity=1024,
        floor_counts_step=True,
    )
    cost_v128_skip = StepCostModel(
        buckets=buckets_no_7168,
        linear_ms={b: _V128_LINEAR_MS[b] for b in buckets_no_7168},
        attn_ms_per_token_pair=_V128_ATTN_SLOPE,
        target_ms=180.0,
        granularity=1024,
        floor_counts_step=True,
    )
    assert cost_v128_with.chunk(prefix, 16384, 0, 0.0, 0.0) == 7168
    assert cost_v128_skip.chunk(prefix, 16384, 0, 0.0, 0.0) == 7168
    assert cost_v128_skip.step_ms(8192, 7168 * prefix, 7168 * 7168) < (
        cost_v128_with.step_ms(7168, 7168 * prefix, 7168 * 7168)
    )

    # Monotone case where 8192 > 7168 (92.0 vs 89.2): skipping 7168 shrinks
    # ct=85k from 7168 down to 6144 under target_ms=180, proving auto-deletion
    # would not be universally Pareto-safe.
    linear_higher_8192 = {**_V128_LINEAR_MS, 8192: 92.0}
    cost_keep = StepCostModel(
        buckets=list(_V128_BUCKETS),
        linear_ms=linear_higher_8192,
        attn_ms_per_token_pair=_V128_ATTN_SLOPE,
        target_ms=180.0,
        granularity=1024,
        floor_counts_step=True,
    )
    cost_drop = StepCostModel(
        buckets=buckets_no_7168,
        linear_ms={b: linear_higher_8192[b] for b in buckets_no_7168},
        attn_ms_per_token_pair=_V128_ATTN_SLOPE,
        target_ms=180.0,
        granularity=1024,
        floor_counts_step=True,
    )
    assert cost_keep.chunk(prefix, 16384, 0, 0.0, 0.0) == 7168
    assert cost_drop.chunk(prefix, 16384, 0, 0.0, 0.0) == 6144


@pytest.mark.parametrize(
    "skip_env, expected_buckets",
    [
        ("", [1024, 2048, 3072, 4096, 5120, 6144, 7168, 8192]),
        ("7168", [1024, 2048, 3072, 4096, 5120, 6144, 8192]),
    ],
)
def test_build_bucketers_honors_pp_skip_buckets(
    monkeypatch, skip_env, expected_buckets
):
    monkeypatch.setenv("SGLANG_TPU_PP_SKIP_BUCKETS", skip_env)
    monkeypatch.setattr("sglang_tpu.pp_chunks.uses_dynamic_chunks", lambda: True)
    monkeypatch.setattr(
        compiled_forward_shim,
        "get_schedule",
        lambda: SimpleNamespace(page_size=256),
    )
    monkeypatch.setattr(
        compiled_forward_shim,
        "get_exec",
        lambda: SimpleNamespace(graph=SimpleNamespace(tpu_compile_bs=[1, 4, 16])),
    )
    server_args = SimpleNamespace(tpu_compile_tokens=[1024, 2048, 4096, 8192])
    token_bucketer, bs_bucketer = compiled_forward_shim.build_bucketers(
        server_args, max_t=8192, max_b=16
    )
    assert token_bucketer.buckets == expected_buckets
    assert bs_bucketer.buckets == [1, 4, 16]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
