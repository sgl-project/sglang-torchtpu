# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for Wave 4b bitwise prefill cuts (A6 + A7):

- A6 (SGLANG_TPU_DSV41_DRAFT_EXTEND_KV_SKIP_OLD): skip launching the DSpark
  draft KV writer on extend chunks whose tokens all fall outside the draft
  per-request SWA ring window (scheduled_decoder_plan.num_rows == 0 or idle
  extend), preserving host swa_valid_from resets and KVFreeFence tail.
- A7 (SGLANG_TPU_FUSED_EP_NOWHERE_NO_GATHER): replace the 2x-per-layer
  jnp.take_along_axis gather + jnp.argmax in _nowhere_slots_read_a_routed_row
  with a pure-VPU backwards select chain (0 stablehlo.gather, 0 bit diff).
"""

from __future__ import annotations

import os
import sys
import types

if "jax" not in sys.modules:
    os.environ["JAX_PLATFORMS"] = "cpu"

import numpy as np
import pytest
import torch

try:
    from sglang.test.ci.ci_register import register_tpu_ci
except ImportError:

    def register_tpu_ci(*_args, **_kwargs):
        return None


register_tpu_ci(est_time=10, suite="stage-a-test-tpu-unit", chips=1)

jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402


def _stub_torch_tpu():
    try:
        import torch_tpu._internal.pallas  # noqa: F401

        return
    except ImportError:
        pass
    for name in ("torch_tpu", "torch_tpu._internal", "torch_tpu._internal.pallas"):
        sys.modules.setdefault(name, types.ModuleType(name))
    sys.modules["torch_tpu._internal.pallas"].jax_op = None


_stub_torch_tpu()

from sglang.srt.model_executor.forward_batch_info import ForwardMode  # noqa: E402
from sglang_tpu import compile_cache  # noqa: E402
from sglang_tpu.envs import envs as tpu_envs  # noqa: E402
from sglang_tpu.experimental.speculative import extend_host_cuts  # noqa: E402
from sglang_tpu.experimental.speculative.block_spec_worker import (  # noqa: E402
    TpuBlockSpecWorker,
)
from sglang_tpu.models.deepseek_v41.memory_pool import DSV41TPUTokenToKVPool  # noqa: E402
from sglang_tpu.models.deepseek_v41.request_window import RING_PAGES, SWA_PAGE_TOKENS  # noqa: E402
from sglang_tpu.moe.pallas.fused_moe_v2.push_fused_moe import layer_k512  # noqa: E402


# -----------------------------------------------------------------------------
# Flags, defaults, bundle exclusion, and compile-cache keying
# -----------------------------------------------------------------------------


def test_wave4b_flags_default_off_bundle_excluded_and_cache_keyed():
    assert tpu_envs.SGLANG_TPU_DSV41_DRAFT_EXTEND_KV_SKIP_OLD.get() is False
    assert tpu_envs.SGLANG_TPU_FUSED_EP_NOWHERE_NO_GATHER.get() is False
    # Hard pivot preserved.
    assert tpu_envs.SGLANG_TPU_DSV41_MARKOV_FP8_HEAD.get() is False
    assert tpu_envs.SGLANG_TPU_DSV41_VOCAB_PARALLEL_FP8_DROP_BF16.get() is False

    # Excluded from MEGA_V4_BITWISE_BUNDLE.
    with tpu_envs.SGLANG_TPU_DSV41_MEGA_V4_BITWISE_BUNDLE.override(True):
        assert tpu_envs.SGLANG_TPU_DSV41_DRAFT_EXTEND_KV_SKIP_OLD.get() is False
        assert tpu_envs.SGLANG_TPU_FUSED_EP_NOWHERE_NO_GATHER.get() is False

    # A7 flag changes a kernel-side JAX lowering (layer_k512.py) and is
    # automatically included in tpu_kernel_inputs_digest().
    k_base = compile_cache.tpu_kernel_inputs_digest()
    with tpu_envs.SGLANG_TPU_FUSED_EP_NOWHERE_NO_GATHER.override(True):
        k_a7 = compile_cache.tpu_kernel_inputs_digest()
    assert k_a7 != k_base
    # Both flags are registered EnvBool fields on TpuEnvs (never raw os.environ).
    assert hasattr(tpu_envs, "SGLANG_TPU_DSV41_DRAFT_EXTEND_KV_SKIP_OLD")
    assert hasattr(tpu_envs, "SGLANG_TPU_FUSED_EP_NOWHERE_NO_GATHER")


# -----------------------------------------------------------------------------
# A6: SGLANG_TPU_DSV41_DRAFT_EXTEND_KV_SKIP_OLD
# -----------------------------------------------------------------------------


class _FakeRingPool:
    def __init__(self, num_slots: int = 16):
        self.swa_valid_from = torch.zeros(num_slots, dtype=torch.int64)
        self.swa_req_ring_size = RING_PAGES * SWA_PAGE_TOKENS
        self.num_slots = num_slots
        # Per-slot ring storage [slots * RING_TOKENS] for multi-turn bitwise check.
        self.ring_values = torch.full(
            ((4 + num_slots * RING_PAGES) * SWA_PAGE_TOKENS,), -999, dtype=torch.int64
        )

    def set_swa_valid_from(self, slots: torch.Tensor, valid_from: torch.Tensor) -> None:
        self.swa_valid_from[slots.cpu()] = valid_from.cpu()

    def swa_ring_rows(self, *, slots, positions, ends=None):
        return DSV41TPUTokenToKVPool.swa_ring_rows(
            self, slots=slots, positions=positions, ends=ends
        )


def _make_worker(*, ring_pool=None, decoder_replay: bool = True, ships_pd: bool = False):
    writer_calls = []

    def fake_write_draft_kv(**kwargs):
        writer_calls.append(kwargs)
        # Simulate write_swa_pages: only records >= SWA_PAGE_TOKENS (64) write.
        if ring_pool is not None:
            loc = kwargs["cache_loc"].to(torch.int64)
            pos = kwargs["positions"].to(torch.int64)
            mask = loc >= SWA_PAGE_TOKENS
            if mask.any():
                ring_pool.ring_values[loc[mask]] = pos[mask]
        return torch.tensor([1.0], dtype=torch.float32)

    worker = TpuBlockSpecWorker.__new__(TpuBlockSpecWorker)
    worker._pd_hidden_pool = None
    worker.device = torch.device("cpu")
    worker._target_worker = types.SimpleNamespace(
        model_runner=types.SimpleNamespace(
            attn_backend=types.SimpleNamespace(decoder_replay=decoder_replay),
            compile_policy=types.SimpleNamespace(
                live_cache_loc_dtype=lambda: torch.int32
            ),
        )
    )

    class _Ctx:
        def __enter__(self):
            return None

        def __exit__(self, *args):
            return False

    worker._block_draft_worker = types.SimpleNamespace(
        swa_ring_pool=ring_pool,
        full_to_swa=None,
        draft_context=lambda: _Ctx(),
        write_draft_kv=fake_write_draft_kv,
    )
    return worker, writer_calls


def _make_extend_batch(
    *,
    prefix_lens,
    extend_lens,
    fill_lens,
    req_pool_indices=None,
    encoder_swa_reset=None,
    forward_mode=ForwardMode.EXTEND,
    reqs=None,
):
    n = len(prefix_lens)
    if req_pool_indices is None:
        req_pool_indices = list(range(1, n + 1))
    if encoder_swa_reset is None:
        encoder_swa_reset = [False] * n
    if reqs is None:
        reqs = [object() for _ in range(n)]
    total = sum(extend_lens)
    return types.SimpleNamespace(
        forward_mode=forward_mode,
        prefix_lens=list(prefix_lens),
        extend_lens=list(extend_lens),
        decoder_fill_lens=fill_lens,
        encoder_swa_reset=encoder_swa_reset,
        req_pool_indices_cpu=torch.tensor(req_pool_indices, dtype=torch.int64),
        reqs=reqs,
        out_cache_loc=torch.zeros((total,), dtype=torch.int32),
    )


def test_a6_skips_mid_prompt_and_preserves_valid_from_and_base_tail():
    pool = _FakeRingPool()
    # Stale value from a previous long-context request on slot 3.
    pool.swa_valid_from[3] = 180_000
    worker, calls = _make_worker(ring_pool=pool)
    batch = _make_extend_batch(
        prefix_lens=[20_000],
        extend_lens=[2048],
        fill_lens=[40_000],
        req_pool_indices=[3],
        encoder_swa_reset=[True],
    )
    hidden = torch.zeros((2048, 16), dtype=torch.bfloat16)
    base_tail = torch.tensor([7, 8, 9, 10], dtype=torch.int32)
    view_tail = base_tail[:1]
    assert view_tail._base is base_tail

    # Flag off: must call writer.
    with tpu_envs.SGLANG_TPU_DSV41_DECODER_REPLAY_ROWS.override("prompt"):
        with tpu_envs.SGLANG_TPU_DSV41_DRAFT_EXTEND_KV_SKIP_OLD.override(False):
            tail = worker._maybe_skip_extend_draft_kv(batch, view_tail)
            assert tail is None
            worker._write_extend_draft_kv(batch, hidden)
    assert len(calls) == 1
    assert int(pool.swa_valid_from[3]) == 20_000

    # Reset stale value and test flag on: writer skipped, valid_from still updated!
    pool.swa_valid_from[3] = 180_000
    calls.clear()
    extend_host_cuts._RECORD = object()  # ensure drop_extend_positions clears it
    with tpu_envs.SGLANG_TPU_DSV41_DECODER_REPLAY_ROWS.override("prompt"):
        with tpu_envs.SGLANG_TPU_DSV41_DRAFT_EXTEND_KV_SKIP_OLD.override(True):
            tail = worker._maybe_skip_extend_draft_kv(batch, view_tail)
            if tail is None:
                tail = worker._write_extend_draft_kv(batch, hidden)
    assert len(calls) == 0
    assert int(pool.swa_valid_from[3]) == 20_000
    assert extend_host_cuts._RECORD is None
    # Unwrapped to small base tensor so result_copy_worker never issues .clone().
    assert tail is base_tail
    assert tail._base is None


@pytest.mark.parametrize(
    "case_name,kwargs,rule,should_skip",
    [
        # Exactly 128 tokens left after chunk -> next chunk covers entire window.
        (
            "exact_128_left",
            dict(prefix_lens=[2048], extend_lens=[2048], fill_lens=[4096 + 128]),
            "prompt",
            True,
        ),
        # 127 tokens left after chunk -> 1 token of this chunk is in window!
        (
            "127_left_must_write",
            dict(prefix_lens=[2048], extend_lens=[2048], fill_lens=[4096 + 127]),
            "prompt",
            False,
        ),
        # Final chunk (end == fill_len).
        (
            "final_chunk_must_write",
            dict(prefix_lens=[2048], extend_lens=[2048], fill_lens=[4096]),
            "prompt",
            False,
        ),
        # Mixed batch: 3 mid-prompt + 1 final -> must NOT skip!
        (
            "mixed_3_mid_1_final",
            dict(
                prefix_lens=[0, 2048, 4096, 6144],
                extend_lens=[512, 512, 512, 512],
                fill_lens=[20000, 20000, 20000, 6656],
            ),
            "prompt",
            False,
        ),
        # Mixed batch: all 4 mid-prompt -> safe to skip!
        (
            "mixed_4_all_mid",
            dict(
                prefix_lens=[0, 2048, 4096, 6144],
                extend_lens=[512, 512, 512, 512],
                fill_lens=[20000, 20000, 20000, 20000],
            ),
            "prompt",
            True,
        ),
        # decoder_fill_lens=None (decode-converted extend) -> must NOT skip.
        (
            "fill_lens_none",
            dict(prefix_lens=[2048], extend_lens=[2048], fill_lens=None),
            "prompt",
            False,
        ),
        # Non-prompt chunk rule -> must NOT skip.
        (
            "chunk_rule_must_write",
            dict(prefix_lens=[2048], extend_lens=[2048], fill_lens=[20000]),
            "chunk",
            False,
        ),
        # Idle extend (no requests) -> safe to skip.
        (
            "idle_extend",
            dict(prefix_lens=[], extend_lens=[], fill_lens=[], reqs=[]),
            "prompt",
            True,
        ),
        # Non-EXTEND forward mode -> must NOT skip.
        (
            "mixed_mode_must_write",
            dict(
                prefix_lens=[2048],
                extend_lens=[2048],
                fill_lens=[20000],
                forward_mode=ForwardMode.MIXED,
            ),
            "prompt",
            False,
        ),
    ],
)
def test_a6_edge_case_matrix(case_name, kwargs, rule, should_skip):
    pool = _FakeRingPool()
    worker, calls = _make_worker(ring_pool=pool)
    batch = _make_extend_batch(**kwargs)
    hidden = torch.zeros((2048, 16), dtype=torch.bfloat16)
    tail = torch.zeros((4,), dtype=torch.int32)
    with tpu_envs.SGLANG_TPU_DSV41_DECODER_REPLAY_ROWS.override(rule):
        with tpu_envs.SGLANG_TPU_DSV41_DRAFT_EXTEND_KV_SKIP_OLD.override(True):
            got_tail = worker._maybe_skip_extend_draft_kv(batch, tail)
    assert (got_tail is not None) is should_skip, case_name
    assert len(calls) == 0


def test_a6_guards_paged_pool_pd_disagg_and_no_decoder_replay():
    batch = _make_extend_batch(
        prefix_lens=[2048], extend_lens=[2048], fill_lens=[20000]
    )
    tail = torch.zeros((4,), dtype=torch.int32)
    with tpu_envs.SGLANG_TPU_DSV41_DECODER_REPLAY_ROWS.override("prompt"):
        with tpu_envs.SGLANG_TPU_DSV41_DRAFT_EXTEND_KV_SKIP_OLD.override(True):
            # No ring pool (paged SWA).
            w_paged, _ = _make_worker(ring_pool=None, decoder_replay=True)
            assert w_paged._maybe_skip_extend_draft_kv(batch, tail) is None
            # PD disaggregation ships hidden.
            from unittest import mock

            w_pd, _ = _make_worker(ring_pool=_FakeRingPool())
            with mock.patch.object(
                TpuBlockSpecWorker,
                "ships_pd_hidden",
                new_callable=mock.PropertyMock,
                return_value=True,
            ):
                assert w_pd._maybe_skip_extend_draft_kv(batch, tail) is None
            # Decoder replay disabled.
            w_norep, _ = _make_worker(ring_pool=_FakeRingPool(), decoder_replay=False)
            assert w_norep._maybe_skip_extend_draft_kv(batch, tail) is None
            # extend_tail is None.
            w_ok, _ = _make_worker(ring_pool=_FakeRingPool(), decoder_replay=True)
            assert w_ok._maybe_skip_extend_draft_kv(batch, None) is None


def test_a6_multiturn_prefix_reuse_bitwise_identical_ring():
    """Simulate Turn 1 (20K prompt, 10 chunks) + slot reuse with stale
    swa_valid_from + Turn 2 (20K prefix hit -> 40K prompt, 10 chunks, including
    a boundary split across the final 128-token window) and verify the draft
    SWA ring and swa_valid_from are 100% bit-identical with flag off vs on."""
    pools = {}
    write_counts = {}
    for flag in (False, True):
        pool = _FakeRingPool()
        worker, calls = _make_worker(ring_pool=pool)
        hidden = torch.zeros((2048, 16), dtype=torch.bfloat16)
        tail = torch.zeros((4,), dtype=torch.int32)
        with tpu_envs.SGLANG_TPU_DSV41_DECODER_REPLAY_ROWS.override("prompt"):
            with tpu_envs.SGLANG_TPU_DSV41_DRAFT_EXTEND_KV_SKIP_OLD.override(flag):
                # Turn 1: 20,000 tokens in chunks of 2048 (slot 2).
                pos = 0
                while pos < 20_000:
                    ext = min(2048, 20_000 - pos)
                    b = _make_extend_batch(
                        prefix_lens=[pos],
                        extend_lens=[ext],
                        fill_lens=[20_000],
                        req_pool_indices=[2],
                        encoder_swa_reset=[pos == 0],
                    )
                    if worker._maybe_skip_extend_draft_kv(b, tail) is None:
                        worker._write_extend_draft_kv(b, hidden)
                    pos += ext
                # Slot 2 freed, used by a 180K request, then reused for Turn 2.
                pool.swa_valid_from[2] = 180_000
                # Turn 2: 20K prefix hit, 20,050 new tokens (ends at 40,050,
                # so the penultimate chunk ends at 40,000 - 50 tokens before
                # end -> BOTH penultimate and final chunks touch the 128 window!).
                pos = 20_000
                chunks = [2048] * 9 + [1568, 50]  # sum = 20,050
                for idx, ext in enumerate(chunks):
                    b = _make_extend_batch(
                        prefix_lens=[pos],
                        extend_lens=[ext],
                        fill_lens=[40_050],
                        req_pool_indices=[2],
                        encoder_swa_reset=[idx == 0],
                    )
                    if worker._maybe_skip_extend_draft_kv(b, tail) is None:
                        worker._write_extend_draft_kv(b, hidden)
                    pos += ext
        pools[flag] = pool
        write_counts[flag] = len(calls)

    # Flag off ran 10 + 11 = 21 writes; flag on skipped all 9 + 9 = 18 mid chunks!
    assert write_counts[False] == 21
    assert write_counts[True] == 3
    assert torch.equal(pools[False].ring_values, pools[True].ring_values)
    assert torch.equal(pools[False].swa_valid_from, pools[True].swa_valid_from)
    assert int(pools[True].swa_valid_from[2]) == 20_000


# -----------------------------------------------------------------------------
# A7: SGLANG_TPU_FUSED_EP_NOWHERE_NO_GATHER
# -----------------------------------------------------------------------------


@pytest.mark.parametrize("topk", [1, 3, 6, 8])
def test_a7_nowhere_no_gather_exhaustive_bit_exact(topk: int):
    """All 2^k routing masks + extreme int32 values are 0-bit identical."""
    n_masks = 1 << topk
    masks = np.array(
        [[(m >> c) & 1 for c in range(topk)] for m in range(n_masks)], dtype=np.int32
    )
    repeats = max(1, 2048 // n_masks)
    idx_mask = np.tile(masks, (repeats, 1))
    rows = idx_mask.shape[0]
    e_total = 96
    rng = np.random.default_rng(100 + topk)
    topk_idx = np.where(
        idx_mask == 1,
        rng.integers(0, e_total, size=(rows, topk), dtype=np.int32),
        e_total,
    )
    pos = rng.integers(-2**31, 2**31 - 1, size=(rows, topk), dtype=np.int32)
    mpos = rng.integers(-2**31, 2**31 - 1, size=(rows, topk), dtype=np.int32)
    # Extreme signed int32 edge values in row 0..min(rows, 4).
    pos[0, 0] = np.int32(-2**31)
    mpos[0, 0] = np.int32(2**31 - 1)

    r_pos, r_mpos = layer_k512._nowhere_slots_read_a_routed_row(
        jnp.array(pos), jnp.array(mpos), jnp.array(topk_idx), e_total, no_gather=False
    )
    v_pos, v_mpos = layer_k512._nowhere_slots_read_a_routed_row(
        jnp.array(pos), jnp.array(mpos), jnp.array(topk_idx), e_total, no_gather=True
    )
    assert np.array_equal(np.asarray(r_pos), np.asarray(v_pos))
    assert np.array_equal(np.asarray(r_mpos), np.asarray(v_mpos))


@pytest.mark.parametrize("shape", [(2048, 6), (256, 6), (32, 3)])
def test_a7_nowhere_no_gather_stablehlo_zero_gather_zero_reduce(shape):
    t, k = shape
    e_total = 96
    spec = jax.ShapeDtypeStruct((t, k), jnp.int32)

    ref_hlo = (
        jax.jit(
            lambda p, m, idx: layer_k512._nowhere_slots_read_a_routed_row(
                p, m, idx, e_total, no_gather=False
            )
        )
        .lower(spec, spec, spec)
        .as_text("stablehlo")
    )
    opt_hlo = (
        jax.jit(
            lambda p, m, idx: layer_k512._nowhere_slots_read_a_routed_row(
                p, m, idx, e_total, no_gather=True
            )
        )
        .lower(spec, spec, spec)
        .as_text("stablehlo")
    )
    assert ref_hlo.count("stablehlo.gather") == 2
    assert opt_hlo.count("stablehlo.gather") == 0
    assert opt_hlo.count("stablehlo.reduce") == 0
    assert opt_hlo.count("stablehlo.iota") == 0


def test_a6_extend_e2e_skips_writer_and_sets_base_kv_fence_tail():
    """Calling TpuBlockSpecWorker.extend() end-to-end skips _write_extend_draft_kv
    on a mid-prompt chunk, clears hidden_states / hidden_states_row_index, updates
    swa_valid_from, and populates next_draft_input.kv_fence_tail with a base tensor."""
    from contextlib import nullcontext
    from sglang.srt.managers.tp_worker import GenerationBatchResult

    pool = _FakeRingPool()
    pool.swa_valid_from[4] = 99_999
    worker, writer_calls = _make_worker(ring_pool=pool)
    worker._relay_pad = False
    worker._dp_attention = False
    worker._spec_int_dtype = torch.int64
    worker.target_draws = lambda: nullcontext()
    worker._tp_sync = types.SimpleNamespace(sync=lambda site, t: t)

    next_tok_base = torch.tensor([11, 22, 33, 44], dtype=torch.int64)
    batch = _make_extend_batch(
        prefix_lens=[10_000],
        extend_lens=[2048],
        fill_lens=[30_000],
        req_pool_indices=[4],
        encoder_swa_reset=[True],
    )
    batch.seq_lens = torch.tensor([12_048], dtype=torch.int64)
    batch.req_pool_indices = torch.tensor([4], dtype=torch.int64)
    batch.return_logprob = False
    batch.chunked_req = batch.reqs[0]

    def fake_target_forward(b, **kw):
        return GenerationBatchResult(
            logits_output=types.SimpleNamespace(
                hidden_states=torch.zeros((2048, 16), dtype=torch.bfloat16),
                hidden_states_token_indices=None,
                hidden_states_row_index=torch.arange(2048, dtype=torch.int64),
            ),
            next_token_ids=next_tok_base,
        )

    worker._target_worker.forward_batch_generation = fake_target_forward

    with tpu_envs.SGLANG_TPU_DSV41_DECODER_REPLAY_ROWS.override("prompt"):
        with tpu_envs.SGLANG_TPU_DSV41_DRAFT_EXTEND_KV_SKIP_OLD.override(True):
            res = TpuBlockSpecWorker.extend(worker, batch, pp_proxy_tensors=None)

    assert len(writer_calls) == 0
    assert int(pool.swa_valid_from[4]) == 10_000
    assert res.logits_output.hidden_states is None
    assert res.logits_output.hidden_states_row_index is None
    assert res.next_draft_input.kv_fence_tail is next_tok_base
    assert res.next_draft_input.kv_fence_tail._base is None


def test_a7_flag_helper():
    with tpu_envs.SGLANG_TPU_FUSED_EP_NOWHERE_NO_GATHER.override(False):
        assert layer_k512.nowhere_no_gather_on() is False
    with tpu_envs.SGLANG_TPU_FUSED_EP_NOWHERE_NO_GATHER.override(True):
        assert layer_k512.nowhere_no_gather_on() is True


def test_audit_fix4_draft_extend_kv_skip_old_dp_guard_and_swa_boundaries():
    """Regression test for Audit Fix 4:
    (a) Returns None when attn_dp_size > 1 (via get_parallel() or _dp_attention).
    (b) Does NOT skip when prompt_len < 128, when a Radix/HiCache prefix hit
        leaves < 128 new tokens, or when a chunk crosses the SWA window boundary.
    (c) Skips cleanly on mid-prompt chunks (plan.num_rows == 0) while preserving
        swa_valid_from resets via _apply_encoder_swa_reset."""
    from unittest.mock import patch

    from sglang_tpu.experimental.speculative import block_spec_worker as bsw

    pool = _FakeRingPool()
    pool.sliding_window_size = 128
    worker, _ = _make_worker(ring_pool=pool)
    tail = torch.tensor([1, 2, 3, 4], dtype=torch.int64)

    mid_batch = _make_extend_batch(
        prefix_lens=[4096],
        extend_lens=[2048],
        fill_lens=[30_000],
        req_pool_indices=[2],
        encoder_swa_reset=[True],
    )

    # (a) Attention DP > 1 via get_parallel() -> must return None (never skip).
    with (
        tpu_envs.SGLANG_TPU_DSV41_DECODER_REPLAY_ROWS.override("prompt"),
        tpu_envs.SGLANG_TPU_DSV41_DRAFT_EXTEND_KV_SKIP_OLD.override(True),
        patch.object(
            bsw,
            "get_parallel",
            return_value=types.SimpleNamespace(attn_dp_size=8),
        ),
    ):
        assert worker._maybe_skip_extend_draft_kv(mid_batch, tail) is None

    # (a2) Attention DP > 1 via worker._dp_attention -> must return None.
    worker._dp_attention = True
    with (
        tpu_envs.SGLANG_TPU_DSV41_DECODER_REPLAY_ROWS.override("prompt"),
        tpu_envs.SGLANG_TPU_DSV41_DRAFT_EXTEND_KV_SKIP_OLD.override(True),
    ):
        assert worker._maybe_skip_extend_draft_kv(mid_batch, tail) is None
    worker._dp_attention = False

    # (b) Boundary cases that MUST NOT skip (plan.num_rows > 0):
    # - Short prompt < 128 tokens (prefix=0, extend=64, fill=64)
    # - Radix/HiCache hit leaving < 128 new tokens (prefix=16320, extend=64, fill=16384)
    # - Chunk crossing the 128-token SWA window boundary (prefix=10000, extend=2048, fill=12100)
    boundary_cases = (
        ("short_prompt_lt_128", [0], [64], [64]),
        ("hicache_hit_lt_128_new", [16_320], [64], [16_384]),
        ("crosses_swa_128_boundary", [10_000], [2048], [12_100]),
    )
    with (
        tpu_envs.SGLANG_TPU_DSV41_DECODER_REPLAY_ROWS.override("prompt"),
        tpu_envs.SGLANG_TPU_DSV41_DRAFT_EXTEND_KV_SKIP_OLD.override(True),
        patch.object(
            bsw,
            "get_parallel",
            return_value=types.SimpleNamespace(attn_dp_size=1),
        ),
    ):
        for label, pref, ext, fill in boundary_cases:
            b = _make_extend_batch(
                prefix_lens=pref,
                extend_lens=ext,
                fill_lens=fill,
                req_pool_indices=[1],
                encoder_swa_reset=[True],
            )
            assert worker._maybe_skip_extend_draft_kv(b, tail) is None, label

        # (c) Mid-prompt chunk on attn_dp_size == 1 skips cleanly & resets swa_valid_from.
        pool.swa_valid_from[2] = 77_777
        got = worker._maybe_skip_extend_draft_kv(mid_batch, tail)
        assert got is tail
        assert int(pool.swa_valid_from[2]) == 4096


if __name__ == "__main__":
    import sys

    import pytest

    sys.exit(pytest.main([__file__, "-v"]))
