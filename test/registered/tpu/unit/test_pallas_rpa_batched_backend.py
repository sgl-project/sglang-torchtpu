# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the TPU Pallas batched-RPA attention backend (CPU-runnable)."""

from sglang.test.ci.ci_register import register_tpu_ci

register_tpu_ci(est_time=5, suite="stage-a-test-tpu-unit", chips=1)

import dataclasses
import types
import unittest
from typing import Optional
from unittest.mock import Mock, patch

import numpy as np
import torch

from sglang.srt.layers.attention.base_attn_backend import AttentionBackend
from sglang.srt.layers.radix_attention import AttentionType
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.speculative.spec_info import SpecInputType
from sglang.test.test_utils import CustomTestCase, enter_scope
from sglang_tpu.attention_pallas_rpa_base import (
    PallasForwardMetadata,
    _resolve_decode_query_size,
)
from sglang_tpu.attention_pallas_rpa_batched import (
    RPA_BATCHED_SPEC,
    TpuPallasRpaBatchedAttnBackend,
    _invoke_batched_kernel,
)
from sglang_tpu.host_metadata_cache import HostMetadataCache


class _BackendUnderTest(TpuPallasRpaBatchedAttnBackend):
    """Backend instance that skips the JAX-requiring kernel-op registration."""

    def __init__(
        self,
        page_size: int,
        req_to_token: torch.Tensor,
        speculative_step_id: int = 0,
        decode_query_size: int = 1,
    ) -> None:
        AttentionBackend.__init__(self)
        self.device = req_to_token.device
        self.page_size = page_size
        self.speculative_step_id = speculative_step_id
        self.decode_query_size = decode_query_size
        self.max_context_len = req_to_token.shape[1]
        self.req_to_token_pool = types.SimpleNamespace(req_to_token=req_to_token)
        self.forward_metadata = None
        self._op = None
        self._distribution_cache = {}
        self._host_metadata_cache = HostMetadataCache()
        self._host_page_cols = None
        self._is_hybrid_swa = False
        self.kv_cache_quant_dtype = None
        self.token_to_kv_pool = None
        # No decode context parallelism: one page covers page_size tokens.
        self._dcp = 1
        self._dcp_rank = 0
        self._page_stride = page_size


def _make_forward_batch(
    seq_lens: torch.Tensor,
    req_pool_indices: torch.Tensor,
    forward_mode: ForwardMode,
    extend_seq_lens: Optional[torch.Tensor] = None,
    spec_info=None,
    seq_lens_cpu: Optional[torch.Tensor] = None,
    req_pool_indices_cpu: Optional[torch.Tensor] = None,
    extend_seq_lens_cpu: Optional[list[int]] = None,
):
    if req_pool_indices_cpu is None:
        req_pool_indices_cpu = req_pool_indices.clone()

    return types.SimpleNamespace(
        seq_lens=seq_lens,
        req_pool_indices=req_pool_indices,
        req_pool_indices_cpu=req_pool_indices_cpu,
        forward_mode=forward_mode,
        extend_seq_lens=extend_seq_lens,
        extend_seq_lens_cpu=extend_seq_lens_cpu,
        spec_info=spec_info,
        seq_lens_cpu=seq_lens_cpu,
    )


def _build_req_to_token(
    num_reqs: int, max_context_len: int, base_slot: int = 0
) -> torch.Tensor:
    """req_to_token[r, s] = base_slot + r * max_context_len + s (deterministic)."""
    return (
        base_slot
        + torch.arange(num_reqs).unsqueeze(1) * max_context_len
        + torch.arange(max_context_len).unsqueeze(0)
    ).to(torch.int32)


def _build_meta(backend, fb) -> PallasForwardMetadata:
    """Mirror ``init_forward_metadata`` without the KV-pool commit hook."""
    non_empty_bs = backend._non_empty_batch_size(fb)
    return backend._build_metadata(fb, non_empty_bs)


class TestBatchedRpaMetadataDecode(CustomTestCase):
    """Decode-mode metadata: q_len == 1 per sequence, distribution = [0, 0, n]."""

    PAGE_SIZE = 16
    PAGES_PER_SEQ = 4
    MAX_CONTEXT_LEN = PAGE_SIZE * PAGES_PER_SEQ  # 64

    def setUp(self):
        self.bs = 3
        self.req_to_token = _build_req_to_token(
            num_reqs=8, max_context_len=self.MAX_CONTEXT_LEN
        )
        self.backend = _BackendUnderTest(self.PAGE_SIZE, self.req_to_token)
        self.req_pool_indices = torch.tensor([5, 2, 7], dtype=torch.int64)
        self.seq_lens = torch.tensor([10, 24, 33], dtype=torch.int32)
        self.fb = _make_forward_batch(
            seq_lens=self.seq_lens,
            req_pool_indices=self.req_pool_indices,
            forward_mode=ForwardMode.DECODE,
        )

    def _build(self) -> PallasForwardMetadata:
        return _build_meta(self.backend, self.fb)

    def test_returns_pallas_forward_metadata(self):
        self.assertIsInstance(self._build(), PallasForwardMetadata)

    def test_kv_lens_matches_seq_lens(self):
        meta = self._build()
        self.assertTrue(torch.equal(meta.kv_lens, self.seq_lens.to(torch.int32)))
        self.assertEqual(meta.kv_lens.dtype, torch.int32)

    def test_cu_q_lens_decode_is_arange(self):
        meta = self._build()
        expected = torch.arange(self.bs + 1, dtype=torch.int32)
        self.assertTrue(torch.equal(meta.cu_q_lens, expected))
        self.assertEqual(meta.cu_q_lens.dtype, torch.int32)

    def test_cu_kv_lens_is_rectangular(self):
        meta = self._build()
        stride = self.PAGES_PER_SEQ * self.PAGE_SIZE
        expected = (torch.arange(self.bs + 1) * stride).to(torch.int32)
        self.assertTrue(torch.equal(meta.cu_kv_lens, expected))
        self.assertEqual(meta.cu_kv_lens.dtype, torch.int32)

    def test_page_indices_layout(self):
        meta = self._build()
        self.assertEqual(
            tuple(meta.page_indices.shape), (self.bs * self.PAGES_PER_SEQ,)
        )
        self.assertEqual(meta.page_indices.dtype, torch.int32)
        for i in range(self.bs):
            pool_idx = int(self.req_pool_indices[i])
            for j in range(self.PAGES_PER_SEQ):
                expected = (
                    int(self.req_to_token[pool_idx, j * self.PAGE_SIZE])
                    // self.PAGE_SIZE
                )
                got = int(meta.page_indices[i * self.PAGES_PER_SEQ + j])
                self.assertEqual(got, expected, f"seq {i} page {j} mismatch")

    def test_distribution_decode_all_active(self):
        # Batched layout is [mixed, mixed + prefill, total]: a decode batch is
        # entirely the trailing DECODE range, [0, 0, n].
        meta = self._build()
        expected = torch.tensor([0, 0, self.bs], dtype=torch.int32)
        self.assertTrue(torch.equal(meta.distribution, expected))
        self.assertEqual(meta.distribution.dtype, torch.int32)

    def test_no_swa_page_indices(self):
        self.assertIsNone(self._build().swa_page_indices)


class TestBatchedRpaMetadataExtend(CustomTestCase):
    """Extend-mode metadata: cu_q_lens from extend_seq_lens, distribution [n,n,n]."""

    PAGE_SIZE = 16
    PAGES_PER_SEQ = 4
    MAX_CONTEXT_LEN = PAGE_SIZE * PAGES_PER_SEQ  # 64

    def setUp(self):
        self.bs = 3
        self.req_to_token = _build_req_to_token(
            num_reqs=8, max_context_len=self.MAX_CONTEXT_LEN
        )
        self.backend = _BackendUnderTest(self.PAGE_SIZE, self.req_to_token)
        self.req_pool_indices = torch.tensor([0, 3, 6], dtype=torch.int64)
        self.seq_lens = torch.tensor([12, 40, 20], dtype=torch.int32)
        self.extend_seq_lens = torch.tensor([12, 8, 20], dtype=torch.int32)
        self.fb = _make_forward_batch(
            seq_lens=self.seq_lens,
            req_pool_indices=self.req_pool_indices,
            forward_mode=ForwardMode.EXTEND,
            extend_seq_lens=self.extend_seq_lens,
        )

    def _build(self) -> PallasForwardMetadata:
        return _build_meta(self.backend, self.fb)

    def test_cu_q_lens_is_cumsum_of_extend_seq_lens(self):
        meta = self._build()
        expected = torch.zeros(self.bs + 1, dtype=torch.int32)
        expected[1:] = torch.cumsum(self.extend_seq_lens, dim=0, dtype=torch.int32)
        self.assertTrue(torch.equal(meta.cu_q_lens, expected))

    def test_distribution_extend_is_mixed_only(self):
        # Batched-specific: extend batches are encoded MIXED [n, n, n] (the
        # leading range of the batched kernel's [mixed, mixed + prefill, total]
        # layout), NOT v3's [0, n, n]. The batched kernel never runs the
        # pure-prefill range.
        meta = self._build()
        expected = torch.full((3,), self.bs, dtype=torch.int32)
        self.assertTrue(
            torch.equal(meta.distribution, expected),
            f"expected MIXED [{self.bs},{self.bs},{self.bs}], got {meta.distribution.tolist()}",
        )

    def test_kv_lens_is_full_seq_lens(self):
        meta = self._build()
        self.assertTrue(torch.equal(meta.kv_lens, self.seq_lens.to(torch.int32)))


class TestBatchedRpaDistributionEncoding(CustomTestCase):
    """Directly exercise the batched distribution encoder."""

    def _backend(self):
        return _BackendUnderTest(
            16, _build_req_to_token(num_reqs=4, max_context_len=64)
        )

    def test_decode_is_the_tail_range(self):
        dist = self._backend()._make_rpa_distribution_cpu(
            is_decode=True, non_empty_bs=5
        )
        self.assertTrue(torch.equal(dist, torch.tensor([0, 0, 5], dtype=torch.int32)))

    def test_extend_is_mixed_only(self):
        dist = self._backend()._make_rpa_distribution_cpu(
            is_decode=False, non_empty_bs=5
        )
        self.assertTrue(torch.equal(dist, torch.tensor([5, 5, 5], dtype=torch.int32)))
        self.assertEqual(dist.dtype, torch.int32)


class TestBatchedRpaNonEmptyBatchSize(CustomTestCase):
    """`_non_empty_batch_size` clips DP-sync tail padding; interior zeros raise."""

    def _backend(self):
        return _BackendUnderTest(
            16, _build_req_to_token(num_reqs=8, max_context_len=64)
        )

    def test_no_padding_returns_full_count(self):
        fb = _make_forward_batch(
            seq_lens=torch.tensor([10, 20, 30], dtype=torch.int32),
            req_pool_indices=torch.tensor([0, 1, 2], dtype=torch.int64),
            forward_mode=ForwardMode.DECODE,
        )
        self.assertEqual(self._backend()._non_empty_batch_size(fb), 3)

    def test_trailing_zero_rows_are_clipped(self):
        fb = _make_forward_batch(
            seq_lens=torch.tensor([10, 20, 0, 0], dtype=torch.int32),
            req_pool_indices=torch.tensor([0, 1, 2, 3], dtype=torch.int64),
            forward_mode=ForwardMode.DECODE,
        )
        self.assertEqual(self._backend()._non_empty_batch_size(fb), 2)

    def test_all_zero_rows_is_zero(self):
        fb = _make_forward_batch(
            seq_lens=torch.zeros(4, dtype=torch.int32),
            req_pool_indices=torch.arange(4, dtype=torch.int64),
            forward_mode=ForwardMode.DECODE,
        )
        self.assertEqual(self._backend()._non_empty_batch_size(fb), 0)

    def test_interior_zero_row_raises(self):
        fb = _make_forward_batch(
            seq_lens=torch.tensor([10, 0, 30], dtype=torch.int32),
            req_pool_indices=torch.tensor([0, 1, 2], dtype=torch.int64),
            forward_mode=ForwardMode.DECODE,
        )
        with self.assertRaises(ValueError):
            self._backend()._non_empty_batch_size(fb)


class TestBatchedRpaKernelArguments(CustomTestCase):
    def test_attention_sink_reaches_the_kernel(self):
        from sglang_tpu import attention_pallas_rpa_batched

        kernel = Mock(return_value="out")
        sinks = object()
        with patch.object(
            attention_pallas_rpa_batched, "kv_layout", return_value="layout"
        ):
            attention_pallas_rpa_batched._invoke_batched_kernel(
                kernel,
                queries="q",
                keys="k",
                values="v",
                kv_cache_fused="cache",
                kv_lens="kv_lens",
                page_indices="pages",
                cu_q_lens="cu_q_lens",
                cu_kv_lens="cu_kv_lens",
                distribution="distribution",
                attention_sink=sinks,
                sm_scale=0.125,
                sliding_window=128,
                soft_cap=None,
                k_scale=None,
                v_scale=None,
            )
        self.assertIs(kernel.call_args.kwargs["attention_sink"], sinks)

    def test_non_causal_and_decode_query_size_reach_the_kernel(self):
        from sglang_tpu import attention_pallas_rpa_batched

        kernel = Mock(return_value="out")
        with patch.object(
            attention_pallas_rpa_batched, "kv_layout", return_value="layout"
        ):
            _invoke_batched_kernel(
                kernel,
                queries="q",
                keys="k",
                values="v",
                kv_cache_fused="cache",
                kv_lens="kv_lens",
                page_indices="pages",
                cu_q_lens="cu_q_lens",
                cu_kv_lens="cu_kv_lens",
                distribution="distribution",
                attention_sink=None,
                sm_scale=0.125,
                sliding_window=128,
                soft_cap=None,
                k_scale=None,
                v_scale=None,
                decode_query_size=16,
                use_causal_mask=False,
            )
        self.assertEqual(kernel.call_args.kwargs["decode_query_size"], 16)
        self.assertIs(kernel.call_args.kwargs["use_causal_mask"], False)
        self.assertEqual(kernel.call_args.kwargs["sliding_window"], 128)


class TestBatchedRpaDecodeStageRouting(CustomTestCase):
    """DECODE-stage routing and decode_query_size forwarding for batched RPA."""

    WIDTH = 4

    def _backend(self, decode_query_size: int) -> _BackendUnderTest:
        backend = _BackendUnderTest(
            page_size=16,
            req_to_token=_build_req_to_token(num_reqs=8, max_context_len=64),
            decode_query_size=decode_query_size,
        )
        backend.token_to_kv_pool = types.SimpleNamespace(
            get_fused_kv_buffer=lambda _layer_id: torch.empty(0)
        )
        return backend

    def _forward_batch(
        self,
        forward_mode: ForwardMode,
        num_tokens_per_req: int,
        extend_seq_lens: Optional[list[int]] = None,
    ):
        bs = 3
        ext_tensor = (
            torch.tensor(extend_seq_lens, dtype=torch.int32)
            if extend_seq_lens is not None
            else None
        )
        return (
            _make_forward_batch(
                seq_lens=torch.tensor([10, 24, 33], dtype=torch.int32),
                req_pool_indices=torch.tensor([5, 2, 7], dtype=torch.int64),
                forward_mode=forward_mode,
                extend_seq_lens=ext_tensor,
                extend_seq_lens_cpu=extend_seq_lens,
                spec_info=types.SimpleNamespace(
                    num_tokens_per_req=num_tokens_per_req,
                    spec_input_type=SpecInputType.EAGLE_DRAFT_EXTEND,
                ),
            ),
            bs,
        )

    def _run_forward(
        self,
        backend: _BackendUnderTest,
        forward_mode: ForwardMode,
        num_tokens_per_req: int,
        *,
        extend_seq_lens: Optional[list[int]] = None,
        attn_type: AttentionType = AttentionType.DECODER,
        sliding_window_size: Optional[int] = None,
    ) -> dict:
        from sglang_tpu import attention_pallas_rpa_batched

        fb, _ = self._forward_batch(forward_mode, num_tokens_per_req, extend_seq_lens)
        backend.forward_metadata = _build_meta(backend, fb)
        captured: dict = {}

        def recording_op(
            q,
            k,
            v,
            kv_cache,
            kv_lens,
            page_indices,
            cu_q_lens,
            cu_kv_lens,
            distribution,
            sinks,
            scaling,
            sliding_window,
            soft_cap,
            k_scale,
            v_scale,
            decode_query_size=1,
            use_causal_mask=True,
            layer_idx=None,
        ):
            def kernel(*_args, **kwargs):
                captured["kernel_kwargs"] = kwargs

            with patch.object(
                attention_pallas_rpa_batched, "kv_layout", return_value="layout"
            ):
                _invoke_batched_kernel(
                    kernel,
                    queries=q,
                    keys=k,
                    values=v,
                    kv_cache_fused=kv_cache,
                    kv_lens=kv_lens,
                    page_indices=page_indices,
                    cu_q_lens=cu_q_lens,
                    cu_kv_lens=cu_kv_lens,
                    distribution=distribution,
                    attention_sink=sinks,
                    sm_scale=scaling,
                    sliding_window=sliding_window,
                    soft_cap=soft_cap,
                    k_scale=k_scale,
                    v_scale=v_scale,
                    decode_query_size=decode_query_size,
                    use_causal_mask=use_causal_mask,
                )
            captured["distribution"] = distribution.tolist()
            captured["decode_query_size"] = decode_query_size
            return torch.zeros_like(q)

        backend._op = recording_op
        layer = types.SimpleNamespace(
            tp_q_head_num=2,
            tp_k_head_num=1,
            tp_v_head_num=1,
            qk_head_dim=4,
            v_head_dim=4,
            layer_id=0,
            sliding_window_size=sliding_window_size,
            logit_cap=0,
            scaling=1.0,
            is_cross_attention=False,
            attn_type=attn_type,
        )
        num_tokens = int(backend.forward_metadata.cu_q_lens[-1])
        backend._forward(
            q=torch.zeros(num_tokens, 8),
            k=torch.zeros(num_tokens, 4),
            v=torch.zeros(num_tokens, 4),
            layer=layer,
            forward_batch=fb,
        )
        return captured

    def test_spec_enables_decode_query_size_for_speculative_servers(self):
        self.assertTrue(RPA_BATCHED_SPEC.supports_decode_query_size)
        spec = types.SimpleNamespace(speculative_num_draft_tokens=self.WIDTH)
        with patch("sglang_tpu.attention_pallas_rpa_base.get_spec", return_value=spec):
            self.assertEqual(
                _resolve_decode_query_size(
                    supports_decode_query_size=RPA_BATCHED_SPEC.supports_decode_query_size,
                    spec_enabled=True,
                ),
                self.WIDTH,
            )
            self.assertEqual(
                _resolve_decode_query_size(
                    supports_decode_query_size=RPA_BATCHED_SPEC.supports_decode_query_size,
                    spec_enabled=False,
                ),
                1,
            )

    def test_target_verify_and_dflash_draft_block_route_to_decode_stage(self):
        # Both target verify (causal DECODER) and DFlash draft block forwards
        # (non-causal ENCODER_ONLY, optional sliding window) run TARGET_VERIFY
        # with num_tokens_per_req == decode_query_size and must take DECODE
        # ([0, 0, bs]) rather than MIXED ([bs, bs, bs]).
        backend = self._backend(self.WIDTH)
        for attn_type, window, expected_causal, expected_window in (
            (AttentionType.DECODER, None, True, None),
            (AttentionType.ENCODER_ONLY, None, False, None),
            (AttentionType.ENCODER_ONLY, 127, False, 128),
        ):
            with self.subTest(attn_type=attn_type, window=window):
                got = self._run_forward(
                    backend,
                    ForwardMode.TARGET_VERIFY,
                    self.WIDTH,
                    attn_type=attn_type,
                    sliding_window_size=window,
                )
                self.assertEqual(got["distribution"], [0, 0, 3])
                self.assertEqual(got["decode_query_size"], self.WIDTH)
                self.assertEqual(got["kernel_kwargs"]["decode_query_size"], self.WIDTH)
                self.assertIs(got["kernel_kwargs"]["use_causal_mask"], expected_causal)
                self.assertEqual(
                    got["kernel_kwargs"]["sliding_window"], expected_window
                )

    def test_mismatched_block_width_stays_on_mixed_stage(self):
        # Dense-layout DSpark uses block width K = WIDTH - 1 while target verify
        # uses K + 1; mismatched widths must stay on MIXED ([bs, bs, bs]) with
        # decode_query_size=1.
        backend = self._backend(self.WIDTH)
        for block_width in (self.WIDTH - 1, self.WIDTH + 1):
            with self.subTest(block_width=block_width):
                got = self._run_forward(
                    backend,
                    ForwardMode.TARGET_VERIFY,
                    block_width,
                    attn_type=AttentionType.ENCODER_ONLY,
                )
                self.assertEqual(got["distribution"], [3, 3, 3])
                self.assertEqual(got["decode_query_size"], 1)
                self.assertEqual(got["kernel_kwargs"]["decode_query_size"], 1)

    def test_draft_extend_v2_routes_uniform_width_to_decode_and_ragged_to_mixed(self):
        backend = self._backend(self.WIDTH)
        uniform = self._run_forward(
            backend,
            ForwardMode.DRAFT_EXTEND_V2,
            self.WIDTH,
            extend_seq_lens=[self.WIDTH] * 3,
        )
        self.assertEqual(uniform["distribution"], [0, 0, 3])
        self.assertEqual(uniform["decode_query_size"], self.WIDTH)

        for lens in ([self.WIDTH - 1, self.WIDTH, self.WIDTH], [self.WIDTH + 1] * 3):
            with self.subTest(lens=lens):
                ragged = self._run_forward(
                    backend,
                    ForwardMode.DRAFT_EXTEND_V2,
                    self.WIDTH,
                    extend_seq_lens=lens,
                )
                self.assertEqual(ragged["distribution"], [3, 3, 3])
                self.assertEqual(ragged["decode_query_size"], 1)

    def test_plain_decode_and_extend_keep_single_token_decode_query_size(self):
        backend = self._backend(self.WIDTH)
        dec = self._run_forward(backend, ForwardMode.DECODE, self.WIDTH)
        self.assertEqual(dec["distribution"], [0, 0, 3])
        self.assertEqual(dec["decode_query_size"], 1)

        ext = self._run_forward(
            backend,
            ForwardMode.EXTEND,
            self.WIDTH,
            extend_seq_lens=[self.WIDTH] * 3,
        )
        self.assertEqual(ext["distribution"], [3, 3, 3])
        self.assertEqual(ext["decode_query_size"], 1)

    def test_non_causal_rejected_under_context_parallel_paths(self):
        # Gather-mode PCP and DCP kernels have no non-causal mode and must fail
        # loudly rather than silently running causal attention.
        layer = types.SimpleNamespace(
            tp_q_head_num=2,
            tp_k_head_num=1,
            tp_v_head_num=1,
            qk_head_dim=4,
            v_head_dim=4,
            layer_id=0,
            sliding_window_size=None,
            logit_cap=0,
            scaling=1.0,
            is_cross_attention=False,
            attn_type=AttentionType.ENCODER_ONLY,
        )
        fb = types.SimpleNamespace(spec_info=None, capture_hidden_mode=None)

        with self.subTest("gather_pcp"):
            backend = self._backend(1)
            backend.forward_metadata = PallasForwardMetadata(
                kv_lens=torch.tensor([1], dtype=torch.int32),
                cu_q_lens=torch.tensor([0, 1], dtype=torch.int32),
                cu_kv_lens=torch.tensor([0, 16], dtype=torch.int32),
                page_indices=torch.tensor([0], dtype=torch.int32),
                distribution=torch.tensor([1, 1, 1], dtype=torch.int32),
                active_num_tokens=torch.tensor(1, dtype=torch.int32),
                cp_write_segments=torch.zeros((3, 1), dtype=torch.int32),
                cp_write_num_segments=torch.zeros((1,), dtype=torch.int32),
            )
            with (
                patch(
                    "sglang_tpu.attention_pallas_rpa_base.all_gather_and_write_kv",
                    return_value=(None, None),
                ),
                patch(
                    "sglang_tpu.attention_pallas_rpa_base.get_parallel",
                    return_value=types.SimpleNamespace(attn_cp_group=None),
                ),
                self.assertRaisesRegex(NotImplementedError, "causal"),
            ):
                backend._forward(
                    q=torch.zeros(1, 8),
                    k=torch.zeros(1, 4),
                    v=torch.zeros(1, 4),
                    layer=layer,
                    forward_batch=fb,
                )

        with self.subTest("dcp"):
            backend = self._backend(1)
            backend._dcp = 2
            backend.forward_metadata = PallasForwardMetadata(
                kv_lens=torch.tensor([1], dtype=torch.int32),
                cu_q_lens=torch.tensor([0, 1], dtype=torch.int32),
                cu_kv_lens=torch.tensor([0, 16], dtype=torch.int32),
                page_indices=torch.tensor([0], dtype=torch.int32),
                distribution=torch.tensor([0, 0, 1], dtype=torch.int32),
                active_num_tokens=torch.tensor(1, dtype=torch.int32),
            )
            with self.assertRaisesRegex(NotImplementedError, "causal"):
                backend._forward(
                    q=torch.zeros(1, 8),
                    k=torch.zeros(1, 4),
                    v=torch.zeros(1, 4),
                    layer=layer,
                    forward_batch=fb,
                )


class TestBatchedRpaNonCausalAndSwaKernelLogic(CustomTestCase):
    """Pure-JAX CPU tests for batched RPA non-causal/SWA masks, schedule, and config."""

    NUM_Q_HEADS = 8
    NUM_KV_HEADS = 2
    BQ_SZ = 16
    BKV_SZ = 32
    # (q_base, k_id, total_kv_len): a full tile, then a sequence ending mid-tile.
    SEQS = ((48, 32, 64), (100, 96, 107))

    def setUp(self):
        super().setUp()
        from sglang_tpu import pallas_export

        enter_scope(
            self,
            patch.object(
                pallas_export, "get_pallas_tpu_device_kind", return_value="TPU7x"
            ),
        )
        enter_scope(self, pallas_export.tpu_info_for_cpu_export())

    def _make_cfgs(
        self,
        causal: bool,
        *,
        mode=None,
        sliding_window: int | None = None,
        cp_group_size: int | None = None,
        attention_scope=None,
        kv_layout=None,
        page_size: int = 16,
        bkv_sz: int | None = None,
        bq_sz: int | None = None,
        decode_query_size: int | None = None,
        transposed: bool = False,
    ):
        import jax.numpy as jnp

        from sglang_tpu.attention.pallas.batched_rpa import configs

        mode = configs.RpaCase.DECODE if mode is None else mode
        attention_scope = (
            configs.AttentionScope.FULL if attention_scope is None else attention_scope
        )
        kv_layout = (
            configs.KVLayout.HEAD_ALONG_SUBLANE if kv_layout is None else kv_layout
        )
        bq = self.BQ_SZ if bq_sz is None else bq_sz
        bkv = self.BKV_SZ if bkv_sz is None else bkv_sz
        dq = bq if decode_query_size is None else decode_query_size
        return configs.RpaConfigs(
            block=configs.BlockSizes(
                bq_sz=bq, bq_c_sz=bq, bkv_sz=bkv, batch_size=2, n_buffer=3
            ),
            model=configs.ModelConfigs(
                num_q_heads=self.NUM_Q_HEADS,
                num_kv_heads=self.NUM_KV_HEADS,
                head_dim=128,
                mask_value=-1e9,
                sliding_window=sliding_window,
                causal=causal,
            ),
            serve=configs.ServingConfigs(
                num_seqs=2,
                page_size=page_size,
                total_q_tokens=2 * bq,
                num_page_indices=64,
                dtype_q=jnp.bfloat16,
                dtype_kv=jnp.bfloat16,
                dtype_out=jnp.float32,
                decode_query_size=dq,
                cp_group_size=cp_group_size,
                attention_scope=attention_scope,
                kv_layout=kv_layout,
                transposed=transposed,
            ),
            mode=mode,
            vmem_limit_bytes=64 * 1024 * 1024,
        )

    def _expected_mask(self, cfgs, bq_start, rows, causal, sliding_window=None):
        heads = cfgs.aligned_num_q_heads_per_kv_head
        out = []
        for q_base, k_id, total in self.SEQS:
            q_pos = q_base + bq_start + np.arange(rows)[:, None] // heads
            k_pos = k_id + np.arange(self.BKV_SZ)[None, :]
            mask = (q_pos >= k_pos) if causal else (k_pos < total)
            if sliding_window is not None:
                mask = mask & (q_pos - k_pos < sliding_window)
            out.append(np.broadcast_to(mask, (self.NUM_KV_HEADS, rows, self.BKV_SZ)))
        return out

    def _generate_masks(self, cfgs, bq_start, rows, causal):
        import jax.numpy as jnp

        from sglang_tpu.attention.pallas.batched_rpa import flash_attention

        processed_q_len = [jnp.int32(q_base) for q_base, _, _ in self.SEQS]
        processed_kv_len = [jnp.int32(k_id) for _, k_id, _ in self.SEQS]
        kv_len_left = (
            None
            if causal
            else [jnp.int32(total - k_id) for _, k_id, total in self.SEQS]
        )
        return flash_attention.generate_mask(
            (self.NUM_KV_HEADS, rows, self.BKV_SZ),
            processed_q_len=processed_q_len,
            processed_kv_len=processed_kv_len,
            cfgs=cfgs,
            bq_start=bq_start,
            kv_len_left=kv_len_left,
        )

    def test_generate_mask_matches_reference_across_causal_and_sliding_window(self):
        for sliding_window in (None, 4, 20, 1000):
            for causal in (True, False):
                for bq_start in (0, 8):
                    with self.subTest(
                        causal=causal, bq_start=bq_start, sliding_window=sliding_window
                    ):
                        cfgs = self._make_cfgs(causal, sliding_window=sliding_window)
                        rows = (
                            self.BQ_SZ - bq_start
                        ) * cfgs.aligned_num_q_heads_per_kv_head
                        masks = self._generate_masks(cfgs, bq_start, rows, causal)
                        expected = self._expected_mask(
                            cfgs, bq_start, rows, causal, sliding_window
                        )
                        for actual, want in zip(masks, expected):
                            actual_full = np.broadcast_to(
                                np.asarray(actual), want.shape
                            )
                            np.testing.assert_array_equal(actual_full, want)

    def test_noncausal_window_sees_later_keys_and_bounds_left_edge_and_tail(self):
        cfgs = self._make_cfgs(causal=False, sliding_window=8)
        heads = cfgs.aligned_num_q_heads_per_kv_head
        mask = np.asarray(
            self._generate_masks(cfgs, 0, self.BQ_SZ * heads, causal=False)[1]
        )[0]
        first_query = mask[0]  # position 100, keys 96 + col
        self.assertTrue(first_query[4:11].all())  # keys 100..106 (self and later)
        self.assertTrue(first_query[0:4].all())  # keys 96..99 (within window of 8)
        self.assertFalse(first_query[11:].any())  # past sequence end
        last_query = mask[-1]  # position 115: window starts at 108 > 106
        self.assertFalse(last_query.any())

    def test_noncausal_mask_drops_stale_tile_tail(self):
        cfgs = self._make_cfgs(causal=False)
        rows = self.BQ_SZ * cfgs.aligned_num_q_heads_per_kv_head
        mask = np.broadcast_to(
            np.asarray(self._generate_masks(cfgs, 0, rows, causal=False)[1]),
            (self.NUM_KV_HEADS, rows, self.BKV_SZ),
        )
        self.assertTrue(mask[:, :, :11].all())
        self.assertFalse(mask[:, :, 11:].any())

    def test_noncausal_swa_zeroes_probabilities_on_all_masked_rows(self):
        import jax.numpy as jnp

        from sglang_tpu.attention.pallas.batched_rpa import flash_attention

        cfgs = self._make_cfgs(causal=False, sliding_window=8)
        heads = cfgs.aligned_num_q_heads_per_kv_head
        rows = self.BQ_SZ * heads
        q = jnp.ones((2, self.NUM_KV_HEADS, rows, 128), dtype=jnp.bfloat16)
        k = jnp.ones((2, self.NUM_KV_HEADS, self.BKV_SZ, 128), dtype=jnp.bfloat16)
        m_prev = jnp.full((self.NUM_KV_HEADS, rows, 128), -jnp.inf, dtype=jnp.float32)
        l_prev = jnp.zeros((self.NUM_KV_HEADS, rows, 128), dtype=jnp.float32)
        is_last_k = jnp.ones((1, 2), dtype=jnp.int32)
        p, _, _, _, _ = flash_attention.flash_attention_qk_softmax(
            jnp.int32(0),
            q,
            k,
            m_prev,
            l_prev,
            is_last_k,
            processed_q_len=[jnp.int32(q_base) for q_base, _, _ in self.SEQS],
            processed_kv_len=[jnp.int32(k_id) for _, k_id, _ in self.SEQS],
            cfgs=cfgs,
            bq_start=0,
            kv_len_left=[jnp.int32(total - k_id) for _, k_id, total in self.SEQS],
        )
        # On sequence 1, the last query row (pos 115) has no key in its window
        # on this tile; zero_masked must zero p instead of exp(mask - mask) == 1.
        np.testing.assert_array_equal(np.asarray(p[1, :, -1, :]), 0.0)
        # Keys past the 11-token valid tail must also have exact 0 probability.
        np.testing.assert_array_equal(np.asarray(p[1, :, :, 11:]), 0.0)

    def test_get_end_k_idx_for_causal_and_noncausal(self):
        from sglang_tpu.attention.pallas.batched_rpa import schedule

        for q_offset, q_idx, q_sz_task, num_k in (
            (0, 0, 16, 8),
            (64, 1, 16, 8),
            (240, 0, 16, 8),
            (100, 0, 7, 4),
        ):
            with self.subTest(
                q_offset=q_offset, q_idx=q_idx, q_sz_task=q_sz_task, num_k=num_k
            ):
                kw = dict(
                    q_offset=q_offset, q_idx=q_idx, q_sz_task=q_sz_task, num_k=num_k
                )
                expected_causal = min(
                    num_k,
                    (q_offset + q_idx * self.BQ_SZ + q_sz_task - 1) // self.BKV_SZ + 1,
                )
                self.assertEqual(
                    int(schedule.get_end_k_idx(**kw, cfgs=self._make_cfgs(True))),
                    expected_causal,
                )
                self.assertEqual(
                    int(schedule.get_end_k_idx(**kw, cfgs=self._make_cfgs(False))),
                    num_k,
                )

    def test_decode_end_k_idx_unchanged_by_noncausal(self):
        from sglang_tpu.attention.pallas.batched_rpa import schedule

        total_kv_len, q_len = 250, 16
        num_k = -(-total_kv_len // self.BKV_SZ)
        kw = dict(q_offset=total_kv_len - q_len, q_idx=0, q_sz_task=q_len, num_k=num_k)
        self.assertEqual(
            int(schedule.get_end_k_idx(**kw, cfgs=self._make_cfgs(True))), num_k
        )
        self.assertEqual(
            int(schedule.get_end_k_idx(**kw, cfgs=self._make_cfgs(False))), num_k
        )

    def test_validate_non_causal_rejects_unsupported_and_accepts_sliding_window(self):
        from sglang_tpu.attention.pallas.batched_rpa import configs

        for kwargs in (
            dict(cp_group_size=2),
            dict(attention_scope=configs.AttentionScope.CACHE_ONLY),
            dict(attention_scope=configs.AttentionScope.NEW_TOKENS_ONLY),
            dict(attention_scope=configs.AttentionScope.STRIPED),
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(NotImplementedError):
                    self._make_cfgs(causal=False, **kwargs).validate_non_causal()
                self._make_cfgs(causal=True, **kwargs).validate_non_causal()

        # Non-causal FULL accepts both full attention and sliding window.
        self._make_cfgs(causal=False).validate_non_causal()
        self._make_cfgs(causal=False, sliding_window=128).validate_non_causal()

    def test_kernel_name_marks_noncausal_and_disables_transposed(self):
        from sglang_tpu.attention.pallas.batched_rpa import configs, kernel

        causal = self._make_cfgs(True, sliding_window=128)
        noncausal = dataclasses.replace(
            causal, model=dataclasses.replace(causal.model, causal=False)
        )
        self.assertNotIn("-nc", kernel.get_kernel_name(causal))
        self.assertIn("-sw128-nc", kernel.get_kernel_name(noncausal))

        # Transposed prefill tile implements only causal FULL masks; non-causal
        # must disable use_transposed even when serve.transposed is True.
        transposed_kwargs = dict(
            mode=configs.RpaCase.MIXED,
            kv_layout=configs.KVLayout.SEQ_ALONG_LANE,
            page_size=256,
            bkv_sz=256,
            bq_sz=32,
            transposed=True,
        )
        cfg_causal = dataclasses.replace(
            self._make_cfgs(True, **transposed_kwargs),
            block=configs.BlockSizes(
                bq_sz=32, bq_c_sz=32, bkv_sz=256, batch_size=1, n_buffer=3
            ),
            model=configs.ModelConfigs(
                num_q_heads=8, num_kv_heads=2, head_dim=64, mask_value=-1e9, causal=True
            ),
        )
        cfg_noncausal = dataclasses.replace(
            cfg_causal, model=dataclasses.replace(cfg_causal.model, causal=False)
        )
        self.assertTrue(cfg_causal.use_transposed)
        self.assertFalse(cfg_noncausal.use_transposed)

    def test_decode_block_sizes_and_bkv_p_new_scale_with_decode_query_size(self):
        import jax.numpy as jnp

        from sglang_tpu.attention.pallas.batched_rpa import configs, wrapper

        model = configs.ModelConfigs(
            num_q_heads=32, num_kv_heads=8, head_dim=128, mask_value=-1e9, causal=False
        )
        for decode_query_size in (1, 16):
            with self.subTest(decode_query_size=decode_query_size):
                serve = configs.ServingConfigs(
                    num_seqs=16,
                    page_size=256,
                    total_q_tokens=16 * decode_query_size,
                    num_page_indices=16 * 128,
                    dtype_q=jnp.bfloat16,
                    dtype_kv=jnp.bfloat16,
                    dtype_out=jnp.bfloat16,
                    decode_query_size=decode_query_size,
                )
                decode_blocks, _ = wrapper.calculate_block_sizes(model, serve, 64 << 20)
                self.assertEqual(decode_blocks.bq_sz, decode_query_size)
                self.assertEqual(decode_blocks.bq_c_sz, decode_query_size)

        # bkv_p_new in multi-token DECODE: HEAD_ALONG_SUBLANE caps at bkv_p;
        # SEQ_ALONG_LANE caps at bkv_p + 1 so a cross-page new-KV fetch fits
        # even when bkv_sz == page_size (bkv_p == 1).
        for layout, bkv_sz, decode_q, expected_p_new in (
            (configs.KVLayout.HEAD_ALONG_SUBLANE, 256, 1, 1),
            (configs.KVLayout.SEQ_ALONG_LANE, 256, 1, 1),
            (configs.KVLayout.HEAD_ALONG_SUBLANE, 256, 16, 1),
            (configs.KVLayout.HEAD_ALONG_SUBLANE, 512, 16, 2),
            (configs.KVLayout.SEQ_ALONG_LANE, 256, 16, 2),
            (configs.KVLayout.SEQ_ALONG_LANE, 512, 16, 2),
        ):
            with self.subTest(layout=layout, bkv_sz=bkv_sz, decode_q=decode_q):
                cfg = self._make_cfgs(
                    causal=False,
                    mode=configs.RpaCase.DECODE,
                    kv_layout=layout,
                    page_size=256,
                    bkv_sz=bkv_sz,
                    bq_sz=decode_q,
                    decode_query_size=decode_q,
                )
                self.assertEqual(cfg.bkv_p_new, expected_p_new)


if __name__ == "__main__":
    unittest.main()
