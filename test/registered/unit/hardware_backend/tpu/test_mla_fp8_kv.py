"""CPU guards for the fp8 KV path of the Pallas MLA backend.

Covers the pieces that do not need a chip: the pool allocates genuine fp8
base tensors (no uint8 view), the per-tensor quantizer, and the backend's
fp8 branch handing quantized latents plus one shared scale to the kernel op.
"""

import functools
import importlib.machinery
import importlib.util
import sys
import types
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

_HAS_JAX = importlib.util.find_spec("jax") is not None

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.attention_pallas_mla import (
    TpuPallasMlaAttnBackend,
)
from sglang_tpu.attention_pallas_mla_sparse import (
    TpuPallasSparseMlaAttnBackend,
)
from sglang_tpu.attention_pallas_rpa_base import (
    _quantize_kv_to_fp8,
)
from sglang_tpu.kv_pool import (
    TpuFusedMLATokenToKVPool,
    TpuSplitMLATokenToKVPool,
    _zeros_kv_buffer,
)

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

FP8 = torch.float8_e4m3fn


class TestZerosKvBuffer(CustomTestCase):
    def test_fp8_buffer_is_a_zeroed_base_tensor(self):
        for dtype in (torch.float8_e4m3fn, torch.float8_e5m2, torch.bfloat16):
            with self.subTest(dtype=dtype):
                buf = _zeros_kv_buffer((3, 8), dtype, "cpu")
                self.assertEqual(buf.dtype, dtype)
                self.assertIsNone(buf._base)  # not a view over other storage
                self.assertEqual(
                    buf.untyped_storage().nbytes(), buf.numel() * buf.element_size()
                )
                self.assertEqual(float(buf.to(torch.float32).abs().sum()), 0.0)

    def test_mla_pool_layers_are_fp8_bases(self):
        pool = TpuFusedMLATokenToKVPool(
            size=64,
            page_size=32,
            dtype=FP8,
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            layer_num=2,
            device="cpu",
            enable_memory_saver=False,
        )
        self.assertEqual(pool.store_dtype, FP8)
        for layer_id in range(2):
            buf = pool.get_fused_kv_buffer(layer_id)
            self.assertEqual(buf.dtype, FP8)
            self.assertIsNone(buf._base)

    def test_split_pool_allocates_the_buffers_the_sparse_kernels_read(self):
        pool = TpuSplitMLATokenToKVPool(
            size=64,
            page_size=32,
            dtype=FP8,
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            layer_num=3,
            device="cpu",
            enable_memory_saver=False,
            index_head_dim=128,
            index_key_layers=[True, False, True],
        )
        # Per token: 512 NoPE bytes, 64 RoPE bytes padded to 128, and a
        # 256-byte index-key record. Each buffer must be a whole uint8 tensor,
        # not a view, or the ops cannot update it in place and copy the pool.
        expected = {
            pool.get_nope_cache: (pool.num_pages, 32, 4, 128),
            pool.get_rope_cache: (pool.num_pages, 8, 4, 128),
            pool.get_index_key_cache: (pool.num_pages, 8, 4, 256),
        }
        total_bytes = 0
        for accessor, shape in expected.items():
            layers = (0, 2) if accessor == pool.get_index_key_cache else (0, 1, 2)
            for layer_id in layers:
                buf = accessor(layer_id)
                self.assertEqual(tuple(buf.shape), shape)
                self.assertEqual(buf.dtype, torch.uint8)
                self.assertIsNone(buf._base)
                total_bytes += buf.nbytes
        # A layer that reuses the previous layer's result must have no cache.
        with self.assertRaisesRegex(ValueError, "no index-key cache"):
            pool.get_index_key_cache(1)
        self.assertEqual(pool.get_kv_size_bytes(), total_bytes)

    def test_split_pool_bytes_per_token_is_what_it_allocates(self):
        # The KV budget divides free memory by bytes_per_token, so it must count
        # every buffer, the pooled indexer's bf16 raw buffer included.
        for index_kpool in (1, 4):
            for qk_rope_head_dim in (64, 0):
                with self.subTest(
                    index_kpool=index_kpool, qk_rope_head_dim=qk_rope_head_dim
                ):
                    kwargs = dict(
                        index_head_dim=128,
                        index_key_layers=[True, False, True],
                        index_kpool=index_kpool,
                    )
                    pool = TpuSplitMLATokenToKVPool(
                        size=64,
                        page_size=32,
                        dtype=FP8,
                        kv_lora_rank=512,
                        qk_rope_head_dim=qk_rope_head_dim,
                        layer_num=3,
                        device="cpu",
                        enable_memory_saver=False,
                        **kwargs,
                    )
                    placeholder_bytes = (
                        0
                        if qk_rope_head_dim > 0
                        else sum(buf.nbytes for buf in pool.rope_buffer)
                    )
                    self.assertEqual(
                        pool.get_kv_size_bytes(),
                        TpuSplitMLATokenToKVPool.bytes_per_token(
                            qk_rope_head_dim=qk_rope_head_dim, **kwargs
                        )
                        * pool.num_pages
                        * pool.page_size
                        + placeholder_bytes,
                    )


class TestQuantizeKvToFp8(CustomTestCase):
    def test_divides_by_scale_clamps_and_casts(self):
        t = torch.tensor([1.0, -2.0, 1000.0, -1000.0], dtype=torch.bfloat16)
        q = _quantize_kv_to_fp8(t, 2.0, FP8)
        self.assertEqual(q.dtype, FP8)
        fmax = torch.finfo(FP8).max
        expected = torch.tensor([0.5, -1.0, fmax, -fmax])
        torch.testing.assert_close(q.to(torch.float32), expected, rtol=0, atol=0)

    def test_scale_one_roundtrips_representable_values(self):
        t = torch.tensor([0.0, 0.5, -1.5, 3.0], dtype=torch.bfloat16)
        q = _quantize_kv_to_fp8(t, 1.0, FP8)
        torch.testing.assert_close(q.to(torch.bfloat16), t, rtol=0, atol=0)


def _forward_batch(draft_kv_lens=None):
    spec_info = (
        None
        if draft_kv_lens is None
        else SimpleNamespace(rpa_draft_kv_lens=draft_kv_lens)
    )
    return SimpleNamespace(spec_info=spec_info)


def _run_forward_mla(*, quant_dtype, k_scale_float, draft_kv_lens=None):
    """Drive ``_forward_mla`` on a stand-in backend with a mocked kernel op."""
    T, H, R, D = 3, 4, 512, 64
    op = MagicMock(return_value=torch.zeros(T, H, R))
    backend = SimpleNamespace(
        kv_cache_quant_dtype=quant_dtype,
        _op=op,
        forward_metadata=SimpleNamespace(
            kv_lens=torch.zeros(1, dtype=torch.int32),
            page_indices=torch.zeros(1, dtype=torch.int32),
            cu_q_lens=torch.zeros(2, dtype=torch.int32),
            cu_kv_lens=torch.zeros(2, dtype=torch.int32),
            distribution=torch.zeros(3, dtype=torch.int32),
            segments="mixed",
            decode_query_size=1,
        ),
        token_to_kv_pool=SimpleNamespace(get_fused_kv_buffer=lambda _: "kv"),
    )
    # _forward_mla builds the op's arguments through these methods.
    backend._mla_kernel_args = functools.partial(
        TpuPallasMlaAttnBackend._mla_kernel_args, backend
    )
    backend._kv_cache_buffers = functools.partial(
        TpuPallasMlaAttnBackend._kv_cache_buffers, backend
    )
    backend._kv_lens = functools.partial(TpuPallasMlaAttnBackend._kv_lens, backend)
    layer = SimpleNamespace(
        v_head_dim=R,
        qk_head_dim=R + D,
        tp_q_head_num=H,
        scaling=0.125,
        layer_id=0,
        k_scale_float=k_scale_float,
    )
    q = torch.randn(T, H, R, dtype=torch.bfloat16)
    q_rope = torch.randn(T, H, D, dtype=torch.bfloat16)
    k = torch.randn(T, 1, R, dtype=torch.bfloat16) * 4
    k_rope = torch.randn(T, 1, D, dtype=torch.bfloat16) * 4
    out = TpuPallasMlaAttnBackend._forward_mla(
        backend,
        q,
        k,
        layer,
        forward_batch=_forward_batch(draft_kv_lens),
        q_rope=q_rope,
        k_rope=k_rope,
    )
    return out, op.call_args.args, k, k_rope


class TestForwardMlaFp8Branch(CustomTestCase):
    def test_bf16_cache_passes_unquantized_latents_and_no_scales(self):
        out, args, k, k_rope = _run_forward_mla(quant_dtype=None, k_scale_float=None)
        self.assertEqual(tuple(out.shape), (3, 4 * 512))
        new_kv_c, new_k_pe, k_scale, v_scale = args[2], args[3], args[11], args[12]
        self.assertEqual(new_kv_c.dtype, torch.bfloat16)
        torch.testing.assert_close(new_kv_c, k.reshape(3, 512))
        torch.testing.assert_close(new_k_pe, k_rope.reshape(3, 64))
        self.assertIsNone(k_scale)
        self.assertIsNone(v_scale)

    def test_fp8_cache_quantizes_with_layer_scale_shared_by_k_and_v(self):
        _, args, k, k_rope = _run_forward_mla(quant_dtype=FP8, k_scale_float=0.5)
        new_kv_c, new_k_pe, k_scale, v_scale = args[2], args[3], args[11], args[12]
        self.assertEqual(new_kv_c.dtype, FP8)
        self.assertEqual(new_k_pe.dtype, FP8)
        self.assertEqual(k_scale, 0.5)
        self.assertEqual(v_scale, 0.5)  # MLA's V is the same latent tensor as K
        torch.testing.assert_close(
            new_kv_c, _quantize_kv_to_fp8(k.reshape(3, 512), 0.5, FP8), rtol=0, atol=0
        )
        torch.testing.assert_close(
            new_k_pe,
            _quantize_kv_to_fp8(k_rope.reshape(3, 64), 0.5, FP8),
            rtol=0,
            atol=0,
        )

    def test_fp8_cache_without_checkpoint_scale_uses_one(self):
        _, args, _, _ = _run_forward_mla(quant_dtype=FP8, k_scale_float=None)
        self.assertEqual(args[11], 1.0)
        self.assertEqual(args[12], 1.0)
        # Inputs are made dense and contiguous before the pallas bridge.
        self.assertTrue(args[0].is_contiguous() and args[1].is_contiguous())

    def test_fused_draft_step_attends_with_its_own_kv_lens(self):
        draft_kv_lens = torch.tensor([7], dtype=torch.int32)
        _, args, _, _ = _run_forward_mla(
            quant_dtype=None, k_scale_float=None, draft_kv_lens=draft_kv_lens
        )
        self.assertIs(args[5], draft_kv_lens)


class TestSparseForwardMlaCacheBuffers(CustomTestCase):
    def test_op_gets_two_cache_buffers_in_place_of_the_fused_one(self):
        """The sparse op takes the dense op's arguments, with the pool's NoPE
        and RoPE buffers in place of the fused buffer and the top-k rows last."""
        T, H, R, D = 3, 4, 512, 64
        op = MagicMock(return_value=torch.zeros(T, H, R))
        backend = SimpleNamespace(
            kv_cache_quant_dtype=FP8,
            _op=op,
            _prefill_op=None,
            _dcp=1,
            # A model with rope: the op gets both caches.
            _zero_rope=False,
            # _mla_kernel_args passes these through, so names stand in for them.
            forward_metadata=SimpleNamespace(
                kv_lens="kv_lens",
                page_indices="page_indices",
                cu_q_lens="cu_q_lens",
                cu_kv_lens="cu_kv_lens",
                distribution="distribution",
            ),
            token_to_kv_pool=SimpleNamespace(
                get_nope_cache=lambda layer_id: f"nope{layer_id}",
                get_rope_cache=lambda layer_id: f"rope{layer_id}",
            ),
        )
        backend._mla_kernel_args = functools.partial(
            TpuPallasMlaAttnBackend._mla_kernel_args, backend
        )
        backend._kv_cache_buffers = functools.partial(
            TpuPallasSparseMlaAttnBackend._kv_cache_buffers, backend
        )
        backend._kv_lens = functools.partial(
            TpuPallasSparseMlaAttnBackend._kv_lens, backend
        )
        backend._attention_split_rows = functools.partial(
            TpuPallasSparseMlaAttnBackend._attention_split_rows, backend
        )
        layer = SimpleNamespace(
            v_head_dim=R,
            qk_head_dim=R + D,
            tp_q_head_num=H,
            scaling=0.125,
            layer_id=7,
            k_scale_float=0.5,
        )
        TpuPallasSparseMlaAttnBackend._forward_mla(
            backend,
            torch.randn(T, H, R, dtype=torch.bfloat16),
            torch.randn(T, 1, R, dtype=torch.bfloat16),
            layer,
            forward_batch=_forward_batch(),
            q_rope=torch.randn(T, H, D, dtype=torch.bfloat16),
            k_rope=torch.randn(T, 1, D, dtype=torch.bfloat16),
            topk_indices="topk",
        )
        # After the four query and new-token tensors:
        self.assertEqual(
            op.call_args.args[4:],
            (
                "nope7",
                "rope7",
                "kv_lens",
                "page_indices",
                "cu_q_lens",
                "cu_kv_lens",
                "distribution",
                0.125,  # sm_scale
                0.5,  # k_scale
                0.5,  # v_scale
                "topk",
            ),
        )
        self.assertEqual(op.call_args.kwargs, {})


class TestSparseIndexerKvLens(CustomTestCase):
    """A fused draft step picks its top-k over its own KV length, not step 0's."""

    def _backend(self):
        backend = SimpleNamespace(
            _index_topk_op=MagicMock(),
            _topk=4,
            _kpool_width=8,
            _dcp=1,
            raw_ring_pages_cnt=0,
            forward_metadata=SimpleNamespace(
                kv_lens="kv_lens",
                page_indices="page_indices",
                cu_q_lens="cu_q_lens",
                distribution="distribution",
                decode_query_size=1,
                segments="all",
                raw_ring_slots=torch.tensor([1, 3]),
            ),
            token_to_kv_pool=SimpleNamespace(
                get_index_key_cache=lambda layer_id: f"index{layer_id}",
                get_kpool_raw_cache=lambda layer_id: f"raw{layer_id}",
            ),
        )
        backend._kv_lens = functools.partial(
            TpuPallasSparseMlaAttnBackend._kv_lens, backend
        )
        backend._raw_ring_args = functools.partial(
            TpuPallasSparseMlaAttnBackend._raw_ring_args, backend
        )
        # No split group here, so the indexer runs unsplit.
        backend._indexer_split_rows = functools.partial(
            TpuPallasSparseMlaAttnBackend._indexer_split_rows, backend
        )
        return backend

    def test_index_topk(self):
        backend = self._backend()
        t = torch.zeros(1)
        for draft_kv_lens, expected in ((None, "kv_lens"), ("draft", "draft")):
            with self.subTest(draft_kv_lens=draft_kv_lens):
                TpuPallasSparseMlaAttnBackend.index_topk(
                    backend,
                    forward_batch=_forward_batch(draft_kv_lens),
                    layer_id=2,
                    query=t,
                    key=t,
                    head_weights=t,
                    weight_scale=1.0,
                )
                args = backend._index_topk_op.call_args.args
                self.assertEqual(args[3:5], ("index2", expected))

    def test_index_topk_kpool(self):
        backend = self._backend()
        t = torch.zeros(1)
        TpuPallasSparseMlaAttnBackend.index_topk_kpool(
            backend,
            forward_batch=_forward_batch("draft"),
            layer_id=2,
            query=t,
            key=t,
            gate=t,
            head_weights=t,
            ape=t,
            weight_scale=1.0,
            kpool=4,
        )
        args = backend._index_topk_op.call_args.args
        self.assertEqual(args[5:8], ("raw2", "index2", "draft"))
        # Without a raw ring the op ignores the base; kv_lens stands in.
        self.assertEqual((args[11], args[-1]), ("kv_lens", 0))

    def test_index_topk_kpool_passes_the_raw_ring(self):
        backend = self._backend()
        backend.raw_ring_pages_cnt = 66
        t = torch.zeros(1)
        TpuPallasSparseMlaAttnBackend.index_topk_kpool(
            backend,
            forward_batch=_forward_batch(),
            layer_id=2,
            query=t,
            key=t,
            gate=t,
            head_weights=t,
            ape=t,
            weight_scale=1.0,
            kpool=4,
        )
        args = backend._index_topk_op.call_args.args
        # Each row's ring starts at its request slot times the ring pages.
        self.assertEqual(args[-1], 66)
        self.assertEqual(args[11].dtype, torch.int32)
        self.assertEqual(args[11].tolist(), [66, 198])

    def test_kpool_query_bound_tracks_the_compiled_metadata_mode(self):
        # Decode and uniform verify/draft extend take their static per-request
        # width; ragged extend (width 1 outside DECODE) must keep the token
        # bucket, or pools closed by long requests would be dropped.
        for segments, width, tokens, bound in (
            ("decode", 1, 32, 1),
            ("all", 6, 192, 6),
            ("all", 6, 4, 4),
            ("mixed", 1, 8192, 8192),
            ("all", 1, 64, 64),
        ):
            with self.subTest(segments=segments, width=width):
                backend = self._backend()
                backend.forward_metadata.segments = segments
                backend.forward_metadata.decode_query_size = width
                t = torch.zeros(tokens, 1, 128)
                TpuPallasSparseMlaAttnBackend.index_topk_kpool(
                    backend,
                    forward_batch=_forward_batch(),
                    layer_id=2,
                    query=t,
                    key=t,
                    gate=t,
                    head_weights=t,
                    ape=t,
                    weight_scale=1.0,
                    kpool=4,
                )
                # (decode_query_size, query bound) sit before the trailing
                # raw_ring_pages_cnt argument.
                self.assertEqual(
                    backend._index_topk_op.call_args.args[-3:-1], (width, bound)
                )


class TestPackedIndexCache(CustomTestCase):
    def test_packed_pool_shape_and_bytes_per_token(self):
        from sglang_tpu.envs import envs as tpu_envs

        kwargs = dict(
            index_head_dim=128,
            index_key_layers=[True, False, True],
            index_kpool=1,
        )
        with tpu_envs.SGLANG_TPU_DSA_PACKED_INDEX_CACHE.override(True):
            pool = TpuSplitMLATokenToKVPool(
                size=256,
                page_size=128,
                dtype=FP8,
                kv_lora_rank=512,
                qk_rope_head_dim=64,
                layer_num=3,
                device="cpu",
                enable_memory_saver=False,
                **kwargs,
            )
            self.assertEqual(pool.index_key_layout, "packed")
            self.assertEqual(
                tuple(pool.get_index_key_cache(0).shape), (pool.num_pages, 33, 4, 128)
            )
            bpt = TpuSplitMLATokenToKVPool.bytes_per_token(page_size=128, **kwargs)
            self.assertEqual(
                pool.get_kv_size_bytes(), bpt * pool.num_pages * pool.page_size
            )
            self.assertEqual(bpt, 3 * 640 + 2 * 132)

    def test_index_key_writer_follows_pool_layout(self):
        from sglang_tpu.attention_pallas_mla_sparse import _index_key_writer
        from sglang_tpu.envs import envs as tpu_envs

        keys = torch.zeros(4, 128)
        packed = SimpleNamespace(index_key_layout="packed")
        record = SimpleNamespace(index_key_layout="record")
        self.assertEqual(_index_key_writer(packed, keys, "xla"), "packed")
        self.assertEqual(_index_key_writer(record, keys, "xla"), "xla")
        with tpu_envs.SGLANG_TPU_DSA_PALLAS_KEY_STORE.override(True):
            self.assertEqual(_index_key_writer(record, keys, None), "pallas")
            self.assertEqual(
                _index_key_writer(record, torch.zeros(32, 128), None), "xla"
            )

    def test_validate_dsa_packed_index_cache_rejects_incompatible_setups(self):
        from sglang.srt.arg_groups.arg_utils import record_fields
        from sglang.srt.server_args import ServerArgs
        from sglang_tpu.envs import envs as tpu_envs
        from sglang_tpu.tpu_platform import _validate_dsa_packed_index_cache

        server_arg_names = {f.name for f in record_fields(ServerArgs)}

        def run(
            hf_config,
            *,
            dcp_size=1,
            k3_mega=False,
            sharded=True,
            disaggregation_mode="null",
            enable_hierarchical_cache=False,
        ):
            fields = dict(
                attention_backend="pallas_tpu_mla_sparse",
                page_size=128,
                speculative_algorithm=None,
                dcp_size=dcp_size,
                disaggregation_mode=disaggregation_mode,
                enable_hierarchical_cache=enable_hierarchical_cache,
            )
            for name in fields:
                self.assertIn(name, server_arg_names)
            cfg = SimpleNamespace(**fields)
            with (
                patch(
                    "sglang.srt.arg_groups.overrides.resolving_view", return_value=cfg
                ),
                patch(
                    "sglang.srt.configs.model_config.is_deepseek_dsa", return_value=True
                ),
                tpu_envs.SGLANG_TPU_DSA_PACKED_INDEX_CACHE.override(True),
                tpu_envs.SGLANG_TPU_ENABLE_K3_DECODE_MEGAKERNEL.override(k3_mega),
                tpu_envs.SGLANG_TPU_DCP_SHARDED_INDEX.override(sharded),
            ):
                _validate_dsa_packed_index_cache(cfg, hf_config)

        ok_cfg = SimpleNamespace(index_head_dim=128, index_kpool=1, index_n_heads=32)
        run(ok_cfg)
        run(ok_cfg, dcp_size=4, sharded=False)
        for label, kwargs in (
            (
                "index_n_heads!=32",
                dict(
                    hf_config=SimpleNamespace(
                        index_head_dim=128, index_kpool=1, index_n_heads=64
                    )
                ),
            ),
            ("k3_megakernel", dict(hf_config=ok_cfg, k3_mega=True)),
            ("dcp_sharded_index", dict(hf_config=ok_cfg, dcp_size=4, sharded=True)),
            (
                "disaggregation_prefill",
                dict(hf_config=ok_cfg, disaggregation_mode="prefill"),
            ),
            (
                "disaggregation_decode",
                dict(hf_config=ok_cfg, disaggregation_mode="decode"),
            ),
            ("hicache", dict(hf_config=ok_cfg, enable_hierarchical_cache=True)),
        ):
            with self.subTest(case=label):
                with self.assertRaisesRegex(
                    ValueError, "SGLANG_TPU_DSA_PACKED_INDEX_CACHE"
                ):
                    run(**kwargs)

    def test_apply_server_args_defaults_validates_packed_after_page_size_default(self):
        from sglang.srt.model_executor.cuda_graph_config import (
            default_cuda_graph_config,
        )
        from sglang_tpu.envs import envs as tpu_envs
        from sglang_tpu.tpu_platform import TpuSRTPlatform

        args = SimpleNamespace(
            dtype=None,
            attention_backend="pallas_tpu_mla_sparse",
            sampling_backend=None,
            disable_cuda_graph=False,
            cuda_graph_config=default_cuda_graph_config(),
            enable_torch_compile=False,
            disable_overlap_schedule=False,
            mem_fraction_static=None,
            tp_size=1,
            pp_size=1,
            dp_size=1,
            attn_dp_size=1,
            enable_dp_attention=False,
            enable_dp_lm_head=False,
            enable_dynamic_chunking=False,
            page_size=None,
            kv_cache_dtype="auto",
            use_ray=False,
            hicache_io_backend=None,
            max_total_tokens=None,
            speculative_algorithm=None,
            speculative_eagle_topk=None,
            speculative_use_rejection_sampling=False,
            disaggregation_mode="null",
            disaggregation_transfer_backend="mooncake",
            optimistic_prefill_attempts=0,
            max_queued_requests=None,
            enable_priority_scheduling=False,
            disaggregation_enable_kv_checksum=False,
            dcp_size=1,
            attn_cp_size=1,
            enable_prefill_cp=False,
            enable_hierarchical_cache=False,
            enable_page_major_kv_layout=False,
            enable_unified_memory=False,
            tpu_compile_tracer="dynamo",
            json_model_override_args=None,
            model_path="model",
            trust_remote_code=False,
            revision=None,
        )
        bad_hf = SimpleNamespace(
            architectures=["GlmMoeDsaForCausalLM"],
            index_topk=2048,
            index_head_dim=128,
            index_kpool=1,
            index_n_heads=64,
        )
        # With page_size=None resolved to 128 by _apply_page_size_default,
        # packed-index validation must still run and reject index_n_heads=64.
        with (
            patch("sglang_tpu.patches._prepare_tpu_env"),
            patch("sglang.srt.hf_transformers.config.get_config", return_value=bad_hf),
            patch("sglang_tpu.tpu_platform._DEFAULT_PAGE_SIZE", 128),
            tpu_envs.SGLANG_TPU_DSA_PACKED_INDEX_CACHE.override(True),
        ):
            with self.assertRaisesRegex(
                ValueError, "SGLANG_TPU_DSA_PACKED_INDEX_CACHE"
            ):
                TpuSRTPlatform().apply_server_args_defaults(args)

    def test_packed_pool_rejected_by_runtime_dcp_raiden_and_hicache_guards(self):
        from sglang_tpu.disaggregation.raiden.common import get_raiden_kv_caches
        from sglang_tpu.envs import envs as tpu_envs
        from sglang_tpu.tpu_dma_hicache import page_major_tensors

        with tpu_envs.SGLANG_TPU_DSA_PACKED_INDEX_CACHE.override(True):
            pool = TpuSplitMLATokenToKVPool(
                size=256,
                page_size=128,
                dtype=FP8,
                kv_lora_rank=512,
                qk_rope_head_dim=64,
                layer_num=2,
                device="cpu",
                enable_memory_saver=False,
                index_head_dim=128,
                index_key_layers=[True, False],
                index_kpool=1,
            )
        self.assertEqual(pool.index_key_layout, "packed")
        with self.assertRaisesRegex(RuntimeError, "SGLANG_TPU_DSA_PACKED_INDEX_CACHE"):
            get_raiden_kv_caches(pool)
        with self.assertRaisesRegex(RuntimeError, "SGLANG_TPU_DSA_PACKED_INDEX_CACHE"):
            page_major_tensors(pool)
        backend = TpuPallasSparseMlaAttnBackend.__new__(TpuPallasSparseMlaAttnBackend)
        backend.token_to_kv_pool = pool
        with self.assertRaisesRegex(RuntimeError, "SGLANG_TPU_DSA_PACKED_INDEX_CACHE"):
            backend._init_dcp_sharded_index()

    @unittest.skipUnless(_HAS_JAX, "requires JAX")
    def test_packed_topk_sparsecore_guard_skip_tail_padding_and_branch_max_len(self):
        import jax.numpy as jnp

        finder = None
        if importlib.util.find_spec("torch_tpu") is None:

            class _StubTorchTpuFinder:
                def find_spec(self, fullname, path=None, target=None):
                    if fullname == "torch_tpu" or fullname.startswith("torch_tpu."):
                        return importlib.machinery.ModuleSpec(
                            fullname, self, is_package=True
                        )
                    return None

                def create_module(self, spec):
                    mod = types.ModuleType(spec.name)
                    mod.__path__ = []
                    mod.pallas = MagicMock()
                    return mod

                def exec_module(self, module):
                    pass

            finder = _StubTorchTpuFinder()
            sys.meta_path.insert(0, finder)
        try:
            from sglang_tpu.attention.pallas.dsa_index_topk import _packed_topk
        finally:
            if finder is not None:
                sys.meta_path.remove(finder)
                for name in [
                    k
                    for k in list(sys.modules)
                    if k == "torch_tpu" or k.startswith("torch_tpu.")
                ]:
                    sys.modules.pop(name, None)

        # 2 live single-token decode requests (kv_lens 300, 500) plus 2 padded
        # slots whose kv_lens carry a large sentinel (99999) that must not bleed
        # into sparsecore_topk's branch_max_len.
        query = jnp.zeros((2, 32, 128), dtype=jnp.bfloat16)
        head_weights = jnp.ones((2, 32), dtype=jnp.float32)
        cache = jnp.zeros((64, 33, 4, 128), dtype=jnp.uint8)
        kv_lens = jnp.array([300, 500, 99999, 99999], dtype=jnp.int32)
        page_indices = jnp.arange(4 * 32, dtype=jnp.int32) + 1
        cu_q_lens = jnp.array([0, 1, 2, 2, 2], dtype=jnp.int32)
        distribution = jnp.array([2, 2, 2], dtype=jnp.int32)
        metadata = (kv_lens, page_indices, cu_q_lens, distribution)
        fake_scores = jnp.zeros((2, 4096), dtype=jnp.float32)
        fake_out = jnp.zeros((2, 2048), dtype=jnp.int32)

        with (
            patch(
                "jax.experimental.pallas.tpu.get_tpu_info",
                return_value=SimpleNamespace(sparse_core=object()),
            ),
            patch(
                "sglang_tpu.kernels.index_selection.fp8.mqa_logits.dense.fp8_paged_mqa_logits",
                return_value=fake_scores,
            ) as mock_mqa,
            patch(
                "sglang_tpu.dsv4.sparsecore_topk.sparsecore_topk",
                return_value=fake_out,
            ) as mock_sc,
            patch(
                "sglang_tpu.kernels.index_selection.selection.select_topk_indices"
            ) as mock_select,
        ):
            out = _packed_topk(
                query,
                head_weights,
                cache,
                metadata,
                row_start=None,
                row_count=0,
                topk=2048,
                weight_scale=1.0,
                single_token_decode=True,
            )
            self.assertEqual(out.shape, (2, 2048))
            mock_mqa.assert_called_once()
            self.assertTrue(mock_mqa.call_args.kwargs["skip_tail_padding"])
            self.assertEqual(mock_mqa.call_args.kwargs["query_size"], 1)
            mock_sc.assert_called_once()
            self.assertEqual(int(mock_sc.call_args.kwargs["branch_max_len"]), 500)
            mock_select.assert_not_called()

        # Without SparseCore (e.g. TPU v6e), fall back to select_topk_indices.
        with (
            patch(
                "jax.experimental.pallas.tpu.get_tpu_info",
                return_value=SimpleNamespace(sparse_core=None),
            ),
            patch(
                "sglang_tpu.kernels.index_selection.fp8.mqa_logits.dense.fp8_paged_mqa_logits"
            ) as mock_mqa,
            patch("sglang_tpu.dsv4.sparsecore_topk.sparsecore_topk") as mock_sc,
            patch(
                "sglang_tpu.kernels.index_selection.selection.select_topk_indices",
                return_value=fake_out,
            ) as mock_select,
        ):
            out = _packed_topk(
                query,
                head_weights,
                cache,
                metadata,
                row_start=None,
                row_count=0,
                topk=2048,
                weight_scale=1.0,
                single_token_decode=True,
            )
            self.assertEqual(out.shape, (2, 2048))
            mock_mqa.assert_not_called()
            mock_sc.assert_not_called()
            mock_select.assert_called_once()

        # Short-table early exit (width <= topk) must clamp lengths to width.
        short_pages = jnp.ones((4 * 2,), dtype=jnp.int32)
        short_kv_lens = jnp.array([300, 100, 0, 0], dtype=jnp.int32)
        out = _packed_topk(
            query,
            head_weights,
            cache,
            (short_kv_lens, short_pages, cu_q_lens, distribution),
            row_start=None,
            row_count=0,
            topk=512,
            weight_scale=1.0,
            single_token_decode=True,
        )
        self.assertEqual(out.shape, (2, 512))
        self.assertEqual(int(out[0, 255]), 255)
        self.assertEqual(int(out[0, 256]), -1)
        self.assertEqual(int(out[1, 99]), 99)
        self.assertEqual(int(out[1, 100]), -1)


if __name__ == "__main__":
    unittest.main()
