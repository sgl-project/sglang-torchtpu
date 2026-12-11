# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""CPU-runnable unit tests for DeepSeek-V4 TPU memory pools and attention metadata.

``DSV4TPUTokenToKVPool`` and ``DSV4TPUAttnBackend._compute_metadata`` operate on
plain PyTorch tensors and CPU metadata arrays, so these tests run on CPU
(``device="cpu"``) without requiring TPU hardware. They guard:

1. **4D ``torch.uint8`` buffer shapes and ``_base is None`` donation invariant**:
   every SWA, CSA (NoPE + RoPE), HCA, Indexer K, and Compressor State buffer
   must be a genuine ``torch.uint8`` base tensor so ``torch_tpu`` can donate it
   in-place across Pallas kernel calls without defensive copies.
2. **6-slot ``state_block_table`` construction (`[bs, 6]` `int32`)**:
   ``(ring_base, b_prev, old_shift, b_tail_start, new_shift, scratch_base)``
   across decode, short extend (`<= window_blocks`), long initial prefill, and
   long continuation extend (`> window_blocks`), plus slot reset hooks.
3. **Bucket-padded ``DSV4TPUForwardMetadata`` construction**:
   when ``compiled_forward_shim`` pads ``seq_lens`` to bucket ``bs`` while
   keeping ``seq_lens_cpu`` at ``_tpu_real_b < bs``, ``_compute_metadata`` must
   still produce ``(bs,)``-shaped ``kv_lens`` and ``c128_kv_lens`` and
   ``(bs + 1,)``-shaped ``cu_seqlens_q`` so ``torch.compile(dynamic=False)``
   never sees shape drift across active request counts.
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.dsv4.dsv4_attention_backend import (
    DSV4TPUAttnBackend,
)
from sglang_tpu.dsv4.dsv4_memory_pool import (
    DSV4TPUTokenToKVPool,
    TPUCompressStatePool,
)


def _make_dsv4_tpu_pool(
    testcase: unittest.TestCase, num_req_slots: int = 5
) -> DSV4TPUTokenToKVPool:
    from sglang.srt.runtime_context import get_context

    override = get_context().override_server_args(page_size=256)
    override.install()
    testcase.addCleanup(override.restore)

    compression_ratios = [0, 0, 128, 4, 128, 4]
    pool = DSV4TPUTokenToKVPool(
        max_num_reqs=num_req_slots - 1,
        num_req_slots=num_req_slots,
        swa_size=512,
        c4_size=256,
        c128_size=8,
        c4_state_pool_size=32,
        c128_state_pool_size=256,
        page_size=256,
        swa_page_size=256,
        sliding_window=512,
        dtype=torch.bfloat16,
        c4_state_dtype=torch.float32,
        c128_state_dtype=torch.float32,
        qk_nope_head_dim=448,
        qk_rope_head_dim=64,
        indexer_head_dim=128,
        layer_num=len(compression_ratios),
        device="cpu",
        enable_memory_saver=False,
        compression_ratios=compression_ratios,
        start_layer=0,
        end_layer=len(compression_ratios),
        full_size=1024,
    )
    # Set up a non-identity full -> SWA page mapping:
    # Full page 0 -> SWA page 0, full page 1 -> SWA page 2, full page 2 -> SWA page 1
    mapping = torch.zeros(1024 + 256, dtype=torch.int64, device="cpu")
    mapping[256:512] = torch.arange(512, 768, dtype=torch.int64)
    mapping[512:768] = torch.arange(256, 512, dtype=torch.int64)
    pool.full_to_swa_index_mapping = mapping
    return pool


class TestDSV4TPUMemoryPool(CustomTestCase):
    def test_buffer_shapes_and_base_ownership(self):
        pool = _make_dsv4_tpu_pool(self, num_req_slots=5)

        # SWA: (512 + 256 + 1) // 256 = 3 pages, 512 rows/page, (4, 128) uint8
        for layer_id in range(6):
            swa_buf = pool.get_swa_buffer(layer_id)
            self.assertEqual(swa_buf.dtype, torch.uint8)
            self.assertEqual(tuple(swa_buf.shape), (3, 512, 4, 128))
            self.assertIsNone(swa_buf._base)

        # CSA (layers 3, 5): c4_page_size = 64, (256 + 64 + 1) // 64 = 5 pages
        for layer_id in (3, 5):
            nope_buf, rope_buf = pool.get_csa_kv_buffers(layer_id)
            self.assertEqual(nope_buf.dtype, torch.uint8)
            self.assertEqual(rope_buf.dtype, torch.uint8)
            self.assertEqual(tuple(nope_buf.shape), (5, 64, 4, 128))
            self.assertEqual(tuple(rope_buf.shape), (5, 16, 4, 128))
            self.assertIsNone(nope_buf._base)
            self.assertIsNone(rope_buf._base)

            idx_buf = pool.get_indexer_k_buffer(layer_id)
            self.assertEqual(idx_buf.dtype, torch.uint8)
            self.assertEqual(tuple(idx_buf.shape), (5, 16, 4, 256))
            self.assertIsNone(idx_buf._base)

            c4_state = pool.get_state_buffer(layer_id, from_indexer=False)
            c4_idx_state = pool.get_state_buffer(layer_id, from_indexer=True)
            # Uniform across C4, C4-Indexer, and C128:
            # 1 dummy page + 5 * 32 slot pages + 2048 scratch pages = 2209 pages
            self.assertEqual(tuple(c4_state.shape), (2209, 64, 4, 128))
            self.assertEqual(tuple(c4_idx_state.shape), (2209, 8, 4, 256))
            self.assertIsNone(c4_state._base)
            self.assertIsNone(c4_idx_state._base)

        # HCA (layers 2, 4): c128_page_size = 2, (8 + 2 + 1) // 2 = 5 pages
        for layer_id in (2, 4):
            hca_buf = pool.get_hca_buffer(layer_id)
            self.assertEqual(hca_buf.dtype, torch.uint8)
            self.assertEqual(tuple(hca_buf.shape), (5, 4, 4, 128))
            self.assertIsNone(hca_buf._base)

            c128_state = pool.get_state_buffer(layer_id, from_indexer=False)
            self.assertEqual(tuple(c128_state.shape), (2209, 64, 4, 128))
            self.assertIsNone(c128_state._base)

    def test_state_block_table_decode_and_extend_transitions(self):
        pool = _make_dsv4_tpu_pool(self, num_req_slots=5)
        c4_proto = pool._state_pool_proto[4]
        c128_proto = pool._state_pool_proto[128]
        self.assertIsInstance(c4_proto, TPUCompressStatePool)
        self.assertIsInstance(c128_proto, TPUCompressStatePool)
        self.assertEqual(c4_proto.ring_pages_per_req, 8)
        self.assertEqual(c128_proto.ring_pages_per_req, 32)
        slot_stride = c4_proto.slot_stride_pages
        self.assertEqual(slot_stride, 32)
        self.assertEqual(c128_proto.slot_stride_pages, 32)
        scratch_start = c4_proto.scratch_start_page  # 1 + 5 * 32 = 161
        self.assertEqual(scratch_start, 161)

        # 1. Short initial prefill (12 tokens -> b_prev = -1, b_end = 2, 3 blocks <= 4):
        # Fits inside persistent ring without scratch pages.
        table_short = pool.build_state_block_table(
            ratio=4,
            req_pool_indices_cpu=[1],
            seq_lens_cpu=[12],
            extend_seq_lens_cpu=[12],
            is_decode=False,
            bs=2,
            non_empty_bs=1,
            device="cpu",
        )
        self.assertEqual(tuple(table_short.shape), (2, 6))
        self.assertEqual(
            table_short[0].tolist(),
            [1 + 1 * slot_stride, 0, 0, 0, 0, 0],
        )
        self.assertEqual(table_short[1].tolist(), [0, 0, 0, 0, 0, 0])

        # 2. Long initial prefill on req 2 (64 tokens -> b_prev = -1, b_end = 15,
        # window_blocks = 4 -> b_tail_start = 12, num_scratch = 12):
        table_long = pool.build_state_block_table(
            ratio=4,
            req_pool_indices_cpu=[2],
            seq_lens_cpu=[64],
            extend_seq_lens_cpu=[64],
            is_decode=False,
            bs=1,
            non_empty_bs=1,
            device="cpu",
        )
        self.assertEqual(
            table_long[0].tolist(),
            [1 + 2 * slot_stride, -1, 0, 12, 0, scratch_start],
        )

        # 3. Long continuation chunk on req 2 (start_pos = 64, q_len = 32 -> seq_len = 96,
        # b_prev = 15, b_end = 23, b_end - b_prev = 8 > 4 -> b_tail_start = 20,
        # new_shift = (0 + 4 - 8) % 8 = 4 — still modulo 8 for C4!):
        table_cont = pool.build_state_block_table(
            ratio=4,
            req_pool_indices_cpu=[2],
            seq_lens_cpu=[96],
            extend_seq_lens_cpu=[32],
            is_decode=False,
            bs=1,
            non_empty_bs=1,
            device="cpu",
        )
        self.assertEqual(
            table_cont[0].tolist(),
            [1 + 2 * slot_stride, 15, 0, 20, 4, scratch_start],
        )
        self.assertEqual(int(pool._req_state_shifts[4][2].item()), 4)

        # 4. Subsequent decode on req 2 uses updated shift = 4:
        table_decode = pool.build_state_block_table(
            ratio=4,
            req_pool_indices_cpu=[2],
            seq_lens_cpu=[97],
            extend_seq_lens_cpu=None,
            is_decode=True,
            bs=2,
            non_empty_bs=1,
            device="cpu",
        )
        self.assertEqual(
            table_decode[0].tolist(),
            [1 + 2 * slot_stride, 0, 4, 0, 4, 0],
        )

        # 5. Clearing req 2 resets its ring shift to 0:
        pool.clear_c4_req_states([2])
        self.assertEqual(int(pool._req_state_shifts[4][2].item()), 0)
        self.assertEqual(int(pool._req_state_shifts[128][2].item()), 0)

    def test_pd_disagg_buf_infos_transfer_indices_and_pjrt_pointer_stability(self):
        from sglang.srt.disaggregation.base.conn import KVArgs, StateType
        from sglang.srt.disaggregation.utils import (
            get_kv_transfer_buf_infos,
            setup_state_kv_args,
        )
        from sglang.srt.mem_cache.static_kv_storage import StaticKVStorage

        pool = _make_dsv4_tpu_pool(self, num_req_slots=5)
        # PD peers register a static pool through the storage the scheduler
        # builds over its allocator (`kv_storage_of`).
        allocator = SimpleNamespace(storage=None, state=None, get_kvcache=lambda: pool)
        storage = StaticKVStorage(None, allocator, num_hidden_layers=6)

        kv_ptrs, kv_lens, kv_items = get_kv_transfer_buf_infos(storage)
        # 2 C4 NoPE + 2 C4 RoPE + 2 C4 Indexer + 2 C128 HCA = 8 full-page tensors
        self.assertEqual(len(kv_ptrs), 8)
        self.assertEqual(
            kv_items,
            [64 * 4 * 128] * 2
            + [16 * 4 * 128] * 2
            + [16 * 4 * 256] * 2
            + [4 * 4 * 128] * 2,
        )

        kv_args = KVArgs()
        setup_state_kv_args(kv_args, storage, total_kv_layers=6)
        self.assertEqual(
            kv_args.state_types,
            [StateType.SWA, StateType.DSV4_REQUEST_STATE],
        )
        # 6 SWA layers on StateType.SWA + (4 attn state + 2 indexer state) on DSV4_REQUEST_STATE
        self.assertEqual(len(kv_args.state_data_ptrs[0]), 6)
        self.assertEqual(len(kv_args.state_data_ptrs[1]), 6)
        total_pd_bytes = (
            sum(kv_lens)
            + sum(kv_args.state_data_lens[0])
            + sum(kv_args.state_data_lens[1])
        )
        self.assertEqual(total_pd_bytes, pool.get_kv_size_bytes()[0])

        # Transfer indices + (shift_c4, shift_c128) round-trip from prefill slot 3 -> decode slot 1
        src_rows = pool.request_state_transfer_indices(3, seq_len=517)
        dst_rows = pool.request_state_transfer_indices(1, seq_len=517)
        self.assertEqual(src_rows.tolist(), list(range(1 + 3 * 32, 1 + 4 * 32)))
        self.assertEqual(dst_rows.tolist(), list(range(1 + 1 * 32, 1 + 2 * 32)))

        pool._req_state_shifts[4][3] = 5
        pool._req_state_shifts[128][3] = 19
        meta_blob = pool.pack_req_state_meta(src_rows)

        # Simulate decode.py pre-transfer clear_request_scoped_state followed by metadata unpack:
        # Must NOT touch underlying HBM state_buffer contents or reallocate pointers.
        sentinel_buf = pool.get_state_buffer(2, from_indexer=False)
        ptr_before = sentinel_buf.data_ptr()
        sentinel_buf[dst_rows[0], 0, 0, 0] = 0xAB
        pool._req_state_shifts[4][1] = 7
        pool._req_state_shifts[128][1] = 29

        pool.clear_request_scoped_state(1)
        self.assertEqual(sentinel_buf.data_ptr(), ptr_before)
        self.assertEqual(int(sentinel_buf[dst_rows[0], 0, 0, 0].item()), 0xAB)
        self.assertEqual(int(pool._req_state_shifts[4][1].item()), 0)
        self.assertEqual(int(pool._req_state_shifts[128][1].item()), 0)

        pool.unpack_req_state_meta(dst_rows, meta_blob)
        self.assertEqual(int(pool._req_state_shifts[4][1].item()), 5)
        self.assertEqual(int(pool._req_state_shifts[128][1].item()), 19)

    def test_deepseek_v4_pro_61_layers_with_trailing_mtp_compress_ratios(self):
        """Verify DeepSeek-V4-Pro's 61-layer config (`[128, 128, 4, ..., 4, 0, 0, 0]`).

        In DeepSeek-V4-Pro:
        - `num_hidden_layers = 61`, while `compress_ratios` has 64 entries
          (`[128] + [128, 4] * 30 + [0, 0, 0]`, where the 3 trailing `0`s are
          for MTP / DSpark draft layers 61..63).
        - Layers 0 and 1 are both HCA (`ratio=128`), and there are zero pure-SWA
          (`ratio=0`) layers in the 61 target layers (`31` HCA + `30` CSA).
        - `sliding_window = 128`.
        """
        from sglang.srt.runtime_context import get_context

        override = get_context().override_server_args(page_size=256)
        override.install()
        self.addCleanup(override.restore)

        pro_compress_ratios = [128] + [128, 4] * 30 + [0, 0, 0]
        self.assertEqual(len(pro_compress_ratios), 64)

        pool = DSV4TPUTokenToKVPool(
            max_num_reqs=2,
            num_req_slots=3,
            swa_size=256,
            c4_size=256,
            c128_size=8,
            c4_state_pool_size=32,
            c128_state_pool_size=256,
            page_size=256,
            swa_page_size=256,
            sliding_window=128,
            dtype=torch.bfloat16,
            c4_state_dtype=torch.float32,
            c128_state_dtype=torch.float32,
            qk_nope_head_dim=448,
            qk_rope_head_dim=64,
            indexer_head_dim=128,
            layer_num=61,
            device="cpu",
            enable_memory_saver=False,
            compression_ratios=pro_compress_ratios,
            full_size=1024,
        )

        # Must allocate exactly 61 SWA layers (excluding the 3 trailing MTP 0s),
        # 30 CSA layers, and 31 HCA layers.
        self.assertEqual(len(pool.swa_kv_pool.k_buffer), 61)
        self.assertEqual(len(pool.c4_kv_pool.nope_buffer), 30)
        self.assertEqual(len(pool.c4_kv_pool.rope_buffer), 30)
        self.assertEqual(len(pool.c4_indexer_kv_pool.index_k_with_scale_buffer), 30)
        self.assertEqual(len(pool.c128_kv_pool.k_buffer), 31)

        # Layer 0 and Layer 1 are both HCA (128), Layer 2 is the first CSA (4),
        # and Layer 60 is the last CSA (4).
        self.assertEqual(pool.layer_mapping[0].compress_ratio, 128)
        self.assertEqual(pool.layer_mapping[0].compress_layer_id, 0)
        self.assertEqual(pool.layer_mapping[1].compress_ratio, 128)
        self.assertEqual(pool.layer_mapping[1].compress_layer_id, 1)
        self.assertEqual(pool.layer_mapping[2].compress_ratio, 4)
        self.assertEqual(pool.layer_mapping[2].compress_layer_id, 0)
        self.assertEqual(pool.layer_mapping[59].compress_ratio, 128)
        self.assertEqual(pool.layer_mapping[59].compress_layer_id, 30)
        self.assertEqual(pool.layer_mapping[60].compress_ratio, 4)
        self.assertEqual(pool.layer_mapping[60].compress_layer_id, 29)
        for mtp_idx in (61, 62, 63):
            self.assertIsNone(pool.layer_mapping[mtp_idx])


class TestDSV4TPUAttentionMetadata(CustomTestCase):
    def _make_backend_stub(self, pool: DSV4TPUTokenToKVPool) -> DSV4TPUAttnBackend:
        backend = object.__new__(DSV4TPUAttnBackend)
        backend.device = torch.device("cpu")
        backend.page_size = 256
        backend.max_context_len = 1024
        backend.token_to_kv_pool = pool
        req_to_token = torch.zeros((5, 1024), dtype=torch.int32, device="cpu")
        # Req 1: full page 1 (256..512) then full page 2 (512..768)
        req_to_token[1, :256] = 256
        req_to_token[1, 256:512] = 512
        # Req 2: full page 2 (512..768) then full page 1 (256..512)
        req_to_token[2, :256] = 512
        req_to_token[2, 256:512] = 256
        backend.req_to_token = req_to_token
        return backend

    def test_extend_metadata_and_swa_table_translation(self):
        pool = _make_dsv4_tpu_pool(self, num_req_slots=5)
        backend = self._make_backend_stub(pool)

        fb = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            batch_size=2,
            seq_lens=torch.tensor([300, 512], dtype=torch.int32),
            seq_lens_cpu=torch.tensor([300, 512], dtype=torch.int32),
            extend_seq_lens=torch.tensor([300, 256], dtype=torch.int32),
            extend_seq_lens_cpu=[300, 256],
            req_pool_indices=torch.tensor([1, 2], dtype=torch.int32),
            req_pool_indices_cpu=torch.tensor([1, 2], dtype=torch.int32),
            positions=torch.arange(556, dtype=torch.int64),
        )
        meta = backend._compute_metadata(fb)
        self.assertEqual(meta.distribution.tolist(), [0, 0, 2])
        self.assertEqual(meta.cu_seqlens_q.tolist(), [0, 300, 556])
        self.assertEqual(meta.kv_lens.tolist(), [300, 512])
        # c128_kv_lens = kv_lens // 128 -> [300 // 128, 512 // 128] = [2, 4]
        self.assertEqual(meta.c128_kv_lens.tolist(), [2, 4])
        # C4/C128 block tables (max_pages_per_req = 4):
        # Req 1 pages: [1, 2, 0, 0]; Req 2 pages: [2, 1, 0, 0]
        self.assertEqual(
            meta.c4_block_tables_flat.view(2, 4).tolist(),
            [[1, 2, 0, 0], [2, 1, 0, 0]],
        )
        self.assertEqual(
            meta.c128_block_tables_flat.view(2, 4).tolist(),
            [[1, 2, 0, 0], [2, 1, 0, 0]],
        )
        # SWA block table translated via full_to_swa_index_mapping (1 -> 2, 2 -> 1):
        self.assertEqual(
            meta.swa_block_tables_flat.view(2, 4).tolist(),
            [[2, 1, 0, 0], [1, 2, 0, 0]],
        )

    def test_bucket_padded_decode_metadata_preserves_static_shapes(self):
        """Regression test for compiled_forward_shim bucket padding (`_tpu_real_b < bs`).

        ``_pad_forward_batch_inputs`` pads ``seq_lens`` and ``req_pool_indices``
        to ``bs`` (e.g., 4) while leaving ``seq_lens_cpu`` at ``_tpu_real_b``
        (e.g., 2). ``_compute_metadata`` must still emit ``(bs,)``-shaped
        ``kv_lens`` and ``c128_kv_lens`` so ``torch.compile(dynamic=False)``
        never recompiles or fails a shape guard.
        """
        pool = _make_dsv4_tpu_pool(self, num_req_slots=5)
        backend = self._make_backend_stub(pool)

        fb = SimpleNamespace(
            forward_mode=ForwardMode.DECODE,
            batch_size=4,
            _tpu_real_b=2,
            seq_lens=torch.tensor([260, 128, 0, 0], dtype=torch.int32),
            seq_lens_cpu=torch.tensor([260, 128], dtype=torch.int32),
            extend_seq_lens=None,
            extend_seq_lens_cpu=None,
            req_pool_indices=torch.tensor([1, 2, 0, 0], dtype=torch.int32),
            req_pool_indices_cpu=torch.tensor([1, 2, 0, 0], dtype=torch.int32),
            positions=torch.tensor([259, 127, 0, 0], dtype=torch.int64),
        )
        meta = backend._compute_metadata(fb)
        self.assertEqual(meta.distribution.tolist(), [2, 2, 2])
        self.assertEqual(tuple(meta.cu_seqlens_q.shape), (5,))
        self.assertEqual(meta.cu_seqlens_q.tolist(), [0, 1, 2, 3, 4])
        self.assertEqual(tuple(meta.kv_lens.shape), (4,))
        self.assertEqual(meta.kv_lens.tolist(), [260, 128, 0, 0])
        self.assertEqual(tuple(meta.c128_kv_lens.shape), (4,))
        self.assertEqual(meta.c128_kv_lens.tolist(), [2, 1, 0, 0])
        self.assertEqual(tuple(meta.c4_state_block_tables_flat.shape), (24,))
        self.assertEqual(tuple(meta.c128_state_block_tables_flat.shape), (24,))


class TestDSV4TPUPatches(CustomTestCase):
    def test_dsv4_backends_are_non_triton_on_tpu(self):
        from unittest.mock import patch

        import sglang.srt.utils.triton_utils as uc
        from sglang_tpu.tpu_platform import TpuSRTPlatform

        with patch.object(uc, "current_platform", TpuSRTPlatform()):
            self.assertFalse(uc.support_triton("dsv4"))
            self.assertFalse(uc.support_triton("tpu_dsv4"))

    def test_register_dsv4_attention_backend(self):
        from sglang.srt.layers.attention.attention_registry import (
            ATTENTION_BACKENDS,
            create_dsv4_backend,
        )
        from sglang_tpu.tpu_platform import _register_attention_backends

        original = ATTENTION_BACKENDS.get("dsv4")
        try:
            _register_attention_backends()
            self.assertIn("dsv4", ATTENTION_BACKENDS)
            self.assertIsNot(ATTENTION_BACKENDS["dsv4"], create_dsv4_backend)
            self.assertEqual(
                ATTENTION_BACKENDS["dsv4"].__name__, "create_tpu_dsv4_backend"
            )
        finally:
            if original is not None:
                ATTENTION_BACKENDS["dsv4"] = original

    def test_prepare_mqa_qkv_respects_q_head_norm(self):
        from unittest.mock import patch

        pool = _make_dsv4_tpu_pool(self, num_req_slots=5)
        backend = object.__new__(DSV4TPUAttnBackend)
        backend.device = torch.device("cpu")
        backend.token_to_kv_pool = pool

        def _make_layer(q_head_norm: bool):
            return SimpleNamespace(
                n_local_heads=4,
                head_dim=16,
                q_lora_rank=8,
                q_head_norm=q_head_norm,
                eps=1e-6,
                freqs_cis=torch.ones((32, 8), dtype=torch.float32),
                q_norm=lambda x: x,
                wq_b=lambda x: (torch.ones((x.shape[0], 64), dtype=x.dtype), None),
                wkv=lambda x: (torch.ones((x.shape[0], 16), dtype=x.dtype), None),
                kv_norm=lambda x: x,
            )

        x_linear = torch.ones((2, 32), dtype=torch.bfloat16)
        q_lora = torch.ones((2, 8), dtype=torch.bfloat16)
        positions = torch.tensor([0, 1], dtype=torch.int64)

        with (
            patch(
                "sglang_tpu.dsv4.dsv4_attention_backend.apply_tpu_dsv4_qnorm_rope",
                side_effect=lambda q, pos, fc, eps: q * 2,
            ) as mock_qnorm_rope,
            patch(
                "sglang_tpu.dsv4.dsv4_attention_backend.apply_tpu_dsv4_rope",
                side_effect=lambda x, pos, fc, inverse=False: x * 3,
            ) as mock_rope,
        ):
            _, q_with_norm, kv_with_norm = backend.prepare_mqa_qkv(
                _make_layer(q_head_norm=True), x_linear, q_lora, None, positions
            )
            self.assertEqual(mock_qnorm_rope.call_count, 1)
            self.assertEqual(mock_rope.call_count, 1)  # Only KV uses plain rope
            self.assertEqual(tuple(q_with_norm.shape), (2, 4, 16))
            self.assertEqual(tuple(kv_with_norm.shape), (2, 16))

            mock_qnorm_rope.reset_mock()
            mock_rope.reset_mock()

            q_out = torch.zeros((2, 4, 16), dtype=torch.bfloat16)
            _, q_no_norm, _ = backend.prepare_mqa_qkv(
                _make_layer(q_head_norm=False),
                x_linear,
                q_lora,
                None,
                positions,
                q_out=q_out,
            )
            self.assertEqual(mock_qnorm_rope.call_count, 0)
            self.assertEqual(mock_rope.call_count, 2)  # Both Q and KV use plain rope
            self.assertTrue(torch.equal(q_out, q_no_norm))

    def test_dsv4_tpu_pool_sizing_and_hooks(self):
        from unittest.mock import MagicMock

        from sglang.srt.model_executor.pool_configurator import DSV4PoolConfigurator
        from sglang_tpu.hooks import HOOKS
        from sglang_tpu.hooks.dsv4 import (
            build_tpu_dsv4_kv_pool,
            get_tpu_dsv4_bytes_per_full_token,
            get_tpu_dsv4_bytes_per_swa_token,
            get_tpu_dsv4_c128_state_fixed_bytes,
            get_tpu_dsv4_fixed_c4_state_bytes,
            hook_specs,
        )

        for spec in hook_specs():
            self.assertIn(spec, HOOKS)

        cfg = object.__new__(DSV4PoolConfigurator)
        cfg.num_layers_total = 6
        cfg._unified = False
        cfg.swa_cap_tokens = None
        cfg.swa_ratio = 0.1
        cfg.c4_shrink_factor = 1
        cfg.stage_owner_layers = {4: [3, 5], 128: [2, 4]}
        cfg.attn_head_dim = 512
        cfg.indexer_head_dim = 128
        cfg.disaggregation_mode = "null"
        cfg.disaggregation_decode_extra_slots = 0

        swa_bpt = get_tpu_dsv4_bytes_per_swa_token(None, cfg)
        self.assertEqual(swa_bpt, 1024.0 * 6)
        cfg.bytes_per_swa_token = swa_bpt

        full_bpt = get_tpu_dsv4_bytes_per_full_token(None, cfg)
        expected_full_bpt = (
            0.1 * (1024.0 * 6)
            + (1.0 / 4) * 640 * 2
            + (1.0 / 128) * 1024 * 2
            + (1.0 / 4) * 256 * 2
        )
        self.assertAlmostEqual(full_bpt, expected_full_bpt)

        # Verify state fixed byte formulas match actual allocated TPUCompressStatePool bytes
        pool = _make_dsv4_tpu_pool(self, num_req_slots=5)
        c128_bytes = get_tpu_dsv4_c128_state_fixed_bytes(None, cfg, 4)
        actual_c128_bytes = sum(
            p.get_kv_size_bytes()[0]
            for p in pool.compress_state_pools
            if p is not None and p.ratio == 128
        )
        self.assertEqual(c128_bytes, actual_c128_bytes)

        c4_bytes = get_tpu_dsv4_fixed_c4_state_bytes(None, cfg, 4)
        actual_c4_bytes = sum(
            p.get_kv_size_bytes()[0]
            for p in pool.compress_state_pools
            if p is not None and p.ratio == 4
        ) + sum(
            p.get_kv_size_bytes()[0]
            for p in pool.indexer_compress_state_pools
            if p is not None
        )
        self.assertEqual(c4_bytes, actual_c4_bytes)

        # Verify build_tpu_dsv4_kv_pool patches DeepSeekV4TokenToKVPool and registers C4 state reset
        req_to_token_pool = MagicMock()
        req_to_token_pool._on_alloc_rows = None  # no core hook registered
        kvc_stub = SimpleNamespace(is_draft_worker=False)

        def fake_original(kvc_arg, **kw):
            import sglang.srt.mem_cache.kv_cache_configurator as kvc_mod

            self.assertIs(kvc_mod.DeepSeekV4TokenToKVPool, DSV4TPUTokenToKVPool)
            return pool

        built = build_tpu_dsv4_kv_pool(
            fake_original, kvc_stub, req_to_token_pool=req_to_token_pool
        )
        self.assertIs(built, pool)
        req_to_token_pool.register_on_alloc_rows.assert_called_once_with(
            pool.clear_c4_req_states
        )

    def test_tpu_row_reset_runs_after_the_core_pool_hook(self):
        """The core DSV4 pool build registers its own row-allocation hook (C4
        ring and request-window resets); the TPU reset runs after it rather than
        tripping the pool's one-hook registration."""
        from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
        from sglang_tpu.hooks.dsv4 import chain_on_alloc_rows

        pool = ReqToTokenPool.__new__(ReqToTokenPool)
        calls = []
        pool.register_on_alloc_rows(lambda rows: calls.append(("core", rows)))
        chain_on_alloc_rows(pool, lambda rows: calls.append(("tpu", rows)))
        pool._on_alloc_rows([3, 5])
        self.assertEqual(calls, [("core", [3, 5]), ("tpu", [3, 5])])

        fresh = ReqToTokenPool.__new__(ReqToTokenPool)
        chain_on_alloc_rows(fresh, calls.append)
        fresh._on_alloc_rows([7])
        self.assertEqual(calls[-1], [7])

    def test_engram_gate_keeps_image_rows(self):
        """The TPU engram gate takes upstream's image-token arguments: rows whose
        input id is the image token keep x, the others are gated."""
        from sglang_tpu.models.deepseek_v41.hooks import tpu_dsv41_engram_gate

        torch.manual_seed(0)
        hc, dim, rows = 2, 4, 3
        x = torch.randn(rows, hc, dim)
        kv = torch.randn(rows, (hc + 1) * dim)
        q, k = torch.ones(hc, dim), torch.ones(hc, dim)
        plain = tpu_dsv41_engram_gate(None, x, kv, q, k, 1e-6, 1e-6)
        ids = torch.tensor([5, 9, 5])
        masked = tpu_dsv41_engram_gate(None, x, kv, q, k, 1e-6, 1e-6, ids, 9)
        self.assertTrue(torch.equal(masked[1], x[1]))
        self.assertTrue(torch.equal(masked[0], plain[0]))
        self.assertFalse(torch.equal(plain[1], x[1]))

    def test_encoder_replay_hook_keeps_decoder_replay_off(self):
        """The validator runs with get_platform reporting CUDA, where it turns
        decoder SWA bounded replay on by default; TPU serves it only when asked
        for, so an unset flag is declared off first. An explicit one passes the
        TPU rules (check_tpu_dsv41_decoder_replay), which replace core's own
        decoder-replay checks, so core's validator sees it hidden."""
        from unittest import mock

        from sglang.srt.arg_groups import deepseek_v4_hook as validator
        from sglang.srt.model_executor.cuda_graph_config import Backend
        from sglang_tpu.models.deepseek_v41.hooks import allow_tpu_dsv41_encoder_replay

        seen = []

        def original(server_args):
            cfg = validator.resolving_view(server_args)
            seen.append(
                (
                    validator.get_platform().is_cuda,
                    cfg.enable_decoder_swa_bounded_replay,
                )
            )

        v41 = SimpleNamespace(hf_config=SimpleNamespace(model_type="deepseek_v41"))
        tpu = SimpleNamespace(is_tpu=True)
        with (
            mock.patch("sglang.srt.runtime_context.get_platform", lambda: tpu),
            mock.patch.object(validator, "model_config_of", lambda _: v41),
        ):
            for decoder in (None, True):
                args = SimpleNamespace(
                    enable_encoder_swa_bounded_replay=True,
                    enable_decoder_swa_bounded_replay=decoder,
                    enable_mixed_chunk=False,
                    speculative_algorithm=None,
                    disable_radix_cache=True,
                    cuda_graph_config=SimpleNamespace(
                        prefill=SimpleNamespace(backend=Backend.DISABLED)
                    ),
                )
                allow_tpu_dsv41_encoder_replay(original, args)
        self.assertEqual(seen, [(True, False), (True, False)])

    def test_hc_split_sinkhorn_runs_the_torch_reference_off_cuda(self):
        """Off CUDA the TileLang sinkhorn is replaced by the torch reference with
        the same arguments; the original is never called."""
        from sglang.srt.models.deepseek_v4 import _hc_split_sinkhorn_torch
        from sglang_tpu.models.deepseek_v41.hooks import tpu_dsv4_hc_split_sinkhorn

        def tilelang(*args, **kwargs):
            raise AssertionError("TileLang sinkhorn called off CUDA")

        torch.manual_seed(0)
        hc = 4
        mixes = torch.randn(3, 1, (2 + hc) * hc)
        scale, base = torch.rand(3), torch.randn((2 + hc) * hc)
        got = tpu_dsv4_hc_split_sinkhorn(tilelang, mixes, scale, base, hc, 20, 1e-6)
        want = _hc_split_sinkhorn_torch(mixes, scale, base, hc, 20, 1e-6)
        for g, w in zip(got, want):
            self.assertTrue(torch.equal(g, w))

    def test_hc_sublayers_read_through_the_layer(self):
        """attn_hc rebuilds from the layer's current attributes on every read, so
        a swapped parameter (the tracer's placeholder) reaches the tuple; it is
        None until the layer builds it."""
        from collections import namedtuple

        from sglang_tpu.models.deepseek_v41.hooks import _live_hc_property

        Sub = namedtuple("Sub", "cfg fn scale base norm tf32 bf16")

        class Layer:
            attn_hc = _live_hc_property(
                "attn_hc", ("fn", "scale", "base", "norm", "tf32", "bf16"), Sub
            )

        layer = Layer()
        layer.hc_cfg, layer.fn, layer.scale = "cfg", torch.zeros(2), torch.ones(1)
        layer.base, layer.norm, layer.tf32, layer.bf16 = torch.ones(1), None, None, None
        layer.attn_hc = None
        self.assertIsNone(layer.attn_hc)
        layer.attn_hc = Sub("cfg", layer.fn, layer.scale, layer.base, None, None, None)
        placeholder = torch.full((2,), 7.0)
        layer.fn = placeholder
        self.assertIs(layer.attn_hc.fn, placeholder)
        self.assertEqual(layer.attn_hc.cfg, "cfg")

    def test_pool_hooks_chain_the_core_row_reset(self):
        """Regression: the core pool build registers its own row reset on the req
        pool, which holds one callback, so the TPU pool hooks' second
        registration failed every target worker at KV pool init. Both resets
        must run on each allocation, core first."""
        from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
        from sglang_tpu.hooks.dsv4 import build_tpu_dsv4_kv_pool
        from sglang_tpu.models.deepseek_v41.memory_pool import build_tpu_dsv41_kv_pool

        calls = []
        pool = SimpleNamespace(
            _unified_kv=False,
            clear_c4_req_states=lambda rows: calls.append(("tpu_c4", rows)),
            clear_request_slots=lambda rows: calls.append(("tpu_slots", rows)),
        )

        def core_build(kvc, *, req_to_token_pool):
            req_to_token_pool.register_on_alloc_rows(
                lambda rows: calls.append(("core", rows))
            )
            return pool

        cases = (
            (build_tpu_dsv4_kv_pool, [4, 128], "tpu_c4"),
            (build_tpu_dsv41_kv_pool, [0, 2, 4, 128], "tpu_slots"),
        )
        for hook, ratios, tpu_reset in cases:
            with self.subTest(hook=hook.__name__):
                calls.clear()
                req_to_token_pool = object.__new__(ReqToTokenPool)
                kvc = SimpleNamespace(
                    is_draft_worker=False,
                    model_config=SimpleNamespace(compress_ratios=ratios),
                )
                hook(core_build, kvc, req_to_token_pool=req_to_token_pool)
                req_to_token_pool._on_alloc_rows([3])
                self.assertEqual(calls, [("core", [3]), (tpu_reset, [3])])

    def test_mhc_mix_stats_off_cuda_uses_the_torch_sinkhorn(self):
        """Regression: core's mHC mix stats call the TileLang hc_split_sinkhorn
        on every platform but XPU, so compile tracing on TPU failed with
        "tilelang is not installed". Off CUDA they must give the core torch
        reference's result."""
        import functools
        import sys
        from unittest.mock import patch

        from sglang.kernels.ops.layernorm import mhc as mhc_kernels
        from sglang.srt.models import deepseek_v4_mhc
        from sglang.srt.models.deepseek_v4 import _hc_split_sinkhorn_torch
        from sglang_tpu.hooks.dsv4 import tpu_dsv4_hc_split_sinkhorn

        mult, hidden, tokens = 4, 64, 3
        cfg = deepseek_v4_mhc.HcConfig(
            mult=mult,
            sinkhorn_iters=20,
            eps=1e-6,
            rms_eps=1e-6,
            hidden=hidden,
            pre_from_prev=True,
            cp_prefill=False,
        )
        gen = torch.Generator().manual_seed(0)
        hc = deepseek_v4_mhc.HcSubLayer(
            cfg=cfg,
            fn=torch.randn((2 + mult) * mult, mult * hidden, generator=gen),
            scale=torch.rand(3, generator=gen),
            base=torch.randn((2 + mult) * mult, generator=gen),
            norm=None,
        )
        x = torch.randn(tokens, mult, hidden, generator=gen, dtype=torch.bfloat16)
        hooked = functools.partial(
            tpu_dsv4_hc_split_sinkhorn, mhc_kernels.hc_split_sinkhorn
        )
        # The TileLang kernel cannot run here; make reaching it fail fast.
        with (
            patch.dict(sys.modules, {"tilelang": None}),
            patch.object(mhc_kernels, "hc_split_sinkhorn", hooked),
        ):
            pre, post, comb = deepseek_v4_mhc._mix_stats_impl(hc, x)

        x_flat = x.flatten(1).float()
        rsqrt = torch.rsqrt(x_flat.square().mean(-1, keepdim=True) + cfg.rms_eps)
        mixes = (torch.nn.functional.linear(x_flat, hc.fn) * rsqrt).unsqueeze(1)
        ref = _hc_split_sinkhorn_torch(
            mixes, hc.scale, hc.base, mult, cfg.sinkhorn_iters, cfg.eps
        )
        for got, want in zip((pre, post, comb), ref):
            self.assertTrue(torch.equal(got, want.squeeze(1)))

    def test_hyper_connections_follow_reparametrized_weights(self):
        """Regression: the mHC forward read each layer's hyper-connection weights
        from tuples bound at load, so the direct tracer's parameter swap missed
        them and compile failed on an unprovided [3] fp32 constant. Under a
        reparametrization they must read the swapped tensors."""
        from torch.nn.utils.stateless import _reparametrize_module

        from sglang.srt.models import deepseek_v4_mhc
        from sglang.srt.models.deepseek_v4 import DeepseekV4PlatformDecoderLayer
        from sglang_tpu.hooks.dsv4 import tpu_dsv4_live_hc_sublayers

        layer = object.__new__(DeepseekV4PlatformDecoderLayer)
        torch.nn.Module.__init__(layer)
        layer.hc_pre_from_prev_sublayer = True
        layer.hc_cfg = deepseek_v4_mhc.HcConfig(4, 20, 1e-6, 1e-6, 8, True, False)
        for site in ("attn", "ffn"):
            for name, shape in (("fn", (24, 32)), ("scale", (3,)), ("base", (24,))):
                setattr(
                    layer,
                    f"hc_{site}_{name}",
                    torch.nn.Parameter(torch.zeros(shape), requires_grad=False),
                )
        layer.input_layernorm = torch.nn.Identity()
        layer.post_attention_layernorm = torch.nn.Identity()
        layer._hc_attn_tf32_parts = layer._hc_ffn_tf32_parts = None
        layer._hc_attn_bf16_parts = layer._hc_ffn_bf16_parts = None
        layer._init_hyper_connections()
        tpu_dsv4_live_hc_sublayers(None, layer)

        swapped = {
            "hc_attn_scale": torch.ones(3),
            "hc_ffn_fn": torch.ones(24, 32),
        }
        with _reparametrize_module(layer, swapped):
            self.assertIs(layer.attn_hc.scale, swapped["hc_attn_scale"])
            self.assertIs(layer.ffn_hc.fn, swapped["hc_ffn_fn"])
            self.assertIs(layer.ffn_hc.norm, layer.post_attention_layernorm)
        self.assertIs(layer.attn_hc.scale, layer.hc_attn_scale)

    def test_dsv4_tpu_compressor_and_resolution_hooks(self):
        from unittest.mock import MagicMock

        from sglang.srt.arg_groups import model_override_base, resolution_hooks
        from sglang.srt.environ import envs
        from sglang.srt.model_executor.forward_mode import ForwardMode
        from sglang_tpu.hooks.dsv4 import (
            _tpu_deepseek_v4_env_adjustments,
            _tpu_deepseek_v4_overrides,
            forward_tpu_dsv4_compressor,
            register_tpu_dsv4_resolution_hooks,
            skip_tpu_dsv4_ape_hotfix,
        )

        # 1. Verify skip_tpu_dsv4_ape_hotfix leaves ape untouched and sets ape_converted
        ape = torch.arange(32, dtype=torch.float32).reshape(4, 8)
        ape_orig = ape.clone()
        comp = SimpleNamespace(ape=ape, ape_converted=False, head_dim=8)
        skip_tpu_dsv4_ape_hotfix(
            lambda c: self.fail("original _apply_ape_hotfix should not run"), comp
        )
        self.assertTrue(comp.ape_converted)
        self.assertTrue(torch.equal(comp.ape, ape_orig))

        # 2. Verify forward_tpu_dsv4_compressor handles idle and non-idle forward batches
        idle_fb = SimpleNamespace(forward_mode=ForwardMode.IDLE)
        empty_x = torch.empty((0, 16), dtype=torch.bfloat16)
        out_idle = forward_tpu_dsv4_compressor(None, comp, empty_x, idle_fb)
        self.assertEqual(tuple(out_idle.shape), (0, 8))

        active_fb = SimpleNamespace(forward_mode=ForwardMode.DECODE)
        x = torch.ones((4, 16), dtype=torch.bfloat16)
        attn_backend = MagicMock()
        sentinel = object()
        attn_backend.forward_compress.return_value = sentinel
        out_active = forward_tpu_dsv4_compressor(
            None, comp, x, active_fb, attn_backend=attn_backend
        )
        self.assertIs(out_active, sentinel)
        attn_backend.forward_compress.assert_called_once_with(comp, x, active_fb)

        # 3. Verify idempotent registration and TPU-only behavior of config/env hooks
        register_tpu_dsv4_resolution_hooks()
        register_tpu_dsv4_resolution_hooks()
        fns = model_override_base._MODEL_OVERRIDE_FNS.get("DeepseekV4ForCausalLM", [])
        self.assertEqual(fns.count(_tpu_deepseek_v4_overrides), 1)
        res_hooks = resolution_hooks._HOOKS.get("handle_model_specific_adjustments", [])
        self.assertEqual(res_hooks.count(_tpu_deepseek_v4_env_adjustments), 1)

        hf = SimpleNamespace(architectures=["DeepseekV4ForCausalLM"])
        self.assertEqual(
            _tpu_deepseek_v4_overrides(SimpleNamespace(device="cuda"), hf), {}
        )
        self.assertEqual(
            _tpu_deepseek_v4_overrides(SimpleNamespace(device="tpu"), hf),
            {
                "prefill_attention_backend": "dsv4",
                "decode_attention_backend": "dsv4",
                "disable_shared_experts_fusion": True,
            },
        )

        server_args = SimpleNamespace(
            device="tpu",
            model_path="/tmp/fake-dsv4",
            # A fixture-supplied config carries no cache key and is used as is.
            _model_config=SimpleNamespace(hf_config=hf),
        )
        prev_called = []
        with (
            envs.SGLANG_OPT_FP8_WO_A_GEMM.override(True),
            envs.SGLANG_OPT_DEEPGEMM_HC_PRENORM.override(True),
            envs.SGLANG_OPT_USE_TILELANG_MHC_PRE.override(True),
            envs.SGLANG_OPT_USE_TILELANG_MHC_POST.override(True),
            envs.SGLANG_OPT_FUSE_MHC_POST_PRE.override(True),
            envs.SGLANG_OPT_USE_MULTI_STREAM_OVERLAP.override(True),
            envs.SGLANG_OPT_USE_FUSED_HASH_TOPK.override(True),
            envs.SGLANG_DSV4_USE_BF16_KV_QUANT_SOURCE.override(False),
            envs.SGLANG_DSPARK_OPT_MARKOV_W2_TP_SHARD.override(True),
        ):
            _tpu_deepseek_v4_env_adjustments(
                server_args, lambda sa: prev_called.append(sa)
            )
            self.assertEqual(prev_called, [server_args])
            self.assertFalse(envs.SGLANG_OPT_FP8_WO_A_GEMM.get())
            self.assertFalse(envs.SGLANG_OPT_DEEPGEMM_HC_PRENORM.get())
            self.assertFalse(envs.SGLANG_OPT_USE_TILELANG_MHC_PRE.get())
            self.assertFalse(envs.SGLANG_OPT_USE_TILELANG_MHC_POST.get())
            self.assertFalse(envs.SGLANG_OPT_FUSE_MHC_POST_PRE.get())
            self.assertFalse(envs.SGLANG_OPT_USE_MULTI_STREAM_OVERLAP.get())
            self.assertFalse(envs.SGLANG_OPT_USE_FUSED_HASH_TOPK.get())
            self.assertTrue(envs.SGLANG_DSV4_USE_BF16_KV_QUANT_SOURCE.get())
            self.assertFalse(envs.SGLANG_DSPARK_OPT_MARKOV_W2_TP_SHARD.get())

    def test_dsv4_tpu_moe_mhc_and_model_hooks(self):
        from unittest.mock import patch

        from sglang.srt.environ import envs
        from sglang.srt.layers.moe.hash_topk import HashTopK
        from sglang.srt.runtime_context import get_context
        from sglang_tpu.hooks.dsv4 import (
            disable_tpu_dsv4_wo_a_fp8_gemm,
            forward_tpu_dsv4_hash_topk,
            forward_tpu_dsv4_hash_topk_torch,
            get_tpu_dsv4_kernel_num_heads,
            skip_tpu_dsv4_prewarm_mhc_kernels,
            tpu_dsv4_silu_and_mul_clamp,
        )

        # HashTopK reads the published model config bag at construction.
        config = get_context().override_server_args()
        config.install()
        self.addCleanup(config.restore)

        # 1. HashTopK hooks: int64 gather, float32 weights, out-of-place padded row mask
        topk = HashTopK(
            topk=2,
            num_experts=8,
            vocab_size=16,
            scoring_func="sqrtsoftplus",
        )
        hidden = torch.zeros((4, 8), dtype=torch.bfloat16)
        logits = torch.randn((4, 8), dtype=torch.bfloat16)
        input_ids = torch.tensor([1, 2, 3, 4], dtype=torch.int64)
        non_padded = torch.tensor([2], dtype=torch.int32)

        with (
            envs.SGLANG_OPT_USE_FUSED_HASH_TOPK.override(True),
            patch.object(
                HashTopK,
                "_forward_torch",
                lambda self, r, i, _orig=HashTopK._forward_torch: (
                    forward_tpu_dsv4_hash_topk_torch(_orig, self, r, i)
                ),
            ),
        ):
            out = forward_tpu_dsv4_hash_topk(
                HashTopK.forward,
                topk,
                hidden,
                logits,
                input_ids,
                num_token_non_padded=non_padded,
            )
        self.assertEqual(out.topk_weights.dtype, torch.float32)
        self.assertEqual(out.topk_ids.dtype, torch.int32)
        self.assertTrue(torch.all(out.topk_ids[:2] >= 0))
        self.assertTrue(torch.all(out.topk_ids[2:] == -1))
        self.assertTrue(torch.all(out.topk_weights[2:] == 0.0))

        # 2. silu_and_mul_clamp hook
        x_in = torch.tensor([[10.0, -10.0, 20.0, -20.0]], dtype=torch.bfloat16)
        x_out = torch.empty((1, 2), dtype=torch.bfloat16)
        tpu_dsv4_silu_and_mul_clamp(None, x_in, x_out, swiglu_limit=7.0)
        g_ref = torch.tensor([[7.0, -10.0]], dtype=torch.float32)
        u_ref = torch.tensor([[7.0, -7.0]], dtype=torch.float32)
        expected = (torch.nn.functional.silu(g_ref) * u_ref).to(torch.bfloat16)
        torch.testing.assert_close(x_out, expected)

        # 3. deepseek_v4 model hooks
        self.assertFalse(disable_tpu_dsv4_wo_a_fp8_gemm(None, object()))
        attn_stub = SimpleNamespace(n_local_heads=16, attn_tp_size=8, n_heads=128)
        self.assertEqual(get_tpu_dsv4_kernel_num_heads(None, attn_stub, 4), 16)
        model_stub = SimpleNamespace(_mhc_prewarmed_at_load=False)
        skip_tpu_dsv4_prewarm_mhc_kernels(None, model_stub)
        self.assertTrue(model_stub._mhc_prewarmed_at_load)


class TestTpuDsv4KvPoolOutOfTreeCheck(CustomTestCase):
    def test_only_the_dsv4_pool_check_is_lifted(self):
        """The out-of-tree TPU platform must reach the DeepSeek-V4 pool builder,
        or every DeepSeek-V4 / V4.1 server fails while building its KV pool; the
        builder's other out-of-tree checks must still raise."""
        import inspect

        import sglang.srt.mem_cache.kv_cache_configurator as kvc_mod
        from sglang_tpu.hooks import dsv4 as hooks

        build = inspect.unwrap(kvc_mod.KVCacheConfigurator._build_token_to_kv_pool)
        self.assertIn(
            f'subsystem="{hooks._DSV4_POOL_SUBSYSTEM}"', inspect.getsource(build)
        )
        oot = SimpleNamespace(is_out_of_tree=lambda: True, device_name="tpu")
        reject = kvc_mod.reject_out_of_tree_path
        with self.assertRaises(NotImplementedError):
            reject(oot, subsystem=hooks._DSV4_POOL_SUBSYSTEM)

        def build_pools(kvc):
            kvc_mod.reject_out_of_tree_path(oot, subsystem=hooks._DSV4_POOL_SUBSYSTEM)
            with self.assertRaises(NotImplementedError):
                kvc_mod.reject_out_of_tree_path(
                    oot, subsystem="the HiSparse DSA KV pool"
                )
            return "pool"

        self.assertEqual(hooks.allow_tpu_dsv4_kv_pool(build_pools, None), "pool")
        self.assertIs(kvc_mod.reject_out_of_tree_path, reject)


if __name__ == "__main__":
    unittest.main()
