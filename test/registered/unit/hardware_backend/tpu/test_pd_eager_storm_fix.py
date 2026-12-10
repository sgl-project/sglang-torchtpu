"""Unit tests for the P/D decode batch-change eager storm fixes."""

from __future__ import annotations

from array import array
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.disaggregation import decode_schedule_batch_mixin
from sglang.srt.disaggregation.decode_schedule_batch_mixin import (
    ScheduleBatchDisaggregationDecodeMixin,
)
from sglang.srt.mem_cache.kv.state_storage import write_mamba_index_mapping
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.attention_gdn_pallas import TpuGDNAttnBackend
from sglang_tpu.attention_pallas_rpa_base import BaseTpuPallasRpaAttnBackend
from sglang_tpu.experimental.sampling.sampling_batch_info import HostPaddedSamplingInfo
from sglang_tpu.experimental.speculative.base_spec_worker import TpuSpecWorker
from sglang_tpu.experimental.speculative.chain_info import HostPaddedChainDraftInput
from sglang_tpu.experimental.speculative.chain_spec_worker import TpuChainSpecWorker
from sglang_tpu.experimental.speculative.spec_ops import (
    gather_future_bucket_state,
    pad_state_rows,
    seed_pd_carry_and_checkpoints,
    seed_pd_carry_checkpoints_and_dsa,
)
from sglang_tpu.host_metadata_cache import HostMetadataCache
from sglang_tpu.mamba_pool import AT_SLOT
from sglang_tpu.overlap_utils_tpu import resolve_device_accept_seq_lens_tpu


class TestPdEagerStormFixes(CustomTestCase):
    def test_mamba_mapping_cpu_mirror_and_gdn_host_slot_indices(self):
        dev_map = torch.zeros(16, dtype=torch.int32)
        cpu_map = torch.zeros(16, dtype=torch.int32)
        write_mamba_index_mapping(
            dev_map,
            [2, 5, 7],
            torch.tensor([10, 11, 12], dtype=torch.int64),
            cpu_mapping=cpu_map,
        )
        self.assertEqual(dev_map.tolist(), cpu_map.tolist())
        self.assertEqual(cpu_map[[0, 2, 5, 7]].tolist(), [0, 10, 11, 12])

        backend = object.__new__(TpuGDNAttnBackend)
        backend.req_to_token_pool = SimpleNamespace(
            req_index_to_mamba_index_mapping=dev_map,
            req_index_to_mamba_index_mapping_cpu=cpu_map,
            get_mamba_indices=MagicMock(
                side_effect=AssertionError("should use CPU mirror, not device gather")
            ),
        )
        backend._state_ids = SimpleNamespace(read_v2p=None)
        backend._slot_memo = None
        backend._slot_h2d_cache = HostMetadataCache()

        req_rows = torch.tensor([2, 7, 0, 0], dtype=torch.int64)
        slots_i64, slots_i32 = backend._slot_indices(
            req_rows, req_pool_indices_cpu=req_rows
        )
        self.assertEqual(slots_i64.dtype, torch.int64)
        self.assertEqual(slots_i32.dtype, torch.int32)
        self.assertEqual(slots_i32.tolist(), [10, 12, 0, 0])

        # Second call with unchanged versions hits _slot_memo in O(1).
        slots_i64_2, slots_i32_2 = backend._slot_indices(
            req_rows, req_pool_indices_cpu=req_rows
        )
        self.assertIs(slots_i64, slots_i64_2)
        self.assertIs(slots_i32, slots_i32_2)

        # Updating the CPU mirror invalidates _slot_memo.
        write_mamba_index_mapping(
            dev_map,
            [7],
            torch.tensor([15], dtype=torch.int64),
            cpu_mapping=cpu_map,
        )
        _, slots_i32_3 = backend._slot_indices(
            req_rows, req_pool_indices_cpu=req_rows
        )
        self.assertEqual(slots_i32_3.tolist(), [10, 15, 0, 0])

    def test_prepare_for_prebuilt_keeps_metadata_on_cpu_for_host_batch(self):
        class MockBatch(ScheduleBatchDisaggregationDecodeMixin):
            def metadata_device(self):
                raise AssertionError("host_pad_bs batch must not query metadata_device")

            def __init__(self):
                self.device = torch.device("cpu")
                self.host_pad_bs = lambda bs: bs
                self.forward_mode = None
                self.return_logprob = False
                self.model_config = SimpleNamespace(vocab_size=32000)
                req = SimpleNamespace(
                    kv=SimpleNamespace(req_pool_idx=3),
                    prefix_len=4,
                    get_fill_ids=lambda: array("q", range(10)),
                    extend_len=6,
                    origin_input_ids=list(range(10)),
                    output_ids=[],
                    retracted_stain=False,
                    cached_tokens=0,
                    cached_tokens_device=0,
                    cached_tokens_host=0,
                    cached_tokens_storage=0,
                    host_loaded_length=0,
                    fulfilled_storage_hit_len=lambda prefix_len: 0,
                    already_computed=0,
                    is_retracted=False,
                    multimodal_inputs=None,
                    sampling_params=SamplingParams(),
                    return_sampling_mask=False,
                    custom_logit_processor=None,
                )
                self.reqs = [req]
                self.req_to_token_pool = SimpleNamespace(
                    req_to_token=torch.zeros((8, 32), dtype=torch.int32)
                )
                self.tree_cache = None

        batch = MockBatch()
        with patch(
            "sglang.srt.disaggregation.decode_schedule_batch_mixin.SamplingBatchInfo.from_schedule_batch",
            return_value=MagicMock(),
        ):
            batch.prepare_for_prebuilt()
        self.assertIs(batch.req_pool_indices, batch.req_pool_indices_cpu)
        self.assertIs(batch.seq_lens, batch.seq_lens_cpu)
        self.assertEqual(batch.orig_seq_lens.device.type, "cpu")
        self.assertEqual(batch.orig_seq_lens.dtype, torch.int32)
        self.assertEqual(batch.orig_seq_lens.tolist(), [10])

    def test_shared_page_indices_cache_across_backends_and_invalidation(self):
        req_to_token = torch.zeros((8, 64), dtype=torch.int32)
        req_to_token[1, 0] = 16
        req_to_token[1, 16] = 32
        req_to_token[2, 0] = 48
        pool = SimpleNamespace(req_to_token=req_to_token)

        def make_backend():
            b = object.__new__(BaseTpuPallasRpaAttnBackend)
            b.req_to_token_pool = pool
            b._host_metadata_cache = HostMetadataCache()
            b._page_stride = 16
            b._host_page_cols = None
            return b

        target_b = make_backend()
        draft_b = make_backend()
        rows = torch.tensor([1, 2, 0, 0], dtype=torch.int64)
        device = torch.device("cpu")

        cpu1, dev1 = target_b._get_page_indices_metadata(
            req_to_token=req_to_token,
            req_pool_indices=rows,
            bs=4,
            pages_per_seq=4,
            device=device,
        )
        # Second backend on same pool gets exact same tensor without rebuilding.
        cpu2, dev2 = draft_b._get_page_indices_metadata(
            req_to_token=req_to_token,
            req_pool_indices=rows,
            bs=4,
            pages_per_seq=4,
            device=device,
        )
        self.assertIs(cpu1, cpu2)
        self.assertIs(dev1, dev2)
        self.assertEqual(cpu1[:8].tolist(), [1, 2, 0, 0, 3, 0, 0, 0])

        # Mutating req_to_token bumps _version and invalidates the shared cache.
        req_to_token[2, 16] = 64
        cpu3, dev3 = draft_b._get_page_indices_metadata(
            req_to_token=req_to_token,
            req_pool_indices=rows,
            bs=4,
            pages_per_seq=4,
            device=device,
        )
        self.assertEqual(cpu3[:8].tolist(), [1, 2, 0, 0, 3, 4, 0, 0])

        # active_pages slices only the live prefix and invalidates if active_pages grows.
        req_to_token[1, 32] = 80
        cpu_short, _ = target_b._get_page_indices_metadata(
            req_to_token=req_to_token,
            req_pool_indices=rows,
            bs=4,
            pages_per_seq=4,
            active_pages=2,
            device=device,
        )
        self.assertEqual(cpu_short[:8].tolist(), [1, 2, 0, 0, 3, 4, 0, 0])
        cpu_wider, _ = target_b._get_page_indices_metadata(
            req_to_token=req_to_token,
            req_pool_indices=rows,
            bs=4,
            pages_per_seq=4,
            active_pages=3,
            device=device,
        )
        self.assertEqual(cpu_wider[:8].tolist(), [1, 2, 5, 0, 3, 4, 0, 0])

    def test_gather_future_bucket_state_and_deferred_resolve(self):
        output_tokens_buf = torch.tensor([999, 10, 20, 30, 40], dtype=torch.int64)
        new_seq_lens_buf = torch.tensor([888, 5, 6, 7, 8], dtype=torch.int32)
        fi = torch.tensor([2, 4], dtype=torch.int64)
        padded_rows = torch.tensor([2, 4, 0, 0], dtype=torch.int64)

        ref_bonus, ref_lens, _ = pad_state_rows(
            output_tokens_buf[fi], new_seq_lens_buf[fi], None, 4
        )
        got_bonus, got_lens = gather_future_bucket_state(
            output_tokens_buf, new_seq_lens_buf, padded_rows
        )
        self.assertEqual(got_bonus.tolist(), ref_bonus.tolist())
        self.assertEqual(got_lens.tolist(), ref_lens.tolist())
        self.assertEqual(got_bonus.dtype, torch.int64)
        self.assertEqual(got_lens.dtype, torch.int64)

        # Verify resolve_device_accept_seq_lens_tpu defers to _bucket_state.
        draft = HostPaddedChainDraftInput(
            bonus_tokens=torch.zeros(2, dtype=torch.int64),
            new_seq_lens=torch.zeros(2, dtype=torch.int64),
            future_indices=fi,
            tpu_host_seq_lens_is_committed=True,
        )
        fm = SimpleNamespace(
            tpu_direct_handoff=None,
            tpu_handed_off_draft=None,
            spec_algo=SpeculativeAlgorithm.EAGLE3,
            need_topk=False,
            need_hidden_states=False,
            output_tokens_buf=output_tokens_buf,
            new_seq_lens_buf=new_seq_lens_buf,
        )
        batch = SimpleNamespace(
            host_pad_bs=lambda bs: 4,
            spec_info=draft,
            seq_lens=None,
            seq_lens_cpu=torch.tensor([5, 7], dtype=torch.int64),
            req_pool_indices=fi,
            sampling_info=HostPaddedSamplingInfo(
                temperatures=torch.zeros((2, 1)),
                top_ps=torch.ones(2),
                top_ks=torch.ones(2, dtype=torch.int32),
                min_ps=torch.zeros(2),
                is_all_greedy=True,
                is_any_greedy=True,
                need_top_p_sampling=False,
                need_top_k_sampling=False,
                need_min_p_sampling=False,
                vocab_size=16,
                device="cpu",
                real_batch_size=2,
            ),
        )
        self.assertTrue(resolve_device_accept_seq_lens_tpu(fm, batch))
        self.assertIs(draft.tpu_deferred_future_map, fm)
        self.assertIs(fm.tpu_handed_off_draft, draft)

        worker = object.__new__(TpuChainSpecWorker)
        worker.device = torch.device("cpu")
        worker._bucket = None
        worker._host_metadata_cache = HostMetadataCache()
        bucket = TpuSpecWorker._bucket_state(
            worker,
            batch,
            4,
            SimpleNamespace(
                req_pool_indices=padded_rows,
                req_pool_indices_cpu=padded_rows,
                future_indices=fi,
            ),
        )
        self.assertIsNone(draft.tpu_deferred_future_map)
        self.assertEqual(bucket.state.bonus_tokens.tolist(), [20, 40, 0, 0])
        self.assertEqual(bucket.state.seq_lens.tolist(), [6, 8, 0, 0])
        self.assertEqual(bucket.live_mask.tolist(), [True, True, False, False])

    def test_seed_pd_carry_and_checkpoints_fused(self):
        carry = torch.zeros((8, 4), dtype=torch.float32)
        offsets = torch.full((8,), 3, dtype=torch.int32)
        rows = torch.tensor([2, 5, 0, 0], dtype=torch.int64)
        hidden = torch.tensor(
            [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0], [0, 0, 0, 0], [0, 0, 0, 0]],
            dtype=torch.float32,
        )
        mamba_slots = torch.tensor([3, 6, 0, 0], dtype=torch.int64)

        new_carry, new_offsets = seed_pd_carry_and_checkpoints(
            carry, rows, hidden, offsets, mamba_slots, AT_SLOT
        )
        self.assertEqual(new_carry[2].tolist(), [1.0, 2.0, 3.0, 4.0])
        self.assertEqual(new_carry[5].tolist(), [5.0, 6.0, 7.0, 8.0])
        self.assertEqual(int(new_offsets[3]), AT_SLOT)
        self.assertEqual(int(new_offsets[6]), AT_SLOT)
        self.assertEqual(int(new_offsets[1]), 3)

        dsa_table = torch.full((8, 4), -1, dtype=torch.int32)
        dsa_seeds = torch.tensor(
            [[10, 11, 12, -1], [20, 21, -1, -1], [-1, -1, -1, -1], [-1, -1, -1, -1]],
            dtype=torch.int32,
        )
        c2, o2, d2 = seed_pd_carry_checkpoints_and_dsa(
            carry, rows, hidden, offsets, mamba_slots, AT_SLOT, dsa_table, dsa_seeds
        )
        self.assertEqual(c2[2].tolist(), [1.0, 2.0, 3.0, 4.0])
        self.assertEqual(int(o2[3]), AT_SLOT)
        self.assertEqual(d2[2].tolist(), [10, 11, 12, -1])
        self.assertEqual(d2[5].tolist(), [20, 21, -1, -1])
        self.assertEqual(d2[1].tolist(), [-1, -1, -1, -1])

    def test_store_future_seq_lens_and_tokens_and_flush(self):
        from sglang_tpu.experimental.speculative.spec_ops import (
            store_future_seq_lens_and_tokens,
        )
        from sglang_tpu.overlap_utils_tpu import (
            DirectHandoff,
            flush_direct_handoff_tpu,
        )

        lens_buf = torch.zeros(8, dtype=torch.int32)
        toks_buf = torch.zeros(8, dtype=torch.int64)
        rows = torch.tensor([2, 5], dtype=torch.int64)
        lens = torch.tensor([123, 456], dtype=torch.int32)
        toks = torch.tensor([789, 1011], dtype=torch.int64)
        nl, nt = store_future_seq_lens_and_tokens(lens_buf, toks_buf, rows, lens, toks)
        self.assertEqual(nl[2].item(), 123)
        self.assertEqual(nl[5].item(), 456)
        self.assertEqual(nt[2].item(), 789)
        self.assertEqual(nt[5].item(), 1011)

        payload = SimpleNamespace(
            bonus_tokens=toks,
            topk_p=None,
            topk_index=None,
            hidden_states=None,
            draft_probs=None,
            dsa_topk_indices=None,
        )
        fm = SimpleNamespace(
            new_seq_lens_buf=lens_buf,
            output_tokens_buf=toks_buf,
            tpu_direct_handoff=DirectHandoff(
                indices=rows,
                payload=payload,
                seq_lens=lens,
                seq_lens_stored=False,
            ),
        )
        flush_direct_handoff_tpu(fm)
        self.assertIsNone(fm.tpu_direct_handoff)
        self.assertEqual(fm.new_seq_lens_buf[2].item(), 123)
        self.assertEqual(fm.new_seq_lens_buf[5].item(), 456)
        self.assertEqual(fm.output_tokens_buf[2].item(), 789)
        self.assertEqual(fm.output_tokens_buf[5].item(), 1011)
