# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Wave-7 TPU scheduler & host optimizations (default-off)."""

from __future__ import annotations

import os
from array import array
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.batch_result_processor import (
    SchedulerBatchResultProcessor,
)
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.mem_cache.allocator.swa import SWATokenToKVPoolAllocator
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode, ForwardMode
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang_tpu.allocator_tpu import TpuPagedTokenToKVPoolAllocator
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.host_padding_relay import HostPaddingFutureMap


@contextmanager
def _temp_env(**kwargs: str):
    old = {k: os.environ.get(k) for k in kwargs}
    try:
        for k, v in kwargs.items():
            os.environ[k] = v
        yield
    finally:
        for k, prev in old.items():
            if prev is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = prev


class _FakeBucketer:
    buckets = [32, 64]
    max_val = 64

    @staticmethod
    def next_bucket(n: int) -> int:
        for b in (32, 64):
            if n <= b:
                return b
        return max(64, n)


def _make_fake_req(
    rid: str,
    input_ids: list[int],
    *,
    prefix_len: int = 0,
    extend_len: int = 1,
    finished: bool = False,
) -> SimpleNamespace:
    return SimpleNamespace(
        rid=rid,
        origin_input_ids=array("q", input_ids),
        output_ids=array("q"),
        prefix_indices=torch.zeros(prefix_len, dtype=torch.int32),
        num_matched_prefix_tokens=prefix_len,
        extend_end=prefix_len + extend_len,
        extend_len=extend_len,
        inflight_middle_chunks=0,
        beam_group=None,
        return_sampling_mask=False,
        token_indices_to_pool=None,
        return_logprob=False,
        return_hidden_states=False,
        grammar=None,
        is_retracted=False,
        require_reasoning=False,
        multimodal_inputs=None,
        session=None,
        mamba_lazy_is_insert=True,
        kv=SimpleNamespace(
            holds_mamba=False,
            holds_kv=True,
            kv_allocated_len=prefix_len + extend_len,
            kv_committed_len=prefix_len + extend_len,
            is_kv_released=False,
            cache_protected_len=0,
        ),
        time_stats=SimpleNamespace(
            set_prefill_finished_time=MagicMock(),
            set_last_decode_finish_time=MagicMock(),
            set_completion_time=MagicMock(),
        ),
        finished=lambda _f=finished: _f,
        update_finish_state=MagicMock(),
    )


def _make_fake_batch(
    reqs: list[SimpleNamespace],
    *,
    forward_mode: ForwardMode,
    pool_indices: list[int],
    seq_lens: list[int],
    out_cache_loc: list[int],
    prefill_tokens: list[int] | None = None,
) -> SimpleNamespace:
    b = SimpleNamespace(
        reqs=list(reqs),
        forward_mode=forward_mode,
        req_pool_indices=torch.tensor(pool_indices, dtype=torch.int64),
        req_pool_indices_cpu=torch.tensor(pool_indices, dtype=torch.int64),
        seq_lens=torch.tensor(seq_lens, dtype=torch.int64),
        seq_lens_cpu=torch.tensor(seq_lens, dtype=torch.int64),
        orig_seq_lens=torch.tensor(seq_lens, dtype=torch.int32),
        out_cache_loc=torch.tensor(out_cache_loc, dtype=torch.int32),
        prefill_input_ids_cpu=(
            torch.tensor(prefill_tokens, dtype=torch.int64)
            if prefill_tokens is not None
            else None
        ),
        input_ids=None,
        is_prefill_only=False,
        return_logprob=False,
        return_hidden_states=False,
        return_hidden_states_mode=CaptureHiddenMode.NULL,
        has_grammar=False,
        input_embeds=None,
        replace_embeds=None,
        multimodal_inputs=[None] * len(reqs),
        chunked_req=None,
        decoding_reqs=None,
        prefill_stats="dummy_stats",
        batch_is_full=False,
        device="cpu",
        spec_algorithm=SpeculativeAlgorithm.NONE,
        spec_info=None,
    )
    b.is_empty = lambda: len(b.reqs) == 0
    b.batch_size = lambda: len(b.reqs)

    def _filter():
        keep = [i for i, r in enumerate(b.reqs) if not r.finished()]
        b.reqs = [b.reqs[i] for i in keep]
        if keep:
            idx = torch.tensor(keep, dtype=torch.int64)
            b.req_pool_indices = b.req_pool_indices[idx]
            b.req_pool_indices_cpu = b.req_pool_indices_cpu[idx]
            b.seq_lens = b.seq_lens[idx]
            b.seq_lens_cpu = b.seq_lens_cpu[idx]
            b.orig_seq_lens = b.orig_seq_lens[idx]
        b.out_cache_loc = None

    def _merge(other):
        b.reqs = b.reqs + other.reqs
        b.req_pool_indices = torch.cat([b.req_pool_indices, other.req_pool_indices])
        b.req_pool_indices_cpu = torch.cat(
            [b.req_pool_indices_cpu, other.req_pool_indices_cpu]
        )
        b.seq_lens = torch.cat([b.seq_lens, other.seq_lens])
        b.seq_lens_cpu = torch.cat([b.seq_lens_cpu, other.seq_lens_cpu])
        b.orig_seq_lens = torch.cat([b.orig_seq_lens, other.orig_seq_lens])
        b.out_cache_loc = None

    b.filter_batch = _filter
    b.merge_batch = _merge
    return b


def test_w7_flags_default_off():
    assert tpu_envs.SGLANG_TPU_EAGER_FILTER_RUNNING_BATCH.get() is False
    assert tpu_envs.SGLANG_TPU_PIGGYBACK_SINGLE_TOKEN_PREFILL.get() is False
    assert tpu_envs.SGLANG_TPU_PACK_PREFILL_TO_BUCKET.get() is False
    assert tpu_envs.SGLANG_TPU_PACK_PREFILL_TARGET_TOKENS.get() == 0
    assert tpu_envs.SGLANG_TPU_PACK_PREFILL_MAX_DELAY_STEPS.get() == 14


def test_piggyback_single_token_prefill_standalone_and_merged():
    for handoff in ("0", "1"):
        with _temp_env(
            SGLANG_TPU_PIGGYBACK_SINGLE_TOKEN_PREFILL="1",
            SGLANG_TPU_SPEC_DIRECT_HANDOFF=handoff,
        ):
            pool = SimpleNamespace(
                req_to_token=torch.zeros((16, 64), dtype=torch.int32),
                req_generation=torch.zeros(16, dtype=torch.int64),
                _tpu_relay_bucketer=_FakeBucketer(),
            )
            fmap = HostPaddingFutureMap("cpu", SpeculativeAlgorithm.NONE, pool)

            alloc = TpuPagedTokenToKVPoolAllocator.__new__(
                TpuPagedTokenToKVPoolAllocator
            )
            alloc.defer_decode_upload = True

            sched = Scheduler.__new__(Scheduler)
            sched.is_generation = True
            sched.spec_algorithm = SpeculativeAlgorithm.NONE
            sched.require_mlp_sync = False
            sched.enable_hisparse = False
            sched.dllm_config = None
            sched.chunked_reqs = []
            sched.max_running_requests = 8
            sched.future_map = fmap
            sched.token_to_kv_pool_allocator = alloc

            def _update_running(batch):
                batch.filter_batch()
                if not batch.is_empty():
                    batch.seq_lens = batch.seq_lens + 1
                    batch.seq_lens_cpu = batch.seq_lens_cpu + 1
                    batch.orig_seq_lens = batch.orig_seq_lens + 1
                    batch.out_cache_loc = torch.tensor(
                        [200 + i for i in range(len(batch.reqs))], dtype=torch.int32
                    )
                    batch.forward_mode = ForwardMode.DECODE
                return batch

            sched.update_running_batch = _update_running

            fake_parallel = SimpleNamespace(pp_size=1, attn_cp_size=1, attn_dcp_size=1)
            fake_exec = SimpleNamespace(
                mamba=SimpleNamespace(enable_mamba_extra_buffer=False)
            )

            with (
                patch("sglang.srt.managers.scheduler.current_platform") as mock_plat,
                patch(
                    "sglang.srt.managers.scheduler.get_parallel",
                    return_value=fake_parallel,
                ),
                patch("sglang.srt.managers.scheduler.get_exec", return_value=fake_exec),
            ):
                mock_plat.is_tpu.return_value = True

                # 1) Standalone 1-token prefill when running_batch is empty.
                empty_running = _make_fake_batch(
                    [],
                    forward_mode=ForwardMode.DECODE,
                    pool_indices=[],
                    seq_lens=[],
                    out_cache_loc=[],
                )
                r0 = _make_fake_req("r0", [42], prefix_len=0, extend_len=1)
                r1 = _make_fake_req("r1", [99], prefix_len=0, extend_len=1)
                nb0 = _make_fake_batch(
                    [r0, r1],
                    forward_mode=ForwardMode.EXTEND,
                    pool_indices=[1, 2],
                    seq_lens=[1, 1],
                    out_cache_loc=[10, 11],
                    prefill_tokens=[42, 99],
                )
                nb_out, rb_out, ret = sched._maybe_piggyback_single_token_prefill(
                    nb0, empty_running
                )
                assert nb_out is None
                assert ret is rb_out
                assert ret.forward_mode == ForwardMode.DECODE
                assert ret.prefill_input_ids_cpu is None
                assert torch.equal(
                    ret.out_cache_loc, torch.tensor([10, 11], dtype=torch.int32)
                )
                assert r0._tpu_piggybacked_prefill is True
                assert r1._tpu_piggybacked_prefill is True
                gathered0 = fmap.gather(ret.req_pool_indices_cpu)
                assert gathered0[:2].tolist() == [42, 99]

                # Simulate previous decode step stashing sampled tokens for [1, 2].
                sampled_padded = torch.zeros(32, dtype=torch.int64)
                sampled_padded[:2] = torch.tensor([501, 502], dtype=torch.int64)
                fmap.stash_bonus_tokens(ret.req_pool_indices_cpu, sampled_padded)

                # 2) Merge a new 1-token prefill r2 into active decode [r0, r1].
                r2 = _make_fake_req("r2", [777], prefix_len=0, extend_len=1)
                nb1 = _make_fake_batch(
                    [r2],
                    forward_mode=ForwardMode.EXTEND,
                    pool_indices=[3],
                    seq_lens=[1],
                    out_cache_loc=[33],
                    prefill_tokens=[777],
                )
                nb_out2, rb_out2, ret2 = sched._maybe_piggyback_single_token_prefill(
                    nb1, rb_out
                )
                assert nb_out2 is None
                assert ret2 is rb_out2
                assert ret2.forward_mode == ForwardMode.DECODE
                assert [r.rid for r in ret2.reqs] == ["r0", "r1", "r2"]
                assert ret2.seq_lens_cpu.tolist() == [2, 2, 1]
                assert ret2.out_cache_loc.tolist() == [200, 201, 33]
                gathered2 = fmap.gather(ret2.req_pool_indices_cpu)
                assert gathered2[:3].tolist() == [501, 502, 777]


def test_piggyback_rejects_multitoken_or_overflow_without_mutating_running():
    with _temp_env(SGLANG_TPU_PIGGYBACK_SINGLE_TOKEN_PREFILL="1"):
        sched = Scheduler.__new__(Scheduler)
        sched.is_generation = True
        sched.spec_algorithm = SpeculativeAlgorithm.NONE
        sched.require_mlp_sync = False
        sched.enable_hisparse = False
        sched.dllm_config = None
        sched.chunked_reqs = []
        sched.max_running_requests = 2
        sched.update_running_batch = MagicMock()

        fake_parallel = SimpleNamespace(pp_size=1, attn_cp_size=1, attn_dcp_size=1)
        fake_exec = SimpleNamespace(
            mamba=SimpleNamespace(enable_mamba_extra_buffer=False)
        )
        with (
            patch("sglang.srt.managers.scheduler.current_platform") as mock_plat,
            patch(
                "sglang.srt.managers.scheduler.get_parallel",
                return_value=fake_parallel,
            ),
            patch("sglang.srt.managers.scheduler.get_exec", return_value=fake_exec),
        ):
            mock_plat.is_tpu.return_value = True

            # Multi-token prefill (extend_len=4) stays EXTEND without touching running_batch.
            r_run = _make_fake_req("run0", [10], prefix_len=0, extend_len=1)
            running = _make_fake_batch(
                [r_run],
                forward_mode=ForwardMode.DECODE,
                pool_indices=[1],
                seq_lens=[5],
                out_cache_loc=[10],
            )
            r_multi = _make_fake_req("m0", [1, 2, 3, 4], prefix_len=0, extend_len=4)
            nb_multi = _make_fake_batch(
                [r_multi],
                forward_mode=ForwardMode.EXTEND,
                pool_indices=[2],
                seq_lens=[4],
                out_cache_loc=[20, 21, 22, 23],
                prefill_tokens=[1, 2, 3, 4],
            )
            nb_o, rb_o, pig = sched._maybe_piggyback_single_token_prefill(
                nb_multi, running
            )
            assert pig is None and nb_o is nb_multi and rb_o is running
            sched.update_running_batch.assert_not_called()

            # Overflow > max_running_requests rejected BEFORE update_running_batch.
            r_run2 = _make_fake_req("run1", [11], prefix_len=0, extend_len=1)
            running_full = _make_fake_batch(
                [r_run, r_run2],
                forward_mode=ForwardMode.DECODE,
                pool_indices=[1, 2],
                seq_lens=[5, 5],
                out_cache_loc=[10, 11],
            )
            r_one = _make_fake_req("o0", [12], prefix_len=0, extend_len=1)
            nb_one = _make_fake_batch(
                [r_one],
                forward_mode=ForwardMode.EXTEND,
                pool_indices=[3],
                seq_lens=[1],
                out_cache_loc=[30],
                prefill_tokens=[12],
            )
            nb_o2, _, pig2 = sched._maybe_piggyback_single_token_prefill(
                nb_one, running_full
            )
            assert pig2 is None and nb_o2 is nb_one
            sched.update_running_batch.assert_not_called()


def test_piggybacked_prefill_sets_ttft_and_checkpoints_once_in_decode_result():
    proc = SchedulerBatchResultProcessor.__new__(SchedulerBatchResultProcessor)
    for k, v in (
        ("still_in_batch", lambda _r: True),
        ("kv_weight_version_tracker", None),
        ("model_config", SimpleNamespace(self_opened_think_start_ids=())),
        ("tree_cache", MagicMock()),
        ("token_to_kv_pool_allocator", MagicMock()),
        (
            "metrics_reporter",
            SimpleNamespace(
                num_generated_tokens=0,
                forward_ct_decode=0,
                report_decode_stats=MagicMock(),
            ),
        ),
        ("output_streamer", SimpleNamespace(stream_output=MagicMock())),
        ("beam_coordinator", SimpleNamespace(commit_decode=lambda _b: set())),
    ):
        object.__setattr__(proc, k, v)

    r_piggy = _make_fake_req("piggy", [10], prefix_len=0, extend_len=1)
    r_piggy._tpu_piggybacked_prefill = True
    r_dec = _make_fake_req("dec", [20], prefix_len=0, extend_len=1)
    r_dec.output_ids.append(21)

    batch = _make_fake_batch(
        [r_dec, r_piggy],
        forward_mode=ForwardMode.DECODE,
        pool_indices=[1, 2],
        seq_lens=[2, 1],
        out_cache_loc=[10, 20],
    )
    res = GenerationBatchResult(
        logits_output=None,
        next_token_ids=torch.tensor([31, 41], dtype=torch.int64),
        can_run_cuda_graph=False,
    )

    with (
        patch.object(SchedulerBatchResultProcessor, "_handle_finish_state_updated_req"),
        patch(
            "sglang.srt.managers.scheduler_components.batch_result_processor.get_observability",
            return_value=SimpleNamespace(enable_metrics=False),
        ),
        patch(
            "sglang.srt.managers.scheduler_components.batch_result_processor.checkpoint_kv_cache"
        ) as mock_ckpt,
    ):
        proc.process_batch_result_decode(batch, res)
        assert r_piggy._tpu_piggybacked_prefill is False
        r_piggy.time_stats.set_prefill_finished_time.assert_called_once()
        r_piggy.time_stats.set_last_decode_finish_time.assert_not_called()
        r_dec.time_stats.set_last_decode_finish_time.assert_called_once()
        mock_ckpt.assert_called_once_with(r_piggy, proc.tree_cache)

        # Next decode step on r_piggy uses normal decode timing and no re-checkpoint.
        res2 = GenerationBatchResult(
            logits_output=None,
            next_token_ids=torch.tensor([32, 42], dtype=torch.int64),
            can_run_cuda_graph=False,
        )
        proc.process_batch_result_decode(batch, res2)
        assert r_piggy.time_stats.set_prefill_finished_time.call_count == 1
        assert r_piggy.time_stats.set_last_decode_finish_time.call_count == 1
        assert mock_ckpt.call_count == 1


def test_pack_prefill_to_bucket_delays_underfilled_and_respects_grace_and_cap():
    with _temp_env(
        SGLANG_TPU_PACK_PREFILL_TO_BUCKET="1",
        SGLANG_TPU_PACK_PREFILL_MAX_DELAY_STEPS="5",
        SGLANG_TPU_PIGGYBACK_SINGLE_TOKEN_PREFILL="1",
    ):
        sched = Scheduler.__new__(Scheduler)
        sched.chunked_prefill_size = 8192
        sched.page_size = 128
        sched.is_mixed_chunk = False
        sched.disaggregation_mode = DisaggregationMode.NULL
        sched.require_mlp_sync = False
        sched.max_running_requests = 64
        sched.chunked_reqs = []
        sched._tpu_prefill_delay_steps = 0
        sched._tpu_prefill_drain_grace_steps = 0

        with patch("sglang.srt.managers.scheduler.current_platform") as mock_plat:
            mock_plat.is_tpu.return_value = True

            # Low concurrency (GSM8K threads=32): zero delay.
            run_32 = SimpleNamespace(
                reqs=[_make_fake_req(f"d{i}", [1]) for i in range(32)],
                is_empty=lambda: False,
                is_prefill_only=False,
            )
            sched.waiting_queue = [_make_fake_req("q0", [1] * 7400)]
            assert sched._should_defer_underfilled_prefill(run_32) is False

            # Saturated c=64 (running=63 + 1 queued 7400-token req < 8064): defers up to cap=5.
            run_63 = SimpleNamespace(
                reqs=[_make_fake_req(f"d{i}", [1]) for i in range(63)],
                is_empty=lambda: False,
                is_prefill_only=False,
            )
            for _ in range(5):
                assert sched._should_defer_underfilled_prefill(run_63) is True
            # Step 6 hits max_delay=5 and flushes!
            assert sched._should_defer_underfilled_prefill(run_63) is False

            # Second request arrives -> pending = 14800 >= 8064 -> fires immediately!
            sched.waiting_queue = [
                _make_fake_req("q0", [1] * 7400),
                _make_fake_req("q1", [1] * 7400),
            ]
            run_62 = SimpleNamespace(
                reqs=[_make_fake_req(f"d{i}", [1]) for i in range(62)],
                is_empty=lambda: False,
                is_prefill_only=False,
            )
            assert sched._should_defer_underfilled_prefill(run_62) is False

            # Drain grace (running=62 + 1 queued = 63 == max_reqs - 1): 3 grace steps, then flush!
            sched.waiting_queue = [_make_fake_req("q_last", [1] * 7400)]
            assert sched._should_defer_underfilled_prefill(run_62) is True
            assert sched._should_defer_underfilled_prefill(run_62) is True
            assert sched._should_defer_underfilled_prefill(run_62) is True
            assert sched._should_defer_underfilled_prefill(run_62) is False

            # 1-token prefill with piggyback=1 never delays!
            sched.waiting_queue = [_make_fake_req("q_1tok", [42])]
            assert sched._should_defer_underfilled_prefill(run_63) is False

            # chunk16k pair-packing: defers 1x 7400 (< 8320), fires immediately on 2x 7400 (14800 >= 8320)!
            sched.chunked_prefill_size = 16384
            sched.waiting_queue = [_make_fake_req("q16_0", [1] * 7400)]
            assert sched._should_defer_underfilled_prefill(run_63) is True
            sched.waiting_queue = [
                _make_fake_req("q16_0", [1] * 7400),
                _make_fake_req("q16_1", [1] * 7400),
            ]
            assert sched._should_defer_underfilled_prefill(run_62) is False


def test_eager_filter_running_batch_and_d1_page_table_version():
    # 1) ReqToTokenPool.write(bump_page_table=False) preserves _tpu_page_table_version
    #    on intra-page decode writes, while SWA clears bump _tpu_swa_map_version.
    pool = ReqToTokenPool(
        size=8, max_context_len=512, device="cpu", enable_memory_saver=False
    )
    v0 = pool.req_to_token._tpu_page_table_version
    pool.write((1, 1), torch.tensor(129, dtype=torch.int32), bump_page_table=False)
    assert pool.req_to_token._tpu_page_table_version == v0
    pool.write((1, 128), torch.tensor(256, dtype=torch.int32), bump_page_table=True)
    assert pool.req_to_token._tpu_page_table_version == v0 + 1

    swa_alloc = SWATokenToKVPoolAllocator.__new__(SWATokenToKVPoolAllocator)
    swa_alloc.full_to_swa_index_mapping = torch.zeros(1025, dtype=torch.int64)
    swa_alloc._swa_req_ring = False
    swa_alloc.page_size = 128
    swa_alloc.free_group = []
    swa_alloc.swa_free_group = []
    swa_alloc.swa_attn_allocator = MagicMock()
    swa_alloc.full_attn_allocator = MagicMock()
    s0 = getattr(swa_alloc.full_to_swa_index_mapping, "_tpu_swa_map_version", 0)
    swa_alloc.clear_full_to_swa_mapping(torch.tensor([128, 129], dtype=torch.int64))
    s1 = swa_alloc.full_to_swa_index_mapping._tpu_swa_map_version
    assert s1 == s0 + 1
    swa_alloc.clear()
    assert swa_alloc.full_to_swa_index_mapping._tpu_swa_map_version == s1 + 1


def test_get_next_batch_to_run_eager_filters_before_prefill_admission():
    sched = Scheduler.__new__(Scheduler)
    sched.scheduler_stage_metrics = None
    sched.process_pending_chunked_abort = lambda: None
    sched._process_hicache_events = lambda: None
    sched.enable_hisparse = False
    sched.dllm_config = None
    sched.chunked_reqs = []
    sched.prefill_decode_interval = 0
    sched._prefill_decode_interval_remaining = 0
    sched._tpu_prefill_delay_steps = 0
    sched._tpu_prefill_drain_grace_steps = 0
    sched.require_mlp_sync = False
    sched.spec_algorithm = SpeculativeAlgorithm.NONE
    sched.enable_fpm = False
    sched.kv_free_fence = None
    sched._negotiate_prefill_delayer_while_deferring = lambda: None
    sched.dp_attn_adapter = SimpleNamespace(
        maybe_prepare_mlp_sync_batch=lambda b, need_sync=False: b,
        maybe_convert_decode_to_extend=lambda b: b,
    )
    sched.ngram_embedding_manager = SimpleNamespace(
        prepare_for_forward=lambda b, chunked_req=None: b
    )
    sched.update_running_batch = lambda b: b

    seen_running_bs: list[int] = []

    def _fake_get_prefill(rb):
        seen_running_bs.append(len(rb.reqs))
        return SimpleNamespace(batch_to_run=None, running_batch=rb)

    sched.get_new_batch_prefill = _fake_get_prefill

    with (
        patch("sglang.srt.managers.scheduler.current_platform") as mock_plat,
        patch("sglang.srt.managers.scheduler.set_schedule_time_batch"),
    ):
        mock_plat.is_tpu.return_value = True

        # Upstream PR #44351 filters finished requests from running_batch before every
        # prefill admission (and KVFreeFence protects in-flight pages on TPU).
        r_live = _make_fake_req("live", [1], finished=False)
        r_done = _make_fake_req("done", [2], finished=True)
        rb0 = _make_fake_batch(
            [r_live, r_done],
            forward_mode=ForwardMode.DECODE,
            pool_indices=[1, 2],
            seq_lens=[5, 5],
            out_cache_loc=[10, 20],
        )
        rb0.batch_is_full = True
        sched.get_next_batch_to_run(rb0, last_batch=None)
        assert seen_running_bs[-1] == 1
        assert rb0.batch_is_full is False

        with _temp_env(SGLANG_TPU_EAGER_FILTER_RUNNING_BATCH="1"):
            rb1 = _make_fake_batch(
                [r_live, r_done],
                forward_mode=ForwardMode.DECODE,
                pool_indices=[1, 2],
                seq_lens=[5, 5],
                out_cache_loc=[10, 20],
            )
            rb1.batch_is_full = True
            sched.get_next_batch_to_run(rb1, last_batch=None)
            assert seen_running_bs[-1] == 1
            assert rb1.batch_is_full is False

            sched.kv_free_fence = object()
            rb2 = _make_fake_batch(
                [r_live, r_done],
                forward_mode=ForwardMode.DECODE,
                pool_indices=[1, 2],
                seq_lens=[5, 5],
                out_cache_loc=[10, 20],
            )
            rb2.batch_is_full = True
            sched.get_next_batch_to_run(rb2, last_batch=None)
            assert seen_running_bs[-1] == 1
            assert rb2.batch_is_full is False


def test_mixed_chunk_skips_mix_running_indices_record_stream_on_tpu():
    """Mixed-chunk resolve_forward_inputs must not call record_stream on TPU tensors."""
    from sglang.srt.managers import overlap_utils

    class _FakeIdxTensor:
        def __init__(self, dev_type: str):
            self.device = SimpleNamespace(type=dev_type)
            self.record_stream_calls = 0

        def record_stream(self, stream):
            self.record_stream_calls += 1
            raise RuntimeError("operator 'aten::record_stream' is not implemented for TPU")

    class _FakeFutureMap:
        def __init__(self):
            self.spec_algo = SpeculativeAlgorithm.NONE
            self.output_tokens_buf = {
                # Indexed cleanly by FakeIdxTensor via __getitem__ hook below.
            }

        def takes_deferred_relay(self, batch):
            return True

    class _FakeTokenBuf:
        def __getitem__(self, idx):
            return torch.tensor([101, 102], dtype=torch.int64)

    fm = _FakeFutureMap()
    fm.output_tokens_buf = _FakeTokenBuf()

    idx_tpu = _FakeIdxTensor("xla")
    batch = SimpleNamespace(
        device="tpu",
        spec_algorithm=SpeculativeAlgorithm.NONE,
        enable_overlap=True,
        multimodal_inputs=[],
        prefill_input_ids_cpu=torch.tensor([1, 2], dtype=torch.int64),
        mix_running_indices=idx_tpu,
        input_ids=None,
    )
    with (
        patch.object(overlap_utils, "_is_tpu", True),
        patch.object(
            overlap_utils,
            "_stage_prefill_tokens",
            return_value=torch.tensor([1, 2], dtype=torch.int64),
        ),
    ):
        overlap_utils.resolve_forward_inputs(batch, fm)

    assert idx_tpu.record_stream_calls == 0
    assert batch.mix_running_indices is None
    assert batch.input_ids.tolist() == [1, 2, 101, 102]

    # Non-TPU device tensors still invoke record_stream.
    idx_cuda = _FakeIdxTensor("cuda")
    batch_cuda = SimpleNamespace(
        device="cuda",
        spec_algorithm=SpeculativeAlgorithm.NONE,
        enable_overlap=True,
        multimodal_inputs=[],
        prefill_input_ids_cpu=torch.tensor([1, 2], dtype=torch.int64),
        mix_running_indices=idx_cuda,
        input_ids=None,
    )
    with (
        patch.object(overlap_utils, "_is_tpu", False),
        patch.object(
            overlap_utils,
            "_stage_prefill_tokens",
            return_value=torch.tensor([1, 2], dtype=torch.int64),
        ),
        patch.object(
            overlap_utils.torch,
            "get_device_module",
            return_value=SimpleNamespace(current_stream=lambda: "stream0"),
        ),
    ):
        try:
            overlap_utils.resolve_forward_inputs(batch_cuda, fm)
        except RuntimeError:
            pass
    assert idx_cuda.record_stream_calls == 1


def test_w40_chunked_fast_encode_parity_and_guards():
    """Verify w40 single-prompt parallel fast encode matches unchunked encode bit-for-bit."""
    import asyncio
    import os
    from concurrent.futures import ThreadPoolExecutor

    from tokenizers import AddedToken, Regex, Tokenizer, decoders, models, pre_tokenizers, processors
    from tokenizers.normalizers import NFC
    from transformers import PreTrainedTokenizerFast

    from sglang.srt.managers import tokenizer_manager as tm_mod

    llama3_regex = (
        r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*"
        r"[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|"
        r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+"
        r"[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|"
        r"\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
    )

    def _build_fast_tok(
        *,
        add_bos: bool = True,
        add_prefix_space: bool = False,
        with_normalizer: bool = False,
        space_added_token: bool = False,
    ) -> PreTrainedTokenizerFast:
        from tokenizers.pre_tokenizers import ByteLevel as BL

        vocab = {
            "<|begin_of_text|>": 0,
            "<|eot_id|>": 1,
            "<unk>": 2,
            "\u0120": 3,
            "\u010a": 4,
        }
        for c in range(32, 127):
            ch = chr(c)
            if ch not in vocab:
                vocab[ch] = len(vocab)
        merges = []
        for a, b in [
            ("t", "h"),
            ("h", "e"),
            ("th", "e"),
            ("\u0120", "t"),
            ("\u0120t", "he"),
            ("c", "a"),
            ("ca", "n"),
            ("'", "t"),
            ("1", "2"),
            ("12", "3"),
            ("f", "o"),
            ("o", "x"),
            ("fo", "x"),
            ("\u0120", "f"),
            ("\u0120f", "ox"),
        ]:
            merged = a + b
            if merged not in vocab:
                vocab[merged] = len(vocab)
            merges.append((a, b))

        raw_tok = Tokenizer(models.BPE(vocab=vocab, merges=merges, unk_token="<unk>"))
        if with_normalizer:
            raw_tok.normalizer = NFC()
        raw_tok.pre_tokenizer = pre_tokenizers.Sequence(
            [
                pre_tokenizers.Split(Regex(llama3_regex), behavior="isolated", invert=False),
                BL(add_prefix_space=add_prefix_space, use_regex=False),
            ]
        )
        raw_tok.decoder = decoders.ByteLevel()
        if add_bos:
            raw_tok.post_processor = processors.TemplateProcessing(
                single="<|begin_of_text|>:0 $A:0",
                pair="<|begin_of_text|>:0 $A:0 <|begin_of_text|>:1 $B:1",
                special_tokens=[("<|begin_of_text|>", 0)],
            )
        raw_tok.add_special_tokens(
            [
                AddedToken("<|begin_of_text|>", special=True),
                AddedToken("<|eot_id|>", special=True),
            ]
        )
        if space_added_token:
            raw_tok.add_tokens([AddedToken("foo bar", special=False)])
        return PreTrainedTokenizerFast(tokenizer_object=raw_tok, bos_token="<|begin_of_text|>")

    tok = _build_fast_tok(add_bos=True)
    tok_no_bos = _build_fast_tok(add_bos=False)

    # Guard rejections
    assert tm_mod._get_chunk_encode_affixes(
        _build_fast_tok(add_prefix_space=True),
        _build_fast_tok(add_prefix_space=True)._tokenizer.encode_batch_fast,
    ) is None
    assert tm_mod._get_chunk_encode_affixes(
        _build_fast_tok(with_normalizer=True),
        _build_fast_tok(with_normalizer=True)._tokenizer.encode_batch_fast,
    ) is None
    assert tm_mod._get_chunk_encode_affixes(
        _build_fast_tok(space_added_token=True),
        _build_fast_tok(space_added_token=True)._tokenizer.encode_batch_fast,
    ) is None

    # Splitter edge cases
    assert tm_mod._split_text_for_parallel_encode("short text") is None
    assert tm_mod._split_text_for_parallel_encode("123 456 " * 5000) is None
    assert tm_mod._split_text_for_parallel_encode("a" * 40000) is None

    sample = (
        "The quick brown fox can't jump over 12345 lazy dogs in alpha beta! "
        "<|eot_id|> Next line:\nCamelCaseWord won't break 987654 end.\n"
    ) * 600
    chunks = tm_mod._split_text_for_parallel_encode(sample)
    assert chunks is not None and len(chunks) >= 4
    assert "".join(chunks) == sample

    # Parity under TOKENIZERS_PARALLELISM=false via async TokenizerManager._tokenize_texts
    prev_par = os.environ.get("TOKENIZERS_PARALLELISM")
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="test-tok")
    try:
        for test_tok, exp_prefix in ((tok, [0]), (tok_no_bos, [])):
            encode_fast = tm_mod._get_fast_encode_batch_fn(test_tok, [sample])
            assert encode_fast is not None
            assert tm_mod._get_chunk_encode_affixes(test_tok, encode_fast) == (
                exp_prefix,
                [],
            )

            mgr = tm_mod.TokenizerManager.__new__(tm_mod.TokenizerManager)
            mgr.tokenizer = test_tok
            mgr.async_dynamic_batch_tokenizer = None
            mgr.model_config = SimpleNamespace(
                is_embedding_gemma=False, hf_config=None
            )
            mgr._detect_input_format = lambda texts, is_ce: tm_mod.InputFormat.SINGLE_STRING
            mgr._prepare_tokenizer_input = lambda texts, fmt: [texts]
            mgr._extract_tokenizer_results = lambda ids, tti, fmt, bs: (ids[0], None)

            with patch.object(tm_mod, "_get_tokenize_pool", return_value=pool):

                async def _run_both():
                    return await asyncio.gather(
                        mgr._tokenize_texts(sample, False, return_array=True),
                        mgr._tokenize_texts(sample, False, return_array=False),
                    )

                (ids_arr, _), (ids_list, _) = asyncio.run(_run_both())

            ref = test_tok.encode(sample, add_special_tokens=True)
            assert list(ids_arr) == ref
            assert ids_list == ref
    finally:
        pool.shutdown(wait=True)
        if prev_par is None:
            os.environ.pop("TOKENIZERS_PARALLELISM", None)
        else:
            os.environ["TOKENIZERS_PARALLELISM"] = prev_par


def test_w41_swa_group_pages_incremental_decode_patch():
    """Verify CACHE_DECODE_PAGE_TABLE defaults True and patches _swa_group_pages incrementally."""
    import numpy as np
    from sglang.srt.layers.attention.base_attn_backend import ForwardMode
    from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
    from sglang_tpu.attention_pallas_rpa_base import BaseTpuPallasRpaAttnBackend
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.host_metadata_cache import HostMetadataCache

    assert tpu_envs.SGLANG_TPU_RPA_CACHE_DECODE_PAGE_TABLE.get() is True

    bs, page_size, pps = 16, 512, 36  # pps * page_size = 18432 > 16384 for shared_dist
    pool = ReqToTokenPool(
        size=bs,
        max_context_len=pps * page_size,
        device="tpu",
        enable_memory_saver=False,
    )
    num_full_pages = 256
    full_to_swa = torch.zeros(num_full_pages * page_size, dtype=torch.int64)
    for fp in range(1, num_full_pages):
        sp = (fp * 3 + 5) % num_full_pages
        full_to_swa[fp * page_size : (fp + 1) * page_size] = torch.arange(
            sp * page_size, (sp + 1) * page_size
        )

    swa_group_pages = torch.stack(
        [
            torch.arange(num_full_pages, dtype=torch.int32) + 1000,
            torch.arange(num_full_pages, dtype=torch.int32) + 2000,
            torch.arange(num_full_pages, dtype=torch.int32) + 3000,
        ],
        dim=0,
    )

    def _make_be():
        be = object.__new__(BaseTpuPallasRpaAttnBackend)
        be._dcp = 1
        be._page_stride = page_size
        be._host_page_cols = None
        be._is_hybrid_swa = True
        be._swa_group_pages = swa_group_pages
        be._host_metadata_cache = HostMetadataCache()
        be._distribution_cache = {}
        be._is_extend_including_draft = lambda mode: mode.is_extend(
            include_draft_extend_v2=True
        )
        be.supports_shared_decode_batch = lambda b: b >= 16
        be.shared_decode_group_size = lambda b: 16
        be.token_to_kv_pool = SimpleNamespace(full_to_swa_index_mapping=full_to_swa)
        return be

    fast_be = _make_be()
    ref_be = _make_be()

    req_rows = torch.arange(bs, dtype=torch.int32)
    # Shared 32-page prefix across all 16 sequences
    for p in range(32):
        locs = torch.full((bs,), p * page_size, dtype=torch.int32)
        vals = torch.full((bs,), (p + 1) * page_size, dtype=torch.int32)
        pool.write((req_rows, locs), vals, bump_page_table=False)

    dist = torch.tensor([bs, bs, bs], dtype=torch.int32)

    def _fb(lens):
        t = torch.tensor(lens, dtype=torch.int64)
        return SimpleNamespace(
            forward_mode=ForwardMode.DECODE,
            spec_info=None,
            seq_lens=t,
            seq_lens_cpu=t,
            req_pool_indices_cpu=req_rows,
        )

    dev = torch.device("cpu")
    lens1 = [32 * page_size + 10] * bs
    m1 = fast_be._build_metadata_host(
        _fb(lens1), page_size, dev, bs, pool.req_to_token, pps, dist, bs
    )
    assert m1.swa_group_page_indices is not None
    assert m1.full_decode_distribution is not None

    # Step 2: identical version & rows -> O(1) cache hit
    lens2 = [32 * page_size + 11] * bs
    m2 = fast_be._build_metadata_host(
        _fb(lens2), page_size, dev, bs, pool.req_to_token, pps, dist, bs
    )
    assert m2.page_indices is m1.page_indices
    assert m2.swa_group_page_indices is m1.swa_group_page_indices

    # Step 3: subset of rows (0 and 5) cross a page boundary and _take_group_pages updates _swa_group_pages
    locs_all = torch.full((bs,), 32 * page_size + 12, dtype=torch.int32)
    vals_all = torch.zeros((bs,), dtype=torch.int32)
    new_full_pages = {0: 120, 5: 121}
    for r, fp in new_full_pages.items():
        locs_all[r] = 32 * page_size
        vals_all[r] = fp * page_size
        sp = int(full_to_swa[fp * page_size].item()) // page_size
        swa_group_pages[:, sp] = torch.tensor([400 + fp, 500 + fp, 600 + fp], dtype=torch.int32)
    pool.write((req_rows, locs_all), vals_all, bump_page_table=True, is_decode_step=True)

    lens3 = [32 * page_size + 12] * bs
    lens3[0] = 33 * page_size + 1
    lens3[5] = 33 * page_size + 1

    # Verify incremental patch is used (NO full req_to_token.numpy() copy)
    orig_ascontig = np.ascontiguousarray
    ascontig_shapes = []

    def _spy_ascontig(arr, *args, **kwargs):
        ascontig_shapes.append(getattr(arr, "shape", None))
        return orig_ascontig(arr, *args, **kwargs)

    with patch("numpy.ascontiguousarray", side_effect=_spy_ascontig):
        m3 = fast_be._build_metadata_host(
            _fb(lens3), page_size, dev, bs, pool.req_to_token, pps, dist, bs
        )
    assert (bs, pps) not in ascontig_shapes

    prev_env = os.environ.get("SGLANG_TPU_RPA_CACHE_DECODE_PAGE_TABLE")
    os.environ["SGLANG_TPU_RPA_CACHE_DECODE_PAGE_TABLE"] = "0"
    try:
        assert tpu_envs.SGLANG_TPU_RPA_CACHE_DECODE_PAGE_TABLE.get() is False
        m_ref = ref_be._build_metadata_host(
            _fb(lens3), page_size, dev, bs, pool.req_to_token, pps, dist, bs
        )
    finally:
        if prev_env is None:
            os.environ.pop("SGLANG_TPU_RPA_CACHE_DECODE_PAGE_TABLE", None)
        else:
            os.environ["SGLANG_TPU_RPA_CACHE_DECODE_PAGE_TABLE"] = prev_env

    torch.testing.assert_close(m3.page_indices, m_ref.page_indices)
    torch.testing.assert_close(m3.swa_page_indices, m_ref.swa_page_indices)
    torch.testing.assert_close(m3.swa_group_page_indices, m_ref.swa_group_page_indices)
    torch.testing.assert_close(m3.full_decode_distribution, m_ref.full_decode_distribution)


def test_w41_multi_tokenizer_router_raw_passthrough():
    """Verify MultiTokenizerRouter forwards tagged data frames without msgpack decode+re-encode."""
    from array import array
    import zmq
    import zmq.asyncio
    from sglang.srt.managers import io_struct, multi_tokenizer_mixin as mtm
    from sglang.srt.sampling.sampling_params import SamplingParams

    tok_req = io_struct.TokenizedGenerateReqInput(
        rid="rid-w41",
        input_text=None,
        input_ids=array("q", range(4096)),
        input_embeds=None,
        mm_inputs=None,
        token_type_ids=None,
        sampling_params=SamplingParams(max_new_tokens=1),
        return_logprob=False,
        logprob_start_len=-1,
        top_logprobs_num=0,
        token_ids_logprob=None,
        stream=False,
        http_worker_ipc="inproc://w41-test-worker",
    )
    reg_req = io_struct.TokenizerWorkerRegistrationReq(
        worker_ipc_name="inproc://w41-test-worker"
    )
    pause_req = io_struct.PauseGenerationReqInput()
    cont_req = io_struct.ContinueGenerationReqInput()
    pw = io_struct.PickleWrapper(data=b"abc")

    assert mtm._extract_msgpack_struct_tag(io_struct.msgpack_encode(tok_req)) == b"TokenizedGenerateReqInput"
    assert mtm._extract_msgpack_struct_tag(io_struct.msgpack_encode(reg_req)) == b"TokenizerWorkerRegistrationReq"
    assert mtm._extract_msgpack_struct_tag(io_struct.msgpack_encode(pause_req)) == b"PauseGenerationReqInput"
    assert mtm._extract_msgpack_struct_tag(io_struct.msgpack_encode(cont_req)) == b"ContinueGenerationReqInput"
    assert mtm._extract_msgpack_struct_tag(io_struct.msgpack_encode(pw)) == b"PickleWrapper"
    # Synthetic array16 + str8 frame header
    long_tag = b"X" * 40
    arr16_frame = b"\xdc\x00\x02\xd9" + bytes([len(long_tag)]) + long_tag + b"\x00"
    assert mtm._extract_msgpack_struct_tag(arr16_frame) == long_tag
    assert mtm._extract_msgpack_struct_tag(b"") is None
    assert mtm._extract_msgpack_struct_tag(b"\x90") is None

    if io_struct._USE_PICKLE_IPC:
        return

    async def _run_router():
        ctx = zmq.asyncio.Context()
        try:
            recv_from_worker = ctx.socket(zmq.PULL)
            recv_from_worker.bind("inproc://w41-r-in")
            worker_push = ctx.socket(zmq.PUSH)
            worker_push.connect("inproc://w41-r-in")

            send_to_sched = ctx.socket(zmq.PUSH)
            send_to_sched.bind("inproc://w41-r-out")
            sched_pull = ctx.socket(zmq.PULL)
            sched_pull.connect("inproc://w41-r-out")

            sent_broadcasts = []
            router = object.__new__(mtm.MultiTokenizerRouter)
            router.receive_from_worker = recv_from_worker
            router.send_to_scheduler = send_to_sched
            router.all_worker_ipcs = set()
            router.socket_mapping = SimpleNamespace(
                send_output=lambda ipc, obj: sent_broadcasts.append((ipc, obj))
            )

            decode_calls = []
            orig_decode = io_struct.msgpack_decode

            def _spy_decode(data):
                obj = orig_decode(data)
                decode_calls.append(type(obj).__name__)
                return obj

            task = asyncio.create_task(router.router_worker_obj())
            try:
                with patch.object(io_struct, "msgpack_decode", side_effect=_spy_decode):
                    await io_struct.async_sock_send(worker_push, reg_req)
                    await io_struct.async_sock_send(worker_push, tok_req)
                    await io_struct.async_sock_send(worker_push, pause_req)

                    raw1 = await asyncio.wait_for(sched_pull.recv(), timeout=2.0)
                    raw2 = await asyncio.wait_for(sched_pull.recv(), timeout=2.0)
            finally:
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
                for s in (recv_from_worker, worker_push, send_to_sched, sched_pull):
                    s.close(linger=0)

            assert "TokenizedGenerateReqInput" not in decode_calls
            assert decode_calls == [
                "TokenizerWorkerRegistrationReq",
                "PauseGenerationReqInput",
            ]
            assert "inproc://w41-test-worker" in router.all_worker_ipcs
            assert len(sent_broadcasts) == 1
            assert sent_broadcasts[0][0] == "inproc://w41-test-worker"
            assert sent_broadcasts[0][1].is_pause is True

            decoded_tok = orig_decode(raw1)
            assert isinstance(decoded_tok, io_struct.TokenizedGenerateReqInput)
            assert decoded_tok.rid == "rid-w41"
            assert list(decoded_tok.input_ids) == list(range(4096))
            assert isinstance(orig_decode(raw2), io_struct.PauseGenerationReqInput)
        finally:
            ctx.term()

    asyncio.run(_run_router())


def test_w41_continuous_decode_burst_full_batch_and_zero_underfill():
    """Verify ST>1 decode bursts run when full (even with waiting/transfer/prealloc queued)
    and yield immediately when a slot opens with pending requests (zero underfill)."""
    from sglang.srt.layers.attention.base_attn_backend import ForwardMode
    from sglang.srt.managers.scheduler import Scheduler

    def _make_req(finishing=False):
        return SimpleNamespace(
            beam_group=None,
            grammar=None,
            return_sampling_mask=False,
            to_finish=None,
            finished=lambda: False,
            _tpu_piggybacked_prefill=False,
            inflight_steps=1 if finishing else 0,
            next_output_finishes_by_length=lambda: finishing,
        )

    def _make_sched(reqs, *, max_reqs=4, batch_is_full=True, waiting=0, prealloc=0, transfer=0, retracted=0):
        sched = object.__new__(Scheduler)
        sched._num_continuous_decode_steps = 4
        sched.is_generation = True
        sched.gracefully_exit = False
        sched.pause_state = SimpleNamespace(paused=False)
        sched.spec_algorithm = SimpleNamespace(is_none=lambda: True)
        sched.require_mlp_sync = False
        sched.dllm_config = None
        sched.enable_hisparse = False
        sched.uocr_runtime = None
        sched.decode_offload_manager = None
        sched.chunked_reqs = []
        sched.max_running_requests = max_reqs
        sched.enable_skip_finishing_decode = True
        sched.waiting_queue = [object()] * waiting
        sched.disagg_decode_prealloc_queue = SimpleNamespace(
            queue=[object()] * prealloc,
            retracted_queue=[object()] * retracted,
        )
        sched.disagg_decode_transfer_queue = SimpleNamespace(queue=[object()] * transfer)

        rb = SimpleNamespace(
            reqs=list(reqs),
            batch_is_full=batch_is_full,
            forward_mode=ForwardMode.DECODE,
            is_prefill_only=False,
            has_grammar=False,
            is_empty=lambda: len(rb.reqs) == 0,
            sampling_info=None,
            check_decode_mem=lambda: True,
            prepare_for_decode=lambda: None,
        )

        def _filter(reqs_to_exclude=()):
            excl = set(map(id, reqs_to_exclude))
            rb.reqs = [r for r in rb.reqs if id(r) not in excl]

        rb.filter_batch = _filter
        sched.running_batch = rb
        sched.new_token_ratio_tracker = SimpleNamespace(decay_step=lambda: None)
        sched.ngram_embedding_manager = SimpleNamespace(
            prepare_for_forward=lambda b, chunked_req=None: b
        )
        return sched, rb

    # 1. Disagg 1P1D full batch (4/4) with prealloc=2, transfer=3, waiting=1: MUST burst!
    sched, rb = _make_sched([_make_req() for _ in range(4)], prealloc=2, transfer=3, waiting=1)
    with patch("sglang.srt.managers.scheduler.get_parallel", return_value=SimpleNamespace(pp_size=1)), \
         patch("sglang.srt.managers.scheduler.get_exec", return_value=SimpleNamespace(mamba=SimpleNamespace(enable_mamba_extra_buffer=False))):
        assert sched._can_continue_decode_burst(rb, 1, is_disagg_decode=True) is True
        # Retracted queue ALWAYS breaks burst!
        sched.disagg_decode_prealloc_queue.retracted_queue = [object()]
        assert sched._can_continue_decode_burst(rb, 1, is_disagg_decode=True) is False
        sched.disagg_decode_prealloc_queue.retracted_queue = []
        # Underfilled batch (3/4) with queued transfer/prealloc/waiting breaks burst!
        rb.reqs.pop()
        assert sched._can_continue_decode_burst(rb, 1, is_disagg_decode=True) is False

        # 2. Unified full batch (batch_is_full=True or 4/4) with waiting=2: MUST burst!
        sched_u, rb_u = _make_sched([_make_req() for _ in range(4)], batch_is_full=True, waiting=2)
        assert sched_u._can_continue_decode_burst(rb_u, 1, is_disagg_decode=False) is True
        # Unified with free slot + waiting=2 breaks burst!
        sched_u2, rb_u2 = _make_sched([_make_req() for _ in range(3)], batch_is_full=False, waiting=2)
        assert sched_u2._can_continue_decode_burst(rb_u2, 1, is_disagg_decode=False) is False

        # 3. Zero-underfill on finishing req: when 1 of 4 reqs finishes in-flight and waiting>0,
        # _next_continuous_decode_batch filters it and immediately returns None to refill slot!
        sched_f, rb_f = _make_sched(
            [_make_req(), _make_req(), _make_req(), _make_req(finishing=True)],
            waiting=1,
        )
        assert sched_f._next_continuous_decode_batch(rb_f, is_disagg_decode=True) is None
        assert len(rb_f.reqs) == 3

        # 4. If waiting/prealloc/transfer are all empty when 1 finishes, burst proceeds with remaining 3!
        sched_f2, rb_f2 = _make_sched(
            [_make_req(), _make_req(), _make_req(), _make_req(finishing=True)],
            waiting=0, prealloc=0, transfer=0,
        )
        assert sched_f2._next_continuous_decode_batch(rb_f2, is_disagg_decode=True) is rb_f2
        assert len(rb_f2.reqs) == 3


def test_w42_refresh_fill_ids_and_zero_slice_extend_flatten():
    """Verify zero-copy refresh_fill_ids aliasing, un-aliasing on append, and zero-slice extend flatten."""
    from array import array
    from sglang.srt.managers.schedule_batch import Req
    from sglang.srt.utils.common import flatten_arrays_to_pinned_cpu

    origin = array("q", range(100, 100 + 32768))
    req = Req.__new__(Req)
    req.origin_input_ids = origin
    req.output_ids = array("q")
    req.full_untruncated_fill_ids = array("q")
    req.prefix_len = 0
    req.extend_end = 16384

    # 1. Fresh prefill (empty output_ids) aliases origin without copying 32K ints.
    req.refresh_fill_ids()
    assert req.full_untruncated_fill_ids is origin

    # 2. Zero-copy view for prepare_for_extend slices across chunks cleanly.
    v0 = req.get_extend_input_ids_view()
    assert isinstance(v0, memoryview)
    t0 = flatten_arrays_to_pinned_cpu([v0], pin=False)
    assert t0.dtype == torch.int64 and t0.shape == (16384,)
    assert t0[0].item() == 100 and t0[-1].item() == 100 + 16383

    req.prefix_len = 16384
    req.extend_end = 32768
    v1 = req.get_extend_input_ids_view()
    assert isinstance(v1, memoryview)
    t1 = flatten_arrays_to_pinned_cpu([v1], pin=False)
    assert t1[0].item() == 100 + 16384 and t1[-1].item() == 100 + 32767

    # Empty view fast path
    req.prefix_len = 32768
    t_empty = flatten_arrays_to_pinned_cpu([req.get_extend_input_ids_view()], pin=False)
    assert t_empty.numel() == 0 and t_empty.dtype == torch.int64

    # 3. Once decode appends output_ids, refresh_fill_ids un-aliases without mutating origin!
    req.output_ids.append(999)
    req.refresh_fill_ids()
    assert req.full_untruncated_fill_ids is not origin
    assert len(origin) == 32768 and origin[-1] == 100 + 32767
    assert len(req.full_untruncated_fill_ids) == 32769 and req.full_untruncated_fill_ids[-1] == 999

    req.output_ids.append(1000)
    req.refresh_fill_ids()
    assert len(req.full_untruncated_fill_ids) == 32770 and req.full_untruncated_fill_ids[-1] == 1000

    # 4. Overridden get_fill_ids safely falls back.
    req.get_fill_ids = lambda: array("q", [7, 8, 9])
    req.prefix_len = 1
    assert list(req.get_extend_input_ids_view()) == [8, 9]


def test_w43_parallel_chunk_array_encode_and_alloc_skip_prefix_rewrite():
    """Verify w43 parallel array('q') chunk packing, 16-worker pool cap, and O(1) prefix rewrite skip."""
    import asyncio
    from array import array
    from types import SimpleNamespace
    from unittest.mock import patch

    import sglang.srt.managers.tokenizer_manager as tm
    from sglang.srt.mem_cache.allocation import write_cache_indices

    # 1. Worker-thread array('q') chunk encoder produces exact array('q') and fast-extends.
    class _FakeEnc:
        def __init__(self, ids):
            self.ids = ids

    def _fake_encode_fast(texts, add_special_tokens=False):
        out = []
        for t in texts:
            ids = [ord(c) for c in t]
            if add_special_tokens:
                ids = [1] + ids + [2]
            out.append(_FakeEnc(ids))
        return out

    arr_chunk = tm._encode_raw_chunk_array(_fake_encode_fast, "abc")
    assert isinstance(arr_chunk, array) and arr_chunk.typecode == "q"
    assert list(arr_chunk) == [97, 98, 99]

    # 2. _get_tokenize_pool scales up to 16 workers on high-core hosts (e.g., 192 vCPU / 4 tok_workers).
    prev_pool = tm._TOKENIZE_POOL
    try:
        tm._TOKENIZE_POOL = None
        with (
            patch.object(tm.os, "cpu_count", return_value=192),
            patch.object(
                tm, "get_serving", return_value=SimpleNamespace(tokenizer_worker_num=4)
            ),
        ):
            pool = tm._get_tokenize_pool()
            assert pool._max_workers == 16
            pool.shutdown(wait=False)
    finally:
        tm._TOKENIZE_POOL = prev_pool

    # 3. End-to-end _tokenize_texts with return_array=True uses _encode_raw_chunk_array bit-exact.
    text = ("alpha beta gamma delta " * 2000).strip()
    mgr = tm.TokenizerManager.__new__(tm.TokenizerManager)
    mgr.model_config = SimpleNamespace(is_embedding_gemma=False)
    mgr.tokenizer = SimpleNamespace(eos_token_id=2, is_fast=True)
    mgr.async_dynamic_batch_tokenizer = None
    with (
        patch.object(tm, "_get_fast_encode_batch_fn", return_value=_fake_encode_fast),
        patch.object(tm, "_get_chunk_encode_affixes", return_value=([1], [2])),
    ):
        ids_out, tt_out = asyncio.run(
            mgr._tokenize_texts(text, False, return_array=True)
        )
    assert tt_out is None
    assert isinstance(ids_out, array) and ids_out.typecode == "q"
    assert list(ids_out) == _fake_encode_fast([text], add_special_tokens=True)[0].ids

    # 4. write_cache_indices skips redundant O(prefix_len) prefix rewrite when skip_prefix_write=True
    #    or prefix_len == 0, while still writing [prefix_len:seq_len] accurately.
    writes = []

    class _FakePool:
        device = "cpu"
        host_resident = True

        def __init__(self):
            self.req_to_token = torch.zeros((4, 16), dtype=torch.int32)
            self.req_to_token[1, :4] = torch.tensor([10, 11, 12, 13], dtype=torch.int32)

        def write(self, indices, values):
            writes.append((indices, values.clone()))
            self.req_to_token[indices] = values.to(torch.int32)

    pool_obj = _FakePool()
    with patch(
        "sglang.srt.mem_cache.allocation.attention_backends",
        return_value=("pallas_tpu_rpa_v3", "pallas_tpu_rpa_v3"),
    ):
        write_cache_indices(
            out_cache_loc=torch.tensor([20, 21, 30, 31, 32], dtype=torch.int32),
            req_pool_indices_tensor=torch.tensor([0, 1], dtype=torch.int64),
            req_pool_indices_cpu=torch.tensor([0, 1], dtype=torch.int64),
            prefix_lens_tensor=torch.tensor([0, 4], dtype=torch.int64),
            prefix_lens_cpu=torch.tensor([0, 4], dtype=torch.int64),
            seq_lens_tensor=torch.tensor([2, 7], dtype=torch.int64),
            seq_lens_cpu=torch.tensor([2, 7], dtype=torch.int64),
            extend_lens_tensor=torch.tensor([2, 3], dtype=torch.int64),
            extend_lens_cpu=torch.tensor([2, 3], dtype=torch.int64),
            prefix_tensors=[
                torch.empty((0,), dtype=torch.int64),
                torch.tensor([13], dtype=torch.int32),  # 1-elem tail only!
            ],
            req_to_token_pool=pool_obj,
            skip_prefix_write=[False, True],
        )

    assert len(writes) == 2
    assert writes[0][0] == (0, slice(0, 2))
    assert writes[1][0] == (1, slice(4, 7))
    assert pool_obj.req_to_token[0, :2].tolist() == [20, 21]
    assert pool_obj.req_to_token[1, :7].tolist() == [10, 11, 12, 13, 30, 31, 32]


def test_w44_async_decode_transfer_defer_and_burst_result_drain():
    """Verify TPU 1P1D defers move_transferred behind any non-empty running batch
    and _run_continuous_decode_burst drains 1 queued result per burst step."""
    from collections import deque
    from sglang.srt.disaggregation import decode as disagg_decode
    from sglang.srt.managers.scheduler import Scheduler

    fn = disagg_decode.SchedulerDisaggregationDecodeMixin._should_defer_decode_transfer

    def _make_disagg_sched(reqs, *, max_reqs=8, waiting=0, transfer=1, beam=False, n=1):
        sched = SimpleNamespace(
            disagg_decode_transfer_queue=SimpleNamespace(queue=[object()] * transfer),
            enable_hisparse=False,
            enable_priority_scheduling=False,
            last_batch=None,
            should_process_last_batch_early=lambda _b: False,
            grammar_manager=SimpleNamespace(has_waiting_grammars=lambda: False),
            req_to_token_pool=SimpleNamespace(size=max_reqs),
            max_running_requests=max_reqs,
            waiting_queue=[object()] * waiting,
            running_batch=SimpleNamespace(
                reqs=list(reqs),
                beam_tail=(object() if beam else None),
                is_empty=lambda: len(reqs) == 0,
            ),
        )
        for r in reqs:
            r.sampling_params = SimpleNamespace(n=n)
        return sched

    disagg_ok = SimpleNamespace(disaggregation_decode_host_receive_threshold=1)
    with patch.object(disagg_decode, "get_disagg", return_value=disagg_ok):
        # 1. TPU + active running batch with free slots (turnover): MUST defer!
        active_reqs = [SimpleNamespace(finished=lambda: False) for _ in range(5)]
        sched_active = _make_disagg_sched(active_reqs, max_reqs=8, waiting=0, transfer=2)
        with patch.object(disagg_decode, "_is_tpu", True):
            assert fn(sched_active) is True
        with patch.object(disagg_decode, "_is_tpu", False):
            assert fn(sched_active) is False

        # 2. TPU + empty running batch or all finished (curr_alive == 0): poll synchronously!
        with patch.object(disagg_decode, "_is_tpu", True):
            sched_empty = _make_disagg_sched([], max_reqs=8, waiting=0, transfer=2)
            assert fn(sched_empty) is False
            finished_reqs = [SimpleNamespace(finished=lambda: True) for _ in range(3)]
            sched_fin = _make_disagg_sched(finished_reqs, max_reqs=8, waiting=0, transfer=2)
            assert fn(sched_fin) is False
            # Beam / n>1 stay non-deferred for safety.
            sched_beam = _make_disagg_sched(active_reqs, beam=True)
            assert fn(sched_beam) is False

    # 3. _run_continuous_decode_burst drains len(result_queue) > 1 per step (no ST lump!).
    events = []
    sched_b = object.__new__(Scheduler)
    sched_b.result_queue = deque([("b0", "r0")])
    sched_b.kv_free_fence = SimpleNamespace(
        on_batch_formed=lambda: events.append("formed"),
        on_forward_launched=lambda r: events.append(("launched", r)),
    )
    sched_b.is_generation = True
    sched_b.last_batch = "b0"
    sched_b.invariant_checker = SimpleNamespace(run=lambda *a: None)
    sched_b.increment_scheduler_iterations = lambda: None
    sched_b._apply_war_barrier = lambda: None
    sched_b.launch_batch_sample_if_needed = lambda r, b: events.append(("sample", r))
    sched_b.process_batch_result = lambda b, r: events.append(("process", r, len(sched_b.result_queue)))

    step_idx = [0]

    def _can_cont(_b, burst_steps, **_kw):
        return burst_steps < 3

    def _next_batch(_rb, **_kw):
        step_idx[0] += 1
        tag = f"b{step_idx[0]}"
        return SimpleNamespace(copy=lambda t=tag: t)

    def _run_batch(b):
        return f"r{b.copy()[1:]}"

    sched_b._can_continue_decode_burst = _can_cont
    sched_b._next_continuous_decode_batch = _next_batch
    sched_b._flush_staging_scatters = lambda: None
    sched_b.running_batch = SimpleNamespace()
    sched_b.run_batch = _run_batch

    out_batch = Scheduler._run_continuous_decode_burst(sched_b, "b0", is_disagg_decode=True)
    assert out_batch.copy() == "b2"
    # Each burst step left result_queue at len==1 after popping the prior result!
    assert list(sched_b.result_queue) == [("b2", "r2")]
    assert events == [
        "formed", ("launched", "r1"), ("process", "r0", 1), ("sample", "r1"),
        "formed", ("launched", "r2"), ("process", "r1", 1), ("sample", "r2"),
    ]


def test_w45_disagg_decode_update_running_batch_none_guard():
    """Verify get_next_disagg_decode_batch_to_run preserves running_batch and returns
    batch_to_run=None when update_running_batch returns None (e.g. kv_full + finishing)."""
    from sglang.srt.disaggregation import decode as disagg_decode

    rb = SimpleNamespace(
        is_empty=lambda: False,
        batch_size=lambda: 2,
        filter_batch=lambda: None,
        batch_is_full=True,
    )
    sched = SimpleNamespace(
        get_new_prebuilt_batch=lambda _rb: None,
        update_running_batch=lambda _rb: None,
        dp_attn_adapter=SimpleNamespace(maybe_prepare_mlp_sync_batch=lambda ret: ret),
        scheduler_stage_metrics=None,
    )
    plan = disagg_decode.SchedulerDisaggregationDecodeMixin.get_next_disagg_decode_batch_to_run(
        sched, rb
    )
    assert plan.batch_to_run is None
    assert plan.running_batch is rb

    # Non-None non-empty path still returns the batch cleanly.
    sched.update_running_batch = lambda b: b
    with patch.object(disagg_decode, "set_schedule_time_batch"):
        plan2 = disagg_decode.SchedulerDisaggregationDecodeMixin.get_next_disagg_decode_batch_to_run(
            sched, rb
        )
    assert plan2.batch_to_run is rb
    assert plan2.running_batch is rb


def test_w47_host_padded_sampling_info_on_device_cache():
    """Verify HostPaddedSamplingInfo.on_device() caches uploaded tensors while
    host tensor identities hold and invalidates on _store_host_params()."""
    from sglang_tpu.experimental.sampling.sampling_batch_info import (
        HostPaddedSamplingInfo,
    )

    to_calls = [0]

    class _CountingTensor(torch.Tensor):
        def to(self, *args, **kwargs):
            to_calls[0] += 1
            return super().to(*args, **kwargs)

    info = HostPaddedSamplingInfo(
        temperatures=_CountingTensor(torch.ones((4, 1), dtype=torch.float32)),
        top_ps=_CountingTensor(torch.ones((4,), dtype=torch.float32)),
        top_ks=_CountingTensor(torch.ones((4,), dtype=torch.int32)),
        min_ps=_CountingTensor(torch.zeros((4,), dtype=torch.float32)),
        sampling_seed=_CountingTensor(torch.zeros((4,), dtype=torch.int64)),
        is_all_greedy=True,
        is_any_greedy=True,
        need_top_p_sampling=False,
        need_top_k_sampling=False,
        need_min_p_sampling=False,
        vocab_size=32000,
        device="cpu",
        host_pad_bs=lambda n: 4,
        real_batch_size=2,
    )
    out1 = info.on_device()
    assert to_calls[0] == 5
    out2 = info.on_device()
    assert to_calls[0] == 5
    assert out2.temperatures is out1.temperatures

    # In-place mutation of a host tensor invalidates cache via _version.
    info.temperatures.fill_(0.5)
    out2b = info.on_device()
    assert to_calls[0] == 10
    assert torch.allclose(out2b.temperatures, torch.full((4, 1), 0.5))

    # Rebinding host params via _store_host_params invalidates cache.
    info._store_host_params(
        {"temperatures": torch.full((2, 1), 0.7, dtype=torch.float32)}, 2
    )
    assert info._device_cache is None
    out3 = info.on_device()
    assert torch.allclose(out3.temperatures[:2], torch.full((2, 1), 0.7))
    assert out3.temperatures is not out1.temperatures


def test_w46_c384_cont_steps_small_turnover_defer_and_prelaunch_metadata_skip():
    """Verify small steady-state turnover (<=1/16 free slots with waiting_queue==0)
    does not break cont_steps bursts on transfer/prealloc queues, and TPU defer_prealloc
    skips redundant pre-launch publish_pending_metadata() when transfer_deferred holds."""
    from sglang.srt.disaggregation import decode as disagg_decode

    def _make_req(finishing=False):
        return SimpleNamespace(
            beam_group=None,
            grammar=None,
            return_sampling_mask=False,
            to_finish=None,
            finished=lambda: False,
            _tpu_piggybacked_prefill=False,
            inflight_steps=1 if finishing else 0,
            next_output_finishes_by_length=(lambda f=finishing: f),
        )

    def _make_sched(reqs, *, max_reqs=384, waiting=0, prealloc=0, transfer=0, retracted=0):
        sched = object.__new__(Scheduler)
        sched._num_continuous_decode_steps = 4
        sched.is_generation = True
        sched.gracefully_exit = False
        sched.pause_state = SimpleNamespace(paused=False)
        sched.spec_algorithm = SimpleNamespace(is_none=lambda: True)
        sched.require_mlp_sync = False
        sched.dllm_config = None
        sched.enable_hisparse = False
        sched.uocr_runtime = None
        sched.decode_offload_manager = None
        sched.chunked_reqs = []
        sched.max_running_requests = max_reqs
        sched.enable_skip_finishing_decode = True
        sched.waiting_queue = [object()] * waiting
        sched.disagg_decode_prealloc_queue = SimpleNamespace(
            queue=[object()] * prealloc,
            retracted_queue=[object()] * retracted,
        )
        sched.disagg_decode_transfer_queue = SimpleNamespace(queue=[object()] * transfer)
        rb = SimpleNamespace(
            reqs=list(reqs),
            batch_is_full=False,
            forward_mode=ForwardMode.DECODE,
            is_prefill_only=False,
            has_grammar=False,
            is_empty=lambda: len(rb.reqs) == 0,
            sampling_info=None,
            check_decode_mem=lambda: True,
            prepare_for_decode=lambda: None,
        )
        rb.filter_batch = lambda reqs_to_exclude=(): setattr(
            rb, "reqs", [r for r in rb.reqs if id(r) not in set(map(id, reqs_to_exclude))]
        )
        sched.running_batch = rb
        sched.new_token_ratio_tracker = SimpleNamespace(decay_step=lambda: None)
        sched.ngram_embedding_manager = SimpleNamespace(
            prepare_for_forward=lambda b, chunked_req=None: b
        )
        return sched, rb

    with patch("sglang.srt.managers.scheduler.get_parallel", return_value=SimpleNamespace(pp_size=1)), \
         patch("sglang.srt.managers.scheduler.get_exec", return_value=SimpleNamespace(mamba=SimpleNamespace(enable_mamba_extra_buffer=False))):
        # Small turnover at c384 (383/384, waiting=0, transfer=12): stays in burst!
        s1, rb1 = _make_sched([_make_req() for _ in range(383)], max_reqs=384, waiting=0, transfer=12)
        assert s1._can_continue_decode_burst(rb1, 1, is_disagg_decode=True) is True
        # Ready waiting_queue > 0 ALWAYS breaks burst immediately!
        s1.waiting_queue = [object()]
        assert s1._can_continue_decode_burst(rb1, 1, is_disagg_decode=True) is False
        # Retracted queue ALWAYS breaks burst immediately!
        s1.waiting_queue = []
        s1.disagg_decode_prealloc_queue.retracted_queue = [object()]
        assert s1._can_continue_decode_burst(rb1, 1, is_disagg_decode=True) is False
        # Larger underfill (> 1/16 free slots = >24 of 384 -> <=359) breaks to refill!
        s2, rb2 = _make_sched([_make_req() for _ in range(359)], max_reqs=384, waiting=0, transfer=1)
        assert s2._can_continue_decode_burst(rb2, 1, is_disagg_decode=True) is False
        # Finishing req in-flight with waiting=0 at 384->383 stays in burst!
        s3, rb3 = _make_sched(
            [_make_req() for _ in range(383)] + [_make_req(finishing=True)],
            max_reqs=384,
            waiting=0,
            transfer=8,
        )
        assert s3._next_continuous_decode_batch(rb3, is_disagg_decode=True) is rb3
        assert len(rb3.reqs) == 383

    # Verify process_decode_queue skips redundant pre-launch publish_pending_metadata
    # when TPU defer_prealloc=True and _should_defer_decode_transfer() is True.
    def _run_pdq(*, is_tpu_val: bool, defer_prealloc: bool, alive: int):
        pub_meta_calls = [0]
        active_reqs = [SimpleNamespace(finished=lambda: False) for _ in range(alive)]
        sched = SimpleNamespace(
            scheduler_stage_metrics=None,
            enable_decode_hicache=False,
            tree_cache=SimpleNamespace(linker=None),
            disagg_decode_prealloc_queue=SimpleNamespace(
                publish_pending_destinations=lambda: None,
                move_resumed=lambda _wq: None,
                retracted_queue=[],
                queue=[],
            ),
            disagg_decode_transfer_queue=SimpleNamespace(
                resolve_deferred_releases=lambda: None,
                publish_pending_metadata=lambda: pub_meta_calls.__setitem__(0, pub_meta_calls[0] + 1),
                queue=[object()],
            ),
            waiting_queue=[],
            req_to_token_pool=SimpleNamespace(size=384, available_size=lambda: 10),
            max_running_requests=384,
            enable_hisparse=False,
            enable_priority_scheduling=False,
            last_batch=None,
            should_process_last_batch_early=lambda _b: False,
            grammar_manager=SimpleNamespace(has_waiting_grammars=lambda: False),
            running_batch=SimpleNamespace(
                reqs=active_reqs,
                beam_tail=None,
                is_empty=lambda: len(active_reqs) == 0,
            ),
            _move_transferred_requests=lambda: None,
            _preallocate_new_requests=lambda: None,
        )
        for r in active_reqs:
            r.sampling_params = SimpleNamespace(n=1)
        disagg_ok = SimpleNamespace(
            disaggregation_decode_enable_offload_kvcache=False,
            disaggregation_decode_polling_interval=4,
            disaggregation_decode_host_receive_threshold=1,
        )
        with patch.object(disagg_decode, "get_disagg", return_value=disagg_ok), \
             patch.object(disagg_decode, "_is_tpu", is_tpu_val):
            disagg_decode.SchedulerDisaggregationDecodeMixin.process_decode_queue(
                sched, defer_prealloc=defer_prealloc
            )
        return pub_meta_calls[0], getattr(sched, "_transfer_deferred", False)

    assert _run_pdq(is_tpu_val=True, defer_prealloc=True, alive=383) == (0, True)
    assert _run_pdq(is_tpu_val=True, defer_prealloc=True, alive=0) == (1, False)
    assert _run_pdq(is_tpu_val=False, defer_prealloc=True, alive=383) == (1, False)
    assert _run_pdq(is_tpu_val=True, defer_prealloc=False, alive=383) == (1, False)
