# SPDX-License-Identifier: Apache-2.0
"""Unit tests for TPU PP result-done event reuse and PP0 empty-slot pacing."""

from __future__ import annotations

from collections import deque
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from sglang.srt.disaggregation.base.conn import KVPoll
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.test.ci.ci_register import register_cpu_ci
from sglang_tpu.hooks.pp_buffered_pacing import (
    _ForwardDoneEventProxy,
    cpu_placeholder_skip_output_result,
    note_pp_prefill_batch_collected,
    pace_pp_buffered_empty_slots,
    reuse_forward_done_event,
)
from sglang_tpu.hooks.pp_output_copy import (
    PP_BUFFERED_OUTPUTS_SENT_KEY,
    send_copied_prefill_outputs,
)

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _FakeEvent:
    def __init__(self) -> None:
        self.synced = 0
        self.recorded = 0
        self.done = False

    def synchronize(self) -> None:
        self.synced += 1

    def query(self) -> bool:
        return self.done

    def record(self, stream=None) -> None:
        self.recorded += 1


class _FakeVotes:
    def __init__(self, pp_size: int = 8) -> None:
        self.pp_size = pp_size
        self.data: dict = {}

    def __setitem__(self, key, value) -> None:
        self.data[key] = value

    def collect(self, key):
        return list(self.data.get(key, [None] * self.pp_size))


def _make_scheduler(
    *,
    is_first_rank: bool = True,
    mode: DisaggregationMode = DisaggregationMode.PREFILL,
    hands_off_after_launch: bool = True,
    batches_launched: int = 1,
    batches_collected: int = 0,
    empty_streak: int = 1,
    control_slot: int = 1,
    pp_loop_size: int = 9,
    next_mb=None,
    waiting_queue=None,
    chunked_req=None,
    bootstrap_reqs=None,
    transfer_reqs=None,
    held_aborts=None,
    votes=None,
):
    wave = SimpleNamespace(
        hands_off_after_launch=hands_off_after_launch,
        batches_launched=batches_launched,
        batches_collected=batches_collected,
        outputs_sent=0,
        empty_streak=empty_streak,
        control_slot=control_slot,
    )
    mbs = [None] * pp_loop_size
    mbs[(control_slot + 1) % pp_loop_size] = next_mb
    kv_mgr = SimpleNamespace(
        request_status={},
        check_status_pp_consensus=lambda room: KVPoll.Bootstrapping,
    )
    bootstrap_queue = SimpleNamespace(
        queue=list(bootstrap_reqs or []),
        kv_manager=kv_mgr,
        can_prefill_before_bootstrap=lambda req: False,
    )
    return SimpleNamespace(
        pp_group=SimpleNamespace(is_first_rank=is_first_rank),
        disaggregation_mode=mode,
        _pp_wave=wave,
        pp_loop_size=pp_loop_size,
        mbs=mbs,
        waiting_queue=list(waiting_queue or []),
        chunked_req=chunked_req,
        disagg_prefill_bootstrap_queue=bootstrap_queue,
        disagg_prefill_transfer_queue=list(transfer_reqs or []),
        _deferred_chunked_sender_aborts=list(held_aborts or []),
        _pp_transfer_votes=votes if votes is not None else _FakeVotes(),
        device_module=SimpleNamespace(Event=_FakeEvent),
        device="cpu",
        last_rank_comm_queue=deque(),
        _pp_output_send_deferred=lambda: True,
    )


def _parallel(attn_tp_size: int = 1, attn_cp_size: int = 1, depth: int = 1):
    return SimpleNamespace(
        attn_tp_size=attn_tp_size,
        attn_cp_size=attn_cp_size,
        pp_async_batch_depth=depth,
    )


class TestReuseForwardDoneEvent:
    def test_reuses_forward_done_without_mutating_it_on_record(self):
        forward_done = _FakeEvent()
        scheduler = _make_scheduler()
        mb_meta = SimpleNamespace(forward_done=forward_done)
        original = Mock(return_value=_FakeEvent())

        event = reuse_forward_done_event(
            original, scheduler, mb_meta, side_stream=False
        )

        assert isinstance(event, _ForwardDoneEventProxy)
        original.assert_not_called()
        event.synchronize()
        assert forward_done.synced == 1

        # A subsequent record() (sampling_mask_output D2H) uses a fresh event
        # and leaves mb_metadata.forward_done untouched.
        event.record()
        assert forward_done.recorded == 0
        event.synchronize()
        assert forward_done.synced == 1

    @pytest.mark.parametrize(
        "has_wave,mb_meta",
        [
            (False, SimpleNamespace(forward_done=_FakeEvent())),
            (True, None),
            (True, SimpleNamespace(forward_done=None)),
        ],
    )
    def test_falls_back_to_original_when_inactive(self, has_wave, mb_meta):
        scheduler = _make_scheduler()
        if not has_wave:
            scheduler._pp_wave = None
        fallback = _FakeEvent()
        original = Mock(return_value=fallback)

        event = reuse_forward_done_event(original, scheduler, mb_meta, side_stream=True)

        assert event is fallback
        original.assert_called_once_with(scheduler, mb_meta, side_stream=True)


class TestPPBufferedEmptySlotPacing:
    @pytest.mark.parametrize(
        "kwargs,parallel_kwargs",
        [
            ({"is_first_rank": False}, {}),
            ({"mode": DisaggregationMode.DECODE}, {}),
            ({"hands_off_after_launch": False}, {}),
            ({"batches_launched": 2, "batches_collected": 2}, {}),
            ({"empty_streak": 0}, {"depth": 1}),
            ({"next_mb": object()}, {}),
            ({"waiting_queue": [object()]}, {}),
            ({"chunked_req": object()}, {}),
            ({}, {"attn_tp_size": 2}),
            ({}, {"attn_cp_size": 2}),
            ({"transfer_reqs": [SimpleNamespace(pp_transfer_vote_id=None)]}, {}),
        ],
    )
    def test_skips_pacing_when_precondition_not_met(self, kwargs, parallel_kwargs):
        scheduler = _make_scheduler(**kwargs)
        original = Mock(return_value=[])
        with (
            patch(
                "sglang_tpu.hooks.pp_buffered_pacing.get_parallel",
                return_value=_parallel(**parallel_kwargs),
            ),
            patch(
                "sglang_tpu.hooks.pp_buffered_pacing.envs.SGLANG_TPU_PP_BUFFERED_EMPTY_SLOT_PACE_MS"
            ) as mock_env,
            patch("sglang_tpu.hooks.pp_buffered_pacing.time.sleep") as mock_sleep,
        ):
            mock_env.get.return_value = 200
            out = pace_pp_buffered_empty_slots(original, scheduler)

        assert out == []
        assert original.call_count == 1
        mock_sleep.assert_not_called()

    def test_disabled_when_env_zero(self):
        scheduler = _make_scheduler()
        original = Mock(return_value=[])
        with (
            patch(
                "sglang_tpu.hooks.pp_buffered_pacing.get_parallel",
                return_value=_parallel(),
            ),
            patch(
                "sglang_tpu.hooks.pp_buffered_pacing.envs.SGLANG_TPU_PP_BUFFERED_EMPTY_SLOT_PACE_MS"
            ) as mock_env,
            patch("sglang_tpu.hooks.pp_buffered_pacing.time.sleep") as mock_sleep,
        ):
            mock_env.get.return_value = 0
            pace_pp_buffered_empty_slots(original, scheduler)

        assert original.call_count == 1
        mock_sleep.assert_not_called()

    def test_wakes_immediately_on_new_request(self):
        scheduler = _make_scheduler()
        arrived = [object()]
        original = Mock(side_effect=[[], [], arrived])
        with (
            patch(
                "sglang_tpu.hooks.pp_buffered_pacing.get_parallel",
                return_value=_parallel(),
            ),
            patch(
                "sglang_tpu.hooks.pp_buffered_pacing.envs.SGLANG_TPU_PP_BUFFERED_EMPTY_SLOT_PACE_MS"
            ) as mock_env,
            patch("sglang_tpu.hooks.pp_buffered_pacing.time.sleep") as mock_sleep,
        ):
            mock_env.get.return_value = 200
            out = pace_pp_buffered_empty_slots(original, scheduler)

        assert out is arrived
        assert original.call_count == 3
        assert mock_sleep.call_count == 2

    @pytest.mark.parametrize(
        "wake_reason",
        ["last_stage_output", "bootstrap_ready", "transfer_consensus"],
    )
    def test_wakes_on_pipeline_progress(self, wake_reason):
        votes = _FakeVotes(pp_size=8)
        transfer_reqs = []
        bootstrap_reqs = []
        if wake_reason == "bootstrap_ready":
            req = SimpleNamespace(bootstrap_room=42, is_retracted=False)
            bootstrap_reqs = [req]
        elif wake_reason == "transfer_consensus":
            req = SimpleNamespace(
                pp_transfer_vote_id=7,
                disagg_kv_sender=SimpleNamespace(poll=lambda: KVPoll.Transferring),
            )
            transfer_reqs = [req]
            votes.data[7] = [0, 0, 0, 0, 0, 0, 0, None]

        scheduler = _make_scheduler(
            bootstrap_reqs=bootstrap_reqs,
            transfer_reqs=transfer_reqs,
            votes=votes,
        )
        if wake_reason == "bootstrap_ready":
            scheduler.disagg_prefill_bootstrap_queue.kv_manager.request_status[42] = (
                KVPoll.Bootstrapping
            )

        calls = {"n": 0}

        def fake_ingest(_sched):
            calls["n"] += 1
            if calls["n"] == 2:
                if wake_reason == "last_stage_output":
                    votes.data[PP_BUFFERED_OUTPUTS_SENT_KEY] = [
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        1,
                    ]
                elif wake_reason == "bootstrap_ready":
                    scheduler.disagg_prefill_bootstrap_queue.kv_manager.check_status_pp_consensus = (
                        lambda room: KVPoll.WaitingForInput
                    )
                elif wake_reason == "transfer_consensus":
                    votes.data[7] = [0] * 8
            return []

        with (
            patch(
                "sglang_tpu.hooks.pp_buffered_pacing.get_parallel",
                return_value=_parallel(),
            ),
            patch(
                "sglang_tpu.hooks.pp_buffered_pacing.envs.SGLANG_TPU_PP_BUFFERED_EMPTY_SLOT_PACE_MS"
            ) as mock_env,
            patch("sglang_tpu.hooks.pp_buffered_pacing.time.sleep") as mock_sleep,
        ):
            mock_env.get.return_value = 200
            out = pace_pp_buffered_empty_slots(fake_ingest, scheduler)

        assert out == []
        assert calls["n"] == 2
        assert mock_sleep.call_count == 1

    def test_pp7_output_send_publishes_counter_and_pp0_tracks_collected(self):
        votes = _FakeVotes(pp_size=8)
        scheduler = _make_scheduler(votes=votes)
        scheduler.mbs[0] = object()
        original = Mock(return_value=None)

        send_copied_prefill_outputs(original, scheduler, 0)
        assert scheduler._pp_wave.outputs_sent == 1
        assert votes.data[PP_BUFFERED_OUTPUTS_SENT_KEY] == 1

        note_pp_prefill_batch_collected(None, scheduler, object(), object())
        assert scheduler._pp_wave.batches_collected == 1


def test_cpu_placeholder_skip_output_result_avoids_device_tensor():
    import torch

    done_event = _FakeEvent()
    scheduler = _make_scheduler()
    scheduler.device = "tpu"
    scheduler._pp_result_done_event = Mock(return_value=done_event)
    batch = SimpleNamespace(reqs=[object(), object(), object()], spec_info=object())
    mb_metadata = SimpleNamespace(
        can_run_cuda_graph=False,
        fpm_timing=None,
        forward_launch=None,
        unified_forward_done=None,
    )
    original = Mock(side_effect=AssertionError("original should not run"))

    handle, result, d2h_event = cpu_placeholder_skip_output_result(
        original, scheduler, batch, mb_metadata
    )

    assert handle is None
    assert d2h_event is done_event
    assert result.skipped_output_comm is True
    assert batch.spec_info is None
    assert result.next_draft_input is None
    assert result.next_token_ids.device.type == "cpu"
    assert result.next_token_ids.shape == (3,)
    assert result.next_token_ids.dtype == torch.int64
    assert result.next_token_ids.tolist() == [0, 0, 0]
    original.assert_not_called()
