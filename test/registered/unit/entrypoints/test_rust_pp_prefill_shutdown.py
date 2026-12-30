"""Exercise scheduler exit after the independent Rust listeners have drained."""

import multiprocessing as mp
import sys
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch.distributed as dist

from sglang.srt.disaggregation.base.conn import KVPoll
from sglang.srt.distributed.communication_op import attn_cp_tp_broadcast_pyobj
from sglang.srt.environ import envs
from sglang.srt.managers.io_struct import ShutdownReq
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.runtime_context import get_parallel
from sglang.srt.rust_server import shutdown
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="base-a-test-cpu")


def _prefill_worker(rank, rendezvous, depth, ready):
    pp, tp = divmod(rank, 2)
    dist.init_process_group(
        "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=4,
        timeout=timedelta(seconds=15),
    )
    groups = [dist.new_group(ranks) for ranks in ([0, 1], [2, 3])]
    tp_group = SimpleNamespace(
        rank=rank,
        rank_in_group=tp,
        world_size=2,
        cpu_group=groups[pp],
        ranks=[2 * pp, 2 * pp + 1],
    )
    s = Scheduler.__new__(Scheduler)
    s.pp_group = SimpleNamespace(is_first_rank=pp == 0, is_last_rank=pp == 1)
    s.world_group = SimpleNamespace(cpu_group=dist.group.WORLD)
    s.attn_tp_cpu_group = groups[pp]
    s.attn_cp_cpu_group = dist.new_group([rank], use_local_synchronization=True)
    s.gracefully_exit = False
    s._pp_init_wave = lambda: None
    s._pp_init_stage_capacity = Mock()
    s.spec_algorithm = Mock()
    s.invariant_checker = Mock()
    s.increment_scheduler_iterations = Mock()
    s.pause_state = SimpleNamespace(may_launch=lambda: True)
    s.dp_attn_adapter = SimpleNamespace(
        maybe_prepare_mlp_sync_batch=lambda batch: batch
    )
    s.process_bootstrapped_queue = Mock()
    s.process_pending_chunked_abort = Mock()
    s.process_prefill_chunk = Mock()
    s._process_hicache_events = Mock()
    s.get_new_batch_prefill = lambda running: SimpleNamespace(
        batch_to_run=None, running_batch=running
    )
    s.on_idle = Mock()
    s._deferred_chunked_sender_aborts = []

    # Only the listener rank injects ShutdownReq. Keep real stage-to-stage
    # control messages, TP broadcast, transfer votes and release consensus.
    def ingest(**kwargs):
        if pp == 0:
            incoming = [ShutdownReq()] if tp == 0 and not s.gracefully_exit else []
            requests = attn_cp_tp_broadcast_pyobj(incoming)
        else:
            requests = s._pp_recv_pyobj_from_prev_stage()
        for req in requests:
            assert isinstance(req, ShutdownReq)
            s.handle_shutdown(req)
        return requests

    # The second replica has one slow sender. An empty schedule alone is not
    # enough to exit, and suppressing release votes permanently would strand it.
    def poll():
        if (
            rank == 3
            and s.increment_scheduler_iterations.call_count <= 2 * s.pp_loop_size
        ):
            return KVPoll.Transferring
        return KVPoll.Success

    def release(votes):
        if ("pending", 1) in votes:
            s.disagg_prefill_transfer_queue.clear()

    s.ingest_requests = ingest
    s.disagg_prefill_transfer_queue = []
    if depth:
        s.disagg_prefill_transfer_queue.append(
            SimpleNamespace(
                rid="pending",
                bootstrap_room=1,
                disagg_kv_sender=SimpleNamespace(poll=poll),
            )
        )
    s.process_disagg_prefill_transfer_queue = release

    # Local work can outlast the shared transfer. Only one rank withholds
    # its first idle vote; none of its peers may leave it behind.
    def idle():
        if s.disagg_prefill_transfer_queue:
            return False
        return rank != 1 or s.is_fully_idle.call_count > 1

    s.is_fully_idle = Mock(side_effect=idle)
    with (
        envs.SGLANG_RUST_SERVER.override(True),
        get_parallel().override(
            tp_size=2,
            pp_size=2,
            dp_size=2,
            pp_rank=pp,
            tp_rank=tp,
            attn_tp_rank=tp,
            attn_tp_size=2,
            attn_cp_size=1,
            attn_cp_rank=0,
            attn_dp_enabled=False,
            attn_dp_rank=0,
            attn_dp_size=1,
            pp_async_batch_depth=depth,
            attn_tp_group=tp_group,
            attn_cp_group=SimpleNamespace(world_size=1),
        ),
    ):
        ready.wait(timeout=20)
        s.event_loop_pp_disagg_prefill()
        assert s.gracefully_exit and not s.disagg_prefill_transfer_queue
        assert s.is_fully_idle.call_count >= 2
    dist.destroy_process_group()


def test_pp_prefill_workers_exit_after_listener_drain(tmp_path, monkeypatch):
    ctx = mp.get_context("fork")
    ready = ctx.Barrier(9)
    # One world per replica. Test both immediate and delayed release rings.
    workers = [
        ctx.Process(
            target=_prefill_worker,
            args=(rank, (tmp_path / f"world-{dp}").as_uri(), dp, ready),
        )
        for dp in range(2)
        for rank in range(4)
    ]
    monkeypatch.setattr(shutdown, "_SCHEDULER_EXIT_TIMEOUT_SECS", 4)
    for worker in workers:
        worker.start()
    try:
        ready.wait(timeout=20)
        drain = shutdown.RustServerSigtermDrain(
            workers, [], None, None, replica_listeners={}
        )
        drain._on_sigterm()
        drain.wait()
        # The controller accepts timeout SIGKILL. Check the actual exit codes.
        assert [worker.exitcode for worker in workers] == [0] * 8
    finally:
        for worker in workers:
            if worker.is_alive():
                worker.kill()
            worker.join()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
