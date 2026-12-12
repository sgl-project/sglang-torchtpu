# SPDX-License-Identifier: Apache-2.0
"""Per-scheduler backend collaborators a platform may replace.

Shared scheduling stays in Scheduler. Each scheduler creates one extension
through ``current_platform.get_scheduler_extension_cls()``. The defaults below
reproduce what the scheduler does without a platform extension.
"""

from collections.abc import Iterator
from contextlib import nullcontext
from typing import TYPE_CHECKING, NamedTuple, Optional

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import ScheduleBatch


class PipelineTransferStatus(NamedTuple):
    """Decode transfers concluded on every pipeline stage, and the transfers
    that failed on any stage. A platform pipeline transport carries it."""

    terminal_rids: list[str]
    failed_rids: list[str]


class SchedulerExtension:
    """Backend collaborators of one scheduler, with in-tree defaults."""

    # ------------------------------------------------------------------
    # Overlap relay, result readback and KV page lifetime
    # ------------------------------------------------------------------

    def create_future_map(self, algorithm, device, req_to_token_pool, **kwargs):
        """The relay that carries a forward's sampled tokens to the next one."""
        return algorithm.create_future_map(device, req_to_token_pool, **kwargs)

    def init_result_copier(
        self,
        *,
        enable_overlap,
        forward_may_outlive_scheduling,
        disaggregation_mode,
        enable_hierarchical_cache,
    ):
        """Start a backend result copier, if the platform has one. It gets the
        inputs create_kv_free_fence gets, since what the copier copies may
        depend on whether the platform fences KV pages."""
        pass

    def copy_result_to_cpu(self, result, *, return_logprob, return_hidden_states):
        """Issue the readback of ``result`` on the platform's copier. Return
        False to leave it to the scheduler's copy stream."""
        return False

    def create_kv_free_fence(
        self,
        *,
        allocator,
        device_module,
        spec_algorithm,
        forward_may_outlive_scheduling,
        disaggregation_mode,
        enable_hierarchical_cache,
        tree_cache,
    ):
        """Return the fence that holds freed KV pages back from DMA writes, or
        None. The scheduler drives it through on_batch_formed,
        on_forward_launched and on_forward_done (retire_completed under PP)."""
        return None

    def validate_pending_results(self, spec_algorithm, num_pending):
        """Check the number of launched forwards whose results are unprocessed."""
        pass

    # ------------------------------------------------------------------
    # Startup compilation
    # ------------------------------------------------------------------

    def graph_warmup_context(self):
        """Context the scheduler captures graphs under."""
        return nullcontext()

    def precompile_spec_ops(self, *, target_runner, draft_worker, vocab_size):
        """Compile the speculative operations outside the captured graphs."""
        pass

    # ------------------------------------------------------------------
    # Prefill admission
    # ------------------------------------------------------------------

    def init_chunked_prefill(
        self, *, runner, page_size, chunked_prefill_size, world_group
    ):
        """Prepare chunked prefill admission once the model is compiled."""
        pass

    def prefill_adder_options(
        self, adder_cls, *, waiting_queue, chunked_req, mbs, last_mbs, tree_cache
    ):
        """Return the prefill adder class and its extra keyword arguments."""
        return adder_cls, {}

    def hicache_load_page_ids(self, *, disaggregation_mode, load_indices, allocator):
        """Return the ``allocator`` pages a prefill batch loads back from host
        memory, or None."""
        return None

    # ------------------------------------------------------------------
    # Disaggregated prefill senders
    # ------------------------------------------------------------------

    def group_drained(self, senders, groups):
        """Drain state of ``senders``; a platform may agree on it over ``groups``."""
        return [sender.drained() for sender in senders]

    def poll_drained(self, senders, groups) -> Iterator[bool]:
        """Poll ``senders`` and yield each one's drain state, in order. The
        iterator is consumed once: the scheduler releases a drained sender before
        it takes the next state."""
        for sender in senders:
            sender.poll()
            yield sender.drained()

    # ------------------------------------------------------------------
    # Pipeline parallelism
    # ------------------------------------------------------------------

    def create_pipeline_transport(
        self, *, model_runner, pp_group, stage_group, world_group, depth
    ):
        """Return a transport that replaces the host channel between pipeline
        stages, or None to keep it.

        SchedulerPPMixin drives a transport through begin_iteration,
        receive_batch, end_iteration and hands_off_after_launch (the hand-off);
        begin_control_step and retain_control_work (control sends it keeps
        until their micro-batch slot is reused); decode_transfer_status and
        release_transfer_status (the PD decode transfer consensus); and
        comm_stream, the stream PP output copies run on (None keeps the
        scheduler's)."""
        return None

    def on_pp_launch(self, *, mb_id: int, batch: Optional["ScheduleBatch"]) -> None:
        """A pipeline loop wrote ``batch`` (None for a pass that launches
        nothing) into micro-batch slot ``mb_id``, before its forward. Every
        stage calls it at the same point of the same pass."""
        pass

    def on_pp_slots_reset(self, *, loop_size: int) -> None:
        """Every one of the ``loop_size`` micro-batch slots is empty: the loop
        state was built, or every micro-batch was retracted."""
        pass

    # ------------------------------------------------------------------
    # Lifetime
    # ------------------------------------------------------------------

    def close(self):
        """Release what the extension started; called on graceful shutdown."""
        pass
