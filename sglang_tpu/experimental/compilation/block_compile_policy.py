"""TPU compile policy for TpuBlockSpecWorker's target and draft runners."""

from __future__ import annotations

import time
from collections.abc import Callable

import torch

from sglang.srt.layers.attention.base_attn_backend import AttentionBackend
from sglang.srt.model_executor.forward_batch_info import (
    CaptureHiddenMode,
    ForwardBatch,
    ForwardMode,
    LogitsOutputMode,
)
from sglang.srt.platforms import current_platform
from sglang.srt.runtime_context import get_disagg
from sglang.srt.speculative.draft_worker_common import make_draft_block_spec_info
from sglang_tpu._logging import get_logger
from sglang_tpu.compilation.pending_call import PendingCall
from sglang_tpu.compilation.recompilation_checker import (
    install_recompilation_checker,
)
from sglang_tpu.compilation.warmup_queue import current_warmup_queue
from sglang_tpu.dflash_utils_tpu import register_argmax_draft_top_k
from sglang_tpu.experimental import runs_draft_prompt_pass
from sglang_tpu.experimental.compilation.spec_compile_policy import (
    TpuSpecDecodeCompilePolicyMixin,
)

logger = get_logger(__name__)


def _shape_key(*args: object, **kwargs: object) -> tuple[object, ...]:
    return tuple(
        (tuple(arg.shape), arg.dtype) if isinstance(arg, torch.Tensor) else arg
        for arg in (*args, *kwargs.values())
    )


class TpuBlockSpecDecodeCompilePolicyMixin(TpuSpecDecodeCompilePolicyMixin):
    """The draft warms its block forward and KV writer.

    DFlash and DSpark drafts share the spec inputs and K/V layout, so the target
    verify grid and the draft KV writer carry over. The target scores
    [r, d_1..d_gamma] (draft_token_num = gamma + 1 rows); the draft forwards
    [r, m, ..., m] (the drafter's block_width rows) and never runs EXTEND.
    """

    def _dummy_kv_slot(self) -> int:
        # DSpark warmups have no allocator-owned KV. Slot 0 masks cache writes
        # and excludes the dummy request from SWA ring publication. PP timing
        # reserves actual pages and uses a temporary mapping in request slot 1.
        if self.model_runner.spec_algorithm.is_dspark() and not hasattr(
            self, "_pp_profile_slots"
        ):
            return 0
        return super()._dummy_kv_slot()

    def _seed_dummy_req_to_token(self, forward_batch: ForwardBatch) -> None:
        if self.model_runner.spec_algorithm.is_dspark():
            # The null row is already zero. For PP timing, set_profile_inputs
            # installed the allocator-owned pages in the temporary request row.
            return
        super()._seed_dummy_req_to_token(forward_batch)

    def target_verify_logits_output_modes(self) -> tuple[LogitsOutputMode, ...]:
        # TpuBlockSpecWorker.verify_top_k_width reads the same negotiated width.
        if self.is_draft_worker or self._distributed_top_k_width() is None:
            return (LogitsOutputMode.FULL_VOCAB,)
        return (LogitsOutputMode.FULL_VOCAB, LogitsOutputMode.DISTRIBUTED_TOP_K)

    def precompile_draft(
        self,
        draft_attn_backend: AttentionBackend,
        *,
        kv_writer: Callable[..., torch.Tensor],
        block_width: int,
    ) -> None:
        """Compile the draft block forward and the draft KV writer."""
        if not self.is_draft_worker:
            raise ValueError("precompile_draft runs on the draft runner only.")
        if self.b_bucketer is None:
            raise ValueError("b_bucketer must be initialized before precompile_draft.")
        start = time.perf_counter()
        if self._compiled_kv_appender is None:
            self._compiled_kv_appender = self._compile_kv_appender(kv_writer)
        disagg_mode = get_disagg().disaggregation_mode
        pending: list[PendingCall] = []
        if disagg_mode != "prefill":
            pending = self._precompile_draft_block(
                draft_attn_backend, block_width=block_width
            )
            self._precompile_draft_append_kv_verify()
        if runs_draft_prompt_pass(disagg_mode):
            self._precompile_draft_append_kv_extend()
        queue = current_warmup_queue()
        if pending and queue is not None:
            # Async block warmups compile with the target's (shared under SPMD);
            # the checker baselines only once they have run.
            queue.calls.extend(pending)
            queue.completions.append(self._install_draft_recompilation_checker)
            logger.info(
                "[spec compile policy] %s DRAFT queued %d warmups in %.1fs.",
                self.algo_label,
                len(pending),
                time.perf_counter() - start,
            )
            return
        for warmup in pending:
            warmup.wait()
        logger.info(
            "[spec compile policy] %s DRAFT precompile done in %.1fs.",
            self.algo_label,
            time.perf_counter() - start,
        )
        self._install_draft_recompilation_checker()

    def compile_draft_op(self, fn: Callable) -> Callable:
        """fn compiled through this policy's tracer with the draft model's tensors as
        graph inputs, one program per input shape; the caller warms every bucket."""
        fn = torch.no_grad()(fn)
        if self.tracer != "direct":
            return torch.compile(
                fn,
                backend=self.backend or current_platform.get_compile_backend(),
                dynamic=self.dynamic,
            )
        from sglang_tpu.compilation.direct_compile import direct_compile

        return direct_compile(
            fn,
            specialization_key=_shape_key,
            model=self.model_runner.model,
            model_extra_tensor_attrs=self.get_model_extra_tensor_attrs(),
        )

    def _install_draft_recompilation_checker(self) -> None:
        install_recompilation_checker(
            policies=(self,),
            model_label=f"draft {type(self.model_runner.model).__name__}",
        )

    def _precompile_draft_block(
        self, draft_attn_backend: AttentionBackend, *, block_width: int
    ) -> list[PendingCall]:
        assert self.b_bucketer is not None
        width = block_width
        lm_head = self.model_runner.model.lm_head
        if lm_head is not None:
            register_argmax_draft_top_k(lm_head)
        shapes = [(bs, bs * width) for bs in self.b_bucketer.buckets]
        logger.info(
            "[spec compile policy] %s DRAFT BLOCK: %d shapes (bs=%s, width=%d)",
            self.algo_label,
            len(shapes),
            list(self.b_bucketer.buckets),
            width,
        )
        from sglang_tpu.models.deepseek_v41.fused_ep_op import log_draft_programs

        # SGLANG_TPU_DSV41_DRAFT_FUSED_EP: each draft block warmup below
        # compiles its fused EP op shape; there is no draft extend.
        log_draft_programs(self.model_runner.model, [n for _, n in shapes])

        pending: list[PendingCall] = []

        def run(shape: tuple[int, int]) -> str:
            bs, num_tokens = shape
            warmup = self._run_one(
                num_tokens=num_tokens,
                bs=bs,
                mode=ForwardMode.TARGET_VERIFY,
                capture_hidden_mode=CaptureHiddenMode.NULL,
                # Same structure as TpuBlockSpecWorker's draft block input, so the trace matches.
                spec_info=make_draft_block_spec_info(
                    draft_token_num=width, device=self.model_runner.device
                ),
                attn_backend=draft_attn_backend,
            )
            if isinstance(warmup, PendingCall):
                pending.append(warmup)
            return f"bs={bs}, tokens={num_tokens}"

        self._precompile_shapes(f"{self.algo_label} DRAFT BLOCK", shapes, run)
        return pending
