"""Decorator-driven precompile for fixed-shape TPU Spec V2 helper ops."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Sequence

import torch

from sglang.srt.compilation.compiled_op import get_compiled_ops, warmup_compiled_op
from sglang.srt.speculative import dflash_utils as _dflash_utils  # noqa: F401
from sglang.srt.speculative import eagle_utils as _eagle_utils  # noqa: F401
from sglang_tpu import dflash_utils_tpu as _dflash_utils_tpu  # noqa: F401
from sglang_tpu import eagle_utils_tpu as _eagle_utils_tpu  # noqa: F401
from sglang_tpu.compilation.recompilation_checker import (
    snapshot_recompilation_baseline,
)
from sglang_tpu.compilation.warmup_queue import (
    current_warmup_queue,
)
from sglang_tpu.experimental.speculative.adaptive_steps import draft_step_schedule
from sglang_tpu.spec_op_warmup import SpecOpWarmupContext

logger = logging.getLogger(__name__)


def precompile_spec_v2_ops(
    *,
    device: torch.device,
    physical_batch_buckets: Sequence[int],
    num_verify_tokens: int,
    vocab_size: int,
    draft_vocab_size: int,
    hidden_size: int,
    hidden_dtype: torch.dtype,
    verify_widths_at: Callable[[int], Sequence[int]] | None = None,
) -> None:
    """Warm up Spec V2 helper graphs for every physical batch bucket, at
    num_verify_tokens and at each other drafting width from the draft-step
    schedule or verify_widths_at(bucket)."""
    schedule = draft_step_schedule()
    widths: list[tuple[int, int]] = []
    for physical_bs in physical_batch_buckets:
        if schedule is not None:
            bucket_widths = set(
                schedule.widths_for_bucket(physical_bs, physical_batch_buckets)
            )
        else:
            bucket_widths = {num_verify_tokens}
        if verify_widths_at is not None:
            bucket_widths.update(w for w in verify_widths_at(physical_bs) if w > 1)
        for width in sorted(bucket_widths, reverse=True):
            widths.append((physical_bs, width))
    shapes = tuple(widths)
    if not shapes:
        return

    warmup_contexts = [
        SpecOpWarmupContext(
            device=device,
            physical_bs=physical_bs,
            num_verify_tokens=width,
            vocab_size=vocab_size,
            draft_vocab_size=draft_vocab_size,
            hidden_size=hidden_size,
            hidden_dtype=hidden_dtype,
        )
        for physical_bs, width in widths
    ]
    registered_ops = get_compiled_ops()

    start = time.perf_counter()
    queue = current_warmup_queue() if device.type == "tpu" else None
    with torch.no_grad():
        for context in warmup_contexts:
            for registered_op in registered_ops:
                args = registered_op.make_warmup_args(context)
                if queue is None:
                    registered_op.op(*args)
                else:
                    warmup_compiled_op(registered_op.op, *args)

    def finish():
        if device.type == "tpu":
            torch.accelerator.synchronize()
            snapshot_recompilation_baseline()
        logger.info(
            "[spec op precompile] precompiled %d ops for (bs, width) %s in %.1fs",
            len(registered_ops),
            shapes,
            time.perf_counter() - start,
        )

    if queue is None:
        finish()
    else:
        queue.completions.append(finish)


def _verify_widths(
    physical_bs: int,
    num_verify_tokens: int,
    verify_widths_at: Callable[[int], Sequence[int]] | None,
) -> tuple[int, ...]:
    """num_verify_tokens plus the bucket's other widths that carry drafts (> 1)."""
    widths = {num_verify_tokens}
    if verify_widths_at is not None:
        widths.update(w for w in verify_widths_at(physical_bs) if w > 1)
    return tuple(sorted(widths, reverse=True))
