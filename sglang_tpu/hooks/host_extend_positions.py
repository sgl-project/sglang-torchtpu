"""Extend positions from the scheduler's host length lists (SGLANG_TPU_HOST_EXTEND_POSITIONS).

Why: where extend lengths are uploaded (attention DP), the CPU-staged compute_position reads them
     back; on the single TPU queue that read waits for the forward in flight, so the overlap
     scheduler cannot launch the next batch before the previous one finishes.
How: AROUND ForwardBatch.init_new, build the same positions from batch.prefix_lens /
     batch.extend_lens, upload them non-blocking, and pass them through init_new's
     extend_position_info override.
"""

import torch

from sglang_tpu.envs import envs as tpu_envs


def init_new_with_host_positions(original, cls, batch, model_runner, *args, **kwargs):
    if kwargs.get("extend_position_info") is None and _uses_host_positions(
        batch=batch, is_mrope=model_runner.model_config.model_is_mrope
    ):
        from sglang.srt.model_executor import forward_batch_info
        from sglang_tpu.patches import positions_from_host_lens

        positions, extend_start_loc = positions_from_host_lens(
            prefix_lens=batch.prefix_lens,
            seq_lens=batch.extend_lens,
            # init_new's own placement of the uploaded lengths.
            device=forward_batch_info._extend_metadata_device(
                batch, model_runner.device
            ),
            # init_new uploads the extend lengths as int32.
            start_dtype=torch.int32,
            # Same as init_new's host-list uploads; a blocking upload would wait for the forward in flight.
            non_blocking=True,
        )
        kwargs["extend_position_info"] = (positions, extend_start_loc, None)
    return original(cls, batch, model_runner, *args, **kwargs)


def _uses_host_positions(*, batch, is_mrope: bool) -> bool:
    mode = batch.forward_mode
    return (
        tpu_envs.SGLANG_TPU_HOST_EXTEND_POSITIONS.get()
        and not mode.is_decode_or_idle()
        and not mode.is_target_verify()
        # Spec batches carry their own positions; mRoPE derives a third tensor here.
        and batch.spec_info is None
        and not is_mrope
        and isinstance(batch.prefix_lens, list)
        and isinstance(batch.extend_lens, list)
    )


def hook_specs():
    from sglang.srt.plugins.hook_registry import HookType

    return [
        (
            "sglang.srt.model_executor.forward_batch_info.ForwardBatch.init_new",
            init_new_with_host_positions,
            HookType.AROUND,
        ),
    ]
