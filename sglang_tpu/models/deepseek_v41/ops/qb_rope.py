# SPDX-License-Identifier: Apache-2.0
"""DeepSeek V4.1 Q-B fast path for an unsharded channelwise-FP8 projection."""

import functools

import torch

# T=48/64 use a different FP8 GEMM lowering in the unfused path and produce
# different query values. Admit only the independently compared verify/prefill
# buckets; small decode shapes also see little benefit.
_VALIDATED_TOKENS = frozenset({24, 96, 192, 288, 384, 1024, 2048})
# Small verify buckets, admitted with SGLANG_TPU_DSV41_QB_ROPE_SMALL_ROWS (compared
# bitwise with the unfused XLA path in test_dsv41_qb_rope, not with the
# SGLANG_TPU_ENABLE_FP8_LINEAR_SMALL_M_KERNEL path).
_SMALL_ROW_TOKENS = frozenset({6, 12})
# Large per-rank decode buckets, admitted with SGLANG_TPU_DSV41_QB_ROPE_MID_ROWS_EXACT
# (bitwise equal to the unfused path, test_dsv41_qb_rope).
_MID_EXACT_TOKENS = frozenset({144, 240})
# The 48-row decode bucket, admitted with SGLANG_TPU_DSV41_QB_ROPE_MID_ROWS_48:
# rounding-level different from the unfused path (see above).
_MID_48_TOKENS = frozenset({48})
_MID_ROW_TOKENS = _MID_EXACT_TOKENS | _MID_48_TOKENS
# DSpark draft forwards (one / two requests x the 5-token block per rank), admitted
# for draft layers only with SGLANG_TPU_DSV41_DRAFT_QB_ROPE (bitwise with the
# unfused path, test_dsv41_qb_rope).
_DRAFT_ROW_TOKENS = frozenset({5, 10})


def is_draft_attention(layer) -> bool:
    return type(layer).__name__ == "DSparkAttention"


def _has_pair_ids(layer) -> bool:
    """Whether qb_rope_pair.prepare_model gave this layer its chip-pair ids."""
    from sglang_tpu.models.deepseek_v41.qb_rope_pair import IDS_ATTR

    return getattr(layer, IDS_ATTR, None) is not None


def _admits_tokens(tokens: int, draft: bool = False, paired: bool = False) -> bool:
    if tokens in _VALIDATED_TOKENS:
        return True
    from sglang_tpu.envs import envs as tpu_envs

    if draft and tokens in _DRAFT_ROW_TOKENS:
        # Only where the chip pair engages: the per-rank fused op alone is slower
        # than the draft's unfused wq_b + RoPE.
        return tpu_envs.SGLANG_TPU_DSV41_DRAFT_QB_ROPE.get() and paired

    if tokens in _SMALL_ROW_TOKENS:
        return tpu_envs.SGLANG_TPU_DSV41_QB_ROPE_SMALL_ROWS.get()
    if tokens in _MID_EXACT_TOKENS:
        return tpu_envs.SGLANG_TPU_DSV41_QB_ROPE_MID_ROWS_EXACT.get()
    return (
        tokens in _MID_48_TOKENS and tpu_envs.SGLANG_TPU_DSV41_QB_ROPE_MID_ROWS_48.get()
    )


def register_qb_rope_op():
    from sglang_tpu.envs import envs as tpu_envs

    return _register_qb_rope_op(tpu_envs.SGLANG_TPU_DSV41_QB_ROPE_ANY_ROWS.get())


def register_qb_rope_head_op():
    """The per-rank op that also takes the resident head (a sixth input), or None
    without SGLANG_TPU_DSV41_QB_ROPE_RESIDENT_HEAD."""
    from sglang_tpu.envs import envs as tpu_envs

    if not tpu_envs.SGLANG_TPU_DSV41_QB_ROPE_RESIDENT_HEAD.get():
        return None
    return _register_qb_rope_op(
        tpu_envs.SGLANG_TPU_DSV41_QB_ROPE_ANY_ROWS.get(), head=True
    )


@functools.cache
def _register_qb_rope_op(any_rows: bool, head: bool = False):
    # One op per variant: the export cache is keyed by the op and its input
    # signature, so a flag read during tracing would reuse the other variant.
    from sglang_tpu.models.deepseek_v41.kernels import qb_rope
    from sglang_tpu.pallas_jax_op import cpu_export_jax_op

    if head:
        if any_rows:
            return cpu_export_jax_op(
                "sglang_tpu::dsv41_project_q_rope_any_rows_head",
                qb_rope.project_q_any_rows_head,
            )
        return cpu_export_jax_op(
            "sglang_tpu::dsv41_project_q_rope_head", qb_rope.project_q_head
        )
    if any_rows:
        return cpu_export_jax_op(
            "sglang_tpu::dsv41_project_q_rope_any_rows", qb_rope.project_q_any_rows
        )
    return cpu_export_jax_op("sglang_tpu::dsv41_project_q_rope", qb_rope.project_q)


def supports_qb_rope(layer, x, positions, table) -> bool:
    from sglang.srt.layers.linear import ColumnParallelLinear
    from sglang.srt.layers.quantization.fp8 import Fp8LinearMethod

    linear = layer.wq_b
    # A wrapper or a different method can implement adapters, communication or
    # another weight/activation format. Its own forward must run in those cases.
    if (
        type(linear) is not ColumnParallelLinear
        or type(linear.quant_method) is not Fp8LinearMethod
    ):
        return False
    method = linear.quant_method
    heads = layer.n_local_heads
    if heads != 64:
        return False
    width = heads * 512
    if (
        linear.bias is not None
        or linear.gather_output
        or linear.output_size != linear.output_size_per_partition
        or linear._forward_hooks
        or linear._forward_pre_hooks
        or method.use_marlin
        or method.use_mxfp8
        or method.block_fp8_as_mxfp8
        or (method.block_quant and linear.weight_block_size is not None)
    ):
        return False

    scale = linear.weight_scale
    weight = linear.weight
    ok = (
        weight.device == scale.device == positions.device == table.device == x.device
        and x.ndim == 2
        and _admits_tokens(
            x.shape[0], draft=is_draft_attention(layer), paired=_has_pair_ids(layer)
        )
        and x.shape[1] == 1280
        and x.dtype == torch.bfloat16
        and layer.head_dim == 512
        and weight.shape == (1280, width)
        and weight.dtype == torch.float8_e4m3fn
        and weight.is_contiguous()
        and scale.shape in ((width,), (width, 1))
        and scale.dtype == torch.float32
        and positions.shape == (x.shape[0],)
        and positions.dtype in (torch.int32, torch.int64)
        and table.ndim == 2
        and table.shape[0] > 0
        and table.shape[1] in (64, 128)
        and table.dtype == torch.float32
    )
    if x.ndim == 2 and x.shape[0] in _SMALL_ROW_TOKENS:
        _log_small_rows(int(x.shape[0]), bool(ok))
    if x.ndim == 2 and x.shape[0] in _MID_ROW_TOKENS:
        _log_mid_rows(int(x.shape[0]), bool(ok))
    if x.ndim == 2 and x.shape[0] in _DRAFT_ROW_TOKENS and is_draft_attention(layer):
        _log_draft_rows(int(x.shape[0]), bool(ok))
    return ok


_LOGGED_SMALL_ROWS: set = set()


def _log_small_rows(tokens: int, used: bool) -> None:
    # Once per traced bucket: whether a 6/12-row verify bucket took the fused path.
    key = (tokens, used)
    if key not in _LOGGED_SMALL_ROWS:
        _LOGGED_SMALL_ROWS.add(key)
        import logging

        logging.getLogger(__name__).info(
            "[dsv41] site=qb_rope_small_rows tokens=%d used=%s", *key
        )


_LOGGED_MID_ROWS: set = set()


def _log_mid_rows(tokens: int, used: bool) -> None:
    # Once per traced bucket: whether a 48/144/240-row bucket took the fused path.
    key = (tokens, used)
    if key not in _LOGGED_MID_ROWS:
        _LOGGED_MID_ROWS.add(key)
        import logging

        logging.getLogger(__name__).info(
            "[dsv41] site=qb_rope_mid_rows tokens=%d used=%s", *key
        )


_LOGGED_DRAFT_ROWS: set = set()


def _log_draft_rows(tokens: int, used: bool) -> None:
    # Once per traced bucket: whether a 5/10-row draft forward took the fused path.
    key = (tokens, used)
    if key not in _LOGGED_DRAFT_ROWS:
        _LOGGED_DRAFT_ROWS.add(key)
        import logging

        logging.getLogger(__name__).info(
            "[dsv41] site=qb_rope_draft_rows tokens=%d used=%s", *key
        )
