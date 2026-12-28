# SPDX-License-Identifier: Apache-2.0
"""Decode-context-parallel (DCP) pieces of the TPU Pallas batched RPA backend.

Under DCP the KV of a sequence is split across the ranks of one DCP group by
page: rank ``r`` stores page ``p = pos // page_size`` iff ``p % dcp == r``
(tokens inside a page stay dense and contiguous). Each rank therefore attends
only its own page stripe, and the partial results are merged across the group
by log-sum-exp.

This module holds the parts of that scheme that are independent of the backend
object: the torch custom op for the CP-aware kernel (including the fused
``STRIPED`` decode scope and the stripe-writing ``NEW_TOKENS_ONLY`` chunk
scope), the query-head all-gather and the pure-torch merges (cross-rank
log-sum-exp merge, sink fold, two-pass extend combine). The kernel writes the
step's K/V itself in every mode; nothing stages K/V outside it.

``attention_pallas_rpa_base`` drives them; the non-DCP path never calls in here.
"""

# NOTE: do *not* add ``from __future__ import annotations`` here (see
# attention_pallas_rpa_base for why torch_tpu's jax_op needs real annotations).

import torch

from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.pallas_export import tpu_info_for_cpu_export


def _use_native_all_gather() -> bool:
    """Use native ``all_gather_into_tensor`` under eager and direct compile.

    Under Dynamo (`torch.compiler.is_dynamo_compiling()`),
    `all_gather_into_tensor` into a fresh buffer on `torch_tpu 0.2.0 /
    libtpu 0.0.50` can return wrong gathered queries next to a donated Pallas
    op (e.g. gpt-oss-120b dcp=2 at bs=16), so Dynamo falls back to the
    zero-padded all-reduce (``_all_reduce_gather``).
    """
    return not torch.compiler.is_dynamo_compiling()


__all__ = [
    "DCP_OP_NAME",
    "build_dcp_kernel_op",
    "cp_lse_ag_out_rs",
    "gather_heads",
    "merge_lse",
    "own_heads",
    "sink_fold",
]

# torch custom-op name of the CP-aware kernel. Distinct from the plain batched op
# so both can be registered in one process and keyed separately by the FX-graph
# compile cache.
DCP_OP_NAME = "sglang_tpu_pallas::ragged_paged_attention_batched_dcp"

# torch custom ops are process-global; cache the registration per kernel spec so
# repeated backend construction reuses it (mirrors ``_OP_CACHE`` in the base
# module).
_OP_CACHE: dict = {}


def _import_dcp_kernel():
    from sglang_tpu.attention.pallas.batched_rpa import configs
    from sglang_tpu.attention.pallas.batched_rpa.wrapper import (
        ragged_paged_attention,
    )

    return ragged_paged_attention, configs


def build_dcp_kernel_op(spec):
    """Register the batched ragged_paged_attention kernel (module
    ``sglang_tpu.attention.pallas.batched_rpa.wrapper``) in its CP-aware form
    as a torch custom op for ``spec``'s backend.

    The op mirrors the base module's ``_build_pallas_kernel_op`` and adds the
    DCP arguments of the kernel contract: the global KV lengths and this rank's
    index in the group (both traced, so programs stay rank-uniform), and the
    static ``cache_only`` / ``skip_kv_write`` / ``cp_group_size`` flags. It
    returns ``(output, lse)``; ``lse`` is the natural-log
    ``m + log(l)`` per (token, query head) that the cross-rank merge consumes.

    ``cp_group_size == 0`` means "no context parallelism" and drops the CP
    arguments on the JAX side.
    """
    from sglang_tpu.attention_pallas_rpa_batched import (
        RPA_BATCHED_SPEC,
        kv_layout,
    )

    if spec is not RPA_BATCHED_SPEC:
        raise NotImplementedError(
            f"{spec.op_name} is not the batched RPA kernel; decode context "
            "parallelism on TPU requires --attention-backend pallas_tpu_rpa_batched."
        )

    cached = _OP_CACHE.get(spec.op_name)
    if cached is not None:
        return cached

    import jax
    from torch_tpu._internal import pallas as _torch_pallas

    _jax_rpa, configs = _import_dcp_kernel()

    def _wrapped(
        queries: jax.Array,
        keys: jax.Array,
        values: jax.Array,
        kv_cache_fused: jax.Array,
        kv_lens: jax.Array,
        page_indices: jax.Array,
        cu_q_lens: jax.Array,
        distribution: jax.Array,
        kv_lens_global: jax.Array,
        cp_rank: jax.Array,
        attention_sink: jax.Array | None = None,
        sm_scale: float = 1.0,
        sliding_window: int | None = None,
        soft_cap: float | None = None,
        k_scale: float | None = None,
        v_scale: float | None = None,
        cache_only: bool = False,
        skip_kv_write: bool = False,
        cp_group_size: int = 0,
        attention_scope: int = 0,
        rpa_cases: int = 0,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        # The kernel takes ``cp_group_size=None`` for the non-CP form and then
        # rejects the two CP operands, so drop them together.
        cp_size = cp_group_size if cp_group_size else None
        if cache_only and attention_scope == 0:
            attention_scope = 1
        active_cases = None
        if rpa_cases == 1:
            active_cases = (configs.RpaCase.DECODE,)
        elif rpa_cases == 2:
            active_cases = (configs.RpaCase.MIXED,)
        return _jax_rpa(
            queries,
            keys,
            values,
            kv_cache_fused,
            kv_lens,
            page_indices,
            cu_q_lens,
            distribution,
            sm_scale=sm_scale,
            sliding_window=sliding_window,
            soft_cap=soft_cap,
            k_scale=k_scale,
            v_scale=v_scale,
            use_causal_mask=True,
            skip_kv_update=False,
            kv_layout=kv_layout(),
            attention_sink=attention_sink,
            cache_only=cache_only,
            skip_kv_write=skip_kv_write,
            return_lse=True,
            cp_group_size=cp_size,
            cp_rank=cp_rank if cp_size else None,
            kv_lens_global=kv_lens_global if cp_size else None,
            attention_scope=attention_scope,
            rpa_cases=active_cases,
        )

    jax_kernel = _torch_pallas.custom_jax_kernel(
        _wrapped,
        name=f"jax_{DCP_OP_NAME}",
        # Static (non-traced) args by _wrapped position: 11=sm_scale,
        # 12=sliding_window, 13=soft_cap, 14=k_scale, 15=v_scale,
        # 16=cache_only, 17=skip_kv_write, 18=cp_group_size, 19=attention_scope,
        # 20=rpa_cases.
        static_argnums=(11, 12, 13, 14, 15, 16, 17, 18, 19, 20),
        donate_argnums=(3,),
        input_output_aliases={3: 1},
        warn_deprecated=False,
    )

    @torch.library.custom_op(
        DCP_OP_NAME,
        mutates_args=("kv_cache_fused",),
        device_types=["tpu"],
    )
    def custom_op(
        queries: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
        kv_cache_fused: torch.Tensor,
        kv_lens: torch.Tensor,
        page_indices: torch.Tensor,
        cu_q_lens: torch.Tensor,
        distribution: torch.Tensor,
        kv_lens_global: torch.Tensor,
        cp_rank: torch.Tensor,
        attention_sink: torch.Tensor | None = None,
        sm_scale: float = 1.0,
        sliding_window: int | None = None,
        soft_cap: float | None = None,
        k_scale: float | None = None,
        v_scale: float | None = None,
        cache_only: bool = False,
        skip_kv_write: bool = False,
        cp_group_size: int = 0,
        attention_scope: int = 0,
        rpa_cases: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        with tpu_info_for_cpu_export():
            output, _updated_kv, lse = jax_kernel(
                queries,
                keys,
                values,
                kv_cache_fused,
                kv_lens,
                page_indices,
                cu_q_lens,
                distribution,
                kv_lens_global,
                cp_rank,
                attention_sink,
                sm_scale,
                sliding_window,
                soft_cap,
                k_scale,
                v_scale,
                cache_only,
                skip_kv_write,
                cp_group_size,
                attention_scope,
                rpa_cases,
            )
        return output, lse

    def _fake_impl(
        queries: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
        kv_cache_fused: torch.Tensor,
        *args,
        **kwargs,
    ):
        return (
            torch.empty_like(queries),
            queries.new_empty(queries.shape[:2], dtype=torch.float32),
        )

    custom_op.register_fake(_fake_impl)

    _OP_CACHE[spec.op_name] = custom_op
    return custom_op


def sink_fold(
    out: torch.Tensor, lse: torch.Tensor, sinks: torch.Tensor
) -> torch.Tensor:
    """Fold an attention sink into a merged ``[T, H, D]`` output.

    The sink is a virtual key with logit ``sinks[h]`` and value 0, so it only
    rescales the softmax: ``out * e^lse / (e^lse + e^sink)``.
    """
    return out * torch.sigmoid(lse - sinks.to(torch.float32))[..., None]


def _stable_lse_pair(lse_a: torch.Tensor, lse_b: torch.Tensor):
    """``(m, ea, eb)`` for two LSEs: the finite-safe max and each exp offset.

    ``-inf`` inputs give a zero weight instead of ``exp(-inf - -inf) = nan``.
    """
    m = torch.maximum(lse_a, lse_b)
    m_safe = torch.where(torch.isfinite(m), m, torch.zeros_like(m))
    return m, torch.exp(lse_a - m_safe), torch.exp(lse_b - m_safe)


def _zero_non_finite(t: torch.Tensor) -> torch.Tensor:
    return torch.where(torch.isfinite(t), t, torch.zeros_like(t))


def merge_lse(
    out_a: torch.Tensor,
    lse_a: torch.Tensor,
    out_b: torch.Tensor,
    lse_b: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Combine two partial softmaxes over disjoint key sets by their LSEs.

    Rows whose key set was empty arrive as ``lse = -inf`` with a ``0/0`` output;
    both their weight and their contribution become 0. Built from elementwise
    ops only (max, where, isfinite, exp, log), which torch_tpu lowers.
    """
    m, ea, eb = _stable_lse_pair(lse_a, lse_b)
    norm = ea + eb
    norm_safe = torch.where(norm > 0, norm, torch.ones_like(norm))
    out = (
        _zero_non_finite(out_a) * ea[..., None]
        + _zero_non_finite(out_b) * eb[..., None]
    ) / norm_safe[..., None]
    m_safe = torch.where(torch.isfinite(m), m, torch.zeros_like(m))
    lse = torch.where(torch.isfinite(m), m_safe + torch.log(norm_safe), m)
    return out, lse


def _all_reduce_gather(
    x: torch.Tensor, group, world_size: int, dcp_rank: torch.Tensor, dim: int
) -> torch.Tensor:
    """``x`` of every rank concatenated along ``dim`` in rank order.

    Implemented as an in-place all-reduce over a zero-padded copy: every rank
    contributes its own block and zeros elsewhere, so the sum is exact.

    """
    if world_size == 1:
        return x
    shape = list(x.shape)
    expanded = x.unsqueeze(dim).expand(shape[:dim] + [world_size] + shape[dim:])
    rank_mask = (
        torch.arange(world_size, device=dcp_rank.device, dtype=dcp_rank.dtype)
        == dcp_rank
    )
    mask = rank_mask.view([1] * dim + [world_size] + [1] * (x.dim() - dim))
    padded = torch.where(mask, expanded, x.new_zeros(()))
    padded = padded.reshape(shape[:dim] + [world_size * shape[dim]] + shape[dim + 1 :])
    return group.all_reduce(padded.contiguous())


# Per-rank shard cap for routing small world-order DCP8 all-gathers to the
# one-shot Pallas kernel instead of XLA's all-gather (whose fixed latency
# dominates small shards, while XLA crosses over at 128 KiB/rank). At 64 KiB:
# covers all lses up to T=256 (100% of decode/draft/verify buckets T=1..192),
# all_scores up to T=32 (bs=8 at nextn=3), candidates up to T=16 (bs=4), and
# gather_heads up to T=8 (bs=2 at nextn=3).
_DCP_ONESHOT_AG_MAX_BYTES = 64 * 1024
_DCP_ONESHOT_WORLD_ORDER_8 = (0, 1, 2, 3, 4, 5, 6, 7)


def _is_world_order_dcp8_group(group, world_size: int) -> bool:
    """Whether ``group`` is the 8-rank world in rank order (mesh == DCP rank)."""
    if world_size != 8:
        return False
    ranks = getattr(group, "ranks", None)
    if ranks is None or tuple(ranks) != _DCP_ONESHOT_WORLD_ORDER_8:
        return False
    import torch.distributed as dist

    return dist.is_initialized() and dist.get_world_size() == 8


def _as_oneshot_rank_input(dcp_rank: torch.Tensor) -> torch.Tensor:
    if dcp_rank.dtype == torch.int32 and dcp_rank.shape == (1,):
        return dcp_rank
    return dcp_rank.to(torch.int32).reshape(1)


def _oneshot_dcp8_gather_2d(
    x_2d: torch.Tensor,
    world_size: int,
    dcp_rank: torch.Tensor,
) -> torch.Tensor:
    """Gather contiguous 2D ``[rows, cols]`` (cols % 128 == 0) -> ``[world_size, rows, cols]``.

    Pads ``rows`` up to whole Mosaic sublane tiles (8 for 32-bit, 16 for 16-bit)
    and slices padding off after the gather.
    """
    from sglang_tpu.oneshot_collectives import oneshot_all_gather

    rows, cols = x_2d.shape
    row_align = 8 * max(1, 4 // x_2d.element_size())
    padded_rows = -(-rows // row_align) * row_align
    if padded_rows != rows:
        x_2d = torch.nn.functional.pad(
            x_2d, (0, 0, 0, padded_rows - rows)
        ).contiguous()
    gathered = oneshot_all_gather(
        x_2d, rank_input=_as_oneshot_rank_input(dcp_rank), world_size=world_size
    ).view(world_size, padded_rows, cols)
    if padded_rows != rows:
        gathered = gathered[:, :rows, :]
    return gathered


def _can_oneshot_gather_heads(
    x: torch.Tensor,
    group,
    world_size: int,
    dcp_rank: torch.Tensor | None,
) -> bool:
    if (
        dcp_rank is None
        or x.device.type != "tpu"
        or x.dim() != 3
        or x.dtype not in (torch.bfloat16, torch.float32)
        or x.shape[2] % 128 != 0
        or not _is_world_order_dcp8_group(group, world_size)
    ):
        return False
    rows = x.shape[0] * x.shape[1]
    cols = x.shape[2]
    row_align = 8 * max(1, 4 // x.element_size())
    padded_rows = -(-rows // row_align) * row_align
    padded_bytes = padded_rows * cols * x.element_size()
    return 0 < padded_bytes <= _DCP_ONESHOT_AG_MAX_BYTES


def _gather_dcp_lse(
    lse: torch.Tensor,
    group,
    world_size: int,
    dcp_rank: torch.Tensor | None,
) -> torch.Tensor:
    """Gather ``lse`` ``f32[T, H]`` -> ``f32[world_size, T, H]`` in rank order."""
    if (
        dcp_rank is not None
        and lse.device.type == "tpu"
        and lse.dtype == torch.float32
        and lse.dim() == 2
        and _is_world_order_dcp8_group(group, world_size)
    ):
        numel = lse.numel()
        if numel > 0 and numel % 128 == 0:
            rows = numel // 128
            padded_rows = -(-rows // 8) * 8
            if padded_rows * 128 * 4 <= _DCP_ONESHOT_AG_MAX_BYTES:
                gathered = _oneshot_dcp8_gather_2d(
                    lse.view(rows, 128), world_size, dcp_rank
                )
                return gathered.reshape(world_size, *lse.shape)
        elif numel > 0 and lse.shape[1] <= 128:
            rows, cols = lse.shape
            padded_rows = -(-rows // 8) * 8
            if padded_rows * 128 * 4 <= _DCP_ONESHOT_AG_MAX_BYTES:
                padded = torch.nn.functional.pad(
                    lse, (0, 128 - cols, 0, padded_rows - rows)
                ).contiguous()
                gathered = _oneshot_dcp8_gather_2d(padded, world_size, dcp_rank)
                return gathered[:, :rows, :cols].contiguous()
    return group.all_gather(lse.unsqueeze(0), dim=0)


def gather_heads(
    x: torch.Tensor,
    group,
    world_size: int,
    dcp_rank: torch.Tensor | None = None,
) -> torch.Tensor:
    """`[T, H, D]` of every rank as `[T, H * world_size, D]`, rank-major."""
    if world_size == 1:
        return x
    if _use_native_all_gather():
        if _can_oneshot_gather_heads(x, group, world_size, dcp_rank):
            num_tokens, heads, head_dim = x.shape
            gathered = _oneshot_dcp8_gather_2d(
                x.contiguous().view(num_tokens * heads, head_dim),
                world_size,
                dcp_rank,
            )
            return (
                gathered.reshape(world_size, num_tokens, heads, head_dim)
                .transpose(0, 1)
                .reshape(num_tokens, world_size * heads, head_dim)
                .contiguous()
            )
        return group.all_gather(x.contiguous(), dim=1).contiguous()
    return _all_reduce_gather(x, group, world_size, dcp_rank, dim=1)


def own_heads(x: torch.Tensor, world_size: int, dcp_rank: torch.Tensor) -> torch.Tensor:
    """This rank's head block of a rank-major gathered-head tensor.

    ``x`` is ``[T, H * world_size, ...]`` as produced by :func:`gather_heads`
    (or by the kernel run on such queries); the result is ``[T, H, ...]``.
    ``dcp_rank`` is the rank as an ``i32[1]`` device tensor so the slice is
    data, not program structure (see ``_all_reduce_gather``).
    """
    if world_size == 1:
        return x
    num_tokens, heads_all = x.shape[:2]
    heads = heads_all // world_size
    trailing = x.shape[2:]
    rank_index = dcp_rank.to(torch.int64)
    return (
        x.view(num_tokens, world_size, heads, *trailing)
        .index_select(1, rank_index)
        .reshape(num_tokens, heads, *trailing)
        .contiguous()
    )


_DCP_RS_DTYPES: dict[str, torch.dtype] = {
    "bf16": torch.bfloat16,
    "bfloat16": torch.bfloat16,
    "fp32": torch.float32,
    "float32": torch.float32,
}


def _resolve_rs_dtype() -> torch.dtype:
    raw = tpu_envs.SGLANG_TPU_DCP_REDUCE_SCATTER_DTYPE.get().strip().lower()
    dtype = _DCP_RS_DTYPES.get(raw)
    if dtype is None:
        raise ValueError(
            "Unsupported SGLANG_TPU_DCP_REDUCE_SCATTER_DTYPE="
            f"{raw!r}; expected one of {sorted(_DCP_RS_DTYPES)}."
        )
    return dtype


def cp_lse_ag_out_rs(
    out: torch.Tensor,
    lse: torch.Tensor,
    group,
    world_size: int,
    dcp_rank: torch.Tensor,
    *,
    scatter_heads: bool = True,
    rs_dtype: torch.dtype | None = None,
    hier_rs_max_tokens: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Merge one partial ``(out [T, H, D], lse [T, H])`` per rank into the
    group-wide result.

    Same protocol as ``layers.dcp.comm.cp_lse_ag_out_rs_mha``: all-gather the
    LSEs, rescale the local output to the group-wide softmax in fp32, and
    reduce-scatter across ranks (or all-reduce keeping all heads when
    ``scatter_heads=False``, used by ring-mode PCP where every rank holds every
    head). ``rs_dtype`` defaults to ``SGLANG_TPU_DCP_REDUCE_SCATTER_DTYPE``
    (``"bf16"``) to halve ICI wire bandwidth while keeping LSE math in fp32.

    ``hier_rs_max_tokens > 0`` (only for a world-ordered 8-rank ``group`` where
    mesh position == group rank; see ``_init_dcp_hier_rs``) sends eligible
    ``[T, 64, D]`` partials with ``0 < T <= hier_rs_max_tokens`` and a ``bf16``
    wire to the fused Pallas kernel (``kernels/dcp_hier_reduce_scatter.py``):
    it reads ``out`` zero-copy, applies the fp32 LSE weight in VMEM with the
    same ``where(w > 0, out * w, 0)`` and bf16 rounding as below, and
    reduce-scatters via on-die D2D + a 1-hop 2D torus butterfly (bf16 wire,
    fp32 accumulation), replacing the weighting fusion and the XLA
    reduce-scatter.
    """
    if world_size == 1:
        return out, lse
    if rs_dtype is None:
        rs_dtype = _resolve_rs_dtype()
    lse = lse.to(torch.float32).contiguous()
    if _use_native_all_gather():
        lses = _gather_dcp_lse(lse, group, world_size, dcp_rank)
    else:
        lses = _all_reduce_gather(lse, group, world_size, dcp_rank, dim=0).view(
            world_size, *lse.shape
        )
    m = lses.amax(dim=0)
    m_safe = torch.where(torch.isfinite(m), m, torch.zeros_like(m))
    total = torch.exp(lses - m_safe).sum(dim=0)
    global_lse = torch.where(torch.isfinite(m), m_safe + torch.log(total), m)

    if scatter_heads and _fused_hier_rs_eligible(
        out, world_size, hier_rs_max_tokens, rs_dtype
    ):
        out_own = _fused_hier_reduce_scatter_heads_tp8(
            out, torch.exp(lse - global_lse)
        )
        return out_own, own_heads(global_lse, world_size, dcp_rank)

    weight = torch.exp(lse - global_lse).unsqueeze(-1)
    out_f32 = out.to(torch.float32)
    weighted = torch.where(weight > 0, out_f32 * weight, torch.zeros_like(out_f32))
    if rs_dtype is not None:
        weighted = weighted.to(rs_dtype)
    if not scatter_heads:
        return group.all_reduce(weighted), global_lse
    out_own = group.reduce_scatter_along_dim(weighted, dim=1).contiguous()
    return out_own, own_heads(global_lse, world_size, dcp_rank)


# Shape contract of kernels/dcp_hier_reduce_scatter.py (kept here so the
# eligibility check never imports jax): 8 heads per DCP rank, tokens on the 128
# lanes of the transposed weight, head_dim a multiple of 256 lanes (two 128-lane
# column halves for the dual-link 2D butterfly).
_FUSED_HIER_RS_HEADS_PER_RANK = 8
_FUSED_HIER_RS_TOKEN_CAP = 128


def _fused_hier_rs_eligible(
    out: torch.Tensor,
    world_size: int,
    hier_rs_max_tokens: int,
    rs_dtype: torch.dtype | None,
) -> bool:
    if (
        hier_rs_max_tokens <= 0
        or world_size != 8
        or rs_dtype != torch.bfloat16
        or out.device.type != "tpu"
        or out.dim() != 3
        or out.dtype not in (torch.bfloat16, torch.float32)
    ):
        return False
    num_tokens, heads_all, head_dim = out.shape
    return (
        0 < num_tokens <= min(hier_rs_max_tokens, _FUSED_HIER_RS_TOKEN_CAP)
        and heads_all == world_size * _FUSED_HIER_RS_HEADS_PER_RANK
        and head_dim > 0
        and head_dim % 256 == 0
    )


def _fused_hier_reduce_scatter_heads_tp8(
    out: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    """``out`` ``[T, H, D]`` + LSE weight ``f32[T, H]`` -> this rank's
    ``[T, H // 8, D]`` bf16 reduced heads via the fused Pallas kernel."""
    from sglang_tpu.kernels.dcp_hier_reduce_scatter import (
        get_dcp_hier_reduce_scatter_op,
    )

    num_tokens, heads_all, head_dim = out.shape
    heads = heads_all // 8
    # Transposed, lane-padded weight: wt[h, t] (zero for padded tokens t >= T).
    wt = (
        torch.nn.functional.pad(
            weight.to(torch.float32),
            (0, 0, 0, _FUSED_HIER_RS_TOKEN_CAP - num_tokens),
        )
        .t()
        .contiguous()
    )
    reduced = get_dcp_hier_reduce_scatter_op(8)(out.contiguous(), wt)
    padded = reduced.shape[0] // heads
    own = reduced.view(padded, heads, head_dim)
    if padded != num_tokens:
        own = own[:num_tokens]
    return own
