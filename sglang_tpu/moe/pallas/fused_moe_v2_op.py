# SPDX-License-Identifier: Apache-2.0
# NOTE: do *not* add `from __future__ import annotations` here: the op body
# built in `_build_op` is registered through
# `sglang_tpu.pallas_jax_op.cpu_export_jax_op`, which inspects
# `param.annotation is jax.Array`.
"""Serving adapter wiring channelwise FP8 Qwen MoE layers to ``fused_ep_moe_v2``.

Opt-in via ``SGLANG_TPU_USE_FUSED_EP_MOE_V2=1`` (``sglang_tpu.envs``). When
disabled, the plugin hooks in ``sglang_tpu/hooks/fused_moe_v2.py`` are not
registered and the default ``gmm_v2`` path is completely untouched.

Scope (initial v7x/v8i serving bridge):
* Target layers: ``Qwen2MoeSparseMoeBlock`` (used by ``Qwen3_5MoeForCausalLM``
  / Qwen3.8, ``Qwen3_5MoeForConditionalGeneration``, ``Qwen3Next``, and
  ``Qwen2Moe``) with channelwise ``float8_e4m3fn`` expert weights
  (``--tpu-fp8-runtime channelwise``).
* Parallelism: ``DP=1`` (``attn_dp_size == 1``), ``PP=1``, ``attn_cp_size == 1``,
  ``moe_ep_size == tp_size == world_size > 1`` (compatible with ``--dcp-size``).
  Replicated tokens on each TP=EP rank are partitioned disjointly inside the
  kernel via ``token_replica_groups`` and restored by an in-kernel all-gather.
* Weights: ``prepare_tpu_fp8_moe_weights`` already produces ``w13_weight``
  ``[E_local, H, 2*I]`` (``[gate, up]``) and ``w2_weight`` ``[E_local, I, H]``
  in ``float8_e4m3fn``, matching ``fused_ep_moe_v2`` with zero weight relayout.
  Per-channel scales ``[E_local, 1, 1, N]`` are materialized once as independent
  2-D ``float32`` base buffers ``[E_local, N]`` (required by ``w1s_vm`` /
  ``w2s_vm`` DMA tiles) so ``torch_tpu`` never re-materializes view inputs or
  casts ``bf16 -> f32`` per step.
* Shared expert: remains TP-sharded by default, with its partial output
  all-reduced over ``shared_expert.down_proj.tp_group`` *before* invoking
  ``fused_ep_moe_v2`` (no data dependency on routed output). When
  ``SGLANG_TPU_FUSED_EP_MOE_V2_REPLICATE_SHARED_EXPERT=1``, non-NextN layers
  construct ``shared_expert`` with ``parallel_group="replicated"`` (TP=1) to
  skip that all-reduce completely; for hybrid ``MIN_TOKENS > 0`` fallback to
  ``gmm_v2``, owned ``1/EP`` weight shards (unquantized, ``inter % ep == 0``)
  or a ``traced_rank`` rank-0 mask keep the outer TP all-reduce exact. The
  layer's ``StageBoundary`` is marked ``summed_by_compute=True`` on fused calls
  to skip the outer post-FFN all-reduce.
"""

import contextlib
import functools
import hashlib
import logging
from threading import Lock
from typing import Any, Callable, Optional

import torch

from sglang.srt.distributed.utils import get_group_rank_size
from sglang_tpu.envs import envs as tpu_envs

logger = logging.getLogger(__name__)

# Matches `sglang_tpu.moe.pallas.fused_moe_v2.AXIS` (`kernel.AXIS = "d"`).
# Kept as a plain literal so CPU callers need not import JAX at module load.
DEFAULT_MESH_AXIS = "d"
DISPATCHES = ("all_gather", "push")

# Kernel geometry & SMEM constants mirrored from `fused_moe_v2` / `vllm-torchtpu`
# so CPU eligibility tests run even without JAX installed.
_ROWBLK = 2
_HIDDEN_LANE_BLOCK = 128
_HIDDEN_MAX_BLOCKS = 128
# Resident routing tables + Mosaic scalar working set, excluding the two
# streamed token-gather SMEM windows (matches vllm-torchtpu `fused_moe_ep.py`).
_SMEM_OVERHEAD_BYTES = 236 * 1024
_ACT_FNS = ("silu", "swigluoai", "silu_and_mul_with_clamp")
_SCORING_FNS = ("softmax", "sigmoid", "sqrtsoftplus")

# Attributes attached once at weight post-processing time (outside Dynamo).
READY_ATTR = "_tpu_fused_ep_v2_ready"
SUMMED_ATTR = "_tpu_fused_ep_v2_summed"
MIN_TOKENS_ATTR = "_tpu_fused_ep_v2_min_tokens"
REPLICATED_SHARED_ATTR = "_tpu_fused_ep_v2_replicated_shared"
_KEY_ATTR = "_tpu_fused_ep_v2_key"
_RANK_ATTR = "_tpu_fused_ep_v2_ep_rank"

# Buffers registered on `moe.experts` and `moe.shared_expert`.
W1_SCALE_BUF = "_tpu_fused_ep_v2_w1_scale"
W2_SCALE_BUF = "_tpu_fused_ep_v2_w2_scale"
RANK_BUF = "_tpu_fused_ep_v2_rank"
SHARED_GATE_UP_SHARD_BUF = "_tpu_fused_ep_v2_shared_gate_up_shard"
SHARED_DOWN_SHARD_BUF = "_tpu_fused_ep_v2_shared_down_shard"

# Published on every armed MoE block so `_unsupported_derived_weight_cache_error`
# in `weight_updater.py` rejects online weight updates before mutating weights.
DERIVED_WEIGHT_CACHE_ERROR = (
    "Online weight updates are not supported while "
    "SGLANG_TPU_USE_FUSED_EP_MOE_V2=1 is enabled: armed MoE layers retain "
    "derived float32 scale buffers and optional shared-expert decode shards "
    "staged at model load. Restart with SGLANG_TPU_USE_FUSED_EP_MOE_V2=0 to "
    "update weights online."
)

# Process-wide op cache keyed by static closure configuration so all MoE layers
# sharing one config reuse a single exported custom op instead of lowering once
# per layer (92x on Qwen3.8).
_OPS: dict[tuple, Callable] = {}
_OPS_LOCK = Lock()
# Test seam: replaces `fused_ep_moe_v2` for ops built inside `kernel_override`.
_KERNEL_FN: Optional[Callable] = None
# Optional rank lifter populated at model prep when `torch_tpu` is available.
_TRACED_RANK: Optional[Callable] = None


def is_fused_ep_moe_v2_enabled() -> bool:
    return bool(tpu_envs.SGLANG_TPU_USE_FUSED_EP_MOE_V2.get())


def selected_dispatch() -> str:
    dispatch = str(tpu_envs.SGLANG_TPU_FUSED_EP_MOE_V2_DISPATCH.get()).strip().lower()
    if dispatch not in DISPATCHES:
        raise ValueError(
            f"SGLANG_TPU_FUSED_EP_MOE_V2_DISPATCH must be one of {DISPATCHES}, "
            f"got {dispatch!r}"
        )
    return dispatch


def selected_capacity() -> int:
    capacity = int(tpu_envs.SGLANG_TPU_FUSED_EP_MOE_V2_CAPACITY.get())
    if capacity < _ROWBLK or capacity % _ROWBLK != 0:
        raise ValueError(
            "SGLANG_TPU_FUSED_EP_MOE_V2_CAPACITY must be a positive multiple "
            f"of {_ROWBLK}, got {capacity}"
        )
    return capacity


def selected_sharded_plan() -> bool:
    return bool(tpu_envs.SGLANG_TPU_FUSED_EP_MOE_V2_SHARDED_PLAN.get())


def selected_agq_min_local_tokens() -> int:
    val = int(tpu_envs.SGLANG_TPU_FUSED_EP_MOE_V2_AGQ_MIN_LOCAL_TOKENS.get())
    if val < 1:
        raise ValueError(
            f"SGLANG_TPU_FUSED_EP_MOE_V2_AGQ_MIN_LOCAL_TOKENS must be >= 1, got {val}"
        )
    return val


def selected_min_tokens() -> int:
    val = int(tpu_envs.SGLANG_TPU_FUSED_EP_MOE_V2_MIN_TOKENS.get())
    if val < 0:
        raise ValueError(
            f"SGLANG_TPU_FUSED_EP_MOE_V2_MIN_TOKENS must be >= 0, got {val}"
        )
    return val


def replicate_shared_expert_enabled() -> bool:
    return bool(tpu_envs.SGLANG_TPU_FUSED_EP_MOE_V2_REPLICATE_SHARED_EXPERT.get())


def replica_groups_for_tp_dp(ep: int, attn_tp_size: int) -> tuple[tuple[int, ...], ...]:
    """Contiguous rank-ordered token replica groups partitioning ``range(ep)``."""
    if ep < 1 or attn_tp_size < 1 or ep % attn_tp_size != 0:
        raise ValueError(f"attn_tp_size={attn_tp_size} must evenly divide ep={ep}")
    return tuple(
        tuple(range(start, start + attn_tp_size))
        for start in range(0, ep, attn_tp_size)
    )


def squeeze_channel_scale(
    scale: Optional[torch.Tensor], experts: int, channels: int
) -> Optional[torch.Tensor]:
    """Return a 2-D ``[experts, channels]`` view for per-channel scales, or None.

    Accepts ``[E, N]`` or ``[E, 1, ..., 1, N]`` (such as ``gmm_v2``'s 4-D
    ``[E, 1, 1, N]`` layout). Multi-block scales are rejected instead of being
    silently flattened.
    """
    if scale is None or not isinstance(scale, torch.Tensor):
        return None
    s = scale
    while s.ndim > 2:
        if s.shape[1] != 1:
            return None
        s = s.squeeze(1)
    if s.shape != (experts, channels):
        return None
    return s


def _release_storage(tensor: torch.Tensor) -> None:
    try:
        tensor.untyped_storage().resize_(0)
    except RuntimeError:
        # Non-resizable storages (e.g. numpy-backed) are freed via refcount.
        pass


def _materialize_fp32_scale(
    experts: torch.nn.Module,
    param_name: str,
    buf_name: str,
    num_local_experts: int,
    channels: int,
    *,
    keep_param_storage: bool = False,
) -> torch.Tensor:
    """Stage a per-channel scale as an owned 2-D ``float32`` base buffer.

    When ``keep_param_storage=False`` (all buckets take ``fused_ep_moe_v2``),
    the original 4-D parameter is rebound to a view of the new buffer so no
    duplicate device allocation is retained and ``param.shape`` remains intact.
    When ``keep_param_storage=True`` (hybrid ``MIN_TOKENS > 0`` fallback to
    ``gmm_v2``), the 4-D parameter keeps its own unaliased device buffer so
    ``torch_tpu`` does not run a view relayout on small-batch ``gmm_v2`` calls.
    """
    param = getattr(experts, param_name)
    old = param.data
    device = old.device
    squeezed = squeeze_channel_scale(old, num_local_experts, channels)
    if squeezed is None:
        raise ValueError(
            f"{param_name} shape {tuple(old.shape)} is not per-channel "
            f"({num_local_experts}, [1...], {channels})"
        )
    # Build via an independent host copy (`copy=True` prevents aliasing when
    # `old` already lives on CPU) so `to(device)` produces an unaliased device
    # buffer that torch_tpu will not re-materialize before every compiled call.
    host_f32 = squeezed.detach().to(device="cpu", dtype=torch.float32, copy=True)
    host_f32 = host_f32.contiguous()
    if not keep_param_storage and old.device.type != "cpu":
        param.data = torch.empty(0, dtype=torch.float32, device=device)
        _release_storage(old)
    del old, squeezed
    table = host_f32.to(device)
    experts.register_buffer(buf_name, table, persistent=False)
    if not keep_param_storage:
        setattr(
            experts,
            param_name,
            torch.nn.Parameter(table.unsqueeze(1).unsqueeze(2), requires_grad=False),
        )
    return table


def _tag_float(value: float) -> str:
    return f"{value:.6g}".replace(".", "_").replace("-", "m").replace("+", "p")


def _replica_groups_tag(groups: tuple[tuple[int, ...], ...]) -> str:
    ep = sum(len(g) for g in groups)
    width = len(groups[0])
    if groups == replica_groups_for_tp_dp(ep, width):
        return f"rg{len(groups)}x{width}"
    digest = hashlib.sha1(repr(groups).encode("ascii")).hexdigest()[:8]
    return f"rg_{digest}"


def _op_key(
    ep: int,
    topk: int,
    renormalize: bool,
    act_fn: str,
    scoring_fn: str,
    routed_scaling_factor: float,
    capacity: int,
    sharded_plan: bool,
    dispatch: str,
    agq_min_local_tokens: int,
    token_replica_groups: tuple[tuple[int, ...], ...],
    axis_name: str = DEFAULT_MESH_AXIS,
) -> tuple:
    norm_groups = tuple(tuple(int(r) for r in g) for g in token_replica_groups)
    # `agq_min_local_tokens` only governs all-gather dispatch.
    norm_agq = int(agq_min_local_tokens) if dispatch == "all_gather" else 0
    return (
        int(ep),
        int(topk),
        bool(renormalize),
        str(act_fn),
        str(scoring_fn),
        float(routed_scaling_factor),
        int(capacity),
        bool(sharded_plan),
        str(dispatch),
        norm_agq,
        norm_groups,
        str(axis_name),
    )


def _op_name(
    ep: int,
    topk: int,
    renormalize: bool,
    act_fn: str,
    scoring_fn: str,
    routed_scaling_factor: float,
    capacity: int,
    sharded_plan: bool,
    dispatch: str,
    agq_min_local_tokens: int,
    token_replica_groups: tuple[tuple[int, ...], ...],
    axis_name: str = DEFAULT_MESH_AXIS,
) -> str:
    rg_tag = _replica_groups_tag(token_replica_groups)
    agq_tag = f"_agq{agq_min_local_tokens}" if dispatch == "all_gather" else ""
    return (
        f"sglang_tpu_pallas::fused_ep_moe_v2_fp8_ep{ep}_k{topk}"
        f"_r{int(renormalize)}_{act_fn}_{scoring_fn}"
        f"_s{_tag_float(routed_scaling_factor)}_c{capacity}"
        f"_sp{int(sharded_plan)}_{dispatch}{agq_tag}_{rg_tag}_{axis_name}"
    )


@functools.cache
def _get_mesh(ep: int, axis_name: str = DEFAULT_MESH_AXIS):
    from torch_tpu._internal.pallas import get_pallas_mesh

    return get_pallas_mesh((axis_name,), (ep,))


def _export_op(name, fn, *, mesh, input_partition_specs, output_partition_specs):
    from sglang_tpu.pallas_jax_op import cpu_export_jax_op

    return cpu_export_jax_op(
        name,
        fn,
        mesh=mesh,
        input_partition_specs=input_partition_specs,
        output_partition_specs=output_partition_specs,
    )


def _fake_like_x(x: torch.Tensor, *_args) -> torch.Tensor:
    # Output has the same local shape and dtype as `x`. Registering this fake
    # avoids re-running `jax.export` for every MoE layer during Dynamo tracing.
    return torch.empty_like(x)


def _build_op(
    ep: int,
    topk: int,
    renormalize: bool,
    act_fn: str,
    scoring_fn: str,
    routed_scaling_factor: float,
    capacity: int,
    sharded_plan: bool,
    dispatch: str,
    agq_min_local_tokens: int,
    token_replica_groups: tuple[tuple[int, ...], ...],
    axis_name: str = DEFAULT_MESH_AXIS,
) -> Callable:
    import jax
    import jax.numpy as jnp
    from jax.sharding import PartitionSpec as P

    from sglang_tpu.moe.pallas.fused_moe_v2 import WeightFormat, fused_ep_moe_v2

    kernel_fn = _KERNEL_FN if _KERNEL_FN is not None else fused_ep_moe_v2
    mesh = _get_mesh(ep, axis_name)
    kernel_kwargs: dict[str, Any] = dict(
        topk=topk,
        renormalize=renormalize,
        mesh=mesh,
        capacity=capacity,
        block=None,
        ragged_stride=None,
        weight_format=WeightFormat.FP8,
        act_fn=act_fn,
        sharded_plan=sharded_plan,
        scoring_fn=scoring_fn,
        routed_scaling_factor=routed_scaling_factor,
        token_replica_groups=token_replica_groups,
        dispatch=dispatch,
    )
    if dispatch == "all_gather":
        kernel_kwargs["agq_min_local_tokens"] = agq_min_local_tokens

    def _fused_ep_moe_v2_fp8(
        x: jax.Array,
        w1: jax.Array,
        w2: jax.Array,
        w1_scale: jax.Array,
        w2_scale: jax.Array,
        gating: jax.Array,
        rank: jax.Array,
    ) -> jax.Array:
        return kernel_fn(
            x,
            w1,
            w2,
            w1_scale,
            w2_scale,
            gating.astype(jnp.float32),
            rank=rank,
            **kernel_kwargs,
        )

    sharded = P(axis_name)
    op = _export_op(
        _op_name(
            ep,
            topk,
            renormalize,
            act_fn,
            scoring_fn,
            routed_scaling_factor,
            capacity,
            sharded_plan,
            dispatch,
            agq_min_local_tokens,
            token_replica_groups,
            axis_name,
        ),
        _fused_ep_moe_v2_fp8,
        mesh=mesh,
        input_partition_specs=(sharded,) * 7,
        output_partition_specs=(sharded,),
    )
    if hasattr(op, "register_fake"):
        op.register_fake(_fake_like_x)
    return op


def _get_op(*key) -> Callable:
    op = _OPS.get(key)
    if op is not None:
        return op
    with _OPS_LOCK:
        op = _OPS.get(key)
        if op is None:
            op = _build_op(*key)
            _OPS[key] = op
    return op


@contextlib.contextmanager
def kernel_override(kernel_fn: Callable):
    """Test helper swapping ``fused_ep_moe_v2`` for ops built in this scope."""
    global _KERNEL_FN
    with _OPS_LOCK:
        saved_fn, saved_ops = _KERNEL_FN, dict(_OPS)
        _KERNEL_FN = kernel_fn
        _OPS.clear()
    try:
        yield
    finally:
        with _OPS_LOCK:
            _KERNEL_FN = saved_fn
            _OPS.clear()
            _OPS.update(saved_ops)


def _smem_capacity_bytes() -> int:
    try:
        from jax.experimental.pallas import tpu as pltpu

        return int(pltpu.get_tpu_info().smem_capacity_bytes)
    except Exception:  # CPU host or JAX unavailable
        return 1024 * 1024


def _token_gather_smem_bytes(capacity: int) -> int:
    try:
        from sglang_tpu.moe.pallas.fused_moe_v2.host import token_gather_smem_bytes

        return int(token_gather_smem_bytes(capacity))
    except Exception:
        # 2 SMEM windows of (capacity // ROWBLK * ...) ints when JAX is absent;
        # `token_gather_smem_bytes(128)` is 5 KiB (2 * 640 * 4 bytes).
        return 0


def _resolve_traced_rank() -> Optional[Callable]:
    try:
        from sglang_tpu.rank_local import traced_rank
    except ImportError:
        return None
    return traced_rank


def is_qwen_sparse_moe(module: torch.nn.Module) -> bool:
    """True for ``Qwen2MoeSparseMoeBlock`` (and subclasses) without importing models."""
    return (
        any(cls.__name__ == "Qwen2MoeSparseMoeBlock" for cls in type(module).__mro__)
        and getattr(module, "experts", None) is not None
        and getattr(module, "gate", None) is not None
        and getattr(module, "topk", None) is not None
    )


def layer_skip_reason(moe: torch.nn.Module) -> Optional[str]:
    """Why a Qwen MoE layer keeps ``gmm_v2`` even when the switch is on."""
    if getattr(moe, "is_nextn", False):
        return "NextN/MTP draft layer"
    return None


def unmet_global_requirements(parallel, exec_ctx, a2a_backend) -> list[str]:
    """Process-wide requirements for the initial ``fused_ep_moe_v2`` bridge."""
    ep = int(parallel.moe_ep_size)
    tp = int(parallel.tp_size)
    world = int(parallel.world_group.world_size)
    attn_dp = int(parallel.attn_dp_size)
    attn_dp_enabled = bool(getattr(parallel, "attn_dp_enabled", attn_dp > 1))
    attn_cp = int(getattr(parallel, "attn_cp_size", 1))
    layernorm_sp = bool(getattr(parallel, "enable_layernorm_sp", False))
    moe_args = exec_ctx.moe
    features = exec_ctx.features
    requirements = (
        (f"expert parallel size > 1 (got EP={ep})", ep > 1),
        (
            f"pipeline parallel size 1 (got PP={parallel.pp_size})",
            int(parallel.pp_size) == 1,
        ),
        (
            f"attention DP disabled (got attn_dp_size={attn_dp}; DP-local Qwen "
            "dispatch is not wired yet)",
            attn_dp == 1 and not attn_dp_enabled,
        ),
        (
            f"EP == TP == world size (got EP={ep}, TP={tp}, world={world})",
            ep == tp and ep == world,
        ),
        (
            f"attention CP size 1 (got attn_cp_size={attn_cp}; --dcp-size is allowed)",
            attn_cp == 1,
        ),
        ("layernorm sequence parallelism disabled", not layernorm_sp),
        ("no MoE all-to-all backend", a2a_backend.is_none()),
        (
            "EPLB and redundant experts disabled",
            not moe_args.enable_eplb and not moe_args.ep_num_redundant_experts,
        ),
        (
            "--init-expert-location trivial (experts in logical order)",
            moe_args.init_expert_location == "trivial",
        ),
        (
            "--enable-return-routed-experts off (fused kernel routes in-kernel)",
            not features.enable_return_routed_experts,
        ),
        (
            "--expert-distribution-recorder-mode unset (fused kernel routes in-kernel)",
            moe_args.expert_distribution_recorder_mode is None,
        ),
    )
    return [desc for desc, ok in requirements if not ok]


def unmet_layer_requirements(
    moe: torch.nn.Module,
    *,
    ep: int,
    boundary: Any,
    capacity: int,
    dispatch: str,
    smem_bytes: Optional[int] = None,
    replicate_shared_expert: Optional[bool] = None,
) -> list[str]:
    """Per-layer requirements (empty when every contract holds)."""
    reasons: list[str] = []
    experts = moe.experts
    if getattr(moe, "enable_shared_expert_fusion", False) or getattr(
        moe, "num_fused_shared_experts", 0
    ):
        reasons.append("no fused shared experts")
    if getattr(moe, "_tpu_fused_moe_decode_ready", False):
        reasons.append("layer not already prepared for fused_moe_decode")
    if getattr(experts, "handles_moe_reduction", False):
        reasons.append(
            "layer not already claimed by fused-RS "
            "(pass --moe-runner-backend pallas_tpu)"
        )
    if getattr(experts, "weight_block_size", None) is not None:
        reasons.append("channelwise FP8 runtime scales (--tpu-fp8-runtime channelwise)")

    w1 = getattr(experts, "w13_weight", None)
    w2 = getattr(experts, "w2_weight", None)
    w1_scale = getattr(experts, "w13_weight_scale", None)
    w2_scale = getattr(experts, "w2_weight_scale", None)
    if w1 is None or w2 is None:
        reasons.append("w13_weight and w2_weight present")
    elif (
        w1.ndim != 3
        or w2.ndim != 3
        or w1.dtype != torch.float8_e4m3fn
        or w2.dtype != torch.float8_e4m3fn
    ):
        reasons.append(
            "3-D float8_e4m3fn w13_weight and w2_weight "
            f"(got {getattr(w1, 'dtype', None)} {tuple(w1.shape)}, "
            f"{getattr(w2, 'dtype', None)} {tuple(w2.shape)})"
        )
    else:
        e_local, hidden, two_inter = (int(d) for d in w1.shape)
        inter = two_inter // 2
        if two_inter % 2 != 0 or tuple(w2.shape) != (e_local, inter, hidden):
            reasons.append(
                f"gmm_v2 [E, K, N] weight shapes (got w1={tuple(w1.shape)}, "
                f"w2={tuple(w2.shape)})"
            )
        if e_local * ep != int(moe.num_experts):
            reasons.append(
                f"even expert split over EP={ep} "
                f"(num_experts={moe.num_experts}, local={e_local})"
            )
        if (
            hidden < _HIDDEN_LANE_BLOCK
            or hidden % _HIDDEN_LANE_BLOCK != 0
            or hidden > _HIDDEN_MAX_BLOCKS * _HIDDEN_LANE_BLOCK
        ):
            reasons.append(
                f"hidden={hidden} must be a multiple of {_HIDDEN_LANE_BLOCK} "
                f"in [{_HIDDEN_LANE_BLOCK}, {_HIDDEN_MAX_BLOCKS * _HIDDEN_LANE_BLOCK}]"
            )
        if inter < _HIDDEN_LANE_BLOCK or inter % _HIDDEN_LANE_BLOCK != 0:
            reasons.append(
                f"intermediate={inter} must be a positive multiple of "
                f"{_HIDDEN_LANE_BLOCK}"
            )
        if squeeze_channel_scale(w1_scale, e_local, two_inter) is None:
            reasons.append(
                f"per-channel w13_weight_scale ({e_local}, [1...], {two_inter})"
            )
        if squeeze_channel_scale(w2_scale, e_local, hidden) is None:
            reasons.append(f"per-channel w2_weight_scale ({e_local}, [1...], {hidden})")

    if (
        getattr(experts, "w13_bias", None) is not None
        or getattr(experts, "w2_bias", None) is not None
        or getattr(experts, "w13_weight_bias", None) is not None
        or getattr(experts, "w2_weight_bias", None) is not None
    ):
        reasons.append("no expert biases (not wired through fused_ep_moe_v2 op)")

    runner_cfg = getattr(experts, "moe_runner_config", None)
    if runner_cfg is None:
        reasons.append("experts.moe_runner_config present")
    else:
        if not getattr(runner_cfg, "is_gated", False):
            reasons.append("gated MoE activation")
        act = getattr(runner_cfg, "activation", None)
        if act not in _ACT_FNS:
            reasons.append(f"activation in {_ACT_FNS} (got {act!r})")
        if getattr(runner_cfg, "apply_router_weight_on_input", False):
            reasons.append("apply_router_weight_on_input=False")
        if getattr(runner_cfg, "no_combine", False):
            reasons.append("no_combine=False")
        if getattr(runner_cfg, "swiglu_limit", None) is not None:
            reasons.append("swiglu_limit=None (clamped SiLU limit not wired)")

    topk_cfg = getattr(moe.topk, "topk_config", None)
    if topk_cfg is None:
        reasons.append("topk.topk_config present")
    else:
        if getattr(topk_cfg, "custom_routing_function", None) is not None:
            reasons.append("no custom_routing_function")
        num_groups = getattr(topk_cfg, "num_expert_group", None) or 1
        topk_group = getattr(topk_cfg, "topk_group", None) or 0
        if (
            getattr(topk_cfg, "use_grouped_topk", False)
            and num_groups > 1
            and topk_group < num_groups
        ):
            reasons.append("no grouped top-k routing")
        scoring = getattr(topk_cfg, "scoring_func", "softmax")
        if scoring not in _SCORING_FNS:
            reasons.append(f"scoring_func in {_SCORING_FNS} (got {scoring!r})")
        if getattr(topk_cfg, "correction_bias", None) is not None:
            reasons.append("no e_score_correction_bias (not wired yet)")
        scale = getattr(topk_cfg, "routed_scaling_factor", None)
        scale_val = 1.0 if scale is None else float(scale)
        if (
            getattr(topk_cfg, "apply_routed_scaling_factor_on_output", False)
            and scale_val != 1.0
        ):
            reasons.append(
                "apply_routed_scaling_factor_on_output=False when scale != 1"
            )

    if not getattr(moe, "reduce_results", False):
        if boundary is None:
            reasons.append(
                "owning StageBoundary (ffn_boundary) when moe.reduce_results=False"
            )
        elif (
            getattr(getattr(boundary, "declaration", None), "row_transport", None)
            is not None
        ):
            reasons.append("StageBoundary without row_transport")

    shared = getattr(moe, "shared_expert", None)
    if shared is not None:
        down_proj = getattr(shared, "down_proj", None)
        if down_proj is None:
            reasons.append("shared_expert.down_proj present")
        else:
            _, _, shared_err = _shared_expert_needs_all_reduce(down_proj)
            if shared_err is not None:
                reasons.append(shared_err)
            elif (
                replicate_shared_expert_enabled()
                if replicate_shared_expert is None
                else bool(replicate_shared_expert)
            ) and not _is_down_proj_replicated(down_proj):
                reasons.append(
                    "replicated shared_expert "
                    "(SGLANG_TPU_FUSED_EP_MOE_V2_REPLICATE_SHARED_EXPERT=1 "
                    "requires parallel_group='replicated' at model construction)"
                )

    if dispatch == "all_gather":
        cap_smem = _smem_capacity_bytes() if smem_bytes is None else int(smem_bytes)
        gather_bytes = _token_gather_smem_bytes(capacity)
        needed = _SMEM_OVERHEAD_BYTES + gather_bytes
        if needed > cap_smem:
            reasons.append(
                f"SMEM budget >= {needed} B for capacity={capacity} (chip has {cap_smem} B)"
            )

    return reasons


def prepare_moe_layer_for_fused_ep_v2(
    moe: torch.nn.Module,
    *,
    ep: int,
    ep_rank: int,
    attn_tp_size: int,
    boundary: Any = None,
    capacity: Optional[int] = None,
    sharded_plan: Optional[bool] = None,
    dispatch: Optional[str] = None,
    agq_min_local_tokens: Optional[int] = None,
    min_tokens: Optional[int] = None,
    replicate_shared_expert: Optional[bool] = None,
    axis_name: str = DEFAULT_MESH_AXIS,
    smem_bytes: Optional[int] = None,
) -> bool:
    """Prepare one ``Qwen2MoeSparseMoeBlock`` for ``fused_ep_moe_v2``.

    Returns ``False`` for layers explicitly skipped (e.g. NextN draft layers),
    ``True`` when armed, and raises ``ValueError`` if a target layer fails any
    kernel contract so misconfigurations never silently fall back.
    """
    if getattr(moe, READY_ATTR, False):
        return True
    skip = layer_skip_reason(moe)
    if skip is not None:
        logger.info(
            "SGLANG_TPU_USE_FUSED_EP_MOE_V2: layer %s keeps gmm_v2 (%s).",
            getattr(moe, "layer_id", "?"),
            skip,
        )
        return False

    cap = selected_capacity() if capacity is None else int(capacity)
    sp = selected_sharded_plan() if sharded_plan is None else bool(sharded_plan)
    disp = selected_dispatch() if dispatch is None else str(dispatch)
    agq = (
        selected_agq_min_local_tokens()
        if agq_min_local_tokens is None
        else int(agq_min_local_tokens)
    )
    min_tok = selected_min_tokens() if min_tokens is None else int(min_tokens)
    if min_tok < 0:
        raise ValueError(f"min_tokens must be >= 0, got {min_tok}")
    rep_shared = (
        replicate_shared_expert_enabled()
        if replicate_shared_expert is None
        else bool(replicate_shared_expert)
    )

    unmet = unmet_layer_requirements(
        moe,
        ep=ep,
        boundary=boundary,
        capacity=cap,
        dispatch=disp,
        smem_bytes=smem_bytes,
        replicate_shared_expert=rep_shared,
    )
    if unmet:
        raise ValueError(
            "SGLANG_TPU_USE_FUSED_EP_MOE_V2=1, but MoE layer "
            f"{getattr(moe, 'layer_id', '?')} cannot run fused_ep_moe_v2: needs "
            + "; ".join(unmet)
        )

    experts = moe.experts
    topk_cfg = moe.topk.topk_config
    runner_cfg = experts.moe_runner_config
    scale_raw = getattr(topk_cfg, "routed_scaling_factor", None)
    routed_scale = 1.0 if scale_raw is None else float(scale_raw)
    groups = replica_groups_for_tp_dp(ep, attn_tp_size)

    key = _op_key(
        ep=ep,
        topk=int(topk_cfg.top_k),
        renormalize=bool(topk_cfg.renormalize),
        act_fn=str(runner_cfg.activation),
        scoring_fn=str(getattr(topk_cfg, "scoring_func", "softmax")),
        routed_scaling_factor=routed_scale,
        capacity=cap,
        sharded_plan=sp,
        dispatch=disp,
        agq_min_local_tokens=agq,
        token_replica_groups=groups,
        axis_name=axis_name,
    )
    # Build and cache the custom op before mutating any layer parameters so a
    # failure leaves the layer on its original `gmm_v2` tensors.
    _get_op(*key)

    e_local, hidden, two_inter = (int(d) for d in experts.w13_weight.shape)
    keep_4d = min_tok > 0
    _materialize_fp32_scale(
        experts,
        "w13_weight_scale",
        W1_SCALE_BUF,
        e_local,
        two_inter,
        keep_param_storage=keep_4d,
    )
    _materialize_fp32_scale(
        experts,
        "w2_weight_scale",
        W2_SCALE_BUF,
        e_local,
        hidden,
        keep_param_storage=keep_4d,
    )
    device = experts.w13_weight.device
    rank_tensor = torch.tensor([[int(ep_rank)]], dtype=torch.int32).to(device)
    experts.register_buffer(RANK_BUF, rank_tensor, persistent=False)

    shared = getattr(moe, "shared_expert", None)
    shared_replicated = False
    if shared is not None and ep > 1:
        needs_ar, _, _ = _shared_expert_needs_all_reduce(shared.down_proj)
        shared_replicated = not needs_ar
    if shared_replicated and min_tok > 0:
        _maybe_materialize_shared_expert_decode_shards(
            shared, ep=ep, ep_rank=int(ep_rank)
        )

    setattr(moe, _KEY_ATTR, key)
    setattr(moe, _RANK_ATTR, int(ep_rank))
    setattr(moe, MIN_TOKENS_ATTR, min_tok)
    setattr(moe, REPLICATED_SHARED_ATTR, shared_replicated)
    setattr(moe, "_derived_weight_cache_error", DERIVED_WEIGHT_CACHE_ERROR)
    setattr(moe, READY_ATTR, True)
    if not getattr(moe, "reduce_results", False) and boundary is not None:
        setattr(boundary, MIN_TOKENS_ATTR, min_tok)
        setattr(boundary, SUMMED_ATTR, True)
    return True


def _map_mlp_to_ffn_boundary(model: torch.nn.Module) -> dict[int, Any]:
    """Map ``id(decoder_layer.mlp)`` -> ``decoder_layer.ffn_boundary``."""
    mapping: dict[int, Any] = {}
    for module in model.modules():
        mlp = getattr(module, "mlp", None)
        boundary = getattr(module, "ffn_boundary", None)
        if mlp is not None and boundary is not None:
            mapping[id(mlp)] = boundary
    return mapping


def prepare_model_for_fused_ep_moe_v2(model: torch.nn.Module) -> int:
    """Prepare every eligible Qwen FP8 MoE layer on ``model``. Returns count."""
    global _TRACED_RANK
    if not is_fused_ep_moe_v2_enabled():
        return 0
    layers = [m for m in model.modules() if is_qwen_sparse_moe(m)]
    if not layers:
        logger.warning(
            "SGLANG_TPU_USE_FUSED_EP_MOE_V2=1: %s has no Qwen2MoeSparseMoeBlock "
            "layers; no layers were armed.",
            type(model).__name__,
        )
        return 0

    from sglang.srt.layers.moe import get_moe_a2a_backend
    from sglang.srt.runtime_context import get_exec, get_parallel

    parallel = get_parallel()
    unmet = unmet_global_requirements(parallel, get_exec(), get_moe_a2a_backend())
    if unmet:
        raise ValueError("SGLANG_TPU_USE_FUSED_EP_MOE_V2=1 needs " + "; ".join(unmet))

    ep = int(parallel.moe_ep_size)
    ep_rank = int(parallel.moe_ep_rank)
    attn_tp_size = int(getattr(parallel, "attn_tp_size", parallel.tp_size))
    cap = selected_capacity()
    sp = selected_sharded_plan()
    disp = selected_dispatch()
    agq = selected_agq_min_local_tokens()
    min_tok = selected_min_tokens()
    rep_shared = replicate_shared_expert_enabled()
    _TRACED_RANK = _resolve_traced_rank()
    boundaries = _map_mlp_to_ffn_boundary(model)

    armed = 0
    sharded_shared_fallbacks = 0
    sample_key = None
    for moe in layers:
        if prepare_moe_layer_for_fused_ep_v2(
            moe,
            ep=ep,
            ep_rank=ep_rank,
            attn_tp_size=attn_tp_size,
            boundary=boundaries.get(id(moe)),
            capacity=cap,
            sharded_plan=sp,
            dispatch=disp,
            agq_min_local_tokens=agq,
            min_tokens=min_tok,
            replicate_shared_expert=rep_shared,
        ):
            armed += 1
            sample_key = getattr(moe, _KEY_ATTR)
            shared = getattr(moe, "shared_expert", None)
            if shared is not None and hasattr(shared, SHARED_GATE_UP_SHARD_BUF):
                sharded_shared_fallbacks += 1

    if armed:
        logger.info(
            "SGLANG_TPU_USE_FUSED_EP_MOE_V2: armed %d/%d MoE layers "
            "(op=%s, ep_rank=%d, capacity=%d, sharded_plan=%s, dispatch=%s, "
            "agq_min_local_tokens=%d, min_tokens=%d, replicate_shared_expert=%s, "
            "shared_decode_shards=%d).",
            armed,
            len(layers),
            _op_name(*sample_key),
            ep_rank,
            cap,
            sp,
            disp,
            agq,
            min_tok,
            rep_shared,
            sharded_shared_fallbacks,
        )
    return armed


def _real_row_count(forward_batch: Any) -> Optional[torch.Tensor]:
    if forward_batch is None:
        return None
    getter = getattr(forward_batch, "moe_num_token_non_padded", None)
    if callable(getter):
        return getter()
    return getattr(forward_batch, "num_token_non_padded", None)


def _gating_logits(
    moe: torch.nn.Module,
    hidden_states: torch.Tensor,
    num_real: Optional[torch.Tensor],
) -> torch.Tensor:
    gate_out = moe.gate(hidden_states)
    logits = gate_out[0] if isinstance(gate_out, tuple) else gate_out
    logits = logits.float()
    if num_real is None:
        return logits
    rows = torch.arange(
        logits.shape[0], device=logits.device, dtype=num_real.dtype
    ).unsqueeze(1)
    return logits.masked_fill(rows >= num_real, float("-inf"))


def _rank_operand(experts: torch.nn.Module, ep_rank: int, ep: int) -> torch.Tensor:
    if ep > 1 and _TRACED_RANK is not None:
        traced = _TRACED_RANK(ep_rank, group_size=ep)
        if traced is not None:
            return traced.to(dtype=torch.int32).reshape(1, 1)
    return getattr(experts, RANK_BUF)


def _is_down_proj_replicated(down_proj: Any) -> bool:
    """True when ``down_proj`` stores unsharded weights with no multi-rank TP group."""
    _, tp_size = get_group_rank_size(getattr(down_proj, "tp_group", None))
    if int(tp_size) > 1:
        return False
    in_size = getattr(down_proj, "input_size", None)
    in_part = getattr(down_proj, "input_size_per_partition", None)
    if in_size is not None and in_part is not None and int(in_part) != int(in_size):
        return False
    return True


def _maybe_materialize_shared_expert_decode_shards(
    shared_expert: Any, *, ep: int, ep_rank: int
) -> bool:
    """Stage owned contiguous ``1/ep`` slices of an unquantized replicated shared expert.

    Used only when ``MIN_TOKENS > 0`` falls back to ``gmm_v2`` so decode reads
    ``1/ep`` of the shared-expert weights (~0.27 GiB vs ~8.6 GiB on Qwen3.8)
    and produces partial sums that combine cleanly in the outer TP all-reduce.
    Returns ``False`` when the layer is quantized, biased, or not evenly
    divisible by ``ep``; callers then fall back to a ``traced_rank`` rank-0 mask.
    """
    if ep <= 1 or not isinstance(shared_expert, torch.nn.Module):
        return False
    if getattr(shared_expert, "_enable_silu_fp4_quant_fusion", False):
        return False
    gate_up = getattr(shared_expert, "gate_up_proj", None)
    down = getattr(shared_expert, "down_proj", None)
    act_fn = getattr(shared_expert, "act_fn", None)
    if gate_up is None or down is None or act_fn is None:
        return False
    if not _is_down_proj_replicated(down):
        return False
    if (
        getattr(gate_up, "bias", None) is not None
        or getattr(down, "bias", None) is not None
    ):
        return False

    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

    if (
        type(getattr(gate_up, "quant_method", None)) is not UnquantizedLinearMethod
        or type(getattr(down, "quant_method", None)) is not UnquantizedLinearMethod
    ):
        return False

    w_gu = getattr(gate_up, "weight", None)
    w_dn = getattr(down, "weight", None)
    float_dtypes = (torch.bfloat16, torch.float16, torch.float32)
    if (
        not isinstance(w_gu, torch.Tensor)
        or not isinstance(w_dn, torch.Tensor)
        or w_gu.ndim != 2
        or w_dn.ndim != 2
        or w_gu.dtype not in float_dtypes
        or w_dn.dtype not in float_dtypes
    ):
        return False

    two_inter, hidden = (int(d) for d in w_gu.shape)
    if two_inter % 2 != 0:
        return False
    inter = two_inter // 2
    if inter <= 0 or inter % ep != 0 or tuple(w_dn.shape) != (hidden, inter):
        return False
    out_sizes = getattr(gate_up, "output_sizes", None)
    if out_sizes is not None and tuple(int(s) for s in out_sizes) != (inter, inter):
        return False

    shard = inter // ep
    start = int(ep_rank) * shard
    device = w_gu.device
    gate_cpu = w_gu.detach().narrow(0, start, shard).to(device="cpu", copy=True)
    up_cpu = w_gu.detach().narrow(0, inter + start, shard).to(device="cpu", copy=True)
    gu_shard = torch.cat((gate_cpu, up_cpu), dim=0).contiguous().to(device)
    dn_shard = (
        w_dn.detach()
        .narrow(1, start, shard)
        .to(device="cpu", copy=True)
        .contiguous()
        .to(device)
    )
    shared_expert.register_buffer(SHARED_GATE_UP_SHARD_BUF, gu_shard, persistent=False)
    shared_expert.register_buffer(SHARED_DOWN_SHARD_BUF, dn_shard, persistent=False)
    return True


def _shared_expert_needs_all_reduce(
    down_proj: Any,
) -> tuple[bool, Any, Optional[str]]:
    """Return ``(needs_all_reduce, tp_group, error_reason)`` for ``down_proj``.

    ``RowParallelLinear`` does not expose a ``tp_size`` attribute; it retains
    ``tp_group`` (``None`` when replicated) and reads the group width through
    ``get_group_rank_size(down_proj.tp_group)``.
    """
    if getattr(down_proj, "reduce_results", True):
        return False, None, None
    tp_group = getattr(down_proj, "tp_group", None)
    _, tp_size = get_group_rank_size(tp_group)
    if int(tp_size) <= 1:
        in_size = getattr(down_proj, "input_size", None)
        in_part = getattr(down_proj, "input_size_per_partition", None)
        if in_size is not None and in_part is not None and int(in_part) < int(in_size):
            return (
                False,
                None,
                "shared_expert.down_proj.tp_group with world_size > 1 for "
                f"partitioned input ({in_part} < {in_size})",
            )
        return False, None, None
    if not hasattr(tp_group, "all_reduce"):
        return False, None, "shared_expert.down_proj.tp_group.all_reduce available"
    return True, tp_group, None


def _forward_reduced_shared_expert(
    moe: torch.nn.Module, hidden_states: torch.Tensor
) -> Optional[torch.Tensor]:
    shared_expert = getattr(moe, "shared_expert", None)
    if shared_expert is None:
        return None
    shared_out = moe._forward_shared_experts(hidden_states, apply_gate=True)
    if shared_out is None:
        return None
    down_proj = shared_expert.down_proj
    needs_ar, tp_group, err = _shared_expert_needs_all_reduce(down_proj)
    if err is not None:
        raise RuntimeError(f"SGLANG_TPU_USE_FUSED_EP_MOE_V2: {err}")
    if needs_ar:
        shared_out = tp_group.all_reduce(shared_out)
    return shared_out


def forward_fused_ep_moe_v2(
    moe: torch.nn.Module,
    hidden_states: torch.Tensor,
    forward_batch: Any = None,
    defer_finalize: bool = False,
) -> torch.Tensor:
    """Run an armed ``Qwen2MoeSparseMoeBlock`` via ``fused_ep_moe_v2``.

    Returns the complete (already-reduced) routed + shared-expert output with
    the same shape as ``hidden_states``.
    """
    if defer_finalize:
        raise RuntimeError(
            "SGLANG_TPU_USE_FUSED_EP_MOE_V2 does not support defer_finalize=True"
        )
    orig_shape = hidden_states.shape
    hidden_dim = orig_shape[-1]
    x = hidden_states.view(-1, hidden_dim)
    if x.shape[0] == 0:
        return hidden_states.new_zeros(orig_shape)

    # Issue the TP-sharded shared expert and its all-reduce before the MoE op
    # (no data dependency between them) so XLA can overlap them.
    shared_out = _forward_reduced_shared_expert(moe, x)

    gating = _gating_logits(moe, x, _real_row_count(forward_batch))
    key = getattr(moe, _KEY_ATTR)
    experts = moe.experts
    op = _get_op(*key)
    out = op(
        x,
        experts.w13_weight,
        experts.w2_weight,
        getattr(experts, W1_SCALE_BUF),
        getattr(experts, W2_SCALE_BUF),
        gating,
        _rank_operand(experts, getattr(moe, _RANK_ATTR), key[0]),
    )
    if shared_out is not None:
        out = out + shared_out
    return out.view(orig_shape)


def _forward_sharded_shared_expert_partial(
    moe: torch.nn.Module, x: torch.Tensor
) -> torch.Tensor:
    shared = moe.shared_expert
    gate_up = torch.nn.functional.linear(x, getattr(shared, SHARED_GATE_UP_SHARD_BUF))
    shared_out = torch.nn.functional.linear(
        shared.act_fn(gate_up), getattr(shared, SHARED_DOWN_SHARD_BUF)
    )
    shared_gate = getattr(moe, "shared_expert_gate", None)
    if shared_gate is not None:
        gate_logits = shared_gate(x)
        if isinstance(gate_logits, tuple):
            gate_logits = gate_logits[0]
        shared_out = torch.sigmoid(gate_logits) * shared_out
    return shared_out


def forward_replicated_shared_fallback(
    moe: torch.nn.Module,
    hidden_states: torch.Tensor,
    forward_batch: Any = None,
    defer_finalize: bool = False,
) -> torch.Tensor:
    """``gmm_v2`` fallback when ``rows < min_tokens`` and ``shared_expert`` is full.

    The outer ``StageBoundary`` (or ``reduce_moe_output`` when
    ``moe.reduce_results=True``) sums all ``EP == TP`` ranks, so adding a full
    replicated ``shared_expert`` output on every rank would multiply it by
    ``TP``. Uses pre-sliced ``1/EP`` weight buffers when staged (zero extra
    decode HBM traffic) and otherwise gates the addition to rank 0 via
    ``_rank_operand`` (identical graph across ranks under direct compilation).
    """
    del forward_batch
    if defer_finalize:
        raise RuntimeError(
            "SGLANG_TPU_FUSED_EP_MOE_V2_REPLICATE_SHARED_EXPERT fallback does not "
            "support defer_finalize=True"
        )
    orig_shape = hidden_states.shape
    hidden_dim = orig_shape[-1]
    x = hidden_states.view(-1, hidden_dim)
    if x.shape[0] == 0:
        return hidden_states.new_zeros(orig_shape)

    shared = getattr(moe, "shared_expert", None)
    use_decode_shards = (
        shared is not None
        and hasattr(shared, SHARED_GATE_UP_SHARD_BUF)
        and hasattr(shared, SHARED_DOWN_SHARD_BUF)
    )
    if shared is None:
        shared_out = None
    elif use_decode_shards:
        shared_out = _forward_sharded_shared_expert_partial(moe, x)
    else:
        shared_out = moe._forward_shared_experts(x, apply_gate=True)

    final_hidden_states = moe._forward_router_experts(x, defer_finalize=False)
    if shared_out is not None:
        if use_decode_shards:
            final_hidden_states = final_hidden_states + shared_out
        else:
            key = getattr(moe, _KEY_ATTR)
            rank_op = _rank_operand(
                moe.experts, int(getattr(moe, _RANK_ATTR)), int(key[0])
            )
            final_hidden_states = torch.where(
                rank_op == 0,
                final_hidden_states + shared_out,
                final_hidden_states,
            )

    if getattr(moe, "reduce_results", False):
        from sglang.srt.layers.moe.utils import reduce_moe_output

        final_hidden_states = reduce_moe_output(final_hidden_states)
    return final_hidden_states.view(orig_shape)
