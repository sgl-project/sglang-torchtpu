# SPDX-License-Identifier: Apache-2.0
# NOTE: do *not* add `from __future__ import annotations` here: the op body's
# parameters must stay annotated with the jax.Array class (torch_tpu's
# jax_op reads the annotations), as in fused_ep_op.py.
"""DeepSeek-V4.1 TP8 layout: one rank's routed experts in one push-kernel call
(SGLANG_TPU_DSV41_LOCAL_EXPERT_MOE, default off).

The TP8 layout runs MoE as EP4 x TP2 with replicated rows: each rank holds
``num_local_experts`` (96) experts' half intermediate slice (moe_tp 2) and every
rank sees every token. Core computes the rank's partial with gmm_v2
(``fused_moe_call``) and ``post_experts_all_reduce`` sums the eight partials.
This module replaces only that local compute: the push kernel at ep = 1 (a
(rank, ep = 1) mesh over the program's devices), over the same local experts, returning the same partial
``sum_k w_k * expert_k(x)`` in x's dtype. The routing, the all-reduce and the
shared expert do not change.

Routing input. The push op takes the precomputed top-k ids and weights
(``hash_topk_ids`` / ``hash_topk_weights``): a pick outside this rank routes
nowhere (id = the local expert count, weight 0) and a row with no local pick
is a padding row (all -inf gating).

Weights. Core's MXFP4 preparation (dsv4_mxfp4_moe) leaves the gmm layout with
the half intermediate (1152) padded to a 512 block (1536); fused_ep_op's
conversions turn it into the K512 push operands, and the kernel's logical trim
runs the 1152 columns alone. ``stack_layers`` can then move several layers'
tables into one stack per table (the Layout-2 verify megakernel's form); each
of those layers keeps reading its own experts in place, at its row base in
the stack (STACK_BASE), through the ``_stacked`` op.
"""

import logging
from threading import Lock
from typing import Callable, Optional

import torch

from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.models.deepseek_v41 import fused_ep as fe

logger = logging.getLogger(__name__)

READY_ATTR = "_tpu_dsv41_local_expert_moe_ready"
_KEY_ATTR = "_tpu_dsv41_local_expert_moe_key"
W1, W2 = "_local_expert_w1", "_local_expert_w2"
W1_SCALE, W2_SCALE = "_local_expert_w1_scale", "_local_expert_w2_scale"
TABLES = (W1, W2, W1_SCALE, W2_SCALE)
# i32 [1]: the table row of this layer's expert 0 when its tables are a stack
# (stack_layers), else None. A buffer, so compiled graphs take it as an input.
STACK_BASE = "_local_expert_stack_base"
_AXIS = "ep"
# fused_moe_v2.kernel.LOGICAL_TRIM_GRAIN (not imported: this module loads without JAX).
LOGICAL_GRAIN = 128
# The push table kernel's dispatch meta holds g <= 125 local experts.
MAX_LOCAL_EXPERTS = 125
# Rows per call are padded to a multiple of this: the push op's one-pass and
# chunked decode combines take multiples of 16.
ROW_ALIGN = 16
# The expert loop's row count: whole f32 / bf16 sublane tiles.
LOOP_ROW_ALIGN = 8
# Largest row bound the loop takes: each visited expert runs on every row, so its
# MXU work grows with rows.
LOOP_MAX_ROWS_CAP = 128

_OPS: dict = {}
_OPS_LOCK = Lock()
_MESH = []
# Tests replace the push op factory (fe.make_fused_ep_moe's contract).
_MOE_FACTORY: Optional[Callable] = None


def is_enabled() -> bool:
    return bool(tpu_envs.SGLANG_TPU_DSV41_LOCAL_EXPERT_MOE.get())


def live_rows_enabled() -> bool:
    return is_enabled() and bool(tpu_envs.SGLANG_TPU_DSV41_LOCAL_EXPERT_LIVE_ROWS.get())


def _prequant_enabled() -> bool:
    return bool(
        tpu_envs.SGLANG_TPU_DSV41_L2_SP_PREFILL.get()
        and tpu_envs.SGLANG_TPU_DSV41_L2_SP_LOCAL_ROUTER.get()
        and tpu_envs.SGLANG_TPU_DSV41_L2_SP_PREFILL_FP8_MOE_AG.get()
    )


def _moe_row_bound() -> Optional[torch.Tensor]:
    """The forward's MoE padded-row bound (core's topk reads the same one), or None."""
    from sglang.srt.model_executor.forward_context import (
        get_forward_context,
        has_forward_context,
    )

    if not has_forward_context():
        return None
    get_bound = get_forward_context().moe_num_token_non_padded
    return None if get_bound is None else get_bound()


def mask_padding_rows(
    weights: torch.Tensor, local_ids: torch.Tensor, bound: Optional[torch.Tensor]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rows at or past ``bound`` (a device scalar; real rows are a prefix) pick
    no expert: id -1, weight 0. No-op when ``bound`` is None."""
    if bound is None:
        return weights, local_ids
    rows = torch.arange(local_ids.shape[0], device=local_ids.device)
    keep = (rows < bound.reshape(()).to(rows.dtype)).unsqueeze(1)
    return (
        torch.where(keep, weights, torch.zeros_like(weights)),
        torch.where(keep, local_ids, torch.full_like(local_ids, -1)),
    )


def logical_width(inter: int) -> int:
    """The trim width the kernel runs for a logical intermediate ``inter``."""
    return -(-int(inter) // LOGICAL_GRAIN) * LOGICAL_GRAIN


def unmet_global_requirements(*, ep_size: int, pp_size: int, moe_args) -> list:
    """Process-wide conditions (empty when all hold); equal on every rank, so
    checked before any conversion."""
    from sglang_tpu.models.deepseek_v41 import fused_ep_op

    requirements = (
        ("expert parallelism (moe_ep_size > 1)", ep_size > 1),
        ("no pipeline parallelism (every rank loads the same layers)", pp_size == 1),
        (
            "fused EP off (SGLANG_TPU_DSV41_FUSED_EP=0)",
            not fused_ep_op.is_dsv41_fused_ep_enabled(),
        ),
        # The converted buffers have no migration path, and apply takes
        # rank r's local experts as global ids [r * n_local, (r + 1) * n_local).
        (
            "EPLB and redundant experts off",
            not moe_args.enable_eplb and not moe_args.ep_num_redundant_experts,
        ),
        (
            "--init-expert-location trivial (contiguous expert ownership)",
            moe_args.init_expert_location == "trivial",
        ),
    )
    return [name for name, met in requirements if not met]


def unmet_layer_requirements(layer: torch.nn.Module) -> list:
    """Per-layer conditions for converting ``layer`` (empty when all hold)."""
    from sglang_tpu.models.deepseek_v41 import fused_ep_op

    hidden = 2 * int(layer.w13_weight.shape[1]) if layer.w13_weight.dim() == 3 else 0
    inter = int(layer.intermediate_size_per_partition)
    padded = int(layer.w2_weight.shape[1]) * 2 if layer.w2_weight.dim() == 3 else 0
    logical = logical_width(inter)
    n_local = int(layer.num_local_experts)
    runner = layer.moe_runner_config
    clamp = None if runner.swiglu_limit is None else float(runner.swiglu_limit)
    requirements = (
        (
            f"SwiGLU clamped at {fe.SWIGLU_LIMIT} (the kernel's activation)",
            runner.activation == "silu" and clamp == fe.SWIGLU_LIMIT,
        ),
        ("combined output (no_combine off)", not runner.no_combine),
        (
            "FP4 experts in the gmm_v2 block-512 layout",
            fused_ep_op._gmm_fp4_layout(layer, hidden, logical),
        ),
        (
            f"a logical intermediate whose {LOGICAL_GRAIN}-aligned width is "
            "inside the last 512 block",
            0 < inter <= logical < padded and padded - logical < fe.RHS_QB,
        ),
        (
            f"1 to {MAX_LOCAL_EXPERTS} local experts",
            0 < n_local <= MAX_LOCAL_EXPERTS
            and int(layer.w13_weight.shape[0]) == n_local,
        ),
        ("no fused shared experts", not layer.num_fused_shared_experts),
        ("no expert biases", not layer.with_bias),
    )
    return [name for name, met in requirements if not met]


def _program_mesh():
    """The serving program's devices as a (rank, ep = 1) pallas mesh: the op's
    device assignment is the program's (one program holds one), the rows and
    experts are each rank's own (the rank axis is unmentioned in the specs, so
    every rank runs on its own tensors), and the kernels address peers along
    ep alone (``{ep: 0}``, this device)."""
    if not _MESH:
        import torch.distributed as dist
        from torch_tpu._internal.pallas import get_pallas_mesh

        from sglang_tpu.models.deepseek_v41.fused_ep_mesh_check import (
            check_pallas_mesh,
        )

        world = dist.get_world_size()
        mesh = get_pallas_mesh(("rank", _AXIS), (world, 1))
        # Mosaic MESH ids resolve positionally (SGLANG_TPU_DSV41_FUSED_EP_MESH_CHECK).
        check_pallas_mesh(mesh, site="local_expert_moe", whole_chips=False)
        _MESH.append(mesh)
    return _MESH[0]


def _export_op(name, fn, *, mesh, input_partition_specs, output_partition_specs):
    from sglang_tpu.pallas_jax_op import cpu_export_jax_op

    return cpu_export_jax_op(
        name,
        fn,
        mesh=mesh,
        input_partition_specs=input_partition_specs,
        output_partition_specs=output_partition_specs,
    )


def routing_operands(local_ids, weights, n_local: int):
    """``(gating, ids, weights)`` for T rows of top-k: a pick outside this rank
    (-1) routes nowhere (id ``n_local``, weight 0); a row without a local pick
    is a padding row (all -inf gating)."""
    import jax.numpy as jnp

    keep = local_ids >= 0
    live = keep.any(axis=1, keepdims=True)
    gating = jnp.broadcast_to(
        jnp.where(live, jnp.float32(0), -jnp.inf), (local_ids.shape[0], n_local)
    )
    ids = jnp.where(keep, local_ids, n_local).astype(jnp.int32)
    w = jnp.where(keep, weights.astype(jnp.float32), 0.0)
    return gating, ids, w


def _make_jax_fn(
    mesh, n_local: int, logical: int, stacked: bool = False, prequant: bool = False
):
    """The op body. ``stacked``: the four tables are a stack (stack_layers) and
    one more operand, ``base`` [1] i32 after them, is this layer's first row;
    both kernels read the layer in place at base + e. ``prequant``: the input
    activations arrive as pre-quantized ``(x_q, x_scale)`` (float8_e4m3fn
    ``[T, H]`` + float32 ``[T, 1]`` from ``rowquant_fp8``) so the push op skips
    ``rowquant_fp8`` and emits bf16."""
    import jax
    import jax.numpy as jnp
    from jax.sharding import PartitionSpec as P

    factory = _MOE_FACTORY or fe.make_fused_ep_moe
    moes = {}

    def moe_for(topk):
        """The push op for this top-k (traced shapes: the target routes top-6,
        the DSpark draft MoE top-3)."""
        key = int(topk)
        if key not in moes:
            moes[key] = factory(
                mesh,
                ep=1,
                topk=key,
                logical_intermediate_size=logical,
                jit=False,
                expert_format=fe.EXPERT_FORMAT_K512,
                dispatch=fe.DISPATCH_PUSH,
                axis_name=_AXIS,
            )
        return moes[key]

    loop_max_rows = _loop_max_rows()

    def expert_loop(x, local_ids, weights, w1, w2, w1_scale, w2_scale, base):
        from sglang_tpu.models.deepseek_v41.local_expert_loop import build_expert_loop

        t = x.shape[0]
        pad = -t % LOOP_ROW_ALIGN
        if pad:  # padding rows pick nothing: their partial rows stay zero
            x = jnp.pad(x, ((0, pad), (0, 0)))
            local_ids = jnp.pad(local_ids, ((0, pad), (0, 0)), constant_values=-1)
            weights = jnp.pad(weights, ((0, pad), (0, 0)))
        loop = build_expert_loop(
            rows=t + pad,
            topk=local_ids.shape[1],
            n_local=n_local,
            hidden=x.shape[1],
            padded_inter=w2.shape[1],
            logical_inter=logical,
            act_fn=fe.ACT_FN,
            **({"stacked": True} if stacked else {}),
        )
        operands = (x, local_ids, weights, w1, w2, w1_scale, w2_scale)
        operands += (base,) if stacked else ()
        run = jax.shard_map(
            loop,
            mesh=mesh,
            in_specs=(P(),) * len(operands),
            out_specs=P(),
            check_vma=False,
        )
        return run(*operands)[:t]

    def run(x, x_scale, w1, w2, w1_scale, w2_scale, base, local_ids, weights):
        t, k = local_ids.shape
        if x_scale is None and 0 < t <= loop_max_rows:
            return expert_loop(x, local_ids, weights, w1, w2, w1_scale, w2_scale, base)
        if x_scale is not None and 0 < t <= loop_max_rows:
            raise ValueError(
                f"pre-quantized local_expert_moe requires t > {loop_max_rows}, got {t}"
            )
        pad = -t % ROW_ALIGN
        if pad:  # padding rows: no local pick, so all -inf gating
            x = jnp.pad(x, ((0, pad), (0, 0)))
            if x_scale is not None:
                x_scale = jnp.pad(x_scale, ((0, pad), (0, 0)))
            local_ids = jnp.pad(local_ids, ((0, pad), (0, 0)), constant_values=-1)
            weights = jnp.pad(weights, ((0, pad), (0, 0)))
        gating, ids, w = routing_operands(local_ids, weights, n_local)
        # The score bias (selection only; the routing is given) and this rank's
        # index on the size-1 ep axis are constants, not op inputs: an input the
        # traced program never reads is dropped by lowering, which makes
        # direct_compile retain every model input.
        out = moe_for(k)(
            x,
            gating,
            w1,
            w2,
            w1_scale,
            w2_scale,
            jnp.zeros((n_local,), jnp.float32),
            jnp.zeros((1, 1), jnp.int32),
            topk_ids=ids,
            topk_weights=w,
            **({"weight_offset": base} if stacked else {}),
            **(
                {"x_scale": x_scale, "out_dtype": jnp.bfloat16}
                if x_scale is not None
                else {}
            ),
        )
        return out[:t]

    def dsv41_local_expert_moe(
        x: jax.Array,
        w1: jax.Array,
        w2: jax.Array,
        w1_scale: jax.Array,
        w2_scale: jax.Array,
        local_ids: jax.Array,
        weights: jax.Array,
    ) -> jax.Array:
        return run(x, None, w1, w2, w1_scale, w2_scale, None, local_ids, weights)

    def dsv41_local_expert_moe_stacked(
        x: jax.Array,
        w1: jax.Array,
        w2: jax.Array,
        w1_scale: jax.Array,
        w2_scale: jax.Array,
        base: jax.Array,
        local_ids: jax.Array,
        weights: jax.Array,
    ) -> jax.Array:
        return run(x, None, w1, w2, w1_scale, w2_scale, base, local_ids, weights)

    def dsv41_local_expert_moe_prequant(
        x_q: jax.Array,
        x_scale: jax.Array,
        w1: jax.Array,
        w2: jax.Array,
        w1_scale: jax.Array,
        w2_scale: jax.Array,
        local_ids: jax.Array,
        weights: jax.Array,
    ) -> jax.Array:
        return run(x_q, x_scale, w1, w2, w1_scale, w2_scale, None, local_ids, weights)

    def dsv41_local_expert_moe_stacked_prequant(
        x_q: jax.Array,
        x_scale: jax.Array,
        w1: jax.Array,
        w2: jax.Array,
        w1_scale: jax.Array,
        w2_scale: jax.Array,
        base: jax.Array,
        local_ids: jax.Array,
        weights: jax.Array,
    ) -> jax.Array:
        return run(x_q, x_scale, w1, w2, w1_scale, w2_scale, base, local_ids, weights)

    rows = P(_AXIS)
    if prequant:
        if stacked:
            return dsv41_local_expert_moe_stacked_prequant, (rows,) * 9, (rows,)
        return dsv41_local_expert_moe_prequant, (rows,) * 8, (rows,)
    if stacked:
        return dsv41_local_expert_moe_stacked, (rows,) * 8, (rows,)
    return dsv41_local_expert_moe, (rows,) * 7, (rows,)


def _fake_like_x(x, *_args):
    return torch.empty_like(x)


def _fake_like_x_prequant(x_q, *_args):
    return x_q.new_empty(x_q.shape, dtype=torch.bfloat16)


def _loop_max_rows() -> int:
    """SGLANG_TPU_DSV41_LOCAL_EXPERT_LOOP_MAX_ROWS, checked: 0 (off) to LOOP_MAX_ROWS_CAP."""
    rows = int(tpu_envs.SGLANG_TPU_DSV41_LOCAL_EXPERT_LOOP_MAX_ROWS.get())
    if not 0 <= rows <= LOOP_MAX_ROWS_CAP:
        raise ValueError(
            f"SGLANG_TPU_DSV41_LOCAL_EXPERT_LOOP_MAX_ROWS={rows}: expected 0 (off) to "
            f"{LOOP_MAX_ROWS_CAP} (every row runs through every visited expert)"
        )
    return rows


def _op_name(
    n_local: int, logical: int, stacked: bool = False, prequant: bool = False
) -> str:
    loop = _loop_max_rows()
    return (
        f"sglang_tpu_pallas::dsv41_local_expert_moe_g{n_local}_i{logical}"
        f"_c{fe.CAPACITY}_q{fe.RHS_QB}"
        + (f"_loop{loop}" if loop else "")
        + ("_stacked" if stacked else "")
        + ("_prequant" if prequant else "")
    )


def _get_op(
    n_local: int, logical: int, stacked: bool = False, prequant: bool = False
) -> Callable:
    key = (n_local, logical, _loop_max_rows(), stacked, prequant)
    op = _OPS.get(key)
    if op is not None:
        return op
    with _OPS_LOCK:
        op = _OPS.get(key)
        if op is None:
            mesh = _program_mesh()
            fn, in_specs, out_specs = _make_jax_fn(
                mesh, n_local, logical, stacked, prequant
            )
            op = _export_op(
                _op_name(n_local, logical, stacked, prequant),
                fn,
                mesh=mesh,
                input_partition_specs=in_specs,
                output_partition_specs=out_specs,
            )
            if hasattr(op, "register_fake"):
                op.register_fake(_fake_like_x_prequant if prequant else _fake_like_x)
            _OPS[key] = op
    return op


def prepare_layer(
    layer: torch.nn.Module, *, ep_size: int, pp_size: int, moe_args
) -> None:
    """Convert ``layer``'s gmm-layout experts into the push operands and build
    its op; raises when the switch cannot be honored."""
    from sglang_tpu.models.deepseek_v41 import fused_ep_op

    if getattr(layer, READY_ATTR, False):
        return
    unmet = unmet_global_requirements(
        ep_size=ep_size, pp_size=pp_size, moe_args=moe_args
    )
    if not unmet:
        unmet = unmet_layer_requirements(layer)
    if unmet:
        raise ValueError(
            "SGLANG_TPU_DSV41_LOCAL_EXPERT_MOE=1, but MoE layer "
            f"{getattr(layer, 'layer_id', '?')} cannot run it: needs "
            + "; ".join(unmet)
        )
    n_local = int(layer.num_local_experts)
    logical = logical_width(int(layer.intermediate_size_per_partition))
    hidden = 2 * int(layer.w13_weight.shape[1])
    padded = 2 * int(layer.w2_weight.shape[1])
    # Build first (outside Dynamo): a failure leaves the weights as prepared.
    _get_op(n_local, logical)
    if _prequant_enabled():
        _get_op(n_local, logical, prequant=True)
    w1 = fused_ep_op._convert_weight(layer, "w13_weight")
    w2 = fused_ep_op._convert_weight(layer, "w2_weight")
    s1 = fused_ep_op._convert_scale(layer, "w13_weight_scale", k=hidden)
    s2 = fused_ep_op._convert_scale(layer, "w2_weight_scale", k=padded)
    for name, tensor in ((W1, w1), (W2, w2), (W1_SCALE, s1), (W2_SCALE, s2)):
        layer.register_buffer(name, tensor, persistent=False)
    layer.register_buffer(STACK_BASE, None, persistent=False)
    setattr(layer, _KEY_ATTR, (n_local, logical))
    setattr(layer, READY_ATTR, True)
    if not _LOGGED:
        _LOGGED.append(True)
        logger.info(
            "[dsv41] site=local_expert_moe used=True experts=%d logical=%d padded=%d "
            "(push op at ep 1, per-slot nowhere)",
            n_local,
            logical,
            padded,
        )


_LOGGED: list = []


def _leaf_upload(host: torch.Tensor, device: torch.device) -> torch.Tensor:
    out = host.to(device)
    if device.type != "cpu":
        torch.accelerator.synchronize()  # a leaf device buffer before any trace
    return out


def _free(table: torch.Tensor) -> None:
    """Release ``table``'s buffer now (any alias of it reads empty), as
    fused_ep_op._release does."""
    try:
        table.untyped_storage().resize_(0)
    except RuntimeError:  # not resizable (e.g. numpy-backed); dropped by the caller
        pass


def stack_layers(experts: list) -> list:
    """Move the local expert tables of ``experts`` (consecutive layers' prepared
    modules) into one stack per table, layer i's experts at rows [i * n, (i +
    1) * n) of w1 / w2 (n * scale rows of the flat scales): the Layout-2 verify
    megakernel's ``experts_stacked`` form. Each module's tables then ARE the
    stacks and STACK_BASE holds its first row, so ``apply`` reads the layer in
    place; the per-layer buffers are freed, so the device keeps one copy.

    A per-layer view of the stack would not do: torch_tpu hands a custom op a
    non-base view as an as_strided op (eager/tensor_to_buffer.cc GetBuffer),
    i.e. a copy of the layer's tables at every call. Staged on the host and
    uploaded as leaf buffers, as Muse stacks its expert groups (a lazy device
    concatenation stays bound to its sources); each layer's buffer is freed
    once staged, so the device never holds both. Returns the four stacks in
    TABLES order."""
    first = experts[0]
    key = getattr(first, _KEY_ATTR)
    n_local, logical = key
    for module in experts:
        if not getattr(module, READY_ATTR, False) or getattr(module, _KEY_ATTR) != key:
            raise ValueError("stack_layers: layers not prepared alike")
        if getattr(module, STACK_BASE) is not None:
            raise ValueError("stack_layers: a layer's tables are already a stack")
        if getattr(module, W1).shape[0] != n_local:  # the bases count experts
            raise ValueError(f"stack_layers: {W1} holds other than {n_local} experts")
    # Built first (outside Dynamo): a failure leaves the tables as they are.
    _get_op(n_local, logical, stacked=True)
    if _prequant_enabled():
        _get_op(n_local, logical, stacked=True, prequant=True)
    stacks = []
    for name in TABLES:
        parts = [getattr(module, name) for module in experts]
        lead = parts[0]
        if any(p.shape != lead.shape or p.dtype != lead.dtype for p in parts):
            raise ValueError(f"stack_layers: {name} differs across layers")
        raw = lead.dtype == torch.float4_e2m1fn_x2  # staged through uint8
        rows, device = lead.shape[0], lead.device
        host = torch.empty(
            (len(parts) * rows, *lead.shape[1:]),
            dtype=torch.uint8 if raw else lead.dtype,
            device="cpu",
        )
        for i, part in enumerate(parts):
            host[i * rows : (i + 1) * rows].copy_(
                (part.view(torch.uint8) if raw else part).to("cpu")
            )
            _free(part)
        del parts, lead
        stack = _leaf_upload(host.view(torch.float4_e2m1fn_x2) if raw else host, device)
        del host
        for module in experts:
            setattr(module, name, stack)
        stacks.append(stack)
    device = stacks[0].device
    for i, module in enumerate(experts):
        base = torch.tensor([i * n_local], dtype=torch.int32)
        setattr(module, STACK_BASE, _leaf_upload(base, device))
    return stacks


def stacked_together(experts: list, stride: Optional[int] = None) -> bool:
    """Whether ``experts`` (consecutive layers) read one stack of exactly their
    tables, as ``stack_layers(experts)`` (or ``l2_mk_replicas.install_stacked``
    with per-layer expert ``stride = n_local + R``) left them (the bases are not
    read: no device sync)."""
    first = experts[0]
    n_local = getattr(first, _KEY_ATTR)[0]
    per_layer = n_local if stride is None else int(stride)
    w1 = getattr(first, W1)
    return w1.shape[0] == len(experts) * per_layer and all(
        getattr(module, STACK_BASE) is not None and getattr(module, W1) is w1
        for module in experts
    )


def apply(
    layer: torch.nn.Module,
    hidden_states: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    activation: str,
    swiglu_limit: Optional[float],
    no_combine: bool,
    pre_quant_input: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
) -> torch.Tensor:
    """This rank's routed partial ``sum_k w_k * expert_k(x)`` over its local
    experts, in ``hidden_states``' dtype (or bf16 when ``pre_quant_input`` is
    supplied); ``topk_ids`` are global ids (-1 for padding), ``topk_weights``
    the router weights as gmm_v2 would take them."""
    from sglang.srt.runtime_context import get_parallel
    from sglang_tpu.moe.ep_rank import (
        mask_tpu_moe_non_local_experts,
        traced_moe_ep_rank,
    )

    clamp = None if swiglu_limit is None else float(swiglu_limit)
    if activation != "silu" or clamp != fe.SWIGLU_LIMIT or no_combine:
        raise ValueError(
            "SGLANG_TPU_DSV41_LOCAL_EXPERT_MOE runs the kernel's SwiGLU clamped at "
            f"{fe.SWIGLU_LIMIT} and returns the combined partial; got "
            f"activation={activation!r} swiglu_limit={swiglu_limit!r} "
            f"no_combine={no_combine}"
        )
    n_local, logical = getattr(layer, _KEY_ATTR)
    weights, local_ids = mask_tpu_moe_non_local_experts(
        topk_weights,
        topk_ids.to(torch.int32),
        n_local,
        get_parallel().moe_ep_rank,
        traced_ep_rank=traced_moe_ep_rank(),
    )
    if live_rows_enabled():
        weights, local_ids = mask_padding_rows(weights, local_ids, _moe_row_bound())
    tables = [getattr(layer, name) for name in TABLES]
    base = getattr(layer, STACK_BASE)
    stacked = base is not None
    if stacked:  # the layer's rows of a stack, read in place (stack_layers)
        tables.append(base)
    if pre_quant_input is not None:
        if len(pre_quant_input) != 2:
            raise ValueError(
                f"pre_quant_input must be (x_q, x_scale), got len {len(pre_quant_input)}"
            )
        x_q, x_scale = pre_quant_input
        op = (
            _get_op(n_local, logical, stacked=True, prequant=True)
            if stacked
            else _get_op(n_local, logical, prequant=True)
        )
        return op(
            x_q, x_scale, *tables, local_ids.to(torch.int32), weights.to(torch.float32)
        )
    op = _get_op(n_local, logical, stacked=True) if stacked else _get_op(n_local, logical)
    return op(
        hidden_states, *tables, local_ids.to(torch.int32), weights.to(torch.float32)
    )
