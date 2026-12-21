# SPDX-License-Identifier: Apache-2.0
"""Muse Spark megakernels: weight preparation, the torch ops, and the forward hook.

``MuseMegakernel.from_model`` runs once after weight loading, before the KV pool is sized. It
builds the stacked K-major copies the kernels stream (attention, pooler and unpooler in fp8,
the router in bf16) and collects the per-layer expert references sglang already owns. ``forward``
replaces the decoder for decode and DFlash target-verify batches and, with
SGLANG_TPU_MUSE_MK_PREFILL, for extend and mixed batches (the prefill program, prefill/); other
batches keep the native path. The LM head, logits and sampling stay in sglang.

A decode / verify step runs as one jitted program per device: the megakernel (collective, reads
the KV pools) and then ``kv_write_call`` (local, scatters this step's K/V rows into the pools in
place). Steps of more than BASE_STEP_MAX_ROWS rows run the megakernel's row-tiled program.
"""

import logging
import math
from types import SimpleNamespace

import jax
import msgspec
import torch
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P

from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
from sglang.srt.runtime_context import ParallelContext
from sglang_tpu.envs import dev_int
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.kv_pool import (
    TpuFusedMHATokenToKVPool,
    TpuSeqAlongLaneKVPool,
    kv_pack_heads,
)
from sglang_tpu.megakernels.muse_megakernel.common import trace as mk_trace
from sglang_tpu.megakernels.muse_megakernel.common.config import (
    PREFILL_TP,
    ROW_ALIGN,
    MKConfig,
    PFConfig,
)
from sglang_tpu.megakernels.muse_megakernel.common.consts import (
    LANE,
    NEG,
    SMALL,
    SMALL_ROWS,
    UNSHIFTED_MAX,
)
from sglang_tpu.megakernels.muse_megakernel.common.ep_layout import KPERM_BLOCK, kperm
from sglang_tpu.megakernels.muse_megakernel.common.ep_weights import (
    convert_experts_to_ep,
    ep_expert_refs,
)
from sglang_tpu.megakernels.muse_megakernel.common.expert_requant import (
    requant_tpu_nvfp4_experts,
)
from sglang_tpu.megakernels.muse_megakernel.common.moe_mode import (
    MoeMode,
    resolve_moe_mode,
)
from sglang_tpu.megakernels.muse_megakernel.common.packing import coll_fp8_mode
from sglang_tpu.megakernels.muse_megakernel.common.plan import (
    compact_buckets,
    expert_units,
    fit_ring_slots,
    fold_fits,
    n_expert_refs,
)
from sglang_tpu.megakernels.muse_megakernel.common.scratch import (
    WEIGHT_NAMES,
    scratch_vmem_bytes,
)
from sglang_tpu.megakernels.muse_megakernel.decode.spep.kernel import (
    EPArm,
    ep_arm,
    ep_megakernel_call,
)
from sglang_tpu.megakernels.muse_megakernel.decode.tp import kernel as K
from sglang_tpu.megakernels.muse_megakernel.prefill import spep as PF_SP
from sglang_tpu.megakernels.muse_megakernel.prefill import sptp as PF_SPTP
from sglang_tpu.unified_kv_pool import TpuUnifiedSWAKVPool

logger = logging.getLogger(__name__)

# Profiling only: in-kernel region names for xprof (common/trace.py's _TRACE / _TRACE_INNER).
mk_trace._TRACE = tpu_envs.SGLANG_TPU_MK_TRACE_REGIONS.get() >= 1
mk_trace._TRACE_INNER = tpu_envs.SGLANG_TPU_MK_TRACE_REGIONS.get() >= 2

_OP_NS = "sglang_tpu_pallas"
# KV pages per attention chunk: 4 beats 2 on long-context verify steps and is neutral
# at short context; 8+ costs VMEM the expert ring needs.
_CHUNK_PAGES = 4
# Software-pipelined attention, chunks per loop iteration (measured at 500k context): the ring
# holds two iterations in use plus refills in flight, which need >= one iteration of slots
# (32 fp8 SAL chunks; 16 bf16 SAL or fused ones).
_ATTN_STREAMS = {"fused": 4, "sal": 4, "sal_fp8": 8}
# fused: a 16-chunk ring (4 MiB); a deeper one costs dense-ring slots
_FUSED_KV_GROUP = 8
# Larger steps run the row-tiled program: the base program keeps the residual stream, the
# collective pads and the expert outputs in VMEM, so its scratch grows with rows (at 32 rows
# the untiled path spills more and misses tiled INT8 collectives + zero-spill folds).
BASE_STEP_MAX_ROWS = 24
# Row-tiled steps: rows per pass, and the padding unit of their rows.
_ROW_TILE = 16


def _row_tile() -> int:
    return dev_int(tpu_envs.SGLANG_TPU_MUSE_MK_DEV_ROW_TILE, _ROW_TILE)


def _base_step_max_rows() -> int:
    return dev_int(
        tpu_envs.SGLANG_TPU_MUSE_MK_DEV_BASE_STEP_MAX_ROWS, BASE_STEP_MAX_ROWS
    )


def step_rows(n_tokens: int, tp: int, moe_mode: MoeMode) -> int:
    """Padded rows of a step: a multiple of the TP size; row-tiled steps (every EP step) also
    of the row tile (each device then owns rows / tp rows of the expert reduce-scatter and u
    all-gather)."""
    rows = _round_up(n_tokens, tp)
    if rows > _base_step_max_rows() or moe_mode == "ep":
        rows = _round_up(n_tokens, math.lcm(_row_tile(), tp))
    return rows


def _k_major(weight: torch.Tensor) -> torch.Tensor:
    return weight.detach().t().contiguous()


def _fp8_channelwise(w_kn: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """K-major ``[K, N]`` -> fp8 e4m3 ``[K, N]`` and f32 scales ``[N]`` (column amax / 448)."""
    w = w_kn.float()
    scale = (w.abs().amax(dim=0) / 448.0).clamp_min(1e-12)
    return (w / scale).to(torch.float8_e4m3fn), scale


def _stack(tensors: list[torch.Tensor]) -> torch.Tensor:
    return torch.stack(tensors, dim=0)


class _ModelSpec:
    """The loaded model's shapes and constants the kernels need (per device under TP)."""

    def __init__(self, model, *, ep_ranks: int = 1) -> None:
        cfg = model.text_config
        decoder = model.model
        layer0 = decoder.layers[0]
        attn = layer0.self_attn
        moe = layer0.mlp
        self.n_layers = len(decoder.layers)
        self.hidden = cfg.hidden_size
        self.head_dim = attn.head_dim
        self.q_heads = attn.num_heads
        self.kv_heads = attn.num_kv_heads
        self.n_experts = moe.num_experts
        self.top_k = moe.top_k
        self.expert_hidden = moe.expert_hidden_size
        # w2 is [E, I_local, H_e] in the fused-RS expert-TP layout (fp4 packs the last dim);
        # under EP it holds whole experts [E / ep, I, H_e] and the kernels still chunk I / ep
        self.inter_local = moe.experts.w2_weight.shape[1] // ep_ranks
        self.rms_eps = cfg.rms_norm_eps
        self.post_eps = cfg.post_norm_eps
        self.scale_query_by = attn.query_scale
        self.attn_scale = attn.head_dim**-0.5
        self.router_mult = moe.router_multiplier
        self.route_scale = moe.route_scale
        self.router_eps = moe.route_eps
        self.global_layers = tuple(
            i for i, t in enumerate(cfg.layer_types) if t == "full_attention"
        )
        self.window = cfg.sliding_window
        self.rope_layers = tuple(
            i for i, theta in enumerate(cfg.layer_rope_theta) if theta > 0
        )
        if set(self.rope_layers) != set(range(self.n_layers)) - set(self.global_layers):
            raise NotImplementedError("RoPE must be exactly the sliding-window layers")


def _expert_kind(experts) -> str:
    dt = experts.w13_weight.dtype
    if dt == torch.float4_e2m1fn_x2:
        return "fp4"
    if dt == torch.float8_e4m3fn:
        return "fp8"
    raise NotImplementedError(f"unsupported expert weight dtype {dt}")


def _expert_refs(experts, kind: str) -> list[torch.Tensor]:
    """``(w13, w13_scale, w2, w2_scale)`` in the fused-RS expert-TP layout."""
    s13, s2 = experts.w13_weight_scale, experts.w2_weight_scale
    if kind == "fp8" and s13.dim() == 4:
        # channelwise (E, 1, 1, N): give the kernel the (E, 2, N) form the fused-RS path uses
        s13 = s13.reshape(s13.shape[0], 1, s13.shape[-1]).expand(-1, 2, -1).contiguous()
        s2 = s2.reshape(s2.shape[0], 1, s2.shape[-1]).expand(-1, 2, -1).contiguous()
    return [experts.w13_weight, s13, experts.w2_weight, s2]


def _validate_ep_serving(parallel: ParallelContext) -> None:
    """The EP layout replaces the experts the native MoE reads, so every forward must run a
    Muse EP program: decode/spep for decode and verify, prefill/spep for extend."""
    if not (
        parallel.moe_ep_size == parallel.tp_size == parallel.attn_tp_size
        and parallel.moe_tp_size == 1
    ):
        raise NotImplementedError(
            "SGLANG_TPU_MUSE_MOE_MODE=ep: the Muse EP megakernel needs EP across the whole TP "
            f"group, got ep {parallel.moe_ep_size}, moe_tp {parallel.moe_tp_size}, "
            f"tp {parallel.tp_size}"
        )
    if tpu_envs.SGLANG_TPU_MUSE_MK_QBLOCK.get() != KPERM_BLOCK:
        raise NotImplementedError(
            f"SGLANG_TPU_MUSE_MOE_MODE=ep needs SGLANG_TPU_MUSE_MK_QBLOCK={KPERM_BLOCK}"
        )
    required = (
        tpu_envs.SGLANG_TPU_MUSE_MK_PREFILL,
        tpu_envs.SGLANG_TPU_MUSE_MK_PREFILL_SP,
        tpu_envs.SGLANG_TPU_MUSE_MK_SP_EP_LAYOUT,
    )
    missing = [env.name for env in required if not env.get()]
    if missing:
        raise NotImplementedError(
            "SGLANG_TPU_MUSE_MOE_MODE=ep: extend must run prefill/spep on the decode layout; "
            f"set {', '.join(missing)}"
        )


def _ep_wo(
    weight: torch.Tensor, *, rank: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Under EP, the whole o_proj (RowParallel, [H, qd] per rank as loaded) as fp8 K-major
    [tp * qd, H], which prefill/spep reads, this rank's row block of it, which decode reads,
    and their shared per-output-channel scales [H] (one quantization of the whole matrix)."""
    from sglang.srt.distributed import tensor_model_parallel_all_gather

    qd = weight.shape[1]
    mine = _k_major(weight)
    # K-major first, then the rank blocks stacked along dim 0 (rank order)
    gathered = tensor_model_parallel_all_gather(mine, dim=0)
    if not torch.equal(gathered[rank * qd : (rank + 1) * qd], mine):
        raise RuntimeError(
            f"Muse EP: rank {rank}'s block of the gathered wo is not its own"
        )
    whole, scale = _fp8_channelwise(gathered)
    return whole, whole[rank * qd : (rank + 1) * qd].contiguous(), scale


def _kperm_index(n: int, device: torch.device) -> torch.Tensor:
    return torch.as_tensor(kperm(n), dtype=torch.int32, device=device)


def _pool_weight(weight: torch.Tensor, *, ep: bool) -> torch.Tensor:
    """K-major pre_expert_proj [H, H_e / tp] (TP) or, under EP, the whole [H, H_e] replicated
    on every rank with its columns in kperm order (a ColumnParallel shard per rank as loaded)."""
    if not ep:
        return _k_major(weight)
    from sglang.srt.distributed import tensor_model_parallel_all_gather

    whole = _k_major(
        tensor_model_parallel_all_gather(weight.detach().contiguous(), dim=0)
    )
    return whole.index_select(
        1, _kperm_index(whole.shape[1], whole.device)
    ).contiguous()


def _unpool_weight(weight: torch.Tensor, *, ep: bool) -> torch.Tensor:
    """K-major post_expert_proj [H_e, H / tp] (TP) or, under EP, the whole [H_e, H]."""
    if not ep:
        return _k_major(weight)
    from sglang.srt.distributed import tensor_model_parallel_all_gather

    return _k_major(
        tensor_model_parallel_all_gather(weight.detach().contiguous(), dim=0)
    )


# prefill/sptp's replicated operands, in place of the TP slices of the same names
SPTP_WEIGHT_NAMES = ("smalls", "wo", "wpool", "wunpool")


def _append_sptp_weights(
    out: dict[str, list[torch.Tensor]],
    sm: torch.Tensor,
    o_proj: torch.Tensor,
    moe: torch.nn.Module,
) -> None:
    """One layer of prefill/sptp's operands: the whole wo [tp * qd, H], pool [H, H_e] and
    unpool [H_e, H] in fp8, each quantized whole, and a copy of the TP smalls sm with their
    scales. The decode slices keep their own quantization (wo's K is split over ranks)."""
    from sglang.srt.distributed import tensor_model_parallel_all_gather

    whole = {
        "wo": tensor_model_parallel_all_gather(_k_major(o_proj), dim=0),
        "wpool": _k_major(
            tensor_model_parallel_all_gather(
                moe.pre_expert_proj.weight.detach().contiguous(), dim=0
            )
        ),
        "wunpool": _unpool_weight(moe.post_expert_proj.weight, ep=True),
    }
    sm = sm.clone()
    for name, w in whole.items():
        q, scale = _fp8_channelwise(w)
        out[name].append(q)
        sm[SMALL[name + "_s"]] = 0.0
        sm[SMALL[name + "_s"], : scale.numel()] = scale
    out["smalls"].append(sm)


def w4a16_layers_of(kinds: tuple, qblock: int) -> tuple:
    """Layers whose experts the native fused-RS MoE runs as W4A16: the fp4 ones, once
    requantized to qblock (the fp8 layers keep per-channel scales)."""
    return tuple(i for i, k in enumerate(kinds) if k == "fp4") if qblock else ()


def expert_groups_of(kinds: tuple, size: int) -> tuple:
    """[lo, hi) runs of at most ``size`` consecutive fp4 layers (() when size is 0)."""
    if size <= 0:
        return ()
    fp4 = [l for l, k in enumerate(kinds) if k == "fp4"]
    return tuple(
        (fp4[i], fp4[min(i + size, len(fp4)) - 1] + 1) for i in range(0, len(fp4), size)
    )


_EXPERT_PARAMS = ("w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale")


def _stack_expert_groups(decoder, experts: list, groups: tuple) -> list:
    """Per-layer expert refs (4 per layer) -> refs in kernel unit order.

    Each group's slabs are staged on CPU while freeing the replaced per-layer TPU
    parameters immediately, viewed as ``float4_e2m1fn_x2`` on CPU before upload, and
    synchronized as pure leaf PJRT buffers. Avoids TorchTPU 0.2 lazy ``torch.stack``
    concatenation cascades and ``as_strided`` re-materialization of bound fp4 views;
    native FusedMoE receives whole stacks and indexes its layer inside Pallas via
    group_offset[1].
    """
    if not groups:
        return experts
    from sglang_tpu.fp8_moe import _clear_replaced_param

    per_layer = [experts[4 * l : 4 * l + 4] for l in range(len(decoder.layers))]
    experts.clear()
    stacked = {}
    for lo, hi in groups:
        slabs = []
        for j, name in enumerate(_EXPERT_PARAMS):
            first = per_layer[lo][j]
            device = first.device
            dtype = first.dtype
            raw = dtype == torch.float4_e2m1fn_x2
            elem_shape = first.view(torch.uint8).shape if raw else first.shape
            cpu_slab = torch.empty(
                (hi - lo, *elem_shape),
                dtype=torch.uint8 if raw else dtype,
                device="cpu",
            )
            for k, li in enumerate(range(lo, hi)):
                src = per_layer[li][j]
                cpu_slab[k].copy_((src.view(torch.uint8) if raw else src).to("cpu"))
                per_layer[li][j] = None
                _clear_replaced_param(decoder.layers[li].mlp.experts, name)
            st = (cpu_slab.view(dtype) if raw else cpu_slab).to(device=device)
            del cpu_slab
            torch.accelerator.synchronize()
            for k, li in enumerate(range(lo, hi)):
                exp_mod = decoder.layers[li].mlp.experts
                exp_mod.register_buffer(f"_stacked_{name}", st, persistent=False)
                if j == 0:
                    old_go = exp_mod._buffers.get("_tpu_fused_rs_group_offset")
                    if old_go is None:
                        raise RuntimeError(
                            f"layer {li}: stacked experts need the fused-RS group_offset set first"
                        )
                    go0 = int(old_go.reshape(-1)[0].item())
                    exp_mod.register_buffer(
                        "_tpu_fused_rs_group_offset",
                        torch.tensor([go0, k], dtype=torch.int32, device=device),
                        persistent=False,
                    )
            slabs.append(st)
        stacked[lo] = slabs
    out, l = [], 0
    starts = dict(groups)
    while l < len(decoder.layers):
        if l in starts:
            out.extend(stacked[l])
            l = starts[l]
        else:
            out.extend(per_layer[l])
            l += 1
    return out


class MuseMegakernel(torch.nn.Module):
    """Holds the kernels' weights and one compiled op per step shape (decode / verify: rows,
    rows per request, capture; prefill: rows, capture)."""

    def __init__(
        self,
        *,
        geo: _ModelSpec,
        weights: dict,
        experts: list,
        kinds: tuple,
        tp_size: int,
        tp_rank: int,
        max_rows: int,
        max_position: int,
        expert_groups: tuple = (),
        moe_mode: MoeMode,
        prefill: bool = False,
        w4a16_layers: tuple = (),
    ) -> None:
        super().__init__()
        self.geo = geo
        # extend steps run the prefill program
        self.prefill = prefill
        # layers of block-requantized fp4 experts, which the fused-RS MoE runs as W4A16
        self.w4a16_layers = w4a16_layers
        # ep: whole experts per rank in the experts list (the EP megakernel)
        self.moe_mode: MoeMode = moe_mode
        self.kinds = kinds
        self.tp_size = tp_size
        self.max_rows = max_rows
        self.max_position = max_position
        self.expert_groups = expert_groups
        self.chunk_pages = _CHUNK_PAGES
        # the pools' layout: SGLANG_TPU_KV_PACK_HEADS stores the rank's heads in one row
        self.kv_packed = (
            kv_pack_heads(
                geo.kv_heads, geo.head_dim, TpuFusedMHATokenToKVPool.HEAD_DIM_ALIGNMENT
            )
            > 1
        )
        # Buffers so --tpu-compile-tracer direct lifts them as graph inputs; the expert
        # entries alias FusedMoE parameters.
        for name in WEIGHT_NAMES:
            self.register_buffer(f"w_{name}", weights[name], persistent=False)
        # EP: prefill/spep's o-proj reads the whole wo; decode keeps this rank's row block
        self.prefill_whole_wo = "wo_full" in weights
        if self.prefill_whole_wo:
            self.register_buffer("w_wo_full", weights["wo_full"], persistent=False)
        # TP: prefill/sptp's replicated wo / pool / unpool and their smalls
        self.prefill_sptp_weights = "sptp_smalls" in weights
        if self.prefill_sptp_weights:
            for name in SPTP_WEIGHT_NAMES:
                self.register_buffer(
                    f"w_sptp_{name}", weights[f"sptp_{name}"], persistent=False
                )
        for i, t in enumerate(experts):
            self.register_buffer(f"expert_{i}", t, persistent=False)
        self.n_expert_refs = len(experts)
        self.register_buffer(
            "rank_t",
            torch.tensor([tp_rank], dtype=torch.int32, device=weights["smalls"].device),
            persistent=False,
        )
        self._ops: dict = {}

    # ------------------------------------------------------------------ preparation
    @classmethod
    def from_model(cls, model) -> "MuseMegakernel":
        from sglang.srt.runtime_context import get_parallel

        for env in (
            tpu_envs.SGLANG_TPU_MUSE_MK_KPERM,
            tpu_envs.SGLANG_TPU_NVFP4_E4M3_SCALES,
        ):
            # kernel-level only (anvil / numerics): serving weight load has no such layout
            if env.get():
                raise NotImplementedError(
                    f"{env.name}: not supported by the Muse megakernel"
                )
        parallel = get_parallel()
        moe_mode = resolve_moe_mode(parallel.moe_ep_size)
        ep = moe_mode == "ep"
        if ep:
            _validate_ep_serving(parallel)
        elif not (
            parallel.moe_ep_size == 1
            and parallel.moe_tp_size == parallel.tp_size == parallel.attn_tp_size
        ):
            raise NotImplementedError(
                "SGLANG_TPU_MUSE_MOE_MODE=tp: the Muse megakernel needs expert TP across "
                "the whole TP group (EP size 1)"
            )
        # Remote DMA over one host's devices only; rows are padded to the TP size.
        if parallel.tp_size not in (1, 8):
            raise NotImplementedError(
                f"the Muse megakernel runs at TP 1 or 8, got {parallel.tp_size}"
            )
        if parallel.attn_dcp_size != 1:
            raise NotImplementedError("the Muse megakernel reads unstrided page tables")
        prefill = tpu_envs.SGLANG_TPU_MUSE_MK_PREFILL.get()
        if prefill and parallel.tp_size != PREFILL_TP:
            raise NotImplementedError(
                f"SGLANG_TPU_MUSE_MK_PREFILL: the Muse prefill program runs at TP "
                f"{PREFILL_TP}, got {parallel.tp_size}"
            )
        if prefill:
            _check_prefill_setup(ROW_ALIGN)
        geo = _ModelSpec(model, ep_ranks=parallel.moe_ep_size if ep else 1)
        decoder = model.model
        L, H = geo.n_layers, geo.hidden
        Ep = -(-geo.n_experts // LANE) * LANE
        device = decoder.norm.weight.device
        qkvg, wo, wpool, wunpool, wrouter, smalls = [], [], [], [], [], []
        wo_full: list[torch.Tensor] = []  # EP only: the whole wo prefill/spep reads
        # TP prefill (prefill/sptp) only: replicated wo / pool / unpool and their smalls
        sptp_w: dict[str, list[torch.Tensor]] = {n: [] for n in SPTP_WEIGHT_NAMES}
        experts, kinds = [], []
        qblock = tpu_envs.SGLANG_TPU_MUSE_MK_QBLOCK.get()
        if qblock:
            # One copy, before stacking: the native fused-RS MoE (extend, large steps) reads it too.
            for layer in decoder.layers:
                if _expert_kind(layer.mlp.experts) == "fp4":
                    requant_tpu_nvfp4_experts(
                        layer.mlp.experts,
                        qblock,
                        ep_ranks=parallel.moe_ep_size if ep else 0,
                    )
            torch.accelerator.synchronize()
            logger.info("Muse megakernel: fp4 experts requantized to block %d", qblock)
        for layer in decoder.layers:
            attn, moe = layer.self_attn, layer.mlp
            if layer.post_attention_layernorm.weight is not None:
                raise NotImplementedError("affine post-attention norm")
            qkvg.append(
                _k_major(
                    torch.cat([attn.qkv_proj.weight, attn.gate_proj.weight], dim=0)
                )
            )
            if ep:
                whole, mine, wo_scale = _ep_wo(
                    attn.o_proj.weight, rank=parallel.tp_rank
                )
                wo_full.append(whole)
                wo.append(mine)
            else:
                wo.append(_k_major(attn.o_proj.weight))
            wpool.append(_pool_weight(moe.pre_expert_proj.weight, ep=ep))
            wunpool.append(_unpool_weight(moe.post_expert_proj.weight, ep=ep))
            rw = moe.gate.weight.detach()
            rw = rw if rw.shape == (H, geo.n_experts) else rw.t()
            rpad = torch.zeros(H, Ep, dtype=torch.bfloat16, device=device)
            rpad[:, : geo.n_experts] = rw.to(torch.bfloat16)
            wrouter.append(rpad)
            sm = torch.zeros(SMALL_ROWS, H, dtype=torch.float32, device=device)
            S = SMALL
            sm[S["pre_attn_w"]] = layer.input_layernorm.gain()
            sm[S["attn_alpha"]] = (
                layer.post_attention_residual_gate.alpha.float().reshape(-1)
            )
            sm[S["attn_beta"]] = (
                layer.post_attention_residual_gate.beta.float().reshape(-1)
            )
            sm[S["pre_ffn_w"]] = layer.pre_feedforward_layernorm.gain()
            sm[S["post_ffn_w"]] = layer.post_feedforward_layernorm.gain()
            sm[S["ffn_alpha"]] = (
                layer.post_feedforward_residual_gate.alpha.float().reshape(-1)
            )
            sm[S["ffn_beta"]] = (
                layer.post_feedforward_residual_gate.beta.float().reshape(-1)
            )
            pre_expert_w = moe.pre_expert_norm.gain()
            if ep:
                # the pooled width in kperm order, as wpool's columns
                pre_expert_w = pre_expert_w[_kperm_index(geo.expert_hidden, device)]
            sm[S["pre_expert_w"], : geo.expert_hidden] = pre_expert_w
            sm[S["expert_bias"], :Ep] = NEG
            sm[S["expert_bias"], : geo.n_experts] = moe.e_score_correction_bias.float()
            sm[S["post_expert_w"], : geo.expert_hidden] = moe.post_expert_norm.gain()
            # fp8 e4m3 dense copies with per-output-channel scales (the router stays bf16).
            for name, mats in (
                ("wqkvg", qkvg),
                ("wo", wo),
                ("wpool", wpool),
                ("wunpool", wunpool),
            ):
                if ep and name == "wo":
                    # quantized whole in _ep_wo: the row block shares the whole's scales
                    scale = wo_scale
                else:
                    mats[-1], scale = _fp8_channelwise(mats[-1])
                sm[S[name + "_s"], : scale.numel()] = scale
            smalls.append(sm)
            if prefill and not ep:
                _append_sptp_weights(sptp_w, sm, attn.o_proj.weight, moe)
            kind = _expert_kind(moe.experts)
            kinds.append(kind)
            if ep:
                convert_experts_to_ep(moe.experts, kind, geo.inter_local)
                experts.extend(ep_expert_refs(moe.experts))
            else:
                experts.extend(_expert_refs(moe.experts, kind))
        expert_groups = expert_groups_of(
            tuple(kinds), tpu_envs.SGLANG_TPU_MUSE_MK_EXPERT_GROUP.get()
        )
        experts = _stack_expert_groups(decoder, experts, expert_groups)
        rope = decoder.rotary_emb
        rope_tab = torch.cat(
            [
                rope.cos.repeat_interleave(2, dim=1),
                rope.sin.repeat_interleave(2, dim=1),
            ],
            dim=1,
        ).float()
        # Concatenated, not filled in place: an in-place-built tensor bound into the
        # compiled graph is re-materialized every step (torch-tpu 0.2).
        final = torch.cat(
            [
                decoder.norm.gain()[None].float(),
                torch.zeros(7, H, dtype=torch.float32, device=device),
            ]
        )
        weights = {
            "rope": rope_tab,
            "final_norm": final,
            "smalls": _stack(smalls),
            "wqkvg": _stack(qkvg),
            "wo": _stack(wo),
            "wpool": _stack(wpool),
            "wrouter": _stack(wrouter),
            "wunpool": _stack(wunpool),
        }
        if wo_full:
            weights["wo_full"] = _stack(wo_full)
        if prefill and not ep:
            weights.update({f"sptp_{n}": _stack(ts) for n, ts in sptp_w.items()})
        extra = sum(t.numel() * t.element_size() for t in weights.values())
        logger.info(
            "Muse megakernel prepared: %d layers, experts %s, %.2f GiB of K-major copies per device",
            L,
            "/".join(sorted(set(kinds))),
            extra / 2**30,
        )
        mk = cls(
            geo=geo,
            weights=weights,
            experts=experts,
            kinds=tuple(kinds),
            tp_size=parallel.tp_size,
            tp_rank=parallel.tp_rank,
            max_rows=tpu_envs.SGLANG_TPU_MUSE_MK_MAX_ROWS.get(),
            max_position=rope_tab.shape[0],
            expert_groups=expert_groups,
            moe_mode=moe_mode,
            prefill=prefill,
            # under EP no native MoE runs (the experts hold the EP layout)
            w4a16_layers=() if ep else w4a16_layers_of(tuple(kinds), qblock),
        )
        torch.accelerator.synchronize()
        _INSTANCE[:] = [mk]
        _register_op()
        if prefill:
            _register_prefill_op()
        return mk

    def config(
        self,
        *,
        rows: int,
        q: int,
        n_req: int,
        n_page_entries: int,
        page_size: int,
        capture: tuple,
        kv_sal: bool = False,
        kv_sal_fp8: bool = False,
        unified_kv: bool = False,
    ) -> MKConfig:
        g = self.geo
        kv_buf_map, swa_group_map = (
            unified_kv_maps(g.n_layers, g.global_layers) if unified_kv else ((), ())
        )
        opt = tpu_envs.SGLANG_TPU_MUSE_MK_OPT.get()
        fold_env = tpu_envs.SGLANG_TPU_MUSE_MK_FOLD.get()
        # the EP layout runs the row-tiled program at every size
        tiled = rows > _base_step_max_rows() or self.moe_mode == "ep"
        # few-row steps (decode) gather their rows in one round and have nothing to fold
        fold_base = fold_env and n_req * q > 2 and not tiled
        unshifted = 1.02 * g.scale_query_by * g.head_dim * g.attn_scale <= UNSHIFTED_MAX
        chunk_pages = 2 * g.inter_local // page_size if kv_sal else self.chunk_pages
        env_swa_tok = tpu_envs.SGLANG_TPU_MUSE_MK_SAL_SWA_CHUNK_TOKENS.get()
        swa_chunk_pages = (
            (env_swa_tok // page_size if env_swa_tok > 0 else (2 if opt else 0))
            if kv_sal
            else 0
        )
        if swa_chunk_pages >= chunk_pages:
            swa_chunk_pages = 0
        attn_opt = 0
        if opt:
            attn_opt = (
                5
                if (
                    tiled
                    and rows > 64
                    and self.max_position >= _ATTN_HOIST_GLOBAL_MIN_POS
                )
                else 3
            )
        attn_streams = _ATTN_STREAMS[
            ("sal_fp8" if kv_sal_fp8 else "sal") if kv_sal else "fused"
        ]
        n_units = len(
            expert_units(
                SimpleNamespace(
                    n_layers=g.n_layers,
                    expert_groups=self.expert_groups,
                )
            )
        )
        q4 = _q4_tuned(
            opt=opt,
            moe_mode=self.moe_mode,
            rows=rows,
            q=q,
            q_heads=g.q_heads,
            global_layers=g.global_layers,
            expert_kinds=self.kinds,
            n_units=n_units,
            kv_sal=kv_sal,
            swa_chunk_pages=swa_chunk_pages,
            unshifted=unshifted,
            attn_opt=attn_opt,
            attn_streams=attn_streams,
        )
        cfg = MKConfig(
            kv_buf_map=kv_buf_map,
            swa_group_map=swa_group_map,
            hidden=g.hidden,
            head_dim=g.head_dim,
            q_heads=g.q_heads,
            kv_heads=g.kv_heads,
            n_layers=g.n_layers,
            n_experts=g.n_experts,
            top_k=g.top_k,
            expert_hidden=g.expert_hidden,
            inter_local=g.inter_local,
            tp=self.tp_size,
            rms_eps=g.rms_eps,
            post_eps=g.post_eps,
            scale_query_by=g.scale_query_by,
            attn_scale=g.attn_scale,
            router_mult=g.router_mult,
            route_scale=g.route_scale,
            router_eps=g.router_eps,
            window=g.window,
            global_layers=g.global_layers,
            expert_kinds=self.kinds,
            page_size=page_size,
            pages_per_seq=n_page_entries // n_req,
            n_pages_entries=n_page_entries,
            max_position=self.max_position,
            rows=rows,
            rows_per_req=q,
            n_req=n_req,
            capture_layers=capture,
            fold_f=fold_base,
            fold_o=fold_base,
            compact_rows=4 if (opt or rows <= _COMPACT4_MAX_ROWS) else 8,
            topk_iter=opt or rows > 8,
            # SAL chunks are one expert w13 slot row of tokens (the ring is a view of those slots)
            chunk_pages=chunk_pages,
            swa_chunk_pages=swa_chunk_pages,
            allow_kv_ring_fp8=self.moe_mode != "ep"
            and (
                rows <= _KV_RING_FP8_MAX_ROWS
                or (
                    opt
                    and tiled
                    and rows == 128
                    and q in (4, 8)
                    and self.tp_size == 8
                    and tpu_envs.SGLANG_TPU_MUSE_MK_QBLOCK.get() == 256
                    and "fp4" in self.kinds
                    and n_units <= _ARMS5_MAX_UNITS
                )
            ),
            swa_window_table=_swa_window_table(
                kv_sal, n_page_entries, 1 + (max(swa_group_map) if swa_group_map else 0)
            ),
            kv_packed=self.kv_packed and not kv_sal,
            kv_sal=kv_sal,
            kv_sal_fp8=kv_sal_fp8,
            # fp8 cached K (1) and V (2) straight into the MXU in mixed bf16 x fp8 dots
            sal_fp8_dot=tpu_envs.SGLANG_TPU_MK_SAL_FP8_DOT.get()
            if kv_sal and kv_sal_fp8
            else 0,
            expert_groups=self.expert_groups,
            # q and k are RMS-normalized per head: the score bound allows exp without a max
            attn_unshifted=unshifted,
            attn_exp2=unshifted,
            attn_pipe=unshifted and (self.kv_packed or kv_sal),
            attn_streams=attn_streams,
            attn_col_mask=bool(swa_chunk_pages)
            and (opt or tpu_envs.SGLANG_TPU_MUSE_MK_ATTN_COL_MASK.get()),
            fold_attn_scale=(opt or tpu_envs.SGLANG_TPU_MK_FOLD_ATTN_SCALE.get())
            and math.frexp(g.attn_scale)[0] == 0.5,
            kv_group=_FUSED_KV_GROUP,
            row_tile=_row_tile() if tiled else 0,
            ex_opt=opt,
            qblock=tpu_envs.SGLANG_TPU_MUSE_MK_QBLOCK.get(),
            ex_via_fp8=opt,
            bd_n_tile=1024 if opt else 0,
            attn_carry=2 if opt else 0,
            alias_tiled_temps=opt and tiled,
            combine_loop=opt and tiled,
            untiled_max_rows=48 if opt else 128,
            y_quant=dev_int(
                tpu_envs.SGLANG_TPU_MUSE_MK_DEV_Y_QUANT,
                1
                if (
                    opt
                    and (
                        tiled
                        or (
                            self.moe_mode == "tp"
                            and self.tp_size == 8
                            and tpu_envs.SGLANG_TPU_MUSE_MK_QBLOCK.get()
                            and (rows >= 16 or 3 <= n_req * q <= 5)
                        )
                    )
                )
                else 0,
            ),
            alias_oy=tiled,
            alias_p=tiled,
            xfull_packed=False,
            attn_opt=attn_opt,
            # Served QBLOCK TP8 SAL steps: generalize VMEM-Y2 + folds + unpaired Y sends
            # across all q and batch sizes (use_vmem_acc1 eliminates fold spills).
            # Non-QBLOCK steps past 96 rows keep VMEM-Y1 so 128-row LLO temporaries fit.
            tiled_vmem_y=2
            if (
                opt
                and tiled
                and (rows <= 96 or bool(tpu_envs.SGLANG_TPU_MUSE_MK_QBLOCK.get()))
            )
            else (1 if (opt and tiled) else 0),
            tiled_o_rot=opt and tiled,
            tiled_fold=opt and tiled and fold_env,
            pair_ag=dev_int(
                tpu_envs.SGLANG_TPU_MUSE_MK_DEV_PAIR_AG,
                1 if (opt and (tiled or (self.tp_size == 8 and rows >= 32))) else 0,
            ),
            pair_ag_relay=dev_int(
                tpu_envs.SGLANG_TPU_MUSE_MK_DEV_PAIR_AG_RELAY,
                2 if (opt and tiled and self.moe_mode != "ep" and rows >= 256) else 0,
            ),
            alias_u_padu=bool(
                dev_int(
                    tpu_envs.SGLANG_TPU_MUSE_MK_DEV_ALIAS_U_PADU,
                    int(opt and tiled and self.moe_mode != "ep"),
                )
            ),
            # Unpaired VMEM-Y sends overlap behind expert groups and avoid a second int8
            # requantization across all QBLOCK tiled shapes.
            tiled_pair_y=dev_int(
                tpu_envs.SGLANG_TPU_MUSE_MK_DEV_TILED_PAIR_Y,
                0
                if (
                    q4
                    or (
                        opt
                        and self.moe_mode == "tp"
                        and self.tp_size == 8
                        and kv_sal
                        and tpu_envs.SGLANG_TPU_MUSE_MK_QBLOCK.get()
                        and "fp4" in self.kinds
                        and n_units <= _ARMS5_MAX_UNITS
                    )
                )
                else _default_tiled_pair_y(rows),
            )
            if (opt and tiled)
            else 0,
            pair_o_rs=bool(
                dev_int(
                    tpu_envs.SGLANG_TPU_MUSE_MK_DEV_PAIR_O_RS,
                    int(opt and (tiled or (self.tp_size == 8 and rows >= 16))),
                )
            ),
            alias_oag_f=opt and tiled,
            sal_kv_split=opt and kv_sal and kv_sal_fp8,
            attn_head_fp8=1 if (opt and kv_sal and kv_sal_fp8) else 0,
            attn_fp8_qk=bool(
                dev_int(
                    tpu_envs.SGLANG_TPU_MUSE_MK_DEV_ATTN_FP8_QK,
                    0,
                )
            ),
            attn_tail=bool(
                dev_int(
                    tpu_envs.SGLANG_TPU_MUSE_MK_DEV_ATTN_TAIL,
                    int(
                        q4
                        or (
                            opt
                            and kv_sal
                            and kv_sal_fp8
                            and tpu_envs.SGLANG_TPU_MK_SAL_FP8_DOT.get() >= 2
                            and swa_chunk_pages > 0
                            and unshifted
                            and attn_opt in (3, 4, 5)
                            and attn_streams % 2 == 0
                            and bool(g.global_layers)
                            and (
                                g.q_heads * q <= 64
                                or (
                                    g.kv_heads == 2
                                    and g.head_dim == 64
                                    and q * (g.q_heads // g.kv_heads) <= 64
                                    and chunk_pages * page_size == 1024
                                )
                            )
                        )
                    ),
                )
            ),
            topk_xpose=bool(opt),
            pair_y_stream=opt and tiled and rows > 64,
            y_send_group_end=bool(
                dev_int(
                    tpu_envs.SGLANG_TPU_MUSE_MK_DEV_Y_SEND_GROUP_END,
                    int(opt and self.moe_mode == "tp"),
                )
            ),
            ex_w2_stage=opt and tiled,
            # fp8 x fp8 expert LHS loses accuracy at R >= 256 (8K cc=64 verify).
            ex_lhs_fp8=1 if (opt and (tiled or rows >= 32) and rows <= 128) else 0,
            expert_chunk=dev_int(
                tpu_envs.SGLANG_TPU_MUSE_MK_DEV_EXPERT_CHUNK,
                64 if (opt and tiled and rows > 128) else 32,
            ),
        )
        ex_split = (
            4
            if (
                opt
                and n_units <= _ARMS5_MAX_UNITS
                and (
                    rows >= _EXPERT_SPLIT_MIN_ROWS
                    or (bool(cfg.qblock) and not tiled and rows >= 16)
                )
            )
            else 0
        )
        use_c8 = tiled or not cfg.ex_w2_stage
        cfg = msgspec.structs.replace(
            cfg,
            expert_split=ex_split,
            compact_arms=_compact_arms(
                rows, n_units, opt=opt, expert_split=ex_split, use_c8=use_c8
            ),
            compact_rows=(
                8
                if (opt and ex_split > 0 and use_c8)
                else (
                    4
                    if (opt and n_units <= _ARMS5_MAX_UNITS)
                    or (not opt and rows <= _COMPACT4_MAX_ROWS)
                    else 8
                )
            ),
            ex_issue_pairs=n_units <= _ARMS5_MAX_UNITS
            and (rows <= _COMPACT4_MAX_ROWS or (opt and not tiled)),
            ex_bd_all=opt and not tiled,
            ex_nocomp=bool(dev_int(tpu_envs.SGLANG_TPU_MUSE_MK_DEV_EX_NOCOMP, 0)),
        )
        can_ex_pair = bool(
            self.moe_mode != "ep"
            and cfg.qblock
            and cfg.compact_rows > 0
            and n_units <= _ARMS5_MAX_UNITS
            and (cfg.ex_opt if tiled else cfg.ex_issue_pairs)
            and (not cfg.split_rows or cfg.split_rows in compact_buckets(cfg))
        )
        dev_ex_pair = tpu_envs.SGLANG_TPU_MUSE_MK_DEV_EX_PAIR.get()
        use_ex_pair = can_ex_pair if dev_ex_pair is None else bool(dev_ex_pair)
        cfg = msgspec.structs.replace(
            cfg,
            ex_pair=use_ex_pair,
            # odd-start pairs are slower on the untiled b8 program
            ex_pair_odd=tiled
            and use_ex_pair
            and bool(dev_int(tpu_envs.SGLANG_TPU_MUSE_MK_DEV_EX_PAIR_ODD, 1)),
            ex_pair16=tiled
            and use_ex_pair
            and rows >= 128
            and bool(dev_int(tpu_envs.SGLANG_TPU_MUSE_MK_DEV_EX_PAIR16, 1)),
        )
        # TP QBLOCK with stacked experts: prefer depth-5 expert ring (two pairs in flight)
        # while keeping the KV ring at depth 3, falling back to depth 3 when VMEM is tight.
        qblock_tp = bool(
            opt
            and self.moe_mode == "tp"
            and cfg.qblock
            and "fp4" in self.kinds
            and n_units <= _ARMS5_MAX_UNITS
        )
        # INT8 on both the expert outputs and the residual path accumulates
        # too much rounding error in the first verification layer. Retain INT8
        # for the larger expert exchange only. Size the VMEM pads accordingly.
        if (
            qblock_tp
            and self.tp_size == 8
            and cfg.qblock == 256
            and tiled
            and kv_sal_fp8
            and q in (4, 8)
            and rows <= 128
        ):
            cfg = msgspec.structs.replace(cfg, bf16_collectives=True)
        if cfg.tiled_fold and tiled:
            do_fold = n_req * q > 2 and not (
                cfg.single_row_coll and n_req * q <= cfg.few_rows_max
            )
            cfg = msgspec.structs.replace(
                cfg,
                tiled_vmem_pads=True,
                fold_o=do_fold,
                fold_f=do_fold,
            )
        dev_ex_depth = tpu_envs.SGLANG_TPU_MUSE_MK_DEV_EXPERT_DEPTH.get()
        vmem_limit = (
            dev_int(
                tpu_envs.SGLANG_TPU_MUSE_MK_DEV_OPT_VMEM_LIMIT_KIB,
                (
                    _Q4_OPT_ALIASED_VMEM_LIMIT
                    if (q4 or qblock_tp)
                    else _OPT_ALIASED_VMEM_LIMIT
                )
                // 2**10,
            )
            * 2**10
        )
        if tiled:
            cfg = msgspec.structs.replace(cfg, vmem_limit_bytes=vmem_limit)
            plans = []
            if cfg.qblock and cfg.tiled_vmem_pads:
                # Under QBLOCK, tile_loops runs all VMEM-pads passes as runtime loops
                # with unstrided scale scratch and aliased pad_f/o_send/fold_stage under
                # vmem_trim. Prefer VMEM-Y2 + folds + depth-5 (keeping ring >= 5, or
                # ring = 3 at R=192) before stepping down to depth-3 (R=256) or VMEM-Y1.
                b_vy2_d5 = (
                    dev_int(
                        tpu_envs.SGLANG_TPU_MUSE_MK_DEV_TILED_VY2_BUDGET_MIB,
                        _Q4_OPT_BASE_VMEM_BUDGET // 2**20,
                    )
                    * 2**20
                )
                b_vy2_hi = (
                    dev_int(
                        tpu_envs.SGLANG_TPU_MUSE_MK_DEV_TILED_VY2_BUDGET_MIB,
                        _Q4_TILED_VY2_VMEM_BUDGET // 2**20,
                    )
                    * 2**20
                )
                loops_budget = (
                    dev_int(
                        tpu_envs.SGLANG_TPU_MUSE_MK_DEV_TILE_LOOPS_BUDGET_MIB,
                        _TILE_LOOPS_VMEM_BUDGET // 2**20,
                    )
                    * 2**20
                )
                c_tl_trim = msgspec.structs.replace(
                    cfg,
                    tile_loops=True,
                    vmem_trim=True,
                )
                if cfg.tiled_vmem_y >= 2:
                    if (q4 or qblock_tp) and dev_ex_depth is None:
                        b_vy2_d5_lg = (
                            dev_int(
                                tpu_envs.SGLANG_TPU_MUSE_MK_DEV_TILED_VY2_BUDGET_MIB,
                                _Q4_TILED_VY2_D5_LARGE_VMEM_BUDGET // 2**20,
                            )
                            * 2**20
                        )
                        plans += [
                            (
                                c_tl_trim,
                                b_vy2_d5,
                                ((3, 11), (3, 6), (3, 5)),
                                False,
                                _Q4_EXPERT_DEPTH,
                            ),
                        ]
                        if c_tl_trim.kv_ring_fp8 and rows > _KV_RING_FP8_MAX_ROWS:
                            # R=80..128 QBLOCK TP with dedicated 8 MiB fp8 KV ring:
                            # tile_loops + vmem_trim keeps LLO temporaries ~2.5-3.5 MiB,
                            # so ring=6 (58.73 MiB) or ring=5 (56.48 MiB) fits under 63 MiB.
                            b_vy2_d5_kv = (
                                dev_int(
                                    tpu_envs.SGLANG_TPU_MUSE_MK_DEV_TILED_VY2_BUDGET_MIB,
                                    _Q4_TILED_VY2_D5_KV_RING_VMEM_BUDGET // 2**20,
                                )
                                * 2**20
                            )
                            plans.append(
                                (
                                    c_tl_trim,
                                    b_vy2_d5_kv,
                                    ((3, 6), (3, 5)),
                                    False,
                                    _Q4_EXPERT_DEPTH,
                                )
                            )
                        plans.append(
                            (
                                c_tl_trim,
                                b_vy2_hi,
                                ((3, 4),),
                                False,
                                _Q4_EXPERT_DEPTH,
                            ),
                        )
                        if dev_int(
                            tpu_envs.SGLANG_TPU_MUSE_MK_DEV_RING4,
                            int(
                                self.moe_mode != "ep"
                                and coll_fp8_mode(cfg) >= 2
                                and rows >= 256
                            ),
                        ):
                            plans.append(
                                (
                                    c_tl_trim,
                                    _Q4_TILED_VY2_D5_RING4_VMEM_BUDGET,
                                    ((3, 4),),
                                    False,
                                    _Q4_EXPERT_DEPTH,
                                )
                            )
                        plans.append(
                            (
                                c_tl_trim,
                                b_vy2_d5_lg,
                                ((3, 4),),
                                False,
                                _Q4_EXPERT_DEPTH,
                            )
                        )
                    plans.append(
                        (
                            c_tl_trim,
                            loops_budget,
                            ((3, 11), (3, 6), (3, 5), (3, 4)),
                            False,
                            _Q4_EXPERT_DEPTH if (q4 and dev_ex_depth is None) else 0,
                        )
                    )
                vy1_fold = msgspec.structs.replace(c_tl_trim, tiled_vmem_y=1)
                vy1_nofold = msgspec.structs.replace(
                    vy1_fold, fold_o=False, fold_f=False
                )
                vy0 = msgspec.structs.replace(
                    cfg,
                    fold_o=False,
                    fold_f=False,
                    tile_loops=True,
                    tiled_vmem_y=0,
                    tiled_pair_y=0,
                    y_block_send=False,
                    attn_streams=min(cfg.attn_streams, 4),
                    pair_o_rs=False,
                    ex_pair=False if dev_ex_pair is None else cfg.ex_pair,
                    ex_pair_odd=False if dev_ex_pair is None else cfg.ex_pair_odd,
                )
                plans += [
                    (vy1_fold, loops_budget, _TILE_LOOPS_RING_PREFERENCE[:1], False, 0),
                    (vy1_nofold, loops_budget, _TILE_LOOPS_RING_PREFERENCE, False, 0),
                    (vy0, loops_budget, _TILE_LOOPS_RING_PREFERENCE, False, 0),
                ]
            else:
                vys = (
                    (cfg.tiled_vmem_y, 1)
                    if cfg.tiled_vmem_y >= 2
                    else (cfg.tiled_vmem_y,)
                )
                for vy in vys:
                    c_vy = (
                        msgspec.structs.replace(cfg, tiled_vmem_y=vy)
                        if vy != cfg.tiled_vmem_y
                        else cfg
                    )
                    b_vy = (
                        dev_int(
                            tpu_envs.SGLANG_TPU_MUSE_MK_DEV_TILED_VY2_BUDGET_MIB,
                            (
                                _Q4_TILED_VY2_VMEM_BUDGET
                                if q4
                                else _TILED_VY2_VMEM_BUDGET
                            )
                            // 2**20,
                        )
                        * 2**20
                        if vy >= 2
                        else (
                            (
                                _TILED_VPADS_SMALL_VMEM_BUDGET
                                if rows <= 128
                                else _TILED_VPADS_VMEM_BUDGET
                            )
                            if cfg.tiled_vmem_pads
                            else _SCRATCH_VMEM_BUDGET
                        )
                    )
                    plans.append(
                        (
                            c_vy,
                            b_vy,
                            _TILED_DEPTH_RING_PREFERENCE,
                            vy != vys[-1],
                            _Q4_EXPERT_DEPTH if q4 else 0,
                        )
                    )
            if (
                cfg.tiled_vmem_y >= 1
                and cfg.alias_oag_f
                and dev_int(tpu_envs.SGLANG_TPU_MUSE_MK_DEV_YSEND_PLAN, 0)
            ):
                plans.append(
                    (
                        msgspec.structs.replace(
                            cfg,
                            tiled_vmem_y=1,
                            tiled_vmem_pads=False,
                            tiled_o_rot=False,
                            fold_o=False,
                            fold_f=False,
                            pair_ag=0,
                            pair_o_rs=False,
                            tiled_pair_y=0,
                            y_block_send=True,
                            attn_streams=min(cfg.attn_streams, 4),
                        ),
                        _TILED_VY2_VMEM_BUDGET,
                        _TILED_DEPTH_RING_PREFERENCE,
                        True,
                        0,
                    )
                )
            plans.append(
                (
                    msgspec.structs.replace(
                        cfg,
                        tiled_vmem_y=0,
                        tiled_vmem_pads=False,
                        tiled_o_rot=False,
                        fold_o=False,
                        fold_f=False,
                        pair_ag=0,
                        pair_o_rs=False,
                        tiled_pair_y=0,
                        y_block_send=False,
                        attn_streams=min(cfg.attn_streams, 4),
                        ex_pair=False if dev_ex_pair is None else cfg.ex_pair,
                        ex_pair_odd=False if dev_ex_pair is None else cfg.ex_pair_odd,
                    ),
                    _OPT_BASE_VMEM_BUDGET,
                    _TILED_DEPTH_RING_PREFERENCE,
                    False,
                    0,
                )
            )
        elif opt:
            aliased_cfg = msgspec.structs.replace(
                cfg,
                alias_oy=True,
                alias_p=True,
                xfull_packed=True,
                vmem_limit_bytes=vmem_limit,
            )
            opt_budget = (
                dev_int(
                    tpu_envs.SGLANG_TPU_MUSE_MK_DEV_OPT_BASE_BUDGET_MIB,
                    (
                        (
                            _Q4_SMALL_OPT_BASE_VMEM_BUDGET
                            if rows <= 16
                            else _Q4_OPT_BASE_VMEM_BUDGET
                        )
                        if (q4 or qblock_tp)
                        else _OPT_BASE_VMEM_BUDGET
                    )
                    // 2**20,
                )
                * 2**20
            )
            plans = []
            # Cap untiled R >= 32 at 5 ring slots so LLO temporaries stay within the
            # 63 MiB VMEM limit (6 slots overflows q=8 b=4 by 136 KiB and slows q=4 b=8).
            untiled_d5_prefs = ((3, 5),) if rows >= 32 else ((3, 11), (3, 6), (3, 5))
            if (q4 or qblock_tp) and dev_ex_depth is None:
                plans.append(
                    (
                        aliased_cfg,
                        opt_budget,
                        untiled_d5_prefs,
                        False,
                        _Q4_EXPERT_DEPTH,
                    )
                )
            plans += [
                (cfg, _SCRATCH_VMEM_BUDGET, ((3, 11),), False, 0),
                (aliased_cfg, opt_budget, _DEPTH_RING_PREFERENCE, False, 0),
            ]
        else:
            plans = [(cfg, _SCRATCH_VMEM_BUDGET, _DEPTH_RING_PREFERENCE, False, 0)]
        for base_cfg, budget, prefs, step_down_vy, plan_ex_depth in plans:
            ex_depth = plan_ex_depth if dev_ex_depth is None else dev_ex_depth
            for depth, cap in prefs:
                if step_down_vy:
                    if depth < 3:
                        break
                    if cap < 5:
                        continue
                cand_depth = ex_depth or depth
                kv_d = min(depth, cand_depth, 3) if (ex_depth or cand_depth > 3) else 0
                cand_p16 = (
                    False
                    if tpu_envs.SGLANG_TPU_MUSE_MK_DEV_EX_PAIR16.get() is None
                    and cand_depth + 1 < 6
                    else base_cfg.ex_pair16
                )
                cand = msgspec.structs.replace(
                    base_cfg,
                    expert_depth=cand_depth,
                    kv_ring_depth=kv_d,
                    ex_pair=(
                        False
                        if dev_ex_pair is None and cand_depth + 1 < 6
                        else base_cfg.ex_pair
                    ),
                    ex_pair_odd=(
                        False
                        if dev_ex_pair is None and cand_depth + 1 < 6
                        else base_cfg.ex_pair_odd
                    ),
                    ex_pair16=cand_p16,
                )
                allow_nd = bool(
                    dev_int(
                        tpu_envs.SGLANG_TPU_MUSE_MK_DEV_RING4,
                        int(
                            self.moe_mode != "ep"
                            and coll_fp8_mode(cfg) >= 2
                            and rows >= 256
                        ),
                    )
                    and cap == 4
                    and budget == _Q4_TILED_VY2_D5_RING4_VMEM_BUDGET
                )
                slots = fit_ring_slots(cand, cap=cap, allow_non_divisor=allow_nd)
                if (
                    tiled
                    and base_cfg.tiled_vmem_y >= 1
                    and not base_cfg.tile_loops
                    and slots
                    <= dev_int(
                        tpu_envs.SGLANG_TPU_MUSE_MK_DEV_TILED_VY_MIN_SLOTS,
                        _TILED_VY_MIN_SLOTS,
                    )
                ):
                    continue
                # A VMEM-Y plan that only fits with expert depth 1 hides too little expert DMA
                # behind long attention: cc24 x q8 took 127 ms at 512k, slower than cc28 on the
                # streamed-Y plan (125 ms), which gives cc24 110 ms.
                if (
                    tiled
                    and base_cfg.tiled_vmem_y >= 1
                    and depth
                    < dev_int(
                        tpu_envs.SGLANG_TPU_MUSE_MK_DEV_TILED_VY_MIN_DEPTH,
                        _TILED_VY_MIN_DEPTH,
                    )
                ):
                    continue
                cand = msgspec.structs.replace(
                    cand, ring_slots=slots, stream_depth=slots - 1
                )
                if scratch_vmem_bytes(cand) <= budget:
                    if (cand.fold_f or cand.fold_o) and not fold_fits(cand):
                        cand = msgspec.structs.replace(cand, fold_f=False, fold_o=False)
                    # QBLOCK: the chosen plan's VMEM-pads passes run as loops (bit-identical)
                    if cand.qblock and cand.row_tile and cand.tiled_vmem_pads:
                        pipe = (
                            cand.combine_loop
                            and cand.rows > 64
                            and not (cand.fold_o or cand.fold_f)
                        )
                        cand = msgspec.structs.replace(
                            cand,
                            tile_loops=True,
                            pipe_ag=pipe,
                            trim_sems=cand.trim_sems and not pipe,
                        )
                    return cand
        raise ValueError(
            f"no Muse megakernel ring fits the VMEM budget at {rows} rows of {q}"
        )

    def check_kv_pools(self, pool) -> None:
        """Raise unless the KV pools have a layout the kernel reads: bf16 or fp8 SEQ_ALONG_LANE
        pools, or bf16 fused pools with heads packed exactly when the kernel was built for it."""
        if isinstance(pool, TpuUnifiedSWAKVPool) and self.moe_mode == "ep":
            raise NotImplementedError(
                "the EP Muse megakernel does not read TpuUnifiedSWAKVPool's shared KV buffers"
            )
        for p in _layout_pools(pool, self.geo):
            if type(p) is TpuSeqAlongLaneKVPool:
                if p.store_dtype not in (torch.bfloat16, torch.float8_e4m3fn):
                    raise NotImplementedError(
                        f"the Muse megakernel reads bf16 or fp8 SEQ_ALONG_LANE pools, got "
                        f"{p.store_dtype}"
                    )
                continue
            if (
                type(p) is not TpuFusedMHATokenToKVPool
                or p.store_dtype != torch.bfloat16
            ):
                raise NotImplementedError(
                    f"the Muse megakernel reads bf16 fused KV pools, got "
                    f"{type(p).__name__} ({p.store_dtype})"
                )
            if (p.kv_pack_heads > 1) != self.kv_packed:
                raise NotImplementedError(
                    f"KV pool packs {p.kv_pack_heads} heads per row, but the Muse "
                    f"megakernel was built with kv_packed={self.kv_packed}"
                )

    def callable_for(self, cfg: MKConfig):
        arm = ep_arm(cfg.rows) if self.moe_mode == "ep" else None
        if (cfg, arm) not in self._ops:
            self._ops[(cfg, arm)] = _build_callable(cfg, self.tp_size, arm)
        return self._ops[(cfg, arm)]

    def prefill_config(
        self, *, rows: int, capture: tuple, unified_kv: bool = False
    ) -> PFConfig:
        g = self.geo
        sp = tpu_envs.SGLANG_TPU_MUSE_MK_PREFILL_SP.get()
        if sp and self.moe_mode != "ep":
            raise NotImplementedError(
                "SGLANG_TPU_MUSE_MK_PREFILL_SP runs the MoE on whole experts (EP): it needs "
                f"moe_mode ep, got {self.moe_mode}"
            )
        kv_buf_map, swa_group_map = (
            unified_kv_maps(g.n_layers, g.global_layers) if unified_kv else ((), ())
        )
        return PFConfig(
            kv_buf_map=kv_buf_map,
            swa_group_map=swa_group_map,
            hidden=g.hidden,
            head_dim=g.head_dim,
            q_heads=g.q_heads,
            kv_heads=g.kv_heads,
            n_layers=g.n_layers,
            n_experts=g.n_experts,
            top_k=g.top_k,
            expert_hidden=g.expert_hidden,
            tp=self.tp_size,
            rms_eps=g.rms_eps,
            post_eps=g.post_eps,
            scale_query_by=g.scale_query_by,
            attn_scale=g.attn_scale,
            router_mult=g.router_mult,
            route_scale=g.route_scale,
            router_eps=g.router_eps,
            window=g.window,
            global_layers=g.global_layers,
            capture_layers=capture,
            rows=rows,
            expert_groups=self.expert_groups,
            w4a16_layers=self.w4a16_layers,
            sp=sp,
            expert_kinds=tuple(self.kinds) if sp else (),
            sp_ep_layout=sp and tpu_envs.SGLANG_TPU_MUSE_MK_SP_EP_LAYOUT.get(),
        ).validate()

    def prefill_callable_for(self, cfg: PFConfig):
        if cfg not in self._ops:
            self._ops[cfg] = _build_prefill_callable(cfg)
        return self._ops[cfg]

    # ------------------------------------------------------------------ forward
    def handles(self, forward_batch, num_tokens: int) -> bool:
        mode = forward_batch.forward_mode
        if mode.is_decode() or mode.is_target_verify():
            return step_rows(num_tokens, self.tp_size, self.moe_mode) <= self.max_rows
        if self.prefill and mode.is_extend():
            # token buckets (tpu_compile_tokens) must tile the prefill kernels
            if num_tokens % ROW_ALIGN:
                raise ValueError(
                    f"{num_tokens}-token extend step: the Muse prefill program needs "
                    f"multiples of {ROW_ALIGN} tokens (tpu_compile_tokens)"
                )
            # the shared SP attention runs every sequence through one MIXED pass (no DECODE)
            if mode.is_mixed():
                raise NotImplementedError(
                    f"the Muse prefill program runs pure extend batches, got {mode}"
                )
            return True
        return False

    def forward(
        self,
        *,
        embeds: torch.Tensor,
        positions: torch.Tensor,
        forward_batch,
        capture: tuple,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """``embeds [T, H]`` bf16 (all-reduced) -> final-normed hidden ``[T, H]`` (+ aux).

        Runs inside the compiled forward: only tensors and Python ints reach the op.
        """
        from sglang.srt.model_executor.forward_context import get_attn_backend

        backend = get_attn_backend()
        md = backend.forward_metadata
        mode = forward_batch.forward_mode
        if not (mode.is_decode() or mode.is_target_verify()):
            if not (self.prefill and mode.is_extend()):
                raise ValueError(f"the Muse megakernel does not run {mode} steps")
            return self._forward_prefill(
                embeds=embeds, positions=positions, backend=backend, capture=capture
            )
        page_indices = md.page_indices
        swa_page_indices = _swa_tables(md)
        n_req = forward_batch.seq_lens.shape[0]
        T = embeds.shape[0]
        if T % n_req:
            raise ValueError(f"{T} rows do not split evenly over {n_req} requests")
        rows = step_rows(T, self.tp_size, self.moe_mode)
        pad = rows - T
        emb = embeds.to(torch.bfloat16)
        pos = positions.to(torch.int32)
        if pad:
            emb = torch.cat([emb, emb.new_zeros(pad, emb.shape[1])], dim=0)
            pos = torch.cat([pos, pos.new_zeros(pad)], dim=0)
        n_live = md.active_num_tokens.reshape(1).to(torch.int32)
        meta = torch.cat([n_live, self.rank_t], dim=0)
        pool = backend.token_to_kv_pool
        self.check_kv_pools(pool)
        kv = self._kv_operands(pool)
        weights = [getattr(self, f"w_{n}") for n in WEIGHT_NAMES]
        experts = [getattr(self, f"expert_{i}") for i in range(self.n_expert_refs)]
        hidden, aux = torch.ops.sglang_tpu_pallas.muse_megakernel(
            meta,
            pos,
            page_indices,
            swa_page_indices,
            emb,
            weights,
            experts,
            kv,
            T // n_req,
            n_req,
            list(capture),
        )
        return hidden[:T], (aux[:T] if capture else None)

    def _forward_prefill(
        self, *, embeds: torch.Tensor, positions: torch.Tensor, backend, capture: tuple
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        from sglang_tpu.attention_pallas_rpa_batched import (
            TpuPallasRpaBatchedAttnBackend,
        )

        if not isinstance(backend, TpuPallasRpaBatchedAttnBackend):
            raise NotImplementedError(
                f"the Muse prefill program runs batched RPA (pallas_tpu_rpa_batched), got "
                f"{type(backend).__name__}"
            )
        md = backend.forward_metadata
        pool = backend.token_to_kv_pool
        for p in _layout_pools(pool, self.geo):
            if (
                type(p) is not TpuSeqAlongLaneKVPool
                or p.store_dtype != torch.float8_e4m3fn
            ):
                raise NotImplementedError(
                    f"the Muse prefill program reads fp8 SEQ_ALONG_LANE pools, got "
                    f"{type(p).__name__} ({p.store_dtype})"
                )
        swa_page_indices = _swa_tables(md)
        meta = torch.cat([md.active_num_tokens.reshape(1).to(torch.int32), self.rank_t])
        kv = self._kv_operands(pool)
        weights = [
            self.w_wo_full
            if n == "wo" and self.prefill_whole_wo
            else getattr(self, f"w_sptp_{n}")
            if self.prefill_sptp_weights and n in SPTP_WEIGHT_NAMES
            else getattr(self, f"w_{n}")
            for n in WEIGHT_NAMES
        ]
        experts = [getattr(self, f"expert_{i}") for i in range(self.n_expert_refs)]
        hidden, aux = torch.ops.sglang_tpu_pallas.muse_prefill(
            meta,
            positions.to(torch.int32),
            md.kv_lens,
            md.cu_q_lens,
            md.distribution,
            md.page_indices,
            swa_page_indices,
            embeds.to(torch.bfloat16),
            weights,
            experts,
            kv,
            list(capture),
        )
        return hidden, (aux if capture else None)

    def _kv_operands(self, pool) -> list[torch.Tensor]:
        """The programs' KV operands: one buffer per layer, or TpuUnifiedSWAKVPool's shared
        buffers (MKConfig / PFConfig kv_buf_map map layers onto them)."""
        if isinstance(pool, TpuUnifiedSWAKVPool):
            return list(pool.kv_pool.page_buffers())
        return [pool.get_fused_kv_buffer(i) for i in range(self.geo.n_layers)]


# The op implementation runs outside the traced region and needs the prepared weights'
# geometry; one model per process.
_INSTANCE: list = []
_REGISTERED: list = []
_REGISTERED_PREFILL: list = []


def _step_outputs(
    emb: torch.Tensor, capture: list[int]
) -> tuple[torch.Tensor, torch.Tensor]:
    """(hidden [rows, H], aux [rows, ncap * H] or [rows, LANE]) of a decode or prefill step."""
    aux_w = len(capture) * emb.shape[1] if capture else LANE
    return emb.new_empty(emb.shape), emb.new_empty((emb.shape[0], aux_w))


def _register_op() -> None:
    """The one generic op: shapes and the Python ints select (and cache) the compiled kernel."""
    if _REGISTERED:
        return

    @torch.library.custom_op(
        f"{_OP_NS}::muse_megakernel", mutates_args=("kv",), device_types=["tpu"]
    )
    def op(
        meta: torch.Tensor,
        pos: torch.Tensor,
        pf: torch.Tensor,
        psw: torch.Tensor,
        emb: torch.Tensor,
        weights: list[torch.Tensor],
        experts: list[torch.Tensor],
        kv: list[torch.Tensor],
        rows_per_req: int,
        n_req: int,
        capture: list[int],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        mk = _INSTANCE[0]
        kv_sal = is_sal_pool_shape(tuple(kv[0].shape), mk.geo)
        cfg = mk.config(
            rows=emb.shape[0],
            q=rows_per_req,
            n_req=n_req,
            n_page_entries=pf.shape[0],
            page_size=kv[0].shape[-1] if kv_sal else kv[0].shape[1],
            capture=tuple(capture),
            kv_sal=kv_sal,
            kv_sal_fp8=kv_sal and kv[0].dtype == torch.float8_e4m3fn,
            unified_kv=len(kv) != mk.geo.n_layers,
        )
        callable_ = mk.callable_for(cfg)
        with tpu_info_for_cpu_export():
            outs = callable_(meta, pos, pf, psw, emb, *weights, *experts, *kv)
        return outs[0], outs[1]

    @op.register_fake
    def _(meta, pos, pf, psw, emb, weights, experts, kv, rows_per_req, n_req, capture):
        return _step_outputs(emb, capture)

    _REGISTERED.append(True)


def _register_prefill_op() -> None:
    """The extend-step op: the row count and capture select (and cache) the program."""
    if _REGISTERED_PREFILL:
        return

    @torch.library.custom_op(
        f"{_OP_NS}::muse_prefill", mutates_args=("kv",), device_types=["tpu"]
    )
    def op(
        meta: torch.Tensor,
        pos: torch.Tensor,
        kv_lens: torch.Tensor,
        cu_q: torch.Tensor,
        dist: torch.Tensor,
        pf: torch.Tensor,
        psw: torch.Tensor,
        emb: torch.Tensor,
        weights: list[torch.Tensor],
        experts: list[torch.Tensor],
        kv: list[torch.Tensor],
        capture: list[int],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        mk = _INSTANCE[0]
        cfg = mk.prefill_config(
            rows=emb.shape[0],
            capture=tuple(capture),
            unified_kv=len(kv) != mk.geo.n_layers,
        )
        callable_ = mk.prefill_callable_for(cfg)
        with tpu_info_for_cpu_export():
            outs = callable_(
                meta, pos, kv_lens, cu_q, dist, pf, psw, emb, *weights, *experts, *kv
            )
        return outs[0], outs[1]

    @op.register_fake
    def _(meta, pos, kv_lens, cu_q, dist, pf, psw, emb, weights, experts, kv, capture):
        return _step_outputs(emb, capture)

    _REGISTERED_PREFILL.append(True)


# Mosaic's temporaries come on top of the declared scratch and grow with rows per request
# (verify attention): 24 rows of 6 compile at 46.8 MiB declared, 32 rows of 8 overflowed the
# 60 MiB limit at 48.7 MiB (~11.5 MiB of temporaries).
_SCRATCH_VMEM_BUDGET = 48 * 2**20
_OPT_BASE_VMEM_BUDGET = 50 * 2**20
# q4 (_q4_tuned): two pairs in flight need 6 expert slots; the budgets keep the base KV and
# dense rings next to them (anvil sweep at b4/b8/b16 x 128k-768k).
_Q4_EXPERT_DEPTH = 5
_Q4_OPT_BASE_VMEM_BUDGET = 52 * 2**20
# At R <= 16 (b=1 across q=1..8 and q=4 b=4), Mosaic attention temporaries are <= 1.5 MiB
# (44.8 MiB total scoped VMEM at ring=6), so a 55 MiB declared budget fits the 10-slot
# dense ring (52.4 MiB at R=8, 54.0 MiB at R=16) with >6-9 MiB of VMEM headroom below 63 MiB.
_Q4_SMALL_OPT_BASE_VMEM_BUDGET = 55 * 2**20
_Q4_TILED_VY2_VMEM_BUDGET = 56 * 2**20
# R=80..128 QBLOCK TP with dedicated 8 MiB fp8 KV ring (kv_ring_fp8=True):
# q8-b16 declares 58.73 MiB (ring=6) and q4-b32 declares 58.69 MiB (ring=6),
# leaving >=4.27 MiB for tile_loops LLO temporaries under the 63 MiB v7x limit.
_Q4_TILED_VY2_D5_KV_RING_VMEM_BUDGET = 59 * 2**20
# 256-row QBLOCK VMEM-Y2 + depth-5 + ex_pair=1 with lhs aliased onto w13[4:6]
# declares 59.24 MiB (3-slot ring) or 60.24 MiB (4-slot ring under int8 collectives,
# where int8 pad_u shrinks by 0.88 MiB), leaving >=2.76 MiB for tile_loops LLO
# temporaries under the 63 MiB scoped VMEM limit.
_Q4_TILED_VY2_D5_LARGE_VMEM_BUDGET = 60 * 2**20
_Q4_TILED_VY2_D5_RING4_VMEM_BUDGET = 61 * 2**20
_Q4_TUNED_ROWS = (16, 32, 64)
# 32 rows of 8 at that budget needed 60.25 MiB with temporaries; scoped VMEM may go to the
# 62 MiB v7x limit, so the aliased plan takes it rather than a smaller ring.
_OPT_ALIASED_VMEM_LIMIT = 62 * 2**20
# b8 with depth-5 experts and fp8 QK needs 62.06 MiB of scoped VMEM (of 63.94 physical)
_Q4_OPT_ALIASED_VMEM_LIMIT = 63 * 2**20
# On libtpu 0.0.50 (2026-10-07), row-tiled LLO temporaries add ~10.5-11.0 MiB on top of
# declared scratch; capping row-tiled budgets at 50 MiB keeps total scoped VMEM <= 60.5 MiB
# under the 62 MiB v7x limit across rows=48..128 without LLO retry thrashing.
_TILED_VPADS_VMEM_BUDGET = 50 * 2**20
# 128 rows of 8 (P/D decode cc16): the depth-3, 5-slot VMEM-Y plan declares 48.28 MiB, but its
# LLO temporaries take scoped VMEM to 62.08 MiB, over the 62 MiB limit. Under 48 MiB the
# planner takes the depth-3, 3-slot plan (43.53 MiB): 42.3/67.1 ms at 16k/512k (anvil).
_TILED_VPADS_SMALL_VMEM_BUDGET = 48 * 2**20
_TILED_VY2_VMEM_BUDGET = 50 * 2**20
# Dedicated page-shaped fp8 KV ring (8 MiB at depth 3): above 64 rows it evicts
# VMEM-Y2 / folds on large-row TP plans (e.g. q8 r80..r256).
_KV_RING_FP8_MAX_ROWS = 64
_ATTN_HOIST_GLOBAL_MIN_POS = 262144
# Past this, pages_swa stays in HBM and each step reads only the requests' windows of it.
# Whole tables that still fit SMEM are slow: at 1M context q8 cc20/cc24 (640/768 KiB) ran
# 10.8-16.9x slower than with the window table (bit-identical outputs); cc4-cc12 (<=384
# KiB) cost 0-1.1% with it (anvil A/B, device time).
_SMEM_PAGE_TABLES_BUDGET = 512 * 2**10
# A VMEM-Y row-tiled plan squeezed to a 2-slot ring has no prefetch room, and its LLO spill
# slots overflow VMEM (cc28 x q8: 49.5 MiB scratch + 16.2 MiB spills > 63.9 MiB); the
# streamed-Y plan fits there with a 6-slot ring.
_TILED_VY_MIN_SLOTS = 2
# The VMEM-Y plans' shallowest expert prefetch; shallower ones yield to the streamed-Y plan.
_TILED_VY_MIN_DEPTH = 3


def _swa_window_table(kv_sal: bool, n_page_entries: int, n_swa_groups: int = 1) -> bool:
    mode = tpu_envs.SGLANG_TPU_MUSE_MK_SWA_WINDOW_TABLE.get()
    if mode not in ("auto", "0", "1"):
        raise ValueError(f"SGLANG_TPU_MUSE_MK_SWA_WINDOW_TABLE={mode!r}: auto, 0 or 1")
    if mode == "auto":
        # int32 tables: pages_full plus one pages_swa per SWA page group
        return (
            kv_sal
            and (1 + n_swa_groups) * 4 * n_page_entries > _SMEM_PAGE_TABLES_BUDGET
        )
    return mode == "1"


# (expert depth, ring cap): the ring is the largest divisor of the 30 dense tiles per layer up
# to the cap (10, 6, 5, then 3). The folds need a stream depth of at least 3 (fold_fits), so
# 5 slots or more.
_DEPTH_RING_PREFERENCE = ((3, 11), (3, 6), (3, 5), (3, 4), (1, 4))
# Row-tiled steps: deepest expert prefetch, then the largest dense ring that fits.
_TILED_DEPTH_RING_PREFERENCE = tuple((d, s) for d in (3, 1) for s in range(11, 1, -1))
# TP QBLOCK row-tiled steps: prefer depth 5 (two expert pairs in flight) before falling
# back to depth 3 when VMEM is tight (e.g. R=256).
_TILED_QBLOCK_DEPTH_RING_PREFERENCE = tuple(
    (d, s) for d in (5, 3, 1) for s in range(11, 1, -1)
)
# tile_loops plans: depth 3, a 3- or 2-slot ring. Their temporaries are small (256 rows of 8,
# streamed Y: 58.76 MiB declared, 62.50 MiB scoped), but a 6-slot ring overflows the LLO's
# VMEM (176 rows: 56.13 MiB declared, 78.93 MiB used).
_TILE_LOOPS_RING_PREFERENCE = ((3, 4), (3, 2))
_TILE_LOOPS_VMEM_BUDGET = 58 * 2**20
# Measured device step (real geometry, random routing): the 8-row block-diag variant is
# slower than the 4-row one at 8-24 rows and faster once expert_split >= 32 rows.
_COMPACT4_MAX_ROWS = 24
_EXPERT_SPLIT_MIN_ROWS = 32


# Expert operand units (one leaf each in the expert-DMA layer walks) up to which the expert
# loop still fits the instruction memory with a fifth expert variant or paired DMA issue:
# stacked groups of 15 (6 units) fit, per-layer operands (62 units) swap overlays.
_ARMS5_MAX_UNITS = 8


def _compact_arms(
    rows: int,
    n_units: int,
    *,
    opt: bool = True,
    expert_split: int = 0,
    use_c8: bool = True,
) -> tuple:
    """Compact expert row buckets, one code variant each (the full path is one more); a sixth
    variant overflows the instruction memory into overlay swaps."""
    if n_units > _ARMS5_MAX_UNITS:
        return ()
    if opt:
        if rows <= 8:
            return (1, 2, 3, 4)
        return (1, 2, 4, 8) if (expert_split > 0 and use_c8) else (1, 2, 4)
    if rows > _COMPACT4_MAX_ROWS:
        return ()
    return (1, 2, 3, 4) if rows <= 8 else (1, 2, 3, 5)


def _q4_tuned(
    *,
    opt: bool,
    moe_mode: MoeMode,
    rows: int,
    q: int,
    q_heads: int,
    global_layers: tuple,
    expert_kinds: tuple,
    n_units: int,
    kv_sal: bool,
    swa_chunk_pages: int,
    unshifted: bool,
    attn_opt: int,
    attn_streams: int,
) -> bool:
    """4-token verify TP steps of 4, 8 or 16 requests with qblock fp4 experts: paired expert
    arms, depth-5 expert ring, group-end y sends, unpaired row-tiled y blocks, fp8 QK and the
    pipelined attention tail (tuned and measured there only)."""
    return bool(
        opt
        and moe_mode == "tp"
        and q == 4
        and rows in _Q4_TUNED_ROWS
        and tpu_envs.SGLANG_TPU_MUSE_MK_QBLOCK.get()
        and "fp4" in expert_kinds
        and n_units <= _ARMS5_MAX_UNITS
        and kv_sal
        and swa_chunk_pages > 0
        and unshifted
        and attn_opt in (3, 4, 5)
        and q_heads * q <= 64
        and attn_streams % 2 == 0
        and bool(global_layers)
    )


def _default_tiled_pair_y(rows: int) -> int:
    # pair_y_stream requires rows > 64; at <= 64 rows, unpaired y_block_cp overlaps sends
    # behind expert groups without the post-loop pair_y stall or double int8 requant.
    return 0 if rows <= 64 else 2


def unified_kv_maps(
    n_layers: int, global_layers: tuple
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """``(kv_buf_map, swa_group_map)`` matching ``TpuUnifiedSWAKVPool``'s layer assignment:
    global layer i in buffer i, SWA layer j in buffer j % G and page group j // G."""
    gl = set(global_layers)
    full_ids = sorted(gl)
    swa_ids = [i for i in range(n_layers) if i not in gl]
    if not full_ids:
        raise ValueError("TpuUnifiedSWAKVPool needs at least one global layer")
    g = len(full_ids)
    buf = [0] * n_layers
    grp = [0] * n_layers
    for i, layer in enumerate(full_ids):
        buf[layer] = i
    for j, layer in enumerate(swa_ids):
        buf[layer] = j % g
        grp[layer] = j // g
    return tuple(buf), tuple(grp)


def _layout_pools(pool, geo) -> tuple:
    """The KV pools whose layout the programs must accept; a unified pool must also assign
    layers to buffers and SWA groups as unified_kv_maps does."""
    if isinstance(pool, TpuUnifiedSWAKVPool):
        want = unified_kv_maps(geo.n_layers, geo.global_layers)
        got = (
            tuple(pool._buffer_idx(i) for i in range(geo.n_layers)),
            tuple(pool.swa_page_group(i) for i in range(geo.n_layers)),
        )
        if got != want:
            raise ValueError(
                "TpuUnifiedSWAKVPool's layer-to-buffer or SWA-group mapping does not "
                "match the Muse megakernel geometry"
            )
        return (pool.kv_pool,)
    if isinstance(pool, SWAKVPool):
        return (pool.full_kv_pool, pool.swa_kv_pool)
    return (pool,)


def _swa_tables(md) -> torch.Tensor:
    """pages_swa: the SWA page table, or the unified pool's SWA groups' tables back to back."""
    if md.swa_page_indices is None:
        return md.page_indices
    if md.swa_group_page_indices is None:
        return md.swa_page_indices
    return torch.cat(
        [md.swa_page_indices.reshape(1, -1), md.swa_group_page_indices], dim=0
    ).reshape(-1)


def is_sal_pool_shape(shape: tuple, geo) -> bool:
    """SEQ_ALONG_LANE blocks are [pages, 2 * kv_heads, head_dim // pk, pk, page_size]; fused
    pools are [pages, page_size, heads, 2, lanes]."""
    return (
        len(shape) == 5
        and shape[1] == 2 * geo.kv_heads
        and shape[2] * shape[3] == geo.head_dim
        and shape[4] % LANE == 0
    )


def _round_up(n: int, m: int) -> int:
    return -(-n // m) * m


def _export_program(
    body,
    *,
    tp: int,
    n_args: int,
    kv0: int,
    n_out: int,
    tag: str,
    process_group: torch.distributed.ProcessGroup | None = None,
):
    """``body`` (per-device, KV pools from argument ``kv0`` on, returned after ``n_out - L``
    outputs) as one jitted ``shard_map`` program over the TP mesh, exported for torch with
    the pools donated and aliased. process_group: the mesh's group (default: the world)."""
    from torch_tpu._internal.pallas import pallas as pallas_impl

    from sglang_tpu.oneshot_collectives import _get_mesh
    from sglang_tpu.pallas_jax_op import _CpuExportJaxCallable

    mesh = (
        _get_mesh(tp)
        if process_group is None
        else torch.tpu.pallas.get_pallas_mesh(
            ("model",), (tp,), process_group=process_group
        )
    )
    n_kv = n_args - kv0
    sharded = jax.shard_map(
        body,
        mesh=mesh,
        in_specs=(P("model"),) * n_args,
        out_specs=(P("model"),) * n_out,
        check_vma=False,
    )

    def fn(*xs: jax.Array) -> tuple:
        return tuple(sharded(*xs))

    donate = tuple(range(kv0, n_args))
    out_shardings = tuple(NamedSharding(mesh, P("model")) for _ in range(n_out))
    jit_fn = jax.jit(
        fn, donate_argnums=donate, keep_unused=True, out_shardings=out_shardings
    )
    trace_key = pallas_impl._get_kernel_invocation_key(
        f"{tag}_{id(fn)}", [], {"donate": donate}
    )
    callable_ = _CpuExportJaxCallable(
        name=f"jax_{tag}",
        jit_fn=jit_fn,
        trace_key=trace_key,
        mesh=mesh,
        input_partition_specs=(P("model"),) * n_args,
        static_argnums=(),
        donate_argnums=donate,
        input_output_aliases={kv0 + i: n_out - n_kv + i for i in range(n_kv)},
    )
    callable_.sglang_output_shardings = out_shardings
    return callable_


def _check_prefill_setup(align: int) -> None:
    """Refuses at load time what the prefill program would only reject on its first extend
    step (the pool dtype is still checked per step, where the pool is known)."""
    from sglang.srt.runtime_context import get_exec

    kernel = get_exec().kernel
    backend = kernel.prefill_attention_backend or kernel.attention_backend
    if backend != "pallas_tpu_rpa_batched":
        raise NotImplementedError(
            "SGLANG_TPU_MUSE_MK_PREFILL: the prefill program runs batched RPA "
            f"(pallas_tpu_rpa_batched), got {backend}"
        )
    if not tpu_envs.SGLANG_TPU_USE_SEQ_ALONG_LANE_KV.get():
        raise NotImplementedError(
            "SGLANG_TPU_MUSE_MK_PREFILL: the prefill program reads SEQ_ALONG_LANE pools "
            "(SGLANG_TPU_USE_SEQ_ALONG_LANE_KV=1)"
        )
    bad = [t for t in get_exec().graph.tpu_compile_tokens or () if t % align]
    if bad:
        raise NotImplementedError(
            f"SGLANG_TPU_MUSE_MK_PREFILL: tpu_compile_tokens must be multiples of "
            f"{align}, got {bad}"
        )


def _build_callable(cfg: MKConfig, tp: int, ep: EPArm | None = None):
    """The megakernel + KV scatter as one jitted ``shard_map`` program over the TP mesh.

    ep: the EP megakernel's arm (decode/spep), or None for the TP megakernel."""
    B = cfg.n_kv_buffers
    nw = len(WEIGHT_NAMES)
    ne = n_expert_refs(cfg)
    n_args = 5 + nw + ne + B
    kv0 = 5 + nw + ne
    mk = ep_megakernel_call(cfg, arm=ep) if ep else K.megakernel_call(cfg)
    kvw = K.kv_write_call(cfg)

    def body(*xs):
        hid, aux, newkv = mk(*xs)
        pools = kvw(*xs[:4], newkv, *xs[kv0:])
        return (hid, aux, *pools)

    tag = f"r{cfg.rows}_q{cfg.rows_per_req}_n{cfg.n_req}_c{len(cfg.capture_layers)}_p{cfg.pages_per_seq}"
    if cfg.kv_buf_map:
        tag += f"_ukv{B}"
    callable_ = _export_program(
        body,
        tp=tp,
        n_args=n_args,
        kv0=kv0,
        n_out=2 + B,
        tag=f"muse_{f'ep_{ep}_' if ep else ''}megakernel_{tag}",
    )
    logger.info(
        "Muse megakernel built: ep=%s rows=%d q=%d requests=%d capture=%s pages/seq=%d "
        "row_tile=%d ring=%d folds=%s",
        ep,
        cfg.rows,
        cfg.rows_per_req,
        cfg.n_req,
        cfg.capture_layers,
        cfg.pages_per_seq,
        cfg.row_tile,
        cfg.ring_slots,
        cfg.fold_f or cfg.fold_o,
    )
    return callable_


def _build_prefill_callable(cfg: PFConfig):
    """The prefill program (prefill/spep with EP experts, else prefill/sptp) over the TP mesh;
    batched RPA updates the pools in place."""
    B = cfg.n_kv_buffers
    prog = PF_SP if cfg.sp else PF_SPTP
    n_args = PF_SPTP.N_STEP_ARGS + len(WEIGHT_NAMES) + prog.n_expert_refs(cfg) + B
    ukv = f"_ukv{B}" if cfg.kv_buf_map else ""
    callable_ = _export_program(
        prog.build_forward(cfg),
        tp=cfg.tp,
        n_args=n_args,
        kv0=n_args - B,
        n_out=2 + B,
        tag=f"muse_prefill_{'sp' if cfg.sp else 'sptp'}_r{cfg.rows}_c{len(cfg.capture_layers)}{ukv}",
    )
    logger.info(
        "Muse prefill program built: sp=%s rows=%d capture=%s w4a16_layers=%d",
        cfg.sp,
        cfg.rows,
        cfg.capture_layers,
        len(cfg.w4a16_layers),
    )
    return callable_
