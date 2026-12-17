# SPDX-License-Identifier: Apache-2.0
"""TorchTPU custom ops for Wave-9 decode superkernels (Step (a) b1+MoE and Step (b) b1+MoE+b2)."""

# PEP 563 must stay off so cpu_export_jax_op sees concrete jax.Array annotations.

import hashlib
import inspect
import re
from threading import Lock
from typing import Callable, Iterable, Optional, Sequence

import torch

from sglang_tpu.kernels.decode_collective_bridges import (
    SUPPORTED_WORLD_SIZES,
    _get_tp_mesh,
)
from sglang_tpu.muse_megakernel.decode.b1_moe_b2_b16_kernel import (
    b1_moe_b2_replicated_b16_jax,
    b1_moe_b2_rpad_replicated_b16_jax,
    b1_moe_fnorm_replicated_b16_jax,
)
from sglang_tpu.muse_megakernel.decode.b1_moe_b2_k2_kernel import (
    b1_moe_b2_rpad_k2_chip_sharded_jax,
    b1_moe_b2_rpad_k2_replicated_b16_jax,
)
from sglang_tpu.muse_megakernel.decode.b1_moe_b2_kn_kernel import (
    b1_moe_b2_rpad_kn_chip_sharded_jax,
)
from sglang_tpu.muse_megakernel.decode.b1_moe_b2_kernel import (
    b1_moe_b2_chip_sharded_jax,
    b1_moe_b2_rpad_chip_sharded_jax,
    b1_moe_fnorm_chip_sharded_jax,
)
from sglang_tpu.muse_megakernel.decode.b1_moe_kernel import (
    b1_moe_chip_sharded_jax,
    write_decode_kv_unified_6d_stack_jax,
)
from sglang_tpu.muse_megakernel.decode.embed_l0_rpad_kernel import (
    embed_gather_chip_sharded_jax,
    embed_l0_rpad_chip_sharded_jax,
    embed_l0_rpad_replicated_b16_jax,
)

_B1_MOE_LOCK = Lock()
_B1_MOE_B2_OPS: dict[tuple, Callable] = {}
_B1_MOE_B2_B16_OPS: dict[tuple, Callable] = {}
_B1_MOE_B2_B16_RPAD_OPS: dict[tuple, Callable] = {}
_B1_MOE_B2_RPAD_OPS: dict[tuple, Callable] = {}
_B1_MOE_B2_K2_RPAD_OPS: dict[tuple, Callable] = {}
_B1_MOE_B2_K2_B16_RPAD_OPS: dict[tuple, Callable] = {}
_B1_MOE_B2_KN_RPAD_OPS: dict[tuple, Callable] = {}
_B1_MOE_FNORM_OPS: dict[tuple, Callable] = {}
_B1_MOE_FNORM_B16_OPS: dict[tuple, Callable] = {}
_EMBED_GATHER_CHIP_OPS: dict[int, Callable] = {}
_EMBED_L0_RPAD_OPS: dict[tuple, Callable] = {}
_EMBED_L0_RPAD_B16_OPS: dict[tuple, Callable] = {}
_STEP_C_KV_WRITE_OPS: dict[tuple[bool, bool], Callable] = {}
_STEP_C_KV_WRITE_MULTI_6D_OPS: dict[tuple[bool, bool], Callable] = {}
_STEP_C_KV_WRITE_MULTI_6D_LIST_OPS: dict[tuple[bool, bool], Callable] = {}
_STEP_C_KV_WRITE_UNIFIED_6D_STACK_OPS: dict[tuple[int, int, int, bool, bool], Callable] = {}
_STEP_C_KV_WRITE_MULTI_5D_OPS: dict[tuple[int, bool, bool], Callable] = {}
_STEP_C_KV_WRITE_MULTI_5D_LIST_OPS: dict[tuple[int, bool, bool], Callable] = {}
_STEP_C_QUEST_K_SUMMARY_OPS: dict[tuple[int, int, bool, bool], Callable] = {}
# Per-arg 5D multi-write ops fit 2 * n + 5 <= 64 PyTorch args (n <= 29); the Tensor[] list
# variant passes all new-KV rows as one arg (n + 6 <= 64), bounded by the kernel's 48-layer chunk.
_STEP_C_KV_MULTI_5D_MAX_LAYERS = 29
_STEP_C_KV_MULTI_5D_LIST_MAX_LAYERS = 48
_B1_MOE_OPS: dict[tuple, Callable] = {}

_B1_BASE_TENSOR_NAMES = (
    "rank",
    "stream_chip",
    "gated_attn",
    "wo_w8k",
    "wo_scale",
    "pa_alpha",
    "pa_beta",
    "pre_ff_gain",
    "w_pre_pair_w8k",
    "w_pre_pair_scale",
    "w_router_km",
    "pre_exp_gain",
    "bias",
    "w1",
    "s1",
    "w2",
    "s2",
    "post_exp_norm",
)

_B2_TENSOR_NAMES = (
    "w_post_tp2_w8k",
    "s_post_tp2",
    "post_ff_gain",
    "pf_alpha",
    "pf_beta",
    "next_in_gain",
    "next_w_qkv_w8k",
    "next_s_qkv",
    "next_w_gate_w8k",
    "next_s_gate",
)

_REPLICA_TENSOR_NAMES = (
    "rep_w1",
    "rep_s1",
    "rep_w2",
    "rep_s2",
    "replica_meta",
)

_B1_STATIC_SPECS: tuple[tuple[str, type], ...] = (
    ("pa_eps", float),
    ("pre_ff_eps", float),
    ("pre_ff_scale_input", bool),
    ("router_multiplier", float),
    ("pre_exp_eps", float),
    ("pre_exp_scale_input", bool),
)

_B2_STATIC_SPECS: tuple[tuple[str, type], ...] = (
    ("post_ff_eps", float),
    ("post_ff_scale_input", bool),
    ("next_in_eps", float),
    ("next_in_scale_input", bool),
)

_B2_FNORM_TENSOR_NAMES = (
    "w_post_w8k",
    "s_post",
    "post_ff_gain",
    "pf_alpha",
    "pf_beta",
    "final_gain",
)

_FNORM_STATIC_SPECS: tuple[tuple[str, type], ...] = (
    ("post_ff_eps", float),
    ("post_ff_scale_input", bool),
    ("final_eps", float),
    ("final_scale_input", bool),
)

_EPI_STATIC_SPECS: tuple[tuple[str, type], ...] = (
    ("qkv_norm_eps", float),
    ("query_scale", float),
    ("k_scale", float),
    ("v_scale", float),
)


def _export_superkernel_op(
    op_name: str,
    world_size: int,
    tensor_names: tuple[str, ...],
    static_specs: tuple[tuple[str, type], ...],
    num_outputs: int,
    local_kernel_fn: Callable,
):
    """Export a shard_map-wrapped decode superkernel op via ``cpu_export_jax_op``."""
    import jax
    from jax.sharding import PartitionSpec as P

    from sglang_tpu.pallas_jax_op import cpu_export_jax_op

    mesh = _get_tp_mesh(world_size)
    n_t = len(tensor_names)
    t_specs = (P(),) * n_t
    out_specs = P() if num_outputs == 1 else (P(),) * num_outputs
    out_spec_tuple = (P(),) if num_outputs == 1 else out_specs
    in_specs = t_specs + (None,) * len(static_specs)
    params = [
        inspect.Parameter(name, inspect.Parameter.POSITIONAL_OR_KEYWORD, annotation=jax.Array)
        for name in tensor_names
    ] + [
        inspect.Parameter(name, inspect.Parameter.POSITIONAL_OR_KEYWORD, annotation=typ)
        for name, typ in static_specs
    ]
    ret_ann = (
        jax.Array
        if num_outputs == 1
        else tuple[(jax.Array,) * num_outputs]  # type: ignore[valid-type]
    )

    def _wrapped(*args):
        tensors = args[:n_t]
        scalars = args[n_t:]

        def _local(*t_args):
            return local_kernel_fn(*t_args, *scalars)

        return jax.shard_map(
            _local,
            mesh=mesh,
            in_specs=t_specs,
            out_specs=out_specs,
            check_vma=False,
        )(*tensors)

    _wrapped.__name__ = op_name.split("::")[-1]
    _wrapped.__signature__ = inspect.Signature(parameters=params, return_annotation=ret_ann)

    return cpu_export_jax_op(
        op_name,
        _wrapped,
        mesh=mesh,
        input_partition_specs=in_specs,
        output_partition_specs=out_spec_tuple,
    )


def get_b1_moe_b2_chip_sharded_op(
    world_size: int,
    *,
    bf16_router: bool = True,
    num_replicas: int = 0,
    has_spec_slot: bool = False,
    replica_cost_mode: str = "tiles",
    fuse_qkv_epi: bool = True,
    has_rope: bool = True,
    has_free_params: bool = False,
) -> Callable:
    """Return cached TorchTPU custom op for Step (b) ``[chip_b1 + muse_sparse + chip_b2]``."""
    if world_size not in SUPPORTED_WORLD_SIZES:
        raise ValueError(
            f"b1_moe_b2 superkernel requires world_size in {SUPPORTED_WORLD_SIZES}, got {world_size}"
        )
    eff_rope = bool(fuse_qkv_epi and has_rope)
    key = (
        int(world_size),
        bool(bf16_router),
        int(num_replicas),
        bool(has_spec_slot),
        str(replica_cost_mode),
        bool(fuse_qkv_epi),
        eff_rope,
        bool(has_free_params),
    )
    op = _B1_MOE_B2_OPS.get(key)
    if op is not None:
        return op

    with _B1_MOE_LOCK:
        op = _B1_MOE_B2_OPS.get(key)
        if op is None:
            has_rep = num_replicas > 0
            tensor_names = (
                _B1_BASE_TENSOR_NAMES
                + _B2_TENSOR_NAMES
                + (("cos_sin_step",) if eff_rope else ())
                + (_REPLICA_TENSOR_NAMES if has_rep else ())
                + (("spec_home_slot",) if has_spec_slot else ())
                + (("free_params",) if has_free_params else ())
            )
            static_specs = (
                _B1_STATIC_SPECS
                + _B2_STATIC_SPECS
                + (_EPI_STATIC_SPECS if fuse_qkv_epi else ())
            )
            n_base = len(_B1_BASE_TENSOR_NAMES) + len(_B2_TENSOR_NAMES)
            num_outputs = 4 if fuse_qkv_epi else 3

            def _local_b1_moe_b2(*args):
                n_t = len(tensor_names)
                t_args = args[:n_t]
                s_args = args[n_t:]
                pos = n_base
                cs_arg = None
                if eff_rope:
                    cs_arg = t_args[pos]
                    pos += 1
                rep_args = (None, None, None, None, None)
                if has_rep:
                    rep_args = t_args[pos : pos + 5]
                    pos += 5
                spec_arg = None
                if has_spec_slot:
                    spec_arg = t_args[pos]
                    pos += 1
                fp_arg = t_args[pos] if has_free_params else None
                (
                    pa_eps,
                    pre_ff_eps,
                    pre_ff_sc,
                    rmul,
                    pre_exp_eps,
                    pre_exp_sc,
                    post_ff_eps,
                    post_ff_sc,
                    next_in_eps,
                    next_in_sc,
                ) = s_args[:10]
                epi_kw = {}
                if fuse_qkv_epi:
                    qkv_eps, q_sc, k_sc, v_sc = s_args[10:14]
                    epi_kw = {
                        "qkv_norm_eps": float(qkv_eps),
                        "query_scale": float(q_sc),
                        "k_scale": float(k_sc),
                        "v_scale": float(v_sc),
                    }
                return b1_moe_b2_chip_sharded_jax(
                    *t_args[:n_base],
                    cos_sin_step=cs_arg,
                    rep_w1=rep_args[0],
                    rep_s1=rep_args[1],
                    rep_w2=rep_args[2],
                    rep_s2=rep_args[3],
                    replica_meta=rep_args[4],
                    spec_home_slot=spec_arg,
                    free_params=fp_arg,
                    world_size=world_size,
                    pa_eps=float(pa_eps),
                    pre_ff_eps=float(pre_ff_eps),
                    pre_ff_scale_input=bool(pre_ff_sc),
                    router_multiplier=float(rmul),
                    pre_exp_eps=float(pre_exp_eps),
                    pre_exp_scale_input=bool(pre_exp_sc),
                    post_ff_eps=float(post_ff_eps),
                    post_ff_scale_input=bool(post_ff_sc),
                    next_in_eps=float(next_in_eps),
                    next_in_scale_input=bool(next_in_sc),
                    fuse_qkv_epi=bool(fuse_qkv_epi),
                    replica_cost_mode=str(replica_cost_mode),
                    **epi_kw,
                )

            rtag = "r16" if bf16_router else "r32"
            etag = f"_epi_{'rope' if eff_rope else 'nope'}" if fuse_qkv_epi else "_plain"
            stag = "_sp" if has_spec_slot else ""
            ftag = "_dfp" if has_free_params else ""
            op_name = (
                f"sglang_tpu_pallas::muse_w9_b1_moe_b2_tp{world_size}"
                f"_{rtag}_rep{num_replicas}_{replica_cost_mode}{stag}{ftag}{etag}"
            )
            op = _export_superkernel_op(
                op_name,
                world_size,
                tensor_names,
                static_specs,
                num_outputs,
                _local_b1_moe_b2,
            )
            _B1_MOE_B2_OPS[key] = op
    return op


def get_b1_moe_b2_replicated_b16_op(
    world_size: int,
    *,
    bf16_router: bool = True,
    num_replicas: int = 0,
    has_spec_slot: bool = False,
    replica_cost_mode: str = "tiles",
    has_rope: bool = True,
    has_free_params: bool = False,
) -> Callable:
    """Return cached TorchTPU custom op for replicated ``B=16`` Step (b) superkernel."""
    if world_size not in SUPPORTED_WORLD_SIZES:
        raise ValueError(
            f"b1_moe_b2_b16 superkernel requires world_size in {SUPPORTED_WORLD_SIZES}, got {world_size}"
        )
    key = (
        int(world_size),
        bool(bf16_router),
        int(num_replicas),
        bool(has_spec_slot),
        str(replica_cost_mode),
        bool(has_rope),
        bool(has_free_params),
    )
    op = _B1_MOE_B2_B16_OPS.get(key)
    if op is not None:
        return op

    with _B1_MOE_LOCK:
        op = _B1_MOE_B2_B16_OPS.get(key)
        if op is None:
            has_rep = num_replicas > 0
            tensor_names = (
                _B1_BASE_TENSOR_NAMES
                + _B2_TENSOR_NAMES
                + (("cos_sin_step",) if has_rope else ())
                + (_REPLICA_TENSOR_NAMES if has_rep else ())
                + (("spec_home_slot",) if has_spec_slot else ())
                + (("free_params",) if has_free_params else ())
            )
            static_specs = _B1_STATIC_SPECS + _B2_STATIC_SPECS + _EPI_STATIC_SPECS
            n_base = len(_B1_BASE_TENSOR_NAMES) + len(_B2_TENSOR_NAMES)

            def _local_rep_b16(*args):
                n_t = len(tensor_names)
                t_args = args[:n_t]
                s_args = args[n_t:]
                pos = n_base
                cs_arg = None
                if has_rope:
                    cs_arg = t_args[pos]
                    pos += 1
                rep_args = (None, None, None, None, None)
                if has_rep:
                    rep_args = t_args[pos : pos + 5]
                    pos += 5
                spec_arg = None
                if has_spec_slot:
                    spec_arg = t_args[pos]
                    pos += 1
                fp_arg = t_args[pos] if has_free_params else None
                (
                    pa_eps,
                    pre_ff_eps,
                    pre_ff_sc,
                    rmul,
                    pre_exp_eps,
                    pre_exp_sc,
                    post_ff_eps,
                    post_ff_sc,
                    next_in_eps,
                    next_in_sc,
                    qkv_eps,
                    q_sc,
                    k_sc,
                    v_sc,
                ) = s_args[:14]
                return b1_moe_b2_replicated_b16_jax(
                    *t_args[:n_base],
                    cos_sin_step=cs_arg,
                    rep_w1=rep_args[0],
                    rep_s1=rep_args[1],
                    rep_w2=rep_args[2],
                    rep_s2=rep_args[3],
                    replica_meta=rep_args[4],
                    spec_home_slot=spec_arg,
                    free_params=fp_arg,
                    world_size=world_size,
                    pa_eps=float(pa_eps),
                    pre_ff_eps=float(pre_ff_eps),
                    pre_ff_scale_input=bool(pre_ff_sc),
                    router_multiplier=float(rmul),
                    pre_exp_eps=float(pre_exp_eps),
                    pre_exp_scale_input=bool(pre_exp_sc),
                    post_ff_eps=float(post_ff_eps),
                    post_ff_scale_input=bool(post_ff_sc),
                    next_in_eps=float(next_in_eps),
                    next_in_scale_input=bool(next_in_sc),
                    fuse_qkv_epi=True,
                    qkv_norm_eps=float(qkv_eps),
                    query_scale=float(q_sc),
                    k_scale=float(k_sc),
                    v_scale=float(v_sc),
                    replica_cost_mode=str(replica_cost_mode),
                )

            rtag = "r16" if bf16_router else "r32"
            etag = f"_{'rope' if has_rope else 'nope'}"
            stag = "_sp" if has_spec_slot else ""
            ftag = "_dfp" if has_free_params else ""
            op_name = (
                f"sglang_tpu_pallas::muse_w9_b1_moe_b2_rep_b16_tp{world_size}"
                f"_{rtag}_rep{num_replicas}_{replica_cost_mode}{stag}{ftag}{etag}"
            )
            op = _export_superkernel_op(
                op_name,
                world_size,
                tensor_names,
                static_specs,
                4,
                _local_rep_b16,
            )
            _B1_MOE_B2_B16_OPS[key] = op
    return op


def _get_b1_moe_b2_rpad_op(
    world_size: int,
    *,
    cache: dict[tuple, Callable],
    jax_fn: Callable,
    op_prefix: str,
    bf16_router: bool = True,
    num_replicas: int = 0,
    has_spec_slot: bool = False,
    replica_cost_mode: str = "tiles",
    has_rope: bool = True,
    has_free_params: bool = False,
    has_layer_idx: bool = False,
    has_k_summary: bool = False,
    kv_pack_dense2: bool = False,
    kv_pack_bd4: bool = False,
    rpa_mode_str: str = "",
) -> Callable:
    """Shared registry helper for chip-sharded and replicated Step (c) custom ops."""
    if world_size not in SUPPORTED_WORLD_SIZES:
        raise ValueError(
            f"Step (c) superkernel requires world_size in {SUPPORTED_WORLD_SIZES}, got {world_size}"
        )
    if kv_pack_bd4:
        kv_pack_dense2 = False
    key = (
        int(world_size),
        bool(bf16_router),
        int(num_replicas),
        bool(has_spec_slot),
        str(replica_cost_mode),
        bool(has_rope),
        bool(has_free_params),
        bool(has_layer_idx),
        bool(has_k_summary),
        bool(kv_pack_dense2),
        bool(kv_pack_bd4),
        str(rpa_mode_str),
    )
    op = cache.get(key)
    if op is not None:
        return op

    with _B1_MOE_LOCK:
        op = cache.get(key)
        if op is None:
            has_rep = num_replicas > 0
            rpad_names = (
                "kv_cache_fused",
                "kv_lens",
                "page_indices",
                "cu_q_lens",
                "cu_kv_lens",
                "distribution",
            )
            tensor_names = (
                _B1_BASE_TENSOR_NAMES
                + _B2_TENSOR_NAMES
                + rpad_names
                + (("cos_sin_step",) if has_rope else ())
                + (_REPLICA_TENSOR_NAMES if has_rep else ())
                + (("spec_home_slot",) if has_spec_slot else ())
                + (("free_params",) if has_free_params else ())
                + (("layer_idx",) if has_layer_idx else ())
                + (("k_summary",) if has_k_summary else ())
            )
            rpad_static_specs = (
                ("rpa_sm_scale", float),
                ("rpa_sliding_window", int),
                ("rpa_k_scale", float),
                ("rpa_v_scale", float),
                ("rpa_out_norm_eps", float),
            )
            static_specs = (
                _B1_STATIC_SPECS + _B2_STATIC_SPECS + _EPI_STATIC_SPECS + rpad_static_specs
            )
            n_base = len(_B1_BASE_TENSOR_NAMES) + len(_B2_TENSOR_NAMES)

            def _local_step_c(*args):
                n_t = len(tensor_names)
                t_args = args[:n_t]
                s_args = args[n_t:]
                pos = n_base
                kv_cache_arg, kv_lens_arg, pg_idx_arg, cu_q_arg, cu_kv_arg, dist_arg = t_args[
                    pos : pos + 6
                ]
                pos += 6
                cs_arg = None
                if has_rope:
                    cs_arg = t_args[pos]
                    pos += 1
                rep_args = (None, None, None, None, None)
                if has_rep:
                    rep_args = t_args[pos : pos + 5]
                    pos += 5
                spec_arg = None
                if has_spec_slot:
                    spec_arg = t_args[pos]
                    pos += 1
                fp_arg = None
                if has_free_params:
                    fp_arg = t_args[pos]
                    pos += 1
                lidx_arg = None
                if has_layer_idx:
                    lidx_arg = t_args[pos]
                    pos += 1
                ksum_arg = t_args[pos] if has_k_summary else None
                (
                    pa_eps,
                    pre_ff_eps,
                    pre_ff_sc,
                    rmul,
                    pre_exp_eps,
                    pre_exp_sc,
                    post_ff_eps,
                    post_ff_sc,
                    next_in_eps,
                    next_in_sc,
                    qkv_eps,
                    q_sc,
                    k_sc,
                    v_sc,
                    rpa_sm_sc,
                    rpa_sw,
                    rpa_k_sc,
                    rpa_v_sc,
                    rpa_norm_eps,
                ) = s_args[:19]
                return jax_fn(
                    *t_args[:n_base],
                    kv_cache_arg,
                    kv_lens_arg,
                    pg_idx_arg,
                    cu_q_arg,
                    cu_kv_arg,
                    dist_arg,
                    cos_sin_step=cs_arg,
                    rep_w1=rep_args[0],
                    rep_s1=rep_args[1],
                    rep_w2=rep_args[2],
                    rep_s2=rep_args[3],
                    replica_meta=rep_args[4],
                    spec_home_slot=spec_arg,
                    free_params=fp_arg,
                    layer_idx=lidx_arg,
                    **(dict(k_summary=ksum_arg) if has_k_summary else {}),
                    world_size=world_size,
                    pa_eps=float(pa_eps),
                    pre_ff_eps=float(pre_ff_eps),
                    pre_ff_scale_input=bool(pre_ff_sc),
                    router_multiplier=float(rmul),
                    pre_exp_eps=float(pre_exp_eps),
                    pre_exp_scale_input=bool(pre_exp_sc),
                    post_ff_eps=float(post_ff_eps),
                    post_ff_scale_input=bool(post_ff_sc),
                    next_in_eps=float(next_in_eps),
                    next_in_scale_input=bool(next_in_sc),
                    qkv_norm_eps=float(qkv_eps),
                    query_scale=float(q_sc),
                    k_scale=float(k_sc),
                    v_scale=float(v_sc),
                    rpa_sm_scale=float(rpa_sm_sc),
                    rpa_sliding_window=(int(rpa_sw) if int(rpa_sw) > 0 else None),
                    rpa_k_scale=float(rpa_k_sc),
                    rpa_v_scale=float(rpa_v_sc),
                    rpa_out_norm_eps=float(rpa_norm_eps),
                    rpa_mode_str=(str(rpa_mode_str) if rpa_mode_str else None),
                    kv_pack_dense2=bool(kv_pack_dense2),
                    kv_pack_bd4=bool(kv_pack_bd4),
                    replica_cost_mode=str(replica_cost_mode),
                    skip_kv_write=True,
                )

            rtag = "r16" if bf16_router else "r32"
            etag = f"_{'rope' if has_rope else 'nope'}"
            stag = "_sp" if has_spec_slot else ""
            ftag = "_dfp" if has_free_params else ""
            ltag = "_li" if has_layer_idx else ""
            qtag = "_qst" if has_k_summary else ""
            d2tag = "_bd4" if kv_pack_bd4 else ("_d2" if kv_pack_dense2 else "")
            mtag = (
                f"_{re.sub(r'[^a-zA-Z0-9_]+', '_', rpa_mode_str).strip('_')}"
                if rpa_mode_str
                else ""
            )
            op_name = (
                f"sglang_tpu_pallas::{op_prefix}_tp{world_size}"
                f"_{rtag}_rep{num_replicas}_{replica_cost_mode}{stag}{ftag}{ltag}{qtag}{d2tag}{mtag}{etag}"
            )
            op = _export_superkernel_op(
                op_name,
                world_size,
                tensor_names,
                static_specs,
                3,
                _local_step_c,
            )
            cache[key] = op
    return op


def get_b1_moe_b2_rpad_chip_sharded_op(
    world_size: int,
    *,
    bf16_router: bool = True,
    num_replicas: int = 0,
    has_spec_slot: bool = False,
    replica_cost_mode: str = "tiles",
    has_rope: bool = True,
    has_free_params: bool = False,
    has_layer_idx: bool = False,
    has_k_summary: bool = False,
    kv_pack_dense2: bool = False,
    kv_pack_bd4: bool = False,
    rpa_mode_str: str = "",
) -> Callable:
    """Return cached TorchTPU custom op for Step (c) ``[chip_b1 + muse_sparse(3d) + chip_b2 + RPAd]``."""
    return _get_b1_moe_b2_rpad_op(
        world_size,
        cache=_B1_MOE_B2_RPAD_OPS,
        jax_fn=b1_moe_b2_rpad_chip_sharded_jax,
        op_prefix="muse_w9_b1_moe_b2_rpad",
        bf16_router=bf16_router,
        num_replicas=num_replicas,
        has_spec_slot=has_spec_slot,
        replica_cost_mode=replica_cost_mode,
        has_rope=has_rope,
        has_free_params=has_free_params,
        has_layer_idx=has_layer_idx,
        has_k_summary=has_k_summary,
        kv_pack_dense2=kv_pack_dense2,
        kv_pack_bd4=kv_pack_bd4,
        rpa_mode_str=rpa_mode_str,
    )


def get_b1_moe_b2_rpad_replicated_b16_op(
    world_size: int,
    *,
    bf16_router: bool = True,
    num_replicas: int = 0,
    has_spec_slot: bool = False,
    replica_cost_mode: str = "tiles",
    has_rope: bool = True,
    has_free_params: bool = False,
    has_layer_idx: bool = False,
    has_k_summary: bool = False,
    kv_pack_dense2: bool = False,
    kv_pack_bd4: bool = False,
    rpa_mode_str: str = "",
) -> Callable:
    """Return cached TorchTPU op for replicated ``B=8/16`` Step (c) superkernel."""
    return _get_b1_moe_b2_rpad_op(
        world_size,
        cache=_B1_MOE_B2_B16_RPAD_OPS,
        jax_fn=b1_moe_b2_rpad_replicated_b16_jax,
        op_prefix="muse_w9_b1_moe_b2_rep_b16_rpad",
        bf16_router=bf16_router,
        num_replicas=num_replicas,
        has_spec_slot=has_spec_slot,
        replica_cost_mode=replica_cost_mode,
        has_rope=has_rope,
        has_free_params=has_free_params,
        has_layer_idx=has_layer_idx,
        has_k_summary=has_k_summary,
        kv_pack_dense2=kv_pack_dense2,
        kv_pack_bd4=kv_pack_bd4,
        rpa_mode_str=rpa_mode_str,
    )


_K2_SHARED_TENSOR_NAMES = (
    "rank",
    "stream_in",
    "gated_attn",
    "kv_lens",
    "page_indices_a",
    "cu_q_lens",
    "cu_kv_lens",
    "distribution_a",
)

_K2_LAY_A_TENSOR_NAMES = (
    "wo_a",
    "w_pre_a",
    "w_rtr_a",
    "bias_a",
    "w1_a",
    "s1_a",
    "w2_a",
    "s2_a",
    "w_post_a",
    "w_qkv_a",
    "w_gate_a",
    "vecs_f32_a",
    "kv_cache_a",
)

_K2_LAY_B_TENSOR_NAMES = (
    "wo_b",
    "w_pre_b",
    "w_rtr_b",
    "bias_b",
    "w1_b",
    "s1_b",
    "w2_b",
    "s2_b",
    "w_post_b",
    "w_qkv_b",
    "w_gate_b",
    "vecs_f32_b",
    "kv_cache_b",
)

_K2_REP_A_TENSOR_NAMES = (
    "rep_w1_a",
    "rep_s1_a",
    "rep_w2_a",
    "rep_s2_a",
    "replica_meta_a",
)

_K2_REP_B_TENSOR_NAMES = (
    "rep_w1_b",
    "rep_s1_b",
    "rep_w2_b",
    "rep_s2_b",
    "replica_meta_b",
)

_K2_STATIC_SPECS: tuple[tuple[str, type], ...] = (
    ("k_scale_a", float),
    ("v_scale_a", float),
    ("k_scale_b", float),
    ("v_scale_b", float),
)

_K2_DEFAULT_SCALARS: tuple = (
    1e-8,   # pa_eps
    1e-5,   # pre_ff_eps
    False,  # pre_ff_scale_input
    1.0,    # router_multiplier
    1e-5,   # pre_exp_eps
    False,  # pre_exp_scale_input
    1e-8,   # post_ff_eps
    True,   # post_ff_scale_input
    1e-5,   # next_in_eps
    False,  # next_in_scale_input
    1e-5,   # qkv_norm_eps
    1.0,    # query_scale
    1.0,    # rpa_sm_scale_a
    1e-5,   # rpa_out_norm_eps_a
    1.0,    # rpa_sm_scale_b
    1e-5,   # rpa_out_norm_eps_b
)


def _get_b1_moe_b2_rpad_k2_op(
    world_size: int,
    *,
    cache: dict[tuple, Callable],
    jax_fn: Callable,
    op_prefix: str,
    bf16_router: bool = True,
    num_replicas: int = 0,
    has_spec_slot: bool = False,
    replica_cost_mode: str = "tiles",
    has_rope_a: bool = True,
    has_rope_b: bool = True,
    has_page_indices_b: bool = False,
    has_distribution_b: bool = False,
    has_free_params: bool = False,
    has_layer_idx: bool = False,
    has_k_summary_a: bool = False,
    has_k_summary_b: bool = False,
    kv_pack_dense2: bool = False,
    kv_pack_bd4: bool = False,
    allow_large_b: bool | None = None,
    rpa_mode_str_a: str = "",
    rpa_mode_str_b: str = "",
    rpa_sliding_window_a: int | None = None,
    rpa_sliding_window_b: int | None = None,
    scalar_cfg: tuple = _K2_DEFAULT_SCALARS,
    final_norm_only_b: bool = False,
    final_eps_b: float = 1e-5,
    final_scale_input_b: bool = False,
    pre_exp_fp4_act_scale: float | None = None,
) -> Callable:
    """Shared cached custom-op factory for K=2 fused two-layer Step (c) superkernels (<= 57 args)."""
    if world_size not in SUPPORTED_WORLD_SIZES:
        raise ValueError(
            f"{op_prefix} supports world_size in {SUPPORTED_WORLD_SIZES}, got {world_size}"
        )
    if kv_pack_bd4:
        kv_pack_dense2 = False
    eff_fp4 = 0.0 if pre_exp_fp4_act_scale is None else float(pre_exp_fp4_act_scale)
    if eff_fp4 < 0.0 or eff_fp4 > 6.0:
        raise ValueError(f"pre_exp_fp4_act_scale must be in [0, 6.0], got {eff_fp4}")
    if eff_fp4 > 0.0 and "pre_exp_fp4_act_scale" not in inspect.signature(jax_fn).parameters:
        raise ValueError(
            f"{op_prefix} does not support pre_exp_fp4_act_scale > 0, got {eff_fp4}"
        )
    eff_fn_b = bool(final_norm_only_b)
    eff_allow_large_b = None if allow_large_b is None else bool(allow_large_b)
    eff_feps_b = float(final_eps_b) if eff_fn_b else 1e-5
    eff_fsc_b = bool(final_scale_input_b) if eff_fn_b else False
    eff_sw_a = (
        int(rpa_sliding_window_a)
        if (rpa_sliding_window_a is not None and int(rpa_sliding_window_a) > 0)
        else -1
    )
    eff_sw_b = (
        int(rpa_sliding_window_b)
        if (rpa_sliding_window_b is not None and int(rpa_sliding_window_b) > 0)
        else -1
    )
    eff_rmode_a = str(rpa_mode_str_a)
    eff_rmode_b = str(rpa_mode_str_b) if rpa_mode_str_b else eff_rmode_a
    if len(scalar_cfg) != len(_K2_DEFAULT_SCALARS):
        raise ValueError(
            f"scalar_cfg must have {len(_K2_DEFAULT_SCALARS)} entries, got {len(scalar_cfg)}"
        )
    sc_norm = (
        float(scalar_cfg[0]),
        float(scalar_cfg[1]),
        bool(scalar_cfg[2]),
        float(scalar_cfg[3]),
        float(scalar_cfg[4]),
        bool(scalar_cfg[5]),
        float(scalar_cfg[6]),
        bool(scalar_cfg[7]),
        float(scalar_cfg[8]),
        bool(scalar_cfg[9]),
        float(scalar_cfg[10]),
        float(scalar_cfg[11]),
        float(scalar_cfg[12]),
        float(scalar_cfg[13]),
        float(scalar_cfg[14]),
        float(scalar_cfg[15]),
    )
    key = (
        int(world_size),
        bool(bf16_router),
        int(num_replicas),
        bool(has_spec_slot),
        str(replica_cost_mode),
        bool(has_rope_a),
        bool(has_rope_b),
        bool(has_page_indices_b),
        bool(has_distribution_b),
        bool(has_free_params),
        bool(has_layer_idx),
        bool(has_k_summary_a),
        bool(has_k_summary_b),
        bool(kv_pack_dense2),
        bool(kv_pack_bd4),
        eff_allow_large_b,
        eff_rmode_a,
        eff_rmode_b,
        eff_sw_a,
        eff_sw_b,
        sc_norm,
        eff_fn_b,
        eff_feps_b,
        eff_fsc_b,
        eff_fp4,
    )
    op = cache.get(key)
    if op is not None:
        return op

    with _B1_MOE_LOCK:
        op = cache.get(key)
        if op is None:
            has_rep = int(num_replicas) > 0
            use_cs = bool(has_rope_a or has_rope_b)
            tensor_names = (
                _K2_SHARED_TENSOR_NAMES
                + _K2_LAY_A_TENSOR_NAMES
                + _K2_LAY_B_TENSOR_NAMES
                + (("cos_sin_step",) if use_cs else ())
                + (("page_indices_b",) if has_page_indices_b else ())
                + (("distribution_b",) if has_distribution_b else ())
                + ((_K2_REP_A_TENSOR_NAMES + _K2_REP_B_TENSOR_NAMES) if has_rep else ())
                + (("spec_home_slot_a", "spec_home_slot_b") if has_spec_slot else ())
                + (("free_params_a", "free_params_b") if has_free_params else ())
                + (("layer_idx_a", "layer_idx_b") if has_layer_idx else ())
                + (("k_summary_a",) if has_k_summary_a else ())
                + (("k_summary_b",) if has_k_summary_b else ())
            )
            if len(tensor_names) + len(_K2_STATIC_SPECS) > 64:
                raise ValueError(
                    f"{op_prefix} schema exceeds PyTorch 64-arg limit: "
                    f"{len(tensor_names)} tensors + {len(_K2_STATIC_SPECS)} scalars"
                )
            (
                pa_eps,
                pre_ff_eps,
                pre_ff_sc,
                rmul,
                pre_exp_eps,
                pre_exp_sc,
                post_ff_eps,
                post_ff_sc,
                next_in_eps,
                next_in_sc,
                qkv_eps,
                q_sc,
                rpa_sm_a,
                rpa_norm_a,
                rpa_sm_b,
                rpa_norm_b,
            ) = sc_norm
            n_t = len(tensor_names)

            def _local_step_c_k2(*args):
                t_args = args[:n_t]
                k_sc_a, v_sc_a, k_sc_b, v_sc_b = args[n_t : n_t + 4]
                pos = 34
                cs_arg = None
                if use_cs:
                    cs_arg = t_args[pos]
                    pos += 1
                pg_b_arg = None
                if has_page_indices_b:
                    pg_b_arg = t_args[pos]
                    pos += 1
                dist_b_arg = None
                if has_distribution_b:
                    dist_b_arg = t_args[pos]
                    pos += 1
                rep_a = (None, None, None, None, None)
                rep_b = (None, None, None, None, None)
                if has_rep:
                    rep_a = t_args[pos : pos + 5]
                    rep_b = t_args[pos + 5 : pos + 10]
                    pos += 10
                spec_a, spec_b = (None, None)
                if has_spec_slot:
                    spec_a, spec_b = t_args[pos], t_args[pos + 1]
                    pos += 2
                fp_a, fp_b = (None, None)
                if has_free_params:
                    fp_a, fp_b = t_args[pos], t_args[pos + 1]
                    pos += 2
                lidx_a, lidx_b = (None, None)
                if has_layer_idx:
                    lidx_a, lidx_b = t_args[pos], t_args[pos + 1]
                    pos += 2
                ksum_a = None
                if has_k_summary_a:
                    ksum_a = t_args[pos]
                    pos += 1
                ksum_b = t_args[pos] if has_k_summary_b else None
                return jax_fn(
                    *t_args[:34],
                    cos_sin_step=cs_arg,
                    page_indices_b=pg_b_arg,
                    distribution_b=dist_b_arg,
                    rep_w1_a=rep_a[0],
                    rep_s1_a=rep_a[1],
                    rep_w2_a=rep_a[2],
                    rep_s2_a=rep_a[3],
                    replica_meta_a=rep_a[4],
                    rep_w1_b=rep_b[0],
                    rep_s1_b=rep_b[1],
                    rep_w2_b=rep_b[2],
                    rep_s2_b=rep_b[3],
                    replica_meta_b=rep_b[4],
                    spec_home_slot_a=spec_a,
                    spec_home_slot_b=spec_b,
                    free_params_a=fp_a,
                    free_params_b=fp_b,
                    layer_idx_a=lidx_a,
                    layer_idx_b=lidx_b,
                    **(
                        {
                            **({"k_summary_a": ksum_a} if has_k_summary_a else {}),
                            **({"k_summary_b": ksum_b} if has_k_summary_b else {}),
                        }
                    ),
                    world_size=world_size,
                    pa_eps=pa_eps,
                    pre_ff_eps=pre_ff_eps,
                    pre_ff_scale_input=pre_ff_sc,
                    router_multiplier=rmul,
                    pre_exp_eps=pre_exp_eps,
                    pre_exp_scale_input=pre_exp_sc,
                    post_ff_eps=post_ff_eps,
                    post_ff_scale_input=post_ff_sc,
                    next_in_eps=next_in_eps,
                    next_in_scale_input=next_in_sc,
                    qkv_norm_eps=qkv_eps,
                    query_scale=q_sc,
                    has_rope_a=bool(has_rope_a),
                    has_rope_b=bool(has_rope_b),
                    k_scale_a=float(k_sc_a),
                    v_scale_a=float(v_sc_a),
                    k_scale_b=float(k_sc_b),
                    v_scale_b=float(v_sc_b),
                    rpa_sm_scale_a=rpa_sm_a,
                    rpa_sliding_window_a=(eff_sw_a if eff_sw_a > 0 else None),
                    rpa_k_scale_a=float(k_sc_a),
                    rpa_v_scale_a=float(v_sc_a),
                    rpa_out_norm_eps_a=rpa_norm_a,
                    rpa_mode_str_a=(eff_rmode_a if eff_rmode_a else None),
                    rpa_sm_scale_b=rpa_sm_b,
                    rpa_sliding_window_b=(eff_sw_b if eff_sw_b > 0 else None),
                    rpa_k_scale_b=float(k_sc_b),
                    rpa_v_scale_b=float(v_sc_b),
                    rpa_out_norm_eps_b=rpa_norm_b,
                    rpa_mode_str_b=(eff_rmode_b if eff_rmode_b else None),
                    kv_pack_dense2=bool(kv_pack_dense2),
                    kv_pack_bd4=bool(kv_pack_bd4),
                    replica_cost_mode=str(replica_cost_mode),
                    **({"allow_large_b": eff_allow_large_b} if eff_allow_large_b is not None else {}),
                    **(
                        {
                            "pre_exp_fp4_act_scale": eff_fp4,
                            "pre_exp_fp8_act_scale": None,
                        }
                        if eff_fp4 > 0.0
                        else {}
                    ),
                    **(
                        {
                            "final_norm_only_b": True,
                            "final_eps_b": eff_feps_b,
                            "final_scale_input_b": eff_fsc_b,
                        }
                        if eff_fn_b
                        else {}
                    ),
                )

            rtag = "r16" if bf16_router else "r32"
            stag = "_sp" if has_spec_slot else ""
            ftag = "_dfp" if has_free_params else ""
            ltag = "_li" if has_layer_idx else ""
            qtag = f"{'_qa' if has_k_summary_a else ''}{'_qb' if has_k_summary_b else ''}"
            d2tag = "_bd4" if kv_pack_bd4 else ("_d2" if kv_pack_dense2 else "")
            lbtag = "_lb" if eff_allow_large_b else ("_sb" if eff_allow_large_b is False else "")
            htag = (
                f"{'_pgb' if has_page_indices_b else ''}"
                f"{'_db' if has_distribution_b else ''}"
            )
            rpatag = f"_r{int(bool(has_rope_a))}{int(bool(has_rope_b))}"
            fntag = "_fn" if eff_fn_b else ""
            swtag = (
                f"_{f'sw{eff_sw_a}' if eff_sw_a > 0 else 'full'}"
                f"_{'fnorm' if eff_fn_b else (f'sw{eff_sw_b}' if eff_sw_b > 0 else 'full')}"
            )
            sig_items: tuple = (
                eff_rmode_a,
                eff_rmode_b,
                sc_norm,
                eff_fn_b,
                eff_feps_b,
                eff_fsc_b,
            )
            if eff_fp4 > 0.0:
                sig_items = (*sig_items, eff_fp4)
            cfg_sig = hashlib.sha1(repr(sig_items).encode("utf-8")).hexdigest()[:8]
            op_name = (
                f"sglang_tpu_pallas::{op_prefix}_tp{world_size}_{rtag}_rep{num_replicas}"
                f"_{replica_cost_mode}{stag}{ftag}{ltag}{qtag}{d2tag}{lbtag}{htag}{rpatag}{fntag}{swtag}_{cfg_sig}"
            )
            op = _export_superkernel_op(
                op_name,
                world_size,
                tensor_names,
                _K2_STATIC_SPECS,
                2 if eff_fn_b else 4,
                _local_step_c_k2,
            )
            cache[key] = op
    return op


def get_b1_moe_b2_rpad_k2_chip_sharded_op(
    world_size: int,
    *,
    bf16_router: bool = True,
    num_replicas: int = 0,
    has_spec_slot: bool = False,
    replica_cost_mode: str = "tiles",
    has_rope_a: bool = True,
    has_rope_b: bool = True,
    has_page_indices_b: bool = False,
    has_distribution_b: bool = False,
    has_free_params: bool = False,
    has_layer_idx: bool = False,
    has_k_summary_a: bool = False,
    has_k_summary_b: bool = False,
    kv_pack_dense2: bool = False,
    kv_pack_bd4: bool = False,
    allow_large_b: bool | None = None,
    rpa_mode_str_a: str = "",
    rpa_mode_str_b: str = "",
    rpa_sliding_window_a: int | None = None,
    rpa_sliding_window_b: int | None = None,
    scalar_cfg: tuple = _K2_DEFAULT_SCALARS,
    final_norm_only_b: bool = False,
    final_eps_b: float = 1e-5,
    final_scale_input_b: bool = False,
    pre_exp_fp4_act_scale: float | None = None,
) -> Callable:
    """Return cached TorchTPU custom op for K=2 chip-sharded 2-scope Step (c) superkernel."""
    return _get_b1_moe_b2_rpad_k2_op(
        world_size,
        cache=_B1_MOE_B2_K2_RPAD_OPS,
        jax_fn=b1_moe_b2_rpad_k2_chip_sharded_jax,
        op_prefix="muse_w20_k2_rpad",
        bf16_router=bf16_router,
        num_replicas=num_replicas,
        has_spec_slot=has_spec_slot,
        replica_cost_mode=replica_cost_mode,
        has_rope_a=has_rope_a,
        has_rope_b=has_rope_b,
        has_page_indices_b=has_page_indices_b,
        has_distribution_b=has_distribution_b,
        has_free_params=has_free_params,
        has_layer_idx=has_layer_idx,
        has_k_summary_a=has_k_summary_a,
        has_k_summary_b=has_k_summary_b,
        kv_pack_dense2=kv_pack_dense2,
        kv_pack_bd4=kv_pack_bd4,
        allow_large_b=allow_large_b,
        rpa_mode_str_a=rpa_mode_str_a,
        rpa_mode_str_b=rpa_mode_str_b,
        rpa_sliding_window_a=rpa_sliding_window_a,
        rpa_sliding_window_b=rpa_sliding_window_b,
        scalar_cfg=scalar_cfg,
        final_norm_only_b=final_norm_only_b,
        final_eps_b=final_eps_b,
        final_scale_input_b=final_scale_input_b,
        pre_exp_fp4_act_scale=pre_exp_fp4_act_scale,
    )


def get_b1_moe_b2_rpad_k2_replicated_b16_op(
    world_size: int,
    *,
    bf16_router: bool = True,
    num_replicas: int = 0,
    has_spec_slot: bool = False,
    replica_cost_mode: str = "tiles",
    has_rope_a: bool = True,
    has_rope_b: bool = True,
    has_page_indices_b: bool = False,
    has_distribution_b: bool = False,
    has_free_params: bool = False,
    has_layer_idx: bool = False,
    has_k_summary_a: bool = False,
    has_k_summary_b: bool = False,
    kv_pack_dense2: bool = False,
    kv_pack_bd4: bool = False,
    rpa_mode_str_a: str = "",
    rpa_mode_str_b: str = "",
    rpa_sliding_window_a: int | None = None,
    rpa_sliding_window_b: int | None = None,
    scalar_cfg: tuple = _K2_DEFAULT_SCALARS,
    final_norm_only_b: bool = False,
    final_eps_b: float = 1e-5,
    final_scale_input_b: bool = False,
) -> Callable:
    """Return cached TorchTPU custom op for K=2 replicated ``B=1..16`` (and ``TP=16 B=32``) Step (c) superkernel."""
    return _get_b1_moe_b2_rpad_k2_op(
        world_size,
        cache=_B1_MOE_B2_K2_B16_RPAD_OPS,
        jax_fn=b1_moe_b2_rpad_k2_replicated_b16_jax,
        op_prefix="muse_w20_k2_rep_b16_rpad",
        bf16_router=bf16_router,
        num_replicas=num_replicas,
        has_spec_slot=has_spec_slot,
        replica_cost_mode=replica_cost_mode,
        has_rope_a=has_rope_a,
        has_rope_b=has_rope_b,
        has_page_indices_b=has_page_indices_b,
        has_distribution_b=has_distribution_b,
        has_free_params=has_free_params,
        has_layer_idx=has_layer_idx,
        has_k_summary_a=has_k_summary_a,
        has_k_summary_b=has_k_summary_b,
        kv_pack_dense2=kv_pack_dense2,
        kv_pack_bd4=kv_pack_bd4,
        rpa_mode_str_a=rpa_mode_str_a,
        rpa_mode_str_b=rpa_mode_str_b,
        rpa_sliding_window_a=rpa_sliding_window_a,
        rpa_sliding_window_b=rpa_sliding_window_b,
        scalar_cfg=scalar_cfg,
        final_norm_only_b=final_norm_only_b,
        final_eps_b=final_eps_b,
        final_scale_input_b=final_scale_input_b,
    )


_KN_BASE_TENSOR_NAMES = (
    "rank",
    "stream_chip",
    "gated_attn",
    "layer_meta_i32",
    "kv_lens",
    "page_indices_swa",
    "page_indices_full",
    "cu_q_lens",
    "cu_kv_lens",
    "distribution_swa",
    "distribution_full",
    "wo_stack",
    "w_pre_stack",
    "w_rtr_stack",
    "w1_stack",
    "s1_stack",
    "w2_stack",
    "s2_stack",
    "w_post_stack",
    "w_qkv_stack",
    "w_gate_stack",
    "vecs_stack",
    "kv_swa_bundle",
    "kv_full_bundle",
)

_KN_REP_TENSOR_NAMES = (
    "rep_w1_stack",
    "rep_s1_stack",
    "rep_w2_stack",
    "rep_s2_stack",
    "replica_meta_stack",
)

_KN_STATIC_SPECS: tuple[tuple[str, type], ...] = (
    ("k_scale", float),
    ("v_scale", float),
)


def get_b1_moe_b2_rpad_kn_chip_sharded_op(
    world_size: int,
    *,
    bf16_router: bool = True,
    num_replicas: int = 0,
    has_spec_slot: bool = False,
    replica_cost_mode: str = "tiles",
    swa_has_rope: bool | None = True,
    ful_has_rope: bool | None = False,
    has_free_params: bool = False,
    has_k_summary: bool = False,
    kv_pack_dense2: bool = False,
    kv_pack_bd4: bool = False,
    allow_large_b: bool | None = None,
    rpa_mode_str_swa: str = "",
    rpa_mode_str_ful: str = "",
    rpa_sliding_window_swa: int | None = 2047,
    scalar_cfg: tuple = _K2_DEFAULT_SCALARS,
    pre_exp_fp4_act_scale: float | None = None,
    final_norm_only_last: bool = False,
    final_eps: float = 1e-5,
    final_scale_input: bool = False,
    lm_head_argmax_cfg: tuple | None = None,
    l0_attn_first: bool = False,
    pre_exp_fp8_act_scale: float | None = None,
) -> Callable:
    """Return cached TorchTPU custom op for fused ``@pl.loop(0, K)`` Step (c) superkernel (<= 37 args)."""
    if world_size not in SUPPORTED_WORLD_SIZES:
        raise ValueError(
            f"muse_w75_kn_rpad supports world_size in {SUPPORTED_WORLD_SIZES}, got {world_size}"
        )
    if kv_pack_bd4:
        kv_pack_dense2 = False
    eff_fp4 = 0.0 if pre_exp_fp4_act_scale is None else float(pre_exp_fp4_act_scale)
    if eff_fp4 < 0.0 or eff_fp4 > 6.0:
        raise ValueError(f"pre_exp_fp4_act_scale must be in [0, 6.0], got {eff_fp4}")
    kn_supports_fp4 = (
        "pre_exp_fp4_act_scale" in inspect.signature(b1_moe_b2_rpad_kn_chip_sharded_jax).parameters
    )
    if eff_fp4 > 0.0 and not kn_supports_fp4:
        raise ValueError(
            f"muse_w75_kn_rpad does not support pre_exp_fp4_act_scale > 0, got {eff_fp4}"
        )
    eff_fp8 = None if pre_exp_fp8_act_scale is None else float(pre_exp_fp8_act_scale)
    if eff_fp4 > 0.0 and eff_fp8 is not None and eff_fp8 > 0.0:
        raise ValueError(
            "Cannot specify both pre_exp_fp8_act_scale and pre_exp_fp4_act_scale > 0"
        )
    from sglang_tpu.envs import envs

    moe_fp8_ev = getattr(envs, "SGLANG_TPU_MUSE_DECODE_MOE_FP8_ACT", None)
    moe_fp8_optin = bool(moe_fp8_ev.get()) if moe_fp8_ev is not None else False
    eff_sw_swa = (
        int(rpa_sliding_window_swa)
        if (rpa_sliding_window_swa is not None and int(rpa_sliding_window_swa) > 0)
        else -1
    )
    eff_rmode_swa = str(rpa_mode_str_swa)
    eff_rmode_ful = str(rpa_mode_str_ful) if rpa_mode_str_ful else eff_rmode_swa
    eff_swa_rope = None if swa_has_rope is None else bool(swa_has_rope)
    eff_ful_rope = None if ful_has_rope is None else bool(ful_has_rope)
    has_rope_any = bool(
        (eff_swa_rope is None or eff_swa_rope)
        or (eff_ful_rope is None or eff_ful_rope)
    )
    eff_allow_large_b = None if allow_large_b is None else bool(allow_large_b)
    eff_fn_last = bool(final_norm_only_last)
    eff_feps = float(final_eps) if eff_fn_last else 1e-5
    eff_fsc = bool(final_scale_input) if eff_fn_last else False
    eff_lmh_cfg: tuple | None = None
    if lm_head_argmax_cfg is not None:
        if not eff_fn_last:
            raise ValueError("lm_head_argmax_cfg requires final_norm_only_last=True")
        if len(lm_head_argmax_cfg) != 7:
            raise ValueError(
                f"lm_head_argmax_cfg must have 7 entries, got {len(lm_head_argmax_cfg)}"
            )
        eff_lmh_cfg = (
            int(lm_head_argmax_cfg[0]),
            int(lm_head_argmax_cfg[1]),
            int(lm_head_argmax_cfg[2]),
            int(lm_head_argmax_cfg[3]),
            float(lm_head_argmax_cfg[4]),
            int(lm_head_argmax_cfg[5]),
            bool(lm_head_argmax_cfg[6]),
        )
        if eff_lmh_cfg[0] <= 0 or eff_lmh_cfg[4] <= 0.0 or eff_lmh_cfg[5] not in (256, 512, 1024):
            raise ValueError(f"Invalid lm_head_argmax_cfg: {eff_lmh_cfg}")
    eff_l0_first = bool(l0_attn_first)
    if eff_l0_first and ("l0_attn_first" not in inspect.signature(b1_moe_b2_rpad_kn_chip_sharded_jax).parameters):
        raise ValueError("muse_w75_kn_rpad backend does not support l0_attn_first=True")
    if len(scalar_cfg) != len(_K2_DEFAULT_SCALARS):
        raise ValueError(
            f"scalar_cfg must have {len(_K2_DEFAULT_SCALARS)} entries, got {len(scalar_cfg)}"
        )
    sc_norm = (
        float(scalar_cfg[0]),
        float(scalar_cfg[1]),
        bool(scalar_cfg[2]),
        float(scalar_cfg[3]),
        float(scalar_cfg[4]),
        bool(scalar_cfg[5]),
        float(scalar_cfg[6]),
        bool(scalar_cfg[7]),
        float(scalar_cfg[8]),
        bool(scalar_cfg[9]),
        float(scalar_cfg[10]),
        float(scalar_cfg[11]),
        float(scalar_cfg[12]),
        float(scalar_cfg[13]),
        float(scalar_cfg[14]),
        float(scalar_cfg[15]),
    )
    key = (
        int(world_size),
        bool(bf16_router),
        int(num_replicas),
        bool(has_spec_slot),
        str(replica_cost_mode),
        eff_swa_rope,
        eff_ful_rope,
        bool(has_free_params),
        bool(has_k_summary),
        bool(kv_pack_dense2),
        bool(kv_pack_bd4),
        eff_allow_large_b,
        eff_rmode_swa,
        eff_rmode_ful,
        eff_sw_swa,
        sc_norm,
        eff_fp4,
        eff_fn_last,
        eff_feps,
        eff_fsc,
        eff_lmh_cfg,
        eff_l0_first,
        eff_fp8,
        moe_fp8_optin,
    )
    op = _B1_MOE_B2_KN_RPAD_OPS.get(key)
    if op is not None:
        return op

    with _B1_MOE_LOCK:
        op = _B1_MOE_B2_KN_RPAD_OPS.get(key)
        if op is None:
            base_names = (
                tuple(nm for nm in _KN_BASE_TENSOR_NAMES if nm != "gated_attn")
                if eff_l0_first
                else _KN_BASE_TENSOR_NAMES
            )
            has_rep = int(num_replicas) > 0
            tensor_names = (
                base_names
                + (("cos_sin_step",) if has_rope_any else ())
                + (_KN_REP_TENSOR_NAMES if has_rep else ())
                + (("spec_home_slot_stack",) if has_spec_slot else ())
                + (("free_params_stack",) if has_free_params else ())
                + (("k_summary_full",) if has_k_summary else ())
                + (("lmh_w8k", "lmh_scale") if eff_lmh_cfg is not None else ())
            )
            if len(tensor_names) + len(_KN_STATIC_SPECS) > 37:
                raise ValueError(
                    f"muse_w75_kn_rpad schema exceeds 37-arg limit: "
                    f"{len(tensor_names)} tensors + {len(_KN_STATIC_SPECS)} scalars"
                )
            (
                pa_eps,
                pre_ff_eps,
                pre_ff_sc,
                rmul,
                pre_exp_eps,
                pre_exp_sc,
                post_ff_eps,
                post_ff_sc,
                next_in_eps,
                next_in_sc,
                qkv_eps,
                q_sc,
                rpa_sm_swa,
                rpa_norm_swa,
                rpa_sm_ful,
                rpa_norm_ful,
            ) = sc_norm
            n_t = len(tensor_names)
            n_base = len(base_names)

            def _local_step_c_kn(*args):
                t_args = args[:n_t]
                k_sc, v_sc = args[n_t : n_t + 2]
                pos = n_base
                cs_arg = None
                if has_rope_any:
                    cs_arg = t_args[pos]
                    pos += 1
                rep_args = (None, None, None, None, None)
                if has_rep:
                    rep_args = t_args[pos : pos + 5]
                    pos += 5
                spec_arg = None
                if has_spec_slot:
                    spec_arg = t_args[pos]
                    pos += 1
                fp_arg = None
                if has_free_params:
                    fp_arg = t_args[pos]
                    pos += 1
                ksum_arg = None
                if has_k_summary:
                    ksum_arg = t_args[pos]
                    pos += 1
                lmh_kw: dict = {}
                if eff_lmh_cfg is not None:
                    lmh_w8k_arg, lmh_scale_arg = t_args[pos : pos + 2]
                    lmh_kw = {
                        "lmh_w8k": lmh_w8k_arg,
                        "lmh_scale": lmh_scale_arg,
                        "lmh_local_width": eff_lmh_cfg[0],
                        "lmh_org_vocab_size": eff_lmh_cfg[1],
                        "lmh_global_vocab_size": eff_lmh_cfg[2],
                        "lmh_org_vocab_padded_count": eff_lmh_cfg[3],
                        "lmh_logit_scale": eff_lmh_cfg[4],
                        "lmh_tn": eff_lmh_cfg[5],
                        "lmh_prefetch": eff_lmh_cfg[6],
                        "lmh_compact_imem": True,
                    }
                call_base = (
                    (t_args[0], t_args[1], None, *t_args[2:n_base])
                    if eff_l0_first
                    else t_args[:n_base]
                )
                out = b1_moe_b2_rpad_kn_chip_sharded_jax(
                    *call_base,
                    cos_sin_step=cs_arg,
                    rep_w1_stack=rep_args[0],
                    rep_s1_stack=rep_args[1],
                    rep_w2_stack=rep_args[2],
                    rep_s2_stack=rep_args[3],
                    replica_meta_stack=rep_args[4],
                    spec_home_slot_stack=spec_arg,
                    free_params_stack=fp_arg,
                    k_summary_full=ksum_arg,
                    world_size=world_size,
                    pa_eps=pa_eps,
                    pre_ff_eps=pre_ff_eps,
                    pre_ff_scale_input=pre_ff_sc,
                    router_multiplier=rmul,
                    pre_exp_eps=pre_exp_eps,
                    pre_exp_scale_input=pre_exp_sc,
                    post_ff_eps=post_ff_eps,
                    post_ff_scale_input=post_ff_sc,
                    next_in_eps=next_in_eps,
                    next_in_scale_input=next_in_sc,
                    qkv_norm_eps=qkv_eps,
                    query_scale=q_sc,
                    has_rope_any=has_rope_any,
                    swa_has_rope=eff_swa_rope,
                    ful_has_rope=eff_ful_rope,
                    k_scale=float(k_sc),
                    v_scale=float(v_sc),
                    rpa_sm_scale_swa=rpa_sm_swa,
                    rpa_sliding_window_swa=(eff_sw_swa if eff_sw_swa > 0 else None),
                    rpa_out_norm_eps_swa=rpa_norm_swa,
                    rpa_mode_str_swa=(eff_rmode_swa if eff_rmode_swa else None),
                    rpa_sm_scale_ful=rpa_sm_ful,
                    rpa_out_norm_eps_ful=rpa_norm_ful,
                    rpa_mode_str_ful=(eff_rmode_ful if eff_rmode_ful else None),
                    kv_pack_dense2=bool(kv_pack_dense2),
                    kv_pack_bd4=bool(kv_pack_bd4),
                    replica_cost_mode=str(replica_cost_mode),
                    allow_large_b=eff_allow_large_b,
                    **(
                        {
                            "pre_exp_fp4_act_scale": eff_fp4,
                            "pre_exp_fp8_act_scale": None,
                        }
                        if eff_fp4 > 0.0
                        else (
                            {"pre_exp_fp8_act_scale": eff_fp8}
                            if eff_fp8 is not None
                            else {}
                        )
                    ),
                    **(
                        {
                            "final_norm_only_last": True,
                            "final_eps": eff_feps,
                            "final_scale_input": eff_fsc,
                        }
                        if eff_fn_last
                        else {}
                    ),
                    **lmh_kw,
                    **({"l0_attn_first": True} if eff_l0_first else {}),
                )
                if eff_lmh_cfg is None:
                    return out
                import jax.numpy as jnp

                packed_val, packed_id, kv_out = out
                tokens = int(t_args[3 if eff_l0_first else 2].shape[0])
                pack_rows = int(packed_val.shape[0])
                if pack_rows == 8:
                    out_v = packed_val[0, :tokens].reshape(tokens, 1)
                    out_i = packed_id[0, :tokens].reshape(tokens, 1)
                else:
                    n_chunks = pack_rows // 8
                    out_v = jnp.concatenate(
                        [packed_val[ch * 8, :] for ch in range(n_chunks)], axis=0
                    )[:tokens].reshape(tokens, 1)
                    out_i = jnp.concatenate(
                        [packed_id[ch * 8, :] for ch in range(n_chunks)], axis=0
                    )[:tokens].reshape(tokens, 1)
                return out_v, out_i, kv_out

            rtag = "r16" if bf16_router else "r32"
            stag = "_sp" if has_spec_slot else ""
            ftag = "_dfp" if has_free_params else ""
            qtag = "_q" if has_k_summary else ""
            d2tag = "_bd4" if kv_pack_bd4 else ("_d2" if kv_pack_dense2 else "")
            lbtag = "_lb" if eff_allow_large_b else ("_sb" if eff_allow_large_b is False else "")
            rpatag = (
                f"_r{int(eff_swa_rope) if eff_swa_rope is not None else 'd'}"
                f"{int(eff_ful_rope) if eff_ful_rope is not None else 'd'}"
            )
            fntag = "_fnlmh" if eff_lmh_cfg is not None else ("_fn" if eff_fn_last else "")
            l0tag = "_l0" if eff_l0_first else ""
            swtag = f"_{f'sw{eff_sw_swa}' if eff_sw_swa > 0 else 'full'}"
            kn_sig_items: tuple = (eff_rmode_swa, eff_rmode_ful, sc_norm)
            if eff_fp4 > 0.0:
                kn_sig_items = (*kn_sig_items, eff_fp4)
            if eff_fn_last:
                kn_sig_items = (*kn_sig_items, eff_fn_last, eff_feps, eff_fsc)
            if eff_lmh_cfg is not None:
                kn_sig_items = (*kn_sig_items, eff_lmh_cfg)
            if eff_fp8 is not None or moe_fp8_optin:
                kn_sig_items = (*kn_sig_items, eff_fp8, moe_fp8_optin)
            fp8tag = "_fp8a" if (eff_fp8 is not None or moe_fp8_optin) else ""
            cfg_sig = hashlib.sha1(repr(kn_sig_items).encode("utf-8")).hexdigest()[:8]
            op_name = (
                f"sglang_tpu_pallas::muse_w75_kn_rpad_tp{world_size}_{rtag}_rep{num_replicas}"
                f"_{replica_cost_mode}{stag}{ftag}{qtag}{d2tag}{lbtag}{rpatag}{fntag}{l0tag}{swtag}{fp8tag}_{cfg_sig}"
            )
            op = _export_superkernel_op(
                op_name,
                world_size,
                tensor_names,
                _KN_STATIC_SPECS,
                3 if (eff_lmh_cfg is not None or not eff_fn_last) else 2,
                _local_step_c_kn,
            )
            _B1_MOE_B2_KN_RPAD_OPS[key] = op
    return op


def get_step_c_kv_write_op(
    kv_pack_dense2: bool = False,
    kv_pack_bd4: bool = False,
) -> Callable:
    """Return cached per-device in-place KV writer op (0 copies) for Step (c)."""
    bd4_key = bool(kv_pack_bd4)
    d2_key = bool(kv_pack_dense2) and not bd4_key
    key = (d2_key, bd4_key)
    op = _STEP_C_KV_WRITE_OPS.get(key)
    if op is not None:
        return op

    with _B1_MOE_LOCK:
        op = _STEP_C_KV_WRITE_OPS.get(key)
        if op is None:
            import jax
            from torch_tpu._internal import pallas as _torch_pallas

            from sglang_tpu.muse_megakernel.decode.b1_moe_b2_kernel import (
                write_decode_kv_merged_jax,
            )
            from sglang_tpu.pallas_export import tpu_info_for_cpu_export

            op_name = (
                "sglang_tpu_pallas::muse_w9_step_c_write_kv_bd4"
                if bd4_key
                else (
                    "sglang_tpu_pallas::muse_w9_step_c_write_kv_d2"
                    if d2_key
                    else "sglang_tpu_pallas::muse_w9_step_c_write_kv"
                )
            )

            def _wrapped(
                kv_new: jax.Array,
                kv_cache_fused: jax.Array,
                kv_lens: jax.Array,
                page_indices: jax.Array,
                cu_q_lens: jax.Array,
                cu_kv_lens: jax.Array,
                distribution: jax.Array,
                layer_idx: jax.Array | None = None,
            ) -> jax.Array:
                kv_cache_flat = kv_cache_fused
                if layer_idx is not None:
                    num_blocks, layer_num = kv_cache_fused.shape[:2]
                    kv_cache_flat = kv_cache_fused.reshape(
                        (num_blocks * layer_num,) + kv_cache_fused.shape[2:]
                    )
                    page_indices = page_indices * layer_num + layer_idx.reshape(()).astype(page_indices.dtype)
                updated = write_decode_kv_merged_jax(
                    kv_new,
                    kv_cache_flat,
                    kv_lens,
                    page_indices,
                    cu_q_lens,
                    cu_kv_lens,
                    distribution,
                    kv_pack_dense2=d2_key,
                    kv_pack_bd4=bd4_key,
                )
                return updated.reshape(kv_cache_fused.shape)

            jax_kernel = _torch_pallas.custom_jax_kernel(
                _wrapped,
                name=f"jax_{op_name}",
                static_argnums=(),
                donate_argnums=(1,),
                input_output_aliases={1: 0},
                warn_deprecated=False,
            )

            try:
                torch._C._dispatch_key_for_device("tpu")
                dev_types = ["tpu"]
            except RuntimeError:
                dev_types = None

            @torch.library.custom_op(
                op_name,
                mutates_args=("kv_cache_fused",),
                device_types=dev_types,
            )
            def step_c_kv_write_op(
                kv_new: torch.Tensor,
                kv_cache_fused: torch.Tensor,
                kv_lens: torch.Tensor,
                page_indices: torch.Tensor,
                cu_q_lens: torch.Tensor,
                cu_kv_lens: torch.Tensor,
                distribution: torch.Tensor,
                layer_idx: torch.Tensor | None = None,
            ) -> None:
                with tpu_info_for_cpu_export():
                    jax_kernel(
                        kv_new,
                        kv_cache_fused,
                        kv_lens,
                        page_indices,
                        cu_q_lens,
                        cu_kv_lens,
                        distribution,
                        layer_idx,
                    )

            @step_c_kv_write_op.register_fake
            def _(*args, **kwargs) -> None:
                return None

            _STEP_C_KV_WRITE_OPS[key] = step_c_kv_write_op
            op = step_c_kv_write_op
    return op


def _step_c_kv_write_tags(
    kv_pack_dense2: bool, kv_pack_bd4: bool
) -> tuple[bool, bool, str]:
    bd4_key = bool(kv_pack_bd4)
    d2_key = bool(kv_pack_dense2) and not bd4_key
    suffix = "_bd4" if bd4_key else ("_d2" if d2_key else "")
    return d2_key, bd4_key, suffix


def _get_step_c_kv_write_multi_6d_op_impl(
    *,
    kv_pack_dense2: bool,
    kv_pack_bd4: bool,
    accept_list: bool,
) -> Callable:
    """Shared factory for 6D LayerMajor batched Step (c) KV writer ops."""
    d2_key, bd4_key, suffix = _step_c_kv_write_tags(kv_pack_dense2, kv_pack_bd4)
    key = (d2_key, bd4_key)
    cache = (
        _STEP_C_KV_WRITE_MULTI_6D_LIST_OPS
        if accept_list
        else _STEP_C_KV_WRITE_MULTI_6D_OPS
    )
    op = cache.get(key)
    if op is not None:
        return op

    with _B1_MOE_LOCK:
        op = cache.get(key)
        if op is None:
            import jax
            from torch_tpu._internal import pallas as _torch_pallas

            from sglang_tpu.muse_megakernel.decode.b1_moe_b2_kernel import (
                write_decode_kv_multi_layer_jax,
            )
            from sglang_tpu.pallas_export import tpu_info_for_cpu_export

            list_tag = "_list" if accept_list else ""
            op_name = (
                f"sglang_tpu_pallas::muse_w9_step_c_write_kv_multi_6d{list_tag}{suffix}"
            )

            def _wrapped_6d(
                kv_new_layers,
                kv_cache_fused: jax.Array,
                kv_lens: jax.Array,
                page_indices: jax.Array,
                cu_q_lens: jax.Array,
                cu_kv_lens: jax.Array,
                distribution: jax.Array,
                layer_ids: jax.Array,
            ) -> jax.Array:
                return write_decode_kv_multi_layer_jax(
                    tuple(kv_new_layers) if accept_list else kv_new_layers,
                    kv_cache_fused,
                    kv_lens,
                    page_indices,
                    cu_q_lens,
                    cu_kv_lens,
                    distribution,
                    layer_ids=layer_ids.reshape(-1),
                    kv_pack_dense2=d2_key,
                    kv_pack_bd4=bd4_key,
                    assume_decode_q1=True,
                )

            _wrapped_6d.__annotations__["kv_new_layers"] = (
                tuple[jax.Array, ...] if accept_list else jax.Array
            )
            jax_kernel = _torch_pallas.custom_jax_kernel(
                _wrapped_6d,
                name=f"jax_{op_name}",
                static_argnums=(),
                donate_argnums=(1,),
                input_output_aliases={1: 0},
                warn_deprecated=False,
            )

            try:
                torch._C._dispatch_key_for_device("tpu")
                dev_types = ["tpu"]
            except RuntimeError:
                dev_types = None

            def _op_impl(
                kv_new_layers,
                kv_cache_fused: torch.Tensor,
                kv_lens: torch.Tensor,
                page_indices: torch.Tensor,
                cu_q_lens: torch.Tensor,
                cu_kv_lens: torch.Tensor,
                distribution: torch.Tensor,
                layer_ids: torch.Tensor,
            ) -> None:
                with tpu_info_for_cpu_export():
                    jax_kernel(
                        list(kv_new_layers) if accept_list else kv_new_layers,
                        kv_cache_fused,
                        kv_lens,
                        page_indices,
                        cu_q_lens,
                        cu_kv_lens,
                        distribution,
                        layer_ids,
                    )

            _op_impl.__name__ = f"step_c_kv_write_multi_6d{list_tag}_op"
            _op_impl.__annotations__["kv_new_layers"] = (
                Sequence[torch.Tensor] if accept_list else torch.Tensor
            )
            step_c_op = torch.library.custom_op(
                op_name,
                mutates_args=("kv_cache_fused",),
                device_types=dev_types,
            )(_op_impl)

            @step_c_op.register_fake
            def _(*args, **kwargs) -> None:
                return None

            cache[key] = step_c_op
            op = step_c_op
    return op


def get_step_c_kv_write_multi_6d_op(
    kv_pack_dense2: bool = False,
    kv_pack_bd4: bool = False,
) -> Callable:
    """Return cached batched multi-layer Step (c) KV writer op for 6D KV bundles."""
    return _get_step_c_kv_write_multi_6d_op_impl(
        kv_pack_dense2=kv_pack_dense2,
        kv_pack_bd4=kv_pack_bd4,
        accept_list=False,
    )


def get_step_c_kv_write_multi_6d_list_op(
    kv_pack_dense2: bool = False,
    kv_pack_bd4: bool = False,
) -> Callable:
    """Return cached zero-stack ``Tensor[]`` list Step (c) KV writer op for 6D KV bundles."""
    return _get_step_c_kv_write_multi_6d_op_impl(
        kv_pack_dense2=kv_pack_dense2,
        kv_pack_bd4=kv_pack_bd4,
        accept_list=True,
    )


def get_step_c_kv_write_unified_6d_stack_op(
    n_swa: int,
    n_ful: int,
    n_extra: int,
    *,
    kv_pack_dense2: bool = False,
    kv_pack_bd4: bool = False,
    has_k_summary: bool = False,
) -> Callable:
    """Return cached unified SWA+FULL Step (c) KV writer op reading ``kv_stack`` directly."""
    n_swa_i, n_ful_i, n_extra_i = int(n_swa), int(n_ful), int(n_extra)
    if n_swa_i < 1 or n_ful_i < 1:
        raise ValueError(f"Expected n_swa >= 1 and n_ful >= 1, got {(n_swa_i, n_ful_i)}")
    if not (0 <= n_extra_i <= 4):
        raise ValueError(f"Expected 0 <= n_extra <= 4, got {n_extra_i}")
    d2_key, bd4_key, suffix = _step_c_kv_write_tags(kv_pack_dense2, kv_pack_bd4)
    has_ks_key = bool(has_k_summary)
    if has_ks_key and not (d2_key or bd4_key):
        raise ValueError("has_k_summary requires kv_pack_dense2 or kv_pack_bd4")
    key = (
        (n_swa_i, n_ful_i, n_extra_i, d2_key, bd4_key, True)
        if has_ks_key
        else (n_swa_i, n_ful_i, n_extra_i, d2_key, bd4_key)
    )
    op = _STEP_C_KV_WRITE_UNIFIED_6D_STACK_OPS.get(key)
    if op is not None:
        return op

    with _B1_MOE_LOCK:
        op = _STEP_C_KV_WRITE_UNIFIED_6D_STACK_OPS.get(key)
        if op is None:
            import jax
            from torch_tpu._internal import pallas as _torch_pallas

            from sglang_tpu.pallas_export import tpu_info_for_cpu_export

            op_name = (
                f"sglang_tpu_pallas::muse_w26_step_c_write_kv_unified_6d_stack"
                f"_s{n_swa_i}_f{n_ful_i}_e{n_extra_i}{suffix}"
                f"{'_ksum' if has_ks_key else ''}"
            )
            extra_names = tuple(f"e{i}" for i in range(n_extra_i))
            tail_names = (
                "c_swa",
                "c_ful",
                *(("k_summary_root",) if has_ks_key else ()),
                "kv_lens",
                "pg_swa",
                "pg_ful",
                "cu_q_lens",
                "cu_kv_lens",
                "distribution",
                "src_rows",
                "layer_ids",
            )
            arg_names = ("kv_stack",) + extra_names + tail_names

            def _wrapped_unified(*args):
                kv_stack = args[0]
                extra_kv = args[1 : 1 + n_extra_i]
                rest = args[1 + n_extra_i :]
                c_swa, c_ful = rest[0], rest[1]
                ksum_arg = rest[2] if has_ks_key else None
                (
                    kv_lens,
                    pg_swa,
                    pg_ful,
                    cu_q_lens,
                    cu_kv_lens,
                    distribution,
                    src_rows,
                    layer_ids,
                ) = rest[3 if has_ks_key else 2 :]
                return write_decode_kv_unified_6d_stack_jax(
                    kv_stack,
                    extra_kv,
                    c_swa,
                    c_ful,
                    kv_lens,
                    pg_swa,
                    pg_ful,
                    cu_q_lens,
                    cu_kv_lens,
                    distribution,
                    src_rows,
                    layer_ids,
                    n_swa=n_swa_i,
                    n_ful=n_ful_i,
                    kv_pack_dense2=d2_key,
                    kv_pack_bd4=bd4_key,
                    assume_decode_q1=True,
                    k_summary_root=ksum_arg,
                )

            ret_ann = (
                tuple[(jax.Array, jax.Array, jax.Array)]  # type: ignore[valid-type]
                if has_ks_key
                else tuple[(jax.Array, jax.Array)]  # type: ignore[valid-type]
            )
            _wrapped_unified.__name__ = (
                f"jax_uni_6d_s{n_swa_i}_f{n_ful_i}_e{n_extra_i}{'_ks' if has_ks_key else ''}"
            )
            _wrapped_unified.__signature__ = inspect.Signature(
                parameters=[
                    inspect.Parameter(nm, inspect.Parameter.POSITIONAL_OR_KEYWORD, annotation=jax.Array)
                    for nm in arg_names
                ],
                return_annotation=ret_ann,
            )
            _wrapped_unified.__annotations__ = {nm: jax.Array for nm in arg_names}
            _wrapped_unified.__annotations__["return"] = ret_ann

            c_swa_pos = 1 + n_extra_i
            donated = (
                (c_swa_pos, c_swa_pos + 1, c_swa_pos + 2)
                if has_ks_key
                else (c_swa_pos, c_swa_pos + 1)
            )
            aliases = (
                {c_swa_pos: 0, c_swa_pos + 1: 1, c_swa_pos + 2: 2}
                if has_ks_key
                else {c_swa_pos: 0, c_swa_pos + 1: 1}
            )
            jax_kernel = _torch_pallas.custom_jax_kernel(
                _wrapped_unified,
                name=f"jax_{op_name}",
                static_argnums=(),
                donate_argnums=donated,
                input_output_aliases=aliases,
                warn_deprecated=False,
            )

            try:
                torch._C._dispatch_key_for_device("tpu")
                dev_types = ["tpu"]
            except RuntimeError:
                dev_types = None

            def _op_impl(*args) -> None:
                with tpu_info_for_cpu_export():
                    jax_kernel(*args)

            _op_impl.__name__ = (
                f"step_c_kv_write_unified_6d_s{n_swa_i}_f{n_ful_i}_e{n_extra_i}"
                f"{'_ks' if has_ks_key else ''}_op"
            )
            _op_impl.__signature__ = inspect.Signature(
                parameters=[
                    inspect.Parameter(nm, inspect.Parameter.POSITIONAL_OR_KEYWORD, annotation=torch.Tensor)
                    for nm in arg_names
                ],
                return_annotation=None,
            )
            _op_impl.__annotations__ = {nm: torch.Tensor for nm in arg_names}
            _op_impl.__annotations__["return"] = None

            uni_op = torch.library.custom_op(
                op_name,
                mutates_args=("c_swa", "c_ful", "k_summary_root") if has_ks_key else ("c_swa", "c_ful"),
                device_types=dev_types,
            )(_op_impl)

            @uni_op.register_fake
            def _(*args, **kwargs) -> None:
                return None

            _STEP_C_KV_WRITE_UNIFIED_6D_STACK_OPS[key] = uni_op
            op = uni_op
    return op


def get_step_c_kv_write_multi_5d_op(
    num_layers: int,
    kv_pack_dense2: bool = False,
    kv_pack_bd4: bool = False,
) -> Callable:
    """Return cached batched Step (c) KV writer op for ``2 <= num_layers <= 29`` 5D buffers (``<= 64`` PyTorch args)."""
    if not (2 <= num_layers <= 29):
        raise ValueError(f"Expected 2 <= num_layers <= 29 for 5D multi-write, got {num_layers}")
    d2_key, bd4_key, suffix = _step_c_kv_write_tags(kv_pack_dense2, kv_pack_bd4)
    key = (int(num_layers), d2_key, bd4_key)
    op = _STEP_C_KV_WRITE_MULTI_5D_OPS.get(key)
    if op is not None:
        return op

    with _B1_MOE_LOCK:
        op = _STEP_C_KV_WRITE_MULTI_5D_OPS.get(key)
        if op is None:
            import jax
            from torch_tpu._internal import pallas as _torch_pallas

            from sglang_tpu.muse_megakernel.decode.b1_moe_b2_kernel import (
                write_decode_kv_multi_layer_jax,
            )
            from sglang_tpu.pallas_export import tpu_info_for_cpu_export

            op_name = f"sglang_tpu_pallas::muse_w9_step_c_write_kv_multi_5d_l{num_layers}{suffix}"
            kv_names = tuple(f"kv{i}" for i in range(num_layers))
            cache_names = tuple(f"c{i}" for i in range(num_layers))
            meta_names = ("kv_lens", "page_indices", "cu_q_lens", "cu_kv_lens", "distribution")
            arg_names = kv_names + cache_names + meta_names

            def _wrapped_5d(*args):
                kv_new_layers = args[:num_layers]
                caches = args[num_layers : 2 * num_layers]
                kv_lens, page_indices, cu_q_lens, cu_kv_lens, distribution = args[2 * num_layers :]
                return write_decode_kv_multi_layer_jax(
                    kv_new_layers,
                    caches,
                    kv_lens,
                    page_indices,
                    cu_q_lens,
                    cu_kv_lens,
                    distribution,
                    layer_ids=None,
                    kv_pack_dense2=d2_key,
                    kv_pack_bd4=bd4_key,
                    assume_decode_q1=True,
                )

            _wrapped_5d.__name__ = f"jax_multi_5d_l{num_layers}"
            _wrapped_5d.__signature__ = inspect.Signature(
                parameters=[
                    inspect.Parameter(nm, inspect.Parameter.POSITIONAL_OR_KEYWORD, annotation=jax.Array)
                    for nm in arg_names
                ],
                return_annotation=tuple[(jax.Array,) * num_layers],  # type: ignore[valid-type]
            )
            _wrapped_5d.__annotations__ = {nm: jax.Array for nm in arg_names}
            _wrapped_5d.__annotations__["return"] = tuple[(jax.Array,) * num_layers]  # type: ignore[valid-type]

            jax_kernel = _torch_pallas.custom_jax_kernel(
                _wrapped_5d,
                name=f"jax_{op_name}",
                static_argnums=(),
                donate_argnums=tuple(range(num_layers, 2 * num_layers)),
                input_output_aliases={num_layers + i: i for i in range(num_layers)},
                warn_deprecated=False,
            )

            try:
                torch._C._dispatch_key_for_device("tpu")
                dev_types = ["tpu"]
            except RuntimeError:
                dev_types = None

            def _op_impl(*args) -> None:
                with tpu_info_for_cpu_export():
                    jax_kernel(*args)

            _op_impl.__name__ = f"step_c_kv_write_multi_5d_l{num_layers}_op"
            _op_impl.__signature__ = inspect.Signature(
                parameters=[
                    inspect.Parameter(nm, inspect.Parameter.POSITIONAL_OR_KEYWORD, annotation=torch.Tensor)
                    for nm in arg_names
                ],
                return_annotation=None,
            )
            _op_impl.__annotations__ = {nm: torch.Tensor for nm in arg_names}
            _op_impl.__annotations__["return"] = None

            step_c_kv_write_multi_5d_op = torch.library.custom_op(
                op_name,
                mutates_args=cache_names,
                device_types=dev_types,
            )(_op_impl)

            @step_c_kv_write_multi_5d_op.register_fake
            def _(*args, **kwargs) -> None:
                return None

            _STEP_C_KV_WRITE_MULTI_5D_OPS[key] = step_c_kv_write_multi_5d_op
            op = step_c_kv_write_multi_5d_op
    return op


def get_step_c_kv_write_multi_5d_list_op(
    num_layers: int,
    kv_pack_dense2: bool = False,
    kv_pack_bd4: bool = False,
) -> Callable:
    """Return cached Step (c) KV writer op for ``30 <= num_layers <= 48`` 5D buffers.

    New-KV rows travel as one ``Sequence[torch.Tensor]`` (``Tensor[]``) arg, so ``num_layers``
    mutated caches + 5 metadata tensors stay ``<= 64`` PyTorch args with zero ``torch.stack``
    copies, letting all 46 SWA layers flush in one pallas_call instead of ``[29, 17]``.
    """
    if not (
        _STEP_C_KV_MULTI_5D_MAX_LAYERS < num_layers <= _STEP_C_KV_MULTI_5D_LIST_MAX_LAYERS
    ):
        raise ValueError(
            f"Expected {_STEP_C_KV_MULTI_5D_MAX_LAYERS + 1} <= num_layers <= "
            f"{_STEP_C_KV_MULTI_5D_LIST_MAX_LAYERS} for 5D list multi-write, got {num_layers}"
        )
    d2_key, bd4_key, suffix = _step_c_kv_write_tags(kv_pack_dense2, kv_pack_bd4)
    key = (int(num_layers), d2_key, bd4_key)
    op = _STEP_C_KV_WRITE_MULTI_5D_LIST_OPS.get(key)
    if op is not None:
        return op

    with _B1_MOE_LOCK:
        op = _STEP_C_KV_WRITE_MULTI_5D_LIST_OPS.get(key)
        if op is None:
            import jax
            from torch_tpu._internal import pallas as _torch_pallas

            from sglang_tpu.muse_megakernel.decode.b1_moe_b2_kernel import (
                write_decode_kv_multi_layer_jax,
            )
            from sglang_tpu.pallas_export import tpu_info_for_cpu_export

            op_name = (
                f"sglang_tpu_pallas::muse_w9_step_c_write_kv_multi_5d_list_l{num_layers}{suffix}"
            )
            cache_names = tuple(f"c{i}" for i in range(num_layers))
            meta_names = ("kv_lens", "page_indices", "cu_q_lens", "cu_kv_lens", "distribution")
            tensor_names = cache_names + meta_names

            def _wrapped_5d_list(kv_new_layers, *caches_and_meta):
                caches = caches_and_meta[:num_layers]
                kv_lens, page_indices, cu_q_lens, cu_kv_lens, distribution = caches_and_meta[
                    num_layers:
                ]
                return write_decode_kv_multi_layer_jax(
                    tuple(kv_new_layers),
                    caches,
                    kv_lens,
                    page_indices,
                    cu_q_lens,
                    cu_kv_lens,
                    distribution,
                    layer_ids=None,
                    kv_pack_dense2=d2_key,
                    kv_pack_bd4=bd4_key,
                    assume_decode_q1=True,
                )

            ret_ann = tuple[(jax.Array,) * num_layers]  # type: ignore[valid-type]
            _wrapped_5d_list.__name__ = f"jax_multi_5d_list_l{num_layers}"
            _wrapped_5d_list.__signature__ = inspect.Signature(
                parameters=[
                    inspect.Parameter(
                        "kv_new_layers",
                        inspect.Parameter.POSITIONAL_OR_KEYWORD,
                        annotation=tuple[jax.Array, ...],
                    )
                ]
                + [
                    inspect.Parameter(nm, inspect.Parameter.POSITIONAL_OR_KEYWORD, annotation=jax.Array)
                    for nm in tensor_names
                ],
                return_annotation=ret_ann,
            )
            _wrapped_5d_list.__annotations__ = {
                "kv_new_layers": tuple[jax.Array, ...],
                **{nm: jax.Array for nm in tensor_names},
                "return": ret_ann,
            }

            # Parameter 0 is the Tensor[] list; caches are parameters 1..num_layers.
            jax_kernel = _torch_pallas.custom_jax_kernel(
                _wrapped_5d_list,
                name=f"jax_{op_name}",
                static_argnums=(),
                donate_argnums=tuple(range(1, 1 + num_layers)),
                input_output_aliases={1 + i: i for i in range(num_layers)},
                warn_deprecated=False,
            )

            try:
                torch._C._dispatch_key_for_device("tpu")
                dev_types = ["tpu"]
            except RuntimeError:
                dev_types = None

            def _op_impl(kv_new_layers, *args) -> None:
                with tpu_info_for_cpu_export():
                    jax_kernel(list(kv_new_layers), *args)

            _op_impl.__name__ = f"step_c_kv_write_multi_5d_list_l{num_layers}_op"
            _op_impl.__signature__ = inspect.Signature(
                parameters=[
                    inspect.Parameter(
                        "kv_new_layers",
                        inspect.Parameter.POSITIONAL_OR_KEYWORD,
                        annotation=Sequence[torch.Tensor],
                    )
                ]
                + [
                    inspect.Parameter(nm, inspect.Parameter.POSITIONAL_OR_KEYWORD, annotation=torch.Tensor)
                    for nm in tensor_names
                ],
                return_annotation=None,
            )
            _op_impl.__annotations__ = {
                "kv_new_layers": Sequence[torch.Tensor],
                **{nm: torch.Tensor for nm in tensor_names},
                "return": None,
            }

            step_c_kv_write_multi_5d_list_op = torch.library.custom_op(
                op_name,
                mutates_args=cache_names,
                device_types=dev_types,
            )(_op_impl)

            @step_c_kv_write_multi_5d_list_op.register_fake
            def _(*args, **kwargs) -> None:
                return None

            _STEP_C_KV_WRITE_MULTI_5D_LIST_OPS[key] = step_c_kv_write_multi_5d_list_op
            op = step_c_kv_write_multi_5d_list_op
    return op


_STEP_C_QUEST_K_SUMMARY_PREWARM_PAGE_SIZES = (64, 128, 256, 512, 1024)
_STEP_C_QUEST_K_SUMMARY_PREWARM_MAX_LAYERS = 17


def get_step_c_quest_k_summary_op(
    num_layers: int,
    page_size: int,
    kv_pack_bd4: bool = False,
    root: bool = False,
) -> Callable:
    """Return cached Step (c) Quest ``k_summary`` updater op for ``num_layers`` Full layers.

    New-KV rows travel read-only as one ``Tensor[]`` arg; every summary is its own mutated
    parameter (TorchTPU writes back only per-parameter aliases, never list elements).
    With ``root=True`` one layer-major root summary is the only mutated parameter and an
    ``(L,)`` int32 ``layer_page_offsets`` tensor selects each layer's rows.
    """
    if not 1 <= num_layers <= _STEP_C_KV_MULTI_5D_LIST_MAX_LAYERS:
        raise ValueError(
            f"Expected 1 <= num_layers <= {_STEP_C_KV_MULTI_5D_LIST_MAX_LAYERS}, got {num_layers}"
        )
    key = (int(num_layers), int(page_size), bool(kv_pack_bd4), bool(root))
    op = _STEP_C_QUEST_K_SUMMARY_OPS.get(key)
    if op is not None:
        return op

    with _B1_MOE_LOCK:
        op = _STEP_C_QUEST_K_SUMMARY_OPS.get(key)
        if op is None:
            import jax
            from torch_tpu._internal import pallas as _torch_pallas

            from sglang_tpu.muse_megakernel.decode.quest_k_summary_kernel import (
                update_quest_k_summary_multi_layer_jax,
            )
            from sglang_tpu.pallas_export import tpu_info_for_cpu_export

            op_name = (
                f"sglang_tpu_pallas::muse_w9_step_c_quest_k_summary_l{num_layers}"
                f"{'_root' if root else ''}_p{page_size}{'_bd4' if kv_pack_bd4 else ''}"
            )
            sum_names = ("s_root",) if root else tuple(f"s{i}" for i in range(num_layers))
            n_sum = len(sum_names)
            meta_names = (
                *(("layer_page_offsets",) if root else ()),
                "kv_lens", "page_indices", "cu_q_lens", "cu_kv_lens", "distribution",
            )
            tensor_names = sum_names + meta_names

            def _wrapped(kv_new_layers, *sums_and_meta):
                meta = sums_and_meta[n_sum:]
                return update_quest_k_summary_multi_layer_jax(
                    tuple(kv_new_layers),
                    sums_and_meta[:n_sum],
                    *(meta[1:] if root else meta),
                    page_size=int(page_size),
                    kv_pack_bd4=bool(kv_pack_bd4),
                    layer_page_offsets=meta[0] if root else None,
                )

            ret_ann = tuple[(jax.Array,) * n_sum]  # type: ignore[valid-type]
            _wrapped.__name__ = f"jax_quest_k_summary_l{num_layers}{'_root' if root else ''}"
            _wrapped.__signature__ = inspect.Signature(
                parameters=[
                    inspect.Parameter(
                        "kv_new_layers",
                        inspect.Parameter.POSITIONAL_OR_KEYWORD,
                        annotation=tuple[jax.Array, ...],
                    )
                ]
                + [
                    inspect.Parameter(nm, inspect.Parameter.POSITIONAL_OR_KEYWORD, annotation=jax.Array)
                    for nm in tensor_names
                ],
                return_annotation=ret_ann,
            )
            _wrapped.__annotations__ = {
                "kv_new_layers": tuple[jax.Array, ...],
                **{nm: jax.Array for nm in tensor_names},
                "return": ret_ann,
            }

            # Parameter 0 is the read-only Tensor[] list; summaries are parameters 1..n_sum.
            jax_kernel = _torch_pallas.custom_jax_kernel(
                _wrapped,
                name=f"jax_{op_name}",
                static_argnums=(),
                donate_argnums=tuple(range(1, 1 + n_sum)),
                input_output_aliases={1 + i: i for i in range(n_sum)},
                warn_deprecated=False,
            )

            try:
                torch._C._dispatch_key_for_device("tpu")
                dev_types = ["tpu"]
            except RuntimeError:
                dev_types = None

            def _op_impl(kv_new_layers, *args) -> None:
                with tpu_info_for_cpu_export():
                    jax_kernel(list(kv_new_layers), *args)

            _op_impl.__name__ = f"step_c_quest_k_summary_l{num_layers}{'_root' if root else ''}_op"
            _op_impl.__signature__ = inspect.Signature(
                parameters=[
                    inspect.Parameter(
                        "kv_new_layers",
                        inspect.Parameter.POSITIONAL_OR_KEYWORD,
                        annotation=Sequence[torch.Tensor],
                    )
                ]
                + [
                    inspect.Parameter(nm, inspect.Parameter.POSITIONAL_OR_KEYWORD, annotation=torch.Tensor)
                    for nm in tensor_names
                ],
                return_annotation=None,
            )
            _op_impl.__annotations__ = {
                "kv_new_layers": Sequence[torch.Tensor],
                **{nm: torch.Tensor for nm in tensor_names},
                "return": None,
            }

            quest_op = torch.library.custom_op(
                op_name,
                mutates_args=sum_names,
                device_types=dev_types,
            )(_op_impl)

            @quest_op.register_fake
            def _(*args, **kwargs) -> None:
                return None

            _STEP_C_QUEST_K_SUMMARY_OPS[key] = quest_op
            op = quest_op
    return op


def _resolve_entry_kv_4d(entry: tuple) -> torch.Tensor:
    """Return the per-layer 4D KV tensor for ``entry``, slicing ``kv_stack`` only on fallback."""
    if len(entry) >= 14 and entry[13] is not None:
        return entry[7][int(entry[13])]
    return entry[7]


def _flush_quest_k_summaries(grp: list) -> None:
    """Issue one Quest ``k_summary`` update for the group's entries carrying ``e[12]``."""
    entries = [e for e in grp if len(e) >= 13 and e[12] is not None]
    if not entries:
        return
    kv_cache0, kv_lens, page_indices, cu_q_lens, cu_kv_lens, distribution = entries[0][:6]
    dense2, bd4 = bool(entries[0][8]), bool(entries[0][9])
    pack = 4 if bd4 else (2 if dense2 else 1)
    page_size = int(kv_cache0.shape[-4]) * pack
    if entries[0][6] is not None:
        # Bundle layout: every layer shares one root summary; e[6] is its page offset.
        get_step_c_quest_k_summary_op(len(entries), page_size, kv_pack_bd4=bd4, root=True)(
            [_resolve_entry_kv_4d(e) for e in entries],
            entries[0][12],
            torch.cat([e[6].reshape(1) for e in entries]).to(torch.int32),
            kv_lens,
            page_indices,
            cu_q_lens,
            cu_kv_lens,
            distribution,
        )
        return
    get_step_c_quest_k_summary_op(len(entries), page_size, kv_pack_bd4=bd4)(
        [_resolve_entry_kv_4d(e) for e in entries],
        *(e[12] for e in entries),
        kv_lens,
        page_indices,
        cu_q_lens,
        cu_kv_lens,
        distribution,
    )


def _step_c_kv_list_enabled() -> bool:
    """Whether Step (c) 5D flush may use the ``Tensor[]`` list writer for 30..48-layer runs."""
    from sglang_tpu.envs import envs as tpu_envs

    return bool(tpu_envs.SGLANG_TPU_MUSE_DECODE_STEP_C_KV_LIST48.get())


def _try_flush_unified_6d_stack(groups: dict[tuple, list]) -> bool:
    """Coalesce SWA+FULL 6D LayerMajor writes into one direct ``kv_stack`` launch when eligible."""
    if len(groups) != 2:
        return False
    grp_list = list(groups.values())
    g0, g1 = grp_list[0], grp_list[1]
    if not g0 or not g1:
        return False
    for g in (g0, g1):
        if len(g[0]) < 11 or not isinstance(g[0][10], tuple) or len(g[0][10]) < 2:
            return False
    sw0, sw1 = g0[0][10][1], g1[0][10][1]
    if not isinstance(sw0, bool) or not isinstance(sw1, bool) or sw0 == sw1:
        return False
    s_grp, f_grp = (g0, g1) if sw0 else (g1, g0)

    c_swa, kv_lens, pg_swa, cu_q_lens, cu_kv_lens, distribution, _, _, d2_0, bd4_0 = s_grp[0][:10]
    c_ful, _, pg_ful, f_dist = f_grp[0][0], f_grp[0][1], f_grp[0][2], f_grp[0][5]
    if c_swa is c_ful or c_swa.ndim != 6 or c_ful.ndim != 6:
        return False
    if c_swa.shape[2:] != c_ful.shape[2:] or c_swa.dtype != c_ful.dtype:
        return False
    if f_dist is not distribution and not (
        distribution.ndim == 1
        and f_dist.ndim == 1
        and int(distribution.shape[0]) == 3
        and int(f_dist.shape[0]) > 3
    ):
        return False
    d2_key, bd4_key, _ = _step_c_kv_write_tags(bool(d2_0), bool(bd4_0))
    for g, ref_c, ref_pg, ref_dist in (
        (s_grp, c_swa, pg_swa, distribution),
        (f_grp, c_ful, pg_ful, f_dist),
    ):
        for e in g:
            if (
                e[0] is not ref_c
                or e[1] is not kv_lens
                or e[2] is not ref_pg
                or e[3] is not cu_q_lens
                or e[4] is not cu_kv_lens
                or e[5] is not ref_dist
                or e[6] is None
                or _step_c_kv_write_tags(bool(e[8]), bool(e[9]))[:2] != (d2_key, bd4_key)
            ):
                return False

    all_entries = (*s_grp, *f_grp)
    if not any(len(e) >= 14 and e[13] is not None for e in all_entries):
        return False
    kv_stack: Optional[torch.Tensor] = None
    extra_kv: list[torch.Tensor] = []
    raw_src: list[tuple[bool, int]] = []
    for e in all_entries:
        if len(e) >= 14 and e[13] is not None:
            st = e[7]
            st_idx = int(e[13])
            if st.ndim != 5 or not (0 <= st_idx < int(st.shape[0])):
                return False
            if kv_stack is None:
                kv_stack = st
            elif st is not kv_stack:
                return False
            raw_src.append((True, st_idx))
        else:
            ekv = e[7]
            if ekv.ndim != 4:
                return False
            ex_idx = -1
            for idx, ex in enumerate(extra_kv):
                if ex is ekv:
                    ex_idx = idx
                    break
            if ex_idx < 0:
                ex_idx = len(extra_kv)
                extra_kv.append(ekv)
            raw_src.append((False, ex_idx))
    if kv_stack is None or kv_stack.shape[0] < 2 or len(extra_kv) > 4:
        return False
    if len(all_entries) > int(kv_stack.shape[0]) + len(extra_kv):
        return False
    t_tokens = int(kv_stack.shape[1])
    if t_tokens < 8 or (t_tokens % 8) != 0:
        return False
    tail_shape = tuple(kv_stack.shape[2:])
    if tail_shape != tuple(c_swa.shape[3:]) or kv_stack.dtype != c_swa.dtype:
        return False
    for ekv in extra_kv:
        if tuple(ekv.shape) != (t_tokens, *tail_shape) or ekv.dtype != kv_stack.dtype:
            return False

    fused_ksum: Optional[torch.Tensor] = None
    has_swa_ks = any(len(e) >= 13 and e[12] is not None for e in s_grp)
    ful_ks_entries = [e for e in f_grp if len(e) >= 13 and e[12] is not None]
    if not has_swa_ks and len(ful_ks_entries) == len(f_grp) and ful_ks_entries and (d2_key or bd4_key):
        ks0 = ful_ks_entries[0][12]
        if (
            ks0.ndim == 3
            and ks0.dtype == c_ful.dtype
            and int(ks0.shape[2]) == 256
            and int(ks0.shape[1]) in (1, 4, 8)
            and all(e[12] is ks0 for e in ful_ks_entries)
        ):
            fused_ksum = ks0

    key = (
        (len(s_grp), len(f_grp), len(extra_kv), d2_key, bd4_key, True)
        if fused_ksum is not None
        else (len(s_grp), len(f_grp), len(extra_kv), d2_key, bd4_key)
    )
    compiler_mod = getattr(torch, "compiler", None)
    if (
        compiler_mod is not None
        and compiler_mod.is_compiling()
        and key not in _STEP_C_KV_WRITE_UNIFIED_6D_STACK_OPS
    ):
        return False

    if fused_ksum is None:
        _flush_quest_k_summaries(s_grp)
        _flush_quest_k_summaries(f_grp)

    n_stack = int(kv_stack.shape[0])
    src_rows_list = [idx if is_st else (n_stack + idx) for is_st, idx in raw_src]
    src_rows_t = torch.tensor(src_rows_list, dtype=torch.int32, device=kv_stack.device)
    layer_ids = torch.cat([e[6].reshape(1) for e in all_entries], dim=0).to(torch.int32)
    ks_tail = (fused_ksum,) if fused_ksum is not None else ()
    get_step_c_kv_write_unified_6d_stack_op(
        len(s_grp),
        len(f_grp),
        len(extra_kv),
        kv_pack_dense2=d2_key,
        kv_pack_bd4=bd4_key,
        has_k_summary=(fused_ksum is not None),
    )(
        kv_stack,
        *extra_kv,
        c_swa,
        c_ful,
        *ks_tail,
        kv_lens,
        pg_swa,
        pg_ful,
        cu_q_lens,
        cu_kv_lens,
        distribution,
        src_rows_t,
        layer_ids,
    )
    return True


def flush_pending_step_c_kv_writes(pending_writes: list) -> None:
    """Flush accumulated Step (c) KV writes via batched multi-layer Pallas writers."""
    if not pending_writes:
        return
    groups: dict[tuple, list] = {}
    for entry in pending_writes:
        kv_cache, _, _, _, _, _, kv_layer_idx, _, dense2, bd4 = entry[:10]
        key = (
            entry[10]
            if len(entry) >= 12
            else (
                id(kv_cache) if kv_layer_idx is not None else 0,
                id(entry[2]),
                id(entry[5]),
                id(entry[1]),
                id(entry[3]),
                id(entry[4]),
                bool(dense2),
                bool(bd4),
            )
        )
        groups.setdefault(key, []).append(entry)

    if _try_flush_unified_6d_stack(groups):
        return

    for grp in groups.values():
        # Quest summaries read only the new-KV rows, so they can go ahead of the KV writes.
        _flush_quest_k_summaries(grp)
        (
            kv_cache0,
            kv_lens,
            page_indices,
            cu_q_lens,
            cu_kv_lens,
            distribution,
            kv_layer_idx0,
            _,
            dense2,
            bd4,
        ) = grp[0][:10]
        if len(grp) == 1:
            get_step_c_kv_write_op(kv_pack_dense2=dense2, kv_pack_bd4=bd4)(
                _resolve_entry_kv_4d(grp[0]),
                kv_cache0,
                kv_lens,
                page_indices,
                cu_q_lens,
                cu_kv_lens,
                distribution,
                kv_layer_idx0,
            )
            continue

        if kv_layer_idx0 is not None:
            layer_ids = torch.cat([e[6].reshape(1) for e in grp], dim=0).to(torch.int32)
            get_step_c_kv_write_multi_6d_list_op(kv_pack_dense2=dense2, kv_pack_bd4=bd4)(
                [_resolve_entry_kv_4d(e) for e in grp],
                kv_cache0,
                kv_lens,
                page_indices,
                cu_q_lens,
                cu_kv_lens,
                distribution,
                layer_ids,
            )
            continue

        max_run = (
            _STEP_C_KV_MULTI_5D_LIST_MAX_LAYERS
            if _step_c_kv_list_enabled()
            else _STEP_C_KV_MULTI_5D_MAX_LAYERS
        )
        runs: list[list] = []
        cur_run: list = []
        seen_ids: set[int] = set()
        for entry in grp:
            cid = int(entry[11]) if len(entry) >= 12 else id(entry[0])
            if len(cur_run) >= max_run or cid in seen_ids:
                runs.append(cur_run)
                cur_run = []
                seen_ids = set()
            cur_run.append(entry)
            seen_ids.add(cid)
        if cur_run:
            runs.append(cur_run)

        chunks: list[list] = []
        for run in runs:
            # Emit prewarmed chunk sizes from {1} U {2..17} U {29}: split 18..28 as (16, rem - 16)
            # so 46 SWA layers (Fused L0 + 45 Step c SWA) flush in 2 launches [29, 17] (no 1-layer tail).
            # With STEP_C_KV_LIST48, 30..48-layer runs go out in one Tensor[] launch ([46]).
            if 18 <= len(run) <= 28:
                chunks.append(run[:16])
                chunks.append(run[16:])
            else:
                chunks.append(run)

        for ch in chunks:
            if len(ch) == 1:
                get_step_c_kv_write_op(kv_pack_dense2=dense2, kv_pack_bd4=bd4)(
                    _resolve_entry_kv_4d(ch[0]),
                    ch[0][0],
                    kv_lens,
                    page_indices,
                    cu_q_lens,
                    cu_kv_lens,
                    distribution,
                    None,
                )
            elif len(ch) > _STEP_C_KV_MULTI_5D_MAX_LAYERS:
                get_step_c_kv_write_multi_5d_list_op(
                    len(ch), kv_pack_dense2=dense2, kv_pack_bd4=bd4
                )(
                    [_resolve_entry_kv_4d(e) for e in ch],
                    *(e[0] for e in ch),
                    kv_lens,
                    page_indices,
                    cu_q_lens,
                    cu_kv_lens,
                    distribution,
                )
            else:
                get_step_c_kv_write_multi_5d_op(
                    len(ch), kv_pack_dense2=dense2, kv_pack_bd4=bd4
                )(
                    *(_resolve_entry_kv_4d(e) for e in ch),
                    *(e[0] for e in ch),
                    kv_lens,
                    page_indices,
                    cu_q_lens,
                    cu_kv_lens,
                    distribution,
                )


def get_b1_moe_chip_sharded_op(
    world_size: int,
    *,
    bf16_router: bool = True,
    num_replicas: int = 0,
    has_spec_slot: bool = False,
    replica_cost_mode: str = "tiles",
    return_sharded: bool = True,
    has_free_params: bool = False,
) -> Callable:
    """Return cached TorchTPU custom op for Step (a) ``[chip_b1 + muse_sparse]``."""
    if world_size not in SUPPORTED_WORLD_SIZES:
        raise ValueError(
            f"b1_moe superkernel requires world_size in {SUPPORTED_WORLD_SIZES}, got {world_size}"
        )
    key = (
        int(world_size),
        bool(bf16_router),
        int(num_replicas),
        bool(has_spec_slot),
        str(replica_cost_mode),
        bool(return_sharded),
        bool(has_free_params),
    )
    op = _B1_MOE_OPS.get(key)
    if op is not None:
        return op

    with _B1_MOE_LOCK:
        op = _B1_MOE_OPS.get(key)
        if op is None:
            has_rep = num_replicas > 0
            tensor_names = (
                _B1_BASE_TENSOR_NAMES
                + (_REPLICA_TENSOR_NAMES if has_rep else ())
                + (("spec_home_slot",) if has_spec_slot else ())
                + (("free_params",) if has_free_params else ())
            )
            n_base = len(_B1_BASE_TENSOR_NAMES)

            def _local_b1_moe(*args):
                n_t = len(tensor_names)
                t_args = args[:n_t]
                pa_eps, pre_ff_eps, pre_ff_sc, rmul, pre_exp_eps, pre_exp_sc = args[
                    n_t : n_t + 6
                ]
                pos = n_base
                rep_args = (None, None, None, None, None)
                if has_rep:
                    rep_args = t_args[pos : pos + 5]
                    pos += 5
                spec_arg = None
                if has_spec_slot:
                    spec_arg = t_args[pos]
                    pos += 1
                fp_arg = t_args[pos] if has_free_params else None
                return b1_moe_chip_sharded_jax(
                    *t_args[:n_base],
                    rep_w1=rep_args[0],
                    rep_s1=rep_args[1],
                    rep_w2=rep_args[2],
                    rep_s2=rep_args[3],
                    replica_meta=rep_args[4],
                    spec_home_slot=spec_arg,
                    free_params=fp_arg,
                    world_size=world_size,
                    pa_eps=float(pa_eps),
                    pre_ff_eps=float(pre_ff_eps),
                    pre_ff_scale_input=bool(pre_ff_sc),
                    router_multiplier=float(rmul),
                    pre_exp_eps=float(pre_exp_eps),
                    pre_exp_scale_input=bool(pre_exp_sc),
                    return_sharded=bool(return_sharded),
                    replica_cost_mode=str(replica_cost_mode),
                )

            rtag = "r16" if bf16_router else "r32"
            sh_tag = "_sh" if return_sharded else "_rep"
            stag = "_sp" if has_spec_slot else ""
            ftag = "_dfp" if has_free_params else ""
            op_name = (
                f"sglang_tpu_pallas::muse_w9_b1_moe_tp{world_size}"
                f"_{rtag}_rep{num_replicas}_{replica_cost_mode}{stag}{ftag}{sh_tag}"
            )
            op = _export_superkernel_op(
                op_name,
                world_size,
                tensor_names,
                _B1_STATIC_SPECS,
                2,
                _local_b1_moe,
            )
            _B1_MOE_OPS[key] = op
    return op


def _get_b1_moe_fnorm_op(
    world_size: int,
    *,
    cache: dict[tuple, Callable],
    jax_fn: Callable,
    op_prefix: str,
    bf16_router: bool,
    num_replicas: int,
    has_spec_slot: bool,
    replica_cost_mode: str,
    has_free_params: bool,
) -> Callable:
    """Shared factory for fused L61 Final Norm superkernel custom ops."""
    if world_size not in SUPPORTED_WORLD_SIZES:
        raise ValueError(
            f"{op_prefix} requires world_size in {SUPPORTED_WORLD_SIZES}, got {world_size}"
        )
    key = (
        int(world_size),
        bool(bf16_router),
        int(num_replicas),
        bool(has_spec_slot),
        str(replica_cost_mode),
        bool(has_free_params),
    )
    op = cache.get(key)
    if op is not None:
        return op

    with _B1_MOE_LOCK:
        op = cache.get(key)
        if op is None:
            has_rep = num_replicas > 0
            tensor_names = (
                _B1_BASE_TENSOR_NAMES
                + _B2_FNORM_TENSOR_NAMES
                + (_REPLICA_TENSOR_NAMES if has_rep else ())
                + (("spec_home_slot",) if has_spec_slot else ())
                + (("free_params",) if has_free_params else ())
            )
            static_specs = _B1_STATIC_SPECS + _FNORM_STATIC_SPECS
            n_base = len(_B1_BASE_TENSOR_NAMES) + len(_B2_FNORM_TENSOR_NAMES)

            def _local_fnorm(*args):
                n_t = len(tensor_names)
                t_args = args[:n_t]
                s_args = args[n_t:]
                pos = n_base
                rep_args = (None, None, None, None, None)
                if has_rep:
                    rep_args = t_args[pos : pos + 5]
                    pos += 5
                spec_arg = None
                if has_spec_slot:
                    spec_arg = t_args[pos]
                    pos += 1
                fp_arg = t_args[pos] if has_free_params else None
                (
                    pa_eps,
                    pre_ff_eps,
                    pre_ff_sc,
                    rmul,
                    pre_exp_eps,
                    pre_exp_sc,
                    post_ff_eps,
                    post_ff_sc,
                    final_eps,
                    final_sc,
                ) = s_args
                return jax_fn(
                    *t_args[:n_base],
                    rep_w1=rep_args[0],
                    rep_s1=rep_args[1],
                    rep_w2=rep_args[2],
                    rep_s2=rep_args[3],
                    replica_meta=rep_args[4],
                    spec_home_slot=spec_arg,
                    free_params=fp_arg,
                    world_size=world_size,
                    pa_eps=float(pa_eps),
                    pre_ff_eps=float(pre_ff_eps),
                    pre_ff_scale_input=bool(pre_ff_sc),
                    router_multiplier=float(rmul),
                    pre_exp_eps=float(pre_exp_eps),
                    pre_exp_scale_input=bool(pre_exp_sc),
                    post_ff_eps=float(post_ff_eps),
                    post_ff_scale_input=bool(post_ff_sc),
                    final_eps=float(final_eps),
                    final_scale_input=bool(final_sc),
                    replica_cost_mode=str(replica_cost_mode),
                )

            rtag = "r16" if bf16_router else "r32"
            stag = "_sp" if has_spec_slot else ""
            ftag = "_dfp" if has_free_params else ""
            op_name = (
                f"sglang_tpu_pallas::{op_prefix}_tp{world_size}"
                f"_{rtag}_rep{num_replicas}_{replica_cost_mode}{stag}{ftag}"
            )
            op = _export_superkernel_op(
                op_name,
                world_size,
                tensor_names,
                static_specs,
                1,
                _local_fnorm,
            )
            cache[key] = op
    return op


def get_b1_moe_fnorm_chip_sharded_op(
    world_size: int,
    *,
    bf16_router: bool = True,
    num_replicas: int = 0,
    has_spec_slot: bool = False,
    replica_cost_mode: str = "tiles",
    has_free_params: bool = False,
) -> Callable:
    """Return cached TorchTPU custom op for fused chip-sharded L61 Final Norm superkernel."""
    return _get_b1_moe_fnorm_op(
        world_size,
        cache=_B1_MOE_FNORM_OPS,
        jax_fn=b1_moe_fnorm_chip_sharded_jax,
        op_prefix="muse_w9_b1_moe_fnorm",
        bf16_router=bf16_router,
        num_replicas=num_replicas,
        has_spec_slot=has_spec_slot,
        replica_cost_mode=replica_cost_mode,
        has_free_params=has_free_params,
    )


def get_b1_moe_fnorm_replicated_b16_op(
    world_size: int,
    *,
    bf16_router: bool = True,
    num_replicas: int = 0,
    has_spec_slot: bool = False,
    replica_cost_mode: str = "tiles",
    has_free_params: bool = False,
) -> Callable:
    """Return cached TorchTPU custom op for fused replicated ``B=8/16`` L61 Final Norm superkernel."""
    return _get_b1_moe_fnorm_op(
        world_size,
        cache=_B1_MOE_FNORM_B16_OPS,
        jax_fn=b1_moe_fnorm_replicated_b16_jax,
        op_prefix="muse_w9_b1_moe_fnorm_rep_b16",
        bf16_router=bf16_router,
        num_replicas=num_replicas,
        has_spec_slot=has_spec_slot,
        replica_cost_mode=replica_cost_mode,
        has_free_params=has_free_params,
    )


_EMBED_L0_BASE_TENSOR_NAMES = (
    "input_ids",
    "embed_weight_shard",
    "l0_in_gain",
    "l0_w_qkv_w8k",
    "l0_s_qkv",
    "l0_w_gate_w8k",
    "l0_s_gate",
    "kv_cache_fused",
    "kv_lens",
    "page_indices",
    "cu_q_lens",
    "cu_kv_lens",
    "distribution",
)

_EMBED_L0_STATIC_SPECS: tuple[tuple[str, type], ...] = (
    ("embed_eps", float),
    ("l0_eps", float),
    ("l0_scale_input", bool),
    ("qkv_norm_eps", float),
    ("query_scale", float),
    ("k_scale", float),
    ("v_scale", float),
    ("rpa_sm_scale", float),
    ("rpa_sliding_window", int),
    ("rpa_k_scale", float),
    ("rpa_v_scale", float),
    ("rpa_out_norm_eps", float),
)


def _get_embed_l0_rpad_op(
    world_size: int,
    *,
    cache: dict[tuple, Callable],
    jax_fn: Callable,
    op_prefix: str,
    has_rope: bool = True,
    has_layer_idx: bool = False,
    kv_pack_dense2: bool = False,
    kv_pack_bd4: bool = False,
    rpa_mode_str: str = "",
) -> Callable:
    """Return cached TorchTPU custom op for fused L0 ``[embed + norms + QKV/gate/epi + RPAd]``."""
    if world_size not in SUPPORTED_WORLD_SIZES:
        raise ValueError(
            f"embed_l0_rpad requires world_size in {SUPPORTED_WORLD_SIZES}, got {world_size}"
        )
    if kv_pack_bd4:
        kv_pack_dense2 = False
    key = (
        int(world_size),
        bool(has_rope),
        bool(has_layer_idx),
        bool(kv_pack_dense2),
        bool(kv_pack_bd4),
        str(rpa_mode_str),
    )
    op = cache.get(key)
    if op is not None:
        return op

    with _B1_MOE_LOCK:
        op = cache.get(key)
        if op is None:
            tensor_names = (
                _EMBED_L0_BASE_TENSOR_NAMES
                + (("cos_sin_step",) if has_rope else ())
                + (("layer_idx",) if has_layer_idx else ())
            )
            n_base = len(_EMBED_L0_BASE_TENSOR_NAMES)

            def _local_embed_l0(*args):
                n_t = len(tensor_names)
                t_args = args[:n_t]
                s_args = args[n_t:]
                pos = n_base
                cs_arg = None
                if has_rope:
                    cs_arg = t_args[pos]
                    pos += 1
                lidx_arg = None
                if has_layer_idx:
                    lidx_arg = t_args[pos]
                    pos += 1
                (
                    embed_eps,
                    l0_eps,
                    l0_scale_input,
                    qkv_norm_eps,
                    query_scale,
                    k_scale,
                    v_scale,
                    rpa_sm_scale,
                    rpa_sw,
                    rpa_k_scale,
                    rpa_v_scale,
                    rpa_out_norm_eps,
                ) = s_args[:12]
                return jax_fn(
                    *t_args[:n_base],
                    cos_sin_step=cs_arg,
                    layer_idx=lidx_arg,
                    world_size=world_size,
                    embed_eps=float(embed_eps),
                    l0_eps=float(l0_eps),
                    l0_scale_input=bool(l0_scale_input),
                    qkv_norm_eps=float(qkv_norm_eps),
                    query_scale=float(query_scale),
                    k_scale=float(k_scale),
                    v_scale=float(v_scale),
                    rpa_sm_scale=float(rpa_sm_scale),
                    rpa_sliding_window=(int(rpa_sw) if int(rpa_sw) > 0 else None),
                    rpa_k_scale=float(rpa_k_scale),
                    rpa_v_scale=float(rpa_v_scale),
                    rpa_out_norm_eps=float(rpa_out_norm_eps),
                    rpa_mode_str=(str(rpa_mode_str) if rpa_mode_str else None),
                    kv_pack_dense2=bool(kv_pack_dense2),
                    kv_pack_bd4=bool(kv_pack_bd4),
                    skip_kv_write=True,
                )

            etag = f"_{'rope' if has_rope else 'nope'}"
            ltag = "_li" if has_layer_idx else ""
            d2tag = "_bd4" if kv_pack_bd4 else ("_d2" if kv_pack_dense2 else "")
            mtag = (
                f"_{re.sub(r'[^a-zA-Z0-9_]+', '_', rpa_mode_str).strip('_')}"
                if rpa_mode_str
                else ""
            )
            op_name = f"sglang_tpu_pallas::{op_prefix}_tp{world_size}{ltag}{d2tag}{mtag}{etag}"
            op = _export_superkernel_op(
                op_name,
                world_size,
                tensor_names,
                _EMBED_L0_STATIC_SPECS,
                3,
                _local_embed_l0,
            )
            cache[key] = op
    return op


def get_embed_gather_chip_sharded_op(world_size: int) -> Callable:
    """Return cached TorchTPU custom op for standalone chip-sharded embed gather + RMSNorm."""
    if world_size not in SUPPORTED_WORLD_SIZES:
        raise ValueError(
            f"embed_gather requires world_size in {SUPPORTED_WORLD_SIZES}, got {world_size}"
        )
    key = int(world_size)
    op = _EMBED_GATHER_CHIP_OPS.get(key)
    if op is not None:
        return op

    with _B1_MOE_LOCK:
        op = _EMBED_GATHER_CHIP_OPS.get(key)
        if op is None:
            op = _export_superkernel_op(
                f"sglang_tpu_pallas::muse_w132_embed_gather_tp{world_size}",
                world_size,
                ("input_ids", "embed_weight"),
                (("embed_eps", float),),
                1,
                lambda ids, ew, eps: embed_gather_chip_sharded_jax(
                    ids, ew, world_size=world_size, embed_eps=float(eps)
                ),
            )
            _EMBED_GATHER_CHIP_OPS[key] = op
    return op


def get_embed_l0_rpad_chip_sharded_op(
    world_size: int,
    *,
    has_rope: bool = True,
    has_layer_idx: bool = False,
    kv_pack_dense2: bool = False,
    kv_pack_bd4: bool = False,
    rpa_mode_str: str = "",
) -> Callable:
    """Return cached TorchTPU custom op for fused chip-sharded L0 megakernel."""
    return _get_embed_l0_rpad_op(
        world_size,
        cache=_EMBED_L0_RPAD_OPS,
        jax_fn=embed_l0_rpad_chip_sharded_jax,
        op_prefix="muse_w18_embed_l0_rpad",
        has_rope=has_rope,
        has_layer_idx=has_layer_idx,
        kv_pack_dense2=kv_pack_dense2,
        kv_pack_bd4=kv_pack_bd4,
        rpa_mode_str=rpa_mode_str,
    )


def get_embed_l0_rpad_replicated_b16_op(
    world_size: int,
    *,
    has_rope: bool = True,
    has_layer_idx: bool = False,
    kv_pack_dense2: bool = False,
    kv_pack_bd4: bool = False,
    rpa_mode_str: str = "",
) -> Callable:
    """Return cached TorchTPU custom op for fused replicated ``B=8/16`` L0 megakernel."""
    return _get_embed_l0_rpad_op(
        world_size,
        cache=_EMBED_L0_RPAD_B16_OPS,
        jax_fn=embed_l0_rpad_replicated_b16_jax,
        op_prefix="muse_w18_embed_l0_rpad_rep_b16",
        has_rope=has_rope,
        has_layer_idx=has_layer_idx,
        kv_pack_dense2=kv_pack_dense2,
        kv_pack_bd4=kv_pack_bd4,
        rpa_mode_str=rpa_mode_str,
    )


def prewarm_b1_moe_superkernel_ops(
    world_size: int,
    layer_configs: Iterable[tuple[int, bool, str, bool]],
    *,
    bridge_qkv_epi: bool = False,
    has_rope_variants: tuple[bool, ...] = (True,),
    has_free_params: bool = False,
    include_rep_b16: bool = False,
    include_final_norm: bool = False,
    include_fuse_l0: bool = False,
    step_c_configs: Iterable[tuple] = (),
    step_c_k2_configs: Iterable[tuple] = (),
    step_c_kn_configs: Iterable[tuple] = (),
    step_c_unified_configs: Iterable[tuple[int, int, int]] = (),
    pre_exp_fp4_act_scale: float | None = None,
    include_l0_first_kn: bool = False,
) -> None:
    """Eagerly register Step (a), Step (b), L61, B=16, Step (c), K=2, and K=N custom ops outside ``torch.compile``."""
    if world_size not in SUPPORTED_WORLD_SIZES:
        return
    eff_fp4 = 0.0 if pre_exp_fp4_act_scale is None else float(pre_exp_fp4_act_scale)
    if eff_fp4 < 0.0 or eff_fp4 > 6.0:
        raise ValueError(f"pre_exp_fp4_act_scale must be in [0, 6.0], got {eff_fp4}")
    cfgs = list(layer_configs)
    step_c_list = list(step_c_configs)
    step_c_k2_list = list(step_c_k2_configs)
    step_c_kn_list = list(step_c_kn_configs)
    step_c_uni_list = list(step_c_unified_configs)
    seen_b2: set[tuple] = set()
    seen_b1: set[tuple] = set()
    seen_b16: set[tuple] = set()
    seen_stepc: set[tuple] = set()
    seen_stepc_k2: set[tuple] = set()
    seen_stepc_kn: set[tuple] = set()
    for num_replicas, has_spec_slot, cost_mode, bf16_router in cfgs:
        b1_key = (
            int(num_replicas),
            bool(has_spec_slot),
            str(cost_mode),
            bool(bf16_router),
            bool(has_free_params),
        )
        if b1_key not in seen_b1:
            seen_b1.add(b1_key)
            ret_sh_opts = (True, False) if world_size == 16 else (True,)
            for ret_sh in ret_sh_opts:
                get_b1_moe_chip_sharded_op(
                    world_size,
                    bf16_router=bf16_router,
                    num_replicas=num_replicas,
                    has_spec_slot=has_spec_slot,
                    replica_cost_mode=cost_mode,
                    return_sharded=ret_sh,
                    has_free_params=has_free_params,
                )
            if include_final_norm:
                get_b1_moe_fnorm_chip_sharded_op(
                    world_size,
                    bf16_router=bf16_router,
                    num_replicas=num_replicas,
                    has_spec_slot=has_spec_slot,
                    replica_cost_mode=cost_mode,
                    has_free_params=has_free_params,
                )
                if include_rep_b16:
                    get_b1_moe_fnorm_replicated_b16_op(
                        world_size,
                        bf16_router=bf16_router,
                        num_replicas=num_replicas,
                        has_spec_slot=has_spec_slot,
                        replica_cost_mode=cost_mode,
                        has_free_params=has_free_params,
                    )
        epi_modes = (False, True) if bridge_qkv_epi else (False,)
        for use_epi in epi_modes:
            rope_opts = has_rope_variants if use_epi else (False,)
            for r_flag in rope_opts:
                b2_key = (*b1_key, bool(use_epi), bool(use_epi and r_flag))
                if b2_key not in seen_b2:
                    seen_b2.add(b2_key)
                    get_b1_moe_b2_chip_sharded_op(
                        world_size,
                        bf16_router=bf16_router,
                        num_replicas=num_replicas,
                        has_spec_slot=has_spec_slot,
                        replica_cost_mode=cost_mode,
                        fuse_qkv_epi=use_epi,
                        has_rope=r_flag,
                        has_free_params=has_free_params,
                    )
        if include_rep_b16 and bridge_qkv_epi:
            for r_flag in has_rope_variants:
                b16_key = (*b1_key, bool(r_flag))
                if b16_key not in seen_b16:
                    seen_b16.add(b16_key)
                    get_b1_moe_b2_replicated_b16_op(
                        world_size,
                        bf16_router=bf16_router,
                        num_replicas=num_replicas,
                        has_spec_slot=has_spec_slot,
                        replica_cost_mode=cost_mode,
                        has_rope=r_flag,
                        has_free_params=has_free_params,
                    )
        if step_c_list and bridge_qkv_epi:
            for sc_item in step_c_list:
                has_q = False
                if len(sc_item) >= 5:
                    has_lidx, dense2, rpa_m, bd4, has_q = sc_item[:5]
                elif len(sc_item) == 4:
                    has_lidx, dense2, rpa_m, bd4 = sc_item
                else:
                    has_lidx, dense2, rpa_m = sc_item
                    bd4 = False
                eff_d2 = bool(dense2) and not bool(bd4)
                eff_bd4 = bool(bd4)
                eff_hq = bool(has_q)
                for r_flag in has_rope_variants:
                    sc_key = (
                        *b1_key,
                        bool(r_flag),
                        bool(has_lidx),
                        eff_hq,
                        eff_d2,
                        eff_bd4,
                        str(rpa_m),
                    )
                    if sc_key in seen_stepc:
                        continue
                    seen_stepc.add(sc_key)
                    get_b1_moe_b2_rpad_chip_sharded_op(
                        world_size,
                        bf16_router=bf16_router,
                        num_replicas=num_replicas,
                        has_spec_slot=has_spec_slot,
                        replica_cost_mode=cost_mode,
                        has_rope=r_flag,
                        has_free_params=has_free_params,
                        has_layer_idx=has_lidx,
                        has_k_summary=eff_hq,
                        kv_pack_dense2=eff_d2,
                        kv_pack_bd4=eff_bd4,
                        rpa_mode_str=rpa_m,
                    )
                    if include_rep_b16:
                        get_b1_moe_b2_rpad_replicated_b16_op(
                            world_size,
                            bf16_router=bf16_router,
                            num_replicas=num_replicas,
                            has_spec_slot=has_spec_slot,
                            replica_cost_mode=cost_mode,
                            has_rope=r_flag,
                            has_free_params=has_free_params,
                            has_layer_idx=has_lidx,
                            has_k_summary=eff_hq,
                            kv_pack_dense2=eff_d2,
                            kv_pack_bd4=eff_bd4,
                            rpa_mode_str=rpa_m,
                        )
                    get_step_c_kv_write_op(kv_pack_dense2=eff_d2, kv_pack_bd4=eff_bd4)
                    if eff_hq:
                        for _qps in _STEP_C_QUEST_K_SUMMARY_PREWARM_PAGE_SIZES:
                            for _nq in range(
                                1, _STEP_C_QUEST_K_SUMMARY_PREWARM_MAX_LAYERS + 1
                            ):
                                get_step_c_quest_k_summary_op(
                                    _nq, _qps, kv_pack_bd4=eff_bd4, root=bool(has_lidx)
                                )
                    if has_lidx:
                        get_step_c_kv_write_multi_6d_op(
                            kv_pack_dense2=eff_d2, kv_pack_bd4=eff_bd4
                        )
                        get_step_c_kv_write_multi_6d_list_op(
                            kv_pack_dense2=eff_d2, kv_pack_bd4=eff_bd4
                        )
                        for u_swa, u_ful, u_ext in step_c_uni_list:
                            get_step_c_kv_write_unified_6d_stack_op(
                                u_swa,
                                u_ful,
                                u_ext,
                                kv_pack_dense2=eff_d2,
                                kv_pack_bd4=eff_bd4,
                            )
                            if eff_hq and (eff_d2 or eff_bd4):
                                get_step_c_kv_write_unified_6d_stack_op(
                                    u_swa,
                                    u_ful,
                                    u_ext,
                                    kv_pack_dense2=eff_d2,
                                    kv_pack_bd4=eff_bd4,
                                    has_k_summary=True,
                                )
                    else:
                        for _k5 in (*range(2, 18), 29):
                            get_step_c_kv_write_multi_5d_op(
                                _k5, kv_pack_dense2=eff_d2, kv_pack_bd4=eff_bd4
                            )
                        if _step_c_kv_list_enabled():
                            for _k5 in range(
                                _STEP_C_KV_MULTI_5D_MAX_LAYERS + 1,
                                _STEP_C_KV_MULTI_5D_LIST_MAX_LAYERS + 1,
                            ):
                                get_step_c_kv_write_multi_5d_list_op(
                                    _k5, kv_pack_dense2=eff_d2, kv_pack_bd4=eff_bd4
                                )
            if step_c_k2_list:
                for sc_item in step_c_list:
                    has_q = False
                    if len(sc_item) >= 5:
                        has_lidx, dense2, rpa_m, bd4, has_q = sc_item[:5]
                    elif len(sc_item) == 4:
                        has_lidx, dense2, rpa_m, bd4 = sc_item
                    else:
                        has_lidx, dense2, rpa_m = sc_item
                        bd4 = False
                    eff_d2 = bool(dense2) and not bool(bd4)
                    eff_bd4 = bool(bd4)
                    eff_hq = bool(has_q)
                    for (
                        ra_flag,
                        rb_flag,
                        has_pg_b,
                        has_dist_b,
                        sw_a,
                        sw_b,
                        sc_cfg,
                    ) in step_c_k2_list:
                        qa_flag = bool(eff_hq and (sw_a is None or sw_a <= 0))
                        qb_flag = bool(eff_hq and (sw_b is None or sw_b <= 0))
                        k2_key = (
                            *b1_key,
                            bool(ra_flag),
                            bool(rb_flag),
                            bool(has_pg_b),
                            bool(has_dist_b),
                            bool(has_lidx),
                            qa_flag,
                            qb_flag,
                            eff_d2,
                            eff_bd4,
                            str(rpa_m),
                            sw_a,
                            sw_b,
                            sc_cfg,
                        )
                        if k2_key in seen_stepc_k2:
                            continue
                        seen_stepc_k2.add(k2_key)
                        get_b1_moe_b2_rpad_k2_chip_sharded_op(
                            world_size,
                            bf16_router=bf16_router,
                            num_replicas=num_replicas,
                            has_spec_slot=has_spec_slot,
                            replica_cost_mode=cost_mode,
                            has_rope_a=ra_flag,
                            has_rope_b=rb_flag,
                            has_page_indices_b=has_pg_b,
                            has_distribution_b=has_dist_b,
                            has_free_params=has_free_params,
                            has_layer_idx=has_lidx,
                            has_k_summary_a=qa_flag,
                            has_k_summary_b=qb_flag,
                            kv_pack_dense2=eff_d2,
                            kv_pack_bd4=eff_bd4,
                            rpa_mode_str_a=rpa_m,
                            rpa_mode_str_b=rpa_m,
                            rpa_sliding_window_a=sw_a,
                            rpa_sliding_window_b=sw_b,
                            scalar_cfg=sc_cfg,
                            **({"pre_exp_fp4_act_scale": eff_fp4} if eff_fp4 > 0.0 else {}),
                        )
                        if include_rep_b16:
                            get_b1_moe_b2_rpad_k2_replicated_b16_op(
                                world_size,
                                bf16_router=bf16_router,
                                num_replicas=num_replicas,
                                has_spec_slot=has_spec_slot,
                                replica_cost_mode=cost_mode,
                                has_rope_a=ra_flag,
                                has_rope_b=rb_flag,
                                has_page_indices_b=has_pg_b,
                                has_distribution_b=has_dist_b,
                                has_free_params=has_free_params,
                                has_layer_idx=has_lidx,
                                has_k_summary_a=qa_flag,
                                has_k_summary_b=qb_flag,
                                kv_pack_dense2=eff_d2,
                                kv_pack_bd4=eff_bd4,
                                rpa_mode_str_a=rpa_m,
                                rpa_mode_str_b=rpa_m,
                                rpa_sliding_window_a=sw_a,
                                rpa_sliding_window_b=sw_b,
                                scalar_cfg=sc_cfg,
                            )
        if step_c_kn_list and bridge_qkv_epi:
            fp_kn_variants = (False, True) if has_free_params else (False,)
            for kn_item in step_c_kn_list:
                (
                    rm_swa,
                    rm_ful,
                    ra_kn,
                    rf_kn,
                    sw_swa,
                    has_q_kn,
                    d2_kn,
                    bd4_kn,
                    lb_kn,
                    sc_kn,
                ) = kn_item[:10]
                if len(kn_item) >= 13:
                    fn_last_kn = bool(kn_item[10])
                    feps_kn = float(kn_item[11]) if fn_last_kn else 1e-5
                    fsc_kn = bool(kn_item[12]) if fn_last_kn else False
                else:
                    fn_last_kn, feps_kn, fsc_kn = False, 1e-5, False
                lmh_cfg_kn = kn_item[13] if (fn_last_kn and len(kn_item) >= 14) else None
                for fp_kn in fp_kn_variants:
                    kn_key = (
                        *b1_key,
                        str(rm_swa),
                        str(rm_ful),
                        ra_kn,
                        rf_kn,
                        sw_swa,
                        bool(fp_kn),
                        bool(has_q_kn),
                        bool(d2_kn),
                        bool(bd4_kn),
                        lb_kn,
                        sc_kn,
                        fn_last_kn,
                        feps_kn,
                        fsc_kn,
                        lmh_cfg_kn,
                    )
                    if kn_key in seen_stepc_kn:
                        continue
                    seen_stepc_kn.add(kn_key)
                    for l0f_flag in ((False, True) if include_l0_first_kn else (False,)):
                        get_b1_moe_b2_rpad_kn_chip_sharded_op(
                            world_size,
                            bf16_router=bf16_router,
                            num_replicas=num_replicas,
                            has_spec_slot=has_spec_slot,
                            replica_cost_mode=cost_mode,
                            swa_has_rope=ra_kn,
                            ful_has_rope=rf_kn,
                            has_free_params=fp_kn,
                            has_k_summary=bool(has_q_kn),
                            kv_pack_dense2=bool(d2_kn),
                            kv_pack_bd4=bool(bd4_kn),
                            allow_large_b=lb_kn,
                            rpa_mode_str_swa=str(rm_swa),
                            rpa_mode_str_ful=str(rm_ful),
                            rpa_sliding_window_swa=sw_swa,
                            scalar_cfg=sc_kn,
                            **({"pre_exp_fp4_act_scale": eff_fp4} if eff_fp4 > 0.0 else {}),
                            **(
                                {
                                    "final_norm_only_last": True,
                                    "final_eps": feps_kn,
                                    "final_scale_input": fsc_kn,
                                }
                                if fn_last_kn
                                else {}
                            ),
                            **(
                                {"lm_head_argmax_cfg": lmh_cfg_kn}
                                if lmh_cfg_kn is not None
                                else {}
                            ),
                            **({"l0_attn_first": True} if l0f_flag else {}),
                        )
    if (include_fuse_l0 or include_l0_first_kn) and step_c_list and bridge_qkv_epi:
        if include_l0_first_kn:
            get_embed_gather_chip_sharded_op(world_size)
        seen_l0: set[tuple] = set()
        for sc_item in step_c_list:
            if len(sc_item) >= 4:
                has_lidx, dense2, rpa_m, bd4 = sc_item[:4]
            else:
                has_lidx, dense2, rpa_m = sc_item
                bd4 = False
            eff_d2 = bool(dense2) and not bool(bd4)
            eff_bd4 = bool(bd4)
            for r_flag in has_rope_variants:
                l0_key = (bool(r_flag), bool(has_lidx), eff_d2, eff_bd4, str(rpa_m))
                if l0_key in seen_l0:
                    continue
                seen_l0.add(l0_key)
                get_embed_l0_rpad_chip_sharded_op(
                    world_size,
                    has_rope=r_flag,
                    has_layer_idx=has_lidx,
                    kv_pack_dense2=eff_d2,
                    kv_pack_bd4=eff_bd4,
                    rpa_mode_str=rpa_m,
                )
                if include_rep_b16:
                    get_embed_l0_rpad_replicated_b16_op(
                        world_size,
                        has_rope=r_flag,
                        has_layer_idx=has_lidx,
                        kv_pack_dense2=eff_d2,
                        kv_pack_bd4=eff_bd4,
                        rpa_mode_str=rpa_m,
                    )
