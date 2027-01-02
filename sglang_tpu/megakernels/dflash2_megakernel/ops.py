# SPDX-License-Identifier: Apache-2.0
"""DFlash2 Pallas megakernel: weight preparation, Torch custom ops, and serving entry points.

``DFlash2Megakernel.from_models`` extracts and packs the loaded ``DFlash2DraftModel`` and
target ``MuseSparkForConditionalGeneration`` ``lm_head`` once at draft initialization,
allocates the unified per-request FP8 KV ring and prefetch tables, and registers the
``sglang_tpu_pallas::dflash2_step`` and ``sglang_tpu_pallas::dflash2_extend_kv_write``
custom ops.

During decode, ``TpuBlockSpecWorker.step`` gathers the prefetched draft tokens via
``build_verify_tokens``, runs the target verify forward with its ``lm_head`` bypassed
(returning ``last_hidden_states`` and captured ``hidden_states``), and executes ONE
``DFlash2Megakernel.step`` call that fuses target ``lm_head`` -> lossless verification
-> context KV commit -> 5-layer DFlash2 draft -> ``CandidateSelector`` lattice walk.
"""

from __future__ import annotations

import itertools
import logging
from typing import Any

import torch
from torch import nn

from sglang_tpu.compilation.compiled_op import compiled_op, warmup_compiled_op
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.experimental.speculative.dflash.draft_kv_ring import DraftKvRingFloors
from sglang_tpu.experimental.speculative.spec_types import AcceptResult
from sglang_tpu.experimental.speculative.spec_utils import (
    pad_rows,
    padded_h2d,
    prompt_positions,
)
from sglang_tpu.megakernels.dflash2_megakernel.config import (
    SIMULATE_FIXED,
    SIMULATE_OFF,
    SIMULATE_REAL_DRAFT,
    TPU_LANES,
    TPU_SUBLANES,
    DFlash2MKConfig,
    weight_keys_for_config,
)
from sglang_tpu.megakernels.dflash2_megakernel.packing import pack_dflash2_weights

logger = logging.getLogger(__name__)

_OP_NS = "sglang_tpu_pallas"
_INSTANCE: list[DFlash2Megakernel] = []
_REGISTERED: list[bool] = []


def is_dflash2_megakernel_enabled() -> bool:
    """Return True when ``SGLANG_TPU_DFLASH2_MEGAKERNEL`` is enabled."""
    return bool(tpu_envs.SGLANG_TPU_DFLASH2_MEGAKERNEL.get())


def resolve_simulate_mode() -> int:
    """Map SGLang's ``SGLANG_SIMULATE_ACC_*`` flags to ``SIMULATE_*`` constants."""
    from sglang.srt.speculative.spec_utils import (
        SIMULATE_ACC_LEN,
        SIMULATE_ACC_TOKEN_MODE,
    )

    if SIMULATE_ACC_LEN <= 0:
        return SIMULATE_OFF
    if SIMULATE_ACC_TOKEN_MODE == "real-draft-token":
        return SIMULATE_REAL_DRAFT
    if SIMULATE_ACC_TOKEN_MODE == "fixed":
        return SIMULATE_FIXED
    raise NotImplementedError(
        "SGLANG_TPU_DFLASH2_MEGAKERNEL supports SGLANG_SIMULATE_ACC_TOKEN_MODE=fixed "
        f"or real-draft-token, got {SIMULATE_ACC_TOKEN_MODE!r}."
    )


def _extend_weight_keys(use_fp4: bool) -> tuple[str, ...]:
    if use_fp4:
        return (
            "norms",
            "qk_norms",
            "rope",
            "wfc",
            "s_wfc",
            "wkv_ctx_q",
            "s_wkv_ctx_q",
            "wkv_ctx_tail",
            "s_wkv_ctx_tail",
        )
    return (
        "norms",
        "qk_norms",
        "rope",
        "wfc",
        "wkv_ctx_q",
        "wkv_ctx_tail",
        "sc_fp8",
    )


def _export_dflash2_program(
    body,
    *,
    tp: int,
    n_args: int,
    state0: int,
    n_out: int,
    tag: str,
):
    """Export a per-device ``shard_map`` body as a CPU-exportable TorchTPU JAX callable.

    Arguments ``[state0, n_args)`` are donated and aliased to the trailing outputs
    ``[n_out - (n_args - state0), n_out)``.
    """
    import jax
    from jax.sharding import NamedSharding
    from jax.sharding import PartitionSpec as P
    from torch_tpu._internal.pallas import pallas as pallas_impl

    from sglang_tpu.oneshot_collectives import _get_mesh
    from sglang_tpu.pallas_jax_op import _CpuExportJaxCallable

    mesh = _get_mesh(tp)
    n_state = n_args - state0
    sharded = jax.shard_map(
        body,
        mesh=mesh,
        in_specs=(P("model"),) * n_args,
        out_specs=(P("model"),) * n_out,
        check_vma=False,
    )

    def fn(*xs):
        return tuple(sharded(*xs))

    donate = tuple(range(state0, n_args))
    out_shardings = tuple(NamedSharding(mesh, P("model")) for _ in range(n_out))
    jit_fn = jax.jit(
        fn, donate_argnums=donate, keep_unused=True, out_shardings=out_shardings
    )
    trace_key = pallas_impl._get_kernel_invocation_key(tag, [], {"donate": donate})
    callable_ = _CpuExportJaxCallable(
        name=f"jax_{tag}",
        jit_fn=jit_fn,
        trace_key=trace_key,
        mesh=mesh,
        input_partition_specs=(P("model"),) * n_args,
        static_argnums=(),
        donate_argnums=donate,
        input_output_aliases={state0 + i: n_out - n_state + i for i in range(n_state)},
    )
    callable_.sglang_output_shardings = out_shardings
    return callable_


def _register_ops() -> None:
    """Register ``dflash2_step`` and ``dflash2_extend_kv_write`` custom ops once."""
    if _REGISTERED:
        return

    @torch.library.custom_op(
        f"{_OP_NS}::dflash2_step", mutates_args=("state",), device_types=["tpu"]
    )
    def dflash2_step_op(
        rank_meta: torch.Tensor,
        req_meta: torch.Tensor,
        target_hid: torch.Tensor,
        aux: torch.Tensor,
        weights: list[torch.Tensor],
        state: list[torch.Tensor],
        bs: int,
        q: int,
        sampled: bool,
        block_verification: bool,
        simulate_mode: int,
        seed_only: bool,
        external_verify: bool = False,
    ) -> torch.Tensor:
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        mk = _INSTANCE[0]
        cfg = mk.config_for(
            bs=bs,
            q=q,
            sampled=sampled,
            block_verification=block_verification,
            simulate_mode=simulate_mode,
            seed_only=seed_only,
            external_verify=external_verify,
        )
        callable_ = mk.step_callable_for(cfg)
        with tpu_info_for_cpu_export():
            outs = callable_(rank_meta, req_meta, target_hid, aux, *weights, *state)
        return outs[0]

    @dflash2_step_op.register_fake
    def _(
        rank_meta,
        req_meta,
        target_hid,
        aux,
        weights,
        state,
        bs,
        q,
        sampled,
        block_verification,
        simulate_mode,
        seed_only,
        external_verify=False,
    ) -> torch.Tensor:
        del (
            rank_meta,
            target_hid,
            aux,
            weights,
            state,
            bs,
            q,
            sampled,
            block_verification,
            simulate_mode,
            seed_only,
            external_verify,
        )
        return req_meta.new_empty((req_meta.shape[0], 16), dtype=torch.int32)

    @torch.library.custom_op(
        f"{_OP_NS}::dflash2_filtered_verify", mutates_args=(), device_types=["tpu"]
    )
    def dflash2_filtered_verify_op(
        rank_meta: torch.Tensor,
        req_slots: torch.Tensor,
        temperatures: torch.Tensor,
        top_ks: torch.Tensor,
        top_ps: torch.Tensor,
        min_ps: torch.Tensor,
        live_mask_i32: torch.Tensor,
        sim_accept_len: torch.Tensor,
        target_hid: torch.Tensor,
        lm_weights: list[torch.Tensor],
        pref_state: list[torch.Tensor],
        bs: int,
        q: int,
        block_verification: bool,
        simulate_mode: int,
    ) -> torch.Tensor:
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        mk = _INSTANCE[0]
        cfg = mk.config_for(
            bs=bs,
            q=q,
            sampled=True,
            block_verification=block_verification,
            simulate_mode=simulate_mode,
            seed_only=False,
            external_verify=True,
        )
        callable_ = mk.verify_callable_for(cfg)
        with tpu_info_for_cpu_export():
            outs = callable_(
                rank_meta,
                req_slots,
                temperatures,
                top_ks,
                top_ps,
                min_ps,
                live_mask_i32,
                sim_accept_len,
                target_hid,
                *lm_weights,
                *pref_state,
            )
        return outs[0]

    @dflash2_filtered_verify_op.register_fake
    def _(
        rank_meta,
        req_slots,
        temperatures,
        top_ks,
        top_ps,
        min_ps,
        live_mask_i32,
        sim_accept_len,
        target_hid,
        lm_weights,
        pref_state,
        bs,
        q,
        block_verification,
        simulate_mode,
    ) -> torch.Tensor:
        del (
            rank_meta,
            temperatures,
            top_ks,
            top_ps,
            min_ps,
            live_mask_i32,
            sim_accept_len,
            target_hid,
            lm_weights,
            pref_state,
            bs,
            q,
            block_verification,
            simulate_mode,
        )
        return req_slots.new_empty((req_slots.shape[0], 2), dtype=torch.int32)

    @torch.library.custom_op(
        f"{_OP_NS}::dflash2_extend_kv_write", mutates_args=("kv",), device_types=["tpu"]
    )
    def dflash2_extend_kv_write_op(
        aux_hidden: torch.Tensor,
        positions: torch.Tensor,
        req_slots: torch.Tensor,
        ring_slots: torch.Tensor,
        ext_weights: list[torch.Tensor],
        kv: list[torch.Tensor],
    ) -> torch.Tensor:
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        mk = _INSTANCE[0]
        callable_ = mk.extend_callable_for(aux_hidden.shape[0])
        with tpu_info_for_cpu_export():
            outs = callable_(
                aux_hidden, positions, req_slots, ring_slots, *ext_weights, *kv
            )
        return outs[0]

    @dflash2_extend_kv_write_op.register_fake
    def _(
        aux_hidden, positions, req_slots, ring_slots, ext_weights, kv
    ) -> torch.Tensor:
        del positions, req_slots, ring_slots, ext_weights, kv
        return aux_hidden.new_empty((1,), dtype=torch.float32)

    @torch.library.custom_op(
        f"{_OP_NS}::dflash2_pd_ingest_kv", mutates_args=("kv",), device_types=["tpu"]
    )
    def dflash2_pd_ingest_kv_op(
        req_slots: torch.Tensor,
        src_slots_by_ring: torch.Tensor,
        draft_kv_bufs: list[torch.Tensor],
        kv: list[torch.Tensor],
        is_sal: bool,
        page_size: int,
    ) -> torch.Tensor:
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        mk = _INSTANCE[0]
        callable_ = mk.ingest_callable_for(
            int(req_slots.shape[0]), is_sal=is_sal, page_size=page_size
        )
        with tpu_info_for_cpu_export():
            outs = callable_(req_slots, src_slots_by_ring, *draft_kv_bufs, *kv)
        return outs[0]

    @dflash2_pd_ingest_kv_op.register_fake
    def _(
        req_slots, src_slots_by_ring, draft_kv_bufs, kv, is_sal, page_size
    ) -> torch.Tensor:
        del src_slots_by_ring, draft_kv_bufs, kv, is_sal, page_size
        return req_slots.new_empty((1,), dtype=torch.float32)

    _REGISTERED.append(True)


@compiled_op()
def _gather_verify_tokens_op(
    prefetched_ids: torch.Tensor,
    bonus_tokens: torch.Tensor,
    req_pool_indices: torch.Tensor,
    gamma: int,
) -> torch.Tensor:
    """Gather ``[pbs, gamma]`` prefetched drafts and prepend ``bonus_tokens`` -> ``[pbs * (gamma + 1)]``."""
    slots = req_pool_indices.to(torch.int32)
    drafts = prefetched_ids.index_select(0, slots)[:, 7, :gamma].to(torch.int64)
    return torch.cat([bonus_tokens.to(torch.int64).view(-1, 1), drafts], dim=1).reshape(
        -1
    )


def _pack_step_meta_op(
    base_rank_meta: torch.Tensor,
    rng_step: torch.Tensor,
    req_pool_indices: torch.Tensor,
    seq_lens: torch.Tensor,
    row_floors: torch.Tensor,
    live_mask: torch.Tensor,
    top_ks: torch.Tensor,
    temperatures: torch.Tensor,
    seed_bonus: torch.Tensor,
    sim_accept_len: torch.Tensor,
    req_meta_rows: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Assemble SMEM ``rank_meta [8]`` and ``req_meta [req_meta_rows, 8]`` int32 on device."""
    idx = torch.arange(8, dtype=torch.int32, device=base_rank_meta.device)
    rank_meta = torch.where(
        idx == 5, rng_step.to(torch.int32).reshape(1).expand(8), base_rank_meta
    )
    bs = req_pool_indices.shape[0]
    temp_bits = temperatures.to(torch.float32).reshape(bs).view(torch.int32)
    sim_col = sim_accept_len.to(torch.int32).reshape(1).expand(bs)
    cols = torch.stack(
        [
            req_pool_indices.to(torch.int32).reshape(bs),
            seq_lens.to(torch.int32).reshape(bs),
            row_floors.to(torch.int32).reshape(bs),
            live_mask.to(torch.int32).reshape(bs),
            top_ks.to(torch.int32).reshape(bs),
            temp_bits,
            seed_bonus.to(torch.int32).reshape(bs),
            sim_col,
        ],
        dim=1,
    )
    if req_meta_rows > bs:
        pad = cols.new_zeros((req_meta_rows - bs, 8))
        cols = torch.cat([cols, pad], dim=0)
    return rank_meta, cols


def _pad_token_tensors_op(
    target_hid: torch.Tensor,
    aux: torch.Tensor,
    kernel_rows: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-pad ``target_hid`` and ``aux`` along dim 0 to ``kernel_rows`` when required."""
    t_cur = target_hid.shape[0]
    if t_cur == kernel_rows:
        return target_hid.to(torch.bfloat16), aux.to(torch.bfloat16)
    if t_cur > kernel_rows:
        raise ValueError(
            f"DFlash2 megakernel received {t_cur} token rows, exceeding "
            f"kernel_rows={kernel_rows}."
        )
    pad = kernel_rows - t_cur
    thid_bf = target_hid.to(torch.bfloat16)
    aux_bf = aux.to(torch.bfloat16)
    return (
        torch.cat([thid_bf, thid_bf.new_zeros((pad, thid_bf.shape[1]))], dim=0),
        torch.cat([aux_bf, aux_bf.new_zeros((pad, aux_bf.shape[1]))], dim=0),
    )


def _pack_filtered_verify_inputs_op(
    base_rank_meta: torch.Tensor,
    rng_step: torch.Tensor,
    req_pool_indices: torch.Tensor,
    temperatures: torch.Tensor,
    top_ks: torch.Tensor,
    top_ps: torch.Tensor,
    min_ps: torch.Tensor,
    live_mask: torch.Tensor,
    target_hidden: torch.Tensor,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Pack inputs for ``dflash2_filtered_verify`` on device."""
    idx = torch.arange(8, dtype=torch.int32, device=base_rank_meta.device)
    rank_meta = torch.where(
        idx == 5, rng_step.to(torch.int32).reshape(1).expand(8), base_rank_meta
    )
    bs = req_pool_indices.shape[0]
    return (
        rank_meta,
        req_pool_indices.to(torch.int32).reshape(bs),
        temperatures.to(torch.float32).reshape(bs),
        top_ks.to(torch.int32).reshape(bs),
        top_ps.to(torch.float32).reshape(bs),
        min_ps.to(torch.float32).reshape(bs),
        live_mask.to(torch.int32).reshape(bs),
        target_hidden.to(torch.bfloat16),
    )


def _pack_external_step_inputs_op(
    req_pool_indices: torch.Tensor,
    seq_lens: torch.Tensor,
    row_floors: torch.Tensor,
    live_mask: torch.Tensor,
    top_ks: torch.Tensor,
    temperatures: torch.Tensor,
    verified: torch.Tensor,
    aux: torch.Tensor,
    req_meta_rows: int,
    kernel_rows: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Assemble ``req_meta`` with external ``(bonus, accept_len)`` and pad ``aux``."""
    bs = req_pool_indices.shape[0]
    temp_bits = temperatures.to(torch.float32).reshape(bs).view(torch.int32)
    cols = torch.stack(
        [
            req_pool_indices.to(torch.int32).reshape(bs),
            seq_lens.to(torch.int32).reshape(bs),
            row_floors.to(torch.int32).reshape(bs),
            live_mask.to(torch.int32).reshape(bs),
            top_ks.to(torch.int32).reshape(bs),
            temp_bits,
            verified[:, 0].to(torch.int32).reshape(bs),
            verified[:, 1].to(torch.int32).reshape(bs),
        ],
        dim=1,
    )
    if req_meta_rows > bs:
        cols = torch.cat([cols, cols.new_zeros((req_meta_rows - bs, 8))], dim=0)
    aux_bf = aux.to(torch.bfloat16)
    t_cur = aux_bf.shape[0]
    if t_cur > kernel_rows:
        raise ValueError(
            f"DFlash2 megakernel received {t_cur} aux rows, exceeding "
            f"kernel_rows={kernel_rows}."
        )
    if t_cur < kernel_rows:
        aux_bf = torch.cat(
            [aux_bf, aux_bf.new_zeros((kernel_rows - t_cur, aux_bf.shape[1]))],
            dim=0,
        )
    return cols, aux_bf


def _unpack_step_result_tensors(
    out_step: torch.Tensor,
    seq_lens: torch.Tensor,
    rng_step: torch.Tensor,
    bs: int,
    q: int,
    advance_rng: bool,
) -> tuple[torch.Tensor, ...]:
    """Unpack ``out_step [req_meta_rows, 16]`` into non-aliasing output tensors.

    Omits pass-through inputs (``live_mask`` and un-incremented ``rng_step``) from
    the compiled return tuple so AOTAutograd sees ``num_outputs_aliased == 0`` and
    remains eligible for ``SGLANG_TPU_AOT_LEAN_RUNTIME_WRAPPER`` (single
    ``_foreach_copy_`` epilogue).
    """
    rows = out_step[:bs]
    num_correct_drafts = rows[:, 0].to(torch.int64)
    bonus_tokens = rows[:, 1].to(torch.int64)
    accept_lens = rows[:, 2].to(torch.int32)
    accept_tokens = rows[:, 8 : 8 + q].to(torch.int64)
    next_seq_lens = seq_lens.to(torch.int64) + accept_lens.to(torch.int64)
    window_tokens = accept_tokens.clamp_min(0).reshape(-1)
    window_seq_lens = seq_lens.to(torch.int64) + q
    last_steps = accept_lens.to(torch.int64) - 1
    # Tiny fence tensor strictly data-dependent on the completed step output.
    kv_fence_tail = rows[0:1, 2].to(torch.float32)
    base = (
        num_correct_drafts,
        bonus_tokens,
        accept_tokens,
        accept_lens,
        next_seq_lens,
        window_tokens,
        window_seq_lens,
        last_steps,
        kv_fence_tail,
    )
    return (*base, rng_step + 1) if advance_rng else base


@compiled_op()
def _unpack_step_result_op(
    out_step: torch.Tensor,
    seq_lens: torch.Tensor,
    live_mask: torch.Tensor,
    rng_step: torch.Tensor,
    bs: int,
    q: int,
    advance_rng: bool,
) -> tuple[AcceptResult, torch.Tensor, torch.Tensor]:
    """Convert SMEM ``out_step [req_meta_rows, 16]`` int32 into exact ``AcceptResult``."""
    unpacked = _unpack_step_result_tensors(
        out_step, seq_lens, rng_step, bs, q, advance_rng
    )
    (
        num_correct_drafts,
        bonus_tokens,
        accept_tokens,
        accept_lens,
        next_seq_lens,
        window_tokens,
        window_seq_lens,
        last_steps,
        kv_fence_tail,
    ) = unpacked[:9]
    accept = AcceptResult(
        num_correct_drafts=num_correct_drafts,
        bonus_tokens=bonus_tokens,
        accept_tokens=accept_tokens,
        accept_lens=accept_lens,
        next_seq_lens=next_seq_lens,
        window_tokens=window_tokens,
        window_seq_lens=window_seq_lens,
        live_mask=live_mask,
        last_steps=last_steps,
    )
    next_rng = unpacked[9] if advance_rng else rng_step
    return accept, next_rng, kv_fence_tail


@compiled_op()
def _unpack_seed_result_op(
    out_step: torch.Tensor,
    rng_step: torch.Tensor,
    advance_rng: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(kv_fence_tail, next_rng_step)`` from a ``seed_only`` megakernel call."""
    next_rng = rng_step + 1 if advance_rng else rng_step
    return out_step[0:1, 1].to(torch.float32), next_rng


@compiled_op()
def _fused_dflash2_step_op(
    base_rank_meta: torch.Tensor,
    rng_step: torch.Tensor,
    req_pool_indices: torch.Tensor,
    seq_lens: torch.Tensor,
    row_floors: torch.Tensor,
    live_mask: torch.Tensor,
    top_ks: torch.Tensor,
    temperatures: torch.Tensor,
    seed_bonus: torch.Tensor,
    sim_accept_len: torch.Tensor,
    target_hid: torch.Tensor,
    aux: torch.Tensor,
    weights: list[torch.Tensor],
    state: list[torch.Tensor],
    req_meta_rows: int,
    kernel_rows: int,
    bs: int,
    q: int,
    sampled: bool,
    block_verification: bool,
    simulate_mode: int,
) -> tuple[torch.Tensor, ...]:
    """Fused pack -> pad -> ``dflash2_step`` -> unpack inside one compiled graph.

    Running ``dflash2_step`` (``mutates_args=("state",)``) inside ``@compiled_op()``
    lets AOTAutograd functionalize the 4 state mutations (``kv_k``, ``kv_v``,
    ``prefetched_ids``, ``prefetched_q_logits``) and lets XLA donate/alias them
    directly from input to output (eliminating the 8 eager full-buffer HBM copies).
    """
    rank_meta, req_meta = _pack_step_meta_op(
        base_rank_meta,
        rng_step,
        req_pool_indices,
        seq_lens,
        row_floors,
        live_mask,
        top_ks,
        temperatures,
        seed_bonus,
        sim_accept_len,
        req_meta_rows,
    )
    thid_in, aux_in = _pad_token_tensors_op(target_hid, aux, kernel_rows)
    out_step = torch.ops.sglang_tpu_pallas.dflash2_step(
        rank_meta,
        req_meta,
        thid_in,
        aux_in,
        weights,
        state,
        bs,
        q,
        sampled,
        block_verification,
        simulate_mode,
        False,
    )
    return _unpack_step_result_tensors(out_step, seq_lens, rng_step, bs, q, sampled)


@compiled_op()
def _fused_dflash2_ext_step_op(
    base_rank_meta: torch.Tensor,
    rng_step: torch.Tensor,
    req_pool_indices: torch.Tensor,
    seq_lens: torch.Tensor,
    row_floors: torch.Tensor,
    live_mask: torch.Tensor,
    top_ks: torch.Tensor,
    temperatures: torch.Tensor,
    top_ps: torch.Tensor,
    min_ps: torch.Tensor,
    sim_accept_len: torch.Tensor,
    target_hid: torch.Tensor,
    dummy_thid: torch.Tensor,
    aux: torch.Tensor,
    lm_weights: list[torch.Tensor],
    weights: list[torch.Tensor],
    state: list[torch.Tensor],
    req_meta_rows: int,
    kernel_rows: int,
    bs: int,
    q: int,
    block_verification: bool,
    simulate_mode: int,
) -> tuple[torch.Tensor, ...]:
    """Fused filtered-verify -> ``dflash2_step(external_verify=True)`` -> unpack."""
    (
        rank_meta,
        req_slots_i32,
        temps_f32,
        top_ks_i32,
        top_ps_f32,
        min_ps_f32,
        live_i32,
        thid_bf,
    ) = _pack_filtered_verify_inputs_op(
        base_rank_meta,
        rng_step,
        req_pool_indices,
        temperatures,
        top_ks,
        top_ps,
        min_ps,
        live_mask,
        target_hid,
    )
    verified = torch.ops.sglang_tpu_pallas.dflash2_filtered_verify(
        rank_meta,
        req_slots_i32,
        temps_f32,
        top_ks_i32,
        top_ps_f32,
        min_ps_f32,
        live_i32,
        sim_accept_len,
        thid_bf,
        lm_weights,
        [state[2], state[3]],
        bs,
        q,
        block_verification,
        simulate_mode,
    )
    req_meta, aux_in = _pack_external_step_inputs_op(
        req_pool_indices,
        seq_lens,
        row_floors,
        live_mask,
        top_ks,
        temperatures,
        verified,
        aux,
        req_meta_rows,
        kernel_rows,
    )
    out_step = torch.ops.sglang_tpu_pallas.dflash2_step(
        rank_meta,
        req_meta,
        dummy_thid,
        aux_in,
        weights,
        state,
        bs,
        q,
        True,
        block_verification,
        simulate_mode,
        False,
        True,
    )
    return _unpack_step_result_tensors(out_step, seq_lens, rng_step, bs, q, True)


@compiled_op()
def _fused_dflash2_seed_op(
    base_rank_meta: torch.Tensor,
    rng_step: torch.Tensor,
    req_pool_indices: torch.Tensor,
    seq_lens: torch.Tensor,
    row_floors: torch.Tensor,
    live_mask: torch.Tensor,
    top_ks: torch.Tensor,
    temperatures: torch.Tensor,
    bonus_tokens: torch.Tensor,
    sim_accept_len: torch.Tensor,
    dummy_thid: torch.Tensor,
    dummy_aux: torch.Tensor,
    weights: list[torch.Tensor],
    state: list[torch.Tensor],
    req_meta_rows: int,
    bs: int,
    q: int,
    sampled: bool,
    block_verification: bool,
) -> tuple[torch.Tensor, ...]:
    """Fused pack -> ``dflash2_step(seed_only=True)`` -> unpack inside one compiled graph."""
    rank_meta, req_meta = _pack_step_meta_op(
        base_rank_meta,
        rng_step,
        req_pool_indices,
        seq_lens,
        row_floors,
        live_mask,
        top_ks,
        temperatures,
        bonus_tokens,
        sim_accept_len,
        req_meta_rows,
    )
    out_step = torch.ops.sglang_tpu_pallas.dflash2_step(
        rank_meta,
        req_meta,
        dummy_thid,
        dummy_aux,
        weights,
        state,
        bs,
        q,
        sampled,
        block_verification,
        SIMULATE_OFF,
        True,
    )
    kv_fence_tail = out_step[0:1, 1].to(torch.float32)
    return (kv_fence_tail, rng_step + 1) if sampled else (kv_fence_tail,)


def build_extend_ring_indices_cpu(
    *,
    req_pool_indices_cpu: torch.Tensor,
    prefix_lens: list[int],
    extend_lens: list[int],
    floors_cpu: torch.Tensor,
    window: int,
    padded_rows: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute host ``(positions, req_slots, ring_slots)`` of length ``padded_rows``.

    Tokens older than ``end_pos - window`` (already evicted by the circular SWA window)
    and trailing padding rows are routed to reserved slot ``(req_slot=0, ring_slot=0)``,
    guaranteeing every live ``(req_slot, ring_slot)`` pair in an extend scatter is unique.

    Args:
      req_pool_indices_cpu: Host ``[bs]`` request pool row indices for live requests.
      prefix_lens: Per-request cached prefix lengths.
      extend_lens: Per-request newly extended token counts.
      floors_cpu: Host ``[bs]`` ring floors from ``DraftKvRingFloors.of(req_rows)``.
      window: Circular SWA window size (power of 2).
      padded_rows: Target padded token bucket length ``T``.

    Returns:
      Tuple ``(positions, req_slots, ring_slots)`` of int32 host tensors of shape ``[T]``.
    """
    if not extend_lens:
        z = torch.zeros((padded_rows,), dtype=torch.int32)
        return z, z.clone(), z.clone()

    pos_cpu = prompt_positions(prefix_lens=prefix_lens, extend_lens=extend_lens).to(
        torch.int32
    )
    ext_t = torch.tensor(extend_lens, dtype=torch.int64)
    pref_t = torch.tensor(prefix_lens, dtype=torch.int32)
    ends_per_req = pref_t + ext_t.to(torch.int32)

    req_per_tok = torch.repeat_interleave(
        req_pool_indices_cpu[: len(extend_lens)].to(torch.int32), ext_t
    )
    floor_per_tok = torch.repeat_interleave(floors_cpu.to(torch.int32), ext_t)
    end_per_tok = torch.repeat_interleave(ends_per_req, ext_t)

    keep = (pos_cpu >= (end_per_tok - window)) & (req_per_tok > 0)
    req_slots = torch.where(keep, req_per_tok, torch.zeros_like(req_per_tok))
    ring_slots = torch.where(
        keep,
        (pos_cpu - floor_per_tok).clamp_min(0) & (window - 1),
        torch.zeros_like(pos_cpu),
    )

    return (
        pad_rows(pos_cpu, padded_rows).to(torch.int32),
        pad_rows(req_slots, padded_rows).to(torch.int32),
        pad_rows(ring_slots, padded_rows).to(torch.int32),
    )


def build_pd_ingest_slots_cpu(
    *,
    req_pool_indices_cpu: torch.Tensor,
    seq_lens_cpu: torch.Tensor,
    req_to_token: torch.Tensor,
    full_to_swa: torch.Tensor | None,
    window: int,
    padded_bs: int,
) -> torch.Tensor:
    """Build host ``[padded_bs, window]`` int32 draft-pool slots ordered by ring slot.

    For each live request ``i`` with pool row ``r = req_pool_indices_cpu[i]`` and
    sequence length ``seq_len = seq_lens_cpu[i]``, prompt positions
    ``p in [max(0, seq_len - window), seq_len)`` map to ``ring_slot = p & (window - 1)``
    (matching ``floor = 0`` in ``DFlash2Megakernel``). Unfilled ring slots and padded
    batch rows point to slot ``0`` (the draft pool's zero-filled dummy page 0).
    """
    live_bs = int(seq_lens_cpu.shape[0])
    out = torch.zeros((padded_bs, window), dtype=torch.int32)
    mask = window - 1
    for i in range(live_bs):
        r = int(req_pool_indices_cpu[i])
        seq_len = int(seq_lens_cpu[i])
        if r <= 0 or seq_len <= 0:
            continue
        start = max(0, seq_len - window)
        slots = req_to_token[r, start:seq_len]
        if full_to_swa is not None:
            slots = full_to_swa[slots.to(torch.int64)]
        ring_idx = torch.arange(start, seq_len, dtype=torch.int64) & mask
        out[i, ring_idx] = slots.to(torch.int32)
    return out


def _make_direct_specialization_key(state_pool: _DFlash2StatePool):
    """Build a ``direct_compile`` specialization key including state-pool shapes."""

    def _key(*args, **kwargs):
        from torch.utils._pytree import tree_flatten

        leaves, structure = tree_flatten((args, kwargs))
        arg_key = tuple(
            (tuple(value.shape), value.dtype, str(value.device))
            if isinstance(value, torch.Tensor)
            else (type(value).__name__, value)
            for value in leaves
        )
        state_key = tuple(
            (tuple(buf.shape), buf.dtype, str(buf.device))
            for buf in state_pool.get_state()
        )
        return (structure, arg_key, state_key)

    return _key


class _DFlash2StatePool:
    """Expose ``DFlash2Megakernel`` state buffers as a ``direct_compile`` ``KVPool``.

    Passing the 4 mutable HBM state buffers (``kv_k``, ``kv_v``, ``prefetched_ids``,
    ``prefetched_q_logits``) through ``direct_compile(..., kv_pool=...)`` marks them
    as XLA ``donated_inputs`` and updates them via zero-copy ``rebind_tensor`` instead
    of ``direct_compile``'s ``mutated_input_paths`` ``.copy_()`` fallback.
    """

    def __init__(self, mk: DFlash2Megakernel) -> None:
        self._mk = mk

    def get_state(self) -> list[torch.Tensor]:
        return [
            self._mk.kv_k,
            self._mk.kv_v,
            self._mk.prefetched_ids,
            self._mk.prefetched_q_logits,
        ]

    def set_state(self, state: list[torch.Tensor]) -> None:
        (
            self._mk.kv_k,
            self._mk.kv_v,
            self._mk.prefetched_ids,
            self._mk.prefetched_q_logits,
        ) = state


class DFlash2Megakernel(nn.Module):
    """Owns packed DFlash2 weights, per-request FP8 KV ring + prefetch state, and compiled ops."""

    def __init__(
        self,
        *,
        meta: dict[str, Any],
        weights: dict[str, torch.Tensor],
        max_reqs: int,
        block_verification: bool = False,
        simulate_mode: int = SIMULATE_OFF,
    ) -> None:
        super().__init__()
        self.meta = dict(meta)
        self.max_reqs = int(max_reqs)
        self.block_verification = bool(block_verification)
        self.simulate_mode = int(simulate_mode)
        self.tp_size = int(meta["tp_size"])
        self.tp_rank = int(meta["tp_rank"])
        self.window = int(meta["window"])
        self.n_layers = int(meta["n_layers"])
        self.head_dim = int(meta["head_dim"])
        self.hidden = int(meta["hidden"])
        self.n_caps = int(meta["n_caps"])
        self.weight_dtype = str(meta["weight_dtype"])
        self.target_lm_dtype = str(meta["target_lm_dtype"])
        self.draft_lm_dtype = str(meta.get("draft_lm_dtype", "fp8"))
        self.use_fp4 = self.weight_dtype == "nvfp4"

        probe_cfg = self.config_for(bs=1, q=8, sampled=False)
        self._w_keys = weight_keys_for_config(probe_cfg)
        self._ext_w_keys = _extend_weight_keys(self.use_fp4)

        device = weights["norms"].device
        for key in self._w_keys:
            self.register_buffer(f"w_{key}", weights[key], persistent=False)

        # Static per-rank SMEM metadata: [tp_rank, vocab_start, num_org_vocab, emb_start, emb_num, 0, 0, 0].
        self.register_buffer(
            "rank_meta",
            torch.tensor(
                [
                    self.tp_rank,
                    int(meta["vocab_start"]),
                    int(meta["num_org_vocab"]),
                    int(meta["emb_start"]),
                    int(meta["emb_num"]),
                    0,
                    0,
                    0,
                ],
                dtype=torch.int32,
                device=device,
            ),
            persistent=False,
        )

        # Unified per-request state buffers (fresh leaf tensors donated/mutated in place).
        # Row 0 is reserved for inactive/padding slots.
        self.register_buffer(
            "kv_k",
            torch.zeros(
                (self.max_reqs, self.n_layers, self.head_dim, self.window),
                dtype=torch.float8_e4m3fn,
                device=device,
            ),
            persistent=False,
        )
        self.register_buffer(
            "kv_v",
            torch.zeros(
                (self.max_reqs, self.n_layers, self.window, self.head_dim),
                dtype=torch.float8_e4m3fn,
                device=device,
            ),
            persistent=False,
        )
        self.register_buffer(
            "prefetched_ids",
            torch.zeros(
                (self.max_reqs, TPU_SUBLANES, TPU_LANES),
                dtype=torch.int32,
                device=device,
            ),
            persistent=False,
        )
        self.register_buffer(
            "prefetched_q_logits",
            torch.full(
                (self.max_reqs, TPU_SUBLANES, TPU_LANES),
                -1e30,
                dtype=torch.float32,
                device=device,
            ),
            persistent=False,
        )
        self._assert_canonical_state_buffers()
        # Tiny dummy activation buffers passed to seed_only calls (never read by Stage 3/4).
        self.register_buffer(
            "dummy_thid",
            torch.zeros(
                (TPU_SUBLANES, self.hidden), dtype=torch.bfloat16, device=device
            ),
            persistent=False,
        )
        self.register_buffer(
            "dummy_aux",
            torch.zeros(
                (TPU_SUBLANES, self.n_caps * self.hidden),
                dtype=torch.bfloat16,
                device=device,
            ),
            persistent=False,
        )
        self.register_buffer(
            "zero_i32_1",
            torch.zeros((1,), dtype=torch.int32, device=device),
            persistent=False,
        )

        self.floors = DraftKvRingFloors(self.max_reqs)
        self._zero_bs_i32: dict[int, torch.Tensor] = {}
        self._zero_bs_i64: dict[int, torch.Tensor] = {}
        self._zero_bs_f32: dict[int, torch.Tensor] = {}
        self._one_bs_i32: dict[int, torch.Tensor] = {}
        self._one_bs_f32: dict[int, torch.Tensor] = {}
        self._sim_i32: dict[int, torch.Tensor] = {}
        self._step_callables: dict[DFlash2MKConfig, Any] = {}
        self._verify_callables: dict[DFlash2MKConfig, Any] = {}
        self._extend_callables: dict[int, Any] = {}
        self._ingest_callables: dict[tuple[int, bool, int], Any] = {}
        self._state_pool = _DFlash2StatePool(self)
        self._direct_step_op: Any | None = None
        self._direct_ext_step_op: Any | None = None
        self._direct_seed_op: Any | None = None

    def _use_direct_compile(self) -> bool:
        """Return True when ``direct_compile`` is active for TPU compiled ops."""
        from sglang.srt.environ import envs
        from sglang.srt.runtime_context import get_exec
        from sglang.srt.utils.device import is_tpu

        if torch.compiler.is_compiling():
            return False
        if not is_tpu() or not envs.SGLANG_ENABLE_TORCH_COMPILE.get():
            return False
        return get_exec().graph.tpu_compile_tracer == "direct"

    def _get_direct_step_op(self):
        """Lazily build the zero-copy ``direct_compile`` wrapper for ``step``."""
        if self._direct_step_op is None:
            from sglang_tpu.compilation.direct_compile import direct_compile

            def _direct_step_body(
                base_rank_meta: torch.Tensor,
                rng_step: torch.Tensor,
                req_pool_indices: torch.Tensor,
                seq_lens: torch.Tensor,
                row_floors: torch.Tensor,
                live_mask: torch.Tensor,
                top_ks: torch.Tensor,
                temperatures: torch.Tensor,
                seed_bonus: torch.Tensor,
                sim_accept_len: torch.Tensor,
                target_hid: torch.Tensor,
                aux: torch.Tensor,
                weights: list[torch.Tensor],
                req_meta_rows: int,
                kernel_rows: int,
                bs: int,
                q: int,
                sampled: bool,
                block_verification: bool,
                simulate_mode: int,
            ) -> tuple[torch.Tensor, ...]:
                rank_meta, req_meta = _pack_step_meta_op(
                    base_rank_meta,
                    rng_step,
                    req_pool_indices,
                    seq_lens,
                    row_floors,
                    live_mask,
                    top_ks,
                    temperatures,
                    seed_bonus,
                    sim_accept_len,
                    req_meta_rows,
                )
                thid_in, aux_in = _pad_token_tensors_op(target_hid, aux, kernel_rows)
                out_step = torch.ops.sglang_tpu_pallas.dflash2_step(
                    rank_meta,
                    req_meta,
                    thid_in,
                    aux_in,
                    weights,
                    self._state_list(),
                    bs,
                    q,
                    sampled,
                    block_verification,
                    simulate_mode,
                    False,
                )
                return _unpack_step_result_tensors(
                    out_step, seq_lens, rng_step, bs, q, sampled
                )

            self._direct_step_op = direct_compile(
                torch.no_grad()(_direct_step_body),
                specialization_key=_make_direct_specialization_key(self._state_pool),
                kv_pool=self._state_pool,
            )
        return self._direct_step_op

    def _get_direct_ext_step_op(self):
        """Lazily build the zero-copy ``direct_compile`` wrapper for ``external_verify``."""
        if self._direct_ext_step_op is None:
            from sglang_tpu.compilation.direct_compile import direct_compile

            def _direct_ext_step_body(
                base_rank_meta: torch.Tensor,
                rng_step: torch.Tensor,
                req_pool_indices: torch.Tensor,
                seq_lens: torch.Tensor,
                row_floors: torch.Tensor,
                live_mask: torch.Tensor,
                top_ks: torch.Tensor,
                temperatures: torch.Tensor,
                top_ps: torch.Tensor,
                min_ps: torch.Tensor,
                sim_accept_len: torch.Tensor,
                target_hid: torch.Tensor,
                dummy_thid: torch.Tensor,
                aux: torch.Tensor,
                lm_weights: list[torch.Tensor],
                weights: list[torch.Tensor],
                req_meta_rows: int,
                kernel_rows: int,
                bs: int,
                q: int,
                block_verification: bool,
                simulate_mode: int,
            ) -> tuple[torch.Tensor, ...]:
                (
                    rank_meta,
                    req_slots_i32,
                    temps_f32,
                    top_ks_i32,
                    top_ps_f32,
                    min_ps_f32,
                    live_i32,
                    thid_bf,
                ) = _pack_filtered_verify_inputs_op(
                    base_rank_meta,
                    rng_step,
                    req_pool_indices,
                    temperatures,
                    top_ks,
                    top_ps,
                    min_ps,
                    live_mask,
                    target_hid,
                )
                state = self._state_list()
                verified = torch.ops.sglang_tpu_pallas.dflash2_filtered_verify(
                    rank_meta,
                    req_slots_i32,
                    temps_f32,
                    top_ks_i32,
                    top_ps_f32,
                    min_ps_f32,
                    live_i32,
                    sim_accept_len,
                    thid_bf,
                    lm_weights,
                    [state[2], state[3]],
                    bs,
                    q,
                    block_verification,
                    simulate_mode,
                )
                req_meta, aux_in = _pack_external_step_inputs_op(
                    req_pool_indices,
                    seq_lens,
                    row_floors,
                    live_mask,
                    top_ks,
                    temperatures,
                    verified,
                    aux,
                    req_meta_rows,
                    kernel_rows,
                )
                out_step = torch.ops.sglang_tpu_pallas.dflash2_step(
                    rank_meta,
                    req_meta,
                    dummy_thid,
                    aux_in,
                    weights,
                    state,
                    bs,
                    q,
                    True,
                    block_verification,
                    simulate_mode,
                    False,
                    True,
                )
                return _unpack_step_result_tensors(
                    out_step, seq_lens, rng_step, bs, q, True
                )

            self._direct_ext_step_op = direct_compile(
                torch.no_grad()(_direct_ext_step_body),
                specialization_key=_make_direct_specialization_key(self._state_pool),
                kv_pool=self._state_pool,
            )
        return self._direct_ext_step_op

    def _get_direct_seed_op(self):
        """Lazily build the zero-copy ``direct_compile`` wrapper for ``seed``."""
        if self._direct_seed_op is None:
            from sglang_tpu.compilation.direct_compile import direct_compile

            def _direct_seed_body(
                base_rank_meta: torch.Tensor,
                rng_step: torch.Tensor,
                req_pool_indices: torch.Tensor,
                seq_lens: torch.Tensor,
                row_floors: torch.Tensor,
                live_mask: torch.Tensor,
                top_ks: torch.Tensor,
                temperatures: torch.Tensor,
                bonus_tokens: torch.Tensor,
                sim_accept_len: torch.Tensor,
                dummy_thid: torch.Tensor,
                dummy_aux: torch.Tensor,
                weights: list[torch.Tensor],
                req_meta_rows: int,
                bs: int,
                q: int,
                sampled: bool,
                block_verification: bool,
            ) -> tuple[torch.Tensor, ...]:
                rank_meta, req_meta = _pack_step_meta_op(
                    base_rank_meta,
                    rng_step,
                    req_pool_indices,
                    seq_lens,
                    row_floors,
                    live_mask,
                    top_ks,
                    temperatures,
                    bonus_tokens,
                    sim_accept_len,
                    req_meta_rows,
                )
                out_step = torch.ops.sglang_tpu_pallas.dflash2_step(
                    rank_meta,
                    req_meta,
                    dummy_thid,
                    dummy_aux,
                    weights,
                    self._state_list(),
                    bs,
                    q,
                    sampled,
                    block_verification,
                    SIMULATE_OFF,
                    True,
                )
                kv_fence_tail = out_step[0:1, 1].to(torch.float32)
                return (kv_fence_tail, rng_step + 1) if sampled else (kv_fence_tail,)

            self._direct_seed_op = direct_compile(
                torch.no_grad()(_direct_seed_body),
                specialization_key=_make_direct_specialization_key(self._state_pool),
                kv_pool=self._state_pool,
            )
        return self._direct_seed_op

    def _assert_canonical_state_buffers(self) -> None:
        """Ensure mutable state buffers match ``compiled_op._canonical_tensor`` without cloning.

        If a mutated state tensor ever had a non-zero storage offset or non-canonical
        stride (e.g. a view or stride-0 singleton dim), ``compiled_op`` would clone it
        before invocation and silently discard in-place state updates.
        """
        seen_storages: set[int] = set()
        for name in ("kv_k", "kv_v", "prefetched_ids", "prefetched_q_logits"):
            buf = getattr(self, name)
            strides, step = [], 1
            for size in reversed(buf.shape):
                strides.append(step)
                step *= max(size, 1)
            expected_stride = tuple(reversed(strides))
            if buf.storage_offset() != 0 or buf.stride() != expected_stride:
                raise RuntimeError(
                    f"DFlash2 state buffer {name!r} is non-canonical: "
                    f"shape={tuple(buf.shape)} stride={buf.stride()} "
                    f"expected={expected_stride} offset={buf.storage_offset()}"
                )
            data_ptr = int(buf.untyped_storage().data_ptr())
            if data_ptr != 0:
                if data_ptr in seen_storages:
                    raise RuntimeError(
                        f"DFlash2 state buffer {name!r} aliases another state storage."
                    )
                seen_storages.add(data_ptr)

    @classmethod
    def from_models(
        cls,
        draft_model: nn.Module,
        target_model: nn.Module,
        *,
        mask_token_id: int,
        max_reqs: int,
        block_verification: bool = False,
        simulate_mode: int = SIMULATE_OFF,
    ) -> DFlash2Megakernel:
        """Validate compatibility, pack weights, allocate state, and register TPU ops."""
        from sglang.srt.layers.dp_attention import is_dp_attention_enabled
        from sglang.srt.models.dflash import DFlash2DraftModel
        from sglang.srt.runtime_context import get_disagg, get_parallel
        from sglang_tpu.experimental import pd_decode_draft_prefill

        parallel = get_parallel()
        if parallel.tp_size != 8:
            raise NotImplementedError(
                f"SGLANG_TPU_DFLASH2_MEGAKERNEL requires TP=8, got tp_size={parallel.tp_size}"
            )
        if parallel.pp_size != 1:
            raise NotImplementedError(
                f"SGLANG_TPU_DFLASH2_MEGAKERNEL requires PP=1, got pp_size={parallel.pp_size}"
            )
        if is_dp_attention_enabled():
            raise NotImplementedError(
                "SGLANG_TPU_DFLASH2_MEGAKERNEL does not support DP attention."
            )
        disagg_mode = get_disagg().disaggregation_mode
        if disagg_mode not in ("null", "decode"):
            raise NotImplementedError(
                "SGLANG_TPU_DFLASH2_MEGAKERNEL supports non-PD and PD decode servers "
                f"only, got disaggregation_mode={disagg_mode!r}."
            )
        if disagg_mode == "decode" and pd_decode_draft_prefill():
            raise NotImplementedError(
                "SGLANG_TPU_DFLASH2_MEGAKERNEL does not support "
                "SGLANG_TPU_PD_DECODE_DRAFT_PREFILL=1."
            )
        if not isinstance(draft_model, DFlash2DraftModel):
            raise NotImplementedError(
                f"SGLANG_TPU_DFLASH2_MEGAKERNEL requires DFlash2DraftModel, got "
                f"{type(draft_model).__name__}"
            )

        weight_dtype = tpu_envs.SGLANG_TPU_DFLASH2_MK_WEIGHT_DTYPE.get().strip().lower()
        target_lm_dtype = (
            tpu_envs.SGLANG_TPU_DFLASH2_MK_TARGET_LM_DTYPE.get().strip().lower()
        )
        draft_lm_dtype = (
            tpu_envs.SGLANG_TPU_DFLASH2_MK_DRAFT_LM_DTYPE.get().strip().lower()
        )
        weights, meta = pack_dflash2_weights(
            draft_model,
            target_model,
            mask_token_id=mask_token_id,
            weight_dtype=weight_dtype,
            target_lm_dtype=target_lm_dtype,
            draft_lm_dtype=draft_lm_dtype,
            tp_rank=parallel.tp_rank,
            tp_size=parallel.tp_size,
        )
        mk = cls(
            meta=meta,
            weights=weights,
            max_reqs=max_reqs,
            block_verification=block_verification,
            simulate_mode=simulate_mode,
        )
        if hasattr(torch, "accelerator") and torch.accelerator.is_available():
            torch.accelerator.synchronize()
        extra_bytes = sum(
            t.numel() * t.element_size()
            for k, t in weights.items()
            if k not in ("embed", "sel_pred", "sel_succ")
        )
        state_bytes = sum(
            t.numel() * t.element_size()
            for t in (mk.kv_k, mk.kv_v, mk.prefetched_ids, mk.prefetched_q_logits)
        )
        logger.info(
            "DFlash2 Pallas megakernel ready: weight_dtype=%s target_lm_dtype=%s "
            "draft_lm_dtype=%s max_reqs=%d window=%d "
            "(%.2f GiB packed weights + %.2f GiB state per rank)",
            weight_dtype,
            mk.target_lm_dtype,
            draft_lm_dtype,
            max_reqs,
            mk.window,
            extra_bytes / 2**30,
            state_bytes / 2**30,
        )
        _INSTANCE[:] = [mk]
        _register_ops()
        return mk

    def config_for(
        self,
        *,
        bs: int,
        q: int,
        sampled: bool,
        block_verification: bool | None = None,
        simulate_mode: int | None = None,
        seed_only: bool = False,
        external_verify: bool = False,
    ) -> DFlash2MKConfig:
        """Build and validate a ``DFlash2MKConfig`` for one compiled program shape."""
        m = self.meta
        return DFlash2MKConfig(
            n_layers=int(m["n_layers"]),
            hidden=int(m["hidden"]),
            inter=int(m["inter"]),
            q_heads=int(m["q_heads"]),
            kv_heads=int(m["kv_heads"]),
            head_dim=int(m["head_dim"]),
            n_caps=int(m["n_caps"]),
            window=int(m["window"]),
            vocab_size=int(m["vocab_size"]),
            vocab_pad=int(m["vocab_pad"]),
            embed_rows=int(m["embed_rows"]),
            max_position=int(m["max_position"]),
            mask_token_id=int(m["mask_token_id"]),
            conv_taps=int(m["conv_taps"]),
            conv_group_size=int(m["conv_group_size"]),
            sel_rank=int(m["sel_rank"]),
            sel_topk=int(m["sel_topk"]),
            is_causal=bool(m["is_causal"]),
            rms_eps=float(m["rms_eps"]),
            embed_norm_eps=float(m.get("embed_norm_eps", 0.0)),
            target_output_mult=float(m["target_output_mult"]),
            target_softcap=float(m["target_softcap"]),
            draft_output_mult=float(m["draft_output_mult"]),
            draft_softcap=float(m["draft_softcap"]),
            tp=self.tp_size,
            bs=int(bs),
            q=int(q),
            max_reqs=self.max_reqs,
            weight_dtype=self.weight_dtype,
            target_lm_dtype=self.target_lm_dtype,
            draft_lm_dtype=self.draft_lm_dtype,
            sampled=bool(sampled),
            block_verification=(
                self.block_verification
                if block_verification is None
                else bool(block_verification)
            ),
            simulate_mode=(
                self.simulate_mode if simulate_mode is None else int(simulate_mode)
            ),
            seed_only=bool(seed_only),
            external_verify=bool(external_verify),
        ).validate()

    def _weight_list(self) -> list[torch.Tensor]:
        return [getattr(self, f"w_{k}") for k in self._w_keys]

    def _ext_weight_list(self) -> list[torch.Tensor]:
        return [getattr(self, f"w_{k}") for k in self._ext_w_keys]

    def _lm_weight_list(self) -> list[torch.Tensor]:
        if self.target_lm_dtype == "bf16":
            return [self.w_lm_bf16]
        return [self.w_lm_fp8, self.w_lm_fp8_s]

    def _state_list(self) -> list[torch.Tensor]:
        return [self.kv_k, self.kv_v, self.prefetched_ids, self.prefetched_q_logits]

    def step_callable_for(self, cfg: DFlash2MKConfig):
        """Return (compiling and caching on first call) the exported JAX callable for ``cfg``."""
        cached = self._step_callables.get(cfg)
        if cached is not None:
            return cached
        from sglang_tpu.megakernels.dflash2_megakernel.kernel import (
            build_dflash2_kernel,
        )

        w_keys = self._w_keys
        n_w = len(w_keys)
        mk_fn = build_dflash2_kernel(cfg, w_keys)

        def body(*xs):
            rank_meta, req_meta, target_hid, aux = xs[:4]
            w_args = xs[4 : 4 + n_w]
            kv_k, kv_v, pref_ids, pref_ql = xs[4 + n_w :]
            return mk_fn(
                rank_meta,
                req_meta,
                target_hid,
                aux,
                kv_k,
                kv_v,
                pref_ids,
                pref_ql,
                *w_args,
            )

        state0 = 4 + n_w
        tag = (
            f"dflash2_{'seed' if cfg.seed_only else 'step'}"
            f"_{cfg.weight_dtype}_{cfg.target_lm_dtype}_{cfg.draft_lm_dtype}"
            f"_{'s' if cfg.sampled else 'g'}{'_bv' if cfg.block_verification else ''}"
            f"{'_ev' if cfg.external_verify else ''}"
            f"_sim{cfg.simulate_mode}_b{cfg.bs}_q{cfg.q}"
        )
        callable_ = _export_dflash2_program(
            body,
            tp=cfg.tp,
            n_args=state0 + 4,
            state0=state0,
            n_out=5,
            tag=tag,
        )
        self._step_callables[cfg] = callable_
        logger.info("DFlash2 megakernel compiled: %s", tag)
        return callable_

    def verify_callable_for(self, cfg: DFlash2MKConfig):
        """Return (compiling and caching on first call) the filtered-verify JAX callable."""
        cached = self._verify_callables.get(cfg)
        if cached is not None:
            return cached
        from sglang_tpu.megakernels.dflash2_megakernel.kernel import (
            build_dflash2_filtered_verify_jax,
        )

        body = build_dflash2_filtered_verify_jax(cfg)
        n_lm = 1 if cfg.bf16_tlm else 2
        n_args = 9 + n_lm + 2
        tag = (
            f"dflash2_fverify_{cfg.target_lm_dtype}"
            f"{'_bv' if cfg.block_verification else ''}"
            f"_sim{cfg.simulate_mode}_b{cfg.bs}_q{cfg.q}"
        )
        callable_ = _export_dflash2_program(
            body,
            tp=cfg.tp,
            n_args=n_args,
            state0=n_args,
            n_out=1,
            tag=tag,
        )
        self._verify_callables[cfg] = callable_
        logger.info("DFlash2 filtered verify compiled: %s", tag)
        return callable_

    def extend_callable_for(self, num_tokens: int):
        """Return the exported JAX callable for extend prompt KV projection at bucket ``T``."""
        cached = self._extend_callables.get(num_tokens)
        if cached is not None:
            return cached
        from sglang_tpu.megakernels.dflash2_megakernel.kernel import (
            build_dflash2_extend_kv_write_jax,
        )

        cfg = self.config_for(bs=1, q=8, sampled=False)
        body = build_dflash2_extend_kv_write_jax(cfg)
        n_ext_w = len(self._ext_w_keys)
        state0 = 4 + n_ext_w
        callable_ = _export_dflash2_program(
            body,
            tp=cfg.tp,
            n_args=state0 + 2,
            state0=state0,
            n_out=3,
            tag=f"dflash2_ext_kv_{cfg.weight_dtype}_t{num_tokens}",
        )
        self._extend_callables[num_tokens] = callable_
        logger.info("DFlash2 extend KV writer compiled: t=%d", num_tokens)
        return callable_

    def ingest_callable_for(self, bs: int, *, is_sal: bool, page_size: int):
        """Return the exported JAX callable for PD draft KV ring ingest at batch bucket ``bs``."""
        key = (int(bs), bool(is_sal), int(page_size))
        cached = self._ingest_callables.get(key)
        if cached is not None:
            return cached
        from sglang_tpu.megakernels.dflash2_megakernel.kernel import (
            build_dflash2_pd_ingest_kv_jax,
        )

        cfg = self.config_for(bs=bs, q=8, sampled=False)
        body = build_dflash2_pd_ingest_kv_jax(cfg, is_sal=is_sal, page_size=page_size)
        state0 = 2 + self.n_layers
        layout_tag = "sal" if is_sal else "fused"
        callable_ = _export_dflash2_program(
            body,
            tp=cfg.tp,
            n_args=state0 + 2,
            state0=state0,
            n_out=3,
            tag=f"dflash2_pd_ingest_{layout_tag}_p{page_size}_b{bs}",
        )
        self._ingest_callables[key] = callable_
        logger.info(
            "DFlash2 PD draft KV ingest compiled: bs=%d layout=%s page_size=%d",
            bs,
            layout_tag,
            page_size,
        )
        return callable_

    def _zeros_i32(self, bs: int) -> torch.Tensor:
        t = self._zero_bs_i32.get(bs)
        if t is None:
            t = torch.zeros((bs,), dtype=torch.int32, device=self.rank_meta.device)
            self._zero_bs_i32[bs] = t
        return t

    def _zeros_i64(self, bs: int) -> torch.Tensor:
        t = self._zero_bs_i64.get(bs)
        if t is None:
            t = torch.zeros((bs,), dtype=torch.int64, device=self.rank_meta.device)
            self._zero_bs_i64[bs] = t
        return t

    def _zeros_f32(self, bs: int) -> torch.Tensor:
        t = self._zero_bs_f32.get(bs)
        if t is None:
            t = torch.zeros((bs,), dtype=torch.float32, device=self.rank_meta.device)
            self._zero_bs_f32[bs] = t
        return t

    def _ones_i32(self, bs: int) -> torch.Tensor:
        t = self._one_bs_i32.get(bs)
        if t is None:
            t = torch.ones((bs,), dtype=torch.int32, device=self.rank_meta.device)
            self._one_bs_i32[bs] = t
        return t

    def _ones_f32(self, bs: int) -> torch.Tensor:
        t = self._one_bs_f32.get(bs)
        if t is None:
            t = torch.ones((bs,), dtype=torch.float32, device=self.rank_meta.device)
            self._one_bs_f32[bs] = t
        return t

    def _sim_tensor(self, sim_accept_len: int) -> torch.Tensor:
        t = self._sim_i32.get(sim_accept_len)
        if t is None:
            t = torch.tensor(
                [sim_accept_len], dtype=torch.int32, device=self.rank_meta.device
            )
            self._sim_i32[sim_accept_len] = t
        return t

    def _row_floors_dev(
        self, req_pool_indices_cpu: torch.Tensor, live_bs: int, padded_bs: int
    ) -> torch.Tensor:
        # Preserve exact sparse row positions when req_pool_indices_cpu covers the
        # padded batch (dead rows carry slot 0, whose floor is 0); still accepts
        # callers passing only dense live_bs rows.
        n_rows = min(int(req_pool_indices_cpu.shape[0]), padded_bs)
        rows_cpu = req_pool_indices_cpu[:n_rows]
        if live_bs > 1 and n_rows > 1:
            live_slots = [int(x) for x in rows_cpu.tolist() if int(x) != 0]
            if len(live_slots) != len(set(live_slots)):
                raise ValueError(
                    "Duplicate live request pool slots in DFlash2 megakernel batch "
                    f"(would alias per-request KV/prefetch state): {live_slots}"
                )
        row_floors_cpu = self.floors.of(rows_cpu)
        if not bool(row_floors_cpu.any()):
            return self._zeros_i32(padded_bs)
        return padded_h2d(
            row_floors_cpu.to(torch.int32), padded_bs, self.rank_meta.device
        )

    def build_verify_tokens(
        self,
        *,
        bonus_tokens: torch.Tensor,
        req_pool_indices: torch.Tensor,
        gamma: int,
    ) -> torch.Tensor:
        """Build flat ``[pbs * (gamma + 1)]`` int64 verify tokens from prefetched drafts."""
        return _gather_verify_tokens_op(
            self.prefetched_ids, bonus_tokens, req_pool_indices, gamma
        )

    def step(
        self,
        *,
        target_hidden: torch.Tensor,
        aux_hidden: torch.Tensor,
        req_pool_indices: torch.Tensor,
        req_pool_indices_cpu: torch.Tensor,
        live_bs: int,
        seq_lens: torch.Tensor,
        live_mask: torch.Tensor,
        q: int,
        temperatures: torch.Tensor | None,
        top_ks: torch.Tensor | None,
        rng_step: torch.Tensor,
        top_ps: torch.Tensor | None = None,
        min_ps: torch.Tensor | None = None,
        external_verify: bool = False,
        sim_accept_len: int = 0,
    ) -> tuple[AcceptResult, torch.Tensor, torch.Tensor]:
        """Run ONE fused verify -> commit -> draft -> sample megakernel step.

        When ``external_verify=True`` (for batches with ``top_p < 1.0``, ``min_p > 0.0``,
        or ``top_k > 64``), runs exact full-vocab sharded verification via
        ``dflash2_filtered_verify`` and feeds ``(bonus, accept_len)`` into the
        ring-consistent ``dflash2_step(..., external_verify=True)`` Stages 2–4 kernel.
        """
        bs = int(seq_lens.shape[0])
        sampled = temperatures is not None and top_ks is not None
        use_ext = bool(external_verify) and sampled
        cfg = self.config_for(
            bs=bs,
            q=q,
            sampled=sampled,
            seed_only=False,
            external_verify=use_ext,
        )
        row_floors = self._row_floors_dev(req_pool_indices_cpu, live_bs, bs)
        top_ks_in = top_ks if sampled else self._ones_i32(bs)
        temps_in = temperatures if sampled else self._ones_f32(bs)
        sim_t = (
            self._sim_tensor(sim_accept_len) if sim_accept_len > 0 else self.zero_i32_1
        )

        if use_ext:
            top_ps_in = top_ps if top_ps is not None else self._ones_f32(bs)
            min_ps_in = min_ps if min_ps is not None else self._zeros_f32(bs)
            if self._use_direct_compile():
                from torch.utils._pytree import tree_map

                from sglang_tpu.compilation.compiled_op import _canonical_tensor

                ext_step_args = tree_map(
                    _canonical_tensor,
                    (
                        self.rank_meta,
                        rng_step,
                        req_pool_indices,
                        seq_lens,
                        row_floors,
                        live_mask,
                        top_ks_in,
                        temps_in,
                        top_ps_in,
                        min_ps_in,
                        sim_t,
                        target_hidden,
                        self.dummy_thid,
                        aux_hidden,
                        self._lm_weight_list(),
                        self._weight_list(),
                        cfg.req_meta_rows,
                        cfg.kernel_rows,
                        bs,
                        q,
                        cfg.block_verification,
                        cfg.simulate_mode,
                    ),
                )
                unpacked = self._get_direct_ext_step_op()(*ext_step_args)
            else:
                unpacked = _fused_dflash2_ext_step_op(
                    self.rank_meta,
                    rng_step,
                    req_pool_indices,
                    seq_lens,
                    row_floors,
                    live_mask,
                    top_ks_in,
                    temps_in,
                    top_ps_in,
                    min_ps_in,
                    sim_t,
                    target_hidden,
                    self.dummy_thid,
                    aux_hidden,
                    self._lm_weight_list(),
                    self._weight_list(),
                    self._state_list(),
                    cfg.req_meta_rows,
                    cfg.kernel_rows,
                    bs,
                    q,
                    cfg.block_verification,
                    cfg.simulate_mode,
                )
        elif self._use_direct_compile():
            from torch.utils._pytree import tree_map

            from sglang_tpu.compilation.compiled_op import _canonical_tensor

            step_args = tree_map(
                _canonical_tensor,
                (
                    self.rank_meta,
                    rng_step,
                    req_pool_indices,
                    seq_lens,
                    row_floors,
                    live_mask,
                    top_ks_in,
                    temps_in,
                    self._zeros_i64(bs),
                    sim_t,
                    target_hidden,
                    aux_hidden,
                    self._weight_list(),
                    cfg.req_meta_rows,
                    cfg.kernel_rows,
                    bs,
                    q,
                    sampled,
                    cfg.block_verification,
                    cfg.simulate_mode,
                ),
            )
            unpacked = self._get_direct_step_op()(*step_args)
        else:
            unpacked = _fused_dflash2_step_op(
                self.rank_meta,
                rng_step,
                req_pool_indices,
                seq_lens,
                row_floors,
                live_mask,
                top_ks_in,
                temps_in,
                self._zeros_i64(bs),
                sim_t,
                target_hidden,
                aux_hidden,
                self._weight_list(),
                self._state_list(),
                cfg.req_meta_rows,
                cfg.kernel_rows,
                bs,
                q,
                sampled,
                cfg.block_verification,
                cfg.simulate_mode,
            )
        (
            num_correct_drafts,
            bonus_tokens,
            accept_tokens,
            accept_lens,
            next_seq_lens,
            window_tokens,
            window_seq_lens,
            last_steps,
            kv_fence_tail,
        ) = unpacked[:9]
        next_rng = unpacked[9] if sampled else rng_step
        accept = AcceptResult(
            num_correct_drafts=num_correct_drafts,
            bonus_tokens=bonus_tokens,
            accept_tokens=accept_tokens,
            accept_lens=accept_lens,
            next_seq_lens=next_seq_lens,
            window_tokens=window_tokens,
            window_seq_lens=window_seq_lens,
            live_mask=live_mask,
            last_steps=last_steps,
        )
        return accept, next_rng, kv_fence_tail

    def seed(
        self,
        *,
        bonus_tokens: torch.Tensor,
        req_pool_indices: torch.Tensor,
        req_pool_indices_cpu: torch.Tensor,
        live_bs: int,
        seq_lens: torch.Tensor,
        live_mask: torch.Tensor,
        q: int,
        temperatures: torch.Tensor | None,
        top_ks: torch.Tensor | None,
        rng_step: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run ``seed_only`` draft (Stages 3–4) after ``extend()`` to populate prefetched drafts.

        Returns:
          Tuple ``(kv_fence_tail, next_rng_step)``.
        """
        bs = int(seq_lens.shape[0])
        sampled = temperatures is not None and top_ks is not None
        cfg = self.config_for(bs=bs, q=q, sampled=sampled, seed_only=True)
        row_floors = self._row_floors_dev(req_pool_indices_cpu, live_bs, bs)
        top_ks_in = top_ks if sampled else self._ones_i32(bs)
        temps_in = temperatures if sampled else self._ones_f32(bs)

        if self._use_direct_compile():
            from torch.utils._pytree import tree_map

            from sglang_tpu.compilation.compiled_op import _canonical_tensor

            seed_args = tree_map(
                _canonical_tensor,
                (
                    self.rank_meta,
                    rng_step,
                    req_pool_indices,
                    seq_lens,
                    row_floors,
                    live_mask,
                    top_ks_in,
                    temps_in,
                    bonus_tokens,
                    self.zero_i32_1,
                    self.dummy_thid,
                    self.dummy_aux,
                    self._weight_list(),
                    cfg.req_meta_rows,
                    bs,
                    q,
                    sampled,
                    cfg.block_verification,
                ),
            )
            out = self._get_direct_seed_op()(*seed_args)
        else:
            out = _fused_dflash2_seed_op(
                self.rank_meta,
                rng_step,
                req_pool_indices,
                seq_lens,
                row_floors,
                live_mask,
                top_ks_in,
                temps_in,
                bonus_tokens,
                self.zero_i32_1,
                self.dummy_thid,
                self.dummy_aux,
                self._weight_list(),
                self._state_list(),
                cfg.req_meta_rows,
                bs,
                q,
                sampled,
                cfg.block_verification,
            )
        kv_fence_tail = out[0]
        next_rng = out[1] if sampled else rng_step
        return kv_fence_tail, next_rng

    def extend_write_kv(
        self,
        *,
        aux_hidden: torch.Tensor,
        req_pool_indices_cpu: torch.Tensor,
        prefix_lens: list[int],
        extend_lens: list[int],
        req_generation: torch.Tensor,
    ) -> torch.Tensor:
        """Record prefix ring floors and scatter prompt ``aux_hidden`` into the FP8 KV ring."""
        n_reqs = len(extend_lens)
        if n_reqs > 0:
            req_rows = req_pool_indices_cpu[:n_reqs]
            self.floors.record(
                req_rows=req_rows,
                prefix_lens=prefix_lens,
                req_generation=req_generation,
            )
            floors_cpu = self.floors.of(req_rows)
        else:
            floors_cpu = torch.zeros((0,), dtype=torch.int64)

        padded_rows = int(aux_hidden.shape[0])
        pos_cpu, req_cpu, ring_cpu = build_extend_ring_indices_cpu(
            req_pool_indices_cpu=req_pool_indices_cpu,
            prefix_lens=prefix_lens,
            extend_lens=extend_lens,
            floors_cpu=floors_cpu,
            window=self.window,
            padded_rows=padded_rows,
        )
        dev = self.rank_meta.device
        return torch.ops.sglang_tpu_pallas.dflash2_extend_kv_write(
            aux_hidden.to(torch.bfloat16),
            padded_h2d(pos_cpu, padded_rows, dev),
            padded_h2d(req_cpu, padded_rows, dev),
            padded_h2d(ring_cpu, padded_rows, dev),
            self._ext_weight_list(),
            [self.kv_k, self.kv_v],
        )

    def ingest_pd_draft_kv(
        self,
        *,
        req_pool_indices_i32: torch.Tensor,
        req_pool_indices_cpu: torch.Tensor,
        seq_lens_cpu: torch.Tensor,
        req_to_token: torch.Tensor,
        full_to_swa: torch.Tensor | None,
        req_generation: torch.Tensor,
        draft_kv_bufs: list[torch.Tensor],
        is_sal: bool,
        page_size: int,
    ) -> torch.Tensor:
        """Copy PD-transferred draft KV into the per-request FP8 ring and reset ring floors."""
        padded_bs = int(req_pool_indices_i32.shape[0])
        live_bs = int(seq_lens_cpu.shape[0])
        if live_bs > 0:
            self.floors.reset(
                req_rows=req_pool_indices_cpu[:live_bs],
                req_generation=req_generation,
            )
        src_slots_cpu = build_pd_ingest_slots_cpu(
            req_pool_indices_cpu=req_pool_indices_cpu[:live_bs],
            seq_lens_cpu=seq_lens_cpu[:live_bs],
            req_to_token=req_to_token,
            full_to_swa=full_to_swa,
            window=self.window,
            padded_bs=padded_bs,
        )
        dev = self.rank_meta.device
        return torch.ops.sglang_tpu_pallas.dflash2_pd_ingest_kv(
            req_pool_indices_i32,
            padded_h2d(src_slots_cpu, padded_bs, dev),
            draft_kv_bufs,
            [self.kv_k, self.kv_v],
            is_sal,
            int(page_size),
        )

    def warmup(
        self,
        *,
        batch_buckets: tuple[int, ...],
        verify_widths: tuple[int, ...],
        token_buckets: tuple[int, ...],
        rng_step: torch.Tensor,
        pd_draft_kv_bufs: list[torch.Tensor] | None = None,
        pd_draft_is_sal: bool = False,
        pd_draft_page_size: int = 256,
    ) -> None:
        """Pre-compile all step, seed, verify-token gather, and extend/PD-ingest KV buckets.

        Warmup runs with ``req_pool_indices = 0`` and ``live_mask = False`` so no live
        request slot (``1..max_reqs-1``) is modified.
        """
        dev = self.rank_meta.device
        with torch.no_grad():
            if self.simulate_mode != SIMULATE_OFF and verify_widths:
                for k in range(1, max(verify_widths) + 1):
                    self._sim_tensor(k)
            for bs in batch_buckets:
                padded_h2d(torch.zeros((1,), dtype=torch.int32), bs, dev)
                padded_h2d(torch.zeros((1,), dtype=torch.int64), bs, dev)
                if pd_draft_kv_bufs is not None:
                    src_w = padded_h2d(
                        torch.zeros((bs, self.window), dtype=torch.int32), bs, dev
                    )
                    req_i32_w = torch.zeros((bs,), dtype=torch.int32, device=dev)
                    torch.ops.sglang_tpu_pallas.dflash2_pd_ingest_kv(
                        req_i32_w,
                        src_w,
                        pd_draft_kv_bufs,
                        [self.kv_k, self.kv_v],
                        pd_draft_is_sal,
                        int(pd_draft_page_size),
                    )
            for bs, q in itertools.product(batch_buckets, verify_widths):
                # Keep distinct tensors per argument so TorchDynamo does not emit
                # aliasing guards (e.g. req_pool_indices is seq_lens / bonus_tokens).
                bonus_w = torch.zeros((bs,), dtype=torch.int64, device=dev)
                req_w = torch.zeros((bs,), dtype=torch.int64, device=dev)
                seq_w = torch.zeros((bs,), dtype=torch.int64, device=dev)
                live_false = torch.zeros((bs,), dtype=torch.bool, device=dev)
                zeros_cpu = torch.zeros((bs,), dtype=torch.int64)

                warmup_compiled_op(
                    _gather_verify_tokens_op,
                    self.prefetched_ids,
                    bonus_w,
                    req_w,
                    q - 1,
                )

                target_hid = torch.zeros(
                    (bs * q, self.hidden), dtype=torch.bfloat16, device=dev
                )
                aux = torch.zeros(
                    (bs * q, self.n_caps * self.hidden),
                    dtype=torch.bfloat16,
                    device=dev,
                )
                temps_w = torch.ones((bs,), dtype=torch.float32, device=dev)
                top_ks_w = torch.ones((bs,), dtype=torch.int32, device=dev)
                top_ps_w = torch.ones((bs,), dtype=torch.float32, device=dev)
                min_ps_w = torch.zeros((bs,), dtype=torch.float32, device=dev)
                sim_w = 1 if self.simulate_mode != SIMULATE_OFF else 0
                for sampled in (False, True):
                    temps = temps_w if sampled else None
                    top_ks = top_ks_w if sampled else None
                    # Warm step program (Stages 1-4)
                    self.step(
                        target_hidden=target_hid,
                        aux_hidden=aux,
                        req_pool_indices=req_w,
                        req_pool_indices_cpu=zeros_cpu,
                        live_bs=0,
                        seq_lens=seq_w,
                        live_mask=live_false,
                        q=q,
                        temperatures=temps,
                        top_ks=top_ks,
                        rng_step=rng_step,
                        sim_accept_len=sim_w,
                    )
                    # Warm seed program (Stages 3-4)
                    self.seed(
                        bonus_tokens=bonus_w,
                        req_pool_indices=req_w,
                        req_pool_indices_cpu=zeros_cpu,
                        live_bs=0,
                        seq_lens=seq_w,
                        live_mask=live_false,
                        q=q,
                        temperatures=temps,
                        top_ks=top_ks,
                        rng_step=rng_step,
                    )
                # Warm filtered-verify + external_verify step (Stages 2-4)
                self.step(
                    target_hidden=target_hid,
                    aux_hidden=aux,
                    req_pool_indices=req_w,
                    req_pool_indices_cpu=zeros_cpu,
                    live_bs=0,
                    seq_lens=seq_w,
                    live_mask=live_false,
                    q=q,
                    temperatures=temps_w,
                    top_ks=top_ks_w,
                    top_ps=top_ps_w,
                    min_ps=min_ps_w,
                    external_verify=True,
                    rng_step=rng_step,
                    sim_accept_len=sim_w,
                )

            for tokens in token_buckets:
                aux_t = torch.zeros(
                    (tokens, self.n_caps * self.hidden),
                    dtype=torch.bfloat16,
                    device=dev,
                )
                pos_t = torch.zeros((tokens,), dtype=torch.int32, device=dev)
                req_t = torch.zeros((tokens,), dtype=torch.int32, device=dev)
                ring_t = torch.zeros((tokens,), dtype=torch.int32, device=dev)
                torch.ops.sglang_tpu_pallas.dflash2_extend_kv_write(
                    aux_t,
                    pos_t,
                    req_t,
                    ring_t,
                    self._ext_weight_list(),
                    [self.kv_k, self.kv_v],
                )
