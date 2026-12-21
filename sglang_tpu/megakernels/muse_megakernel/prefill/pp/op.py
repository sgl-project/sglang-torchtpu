# SPDX-License-Identifier: Apache-2.0
"""SGLANG_TPU_MUSE_PP_PREFILL: Muse Spark PP prefill stages run their extend steps as one
JAX stage program (stage.py) per chunk size instead of the native decoder layers.

The model keeps the embedding, the final norm, the LM head and the PP hand-off; this op maps
the f32 residual stream of a stage's input to its output and updates the stage's KV pools in
place. Steps the program does not cover raise; nothing falls back to the native layers.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import torch

from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
from sglang_tpu.kv_pool import TpuSeqAlongLaneKVPool
from sglang_tpu.megakernels.muse_megakernel.prefill.pp.stage import (
    N_DENSE_WEIGHTS,
    N_STEP_ARGS,
    ROW_ALIGN,
    build_stage,
)

logger = logging.getLogger(__name__)

_OP_NS = "sglang_tpu_pallas"
# one stage per process (PP rank); the op implementation runs outside the traced region
_INSTANCE: list[MusePPStage] = []
_REGISTERED: list[bool] = []


@dataclass(frozen=True)
class PPStageWeights:
    """A stage's program weights (weights.convert_stage_weights), stacked over its layers."""

    layers: tuple[int, ...]
    # "fp4" (block-256 bf16 scales) or "fp8" (per-channel) experts, per stage layer
    kinds: tuple[str, ...]
    rope: torch.Tensor
    smalls: torch.Tensor
    wqkvg: torch.Tensor
    wo: torch.Tensor
    wpool: torch.Tensor
    wrouter: torch.Tensor
    wunpool: torch.Tensor
    # (w13, s13, w2, s2) per layer
    experts: tuple[torch.Tensor, ...]


class MusePPStage(torch.nn.Module):
    """The stage's converted weights and one compiled program per chunk row count."""

    def __init__(self, sw: PPStageWeights, global_layers: tuple[int, ...]) -> None:
        super().__init__()
        self.layers = sw.layers
        self.kinds = sw.kinds
        self.global_layers = global_layers
        # Buffers so the compiled forward lifts them as graph inputs.
        for name, t in (
            ("rope", sw.rope),
            ("smalls", sw.smalls),
            ("wqkvg", sw.wqkvg),
            ("wo", sw.wo),
            ("wpool", sw.wpool),
            ("wrouter", sw.wrouter),
            ("wunpool", sw.wunpool),
        ):
            self.register_buffer(f"w_{name}", t, persistent=False)
        for i, t in enumerate(sw.experts):
            self.register_buffer(f"expert_{i}", t, persistent=False)
        self.n_experts_refs = len(sw.experts)
        self._ops: dict[tuple[int, tuple[int, ...]], object] = {}

    @classmethod
    def from_model(cls, model) -> MusePPStage:
        from sglang.srt.runtime_context import get_disagg, get_exec, get_parallel
        from sglang_tpu.envs import envs as tpu_envs

        parallel = get_parallel()
        if parallel.tp_size != 1 or parallel.moe_ep_size != 1:
            raise NotImplementedError(
                "SGLANG_TPU_MUSE_PP_PREFILL: one stage per core (tp 1, ep 1), got "
                f"tp {parallel.tp_size} ep {parallel.moe_ep_size}"
            )
        if parallel.attn_dcp_size != 1:
            raise NotImplementedError(
                "SGLANG_TPU_MUSE_PP_PREFILL reads unstrided page tables"
            )
        kernel = get_exec().kernel
        backend = kernel.prefill_attention_backend or kernel.attention_backend
        if backend != "pallas_tpu_rpa_batched":
            raise NotImplementedError(
                "SGLANG_TPU_MUSE_PP_PREFILL runs batched RPA (pallas_tpu_rpa_batched), "
                f"got {backend}"
            )
        if not tpu_envs.SGLANG_TPU_USE_SEQ_ALONG_LANE_KV.get():
            raise NotImplementedError(
                "SGLANG_TPU_MUSE_PP_PREFILL reads SEQ_ALONG_LANE pools "
                "(SGLANG_TPU_USE_SEQ_ALONG_LANE_KV=1)"
            )
        if get_disagg().disaggregation_mode != "prefill":
            raise NotImplementedError(
                "SGLANG_TPU_MUSE_PP_PREFILL runs P/D prefill engines only (no decode steps)"
            )
        tokens = get_exec().graph.tpu_compile_tokens or ()
        bad = [t for t in tokens if t % ROW_ALIGN]
        if not tokens or bad:
            raise NotImplementedError(
                f"SGLANG_TPU_MUSE_PP_PREFILL: tpu_compile_tokens must be multiples of "
                f"{ROW_ALIGN}, got {bad}"
            )
        cfg = model.text_config
        global_layers = tuple(
            i for i, t in enumerate(cfg.layer_types) if t == "full_attention"
        )
        from sglang_tpu.megakernels.muse_megakernel.prefill.pp.weights import (
            convert_stage_weights,
        )

        sw = convert_stage_weights(model)
        torch.accelerator.synchronize()
        stage = cls(sw, global_layers)
        logger.info(
            "Muse PP prefill stage prepared: layers %d..%d, experts %s",
            sw.layers[0],
            sw.layers[-1],
            "/".join(sw.kinds),
        )
        _INSTANCE[:] = [stage]
        _register_op()
        return stage

    def handles(self, forward_batch, num_tokens: int) -> bool:
        mode = forward_batch.forward_mode
        if not mode.is_extend():
            return False
        if mode.is_mixed():
            raise NotImplementedError(
                f"the Muse PP prefill stage runs pure extend batches, got {mode}"
            )
        if num_tokens % ROW_ALIGN:
            raise ValueError(
                f"{num_tokens}-token extend step: the Muse PP prefill stage needs multiples "
                f"of {ROW_ALIGN} tokens (tpu_compile_tokens)"
            )
        return True

    def forward(
        self,
        *,
        stream: torch.Tensor,
        positions: torch.Tensor,
        capture_layers: tuple[int, ...] = (),
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """stream f32 [T, H] -> output stream f32 [T, H], plus bf16 [T, C * H] when capturing."""
        from sglang.srt.model_executor.forward_context import get_attn_backend
        from sglang_tpu.attention_pallas_rpa_batched import (
            TpuPallasRpaBatchedAttnBackend,
        )
        from sglang_tpu.megakernels.muse_megakernel.ops import _swa_tables

        backend = get_attn_backend()
        if not isinstance(backend, TpuPallasRpaBatchedAttnBackend):
            raise NotImplementedError(
                "the Muse PP prefill stage runs batched RPA (pallas_tpu_rpa_batched), got "
                f"{type(backend).__name__}"
            )
        md = backend.forward_metadata
        pool = backend.token_to_kv_pool
        kv = self._kv_operands(pool)
        weights = [
            self.w_rope,
            self.w_smalls,
            self.w_wqkvg,
            self.w_wo,
            self.w_wpool,
            self.w_wrouter,
            self.w_wunpool,
        ]
        experts = [self.get_buffer(f"expert_{i}") for i in range(self.n_experts_refs)]
        if capture_layers:
            return torch.ops.sglang_tpu_pallas.muse_pp_stage_capture(
                positions.to(torch.int32),
                md.kv_lens,
                md.cu_q_lens,
                md.distribution,
                md.page_indices,
                _swa_tables(md),
                stream.float(),
                weights,
                experts,
                kv,
                list(capture_layers),
            )
        return torch.ops.sglang_tpu_pallas.muse_pp_stage(
            positions.to(torch.int32),
            md.kv_lens,
            md.cu_q_lens,
            md.distribution,
            md.page_indices,
            _swa_tables(md),
            stream.float(),
            weights,
            experts,
            kv,
        )

    def _kv_operands(self, pool) -> list[torch.Tensor]:
        subpools = (
            (pool.full_kv_pool, pool.swa_kv_pool)
            if isinstance(pool, SWAKVPool)
            else (pool,)
        )
        for p in subpools:
            if (
                type(p) is not TpuSeqAlongLaneKVPool
                or p.store_dtype != torch.float8_e4m3fn
            ):
                raise NotImplementedError(
                    "the Muse PP prefill stage reads fp8 SEQ_ALONG_LANE pools, got "
                    f"{type(p).__name__} ({p.store_dtype})"
                )
        return [pool.get_fused_kv_buffer(layer) for layer in self.layers]

    def callable_for(self, rows: int, capture_layers: tuple[int, ...] = ()):
        key = (rows, tuple(capture_layers))
        if key not in self._ops:
            self._ops[key] = _build_callable(self, rows, key[1])
        return self._ops[key]


def _build_callable(
    stage: MusePPStage, rows: int, capture_layers: tuple[int, ...] = ()
):
    from sglang.srt.runtime_context import get_parallel
    from sglang_tpu.megakernels.muse_megakernel.ops import _export_program

    n = len(stage.layers)
    n_args = N_STEP_ARGS + N_DENSE_WEIGHTS + stage.n_experts_refs + n
    n_out = (2 if capture_layers else 1) + n
    cap_tag = (
        f"_c{'_'.join(str(layer) for layer in capture_layers)}"
        if capture_layers
        else ""
    )
    callable_ = _export_program(
        build_stage(stage.layers, stage.kinds, stage.global_layers, capture_layers),
        tp=1,
        n_args=n_args,
        kv0=n_args - n,
        n_out=n_out,
        tag=f"muse_pp_stage_l{stage.layers[0]}_{stage.layers[-1]}_r{rows}{cap_tag}",
        # One device per PP stage: the world group would ask for a pp-size mesh.
        process_group=get_parallel().tp_group.device_group,
    )
    logger.info(
        "Muse PP prefill stage program built: layers %d..%d rows %d capture=%s",
        stage.layers[0],
        stage.layers[-1],
        rows,
        capture_layers,
    )
    return callable_


def _register_op() -> None:
    if _REGISTERED:
        return

    @torch.library.custom_op(
        f"{_OP_NS}::muse_pp_stage", mutates_args=("kv",), device_types=["tpu"]
    )
    def op(
        pos: torch.Tensor,
        kv_lens: torch.Tensor,
        cu_q: torch.Tensor,
        dist: torch.Tensor,
        pf: torch.Tensor,
        psw: torch.Tensor,
        stream: torch.Tensor,
        weights: list[torch.Tensor],
        experts: list[torch.Tensor],
        kv: list[torch.Tensor],
    ) -> torch.Tensor:
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        callable_ = _INSTANCE[0].callable_for(stream.shape[0])
        with tpu_info_for_cpu_export():
            outs = callable_(
                pos, kv_lens, cu_q, dist, pf, psw, stream, *weights, *experts, *kv
            )
        return outs[0]

    @op.register_fake
    def _(pos, kv_lens, cu_q, dist, pf, psw, stream, weights, experts, kv):
        return stream.new_empty(stream.shape)

    @torch.library.custom_op(
        f"{_OP_NS}::muse_pp_stage_capture", mutates_args=("kv",), device_types=["tpu"]
    )
    def op_capture(
        pos: torch.Tensor,
        kv_lens: torch.Tensor,
        cu_q: torch.Tensor,
        dist: torch.Tensor,
        pf: torch.Tensor,
        psw: torch.Tensor,
        stream: torch.Tensor,
        weights: list[torch.Tensor],
        experts: list[torch.Tensor],
        kv: list[torch.Tensor],
        capture_layers: list[int],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        callable_ = _INSTANCE[0].callable_for(stream.shape[0], tuple(capture_layers))
        with tpu_info_for_cpu_export():
            outs = callable_(
                pos, kv_lens, cu_q, dist, pf, psw, stream, *weights, *experts, *kv
            )
        return outs[0], outs[1]

    @op_capture.register_fake
    def _(
        pos, kv_lens, cu_q, dist, pf, psw, stream, weights, experts, kv, capture_layers
    ):
        aux_shape = (stream.shape[0], len(capture_layers) * stream.shape[1])
        return stream.new_empty(stream.shape), stream.new_empty(
            aux_shape, dtype=torch.bfloat16
        )

    _REGISTERED.append(True)
