"""DFlash speculative-decoding TPU compile policy."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import msgspec
import torch
import torch.nn.functional as F

from sglang.srt.compilation.compiled_op import _contiguous_strides
from sglang.srt.configs.model_config import ModelConfig
from sglang.srt.layers.attention.base_attn_backend import AttentionBackend
from sglang.srt.layers.linear import LinearBase
from sglang.srt.model_executor.forward_batch_info import (
    CaptureHiddenMode,
    ForwardBatch,
    ForwardMode,
)
from sglang.srt.platforms import current_platform
from sglang.srt.runtime_context import get_disagg, get_spec
from sglang.srt.speculative.dflash_info import DFlashVerifyInput
from sglang.srt.speculative.dflash_utils import parse_dflash_draft_config
from sglang.srt.speculative.dflash_worker_v2 import DFlashWorkerV2
from sglang.srt.speculative.spec_info import SpecInput, SpecPaddingState
from sglang_tpu._logging import get_logger
from sglang_tpu.compilation.compiled_forward_shim import (
    _REAL_B_KEY,
    _REAL_Q_KEY,
    _restore_forward_batch_inputs,
)
from sglang_tpu.compilation.decoder_compile_policy import (
    DecoderTpuCompilePolicy,
)
from sglang_tpu.compilation.recompilation_checker import (
    install_recompilation_checker,
)
from sglang_tpu.compilation.spec_decode_compile_policy import (
    BaseSpecDecodeCompilePolicyMixin,
)
from sglang_tpu.dflash_utils_tpu import build_dflash_draft_block
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.experimental.speculative.spec_utils import spec_int_dtype

logger = get_logger(__name__)

# Neutral values for the padded sampling rows; their outputs are discarded.
_TEMPERATURE_FILL = 1.0
_TOP_K_FILL = 1
_TOP_P_FILL = 1.0


class _DFlashVerifyPadding(msgspec.Struct, frozen=True):
    """Logical tensors saved while a verify batch runs on padded rows."""

    state: SpecPaddingState
    batch: Any
    verify_input: SpecInput
    seq_lens: torch.Tensor
    temperatures: torch.Tensor | None
    top_ks: torch.Tensor | None
    top_ps: torch.Tensor | None


def _pad_rows(tensor: torch.Tensor, pad_rows: int, fill: float) -> torch.Tensor:
    """Append filler requests to a per-request tensor."""
    pad_spec = [0, 0] * (tensor.dim() - 1) + [0, pad_rows]
    return F.pad(tensor, pad_spec, value=fill)


def _kv_appender_specialization_key(
    *,
    target_hidden: torch.Tensor,
    cache_loc: torch.Tensor,
    positions: torch.Tensor,
    cache_loc_2d: torch.Tensor | None,
    commit_lens: torch.Tensor | None,
    pack_tokens: torch.Tensor | None = None,
    accept_variant: str | None = None,
    accept_inputs: tuple[torch.Tensor, ...] | None = None,
    row_index: torch.Tensor | None = None,
) -> tuple[object, ...]:
    """Key direct-compile artifacts on input shapes and the verify/extend split
    (and on the packed-result tokens, only when a caller passes them; and on the
    fused accept's static variant and its inputs, only when a caller passes them:
    SGLANG_TPU_DSV41_ACCEPT_IN_WRITER)."""
    key = tuple(
        None if t is None else (tuple(t.shape), t.dtype)
        for t in (target_hidden, cache_loc, positions, cache_loc_2d, commit_lens)
    )
    if pack_tokens is not None:
        key = key + (("pack_tokens", tuple(pack_tokens.shape), pack_tokens.dtype),)
    if row_index is not None:
        # SGLANG_TPU_DSV41_FOLDED_ROWS_IN_WRITER: the extend writer's gather index.
        key = key + (("row_index", tuple(row_index.shape), row_index.dtype),)
    if accept_variant is None:
        return key
    return key + (
        (
            "accept",
            accept_variant,
            tuple((tuple(t.shape), t.dtype) for t in accept_inputs),
        ),
    )


def canonical_accept_inputs(
    accept_inputs: tuple[torch.Tensor, ...],
) -> tuple[torch.Tensor, ...]:
    """The fused accept inputs' layout contract (SGLANG_TPU_DSV41_ACCEPT_IN_WRITER):
    every input a tensor with contiguous strides at storage offset 0, compiled_op's
    canonical form (_canonical_tensor), which the standalone accept op got from
    its wrapper and the writer's direct_compile call does not apply. A canonical
    input passes as is (the same tuple when all are); any other is cloned
    contiguous, as compiled_op clones it."""
    out = None
    for i, t in enumerate(accept_inputs):
        if not isinstance(t, torch.Tensor):
            raise ValueError(f"fused accept input {i} is {type(t).__name__}")
        # torch.Size hashes and compares as the tuple: one cache entry per shape.
        if t.storage_offset() == 0 and t.stride() == _contiguous_strides(t.shape):
            continue
        if out is None:
            out = list(accept_inputs)
        out[i] = t.clone(memory_format=torch.contiguous_format)
    return accept_inputs if out is None else tuple(out)


def _block_embedder_specialization_key(
    *, block_ids: torch.Tensor
) -> tuple[object, ...]:
    """Key block-embedder artifacts on the padded [bs, block_size] input shape."""
    return (tuple(block_ids.shape), block_ids.dtype)


def _draft_block_specialization_key(**tensors: torch.Tensor) -> tuple[object, ...]:
    """Key fused draft-block artifacts on every input's shape and dtype."""
    return tuple((name, tuple(t.shape), t.dtype) for name, t in sorted(tensors.items()))


class DFlashSpecDecodeCompilePolicyMixin(BaseSpecDecodeCompilePolicyMixin):
    """DFlash speculative decoding compile policy mixin."""

    # Prefixes the draft precompile progress labels; DSpark reuses these stages.
    algo_label = "DFLASH"
    # Set by a block spec worker that packs its result (packed_result.py) before
    # the draft precompiles: the verify KV append then warms with pack_tokens.
    pack_result_d2h = False

    def __init__(self, **kwargs: object) -> None:
        super().__init__(**kwargs)
        if not self.draft_token_num:
            self.draft_token_num = self._infer_dflash_block_size()
        self.dflash_hidden_size = self._infer_dflash_hidden_size()
        self.dflash_target_hidden_size = self._infer_dflash_target_hidden_size()
        self._dflash_worker: DFlashWorkerV2 | None = None
        self._compiled_kv_appender: Callable[..., torch.Tensor | None] | None = None
        # The appender's direct_compile CompiledFunction (None under dynamo).
        self.kv_appender_program: Any = None
        self._compiled_block_embedder: Callable[..., torch.Tensor] | None = None
        self._compiled_draft_block: Callable[..., tuple] | None = None

    def _infer_dflash_block_size(self) -> int:
        """Infer DFlash block size from the spec config or the draft config."""
        spec = get_spec()
        if spec.speculative_num_draft_tokens is not None:
            return int(spec.speculative_num_draft_tokens)
        if spec.speculative_draft_model_path:
            try:
                draft_model_config = ModelConfig.from_server_args(
                    self.model_runner.server_args,
                    model_path=spec.speculative_draft_model_path,
                    model_revision=spec.speculative_draft_model_revision,
                    is_draft_model=True,
                )
                dflash_cfg = parse_dflash_draft_config(
                    draft_hf_config=draft_model_config.hf_config
                )
                block_size = dflash_cfg.resolve_block_size(default=16)
                if block_size is not None:
                    return int(block_size)
            except (ValueError, KeyError, AttributeError, RuntimeError) as e:
                logger.warning(
                    "Failed to infer DFlash block_size in compile policy: %s; defaulting to 16.",
                    e,
                )
        return 16

    def _infer_dflash_hidden_size(self) -> int:
        """Derive hidden size for draft worker input embeddings."""
        if not self.is_draft_worker:
            return 0
        return int(self.model_runner.model_config.hidden_size)

    def _infer_dflash_target_hidden_size(self) -> int:
        """Infer target hidden dimension for DFlash project_target_hidden."""
        model = self.model_runner.model
        from sglang.srt.models.deepseek_v4_dspark import DeepseekV4ForCausalLMDSpark

        if isinstance(model, DeepseekV4ForCausalLMDSpark):
            # Its stage-0 main_proj takes the concatenated target aux hidden.
            return int(model.stages[0].main_proj.input_size)
        fc = getattr(model, "fc", None)
        if fc is not None:
            # LinearBase (row-parallel included) reports the full input width.
            return int(fc.input_size if isinstance(fc, LinearBase) else fc.in_features)
        return self.dflash_hidden_size or 1

    def install(self) -> bool:
        if self.is_draft_worker:
            self._rewrite_draft_layers()
        return super().install()

    def _rewrite_draft_layers(self) -> None:
        """Swap draft layers for their TPU decode variants before the forward is traced."""
        from sglang.srt.environ import envs
        from sglang.srt.runtime_context import get_parallel

        # The TPU KV appender projects target hidden states outside draft_tp_context,
        # so a row/column-parallel fc would reduce or gather over the wrong group under
        # DP attention.
        if get_parallel().attn_dp_enabled:
            for flag in (
                envs.SGLANG_DFLASH_ROW_PARALLEL_FC,
                envs.SGLANG_DFLASH_COLUMN_PARALLEL_FC,
            ):
                if flag.get():
                    raise NotImplementedError(
                        f"{flag.name} is not supported with DP attention on TPU"
                    )
        model = self.model_runner.model
        if tpu_envs.SGLANG_TPU_DFLASH_FP8_DRAFT.get():
            from sglang_tpu.fp8_weight_linear import (
                install_fp8_linears,
                install_fp8_plain_linears,
            )

            num_fp8 = install_fp8_linears(model)
            num_fp8 += install_fp8_plain_linears(model, ("kernel_projection",))
            logger.info(
                "[spec compile policy] DFLASH draft: %d linears as fp8 weight-only.",
                num_fp8,
            )
        from sglang.srt.runtime_context import get_parallel
        from sglang_tpu.twoshot_all_reduce import install_twoshot_all_reduce

        logger.info(
            "[spec compile policy] DFLASH draft: %d two-shot all-reduces.",
            install_twoshot_all_reduce(
                model,
                ("o_proj", "down_proj"),
                world_size=get_parallel().world_group.world_size,
            ),
        )

    def _ensure_kv_appender(self, dflash_worker: DFlashWorkerV2 | None = None) -> None:
        """Initialize, compile and install the draft KV appender on the worker."""
        if dflash_worker is None:
            raise ValueError("DFlash worker cannot be None")
        self._dflash_worker = dflash_worker
        if self._compiled_kv_appender is None:
            self._compiled_kv_appender = self._compile_kv_appender(
                dflash_worker.append_target_hidden_to_draft_kv_by_loc_tpu
            )
        dflash_worker.append_target_hidden_to_draft_kv_by_loc_tpu = (
            self.append_target_hidden_to_draft_kv_by_loc_tpu
        )

    def _compile_kv_appender(
        self, fn: Callable[..., torch.Tensor | None]
    ) -> Callable[..., torch.Tensor | None]:
        """Compile the draft KV appender through this policy's active tracer.

        The appender reads draft attention weights and writes the draft KV pool,
        which are exactly the two tensor sources direct_compile lifts for us.
        """
        fn = torch.no_grad()(fn)
        if self.tracer == "direct":
            from sglang_tpu.compilation.direct_compile import (
                direct_compile,
            )
            from sglang_tpu.envs import envs as tpu_envs

            options = dict(
                model=self.model_runner.model,
                model_extra_tensor_attrs=self.get_model_extra_tensor_attrs(),
                kv_pool=self.model_runner.token_to_kv_pool,
                prune_unused_inputs=(
                    tpu_envs.SGLANG_TPU_DFLASH_KV_APPENDER_PRUNE_INPUTS.get()
                ),
            )
            from sglang_tpu.twoshot_all_reduce import rank_input_enabled

            if not rank_input_enabled():
                compiled = direct_compile(
                    fn, specialization_key=_kv_appender_specialization_key, **options
                )
                self.kv_appender_program = compiled
                return compiled
            return self._compile_kv_appender_with_rank_inputs(
                fn, direct_compile, options
            )
        return torch.compile(
            fn,
            backend=self.backend or current_platform.get_compile_backend(),
            dynamic=self.dynamic,
        )

    def _compile_kv_appender_with_rank_inputs(self, fn, direct_compile, options):
        """SGLANG_TPU_DSV41_TWOSHOT_RANK_INPUT: the appender's projection may reach
        the two-shot all-reduce (SGLANG_DFLASH_ROW_PARALLEL_FC), whose rank-input op
        reads dp_attention's attention-TP rank tensor. Pass the rank tensors as
        explicit program inputs and bind them while tracing, as the decode policy
        does; a bare trace would capture the eager tensor as a constant the program
        is never given. Env off: the appender compiles exactly as before."""
        from sglang_tpu.compilation.attention_rank_inputs import (
            get_attention_rank_tensors,
            use_attention_rank_tensors,
        )

        def traced(*, attention_rank_tensors, **kwargs):
            with use_attention_rank_tensors(attention_rank_tensors):
                return fn(**kwargs)

        def key(*, attention_rank_tensors, **kwargs):
            return _kv_appender_specialization_key(**kwargs)

        compiled = direct_compile(traced, specialization_key=key, **options)
        self.kv_appender_program = compiled
        device = torch.device(self.model_runner.device)

        def call(**kwargs):
            return compiled(
                attention_rank_tensors=get_attention_rank_tensors(device), **kwargs
            )

        return call

    def should_defer_verify_output_unpadding(
        self, batch: Any, verify_input: Any
    ) -> bool:
        """Keep target verify outputs padded so accept runs on bucket shapes."""
        # IDLE never reaches verify: DFlashWorkerV2.forward_batch_generation
        # short-circuits it, so there is no DP-peer case to cover here.
        return not batch.forward_mode.is_idle()

    def prepare_spec_verify(
        self, batch: Any, verify_input: Any, next_token_logits: torch.Tensor
    ) -> _DFlashVerifyPadding | None:
        """Widen the per-request verify inputs to match the padded logits."""
        state = verify_input.padding_state
        if state is None or not verify_input.keep_outputs_padded:
            return None
        if state.physical_num_tokens == state.logical_num_tokens:
            return None
        rows = int(next_token_logits.shape[0])
        if rows == state.logical_num_tokens:
            # Something already restored the outputs before we got here.
            verify_input.keep_outputs_padded = False
            return None
        if rows != state.physical_num_tokens:
            raise ValueError(
                "Deferred DFLASH verify logits do not match the recorded padding: "
                f"state={state}, logits rows={rows}."
            )

        sampling_info = batch.sampling_info
        padding = _DFlashVerifyPadding(
            state=state,
            batch=batch,
            verify_input=verify_input,
            seq_lens=batch.seq_lens,
            temperatures=None if sampling_info is None else sampling_info.temperatures,
            top_ks=None if sampling_info is None else sampling_info.top_ks,
            top_ps=None if sampling_info is None else sampling_info.top_ps,
        )
        pad_rows = state.physical_batch_size - state.logical_batch_size
        # draft_token is not read after the forward, so it stays logical.
        batch.seq_lens = _pad_rows(batch.seq_lens, pad_rows, 0)
        if sampling_info is not None:
            sampling_info.temperatures = _pad_rows(
                sampling_info.temperatures, pad_rows, _TEMPERATURE_FILL
            )
            sampling_info.top_ks = _pad_rows(
                sampling_info.top_ks, pad_rows, _TOP_K_FILL
            )
            sampling_info.top_ps = _pad_rows(
                sampling_info.top_ps, pad_rows, _TOP_P_FILL
            )
        return padding

    def finalize_dflash_verify(
        self,
        padding: _DFlashVerifyPadding,
        results: tuple[Any, ...],
        logits_output: Any,
    ) -> tuple[Any, ...]:
        """Restore the logical verify inputs and trim every deferred output.

        The token-dim trim is done here off padding_state rather than left to
        finalize_forward_batch: that path keys off the _tpu_real_q stamp, which
        only exists when prepare_forward_batch ran, and the padded rows are fatal
        downstream (a later view folds them into the feature dim).
        """
        batch = padding.batch
        batch.seq_lens = padding.seq_lens
        sampling_info = batch.sampling_info
        if sampling_info is not None:
            sampling_info.temperatures = padding.temperatures
            sampling_info.top_ks = padding.top_ks
            sampling_info.top_ps = padding.top_ps
        padding.verify_input.keep_outputs_padded = False

        num_tokens = padding.state.logical_num_tokens
        for field in ("next_token_logits", "hidden_states"):
            value = getattr(logits_output, field, None)
            if isinstance(value, torch.Tensor) and value.shape[0] > num_tokens:
                setattr(logits_output, field, value[:num_tokens])

        logical_bs = padding.state.logical_batch_size
        return tuple(t[:logical_bs] if t is not None else None for t in results)

    def finalize_forward_batch(self, outputs: Any, forward_batch: ForwardBatch) -> Any:
        """Skip the output trim while a deferred verify still needs padded rows."""
        spec_info = forward_batch.spec_info
        if (
            forward_batch.forward_mode.is_target_verify()
            and spec_info is not None
            and spec_info.keep_outputs_padded
        ):
            # Inputs are restored even when outputs stay padded; the worker calls
            # back here once accept is done.
            real_q = getattr(forward_batch, _REAL_Q_KEY, None)
            real_b = getattr(forward_batch, _REAL_B_KEY, None)
            if real_q is not None and real_b is not None:
                _restore_forward_batch_inputs(forward_batch, real_q, real_b)
            return outputs
        return super().finalize_forward_batch(outputs, forward_batch)

    def _ensure_block_embedder(
        self, dflash_worker: DFlashWorkerV2 | None = None
    ) -> None:
        """Compile and install the drafted-block embedder on the worker.

        Run eager, the vocab-parallel mask fans out into a dozen separately
        dispatched kernels plus a standalone all-reduce; compiling collapses them
        into one launch. The seam is an attribute on the worker, never on the
        embedding module itself -- the target's own forward traces that module
        inline, and a CompiledFunction there would launch mid-trace.
        """
        if dflash_worker is None:
            raise ValueError("DFlash worker cannot be None")
        self._dflash_worker = dflash_worker
        if self._compiled_block_embedder is None:
            self._compiled_block_embedder = self._compile_block_embedder(
                dflash_worker.embed_draft_block_ids,
                embed_module=dflash_worker.ensure_embed_module(),
            )
        dflash_worker.embed_draft_block_ids = self._compiled_block_embedder

    def _ensure_fused_draft_block(self, dflash_worker: DFlashWorkerV2) -> bool:
        """Compile and install the one-program draft-block prep when enabled.

        Built on the class's own embed method, not the compiled embedder installed on
        the worker, so the lookup is traced into the same program.
        """
        if dflash_worker._full_embed_gpu is not None:
            return False
        if self._compiled_draft_block is None:
            embed = type(dflash_worker).embed_draft_block_ids.__get__(dflash_worker)
            mask_token_id = int(dflash_worker._mask_token_id)
            block_size = int(self.draft_token_num)

            def prepare(
                *,
                bonus_tokens,
                prefix_lens,
                candidates,
                committed_lens,
                block_pos_offsets,
            ):
                return build_dflash_draft_block(
                    embed=embed,
                    bonus_tokens=bonus_tokens,
                    prefix_lens=prefix_lens,
                    candidates=candidates,
                    committed_lens=committed_lens,
                    block_pos_offsets=block_pos_offsets,
                    mask_token_id=mask_token_id,
                    block_size=block_size,
                )

            self._compiled_draft_block = self._compile_draft_block(
                prepare, embed_module=dflash_worker.ensure_embed_module()
            )
        dflash_worker.prepare_draft_block_fused = self._prepare_draft_block_fused
        return True

    def _compile_draft_block(
        self,
        fn: Callable[..., tuple[torch.Tensor, ...]],
        *,
        embed_module: torch.nn.Module,
    ) -> Callable[..., tuple[torch.Tensor, ...]]:
        fn = torch.no_grad()(fn)
        if self.tracer == "direct":
            from sglang_tpu.compilation.direct_compile import (
                direct_compile,
            )

            return direct_compile(
                fn,
                specialization_key=_draft_block_specialization_key,
                model=embed_module,
            )
        return torch.compile(
            fn,
            backend=self.backend or current_platform.get_compile_backend(),
            dynamic=self.dynamic,
        )

    def _prepare_draft_block_fused(
        self,
        *,
        bonus_tokens: torch.Tensor,
        prefix_lens: torch.Tensor,
        candidates: torch.Tensor,
        committed_lens: torch.Tensor,
        block_pos_offsets: torch.Tensor,
        bs: int,
    ) -> tuple[torch.Tensor, ...] | None:
        """Run the fused prep when the live batch fills its bucket; else defer."""
        if self.b_bucketer is None or int(self.b_bucketer.next_bucket(bs)) != bs:
            return None
        # Fixed dtypes: warmup compiled exactly these, and guard skipping after warmup
        # would not catch a dtype change.
        return self._compiled_draft_block(
            bonus_tokens=bonus_tokens.to(torch.long),
            prefix_lens=prefix_lens.to(torch.long),
            candidates=candidates.to(torch.long),
            committed_lens=committed_lens.to(torch.long),
            block_pos_offsets=block_pos_offsets,
        )

    def _compile_block_embedder(
        self, fn: Callable[..., torch.Tensor], *, embed_module: torch.nn.Module
    ) -> Callable[..., torch.Tensor]:
        """Compile the block embedder against the embedding module's own weight."""
        if not isinstance(embed_module.weight, torch.nn.Parameter):
            raise TypeError(
                "DFLASH block embedder requires embed_module.weight to be a Parameter "
                f"so direct_compile can lift it; got {type(embed_module.weight)}."
            )
        fn = torch.no_grad()(fn)
        if self.tracer == "direct":
            from sglang_tpu.compilation.direct_compile import (
                direct_compile,
            )

            return direct_compile(
                fn,
                specialization_key=_block_embedder_specialization_key,
                model=embed_module,
            )
        return torch.compile(
            fn,
            backend=self.backend or current_platform.get_compile_backend(),
            dynamic=self.dynamic,
        )

    def pad_append_target_hidden_tpu(
        self,
        *,
        target_hidden: torch.Tensor,
        cache_loc: torch.Tensor,
        positions: torch.Tensor,
        cache_loc_2d: torch.Tensor | None = None,
        commit_lens: torch.Tensor | None = None,
        pack_tokens: torch.Tensor | None = None,
        accept_inputs: tuple[torch.Tensor, ...] | None = None,
        row_index: torch.Tensor | None = None,
    ) -> (
        tuple[
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor | None,
            torch.Tensor | None,
        ]
        | tuple[
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
        ]
        | tuple[
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            None,
            tuple[torch.Tensor, ...],
        ]
        | None
    ):
        """Pad inputs to static compile bucket sizes for TPU draft KV materialization.

        Args:
          target_hidden: Context features [total_tokens, in_features] from target model.
          cache_loc: 1D cache slot locations [total_tokens].
          positions: Token position IDs [total_tokens].
          cache_loc_2d: 2D cache slots [bs, block_size] during verify; None during prefill/extend.
          commit_lens: Accept token counts [bs] during verify; None during prefill/extend.
          pack_tokens: Verify only, optional: accept tokens [bs, block_size] the
            writer packs with commit_lens (SGLANG_TPU_DSV41_PACKED_RESULT_D2H).
          accept_inputs: Verify only, optional: the fused accept's inputs
            (SGLANG_TPU_DSV41_ACCEPT_IN_WRITER), in place of commit_lens and
            pack_tokens, which the writer computes. The rows are then already a
            bucket (bs from cache_loc_2d): nothing is padded, commit_lens stays
            None, and the inputs come back canonical (canonical_accept_inputs)
            in place of pack_tokens.
          row_index: Extend only, optional: the rows of target_hidden the writer
            gathers first (SGLANG_TPU_DSV41_FOLDED_ROWS_IN_WRITER), one per row.
            Padded like positions, with the indices of the zero rows padding
            appends: the gathered rows equal gathering, then padding.

        Returns:
          Tuple of padded (target_hidden, cache_loc, positions, cache_loc_2d, commit_lens),
          with padded pack_tokens (or row_index) appended when given; with accept_inputs,
          (target_hidden, cache_loc, positions, cache_loc_2d, None, canonical
          accept inputs); or None if inputs are empty (no-op).

        Examples:
          Prefill / Extend (pad by token bucket, e.g. next bucket = 4096):
            Inputs:
              target_hidden=(3605, 14400), cache_loc=(3605,), positions=(3605,),
              cache_loc_2d=None, commit_lens=None
            Outputs:
              target_hidden=(4096, 14400), cache_loc=(4096,), positions=(4096,),
              cache_loc_2d=None, commit_lens=None

          Verify / Decode (pad by batch size bucket, e.g. bs=1 -> pad_bs=4, block_size=10):
            Inputs:
              target_hidden=(10, 14400), cache_loc=(10,), positions=(10,),
              cache_loc_2d=(1, 10), commit_lens=(1,)
            Outputs:
              target_hidden=(40, 14400), cache_loc=(40,), positions=(40,),
              cache_loc_2d=(4, 10), commit_lens=(4,)
        """
        # Device/dtype normalization happens inside the compiled appender.
        if row_index is not None and (
            cache_loc_2d is not None or accept_inputs is not None
        ):
            raise ValueError("DFLASH row_index gathers extend rows only.")
        if accept_inputs is not None:
            if (
                cache_loc_2d is None
                or commit_lens is not None
                or pack_tokens is not None
            ):
                raise ValueError(
                    "DFLASH accept_inputs need cache_loc_2d and replace commit_lens "
                    "and pack_tokens."
                )
            bs = int(cache_loc_2d.shape[0])
            pad_bs = (
                self.b_bucketer.next_bucket(bs) if self.b_bucketer is not None else bs
            )
            if bs == 0 or pad_bs != bs:
                raise ValueError(
                    f"DFLASH fused accept rows must be a batch bucket: bs={bs}, "
                    f"bucket={pad_bs}."
                )
            return (
                target_hidden,
                cache_loc,
                positions,
                cache_loc_2d,
                None,
                canonical_accept_inputs(accept_inputs),
            )
        if cache_loc_2d is not None:
            if commit_lens is None:
                raise ValueError("DFLASH cache_loc_2d requires commit_lens.")
            bs = int(commit_lens.shape[0])
            if int(cache_loc_2d.shape[0]) != bs:
                raise ValueError(
                    "DFLASH cache_loc_2d batch size mismatch: "
                    f"cache_loc_2d={tuple(cache_loc_2d.shape)}, commit_lens={tuple(commit_lens.shape)}."
                )
            if bs == 0:
                return None
            block_size = int(cache_loc_2d.shape[1])
            if pack_tokens is not None and (
                pack_tokens.dim() != 2 or tuple(pack_tokens.shape) != (bs, block_size)
            ):
                raise ValueError(
                    "DFLASH pack_tokens must be [bs, block_size]: "
                    f"pack_tokens={tuple(pack_tokens.shape)}, cache_loc_2d={tuple(cache_loc_2d.shape)}."
                )
            pad_bs = (
                self.b_bucketer.next_bucket(bs) if self.b_bucketer is not None else bs
            )
            if pad_bs > bs:
                pad_rows = pad_bs - bs
                cache_loc_2d = torch.nn.functional.pad(
                    cache_loc_2d, (0, 0, 0, pad_rows)
                )
                commit_lens = torch.nn.functional.pad(commit_lens, (0, pad_rows))
                if pack_tokens is not None:
                    pack_tokens = torch.nn.functional.pad(
                        pack_tokens, (0, 0, 0, pad_rows)
                    )
                target_hidden = torch.nn.functional.pad(
                    target_hidden, (0, 0, 0, pad_rows * block_size)
                )
                positions = torch.nn.functional.pad(
                    positions, (0, pad_rows * block_size)
                )
                cache_loc = torch.nn.functional.pad(
                    cache_loc, (0, pad_rows * block_size)
                )
            padded = (target_hidden, cache_loc, positions, cache_loc_2d, commit_lens)
            return padded if pack_tokens is None else (*padded, pack_tokens)

        if pack_tokens is not None:
            raise ValueError("DFLASH pack_tokens requires cache_loc_2d (verify).")
        num_tokens = int(target_hidden.shape[0])
        if num_tokens == 0:
            return None
        pad_num_tokens = (
            self.t_bucketer.next_bucket(num_tokens)
            if self.t_bucketer is not None
            else num_tokens
        )
        if row_index is not None and tuple(row_index.shape) != (num_tokens,):
            raise ValueError(
                "DFLASH row_index must be [total_tokens]: "
                f"row_index={tuple(row_index.shape)}, target_hidden={tuple(target_hidden.shape)}."
            )
        if pad_num_tokens > num_tokens:
            pad_count = pad_num_tokens - num_tokens
            target_hidden = torch.nn.functional.pad(target_hidden, (0, 0, 0, pad_count))
            positions = torch.nn.functional.pad(positions, (0, pad_count))
            cache_loc = torch.nn.functional.pad(cache_loc, (0, pad_count))
            if row_index is not None:
                # The padded rows gather the zero rows just appended.
                row_index = torch.cat(
                    (
                        row_index,
                        torch.arange(
                            num_tokens,
                            pad_num_tokens,
                            dtype=row_index.dtype,
                            device=row_index.device,
                        ),
                    )
                )
        if row_index is not None:
            return target_hidden, cache_loc, positions, None, None, row_index
        return target_hidden, cache_loc, positions, None, None

    def append_target_hidden_to_draft_kv_by_loc_tpu(
        self,
        *,
        target_hidden: torch.Tensor,
        cache_loc: torch.Tensor,
        positions: torch.Tensor,
        cache_loc_2d: torch.Tensor | None = None,
        commit_lens: torch.Tensor | None = None,
        pack_tokens: torch.Tensor | None = None,
        accept_variant: str | None = None,
        accept_inputs: tuple[torch.Tensor, ...] | None = None,
        row_index: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, ...] | None:
        """Pad inputs and execute compiled draft KV materialization on TPU.

        Returns what the compiled writer returns, None when there is nothing to write.
        pack_tokens (and accept_variant / accept_inputs) reach the writer only
        when given, so callers without them keep the call structure (and
        compiled program) they always had.
        """
        if (accept_variant is None) != (accept_inputs is None):
            raise ValueError("DFLASH accept_variant and accept_inputs go together.")
        fused = {} if accept_inputs is None else {"accept_inputs": tuple(accept_inputs)}
        gather = {} if row_index is None else {"row_index": row_index}
        padded = self.pad_append_target_hidden_tpu(
            target_hidden=target_hidden,
            cache_loc=cache_loc,
            positions=positions,
            cache_loc_2d=cache_loc_2d,
            commit_lens=commit_lens,
            pack_tokens=pack_tokens,
            **fused,
            **gather,
        )
        if padded is None:
            return None
        (
            target_hidden,
            cache_loc,
            positions,
            cache_loc_2d,
            commit_lens,
        ) = padded[:5]
        extra = {} if pack_tokens is None else {"pack_tokens": padded[5]}
        if row_index is not None:
            # SGLANG_TPU_DSV41_FOLDED_ROWS_IN_WRITER: the padded gather index.
            extra = {"row_index": padded[5]}
        elif fused:
            # Keywords after the writer's own, variant first: one structure; the
            # inputs canonical (the layout contract), as padding returned them.
            extra = {"accept_variant": accept_variant, "accept_inputs": padded[5]}

        with torch.no_grad():
            if self._compiled_kv_appender is None:
                raise RuntimeError("DFLASH draft KV appender is not compiled.")
            return self._compiled_kv_appender(
                target_hidden=target_hidden,
                cache_loc=cache_loc,
                positions=positions,
                cache_loc_2d=cache_loc_2d,
                commit_lens=commit_lens,
                **extra,
            )

    def make_null_spec_info(self) -> DFlashVerifyInput:
        """Create null DFlash verify input metadata for compilation.

        Returns:
          DFlashVerifyInput with CaptureHiddenMode.NULL.
        """
        return DFlashVerifyInput(
            draft_token=torch.empty(
                0, device=self.model_runner.device, dtype=torch.int64
            ),
            positions=torch.empty(
                0, device=self.model_runner.device, dtype=torch.int64
            ),
            draft_token_num=self.draft_token_num,
            capture_hidden_mode=CaptureHiddenMode.NULL,
        )

    def make_verify_spec_info(self) -> DFlashVerifyInput:
        """Create dummy DFlash verify input metadata for TARGET_VERIFY compilation.

        Returns:
          DFlashVerifyInput with CaptureHiddenMode.FULL.
        """
        return DFlashVerifyInput(
            draft_token=torch.empty(
                0, device=self.model_runner.device, dtype=torch.int64
            ),
            positions=torch.empty(
                0, device=self.model_runner.device, dtype=torch.int64
            ),
            draft_token_num=self.draft_token_num,
            capture_hidden_mode=CaptureHiddenMode.FULL,
        )

    def _make_dummy_forward_batch(
        self,
        num_tokens: int,
        bs: int,
        mode: ForwardMode,
        *,
        capture_hidden_mode: CaptureHiddenMode = CaptureHiddenMode.NULL,
        spec_info: DFlashVerifyInput | None = None,
    ) -> ForwardBatch:
        batch = super()._make_dummy_forward_batch(
            num_tokens=num_tokens,
            bs=bs,
            mode=mode,
            capture_hidden_mode=capture_hidden_mode,
            spec_info=spec_info,
        )
        if self.is_draft_worker:
            device = self.model_runner.device
            hidden_size = self.dflash_hidden_size or 1
            batch.input_embeds = torch.zeros(
                (num_tokens, hidden_size),
                dtype=self.model_runner.dtype,
                device=device,
            )
            tokens_per_req = self._dummy_tokens_per_req(mode, spec_info)
            batch.extend_num_tokens = bs * tokens_per_req
            batch.extend_seq_lens = torch.full(
                (bs,), tokens_per_req, dtype=torch.int32, device=device
            )
            batch.extend_prefix_lens = torch.zeros(
                (bs,), dtype=torch.int32, device=device
            )
            batch.extend_seq_lens_cpu = [tokens_per_req] * bs
            batch.extend_prefix_lens_cpu = [0] * bs
            # The live draft batch sets only the local field; direct_compile pins
            # each input's type at trace time.
            batch.global_num_token_non_padded = None
        return batch

    def precompile_draft(
        self,
        draft_attn_backend: AttentionBackend | None = None,
        draft_extend_attn_backend: AttentionBackend | None = None,
        fused_draft_forward: Callable[[ForwardBatch], object] | None = None,
        dflash_worker: DFlashWorkerV2 | None = None,
    ) -> None:
        """Compile draft-model forward passes during server warmup."""
        del draft_extend_attn_backend, fused_draft_forward
        if not self.is_draft_worker or self.b_bucketer is None:
            return
        if dflash_worker is None:
            raise ValueError("DFlash worker cannot be None")
        overall = time.perf_counter()
        if get_disagg().disaggregation_mode != "prefill":
            self._precompile_draft_verify(draft_attn_backend)
            # A prefill-only engine never builds a draft block.
            self._precompile_fused_draft_block(dflash_worker)
        self._precompile_append_target_hidden_to_draft_kv_by_loc_tpu(dflash_worker)
        self._precompile_embed_draft_block_ids(dflash_worker)
        logger.info(
            "[spec compile policy] DFLASH DRAFT precompile done in %.1fs.",
            time.perf_counter() - overall,
        )
        # Include draft warmup in the shared target/draft baseline. Later TPU
        # speculative-op and KV-offload warmup refresh it when they finish.
        install_recompilation_checker(
            policies=(self,),
            model_label=f"draft {type(self.model_runner.model).__name__}",
        )

    def _precompile_append_target_hidden_to_draft_kv_by_loc_tpu(
        self, dflash_worker: DFlashWorkerV2
    ) -> None:
        """Warm up DFlash draft KV append across token buckets and batch size buckets."""
        self._ensure_kv_appender(dflash_worker)
        disagg_mode = get_disagg().disaggregation_mode
        if disagg_mode != "prefill":
            self._precompile_draft_append_kv_verify()
        if disagg_mode != "decode":
            self._precompile_draft_append_kv_extend()

    @torch.no_grad()
    def _precompile_embed_draft_block_ids(self, dflash_worker: DFlashWorkerV2) -> None:
        """Compile the drafted-block embedder across batch size buckets."""
        # Dynamo guards the caller's grad mode before entering the compiled
        # no_grad wrapper, so warmup must match the scheduler's no_grad context.
        self._ensure_block_embedder(dflash_worker)
        if self.b_bucketer is None:
            raise ValueError(
                "b_bucketer must be initialized before precompiling block embed."
            )
        bs_buckets = list(self.b_bucketer.buckets)
        draft_token_num = self.draft_token_num
        device = self.model_runner.device
        logger.info(
            "[spec compile policy] DFLASH DRAFT BLOCK EMBED: %d shapes (bs=%s, draft_token_num=%d)",
            len(bs_buckets),
            bs_buckets,
            draft_token_num,
        )

        def run(bs: int) -> str:
            # direct_compile does not normalize call structure, so this must match
            # the serving call exactly: keyword arg, long dtype, [bs, block_size].
            block_ids = torch.zeros(
                (bs, draft_token_num), dtype=torch.long, device=device
            )
            dflash_worker.embed_draft_block_ids(block_ids=block_ids)
            return f"bs={bs}"

        self._precompile_shapes("DFLASH DRAFT BLOCK EMBED", bs_buckets, run)

    @torch.no_grad()
    def _precompile_fused_draft_block(self, dflash_worker: DFlashWorkerV2) -> None:
        """Compile the fused draft-block prep across batch size buckets."""
        if not self._ensure_fused_draft_block(dflash_worker):
            return
        block_size = int(self.draft_token_num)
        device = self.model_runner.device

        def run(bs: int) -> str:
            # Must match the serving call exactly: keyword args, long dtypes.
            long = dict(dtype=torch.long, device=device)
            self._compiled_draft_block(
                bonus_tokens=torch.zeros((bs,), **long),
                prefix_lens=torch.full((bs,), block_size, **long),
                candidates=torch.zeros((bs, 2 * block_size), **long),
                committed_lens=torch.zeros((bs,), **long),
                block_pos_offsets=dflash_worker._block_pos_offsets,
            )
            return f"bs={bs}"

        self._precompile_shapes(
            "DFLASH FUSED DRAFT BLOCK", list(self.b_bucketer.buckets), run
        )

    def _precompile_draft_append_kv_verify(self) -> None:
        """Compile DFLASH draft KV append across batch size buckets (verify/decode)."""
        if self.b_bucketer is None:
            raise ValueError(
                "b_bucketer must be initialized before precompiling draft verify."
            )
        bs_buckets = list(self.b_bucketer.buckets)
        draft_token_num = self.draft_token_num
        device = self.model_runner.device
        logger.info(
            "[spec compile policy] %s DRAFT APPEND KV (VERIFY): %d shapes (bs=%s, draft_token_num=%d)",
            self.algo_label,
            len(bs_buckets),
            bs_buckets,
            draft_token_num,
        )

        def run(bs: int) -> str:
            num_tokens = bs * draft_token_num
            rows = self._verify_append_warm_rows(bs)
            commit_lens = torch.zeros((bs,), dtype=torch.int32, device=device)
            # Serving's commit passes the accept tokens when it packs the result
            # (SGLANG_TPU_DSV41_PACKED_RESULT_D2H): warm that call structure only.
            extra = (
                {
                    "pack_tokens": torch.zeros(
                        (bs, draft_token_num), dtype=spec_int_dtype(), device=device
                    )
                }
                if self.pack_result_d2h
                else {}
            )
            self.append_target_hidden_to_draft_kv_by_loc_tpu(
                **rows,
                commit_lens=commit_lens,
                **extra,
            )
            return f"bs={bs}, tokens={num_tokens}"

        self._precompile_shapes(
            f"{self.algo_label} DRAFT APPEND KV (VERIFY)", bs_buckets, run
        )

    def _verify_append_warm_rows(self, bs: int) -> dict[str, torch.Tensor]:
        """The verify KV append's row inputs at bucket bs, shaped and typed as
        commit passes them."""
        num_tokens = bs * self.draft_token_num
        device = self.model_runner.device
        cache_loc_dtype = self._dummy_out_cache_loc_dtype(ForwardMode.TARGET_VERIFY)
        return dict(
            target_hidden=torch.zeros(
                (num_tokens, self.dflash_target_hidden_size),
                dtype=self.model_runner.dtype,
                device=device,
            ),
            cache_loc=torch.zeros((num_tokens,), dtype=cache_loc_dtype, device=device),
            # The verify rows' positions: spec_int_dtype, as cache_loc_dtype.
            positions=torch.zeros((num_tokens,), dtype=spec_int_dtype(), device=device),
            cache_loc_2d=torch.zeros(
                (bs, self.draft_token_num), dtype=cache_loc_dtype, device=device
            ),
        )

    def precompile_draft_append_kv_fused_accept(
        self,
        forms: list[tuple[str, int]],
        build: Callable[[str, int], tuple[torch.Tensor, ...]],
        *,
        materialize: Callable[[Any], None] | None = None,
    ) -> None:
        """Compile the verify KV append with the accept traced in
        (SGLANG_TPU_DSV41_ACCEPT_IN_WRITER), one form per (variant, bucket) from
        the spec worker's one predicate; build(variant, bs) returns that form's
        accept inputs (spec_ops.fused_accept_warm_args), built per form so only
        one form's inputs are live at a time. Same call structure as commit's
        (block_draft_worker.write_draft_kv). materialize launches any deferred
        warm input before the precompile."""
        if not self.pack_result_d2h:
            raise ValueError("The fused accept writer needs the packed result.")

        def run(form: tuple[str, int]) -> str:
            variant, bs = form
            accept_inputs = tuple(build(variant, bs))
            assert int(accept_inputs[-1].shape[0]) == bs, (variant, bs)
            args = dict(
                **self._verify_append_warm_rows(bs),
                accept_variant=variant,
                accept_inputs=accept_inputs,
            )
            if materialize is not None:
                materialize(args)
            self.append_target_hidden_to_draft_kv_by_loc_tpu(**args)
            return f"{variant} bs={bs}"

        logger.info(
            "[spec compile policy] %s DRAFT APPEND KV (VERIFY, ACCEPT): %d shapes (%s)",
            self.algo_label,
            len(forms),
            forms,
        )
        self._precompile_shapes(
            f"{self.algo_label} DRAFT APPEND KV (VERIFY, ACCEPT)", forms, run
        )

    def _precompile_draft_append_kv_extend(self) -> None:
        """Compile DFLASH draft KV append across token buckets (extend/prefill)."""
        if self.t_bucketer is None:
            raise ValueError(
                "t_bucketer must be initialized before precompiling draft extend."
            )
        token_buckets = list(self.t_bucketer.buckets)
        logger.info(
            "[spec compile policy] %s DRAFT APPEND KV (EXTEND): %d shapes (token_buckets=%s)",
            self.algo_label,
            len(token_buckets),
            token_buckets,
        )
        target_hidden_size = self.dflash_target_hidden_size
        device = self.model_runner.device
        dtype = self.model_runner.dtype
        # Extend feeds batch.out_cache_loc straight from the live KV allocator.
        cache_loc_dtype = self._dummy_out_cache_loc_dtype(ForwardMode.EXTEND)

        def run(num_tokens: int) -> str:
            target_hidden = torch.zeros(
                (num_tokens, target_hidden_size), dtype=dtype, device=device
            )
            cache_loc = torch.zeros((num_tokens,), dtype=cache_loc_dtype, device=device)
            positions = torch.zeros((num_tokens,), dtype=torch.int64, device=device)
            self.append_target_hidden_to_draft_kv_by_loc_tpu(
                target_hidden=target_hidden,
                cache_loc=cache_loc,
                positions=positions,
            )
            return f"tokens={num_tokens}"

        self._precompile_shapes(
            f"{self.algo_label} DRAFT APPEND KV (EXTEND)", token_buckets, run
        )

    def _precompile_draft_verify(
        self, draft_attn_backend: AttentionBackend | None = None
    ) -> None:
        """Compile DFLASH draft model forward across batch size buckets."""
        if self.b_bucketer is None:
            raise ValueError(
                "b_bucketer must be initialized before precompiling draft verify."
            )
        bs_buckets = list(self.b_bucketer.buckets)
        draft_token_num = self.draft_token_num
        shapes = [(bs, bs * draft_token_num) for bs in bs_buckets]
        logger.info(
            "[spec compile policy] DFLASH DRAFT VERIFY: %d shapes (bs=%s, draft_token_num=%d)",
            len(shapes),
            bs_buckets,
            draft_token_num,
        )

        def run(shape: tuple[int, int]) -> str:
            bs, num_tokens = shape
            self._run_one(
                num_tokens=num_tokens,
                bs=bs,
                mode=ForwardMode.TARGET_VERIFY,
                capture_hidden_mode=CaptureHiddenMode.NULL,
                spec_info=self.make_null_spec_info(),
                attn_backend=draft_attn_backend,
            )
            return f"bs={bs}, tokens={num_tokens}"

        self._precompile_shapes("DFLASH DRAFT VERIFY", shapes, run)


class DFlashSpecDecoderTpuCompilePolicy(
    DFlashSpecDecodeCompilePolicyMixin, DecoderTpuCompilePolicy
):
    """DFlash speculative-decoding policy over base decoder policy."""
