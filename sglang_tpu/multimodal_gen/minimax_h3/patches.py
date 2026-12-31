# SPDX-License-Identifier: Apache-2.0
"""MiniMax H3 on TPU workers: one compiled shape per video size.

Runtime patch, tracked debt:
- Why: torch_tpu compiles static shapes, and a 50-block H3 stack takes
  minutes per new shape. H3 packs ``[text | cond | audio | video]`` into one
  attention segment padded to 64 rows, so every prompt length is a new
  shape. The token refiner's blocks also match the regional-compile
  condition and run at the prompt length. Separately, the breakable-CUDA-graph
  break point around H3's attention splits every compiled block into two
  graphs; BCG is CUDA-only.
- How: :func:`install` (1) has ``packed_sequence.minimax_h3_padded_seq_len``,
  the one padding function of the packed-sequence builders and the ComfyUI
  layout, round to 512 rows (padding rows are tagged padding, carry zero RoPE
  positions and stay in ``cu_seqlens``' trailing segment),
  (2) compiles only the 50 DiT blocks: the refiner runs once per request,
  eager, and (3) rebinds ``_minimax_h3_attention_core_bcg`` to the undecorated
  core. The attention backend reads the live length
  on device (``trailing_padding_on_device``), so the blocks take no host
  bounds and compile once per padded length.
- Each SP rank embeds its own row shard, and how many video and audio rows
  fall in a shard moves with the prompt length. Those eager ops compiled again
  for every new prompt length: 6 s of a Pika-H3-Flex request. (4) The serving
  ``_embed`` projects every video and audio row into one padded-length buffer
  and returns the rank's slice, so only the text-row copy has a
  prompt-length shape. Each row's projection and placement are unchanged.
  ``SGLANG_TPU_OPT_H3_SHARD_EMBEDDING`` keeps the stock per-shard ``_embed``
  for deployments that compile their prompt lengths at startup.
- (5) XLA TPU bottom-up instruction fusion folds SwiGLU (``slice + silu * mul``)
  into ``fc2``'s LHS prologue, dropping ``fc2`` throughput (~22%). Wrapping
  ``MiniMaxH3MLP.forward`` to chunk ``fc1.weight`` in-graph into separate
  ``gate``/``up`` projections and fence ``silu(gate) * up`` with
  ``optimization_barrier`` lets XLA fuse SwiGLU into ``up``'s output epilogue
  with zero standalone ``kLoop`` HBM round-trip. Only MLPs of at least
  ``_MIN_SWIGLU_EPILOGUE_ROWS`` rows per rank take the split.
- (6) SP AdaLN sharding (``SGLANG_TPU_OPT_SHARD_ADALN``): each SP rank keeps
  only its slice of the 50 ``adaln_proj`` weights. Once sharded:
  - ``_batch_block_adaln_params`` returns the gathered ``[L, M, 18*H]`` table
    itself as ``block_adaln_params``, not per-block tuples.
  - Each block slices its own row by its ``_sglang_tpu_adaln_layer_index``
    buffer inside the compiled region: all 50 blocks see identical inputs and
    share one executable per timestep count.
- Upstream PR or issue: https://github.com/sgl-project/sglang/pull/54700
  (``minimax_h3_padded_seq_len``, the padding function the install wraps).
- Remove when: the H3 packed builder takes a platform-provided alignment, the
  refiner pads to a bucket, the embedding takes shard-independent shapes,
  the attention break point is skipped where BCG cannot run, and XLA TPU
  prefers SwiGLU epilogue fusion over ``fc2`` LHS prologue fusion.
"""

from __future__ import annotations

import dataclasses
import functools

import torch
from torch import nn
from torch.distributed.tensor import DTensor

from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.multimodal_gen import sp_adaln_shard

logger = init_logger(__name__)

# Most prompt lengths of one video size share a 512 bucket; the padding costs
# at most 511 extra rows next to ~32k packed rows at 1344x768x4s.
TPU_PACKED_SEQUENCE_ALIGNMENT = 512
_EMBED_CHUNK_ROWS = 8192
# Below this many rows per rank the split's second x read and smaller dots
# cost more than fc2's prologue fusion (M=512 regresses; M=2048 breaks even).
_MIN_SWIGLU_EPILOGUE_ROWS = 2048
_SP_ADALN_STATE = "_sglang_tpu_sp_adaln_shard"
_ADALN_LAYER_INDEX_BUF = "_sglang_tpu_adaln_layer_index"


def _embed_full_rows(embed):
    """The serving ``_embed`` with shapes that do not move with the prompt."""

    @functools.wraps(embed)
    def embed_rows(self, **kwargs):
        text_len = kwargs.get("refined_prompt_embeds_length")
        if (
            kwargs.get("out") is not None
            or kwargs.get("local_embedding_layout") is None
            or not isinstance(text_len, int)
        ):
            return embed(self, **kwargs)
        x, audio_x = kwargs["x"], kwargs["audio_x"]
        img_pos, audio_pos = kwargs["img_pos"], kwargs["audio_pos"]
        text = kwargs["text_embeddings_selected"][:text_len]
        if int(text.shape[-1]) != self.hidden_size:
            return embed(self, **kwargs)
        rows = torch.zeros(
            (x.shape[1], self.hidden_size),
            device=kwargs["device"],
            dtype=torch.bfloat16,
        )
        # The packed sequence starts with the text rows.
        rows[:text_len].copy_(text.to(device=rows.device, dtype=torch.bfloat16))
        for pos, latents, project in (
            (img_pos, x, self.video_patch_proj),
            (audio_pos, audio_x, self.audio_patch_proj),
        ):
            latents = latents.view(-1, latents.shape[-1])
            # Chunks bound the float32 projection's scratch.
            for chunk in pos.split(_EMBED_CHUNK_ROWS) if pos.numel() else ():
                picked = latents.index_select(0, chunk).to(torch.float32)
                embedded, _ = project(picked)
                rows.index_copy_(0, chunk, embedded.to(torch.bfloat16))
        # Its own storage: the compiled blocks guard input offsets, and the
        # full buffer is not kept for the step.
        local = rows[kwargs["row_start"] : kwargs["row_stop"]].clone()
        return local, self._time_embedding(kwargs["unique_timesteps"])

    embed_rows.__wrapped_by_sglang_tpu__ = True
    return embed_rows


def _padded_to_tpu_alignment(padded_seq_len):
    """``padded_seq_len`` (the packed builders' padding) at the TPU alignment.

    It wraps the function the module holds when installed, so a platform hook
    applied around it before (HookRegistry) still runs.
    """

    @functools.wraps(padded_seq_len)
    def padded(used: int, alignment: int = TPU_PACKED_SEQUENCE_ALIGNMENT) -> int:
        return padded_seq_len(used, alignment)

    padded.__wrapped_by_sglang_tpu__ = True
    return padded


def _splittable_fc1(fc1):
    """``fc1`` as a plain ``MergedColumnParallelLinear`` to split, else None.

    - Merged or disabled LoRA runs only ``base_layer``, so it unwraps; active
      unmerged or output-offset LoRA adds a delta and stays stock.
    - Quantized, biased, gathered, or hooked ``fc1`` stays stock: hooks expect
      ``fc1.__call__`` and its fused ``[M, 2F]`` output.
    """
    from sglang.multimodal_gen.runtime.layers.linear import (
        MergedColumnParallelLinear,
        UnquantizedLinearMethod,
    )

    # By name: importing the LoRA layers sets a global Dynamo recompile limit.
    if type(fc1).__name__ == "MergedColumnParallelLinearWithLoRA":
        if fc1._forward_pre_hooks or fc1._forward_hooks:
            return None
        if not (fc1.disable_lora or (fc1.merged and not fc1.has_lora_output_offset)):
            return None
        fc1 = fc1.base_layer
    if (
        type(fc1) is not MergedColumnParallelLinear
        or type(fc1.quant_method) is not UnquantizedLinearMethod
        or fc1.bias is not None
        or fc1.gather_output
        or fc1._forward_pre_hooks
        or fc1._forward_hooks
    ):
        return None
    return fc1


def _swiglu_epilogue_forward(forward):
    """Split compiled MiniMaxH3MLP fc1 and fence SwiGLU before fc2.

    - In-graph ``fc1.weight.chunk(2, dim=0)`` emits separate gate/up dots.
    - ``fusion_barrier`` blocks fc2 LHS prologue fusion so XLA fuses
      ``silu(gate) * up`` into the ``up`` dot's output epilogue.
    - Stock ``forward`` for eager, non-TPU, tuple (pre-quantized) inputs,
      fewer than ``_MIN_SWIGLU_EPILOGUE_ROWS`` rows, or an unsplittable ``fc1``.
    """
    from sglang_tpu.multimodal_gen.platform import TpuOOTPlatform

    @functools.wraps(forward)
    def mlp_forward(self, x: torch.Tensor) -> torch.Tensor:
        if not (
            isinstance(x, torch.Tensor)
            and x.device.type == "tpu"
            and torch.compiler.is_compiling()
            and x.numel() // x.shape[-1] >= _MIN_SWIGLU_EPILOGUE_ROWS
        ):
            return forward(self, x)
        fc1 = _splittable_fc1(self.fc1)
        if fc1 is None:
            return forward(self, x)
        w_gate, w_up = fc1.weight.chunk(2, dim=0)
        gate = torch.nn.functional.linear(x, w_gate)
        up = torch.nn.functional.linear(x, w_up)
        hidden = TpuOOTPlatform.fusion_barrier(torch.nn.functional.silu(gate) * up)
        out, _ = self.fc2(hidden)
        return out

    mlp_forward.__wrapped_by_sglang_tpu__ = True
    return mlp_forward


@dataclasses.dataclass(frozen=True)
class _H3AdalnShardState:
    shard: sp_adaln_shard.SPBlockShard
    owned_projs: tuple[nn.Module, ...]
    out_features: int
    dtype: torch.dtype


def _should_shard_h3_adaln(model) -> bool:
    """Whether SP AdaLN sharding is active and applicable to ``model``."""
    from sglang.multimodal_gen.runtime.distributed import (
        get_sp_world_size,
        get_tp_world_size,
    )
    from sglang.multimodal_gen.runtime.platforms import current_platform

    return (
        tpu_envs.SGLANG_TPU_OPT_SHARD_ADALN.get()
        and not tpu_envs.SGLANG_TPU_ENABLE_H3_MEGAKERNEL.get()
        and current_platform.is_tpu()
        and get_sp_world_size() > 1
        and get_tp_world_size() == 1
        and model.adaln_cache is None
        and not model._adaln_precomputed
    )


def _h3_adaln_unsupported_reason(model) -> str | None:
    """Return why ``model`` cannot use SP AdaLN sharding, or None if supported."""
    from sglang.multimodal_gen.runtime.layers.linear import UnquantizedLinearMethod
    from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise_offload import (
        is_layerwise_offloaded_module,
    )
    from sglang.multimodal_gen.runtime.models.dits import minimax_h3 as dit
    from sglang.multimodal_gen.runtime.server_args import get_global_server_args

    if is_layerwise_offloaded_module(model):
        return "layerwise offload"
    try:
        server_args = get_global_server_args()
    except ValueError:
        server_args = None
    if server_args is not None:
        for flag in ("use_fsdp_inference", "dit_cpu_offload", "dit_layerwise_offload"):
            if getattr(server_args, flag, False):
                return f"--{flag.replace('_', '-')}"
    if not model.blocks:
        return "no blocks"
    for block in model.blocks:
        if type(block) is not dit.MiniMaxH3DiTBlock or block.adaln_proj is None:
            return f"unsupported block {type(block).__name__}"
        linear = block.adaln_proj.linear
        weight = linear.weight
        if (
            isinstance(weight, DTensor)
            or weight.device.type == "cpu"
            or not isinstance(linear.quant_method, UnquantizedLinearMethod)
        ):
            return "adaln_proj weights are not plain resident device tensors"
    return None


def enable_sp_adaln_shard(model) -> bool:
    """Shard ``model.blocks``' AdaLN projections across SP ranks when eligible."""
    if _SP_ADALN_STATE in model.__dict__:
        return model.__dict__[_SP_ADALN_STATE] is not None
    from sglang.multimodal_gen.runtime.distributed.parallel_state import (
        model_parallel_is_initialized,
    )

    if not model_parallel_is_initialized() or not _should_shard_h3_adaln(model):
        model.__dict__[_SP_ADALN_STATE] = None
        return False
    reason = _h3_adaln_unsupported_reason(model)
    if reason is not None:
        logger.warning(
            "MiniMax H3 SP AdaLN sharding skipped (%s); keeping replicated weights.",
            reason,
        )
        model.__dict__[_SP_ADALN_STATE] = None
        return False
    projs = [block.adaln_proj for block in model.blocks]
    out_features = projs[0].linear.weight.shape[0]
    param_dtype = projs[0].linear.weight.dtype
    param_device = projs[0].linear.weight.device
    shard = sp_adaln_shard.shard_adaln_projections(projs, label="MiniMax H3 SP AdaLN")
    # Per-block [1] int32 buffer keeps every compiled block's inputs identical
    # (contiguous [L, M, 18*H] table + [1] index, storage_offset == 0) so all
    # 50 blocks share one XLA executable per timestep count.
    for block in model.blocks:
        block.register_buffer(
            _ADALN_LAYER_INDEX_BUF,
            torch.tensor([block.layer_index], dtype=torch.int32, device=param_device),
            persistent=False,
        )
    model.__dict__[_SP_ADALN_STATE] = _H3AdalnShardState(
        shard=shard,
        owned_projs=tuple(projs[shard.first : shard.end]),
        out_features=out_features,
        dtype=param_dtype,
    )
    return True


def _wrap_post_load_weights(post_load_weights):
    @functools.wraps(post_load_weights)
    def wrapped(self):
        result = post_load_weights(self)
        enable_sp_adaln_shard(self)
        return result

    wrapped.__wrapped_by_sglang_tpu__ = True
    return wrapped


def _wrap_can_batch_block_adaln(can_batch_block_adaln):
    @functools.wraps(can_batch_block_adaln)
    def wrapped(self) -> bool:
        # Sharded: enable_sp_adaln_shard already rejected the setups the stock
        # checks guard against (offload, foreign blocks); only the cache remains.
        if self.__dict__.get(_SP_ADALN_STATE) is not None:
            return self.adaln_cache is None
        return can_batch_block_adaln(self)

    wrapped.__wrapped_by_sglang_tpu__ = True
    return wrapped


def _wrap_batch_block_adaln_params(batch_block_adaln_params):
    """Sharded: return the gathered ``[L, M, 18*H]`` table, sliced per block by
    :func:`_wrap_block_forward`."""

    @functools.wraps(batch_block_adaln_params)
    def wrapped(self, adaln_input: torch.Tensor):
        state: _H3AdalnShardState | None = self.__dict__.get(_SP_ADALN_STATE)
        if state is None:
            return batch_block_adaln_params(self, adaln_input)
        return sp_adaln_shard.sharded_projection(
            state.owned_projs,
            adaln_input,
            shard=state.shard,
            empty_shape=(adaln_input.shape[0], state.out_features),
            dtype=state.dtype,
            project_one=lambda proj, x: proj.project_local(x),
        )

    wrapped.__wrapped_by_sglang_tpu__ = True
    return wrapped


def _wrap_block_forward(block_forward):
    """Slice this block's row of the table from
    :func:`_wrap_batch_block_adaln_params` inside the compiled region."""

    @functools.wraps(block_forward)
    def wrapped(
        self,
        *args,
        adaln_params=None,
        block_adaln_params=None,
        **kwargs,
    ):
        if adaln_params is None and isinstance(block_adaln_params, torch.Tensor):
            adaln_params = self.adaln_proj.split_output(
                block_adaln_params.index_select(
                    0, self._sglang_tpu_adaln_layer_index
                ).squeeze(0)
            )
            block_adaln_params = None
        return block_forward(
            self,
            *args,
            adaln_params=adaln_params,
            block_adaln_params=block_adaln_params,
            **kwargs,
        )

    wrapped.__wrapped_by_sglang_tpu__ = True
    return wrapped


def _wrap_validate_lora_layers(validate_lora_layers):
    @functools.wraps(validate_lora_layers)
    def wrapped(self, layer_names: list[str]) -> None:
        validate_lora_layers(self, layer_names)
        if self.__dict__.get(_SP_ADALN_STATE) is not None:
            from sglang.multimodal_gen.runtime.models.dits import minimax_h3 as dit

            dit._reject_adaln_lora(layer_names)

    wrapped.__wrapped_by_sglang_tpu__ = True
    return wrapped


def _wrap_validate_weight_update_source(validate_weight_update_source):
    @functools.wraps(validate_weight_update_source)
    def wrapped(self, *, weights_path: str | None) -> None:
        validate_weight_update_source(self, weights_path=weights_path)
        if self.__dict__.get(_SP_ADALN_STATE) is not None:
            raise ValueError(
                "MiniMax H3 SP AdaLN sharding freed non-owned adaln_proj weights; "
                "set SGLANG_TPU_OPT_SHARD_ADALN=0 to support live weight updates."
            )

    wrapped.__wrapped_by_sglang_tpu__ = True
    return wrapped


def _is_dit_block(name: str, module: object) -> bool:
    from sglang.multimodal_gen.configs.models.fsdp import is_block

    return is_block(name, module) and not name.startswith("token_refiner.")


def install() -> None:
    from sglang.multimodal_gen.runtime.models.dits import minimax_h3 as dit
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3 import (
        packed_sequence,
    )

    # Every builder pads through packed_sequence.minimax_h3_padded_seq_len,
    # looked up on the module when called. Reading the core alignment first
    # raises on a rename; a multiple of it keeps the row count a multiple of
    # every SP size the DiT admits (its admission checks the core alignment).
    if (
        TPU_PACKED_SEQUENCE_ALIGNMENT
        % packed_sequence.MINIMAX_H3_PACKED_SEQUENCE_ALIGNMENT
    ):
        raise ValueError(
            f"{TPU_PACKED_SEQUENCE_ALIGNMENT} rows is not a multiple of "
            "packed_sequence.MINIMAX_H3_PACKED_SEQUENCE_ALIGNMENT"
        )
    if not getattr(
        packed_sequence.minimax_h3_padded_seq_len, "__wrapped_by_sglang_tpu__", False
    ):
        packed_sequence.minimax_h3_padded_seq_len = _padded_to_tpu_alignment(
            packed_sequence.minimax_h3_padded_seq_len
        )
    dit.MiniMaxH3DiTModel._compile_conditions = [_is_dit_block]
    dit._minimax_h3_attention_core_bcg = dit._minimax_h3_attention_core_impl
    model = dit.MiniMaxH3DiTModel
    if not tpu_envs.SGLANG_TPU_OPT_H3_SHARD_EMBEDDING.get() and not getattr(
        model._embed, "__wrapped_by_sglang_tpu__", False
    ):
        model._embed = _embed_full_rows(model._embed)
    if not getattr(dit.MiniMaxH3MLP.forward, "__wrapped_by_sglang_tpu__", False):
        dit.MiniMaxH3MLP.forward = _swiglu_epilogue_forward(dit.MiniMaxH3MLP.forward)
    block_cls = dit.MiniMaxH3DiTBlock
    if not getattr(block_cls.forward, "__wrapped_by_sglang_tpu__", False):
        block_cls.forward = _wrap_block_forward(block_cls.forward)
    for attr, wrapper in (
        ("post_load_weights", _wrap_post_load_weights),
        ("_can_batch_block_adaln", _wrap_can_batch_block_adaln),
        ("_batch_block_adaln_params", _wrap_batch_block_adaln_params),
        ("validate_lora_layers", _wrap_validate_lora_layers),
        ("validate_weight_update_source", _wrap_validate_weight_update_source),
    ):
        fn = getattr(model, attr)
        if not getattr(fn, "__wrapped_by_sglang_tpu__", False):
            setattr(model, attr, wrapper(fn))
