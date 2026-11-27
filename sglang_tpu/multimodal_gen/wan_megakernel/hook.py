# SPDX-License-Identifier: Apache-2.0
"""Run Wan2.2-A14B's DiT block stack as one megakernel call per forward.

Runtime patch, tracked debt:
- Why: the torch_tpu block path runs each of the 40 blocks as several XLA
  programs with Ulysses all-to-alls between them; the Pallas megakernel runs
  every block of a forward in one call with the exchange inside it.
- How: with ``SGLANG_TPU_ENABLE_WAN_MEGAKERNEL=1``, the
  ``sglang.multimodal_gen.plugins`` entry point
  (``sglang_tpu.multimodal_gen.hooks``) registers this module's hooks with the
  HookRegistry. AFTER ``WanTransformer3DModel.post_load_weights``,
  :func:`pack_after_load` decides, identically on every rank and before any
  weight is packed, whether the kernel can run (:func:`unsupported_reason`). If
  it can, the blocks' projections are packed into the kernel's layout
  (originals freed), and AROUND ``WanTransformer3DModel.forward``,
  :func:`run_forward` runs the patch embedding, the condition embedder and the
  head in torch around one op call. The forward is replaced rather than
  ``model.blocks`` (the block-stack seam the H3 hook uses): the kernel takes
  each rank's consecutive rows of the sequence padded to its 1,024-row tiles,
  where sglang's forward shards the sequence to a multiple of the Ulysses
  degree (``build_shard_plan``), and this forward applies the head to the
  rank's own rows before a narrow all-gather instead of gathering the hidden
  states. Packed models refuse weight updates and LoRA (BEFORE
  ``validate_weight_update_source``, ``validate_lora_layers`` and
  ``LoRAPipeline._reject_lora_on_packed_weights``) and requests with Cache-DiT
  (BEFORE ``DenoisingStage._maybe_enable_cache_dit``).
- Upstream PR or issue: the target seam is a shared DiT megakernel
  (block-stack) integration seam in multimodal_gen: a kernel declares its
  requirements and the features it accepts, every other feature is refused, and
  one binding validates at startup, agrees across ranks, replaces the blocks
  after load and dispatches, with seams for platform-provided sequence padding
  and per-request state. These hooks move onto it.
  Tracking issue: https://github.com/sgl-project/sglang-torchtpu/issues/2498
- Remove when: the torch_tpu block path reaches the kernel's speed, or that
  seam lands.
"""

from __future__ import annotations

import logging

import torch

from sglang_tpu.envs import envs
from sglang_tpu.multimodal_gen.wan_megakernel import pack

logger = logging.getLogger(__name__)

_STATE = "_tpu_wan_megakernel"
# Registered ops by (config, CFG ranks, Ulysses degree, tiling, trace): both
# experts call one op with their own weights, and a second registration of an
# op name fails at its first call.
_OPS: dict = {}
# The request's DENOISING_LOOP_STATE entry, which the denoising stage drops when
# the loop ends: the text K/V, RoPE rows and op-call count, shared by both experts.
_LOOP_KEY = "wan_megakernel"


def _op_for(config, cfg_ranks: int, sp: int, tiling):
    trace = envs.SGLANG_TPU_MK_TRACE_REGIONS.get()
    key = (config, cfg_ranks, sp, tiling, trace)
    if key not in _OPS:
        from sglang_tpu.multimodal_gen.wan_megakernel import op as stack_op

        _OPS[key] = stack_op.build_stack_op(config, cfg_ranks, sp, tiling, trace)
    return _OPS[key]


class _Megakernel:
    """A packed model's kernel inputs that do not change between requests."""

    def __init__(self, config, tiling, weights, tables, cfg_ranks: int):
        self.config, self.tiling, self.weights = config, tiling, weights
        self.tables = tables  # [L, 6, H] f32
        self.cfg_ranks = cfg_ranks
        # (tiling, rows, op, valid) a shape, or None: every step builds them.
        self.step_constants: dict | None = (
            {} if envs.SGLANG_TPU_OPT_WAN_MEGAKERNEL_STEP_CONSTANTS.get() else None
        )
        self.row_embed = envs.SGLANG_TPU_OPT_WAN_MEGAKERNEL_ROW_EMBED.get()
        self.nonblocking_keys = (
            envs.SGLANG_TPU_OPT_WAN_MEGAKERNEL_NONBLOCKING_KEYS.get()
        )


def is_packed(model) -> bool:
    return model.__dict__.get(_STATE) is not None


def _gather(value) -> list:
    import torch.distributed as dist

    from sglang.multimodal_gen.runtime.distributed.parallel_state import get_world_group

    group = get_world_group()
    if group.world_size <= 1:
        return [value]
    values = [None] * group.world_size
    dist.all_gather_object(values, value, group=group.cpu_group)
    return values


def _ranks_agree(reason: str | None) -> str | None:
    """Every rank must take the same path: a rank outside the kernel leaves
    the others waiting at its barrier."""
    return next(
        (f"rank {r}: {why}" for r, why in enumerate(_gather(reason)) if why), None
    )


def _try(what, step, *args, **kwargs):
    try:
        return step(*args, **kwargs), None
    except Exception as error:  # noqa: BLE001 - reported to every rank
        logger.exception("Wan megakernel: %s failed", what)
        return None, f"{what}: {type(error).__name__}: {error}"


def _tiling():
    """The kernel's tiling, with the layout options set in the environment."""
    from sglang_tpu.multimodal_gen.wan_megakernel.tiling import Tiling

    return Tiling(
        pipelined_epilogues=envs.SGLANG_TPU_OPT_WAN_MEGAKERNEL_PIPELINED_EPILOGUES.get(),
        dma_bounds_checks=not envs.SGLANG_TPU_OPT_WAN_MEGAKERNEL_SKIP_BOUNDS_CHECKS.get(),
        semaphore_checks=not envs.SGLANG_TPU_OPT_WAN_MEGAKERNEL_SKIP_SEMAPHORE_CHECKS.get(),
        mask_scores=envs.SGLANG_TPU_OPT_WAN_MEGAKERNEL_MASK_SCORES.get(),
        zero_ahead=envs.SGLANG_TPU_OPT_WAN_MEGAKERNEL_ZERO_AHEAD.get(),
        up_chunks=envs.SGLANG_TPU_OPT_WAN_MEGAKERNEL_UP_ROW_CHUNKS.get(),
    )


def _kernel_reason(model, config, devices: int) -> str | None:
    """What of ``model`` the kernel cannot run over ``devices``, checked before
    packing frees the blocks (the kernel itself compiles at the first forward)."""
    from sglang_tpu.pallas_export import get_pallas_tpu_device_kind

    if (kind := get_pallas_tpu_device_kind()) != "TPU7x":
        return f"the kernel is built for TPU7x, not {kind}"
    if model.config.qk_norm != "rms_norm_across_heads":
        return f"q/k norm {model.config.qk_norm}"
    tiling = _tiling()
    try:
        tiling.check(
            tiling.row_unit(),
            devices,
            config.hidden,
            config.ffn,
            config.heads,
            config.text_len,
        )
    except ValueError as error:
        return f"tiling: {error}"
    return None


def _projections(block) -> tuple:
    """The block projections the kernel packs (``pack._PROJ_PARAMS``)."""
    return (
        block.to_q,
        block.to_k,
        block.to_v,
        block.to_out,
        block.attn2.to_q,
        block.attn2.to_out,
        block.ffn.fc_in,
        block.ffn.fc_out,
    )


def unsupported_reason(model) -> str | None:
    """Why this rank cannot run ``model``'s blocks through the kernel, or None."""
    from torch.distributed.tensor import DTensor

    from sglang.multimodal_gen.runtime.distributed.parallel_state import (
        get_classifier_free_guidance_world_size,
        get_ring_ctx,
        get_tp_world_size,
        get_ulysses_ctx,
        get_world_size,
    )
    from sglang.multimodal_gen.runtime.layers.attention.layer import USPAttention
    from sglang.multimodal_gen.runtime.managers.memory_managers.component_residency import (
        RESIDENT,
    )
    from sglang.multimodal_gen.runtime.models.dits import wanvideo
    from sglang.multimodal_gen.runtime.platforms import current_platform
    from sglang.multimodal_gen.runtime.server_args import get_global_server_args

    if not current_platform.is_tpu():
        return "not a TPU platform"
    ulysses, _ = get_ulysses_ctx()
    cfg_ranks = get_classifier_free_guidance_world_size()
    if get_ring_ctx()[0] != 1 or get_tp_world_size() != 1:
        return "needs ring degree 1 and TP 1"
    if ulysses * cfg_ranks != get_world_size():
        return f"needs CFG x Ulysses over the whole world ({cfg_ranks} x {ulysses} of {get_world_size()})"
    if model.config.added_kv_proj_dim is not None or model.config.image_dim is not None:
        return "image cross-attention (I2V with CLIP) is not supported"
    if model.config.attention_type != "original":
        return f"{model.config.attention_type} self-attention (the kernel's is dense)"
    if tuple(model.patch_size) != (1, 2, 2):
        return f"patch size {model.patch_size}"
    sa = get_global_server_args()
    for flag in ("use_fsdp_inference", "dit_cpu_offload", "dit_layerwise_offload"):
        if getattr(sa, flag):
            return f"--{flag.replace('_', '-')}"
    if any(
        sa.residency_mode(name) != RESIDENT for name in ("transformer", "transformer_2")
    ):
        return "the DiT is not resident on the device"
    if sa.lora_path:
        return "LoRA"
    if getattr(sa.pipeline_config, "expand_timesteps", False):
        return "per-token timesteps (TI2V)"
    if sa.enable_torch_compile and not sa.regional_compile:
        return "whole-model torch.compile (use --regional-compile)"
    for b in model.blocks:
        if type(b) is not wanvideo.WanTransformerBlock or b.use_offline_qk_rotation:
            return f"unsupported block {type(b).__name__}"
        if not isinstance(b.attn1, USPAttention) or b.attn1.backend.is_sparse:
            return f"sparse self-attention ({type(b.attn1).__name__})"
        for m in _projections(b):
            w = m.weight
            if (
                isinstance(w, DTensor)
                or w.dtype != torch.bfloat16
                or w.device.type == "cpu"
            ):
                return "projections are not plain bf16 device tensors (FSDP, offload, quantization)"
    config = pack.config_from_model(model)
    if config.heads % ulysses:
        return f"{config.heads} heads do not split over Ulysses {ulysses}"
    return _kernel_reason(model, config, ulysses)


def _check_op_machinery(cfg_ranks: int, sp: int) -> None:
    """What every op needs besides its tiling, before packing frees the blocks:
    JAX and the kernel's modules, and torch_tpu's ("cfg", "sp") device mesh. A
    shape's op is built at its first forward (and compiles at its first call)."""
    from torch_tpu._internal.pallas import get_pallas_mesh

    from sglang_tpu.multimodal_gen.wan_megakernel import op as stack_op

    get_pallas_mesh(stack_op.AXES, (cfg_ranks, sp))


def enable(model) -> bool:
    """Pack ``model``'s blocks, if every rank can run the kernel."""
    if model.__dict__.get(_STATE, False) is not False:
        return is_packed(model)
    reason, error = _try("the support check", unsupported_reason, model)
    reason = _ranks_agree(error or reason)
    if reason is not None:
        logger.warning("Wan megakernel off (%s); blocks run in torch.", reason)
        model.__dict__[_STATE] = None
        return False
    from sglang.multimodal_gen.runtime.distributed.parallel_state import (
        get_classifier_free_guidance_world_size,
        get_ulysses_ctx,
    )

    config, tiling = pack.config_from_model(model), _tiling()
    cfg_ranks, sp = get_classifier_free_guidance_world_size(), get_ulysses_ctx()[0]
    _, error = _try("the op's modules and mesh", _check_op_machinery, cfg_ranks, sp)
    reason = _ranks_agree(error)
    if reason is not None:
        logger.warning("Wan megakernel off (%s); blocks run in torch.", reason)
        model.__dict__[_STATE] = None
        return False
    tables = pack.modulation_tables(model).to(model.blocks[0].to_q.weight.device)
    weights, error = _try(
        "packing",
        pack.pack_blocks,
        model,
        config,
        tiling.cols,
        down_cols=tiling.down_cols,
    )
    failed = _ranks_agree(error)
    if failed is not None:
        # Ranks that packed have freed their blocks: no torch path to fall back to.
        raise RuntimeError(f"Wan megakernel: packing failed ({failed})")
    state = _Megakernel(config, tiling, weights, tables, cfg_ranks)
    model.__dict__[_STATE] = state
    host = [
        name
        for name, on in (
            ("step_constants", state.step_constants is not None),
            ("row_embed", state.row_embed),
            ("nonblocking_keys", state.nonblocking_keys),
        )
        if on
    ]
    logger.info(
        "Wan megakernel on: %d blocks, CFG %d x Ulysses %d, %.1f GiB packed weights "
        "a device; layout %s, host %s.",
        config.layers,
        cfg_ranks,
        sp,
        sum(w.numel() * w.element_size() for w in weights.values()) / 2**30,
        tiling.opt_suffix() or "default",
        ",".join(host) or "default",
    )
    return True


def _loop_state(batch_ctx) -> dict | None:
    """The request's state for this hook, kept for its denoising loop."""
    from sglang.multimodal_gen.runtime.managers.forward_context import (
        DENOISING_LOOP_STATE,
    )

    extra = getattr(batch_ctx, "extra", None)
    if extra is None:
        return None
    return extra.setdefault(DENOISING_LOOP_STATE, {}).setdefault(_LOOP_KEY, {})


def _rope_rows(
    model, frames: int, height: int, width: int, rows: int, rank: int, device, loop
):
    """``(cos, sin)`` ``[rows, D]`` f32 in the kernel's split layout for padded
    rows ``[rank * rows, (rank + 1) * rows)``, from sglang's own rotary tables;
    kept for the request (``loop``), shared by both experts."""
    key = (frames, height, width, rows, rank, str(device))
    cache = None if loop is None else loop.setdefault("rope", {})
    if cache is not None and key in cache:
        return cache[key]
    tokens = frames * height * width
    start = rank * rows
    idx = torch.arange(start, start + rows, device=device, dtype=torch.long)
    real = idx < tokens
    idx = torch.where(real, idx, torch.zeros_like(idx))
    pos = torch.stack(
        (idx // (height * width), (idx % (height * width)) // width, idx % width), dim=1
    )
    cos, sin = model.rotary_emb.forward_uncached(
        pos
    )  # [rows, D/2] (interleaved-pair angles)
    cos, sin = cos.float(), sin.float()
    cos = torch.where(real[:, None], cos, torch.ones_like(cos))
    sin = torch.where(real[:, None], sin, torch.zeros_like(sin))
    out = (
        torch.cat([cos, cos], dim=1).contiguous(),
        torch.cat([-sin, sin], dim=1).contiguous(),
    )
    if cache is not None:
        cache[key] = out
    return out


def _step_constants(state, tokens: int, sp: int, device):
    """``(tiling, rows, op, valid)`` for ``tokens`` real rows over ``sp`` devices:
    ``for_tokens``' tiling and rows a device, its op, and ``valid``, the ``[1]``
    int32 real-row count on ``device``. Built once a shape and shared by every
    step and request of it (the kernel only reads ``valid``); the count goes up
    through ``sglang_tpu.host_upload.upload``, without waiting for queued work."""
    key = (tokens, sp, str(device))
    hit = state.step_constants.get(key)
    if hit is None:
        from sglang_tpu.host_upload import upload
        from sglang_tpu.multimodal_gen.wan_megakernel.tiling import for_tokens

        tiling, rows = for_tokens(tokens, sp, state.tiling)
        valid = upload(torch.tensor([tokens], dtype=torch.int32), device)
        op = _op_for(state.config, state.cfg_ranks, sp, tiling)
        hit = state.step_constants[key] = (tiling, rows, op, valid)
    return hit


def _cross_kv(model, state, text, b, batch, loop):
    """Sample ``b``'s text side of cross-attention: each layer's K/V of the
    embedded text and the keys the kernel attends to (``pack.cross_keys``: the
    prompt's tokens and copies of its padding row). It depends only on the text,
    so the request's loop state keeps it per model, text tensor and sample,
    holding the tensor so that its id is not reused while cached; a new entry
    drops the other model's (the expert before this one is done)."""
    cache = None if loop is None else loop.setdefault("text_kv", {})
    key = (id(model), id(text), b)
    if cache is not None:
        entry = cache.get(key)
        if entry is not None:
            return entry[1]
    sample = text[b : b + 1] if text.shape[0] == batch else text
    ctx = model.condition_embedder.text_embedder(sample)
    k2, v2 = pack.cross_kv(model, ctx[0].to(torch.bfloat16), state.config)
    keys = pack.cross_keys(
        k2, v2, state.tiling.cross_keys, nonblocking=state.nonblocking_keys
    )
    kv = (k2, v2, *keys)
    if cache is not None:
        for stale in [k for k in cache if k[0] != id(model)]:
            del cache[stale]
        cache[key] = (text, kv)
    return kv


def _count_op_call(batch_ctx, batch: int, cfg_ranks: int, loop) -> None:
    """Count the request's kernel calls on this rank (both experts share the loop
    state) and log the total once it reaches steps x samples x the CFG branches
    this rank runs (both, one after the other, without CFG parallelism)."""
    loop["calls"] = loop.get("calls", 0) + 1
    if "steps" not in loop:
        ts = getattr(batch_ctx, "timesteps", None)
        loop["steps"] = int(ts.numel()) if ts is not None else None
    serial_cfg = cfg_ranks == 1 and getattr(
        batch_ctx, "do_classifier_free_guidance", False
    )
    steps = loop["steps"]
    if steps is not None and loop["calls"] == steps * batch * (2 if serial_cfg else 1):
        logger.info(
            "Wan megakernel: request %s ran the block-stack op %d times%s",
            getattr(batch_ctx, "request_id", None),
            loop["calls"],
            " (warmup)" if getattr(batch_ctx, "is_warmup", False) else "",
        )


def _head(model, out, temb, grid, tokens: int):
    """The model's output from this rank's kernel rows ``out [R, H]``: the output
    norm and projection of ``WanTransformer3DModel._unpatchify`` on the rank's
    own rows, then a gather of their narrow output and the unpatchify of the
    first ``tokens`` rows of the ``grid``."""
    from sglang.multimodal_gen.runtime.distributed import (
        sequence_model_parallel_all_gather,
    )

    shift, scale = (model.scale_shift_table + temb.unsqueeze(1)).chunk(2, dim=1)
    hidden = model.norm_out(out.unsqueeze(0), shift, scale)
    hidden, _ = model.proj_out(hidden)
    hidden = sequence_model_parallel_all_gather(hidden.contiguous(), dim=1)[:, :tokens]
    hidden = hidden.reshape(1, *grid, *model.patch_size, -1)
    hidden = hidden.permute(0, 7, 1, 4, 2, 5, 3, 6)
    return hidden.flatten(6, 7).flatten(4, 5).flatten(2, 3)


def _forward_one(
    model, state, hidden_states, text, b, batch, timestep, batch_ctx, sp, rank
):
    """Sample ``b`` (``hidden_states [1, C, F, H, W]``, its text in the batch's
    ``text``, a ``[1]`` timestep) through the embeddings, the kernel and the head;
    returns the model's output."""
    from sglang_tpu.multimodal_gen.wan_megakernel.tiling import for_tokens

    loop = None if batch_ctx is None else _loop_state(batch_ctx)
    _, _, frames, height, width = hidden_states.shape
    pt, ph, pw = model.patch_size
    f_, h_, w_ = frames // pt, height // ph, width // pw
    if state.row_embed:  # the linear's rows as made, no channels-first round trip
        x = model.patch_embedding(hidden_states, tokens=True)  # [1, S, H]
    else:
        x = model.patch_embedding(hidden_states).flatten(2).transpose(1, 2)  # [1, S, H]
    tokens = x.shape[1]
    emb = model.condition_embedder
    temb = emb.time_embedder(timestep, None)
    timestep_proj = emb.time_modulation(temb).unflatten(1, (6, -1))
    e = pack.modulation(state.tables, timestep_proj)
    k2, v2, keys, key_weights = _cross_kv(model, state, text, b, batch, loop)
    if state.step_constants is not None:
        tiling, rows, op, valid = _step_constants(state, tokens, sp, x.device)
    else:
        tiling, rows = for_tokens(tokens, sp, state.tiling)
        op = _op_for(state.config, state.cfg_ranks, sp, tiling)
        valid = torch.tensor([tokens], dtype=torch.int32, device=x.device)
    total = rows * sp
    if state.row_embed:  # my rows of the sequence, zero rows past its end
        start = min(rank * rows, tokens)
        stop = min(start + rows, tokens)
        xs = x[0, start:stop]
        if stop - start < rows:
            xs = torch.nn.functional.pad(xs, (0, 0, 0, rows - (stop - start)))
    else:
        xs = torch.nn.functional.pad(x[0], (0, 0, 0, total - tokens))[
            rank * rows : (rank + 1) * rows
        ]
    cos, sin = _rope_rows(model, f_, h_, w_, rows, rank, x.device, loop)
    out = op(
        xs.to(torch.bfloat16).contiguous(),
        cos,
        sin,
        e,
        k2,
        v2,
        keys,
        key_weights,
        valid,
        *(state.weights[n] for n in pack.WEIGHT_ORDER),
    )
    if loop is not None:
        _count_op_call(batch_ctx, batch, state.cfg_ranks, loop)
    return _head(model, out, temb, (f_, h_, w_), tokens)


def forward(
    model,
    hidden_states,
    encoder_hidden_states,
    timestep,
    encoder_hidden_states_image=None,
    guidance=None,
    **kwargs,
):
    """``WanTransformer3DModel.forward`` with the block stack in one kernel call a
    sample (one CFG branch a rank or both in turn, T2V, scalar timesteps)."""
    from sglang.multimodal_gen.runtime.distributed import (
        sequence_model_parallel_all_gather,
    )
    from sglang.multimodal_gen.runtime.distributed.parallel_state import get_ulysses_ctx
    from sglang.multimodal_gen.runtime.managers.forward_context import (
        get_forward_context,
    )

    state = model.__dict__[_STATE]
    if not isinstance(encoder_hidden_states, torch.Tensor):
        encoder_hidden_states = encoder_hidden_states[0]
    if (
        isinstance(encoder_hidden_states_image, list)
        and len(encoder_hidden_states_image) > 0
    ):
        raise RuntimeError("Wan megakernel: image embeddings are not supported")
    batch_ctx = get_forward_context().forward_batch
    sp, rank = get_ulysses_ctx()
    # A video request whose latent frames divide the SP degree arrives frame-sharded
    # (``shard_latents_for_sp``): this rank holds frames [rank F_l, (rank+1) F_l).
    # Gather the (small) latent, run the whole sequence, return this rank's frames.
    frame_sharded = sp > 1 and bool(getattr(batch_ctx, "did_sp_shard_latents", False))
    if frame_sharded:
        local_frames = hidden_states.shape[2]
        hidden_states = sequence_model_parallel_all_gather(
            hidden_states.contiguous(), dim=2
        )
    batch = hidden_states.shape[0]
    if timestep.dim() != 1 or timestep.shape[0] not in (1, batch):
        raise RuntimeError(
            f"Wan megakernel takes scalar timesteps a sample (got {tuple(timestep.shape)})"
        )

    def pick(t, b):  # sample b of a per-sample tensor, or the one shared by all
        return t[b : b + 1] if t.shape[0] == batch else t

    outs = [
        _forward_one(
            model,
            state,
            pick(hidden_states, b),
            encoder_hidden_states,
            b,
            batch,
            pick(timestep, b),
            batch_ctx,
            sp,
            rank,
        )
        for b in range(batch)
    ]
    out = outs[0] if batch == 1 else torch.cat(outs, dim=0)
    if frame_sharded:
        out = out[:, :, rank * local_frames : (rank + 1) * local_frames]
    return out


# The hooks; sglang_tpu.multimodal_gen.hooks registers them.


def _packed_error(what: str) -> ValueError:
    return ValueError(
        "Wan megakernel packed the DiT blocks' weights at load; "
        f"{what} cannot reach them. Restart without "
        "SGLANG_TPU_ENABLE_WAN_MEGAKERNEL to use it."
    )


def pack_after_load(result, model) -> None:
    """AFTER ``WanTransformer3DModel.post_load_weights``: route the block stack
    through the kernel when every rank can run it."""
    enable(model)


def run_forward(torch_forward, model, *args, **kwargs):
    """AROUND ``WanTransformer3DModel.forward``: the kernel's forward once packed."""
    if is_packed(model):
        return forward(model, *args, **kwargs)
    return torch_forward(model, *args, **kwargs)


def _refuse_when_packed(what: str):
    def refuse(model, *args, **kwargs) -> None:
        if is_packed(model):
            raise _packed_error(what)

    return refuse


# BEFORE WanTransformer3DModel.validate_weight_update_source and validate_lora_layers.
refuse_weight_updates = _refuse_when_packed("weight updates")
refuse_lora_layers = _refuse_when_packed("LoRA")


def _packed(modules) -> bool:
    return any(m is not None and is_packed(m) for m in modules)


def refuse_lora_on_packed_dit(pipeline) -> None:
    """BEFORE ``LoRAPipeline._reject_lora_on_packed_weights``, where set_lora and
    convert_to_lora_layers check before any layer is replaced."""
    if _packed(pipeline.modules.get(n) for n in ("transformer", "transformer_2")):
        raise _packed_error("LoRA")


def refuse_cache_dit(stage, num_inference_steps, batch) -> None:
    """BEFORE ``DenoisingStage._maybe_enable_cache_dit``: Cache-DiT would mount on
    the blocks, which a packed model never calls."""
    if stage._cache_dit_requested_for_batch(batch) and _packed(
        (stage.transformer, getattr(stage, "transformer_2", None))
    ):
        raise ValueError(
            "Wan megakernel: a request with Cache-DiT cannot run on the packed DiT "
            "blocks; send it without, or restart without SGLANG_TPU_ENABLE_WAN_MEGAKERNEL"
        )
