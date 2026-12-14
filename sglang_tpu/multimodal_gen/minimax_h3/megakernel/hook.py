# SPDX-License-Identifier: Apache-2.0
"""Run MiniMax-H3's DiT block stack as one megakernel call per denoise step.

Runtime patch, tracked debt:
- Why: the torch_tpu block path runs each of the 50 blocks as several XLA
  programs with Ulysses all-to-alls between them; the Pallas megakernel
  (``kernel.stack``) runs every block of a step in one call, with the
  Ulysses exchange inside it.
- How: with ``SGLANG_TPU_ENABLE_H3_MEGAKERNEL=1``, the
  ``sglang.multimodal_gen.plugins`` entry point
  (``sglang_tpu.multimodal_gen.hooks``) registers this module's hooks with
  the HookRegistry. AFTER ``MiniMaxH3DiTModel.post_load_weights``,
  :func:`pack_after_load` decides, identically on every rank, whether the
  kernel can run (:func:`unsupported_reason`, with the options read once,
  :func:`read_options`). If it can, the op is registered, the blocks'
  projections are packed into the kernel's layout (originals freed, staged
  through host memory) and ``model.blocks`` becomes
  ``ModuleList([H3MegakernelStack])``, the seam Cache-DiT also uses:
  sglang's own forward then calls the stack once a step with the block
  keyword arguments. The stack builds the AdaLN tables from each block's
  resident ``adaln_proj`` on every call, the one-hot and RoPE tables from
  sglang's indices and RoPE cache, and passes the live length from
  ``cu_seqlens`` on device (one program for every prompt length of a padded
  row count). AROUND ``packed_sequence.minimax_h3_padded_seq_len``,
  :func:`pad_to_kernel_rows` pads the packed sequence to a row count the
  kernel tiles well (``tiling.padded_rows``). AROUND
  ``MiniMaxH3DiTModel._validate_ulysses_heads``, :func:`allow_padded_heads`
  lets the DiT build at TP 1 with heads its Ulysses degree does not split
  when the kernel can pad them (``pack.padded_heads``: H3's 56 at Ulysses
  16 run as 64). When the kernel cannot run, sglang's blocks run unchanged
  and the hooks pass every call through, but with such heads startup fails
  (sglang's blocks need whole heads a rank). Packed models refuse
  weight updates and LoRA (BEFORE ``validate_weight_update_source``,
  ``validate_lora_layers`` and ``LoRAPipeline._reject_lora_on_packed_weights``),
  Cache-DiT where it mounts (BEFORE ``DenoisingStage._maybe_enable_cache_dit``)
  and Spectrum and TeaCache (AROUND ``MiniMaxH3DenoisingStage._run_full_loop``
  and ``_run_image_loop``, :func:`run_request`).
- Options (``sglang_tpu/envs.py``, each off by default but ``_SHARD_ADALN``):
  ``SGLANG_TPU_OPT_H3_MEGAKERNEL_ROWS``: rows a device the packed sequence
  pads to, the fewest listed a request fits. ``_STATIC_STRUCTURE``: the host live length picks a static loop
  structure (``op.static_structure``, one program per padded row count and
  structure) where ``op.structured_tiling`` has one, the generic walk elsewhere. Those
  structured calls take the kernel levers that keep the bits
  (:data:`DEFAULT_LEVERS`) where ``op.lever_applies``, and the flagged
  ones (``_WIDE_KV`` or ``_WIDE_KV_ONLINE``, ``_SUM_VOUCH``) and tiling bounds
  (``_TILING``) there too. ``_IMAGE_SPAN_Q_TILES``: on the image pipeline only,
  the generic walk takes query tiles of several devices' rows
  (``tiling.Tiling.span_q_tiles``), which changes rounding. ``_VOUCH``: the op
  is the vouched variant
  (``op.local_vouched_stack``): each step after a request's first also tries
  at a fixed max the heads the request's previous step vouched for and
  checks its own peaks (with ``_SUM_VOUCH``: its softmax row sums) on device,
  recomputing the step with the proven layers only if a tried head left the
  bound; the heads live on the stack from the start to the end of one
  request's denoise loop. ``_SHARD_ADALN`` (on every rank): each rank keeps
  the ``adaln_proj`` of a contiguous share of the blocks (the other blocks'
  weights are freed before packing); each call projects its share's tables
  and one all-gather over the sequence-parallel group (every rank) puts all
  of them in block order: the replicated path's tables bit for bit for an
  AdaLN input that is the same on every rank (checked on the device at
  startup, on a fixed input).
- Upstream PR or issue: the target seam is a shared DiT megakernel
  (block-stack) integration seam in multimodal_gen, mirroring srt's
  ``plugin_kernels`` spec and ``kernel_plugins`` binding. A kernel declares
  its requirements and the features it accepts, and every other feature
  (FSDP, offload, torch.compile, Cache-DiT, step caching, LoRA, weight
  updates, sparse attention) is refused; one binding validates at startup,
  agrees across ranks, replaces the blocks after load and dispatches with
  fallback, with seams for platform-provided sequence padding and
  per-request denoise hooks (``begin_request`` / ``end_request``). These
  hooks move onto it.
  Tracking issue: https://github.com/sgl-project/sglang-torchtpu/issues/2498
- Remove when: the torch_tpu block path reaches the kernel's speed, or that
  seam lands.
"""

from __future__ import annotations

import dataclasses
import functools
import weakref

import torch
from torch import nn

from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger
from sglang_tpu.envs import envs
from sglang_tpu.multimodal_gen.minimax_h3.megakernel import bounds, layout, pack

logger = init_logger(__name__)

# model.__dict__ entry: the H3MegakernelStack once packed, None once refused.
_STATE = "_tpu_h3_megakernel"
# One registered op a process: a second registration of a name fails.
_OPS: dict = {}
# The support vote of a rank that can run the kernel and asks for sharded
# AdaLN projections, in place of None (_ranks_agree_sharded).
_SHARD_VOTE = (
    "asks for sharded AdaLN projections (SGLANG_TPU_OPT_H3_MEGAKERNEL_SHARD_ADALN)"
)
# kernel.head_words packs a layer's fixed-max head flags in two 32-bit words.
MAX_HEADS = 64
# Margin on a request's previous step's q/k bound for the heads a vouched
# step tries at a fixed max (SGLANG_TPU_OPT_H3_MEGAKERNEL_VOUCH). Any value
# >= 0 keeps every step exact; a lower one only adds recomputed steps.
VOUCH_MARGIN = 1.1
# The share of a host's free memory its ranks stage their blocks through at
# once (_host_waves); the rest is headroom for everything else on the host.
_HOST_HEADROOM = 0.8
# The packed builders' padding once a DiT is packed (pad_to_kernel_rows).
_kernel_padding = None
# The kernel levers (of op.LEVERS) the static-structure calls always take,
# each where op.lever_applies: they keep the bits. The key
# grouping (wide_kv or wide_kv_online) goes with the tiling, and sum_vouch
# changes rounding, so those three are flags.
DEFAULT_LEVERS = frozenset(
    {
        "lean_cut",
        "split_items",
        "epilogue_chunks",
        "modulate_pieces",
        "prefetch_down",
        "uniform_adaln",
        "zero_ahead",
        "mask_scores",
        "cast_first",
        "step_tables",
        "slab_modulate",
    }
)
_LEVER_FLAGS = {
    "wide_kv": envs.SGLANG_TPU_OPT_H3_MEGAKERNEL_WIDE_KV,
    "wide_kv_online": envs.SGLANG_TPU_OPT_H3_MEGAKERNEL_WIDE_KV_ONLINE,
    "sum_vouch": envs.SGLANG_TPU_OPT_H3_MEGAKERNEL_SUM_VOUCH,
}


@dataclasses.dataclass(frozen=True)
class Options:
    """The megakernel options of this rank's environment, read once
    (:func:`read_options`): the op and the stack take these.

    Attributes:
      structured: The static-structure option.
      levers: The structured calls' kernel levers, without those that would
        change nothing (``op.effective_levers``); empty unless structured.
      tiling_overrides: The structured calls' tiling bounds
        (``op.parse_tiling``); empty unless structured.
      vouch_margin: The vouched heads' margin, or None: the proven layers
        only.
      shard_adaln: Each rank keeps a share of the AdaLN projections.
      rows: Rows a device to pad to, fewest first (:func:`parse_rows`): a
        request takes the fewest it fits; empty, or a request none holds:
        ``tiling.padded_rows``.
      span_q_tiles: The image pipeline's generic walk takes query tiles of
        several devices' rows; never set on a video server.
      trace: The kernel's xprof trace regions (profiling only).
    """

    structured: bool = False
    levers: frozenset = frozenset()
    tiling_overrides: tuple = ()
    vouch_margin: float | None = None
    shard_adaln: bool = False
    rows: tuple = ()
    span_q_tiles: bool = False
    trace: int = 0


# The kernel tiles whole multiples of 128 rows a device.
_MIN_ROWS = 128


def parse_rows(values) -> tuple:
    """``SGLANG_TPU_OPT_H3_MEGAKERNEL_ROWS``' row counts (strings or ints),
    sorted, each once.

    Raises:
      ValueError: On a count that is not a whole number, or is below
        ``_MIN_ROWS``: no request pads to it. A thousands separator splits a
        count into such pieces ("4,864" reads as 4 and 864).
    """
    expected = (
        "SGLANG_TPU_OPT_H3_MEGAKERNEL_ROWS takes row counts separated by commas,"
        f" each at least {_MIN_ROWS} and without a thousands separator (4864, not"
        f" 4,864); got {values}"
    )
    try:
        rows = tuple(sorted({int(value) for value in values or ()}))
    except ValueError as error:
        raise ValueError(expected) from error
    if rows and rows[0] < _MIN_ROWS:
        raise ValueError(expected)
    return rows


def _image_span_q_tiles() -> bool:
    """``SGLANG_TPU_OPT_H3_MEGAKERNEL_IMAGE_SPAN_Q_TILES``, on the image
    pipeline only: video servers keep one device's rows a query tile."""
    if not envs.SGLANG_TPU_OPT_H3_MEGAKERNEL_IMAGE_SPAN_Q_TILES.get():
        return False
    from sglang.multimodal_gen.configs.pipeline_configs.minimax_h3_image import (
        MiniMaxH3ImagePipelineConfig,
    )
    from sglang.multimodal_gen.runtime.server_args import get_global_server_args

    if isinstance(
        get_global_server_args().pipeline_config, MiniMaxH3ImagePipelineConfig
    ):
        return True
    logger.warning(
        "SGLANG_TPU_OPT_H3_MEGAKERNEL_IMAGE_SPAN_Q_TILES applies to the "
        "MiniMax-H3 image pipeline only; ignored on this server"
    )
    return False


def read_options() -> Options:
    """This rank's megakernel options.

    Raises:
      ValueError: On row counts or tiling bounds that do not parse or a lever
        set no call takes (``parse_rows``, ``op.parse_tiling``,
        ``op.check_levers``).
    """
    structured = envs.SGLANG_TPU_OPT_H3_MEGAKERNEL_STATIC_STRUCTURE.get()
    margin = VOUCH_MARGIN if envs.SGLANG_TPU_OPT_H3_MEGAKERNEL_VOUCH.get() else None
    levers, overrides = frozenset(), ()
    if structured:
        from sglang_tpu.multimodal_gen.minimax_h3.megakernel import op as stack_op

        flagged = (name for name, flag in _LEVER_FLAGS.items() if flag.get())
        levers = DEFAULT_LEVERS | frozenset(flagged)
        stack_op.check_levers(levers)
        levers = stack_op.effective_levers(levers, margin is not None)
        overrides = stack_op.parse_tiling(
            envs.SGLANG_TPU_OPT_H3_MEGAKERNEL_TILING.get()
        )
    return Options(
        structured=structured,
        levers=levers,
        tiling_overrides=overrides,
        vouch_margin=margin,
        shard_adaln=envs.SGLANG_TPU_OPT_H3_MEGAKERNEL_SHARD_ADALN.get(),
        rows=parse_rows(envs.SGLANG_TPU_OPT_H3_MEGAKERNEL_ROWS.get()),
        span_q_tiles=_image_span_q_tiles(),
        # Profiling only: the kernel's xprof trace regions (kernel.stack trace).
        trace=max(0, envs.SGLANG_TPU_MK_TRACE_REGIONS.get()),
    )


def _tpu_device_kind() -> str:
    """The TPU's device kind, as Pallas spells it ("TPU7x" on v7x)."""
    from sglang_tpu.pallas_export import get_pallas_tpu_device_kind

    return get_pallas_tpu_device_kind()


def _sparse_backend(server_args) -> str | None:
    """The H3 DiT's selected attention backend, if it is a sparse one."""
    resolve = getattr(
        server_args.pipeline_config, "resolve_transformer_attention_backend", None
    )
    backend = resolve(server_args) if resolve is not None else None
    if backend is not None and backend.is_sparse:
        return str(backend)
    return None


def unsupported_reason(model, options: Options) -> str | None:
    """Why this rank cannot run ``model``'s blocks through the kernel with
    ``options``, or None. sglang's server arguments must be set (a missing
    global raises, which the vote counts as a refusal)."""
    from torch.distributed.tensor import DTensor

    from sglang.multimodal_gen import envs as gen_envs
    from sglang.multimodal_gen.runtime.distributed.parallel_state import (
        get_ring_ctx,
        get_tp_world_size,
        get_ulysses_ctx,
        get_world_rank,
        get_world_size,
    )
    from sglang.multimodal_gen.runtime.layers.linear import UnquantizedLinearMethod
    from sglang.multimodal_gen.runtime.managers.memory_managers.component_residency import (
        RESIDENT,
    )
    from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise_offload import (
        is_layerwise_offloaded_module,
    )
    from sglang.multimodal_gen.runtime.models.dits import minimax_h3 as dit
    from sglang.multimodal_gen.runtime.platforms import current_platform
    from sglang.multimodal_gen.runtime.server_args import get_global_server_args

    if not current_platform.is_tpu():
        return "not a TPU platform"
    kind = _tpu_device_kind()
    if kind != "TPU7x":
        # Tiled and checked for TPU7x's 64 MiB of VMEM a core only.
        return f"the kernel is built for TPU7x, not {kind}"
    ulysses, ulysses_rank = get_ulysses_ctx()
    if get_ring_ctx()[0] != 1 or get_tp_world_size() != 1:
        return "needs ring degree 1 and TP 1"
    if ulysses < 2 or ulysses != get_world_size():
        return f"needs Ulysses over the whole world ({ulysses} of {get_world_size()})"
    if ulysses_rank != get_world_rank():
        return "Ulysses rank differs from the world (Pallas mesh) rank"
    if model.adaln_cache is not None or model.adaln_t_table is not None:
        return "AdaLN cache or curve AdaLN"
    server_args = get_global_server_args()
    if getattr(server_args, "minimax_h3_adaln_cache_path", None) or getattr(
        server_args, "minimax_h3_adaln_online", False
    ):
        return "AdaLN cache (--minimax-h3-adaln-cache-path / --minimax-h3-adaln-online)"
    for flag in (
        "use_fsdp_inference",
        "dit_cpu_offload",
        "dit_layerwise_offload",
        "enable_torch_compile",
    ):
        if getattr(server_args, flag, False):
            return f"--{flag.replace('_', '-')}"
    if getattr(server_args, "lora_path", None):
        return "LoRA"
    if getattr(server_args, "comfyui_mode", False):
        # MiniMaxH3ComfyUIStepStage runs the DiT outside run_request's
        # per-request refusals.
        return "--comfyui-mode"
    if server_args.residency_mode("transformer") != RESIDENT:
        return "the transformer is not resident on device"
    if server_args.pipeline_config.uses_subblock_attention(server_args):
        return "sub-block sparse attention backend"
    sparse = _sparse_backend(server_args)
    if sparse is not None:
        # The kernel runs dense attention.
        return f"sparse attention backend {sparse}"
    if gen_envs.SGLANG_CACHE_DIT_ENABLED or is_layerwise_offloaded_module(model):
        return "Cache-DiT or layerwise offload"
    for block in model.blocks:
        if type(block) is not dit.MiniMaxH3DiTBlock or block.adaln_proj is None:
            return f"unsupported block {type(block).__name__}"
        if block.attn.hybrid is not None or block.attn.to_gate_compress is not None:
            return "hybrid or sparse attention"
        for module in (*_projections(block), block.adaln_proj.linear):
            weight = module.weight
            if (
                isinstance(weight, DTensor)
                or weight.dtype != torch.bfloat16
                or weight.device.type == "cpu"
                or not isinstance(module.quant_method, UnquantizedLinearMethod)
            ):
                return (
                    "projections are not plain bf16 device tensors "
                    "(FSDP, offload, quantization)"
                )
    from sglang_tpu.multimodal_gen.minimax_h3.megakernel import op as stack_op

    config = pack.config_from_arch(model.arch, len(model.blocks), ulysses)
    if config.heads > MAX_HEADS:
        return (
            f"{model.arch.num_attention_heads} heads pad to {config.heads} at "
            f"Ulysses {ulysses}, over the kernel's {MAX_HEADS}"
        )
    try:
        # The (padded) heads split over the ranks and the widths tile (any
        # 128 rows).
        stack_op.STACK_TILING.fit(config, 128, ulysses)
    except ValueError as error:
        return str(error)
    for rows in options.rows:
        try:
            stack_op.STACK_TILING.fit(config, rows, ulysses)
        except ValueError as error:
            return f"SGLANG_TPU_OPT_H3_MEGAKERNEL_ROWS={rows}: {error}"
    return None


def _projections(block) -> tuple[nn.Module, ...]:
    return (block.attn.qkv_proj, block.attn.out_proj, block.mlp.fc1, block.mlp.fc2)


def _gather(value) -> list:
    """``value`` from every world rank, over the CPU group."""
    import torch.distributed as dist

    from sglang.multimodal_gen.runtime.distributed.parallel_state import (
        get_world_group,
    )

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
        (f"rank {rank}: {why}" for rank, why in enumerate(_gather(reason)) if why),
        None,
    )


def _ranks_agree_sharded(reason: str | None) -> tuple[str | None, bool]:
    """:func:`_ranks_agree` for a rank asking for sharded AdaLN projections:
    ``(refusal, shard)``.

    Such a rank votes ``_SHARD_VOTE`` where it would vote None. A rank without
    the option votes as before and reads that vote as a refusal, so every rank
    decides alike: the ranks shard when all of them asked, and all of them
    leave the kernel off when only some did (they would otherwise disagree on
    the per-step all-gather).
    """
    votes = _gather(reason or _SHARD_VOTE)
    refusal = next(
        (
            f"rank {rank}: {why}"
            for rank, why in enumerate(votes)
            if why and why != _SHARD_VOTE
        ),
        None,
    )
    if refusal is None and any(why != _SHARD_VOTE for why in votes):
        refusal = "SGLANG_TPU_OPT_H3_MEGAKERNEL_SHARD_ADALN is set on some ranks only"
    return refusal, refusal is None


def _try(what: str, step, *args, **kwargs) -> tuple[object, str | None]:
    """``step``'s result and None, or None and why it raised: a rank must not
    leave its peers waiting in the next collective."""
    try:
        return step(*args, **kwargs), None
    except Exception as error:  # noqa: BLE001 - reported to every rank
        logger.exception("MiniMax H3 megakernel: %s failed", what)
        return None, f"{what}: {type(error).__name__}: {error}"


def _host_available() -> int:
    """Bytes this process may still allocate on the host: the smaller of the
    machine's available memory and its cgroup's headroom (a pod's limit)."""
    import psutil

    available = psutil.virtual_memory().available
    for limit_path, usage_path in (
        ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory.current"),
        (
            "/sys/fs/cgroup/memory/memory.limit_in_bytes",
            "/sys/fs/cgroup/memory/memory.usage_in_bytes",
        ),
    ):
        try:
            with open(limit_path) as limit, open(usage_path) as usage:
                limit_text, usage_text = limit.read().strip(), usage.read().strip()
        except OSError:
            continue
        if limit_text.isdigit() and usage_text.isdigit():
            available = min(available, max(0, int(limit_text) - int(usage_text)))
        break
    return available


def _host_waves(need: int) -> tuple[int, int]:
    """(this rank's wave, waves): the ranks of a host stage their blocks
    through its memory as many at a time as fit in ``_HOST_HEADROOM`` of what
    is free."""
    import socket

    from sglang.multimodal_gen.runtime.distributed.parallel_state import (
        get_world_group,
    )

    infos = _gather((socket.gethostname(), need, _host_available()))
    me, mine, waves = get_world_group().rank_in_group, 0, 1
    for host in sorted({info[0] for info in infos}):
        ranks = [rank for rank, info in enumerate(infos) if info[0] == host]
        free = min(infos[rank][2] for rank in ranks)
        most = max(max(infos[rank][1] for rank in ranks), 1)
        per_wave = max(1, int(_HOST_HEADROOM * free) // most)
        waves = max(waves, -(-len(ranks) // per_wave))
        if me in ranks:
            mine = ranks.index(me) // per_wave
    return mine, waves


def _pack_on_every_rank(blocks, config) -> dict[str, torch.Tensor]:
    """``pack.pack_blocks`` through host memory, a wave of ranks at a time.

    A rank that fails still joins every barrier, and then every rank raises:
    the ranks that packed have freed their blocks, so there is no torch path
    to fall back to.
    """
    import torch.distributed as dist

    from sglang.multimodal_gen.runtime.distributed.parallel_state import (
        get_world_group,
    )

    group = get_world_group()
    mine, waves = _host_waves(pack.device_bytes(blocks))
    weights, error = None, None
    for wave in range(waves):
        if wave == mine:
            weights, error = _try(
                "packing", pack.pack_blocks, blocks, config, stage_on_host=True
            )
        if group.world_size > 1:
            dist.barrier(group=group.cpu_group)
    failed = _ranks_agree(error)
    if failed is not None:
        raise RuntimeError(f"MiniMax H3 megakernel: packing failed ({failed})")
    return weights


# Row counts whose padding warning was logged (padded_seq_len).
_UNFIT_ROWS: set = set()


def padded_seq_len(
    used: int,
    *,
    devices: int,
    config,
    rows: tuple = (),
    structured: bool = False,
    overrides: tuple = (),
) -> int:
    """Packed rows for ``used`` live rows: ``devices`` times the fewest of
    ``rows`` (rows a device) the request fits, else the kernel's
    ``padded_rows`` (rows a device grow by 128 until its tiles are large
    enough). ``structured`` (the static-structure option, with its tiling
    ``overrides``): also ``padded_rows`` where the listed count would leave a
    structured call a query tile of padding (``op.leaves_query_tile``), and
    ``op.STRUCTURED_ROWS`` replaces some of its row counts."""
    from sglang_tpu.multimodal_gen.minimax_h3.megakernel import op as stack_op
    from sglang_tpu.multimodal_gen.minimax_h3.megakernel import tiling as tl

    if rows:
        fits = [count for count in rows if used <= count * devices]
        sparse = (
            bool(fits)
            and structured
            and stack_op.leaves_query_tile(used, devices, min(fits), config, overrides)
        )
        if fits and not sparse:
            return min(fits) * devices
        if not fits and rows not in _UNFIT_ROWS:
            _UNFIT_ROWS.add(rows)
            logger.warning(
                "MiniMax H3 megakernel: a request of %d rows does not fit "
                "SGLANG_TPU_OPT_H3_MEGAKERNEL_ROWS=%s a device; such requests pad "
                "by the kernel's rule instead",
                used,
                ",".join(map(str, rows)),
                main_process_only=True,
            )
    padded = tl.padded_rows(used, devices, stack_op.ROWS_TILING, config)
    if structured:
        padded = devices * stack_op.STRUCTURED_ROWS.get(
            (devices, padded // devices), padded // devices
        )
    return padded


def _use_kernel_padding(devices: int, config, options: Options) -> None:
    """Point the packed builders' padding at the kernel's row count."""
    global _kernel_padding
    _kernel_padding = functools.partial(
        padded_seq_len,
        devices=devices,
        config=config,
        rows=options.rows,
        structured=options.structured,
        overrides=options.tiling_overrides,
    )


@dataclasses.dataclass(frozen=True)
class AdalnShard:
    """This rank's share of the blocks' AdaLN projections
    (``SGLANG_TPU_OPT_H3_MEGAKERNEL_SHARD_ADALN``): blocks ``[first, end)`` of
    ``layers``, ``per_rank`` a rank (``pack.adaln_block_range``); the
    projections' ``(expand_ratio, modality_num, hidden_size)``, which shape a
    rank's zero tables; and the projection bytes it kept and freed."""

    rank: int
    devices: int
    layers: int
    first: int
    end: int
    per_rank: int
    table_shape: tuple[int, int, int]
    kept: int
    freed: int


def _shard_group():
    """The group the AdaLN tables are all-gathered over: sglang's
    sequence-parallel group. Under the support check (Ulysses over the whole
    world, ring 1, TP 1) it holds every rank, and its device group already
    runs a device all-gather every step (the DiT's output gather in
    ``MiniMaxH3DiTModel.forward``)."""
    from sglang.multimodal_gen.runtime.distributed.parallel_state import (
        get_sp_group,
    )

    return get_sp_group()


def _all_gather_tables(
    local: torch.Tensor, out: torch.Tensor | None = None
) -> torch.Tensor:
    """Every rank's ``local`` concatenated along dim 0 in rank order, over the
    sequence-parallel group's device group (:func:`_shard_group`):
    ``GroupCoordinator.all_gather``'s device path (dim 0), without its CPU
    shared-memory branch. ``out``: the ``[ranks * k, ...]`` result buffer,
    else a new one."""
    from sglang.multimodal_gen.runtime.distributed.utils import all_gather_single

    group = _shard_group()
    if out is None:
        out = local.new_empty((group.world_size * local.shape[0], *local.shape[1:]))
    all_gather_single(out, local, group=group.device_group)
    return out


def _shard_probe(proj) -> torch.Tensor:
    """The startup check's AdaLN input: two fixed random rows on the
    projections' device, the same on every rank and unrelated to requests."""
    weight = proj.linear.weight
    generator = torch.Generator().manual_seed(0)
    probe = torch.randn(2, weight.shape[1], generator=generator)
    return probe.to(dtype=weight.dtype, device=weight.device)


def _shard_adaln_projs(blocks, devices: int):
    """``(shard, (tables, local, out))``: keep this rank's share of
    ``blocks``' AdaLN projections and free the other blocks' (their
    parameters drop to empty tensors, as packing drops the projections it
    copies, so nothing that still holds the blocks keeps the memory).

    Also everything the startup check needs before its all-gather, so that
    nothing a rank could fail on runs between the vote on this step and that
    collective: ``tables``, every block's replicated tables of a fixed input
    (:func:`_shard_probe`), built before the freeing; ``local``, this rank's
    share of that input's tables, built after it from the kept projections;
    and ``out``, the all-gather's result buffer. The device is synchronized
    last, so an asynchronous device error surfaces here."""
    group = _shard_group()
    if group.world_size != devices:
        raise RuntimeError(
            f"the sequence-parallel group has {group.world_size} ranks, the world "
            f"{devices}"
        )
    rank = group.rank_in_group
    first, end, per_rank = pack.adaln_block_range(len(blocks), devices, rank)
    proj = blocks[0].adaln_proj
    table_shape = (proj.expand_ratio, proj.modality_num, proj.hidden_size)
    probe = _shard_probe(proj)
    with torch.no_grad():
        tables = pack.adaln_tables([block.adaln_proj for block in blocks], probe)
    # No copy into a weight may still be running when its memory goes.
    pack._sync(probe.device)
    kept = freed = 0
    for index, block in enumerate(blocks):
        for param in block.adaln_proj.parameters():
            size = param.numel() * param.element_size()
            if first <= index < end:
                kept += size
            else:
                freed += size
                param.data = torch.empty(0, dtype=param.dtype, device=param.device)
    with torch.no_grad():
        local = pack.adaln_share(
            [block.adaln_proj for block in blocks[first:end]],
            probe,
            per_rank=per_rank,
            table_shape=table_shape,
        )
    out = local.new_empty((devices * per_rank, *local.shape[1:]))
    pack._sync(probe.device)
    shard = AdalnShard(
        rank=rank,
        devices=devices,
        layers=len(blocks),
        first=first,
        end=end,
        per_rank=per_rank,
        table_shape=table_shape,
        kept=kept,
        freed=freed,
    )
    return shard, (tables, local, out)


def _check_shard(shard: AdalnShard, tables, local, out) -> str | None:
    """The startup check's collective: None if the per-step all-gather of
    every rank's ``local`` gives ``tables`` bit for bit (every block's,
    whichever rank holds it), else why not. It starts with the all-gather:
    every rank enters it, as all of them passed :func:`_shard_adaln_projs`."""
    got = _all_gather_tables(local, out)[: shard.layers]
    if got.shape != tables.shape or got.dtype != tables.dtype:
        return f"gathered tables {tuple(got.shape)} {got.dtype}, want {tuple(tables.shape)} {tables.dtype}"
    if not torch.equal(got.view(torch.int16), tables.view(torch.int16)):
        return "the gathered AdaLN tables differ from the replicated ones"
    return None


def _shard_on_every_rank(blocks, devices: int) -> AdalnShard:
    """Shard the blocks' AdaLN projections over the ranks (all of them asked;
    :func:`enable`), before packing: the freed projections are neither
    staged nor moved back. Then check, on the device, that the per-step
    all-gather gives the replicated tables of a fixed input bit for bit.

    Two steps, each a ``_try`` and a vote on the CPU group: sharding (which
    builds the check's inputs) and the check. A rank's failure in the first
    step reaches every rank through its vote before any rank enters the
    device all-gather of the second, so no rank waits in a collective its
    peers skip; a failure or a difference in the second is voted on too. A
    rank that fails has freed some projections, so every rank raises."""
    result, error = _try(
        "sharding the AdaLN projections", _shard_adaln_projs, blocks, devices
    )
    failed = _ranks_agree(error)
    if failed is None:
        shard, check = result
        del result
        why, error = _try(
            "checking the sharded AdaLN tables", _check_shard, shard, *check
        )
        del check
        failed = _ranks_agree(error or why)
    if failed is not None:
        raise RuntimeError(
            f"MiniMax H3 megakernel: sharding the AdaLN projections failed ({failed})"
        )
    first, end = shard.first, shard.end
    logger.info(
        "MiniMax H3 megakernel: AdaLN projections sharded over %d ranks, %d "
        "blocks a rank: rank %d keeps %s (%.2f GiB on the device) and freed "
        "%.2f GiB; each step all-gathers the %d ranks' tables over the "
        "sequence-parallel group (checked: the replicated tables of a fixed "
        "input, bit for bit)",
        devices,
        shard.per_rank,
        shard.rank,
        f"blocks {first}-{end - 1}" if end > first else "no block",
        shard.kept / 2**30,
        shard.freed / 2**30,
        devices,
        main_process_only=False,
        local_main_process_only=False,
    )
    return shard


class _Vouching:
    """One request's vouched heads, on device, from the start to the end of
    its denoise loop: ``heads`` ([L, heads] int32), the heads its next step
    tries at a fixed max (its last step's vouched heads; zeros before its
    first step), ``tally`` ([2] int32), its recomputed steps and the heads
    its steps ran at a fixed max beyond the proven layers (the op's count, the
    zero ones of ``pack.padded_heads`` too), and ``start``, the stack's calls
    before its first step."""

    __slots__ = ("request_id", "heads", "tally", "start")

    def __init__(
        self, request_id, heads: torch.Tensor, tally: torch.Tensor, start: int
    ):
        self.request_id = request_id
        self.heads = heads
        self.tally = tally
        self.start = start


def _tensor_version(tensor: torch.Tensor) -> int | None:
    """Version counter for mutation detection; ``None`` for inference-mode
    tensors, which do not track version counters and cannot be mutated outside
    their creating ``inference_mode`` scope."""
    return None if tensor.is_inference() else tensor._version


class H3MegakernelStack(nn.Module):
    """``model.blocks[0]`` once packed: every block of a step in one op call.

    It takes the block keyword arguments sglang's forward passes each block
    and holds each block's ``adaln_proj`` (resident, run on every call) and
    the packed weights (non-persistent buffers). ``options`` (the server's,
    :func:`read_options`): with the static-structure option the op also
    takes the static structure of each call's host live length
    (:meth:`structure`); with a vouch margin the op is the vouched variant
    and the stack holds the running request's vouched heads between
    :meth:`begin_request` and :meth:`end_request`. With ``adaln_shard`` it
    holds this rank's share of the projections only and each call
    all-gathers the tables (``pack.sharded_adaln_tables``).
    """

    def __init__(
        self,
        model,
        adaln_projs,
        weights,
        op,
        config,
        *,
        devices: int,
        options: Options,
        adaln_shard: AdalnShard | None = None,
        real_heads: int | None = None,
    ) -> None:
        super().__init__()
        self.adaln = nn.ModuleList(adaln_projs)
        if len(self.adaln) > 1 and self.adaln[0].linear.weight.device.type == "tpu":
            pack.fuse_adaln_projs(self.adaln)
        self.adaln_shard = adaln_shard
        for name in layout.WEIGHT_ORDER:
            self.register_buffer(name, weights[name], persistent=False)
        self.head_dim = config.head_dim
        self.heads = config.heads
        # The model's own heads (pack.padded_heads may add zero ones).
        self.real_heads = real_heads or config.heads
        self.layers = config.layers
        # Plain attributes, not submodules: the op is a torch custom op and
        # the model owns this module.
        self.__dict__["op"] = op
        self.__dict__["_model"] = weakref.ref(model)
        self.__dict__["config"] = config
        self.__dict__["options"] = options
        self.devices = devices
        # (live length, rows a device) -> static structure, and the (rows a
        # device, static structure) pairs logged once each.
        self.__dict__["_structure_of"] = {}
        self.__dict__["_structures"] = set()
        self.calls = 0
        self._vouching: _Vouching | None = None
        # Within-request reuse of step-invariant derived operands (onehot, RoPE
        # cos/sin, and used). Enabled strictly between begin_request and
        # end_request (cleared in finally); nothing persists across requests.
        self.__dict__["_in_request"] = False
        self.__dict__["_cached_onehot"] = None
        self.__dict__["_cached_rope"] = None
        self.__dict__["_cached_used"] = None
        self.__dict__["_operand_reuse_hits"] = 0

    def _fresh_vouching(self, request_id) -> _Vouching:
        """No heads to try yet: the proven layers only."""
        device = self.q_norm.device
        return _Vouching(
            request_id,
            torch.zeros((self.layers, self.heads), dtype=torch.int32, device=device),
            torch.zeros(2, dtype=torch.int32, device=device),
            self.calls,
        )

    def begin_request(self, request_id) -> None:
        """A request's denoise loop starts: whatever an earlier one left is
        dropped, and its first step runs the proven layers only."""
        self._vouching = None
        self.__dict__["_in_request"] = True
        self.__dict__["_cached_onehot"] = None
        self.__dict__["_cached_rope"] = None
        self.__dict__["_cached_used"] = None
        self.__dict__["_operand_reuse_hits"] = 0
        if self.options.vouch_margin is not None:
            self._vouching = self._fresh_vouching(request_id)

    def end_request(self) -> tuple[int, int] | None:
        """The request's (recomputed steps, the model's heads its steps ran at
        a fixed max beyond the proven layers), read from device once, or None
        without vouching; its vouched heads are dropped.

        The op's count has the zero heads of ``pack.padded_heads`` too. Their
        q/k peaks are zero, so every step vouches them: each step after the
        first that kept its try ran as many of them as the last one vouched."""
        self.__dict__["_in_request"] = False
        self.__dict__["_cached_onehot"] = None
        self.__dict__["_cached_rope"] = None
        self.__dict__["_cached_used"] = None
        self.__dict__["_operand_reuse_hits"] = 0
        vouching, self._vouching = self._vouching, None
        if vouching is None:
            return None
        try:
            counts = vouching.tally
            if self.real_heads != self.heads:
                zero = vouching.heads[:, self.real_heads :].count_nonzero()
                counts = torch.cat((counts, zero.to(counts.dtype).view(1)))
            redone, ran, *zero = counts.tolist()
        except Exception:  # noqa: BLE001 - a failed loop's own error wins
            logger.warning("MiniMax H3 megakernel: no tally of the vouched heads")
            return None
        kept = max(self.calls - vouching.start - 1 - redone, 0)
        return int(redone), int(ran) - sum(zero) * kept

    def _vouching_for_call(self) -> _Vouching:
        """The running request's vouching, or a fresh one (kept nowhere) for
        a forward outside a request's denoise loop."""
        vouching = self._vouching
        if vouching is None:
            return self._fresh_vouching(None)
        current = _current_request_id()
        if current is not None and current != vouching.request_id:
            raise RuntimeError(
                f"MiniMax H3 megakernel: a forward of request {current} while "
                f"request {vouching.request_id} holds the vouched heads"
            )
        return vouching

    def packed_bytes(self) -> int:
        return sum(
            getattr(self, name).numel() * getattr(self, name).element_size()
            for name in layout.WEIGHT_ORDER
        )

    def operands(
        self,
        adaln_input: torch.Tensor,
        combined_indices: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        cu_seqlens: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        """``(onehot, cos, sin, tables, used)`` for this forward. Sharded,
        every rank all-gathers the tables here on every call, the same
        collective in the same place on all of them."""
        shard = self.adaln_shard
        if shard is None:
            tables = pack.adaln_tables(self.adaln, adaln_input)
        else:
            tables = pack.sharded_adaln_tables(
                self.adaln,
                adaln_input,
                per_rank=shard.per_rank,
                layers=shard.layers,
                table_shape=shard.table_shape,
                gather=_all_gather_tables,
            )
        if self._in_request:
            oh_ver = _tensor_version(combined_indices)
            cached_oh = self._cached_onehot
            if (
                cached_oh is not None
                and cached_oh[0] is combined_indices
                and cached_oh[1] == oh_ver
            ):
                onehot = cached_oh[2]
                self.__dict__["_operand_reuse_hits"] += 1
            else:
                onehot = pack.table_onehot(combined_indices)
                self.__dict__["_cached_onehot"] = (combined_indices, oh_ver, onehot)
            rope_ver = _tensor_version(cos_sin_cache)
            cached_rope = self._cached_rope
            if (
                cached_rope is not None
                and cached_rope[0] is cos_sin_cache
                and cached_rope[1] == rope_ver
            ):
                cos, sin = cached_rope[2], cached_rope[3]
                self.__dict__["_operand_reuse_hits"] += 1
            else:
                cos, sin = pack.rope_tables(cos_sin_cache, self.head_dim)
                self.__dict__["_cached_rope"] = (cos_sin_cache, rope_ver, cos, sin)
            cu_ver = _tensor_version(cu_seqlens)
            cached_used = self._cached_used
            if (
                cached_used is not None
                and cached_used[0] is cu_seqlens
                and cached_used[1] == cu_ver
            ):
                used = cached_used[2]
                self.__dict__["_operand_reuse_hits"] += 1
            else:
                # [0, used, total]: rows from used on are trailing padding.
                used = cu_seqlens[1:2].to(torch.int32)
                self.__dict__["_cached_used"] = (cu_seqlens, cu_ver, used)
        else:
            onehot = pack.table_onehot(combined_indices)
            cos, sin = pack.rope_tables(cos_sin_cache, self.head_dim)
            # [0, used, total]: rows from used on are trailing padding.
            used = cu_seqlens[1:2].to(torch.int32)
        return onehot, cos, sin, tables, used

    def structure(self, cu_seqlens_host, rows: int) -> int:
        """The static structure of a call over ``rows`` a device: that of the
        host live length (``op.static_structure``, from the op's own call
        plan, kept per live length and row count); 0, the generic walk, where
        the op takes none or the host bounds give no live length."""
        from sglang_tpu.multimodal_gen.minimax_h3.megakernel import op as stack_op

        total = rows * self.devices
        bounds = tuple(int(bound) for bound in cu_seqlens_host or ())
        if len(bounds) != 3 or bounds[2] != total or not 0 < bounds[1] <= total:
            shape, why = 0, f"host bounds {cu_seqlens_host} give no live length"
        else:
            key = (bounds[1], rows)
            if key not in self._structure_of:
                self._structure_of[key] = stack_op.static_structure(
                    bounds[1],
                    self.devices,
                    rows,
                    self.config,
                    self.options.levers,
                    self.options.tiling_overrides,
                )
            shape = self._structure_of[key]
            why = None
            if not shape:
                why = (
                    f"no static structure for live length {bounds[1]} at {rows} "
                    f"rows a device, {self.devices} devices"
                )
        if (rows, shape) not in self._structures:
            self._structures.add((rows, shape))
            if why is None:
                logger.info(
                    "MiniMax H3 megakernel: %d rows a device; live length %d "
                    "runs the loops of static live length %d (one program for "
                    "every live length of that structure)",
                    rows,
                    bounds[1],
                    shape,
                )
            else:
                logger.info("MiniMax H3 megakernel: %s; the generic walk", why)
        return shape

    def _check_model(self) -> None:
        model = self._model()
        if model is None:
            return
        blocks = model._modules.get("blocks")
        if (
            not isinstance(blocks, nn.ModuleList)
            or len(blocks) != 1
            or blocks[0] is not self
        ):
            raise RuntimeError(
                "MiniMax H3 megakernel: the DiT's blocks changed after packing "
                "(Cache-DiT?); unset SGLANG_TPU_ENABLE_H3_MEGAKERNEL to use it"
            )
        backend = getattr(model, "_resolved_attention_backend", None)
        if backend is not None and backend.is_sparse:
            raise RuntimeError(
                f"MiniMax H3 megakernel runs dense attention; {backend} is sparse"
            )

    def forward(
        self,
        hidden: torch.Tensor,
        *,
        adaln_input: torch.Tensor,
        combined_indices: torch.Tensor,
        rope_cache: tuple[torch.Tensor, torch.Tensor],
        cu_seqlens: torch.Tensor,
        cu_seqlens_host: tuple[int, ...] | None = None,
        max_seqlen: int = 0,
        subblock_sparse_query_block_mask: torch.Tensor | None = None,
        ulysses_active: bool = False,
        ring_active: bool = False,
        adaln_params: tuple[torch.Tensor, ...] | None = None,
        block_adaln_params: tuple[tuple[torch.Tensor, ...], ...] | None = None,
    ) -> torch.Tensor:
        """Every block on this rank's rows. The live length comes from
        ``cu_seqlens`` on device; the host bounds only pick the static
        structure under the static-structure option."""
        del max_seqlen
        self._check_model()
        if (
            ring_active
            or not ulysses_active
            or adaln_params is not None
            or block_adaln_params is not None
            or subblock_sparse_query_block_mask is not None
            or cu_seqlens.shape[0] != 3
            or hidden.shape[0] % 128
            or hidden.dtype != torch.bfloat16
        ):
            raise RuntimeError(
                "MiniMax H3 megakernel takes one bf16 segment plus trailing "
                "padding, a multiple of 128 rows a rank, under Ulysses without "
                "ring, sparse attention or cached AdaLN; got "
                f"{hidden.shape[0]} {hidden.dtype} rows and cu_seqlens of "
                f"{cu_seqlens.shape[0]}"
            )
        onehot, cos, sin, tables, used = self.operands(
            adaln_input, combined_indices, rope_cache[0], cu_seqlens
        )
        weights = tuple(getattr(self, name) for name in layout.WEIGHT_ORDER)
        structure = (
            (self.structure(cu_seqlens_host, hidden.shape[0]),)
            if self.options.structured
            else ()
        )
        if self.options.vouch_margin is None:
            out = self.op(
                hidden.contiguous(),
                onehot,
                cos,
                sin,
                tables,
                used,
                *weights,
                *structure,
            )
        else:
            vouching = self._vouching_for_call()
            out, heads, tally = self.op(
                hidden.contiguous(),
                onehot,
                cos,
                sin,
                tables,
                used,
                vouching.heads,
                vouching.tally,
                *weights,
                *structure,
            )
            # Device tensors only: the next step reads them on device.
            vouching.heads, vouching.tally = heads, tally
        self.calls += 1
        return out


def is_packed(model) -> bool:
    return model.__dict__.get(_STATE) is not None


def _world_size() -> int:
    from sglang.multimodal_gen.runtime.distributed.parallel_state import (
        get_world_size,
    )

    return get_world_size()


def _op_for(config, devices: int, options: Options):
    """The op of ``config``'s blocks; one a set of the options it takes."""
    key = (
        config,
        devices,
        options.structured,
        options.vouch_margin,
        options.levers,
        options.tiling_overrides,
        options.span_q_tiles,
        options.trace,
    )
    if key not in _OPS:
        from sglang_tpu.multimodal_gen.minimax_h3.megakernel import op as stack_op

        _OPS[key] = stack_op.build_stack_op(
            config,
            devices,
            structured=options.structured,
            vouch_margin=options.vouch_margin,
            levers=options.levers,
            tiling_overrides=options.tiling_overrides,
            span_q_tiles=options.span_q_tiles,
            trace=options.trace,
        )
    return _OPS[key]


def enable(model) -> bool:
    """Pack ``model``'s blocks and register the op, if every rank can."""
    if model.__dict__.get(_STATE, False) is not False:
        return is_packed(model)
    options, error = _try("reading the options", read_options)
    reason = None
    if options is not None:
        reason, error = _try("the support check", unsupported_reason, model, options)
    shard = envs.SGLANG_TPU_OPT_H3_MEGAKERNEL_SHARD_ADALN.get()
    if shard:
        reason, shard = _ranks_agree_sharded(error or reason)
    else:
        reason = _ranks_agree(error or reason)
    devices, config, stack_op = None, None, None
    if reason is None:
        devices = _world_size()
        config = pack.config_from_arch(model.arch, len(model.blocks), devices)
        # Register the op first: packing frees the blocks' projections.
        stack_op, error = _try("registering the op", _op_for, config, devices, options)
        reason = _ranks_agree(error)
    if reason is not None:
        unsplit = _unsplit_heads(model)
        if unsplit is not None:
            # allow_padded_heads let the DiT build without Ulysses splitting its
            # heads; its torch blocks cannot run.
            raise RuntimeError(
                f"MiniMax H3 megakernel off ({reason}), but {unsplit[0]} heads do "
                f"not split over Ulysses degree {unsplit[1]}: only the megakernel "
                "(which pads the heads) runs that layout"
            )
        logger.warning("MiniMax H3 megakernel off (%s); blocks run in torch.", reason)
        model.__dict__[_STATE] = None
        return False
    blocks = list(model.blocks)
    adaln_shard = _shard_on_every_rank(blocks, devices) if shard else None
    weights = _pack_on_every_rank(blocks, config)
    if adaln_shard is None:
        adaln_projs = [block.adaln_proj for block in blocks]
    else:
        adaln_projs = [
            block.adaln_proj for block in blocks[adaln_shard.first : adaln_shard.end]
        ]
    stack = H3MegakernelStack(
        model,
        adaln_projs,
        weights,
        stack_op,
        config,
        devices=devices,
        options=options,
        adaln_shard=adaln_shard,
        real_heads=model.arch.num_attention_heads,
    )
    model.blocks = nn.ModuleList([stack])
    model.__dict__[_STATE] = stack
    _use_kernel_padding(devices, config, options)
    _log_enabled(stack, devices, options)
    return True


def _log_enabled(stack: H3MegakernelStack, devices: int, options: Options) -> None:
    """The startup lines: what runs, which layers at a fixed max."""
    config = stack.config
    proof = bounds.fixed_max_layers(
        stack.q_norm,
        stack.k_norm,
        head_dim=config.head_dim,
        rope_dims=config.rope_dims,
    )
    if options.vouch_margin is None:
        vouched = ""
    elif "sum_vouch" in options.levers:
        # Levers come with the static-structure option, which imports op.
        from sglang_tpu.multimodal_gen.minimax_h3.megakernel import op as stack_op

        vouched = (
            "; from each request's second step, also at a fixed max the online "
            "layers' heads whose softmax row sums at a fixed max stayed "
            f"2^{stack_op.SUM_VOUCH_MARGIN:g} inside [2^-60, 2^104] in the request's "
            "previous step, checked on each step's own row sums (the step "
            "recomputed with the proven layers when one is out; structured calls "
            "at the sum_vouch row counts)"
        )
    else:
        vouched = (
            "; from each request's second step, also at a fixed max the online "
            "layers' heads the request's previous step's q/k peaks bound within it "
            f"by margin {options.vouch_margin:g}, checked on each step's own peaks "
            "(the step recomputed with the proven layers when one is out)"
        )
    logger.info(
        "MiniMax H3 megakernel on: %d blocks, Ulysses %d, %.2f GiB packed bf16 "
        "weights a device, rows a device %s; fixed-max softmax on the layers the "
        "q/k norm weights prove: %s%s",
        config.layers,
        devices,
        stack.packed_bytes() / 2**30,
        ", ".join(map(str, options.rows)) or "by padded_rows",
        proof.summary(),
        vouched,
    )
    heads = stack.real_heads
    if heads != config.heads:
        logger.info(
            "MiniMax H3 megakernel: %d heads do not split %d ways; the kernel "
            "runs %d (%d a device), the %d added heads with zero q, k, v and "
            "output-projection weights (exactly zero; %.2f GiB of the packed "
            "weights)",
            heads,
            devices,
            config.heads,
            config.heads // devices,
            config.heads - heads,
            (config.heads - heads)
            * config.head_dim
            * 4
            * config.hidden
            * config.layers
            * 2
            / 2**30,
        )
    if options.span_q_tiles:
        logger.info(
            "MiniMax H3 megakernel: image query tiles may span several devices' "
            "rows (SGLANG_TPU_OPT_H3_MEGAKERNEL_IMAGE_SPAN_Q_TILES; changes rounding)"
        )
    if options.structured:
        _log_structured(devices, config, options)


def _log_structured(devices: int, config, options: Options) -> None:
    from sglang_tpu.multimodal_gen.minimax_h3.megakernel import op as stack_op

    tilings = {
        rows: stack_op.structured_tiling(
            devices, rows, overrides=options.tiling_overrides, config=config
        )
        for rows in stack_op.structured_rows(devices)
    }
    tilings = {rows: tiling for rows, tiling in tilings.items() if tiling is not None}
    notes = [f"at {', '.join(map(str, tilings)) or 'no'} rows a device"]
    notes += [
        f"{new} rows a device where padded_rows gives {old}"
        for (count, old), new in stack_op.STRUCTURED_ROWS.items()
        if count == devices
    ]
    if stack_op.stack_kwargs(devices, 0).get("prefetch_down") is False:
        notes.append(
            "no phase C down-weight prefetch"
            + (
                " (but the prefetch_down lever)"
                if "prefetch_down" in options.levers
                else ""
            )
        )
    for lever in sorted(options.levers):
        at = [
            rows
            for rows, tiling in tilings.items()
            if stack_op.lever_applies(
                lever, devices, rows, tiling.fit(config, rows, devices)
            )
        ]
        notes.append(
            f"kernel lever {lever} at {', '.join(map(str, at)) or 'no'} rows a device"
        )
    if options.tiling_overrides:
        ignored = [
            rows
            for rows, tiling in tilings.items()
            if any(
                getattr(tiling, name) != value
                for name, value in options.tiling_overrides
            )
        ]
        notes.append(
            "tiling bounds "
            + ", ".join(f"{name}={value}" for name, value in options.tiling_overrides)
            + (
                f" (ignored at {', '.join(map(str, ignored))} rows a device: other "
                "query tiles or over VMEM)"
                if ignored
                else ""
            )
        )
    logger.info(
        "MiniMax H3 megakernel: static loop structure from each call's host "
        "live length: narrowed tail, cut key tile and dense walk (%s)",
        "; ".join(notes),
    )


def _packed_dit(module):
    """``module`` if it is a packed H3 DiT, else None (whole-model compile and
    FSDP, which would wrap it, are refused with the kernel)."""
    if isinstance(getattr(module, "__dict__", None), dict) and is_packed(module):
        return module
    return None


def request_refusal(batch) -> str | None:
    """Why a packed DiT cannot serve ``batch``: step caching (Cache-DiT is
    refused where it mounts, :func:`refuse_cache_dit`)."""
    params = batch.sampling_params
    if getattr(params, "enable_spectrum", False):
        return "Spectrum (step caching)"
    if getattr(params, "enable_teacache", False):
        return "TeaCache (step caching)"
    return None


def _request_id(batch) -> str:
    return str(getattr(batch, "request_id", None))


def _current_request_id() -> str | None:
    """The request of the forward context's batch, if it has one."""
    from sglang.multimodal_gen.runtime.managers.forward_context import (
        get_forward_context_or_none,
    )

    context = get_forward_context_or_none()
    batch = None if context is None else context.forward_batch
    return None if batch is None else _request_id(batch)


def _vouch_summary(tally: tuple[int, int] | None, calls: int) -> str:
    """The request log's vouching part ("" without vouching)."""
    if tally is None:
        return ""
    redone, ran = tally
    return (
        f"; {ran / max(calls, 1):.1f} heads a step at a fixed max beyond the "
        f"proven layers, {redone} step(s) recomputed with the proven layers only"
    )


def _packed_error(what: str) -> ValueError:
    return ValueError(
        "MiniMax H3 megakernel packed the DiT blocks' weights at load; "
        f"{what} cannot reach them. Restart without "
        "SGLANG_TPU_ENABLE_H3_MEGAKERNEL to use it."
    )


def _refuse_when_packed(what: str):
    def refuse(model, *args, **kwargs) -> None:
        if is_packed(model):
            raise _packed_error(what)

    return refuse


# The hooks; sglang_tpu.multimodal_gen.hooks registers them. Each forwards
# whatever its target takes, so a refused kernel leaves every call as it was,
# or fails startup where allow_padded_heads let through heads only it splits.


def _heads_need_kernel(heads: int, ulysses: int) -> bool:
    """Whether Ulysses ``ulysses`` cannot split ``heads`` but the kernel can
    run them padded (``pack.padded_heads``, at most ``MAX_HEADS``)."""
    return (
        ulysses > 1
        and heads % ulysses != 0
        and pack.padded_heads(heads, ulysses) <= MAX_HEADS
    )


def _unsplit_heads(model) -> tuple[int, int] | None:
    """``(heads, Ulysses degree)`` when :func:`allow_padded_heads` let
    ``model`` past the DiT's head check (TP 1, heads the Ulysses degree does
    not split, :func:`_heads_need_kernel`), else None."""
    from sglang.multimodal_gen.runtime.distributed.parallel_state import (
        get_tp_world_size,
        get_ulysses_ctx,
    )

    heads, ulysses = model.arch.num_attention_heads, get_ulysses_ctx()[0]
    if get_tp_world_size() == 1 and _heads_need_kernel(heads, ulysses):
        return heads, ulysses
    return None


def allow_padded_heads(validate, *args, **kwargs) -> None:
    """AROUND ``MiniMaxH3DiTModel._validate_ulysses_heads``: at TP 1, heads
    Ulysses cannot split pass when the megakernel can pad them (H3's 56 at
    Ulysses 16: 64, four a rank). :func:`enable` then raises unless the
    kernel replaces the blocks: their torch attention needs whole heads a
    rank."""
    if kwargs.get("tp_size") == 1 and _heads_need_kernel(
        kwargs["num_heads"], kwargs["ulysses_size"]
    ):
        return None
    return validate(*args, **kwargs)


def pack_after_load(result, model, *args, **kwargs) -> None:
    """AFTER ``MiniMaxH3DiTModel.post_load_weights``: route the block stack
    through the kernel when every rank can run it."""
    enable(model)


# BEFORE MiniMaxH3DiTModel.validate_weight_update_source and validate_lora_layers.
refuse_weight_updates = _refuse_when_packed("weight updates")
refuse_lora_layers = _refuse_when_packed("LoRA")


def refuse_lora_on_packed_dit(pipeline, *args, **kwargs) -> None:
    """BEFORE ``LoRAPipeline._reject_lora_on_packed_weights``, where set_lora
    and convert_to_lora_layers check before any layer is replaced."""
    for name in ("transformer", "transformer_2"):
        module = pipeline.modules.get(name)
        if module is not None and _packed_dit(module) is not None:
            raise _packed_error("LoRA")


def refuse_cache_dit(stage, *args, **kwargs) -> None:
    """BEFORE ``DenoisingStage._maybe_enable_cache_dit``, which the H3 stage
    calls only to mount Cache-DiT on the blocks: a packed DiT refuses it there,
    before its blocks change."""
    if _packed_dit(getattr(stage, "transformer", None)) is not None:
        raise ValueError(
            "MiniMax H3 megakernel: a request with Cache-DiT cannot run on the "
            "packed DiT blocks; send it without, or restart without "
            "SGLANG_TPU_ENABLE_H3_MEGAKERNEL"
        )


def run_request(run_loop, stage, *args, **kwargs):
    """AROUND ``MiniMaxH3DenoisingStage._run_full_loop`` and
    ``_run_image_loop`` (each takes the batch first): a packed DiT's request
    refusals, vouched heads and log line."""
    model = _packed_dit(getattr(stage, "transformer", None))
    if model is None:
        return run_loop(stage, *args, **kwargs)
    batch = kwargs["batch"] if "batch" in kwargs else args[0]
    refusal = request_refusal(batch)
    if refusal is not None:
        raise ValueError(
            f"MiniMax H3 megakernel: a request with {refusal} cannot run "
            "on the packed DiT blocks; send it without, or restart without "
            "SGLANG_TPU_ENABLE_H3_MEGAKERNEL"
        )
    stack = model.__dict__[_STATE]
    start = stack.calls
    # The vouched heads live from here to the end of this request's loop.
    stack.begin_request(_request_id(batch))
    try:
        return run_loop(stage, *args, **kwargs)
    finally:
        # After the loop: the one host read of the tally comes just before
        # the stage's own output check waits for the device. The tally
        # follows the "(warmup)" mark, which log readers match.
        tally = stack.end_request()
        logger.info(
            "MiniMax H3 megakernel: request %s ran the block-stack op %d times%s%s",
            _request_id(batch),
            stack.calls - start,
            " (warmup)" if getattr(batch, "is_warmup", False) else "",
            _vouch_summary(tally, stack.calls - start),
        )


def pad_to_kernel_rows(minimax_h3_padded_seq_len, used: int, *args, **kwargs) -> int:
    """AROUND ``packed_sequence.minimax_h3_padded_seq_len``, every packed
    builder's padding: the kernel's row count once a DiT is packed."""
    if _kernel_padding is None:
        return minimax_h3_padded_seq_len(used, *args, **kwargs)
    return _kernel_padding(used)
