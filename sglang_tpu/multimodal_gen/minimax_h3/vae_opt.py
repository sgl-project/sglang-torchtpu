# SPDX-License-Identifier: Apache-2.0
"""Quality-gated TPU fast path of the MiniMax-H3 video VAE's ViT decoder.

Runtime patch, tracked debt:
- Why: on TPU the H3 decoder's 36 ViT blocks run under fp16 autocast as XLA
  fp16 dots that round before the bias and torch_tpu's fp16 SDPA, which has no
  flash path (every [32, 1797, 1797] score matrix goes through HBM, rounded to
  fp16); x_embedder and proj_out take fp16 operands, as sglang's equivalent of
  the released decoder's torch.autocast("cuda", enabled=False) is CUDA-only.
- How: :func:`install` (``TpuOOTPlatform.optimize_vae``) registers a
  VaeFastPathGate of its own for the loaded video VAE, which the decode stage
  enables per request from the quality tier ("lossless", the default, and
  "high"; "exact" keeps the module path bit for bit). Each option has an env
  flag, off by default, and moves rounding, at least as precise as the path it
  replaces:
  - SGLANG_TPU_ENABLE_H3_VAE_FP32_PROJECTIONS: x_embedder and proj_out run
    outside autocast, in fp32, as the released decoder runs them;
  - SGLANG_TPU_OPT_H3_VAE_FUSED_LINEARS: each ViT block runs as five Pallas
    calls (kernels/vae_fused.py and the flash kernel of
    kernels/vae_attention.py) with its norms, q/k norm, RoPE, gating and
    residual adds inside, in f32 with one fp16 rounding where the stock block
    has 13, over int16 copies of the block weights that the fp16 weights then
    view (to_qkv's, w1's and w2's also as exact bf16 hi + lo where memory
    allows). It needs q/k norms that are parameter-free RMSNorms over 64-wide
    heads (the flash kernel's fixed softmax shift);
  - SGLANG_TPU_ENABLE_H3_VAE_BLOCK_COMPILE: each ViT block is torch.compiled
    (static shapes, one graph); the blocks run eagerly again if a compiled
    call raises;
  - SGLANG_TPU_OPT_H3_VAE_DECODE_BATCH: a rank's units of a gather wave
    (minimax_h3/decode.py) go through the decoder in near-equal calls of up to N
    units, as far as free device memory covers; a call that raises, or whose
    output raises when waited on, is redone unit by unit and ends batching for
    the process.
- Upstream PR or issue: none.
- Remove when: torch_tpu has an fp16 flash SDPA at least as precise as its
  fp16 math path, XLA's fp16 dot runs at bf16 MXU speed with one rounding and
  fuses the block's norms, RoPE and residual adds, VAEs have a platform compile
  path that batches tiles within a memory budget, and the H3 decoder disables
  autocast for its projections on every device.
"""

from __future__ import annotations

import contextlib
import dataclasses
import types

import torch

from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)

# Logger kwargs that print on every rank (the defaults keep the main process's).
_ALL_RANKS = {"main_process_only": False, "local_main_process_only": False}

# Device memory a decoder call leaves free beyond its own estimate (allocator
# fragmentation, the estimate's slack, buffers the call does not see).
DECODE_CALL_RESERVE_BYTES = 2 << 30
# Device bytes kept free beyond the weights held split when they are made.
SPLIT_RESERVE_BYTES = 4 << 30
# Token rows of the fused calls, a multiple of 8: the TPU's default layout of a
# [batch, rows, width] activation is then Mosaic's (1,797 tokens: 1,800 rows).
FUSED_ROW_MULTIPLE = 8
FLASH_HEAD_DIM = 64
# The flash kernel's key-count limit (kernels/vae_attention.py MAX_KEYS).
FLASH_MAX_TOKENS = 2048


@dataclasses.dataclass
class FastPath:
    """One installed VAE's gate, flags (read at install) and compiled blocks."""

    gate: object
    fp32_projections: bool
    fused: bool
    compile: bool = False
    batch: int = 1
    compiled_blocks: list | None = None
    compile_tried: bool = False
    # Whether the last gated decode ran the fused blocks: sizes batched calls.
    last_fused: bool = False


# While a gated vae.decode runs, the options it takes (module constants to
# compiled code, which guards on them).
_fp32_active = False
_fused_active = False
# minimax_h3_vae_fused.ops() once registered on TPU, or reference ops the CPU
# tests hand in: (qkv, residual, gate, flash_parts, split).
_fused_ops = None
# id(vae) -> whether its decoder takes the fused blocks (checked once a VAE).
_fused_decoders: dict[int, bool] = {}
# The least headroom under a decode stage's reserved peak seen so far, with the
# weights unsplit (note_stage_room); None until a stage ran on a device.
_stage_room = None
# A batched call raised (its error): the rest of the process decodes unit by
# unit. Only the message is kept, so no traceback holds the call's tensors.
_batch_failed: list[str] = []
_warned: set[str] = set()


def install(vae) -> FastPath | None:
    """Install the fast path on a loaded MiniMax-H3 video VAE, if a flag asks."""
    from sglang.multimodal_gen.runtime.models.vaes.fast_path_gate import (
        VaeFastPathGate,
        register_vae_fast_path_gate,
    )
    from sglang_tpu.envs import envs as tpu_envs

    path = FastPath(
        gate=VaeFastPathGate(),
        fp32_projections=bool(tpu_envs.SGLANG_TPU_ENABLE_H3_VAE_FP32_PROJECTIONS.get()),
        fused=bool(tpu_envs.SGLANG_TPU_OPT_H3_VAE_FUSED_LINEARS.get()),
        compile=bool(tpu_envs.SGLANG_TPU_ENABLE_H3_VAE_BLOCK_COMPILE.get()),
        batch=max(1, int(tpu_envs.SGLANG_TPU_OPT_H3_VAE_DECODE_BATCH.get() or 0)),
    )
    if not (path.fp32_projections or path.fused or path.compile or path.batch > 1):
        return None
    # A gate of its own: the VAE's _sgl_gate also turns on the stock tiled
    # decode's CUDA batch caps (decoder_tile_batch, window_batch).
    register_vae_fast_path_gate(vae, path.gate)
    vae._sgl_tpu_fast_path = path
    vae.decode = types.MethodType(routed_decode, vae)
    decoder = vae.decoder
    if path.fp32_projections:
        for linear in (decoder.x_embedder, decoder.proj_out):
            linear.forward = types.MethodType(_projection_forward, linear)
    if path.fused or path.compile:
        decoder.forward_transformer_blocks = types.MethodType(
            forward_transformer_blocks, decoder
        )
        decoder._sgl_tpu_fast_path = path
    if path.fused:
        for block in decoder.transformer_blocks:
            block.forward = types.MethodType(_block_forward, block)
    logger.info(
        "MiniMax H3 video VAE fast path: fp32 projections %s, fused ViT blocks %s, "
        "block compile %s, %d units a decoder call (requests at quality lossless "
        "or high)",
        *(
            "on" if on else "off"
            for on in (path.fp32_projections, path.fused, path.compile)
        ),
        path.batch,
        **_ALL_RANKS,
    )
    return path


def fast_path_of(vae) -> FastPath | None:
    """The VAE's fast path while a request's quality tier enables it."""
    path = getattr(vae, "_sgl_tpu_fast_path", None)
    return path if path is not None and path.gate.enabled else None


def routed_decode(vae, z):
    """``vae.decode``: under the gate, the options the flags select."""
    global _fp32_active, _fused_active
    path = fast_path_of(vae)
    if path is None:
        return type(vae).decode(vae, z)
    fused = path.last_fused = path.fused and _fused_wanted(vae, z)
    if path.compile and not path.compile_tried:
        _compile_blocks(vae, path)
    previous = (_fp32_active, _fused_active)
    _fp32_active, _fused_active = path.fp32_projections, fused
    try:
        return type(vae).decode(vae, z)
    finally:
        _fp32_active, _fused_active = previous


def _projection_forward(linear, x):
    """x_embedder / proj_out: in a gated decode with the fp32 projections,
    outside autocast on any device (the released decoder's
    torch.autocast("cuda", enabled=False))."""
    if _fp32_active and not x.is_cuda:
        with torch.autocast(device_type=x.device.type, enabled=False):
            return torch.nn.Linear.forward(linear, x)
    return torch.nn.Linear.forward(linear, x)


# ---------------------------------------------------------------------------
# Block compile
# ---------------------------------------------------------------------------


def _compile_blocks(vae, path: FastPath) -> None:
    """Each ViT decoder block's ``_call_impl`` torch.compiled once: what
    nn.Module.compile stores, kept here so that only gated decodes run it
    ("exact" requests keep the eager blocks)."""
    from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise_offload import (
        is_layerwise_offloaded_module,
    )
    from sglang.multimodal_gen.runtime.platforms import current_platform

    path.compile_tried = True
    # Layerwise offload swaps block weights under hooks a compiled block bakes in.
    if is_layerwise_offloaded_module(vae):
        return
    # Static shapes: a program per batch size. Not fullgraph, so that a variant
    # past dynamo's recompile limit runs eagerly instead of raising (which
    # would drop every compiled block for the process).
    kwargs = {"backend": current_platform.get_compile_backend(), "dynamic": False}
    blocks = list(vae.decoder.transformer_blocks)
    path.compiled_blocks = [torch.compile(b._call_impl, **kwargs) for b in blocks]
    logger.info(
        "MiniMax H3 video VAE: compiling %d ViT decoder blocks",
        len(blocks),
        **_ALL_RANKS,
    )


def _run_blocks(decoder, hidden_states, rotary_pos_emb):
    """The blocks through their compiled calls in a gated decode, else the
    stock loop. A failed compiled call reruns eagerly; the compiles are
    dropped only if that rerun works (an error the eager blocks raise too, such
    as running out of memory at one batch size, is not the compile's)."""
    path = getattr(decoder, "_sgl_tpu_fast_path", None)
    compiled = path.compiled_blocks if path is not None and path.gate.enabled else None
    stock = type(decoder).forward_transformer_blocks
    if not compiled:
        return stock(decoder, hidden_states, rotary_pos_emb)
    error = None
    try:
        h = hidden_states
        for call in compiled:
            h = call(h, rotary_pos_emb)
        return h
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    # Outside the handler: the failed call's tensors are released first. Blocks
    # do not write their inputs, so the eager rerun starts clean. Its own errors
    # raise at the wait (TPU defers them), before the compiles are dropped.
    output = stock(decoder, hidden_states, rotary_pos_emb)
    _wait_for(output)
    path.compiled_blocks = None
    logger.warning(
        "MiniMax H3 compiled ViT decoder block failed (%s); decoding eagerly",
        error,
        **_ALL_RANKS,
    )
    return output


def forward_transformer_blocks(decoder, hidden_states, rotary_pos_emb):
    """ViT3DDecoder.forward_transformer_blocks: when every block runs fused,
    the residual stream is padded to the fused rows and the qkv tables are made
    once for all of them; the blocks run through :func:`_run_blocks`."""
    blocks = list(decoder.transformer_blocks)
    if not (
        _fused_active
        and blocks
        and all(fused_block_fits(b, hidden_states, rotary_pos_emb) for b in blocks)
    ):
        return _run_blocks(decoder, hidden_states, rotary_pos_emb)
    tokens = hidden_states.shape[1]
    rows = _fused_rows(tokens)
    rope = (*rotary_pos_emb[:2], fused_tables(rotary_pos_emb, rows))
    h = torch.nn.functional.pad(hidden_states, (0, 0, 0, rows - tokens))
    return _run_blocks(decoder, h, rope)[:, :tokens]


# ---------------------------------------------------------------------------
# Fused ViT blocks
# ---------------------------------------------------------------------------


def _ops_for(device):
    """The fused ops: registered once on TPU; off TPU only ops handed in."""
    global _fused_ops
    if _fused_ops is None and device.type == "tpu":
        from sglang_tpu.multimodal_gen.minimax_h3.kernels import (
            vae_fused as minimax_h3_vae_fused,
        )

        _fused_ops = minimax_h3_vae_fused.ops()
    return _fused_ops


def fused_decoder_reason(vae) -> str | None:
    """Why ``vae``'s ViT decoder cannot take the fused blocks, or None.

    The flash kernel's softmax uses the score bound sqrt(64) = 8 as its shift:
    it holds when every block's q and k are normalized per 64-wide head by an
    RMSNorm without weights (|q.k| / 8 <= |q| |k| / 8 <= 8)."""
    blocks = getattr(getattr(vae, "decoder", None), "transformer_blocks", None)
    if not blocks:
        return "no ViT decoder blocks"
    for index, block in enumerate(blocks):
        attn = getattr(block, "attn", None)
        if getattr(attn, "dim_head", None) != FLASH_HEAD_DIM:
            return f"block {index}: head_dim {getattr(attn, 'dim_head', None)}, not 64"
        if getattr(attn, "heads", 1) % 4:
            return f"block {index}: {attn.heads} heads, not a multiple of 4"
        for name in ("norm_q", "norm_k"):
            norm = getattr(attn, name, None)
            if not isinstance(norm, torch.nn.RMSNorm) or norm.weight is not None:
                return f"block {index}: {name} is not a parameter-free RMSNorm"
            if tuple(norm.normalized_shape) != (FLASH_HEAD_DIM,):
                return f"block {index}: {name} does not normalize a 64-wide head"
    return None


def _fused_wanted(vae, z) -> bool:
    """Whether this gated vae.decode runs the fused blocks: fp16 autocast on
    the latent's device, a decoder the kernels take, the ops (registered here
    on TPU, outside any compiled region) and the int16 operands held."""
    if not isinstance(z, torch.Tensor):
        return False
    autocast = torch.is_autocast_enabled(z.device.type)
    if not autocast or torch.get_autocast_dtype(z.device.type) != torch.float16:
        return False
    known = _fused_decoders.get(id(vae))
    if known is None:
        reason = fused_decoder_reason(vae)
        known = _fused_decoders[id(vae)] = reason is None
        message = "on" if known else f"off ({reason}); stock blocks"
        logger.info("MiniMax H3 video VAE: fused ViT blocks %s", message, **_ALL_RANKS)
    if not known or _ops_for(z.device) is None:
        return False
    return _hold_fused_operands(vae, z)


def _block_linears(decoder) -> list:
    return [
        linear
        for block in decoder.transformer_blocks
        for linear in (block.attn.to_qkv, block.attn.to_out, block.ff.w1, block.ff.w2)
    ]


def _bits_key(linear) -> tuple:
    # Storage addresses: an fp16 weight is a dtype view of its held buffer.
    w, b = linear.weight, linear.bias
    w_at, b_at = (t.untyped_storage().data_ptr() + t.storage_offset() for t in (w, b))
    return (w_at, w._version, w.dtype, b_at, b._version)


def _hold_fused_operands(vae, z) -> bool:
    """Each block linear's fp16 weight and bias as int16 buffers, made once a
    weight version (the kernels take fp16 bits; a per-call view of an fp16
    tensor is a copy on TPU); an fp16 weight becomes a view of its buffer.
    to_qkv's, w1's and w2's weights are held as their exact bf16 hi and lo
    [2, n, k] instead (4 bytes a weight more) where a decode stage has left
    room under its peak (:func:`note_stage_room`; before one has, room beside
    the decoder call the batched decode plans) and always off device, else
    split in each block program (one block's copies at a time) where free
    memory takes that, or in the kernels: the same output. to_qkv's bias is
    [8, heads * 64] (rows q, k, v, 0...).
    False if a bias is missing or an int16 copy of a non-fp16 weight does not
    fit."""
    from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise_offload import (
        is_layerwise_offloaded_module,
    )

    blocks = vae.decoder.transformer_blocks  # fused_decoder_reason required some
    linears = _block_linears(vae.decoder)
    if any(m.bias is None for m in linears):
        return False
    if is_layerwise_offloaded_module(vae):
        return False  # its weights move under hooks; held copies would not
    device = linears[0].weight.device
    targets = [b.ff.w2 for b in blocks]
    targets += [m for b in blocks for m in (b.attn.to_qkv, b.ff.w1)]
    split_ids = {id(m) for m in targets}
    room = peak_headroom_bytes(device)
    stage = _stage_room
    if stage is None and room is not None:
        stage = room - decode_batch_units(vae) * unit_call_bytes(vae, z, fused=True)
    extra = sum(4 * m.weight.numel() for m in targets)
    split = room is None or min(stage, room) - extra >= SPLIT_RESERVE_BYTES
    stale = [
        m
        for m in linears
        if getattr(m, "_h3_bits_key", None) != _bits_key(m)
        or (split and id(m) in split_ids and m.h3_weight_bits.dim() == 2)
    ]
    copies = sum(2 * m.weight.numel() for m in stale if m.weight.dtype != torch.float16)
    free = [b for b in (free_device_bytes(device), room) if b is not None]
    if copies and free and min(free) < copies + SPLIT_RESERVE_BYTES:
        _warn_once(
            "fused-memory",
            "MiniMax H3 fused ViT blocks: %.2f GiB free, int16 copies of the "
            "non-fp16 block weights need %.2f GiB with the reserve; decoding "
            "without them",
            min(free) / 2**30,
            (copies + SPLIT_RESERVE_BYTES) / 2**30,
        )
        return False
    heads = {id(block.attn.to_qkv): block.attn.heads for block in blocks}
    with torch.no_grad(), torch.autocast(device_type=device.type, enabled=False):
        for m in stale:
            bias = m.bias.detach().to(torch.float16)
            if id(m) in heads:
                bias = bias.view(heads[id(m)], 3, -1).transpose(0, 1).reshape(3, -1)
                bias = torch.cat([bias, bias.new_zeros(5, bias.shape[1])])
            weight = _bits(m.weight)
            if split and id(m) in split_ids:
                weight = _ops_for(device)[4](weight)
            elif m.weight.dtype == torch.float16:
                m.weight.data = weight.view(torch.float16)  # one copy for both
            m.register_buffer("h3_weight_bits", weight, persistent=False)
            rows = 8 if id(m) in heads else 1
            m.register_buffer("h3_bias_bits", _bits(bias, rows), persistent=False)
            m._h3_bits_key = _bits_key(m)
            if device.type == "tpu":
                # Run the copies now: each old fp16 buffer is freed as its
                # int16 one lands, not all at the first block call.
                from torch_tpu._internal.sync.sync import synchronize

                synchronize([m.h3_weight_bits, m.h3_bias_bits], wait=False)
    # One block's copies inside its program: room beside the batched call.
    # Decided as the operands are held, not each decode: compiled blocks guard
    # on it.
    if stale:
        block = 4 * sum(m.weight.numel() for m in targets) // len(blocks)
        free = free_device_bytes(device)
        roomy = free is None or free >= block + DECODE_CALL_RESERVE_BYTES
        for m in targets:
            m._h3_split_in_graph = roomy and m.h3_weight_bits.dim() == 2
    return True


def note_stage_room(vae) -> None:
    """Keeps the least headroom under a decode stage's reserved peak, with no
    weight held split: the room held splits must fit in (a request's peak can
    come late in the stage, after its decode)."""
    global _stage_room
    blocks = getattr(getattr(vae, "decoder", None), "transformer_blocks", None)
    room = peak_headroom_bytes(blocks[0].ff.w2.weight.device) if blocks else None
    if room is None:
        return
    for m in _block_linears(vae.decoder):
        if getattr(m, "h3_weight_bits", torch.empty(0)).dim() == 3:
            room += 4 * m.weight.numel()
    _stage_room = room if _stage_room is None else min(_stage_room, room)


def note_stage_room_after(original, stage, batch, server_args):
    """The decode stage's forward, then :func:`note_stage_room` (HookRegistry)."""
    try:
        return original(stage, batch, server_args)
    finally:
        note_stage_room(getattr(stage, "video_vae", None))


def _bits(t, rows: int | None = None):
    """``t``'s fp16 bits as int16 [rows, -1], in a buffer of their own (on TPU
    a dtype view of an fp16 buffer, or its clone, stays a view that every block
    program call would copy again)."""
    t = t.detach().to(torch.float16).contiguous()
    return t.reshape(t.shape[0] if rows is None else rows, -1).view(torch.int16) & -1


def _eps(norm) -> float:
    return torch.finfo(torch.float32).eps if norm.eps is None else float(norm.eps)


def _fused_rows(tokens: int) -> int:
    return -(-tokens // FUSED_ROW_MULTIPLE) * FUSED_ROW_MULTIPLE


def fused_tables(rotary_pos_emb, rows: int) -> torch.Tensor:
    """The qkv kernel's [2, rows, 128] tables, two 64-wide heads a row:
    cos, 1 past the rotary lanes; sin with rotate_half's sign (-sin below
    rot / 2, sin up to rot), 0 past them; rows past the tokens 0."""
    c, s = (t[0, :, 0, :].float() for t in rotary_pos_emb[:2])
    tokens, rot = c.shape
    pad = FLASH_HEAD_DIM - rot
    c = torch.cat([c, c.new_ones(tokens, pad)], 1)
    s = torch.cat([-s[:, : rot // 2], s[:, rot // 2 :], s.new_zeros(tokens, pad)], 1)
    tables = torch.stack([c, s]).repeat(1, 1, 2)
    return torch.nn.functional.pad(tables, (0, 0, 0, rows - tokens))


def fused_block_fits(block, hidden_states, rotary_pos_emb) -> bool:
    """Whether the fused kernels take this block and input: an f32 [batch,
    rows, width] residual (rows: the tokens or :func:`_fused_rows` of them),
    weighted RMSNorms, scaled residuals, a gated SiLU FFN in 512s, heads in
    fours with one q/k eps, held operands with sides in 256s, one rotary table."""
    attn, ff, h = block.attn, block.ff, hidden_states
    cos = rotary_pos_emb[0] if rotary_pos_emb else None
    linears = (attn.to_qkv, attn.to_out, ff.w1, ff.w2)
    bits = [getattr(m, "h3_weight_bits", None) for m in linears]
    if cos is None or h.dim() != 3 or any(b is None for b in bits):
        return False
    tokens, width, ffn = cos.shape[1], h.shape[-1], bits[3].shape[-1]
    inner = attn.heads * FLASH_HEAD_DIM
    shapes = [(3 * inner, width), (width, inner), (2 * ffn, width), (width, ffn)]
    return (
        h.dtype == torch.float32
        and h.shape[1] in (tokens, _fused_rows(tokens))
        and tokens <= FLASH_MAX_TOKENS
        and (cos.shape[0] == 1 or cos.stride(0) == 0)
        and cos.shape[-1] <= FLASH_HEAD_DIM
        and attn.heads % 4 == 0
        and attn.norm_q.eps == attn.norm_k.eps
        and getattr(block, "use_scale", False)
        and ff.use_gated
        and isinstance(ff.act_fn, torch.nn.SiLU)
        and all(
            isinstance(n, torch.nn.RMSNorm) and n.weight is not None
            for n in (block.norm1, block.norm2)
        )
        and [tuple(b.shape[-2:]) for b in bits] == shapes
        and width % 256 == 0
        and ffn % 512 == 0
    )


def fused_block(block, hidden_states, rotary_pos_emb):
    """The block as kernels/vae_fused.py computes it (five custom calls). Rows
    past the tokens are padding (made and dropped here if the input has none);
    rotary_pos_emb may carry the tables third."""
    attn, ff, norm1, norm2 = block.attn, block.ff, block.norm1, block.norm2
    rows, tokens = hidden_states.shape[1], rotary_pos_emb[0].shape[1]
    padded = _fused_rows(tokens)
    h = hidden_states
    if rows < padded:
        h = torch.nn.functional.pad(h, (0, 0, 0, padded - rows))
    if len(rotary_pos_emb) == 3:
        tables = rotary_pos_emb[2]
    else:
        tables = fused_tables(rotary_pos_emb, padded)
    qkv, residual, gate, flash, split = _ops_for(h.device)

    def operands(m):
        weight = m.h3_weight_bits
        if getattr(m, "_h3_split_in_graph", False):
            weight = split(weight)
        return weight, m.h3_bias_bits

    (wq, bq), (wo, bo), (w1, b1), (w2, b2) = (
        operands(m) for m in (attn.to_qkv, attn.to_out, ff.w1, ff.w2)
    )
    half = rotary_pos_emb[0].shape[-1] // 2
    # Parameters go in as they are (the decode runs under no_grad): a view
    # of one would be a copy on TPU.
    parts = qkv(h, norm1.weight, wq, bq, tables, _eps(norm1), _eps(attn.norm_q), half)
    h = residual(flash(*parts, tokens), wo, bo, block.scale1, h)
    h = residual(gate(h, norm2.weight, w1, b1, _eps(norm2)), w2, b2, block.scale2, h)
    return h if rows == padded else h[:, :rows]


def _block_forward(block, hidden_states, rotary_pos_emb=None):
    """TransformerBlock.forward: :func:`fused_block` where a decode runs it."""
    if _fused_active and fused_block_fits(block, hidden_states, rotary_pos_emb):
        return fused_block(block, hidden_states, rotary_pos_emb)
    return type(block).forward(block, hidden_states, rotary_pos_emb)


# ---------------------------------------------------------------------------
# Device memory and batched decoder calls
# ---------------------------------------------------------------------------


def free_device_bytes(device: torch.device) -> int | None:
    """Free bytes of ``device`` (torch_tpu's allocator), None where unknown."""
    if device.type == "cpu":
        return None
    try:
        return int(torch.accelerator.get_memory_info(device)[0])
    except Exception:
        return None


def peak_headroom_bytes(device: torch.device) -> int | None:
    """Device bytes above this request's allocator peak (reserved; the worker
    resets the peaks at a request's start), None where unknown."""
    if device.type == "cpu":
        return None
    try:
        total = int(torch.accelerator.get_memory_info(device)[1])
        return total - int(torch.get_device_module().max_memory_reserved())
    except Exception:
        return None


def _warn_once(key: str, message: str, *args) -> None:
    if key not in _warned:
        _warned.add(key)
        logger.warning(message, *args, **_ALL_RANKS)


def unit_call_bytes(vae, latent: torch.Tensor, fused: bool | None = None) -> int:
    """Device bytes one unit of ``latent``'s shape adds to a decoder call,
    conservatively: two fp32 attention score buffers (none where the call runs
    the fused blocks: ``fused``, by default as the last gated decode did, and
    tokens the flash kernel takes), the block's widest activations and the
    fp32 output with its unpatchify copy. About 1.05e9 bytes for a 1344x768
    unit, 0.23e9 fused."""
    decoder = vae.decoder
    _, _, frames, height, width = latent.shape
    tokens = frames * height * width + int(decoder.num_register_tokens or 0) + 1
    config = decoder.config
    pixels = int(config.patch_size_t) * int(config.patch_size) ** 2  # per latent cell
    out = int(config.out_channels) * frames * height * width * pixels * 4
    blocks = decoder.transformer_blocks
    if len(blocks) == 0:
        return 2 * out
    attn = blocks[0].attn
    inner = attn.attn_inner_dim
    ffn = blocks[0].ff.w1.out_features
    if fused is None:
        path = getattr(vae, "_sgl_tpu_fast_path", None)
        fused = path is not None and path.last_fused
    fused = fused and tokens <= FLASH_MAX_TOKENS
    scores = 0 if fused else 2 * attn.heads * tokens * tokens * 4
    activations = tokens * (26 * inner + 3 * ffn)
    return scores + activations + 2 * out


def decode_batch_units(vae) -> int:
    """Units a decoder call takes in a gated decode (1: one a call)."""
    path = fast_path_of(vae)
    if path is None or _batch_failed:
        return 1
    return path.batch


def call_sizes(count: int, cap: int) -> list[int]:
    """Near-equal decoder-call sizes of at most ``cap`` units covering ``count``."""
    if count <= 0:
        return []
    cap = max(1, int(cap))
    calls = -(-count // cap)
    size, extra = divmod(count, calls)
    return [size + 1] * extra + [size] * (calls - extra)


def _fitting_units(vae, latent: torch.Tensor, planned: int) -> int:
    """Up to ``planned`` units whose decoder call the free device memory covers."""
    if planned <= 1:
        return 1
    free = free_device_bytes(latent.device)
    if free is None:
        return planned
    per_unit = unit_call_bytes(vae, latent)
    fits = max(1, (free - DECODE_CALL_RESERVE_BYTES) // per_unit)
    if fits < planned:
        _warn_once(
            "memory",
            "MiniMax H3 batched decode: %.1f GiB free covers %d of %d units "
            "(%.2f GiB a unit + %.0f GiB reserve); decoding %d a call",
            free / 2**30,
            fits,
            planned,
            per_unit / 2**30,
            DECODE_CALL_RESERVE_BYTES / 2**30,
            min(fits, planned),
        )
    return int(min(fits, planned))


def _wait_for(output: torch.Tensor) -> None:
    """Wait for a decoder call's output on TPU, so that the call's errors raise
    here. torch_tpu defers the call: a failed call (out of device memory, say)
    raises where its output is waited on, then once more at the next
    synchronization (its first failed op's error). That one is taken here too,
    so that the reads after a failure start clean."""
    if output.device.type != "tpu":
        return
    from torch_tpu._internal.sync.sync import synchronize

    try:
        synchronize([output], wait=True)
    except Exception:
        with contextlib.suppress(Exception):
            torch.accelerator.synchronize()
        raise


def unit_calls(vae, latents, cap: int):
    """Decode ``latents`` (one unit each, ``[1, C, T, h, w]``) in calls of up
    to ``cap`` units; yield ``(index of the call's first unit, [n, ...]
    output)``. Calls are near-equal splits of the units left
    (:func:`call_sizes`), each capped by the free device memory
    (:func:`_fitting_units`); a one-unit call is the stock ``vae.decode``. A
    call of several units that raises, or whose output raises when waited on
    (:func:`_wait_for`), is redone unit by unit, and later calls take one
    unit."""
    index = 0
    count = len(latents)
    while index < count:
        cap = 1 if _batch_failed else cap
        size = _fitting_units(vae, latents[index], call_sizes(count - index, cap)[0])
        if size <= 1:
            yield index, vae.decode(latents[index])
            index += 1
            continue
        error = None
        try:
            output = vae.decode(torch.cat(list(latents[index : index + size]), dim=0))
            _wait_for(output)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        if error is not None:
            # Outside the handler: the failed call's tensors are released first.
            _batch_failed.append(error)
            logger.warning(
                "MiniMax H3 batched decode of %d units failed (%s); decoding unit "
                "by unit from here on",
                size,
                error,
                **_ALL_RANKS,
            )
            for k in range(size):
                yield index + k, vae.decode(latents[index + k])
            index += size
            continue
        yield index, output
        index += size
