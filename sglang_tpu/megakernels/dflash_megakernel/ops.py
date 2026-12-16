# SPDX-License-Identifier: Apache-2.0
"""Public entry points and JAX reference for the DFlash2 draft megakernel (K2)."""

from __future__ import annotations

import functools
from collections.abc import Mapping, Sequence
from typing import Any

import jax
import jax.numpy as jnp

from sglang_tpu.megakernels.dflash_megakernel.config import (
    DFlashMKConfig,
)
from sglang_tpu.megakernels.dflash_megakernel.kernel import (
    dflash_draft_call,
)
from sglang_tpu.megakernels.dflash_megakernel.weights import (
    DFlashPackedWeights,
    pack_dflash_weights,
)


@functools.lru_cache(maxsize=64)
def _cached_draft_call(cfg: DFlashMKConfig, axis_name: str):
    """Cache the Pallas call wrapper per (DFlashMKConfig, axis_name)."""
    return dflash_draft_call(cfg, axis_name=axis_name)


def _prepare_step_inputs(
    x: Mapping[str, Any], cfg: DFlashMKConfig
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Pad per-step emb and cos/sin to R (multiple of 8) and build neox RoPE vectors.

    Args:
      x: Step input dictionary with emb, cos, sin, kv_lens, page_indices.
      cfg: Validated DFlashMKConfig.

    Returns:
      Tuple (kv_lens, page_indices, emb_pad, cos_full, sin_signed).
    """
    rows_live = cfg.n_req * cfg.block_size
    pad_r = cfg.rows - rows_live
    emb_in = x["emb"]
    emb = (emb_in if emb_in.shape[0] == rows_live else emb_in[:rows_live]).astype(
        jnp.bfloat16
    )
    cos_in = x["cos"]
    sin_in = x["sin"]
    cos = (
        (cos_in if cos_in.shape[0] == rows_live else cos_in[:rows_live])
        .reshape(rows_live, cfg.head_dim // 2)
        .astype(jnp.float32)
    )
    sin = (
        (sin_in if sin_in.shape[0] == rows_live else sin_in[:rows_live])
        .reshape(rows_live, cfg.head_dim // 2)
        .astype(jnp.float32)
    )
    if pad_r > 0:
        emb = jnp.pad(emb, ((0, pad_r), (0, 0)))
        cos = jnp.pad(cos, ((0, pad_r), (0, 0)))
        sin = jnp.pad(sin, ((0, pad_r), (0, 0)))
    cos_full = jnp.concatenate([cos, cos], axis=-1)
    sin_signed = jnp.concatenate([-sin, sin], axis=-1)
    kv_lens_in = x["kv_lens"]
    kv_lens = (
        kv_lens_in if kv_lens_in.shape[0] == cfg.n_req else kv_lens_in[: cfg.n_req]
    ).astype(jnp.int32)
    pages_need = cfg.n_req * cfg.max_pages_per_req
    pages_in = x["page_indices"]
    page_indices = (
        pages_in if pages_in.shape[0] == pages_need else pages_in[:pages_need]
    ).astype(jnp.int32)
    return kv_lens, page_indices, emb, cos_full, sin_signed


def dflash_draft_block(
    w: Mapping[str, Any] | DFlashPackedWeights,
    x: Mapping[str, Any],
    kv: Sequence[jax.Array],
    *,
    b: int,
    block_size: int = 4,
    conv_slice: bool = False,
    tp: int = 8,
    axis_name: str = "model",
    cfg: DFlashMKConfig | None = None,
) -> tuple[tuple[jax.Array, jax.Array, jax.Array], list[jax.Array]]:
    """Run the fused 5-layer DFlash2 draft megakernel + K3 head/top-k tail inside shard_map.

    Zero dead block-KV writes are issued to HBM: the donated KV pools are read-only
    and returned unchanged.

    Args:
      w: Per-rank weight mapping (or pre-packed DFlashPackedWeights). If ``w`` is a
        mapping containing ``"dflash_packed"``, that pre-packed bundle is reused directly.
      x: Step input mapping containing emb, cos, sin, kv_lens, page_indices.
      kv: Sequence of n_layers per-layer draft KV pool arrays in fused layout
        ``[num_pages, page_size, kv_heads_packed, kv_packing, head_dim]``.
      b: Number of active requests (1..64 // block_size).
      block_size: Tokens per DFlash block (4 or 8).
      conv_slice: Enable Stage 4 column-sliced kernel_projection + all-gather.
      tp: Tensor-parallel world size (default 8).
      axis_name: Mesh axis name for TP collectives (default "model").
      cfg: Optional explicit DFlashMKConfig; defaults to DFlashMKConfig.for_muse_spark.

    Returns:
      Tuple ``((cand_ids [gamma*b, k], cand_vals [gamma*b, k], draft_h [gamma*b, H]), list(kv))``.
    """
    resolved_cfg = (
        cfg.validate()
        if cfg is not None
        else DFlashMKConfig.for_muse_spark(
            b=b,
            block_size=block_size,
            conv_slice=conv_slice,
            tp=tp,
            kv_dtype="fp8_e4m3" if kv[0].dtype == jnp.float8_e4m3fn else "bfloat16",
        )
    )
    if isinstance(w, DFlashPackedWeights):
        packed = w
    elif "dflash_packed" in w:
        packed = w["dflash_packed"]
    else:
        packed = pack_dflash_weights(w, cfg=resolved_cfg)

    kv_lens, page_indices, emb_pad, cos_full, sin_signed = _prepare_step_inputs(
        x, resolved_cfg
    )
    call = _cached_draft_call(resolved_cfg, axis_name)
    outs = call(
        kv_lens,
        page_indices,
        emb_pad,
        cos_full,
        sin_signed,
        packed.smalls,
        packed.final_norm,
        packed.head_w,
        packed.head_s,
        *packed.flat_layer_weights(),
        *kv,
    )
    return outs, list(kv)


def _ref_rmsnorm(x: jax.Array, w: jax.Array, eps: float) -> jax.Array:
    xf = x.astype(jnp.float32)
    inv = jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + jnp.float32(eps))
    return (xf * inv * w.astype(jnp.float32)).astype(jnp.bfloat16)


def _ref_grouped_conv(
    x: jax.Array,
    delta: jax.Array,
    base: jax.Array,
    *,
    cfg: DFlashMKConfig,
) -> jax.Array:
    rows = x.shape[0]
    blocks = x.reshape(rows, cfg.conv_groups, cfg.conv_group_size).astype(jnp.float32)
    coeffs = (
        base.reshape(cfg.conv_taps, cfg.conv_groups, cfg.conv_group_size).astype(
            jnp.float32
        )[None, :, :, :]
        + delta.astype(jnp.float32)[..., None]
    )
    out = coeffs[:, 0] * blocks
    pos = jnp.arange(rows, dtype=jnp.int32) % cfg.block_size
    for tap in range(1, cfg.conv_taps):
        shifted = jnp.concatenate(
            [
                jnp.zeros((tap, cfg.conv_groups, cfg.conv_group_size), jnp.float32),
                blocks[:-tap],
            ],
            axis=0,
        )
        shifted = jnp.where((pos >= tap)[:, None, None], shifted, 0.0)
        out = out + coeffs[:, tap] * shifted
    return out.reshape(rows, cfg.hidden).astype(jnp.bfloat16)


def _ref_neox_rope(x: jax.Array, cos: jax.Array, sin: jax.Array) -> jax.Array:
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half].astype(jnp.float32), x[..., half:].astype(jnp.float32)
    c, s = cos.astype(jnp.float32), sin.astype(jnp.float32)
    return jnp.concatenate([x1 * c - x2 * s, x2 * c + x1 * s], axis=-1).astype(x.dtype)


def _ref_swa_attention(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    kv_buf: jax.Array,
    kv_lens: jax.Array,
    page_indices: jax.Array,
    *,
    cfg: DFlashMKConfig,
) -> jax.Array:
    """Plain JAX reference for non-causal SWA paged attention over TpuFusedMHATokenToKVPool."""
    b = cfg.n_req
    q_blk = cfg.block_size
    hq = cfg.q_heads
    hd = cfg.head_dim
    ps = cfg.page_size
    max_pg = cfg.max_pages_per_req
    sm_scale = jnp.float32(hd**-0.5)
    kv_dt = kv_buf.dtype

    # Extract K (slot 0) and V (slot 1) from [num_pages, page_size, 1, kv_packing, head_dim].
    k_pages = kv_buf[:, :, 0, 0, :].astype(jnp.float32)
    v_pages = kv_buf[:, :, 0, 1, :].astype(jnp.float32)

    req_outs: list[jax.Array] = []
    for j in range(b):
        r0 = j * q_blk
        ctx_len = jnp.maximum(kv_lens[j] - q_blk, 0)
        pgs = page_indices[j * max_pg : (j + 1) * max_pg]
        k_ctx = k_pages[pgs].reshape(max_pg * ps, hd)
        v_ctx = v_pages[pgs].reshape(max_pg * ps, hd)
        k_own = k[r0 : r0 + q_blk, 0, :]
        v_own = v[r0 : r0 + q_blk, 0, :]
        if kv_dt == jnp.float8_e4m3fn:
            fp8_finfo = jnp.finfo(jnp.float8_e4m3fn)
            fp8_lo = jnp.float32(float(fp8_finfo.min))
            fp8_hi = jnp.float32(float(fp8_finfo.max))
            k_own = jnp.clip(k_own.astype(jnp.float32), fp8_lo, fp8_hi).astype(
                jnp.bfloat16
            )
            v_own = jnp.clip(v_own.astype(jnp.float32), fp8_lo, fp8_hi).astype(
                jnp.bfloat16
            )
        k_own = k_own.astype(kv_dt).astype(jnp.float32)
        v_own = v_own.astype(kv_dt).astype(jnp.float32)
        k_all = jnp.concatenate([k_ctx, k_own], axis=0)  # [max_pg*ps + 4, hd]
        v_all = jnp.concatenate([v_ctx, v_own], axis=0)

        q_req = q[r0 : r0 + q_blk].astype(jnp.float32)  # [4, hq, hd]
        scores = jnp.einsum("qhd,kd->hqk", q_req, k_all) * sm_scale

        q_pos = ctx_len + jnp.arange(q_blk, dtype=jnp.int32)  # [4]
        ctx_idx = jnp.arange(max_pg * ps, dtype=jnp.int32)
        ctx_live = (ctx_idx[None, :] < ctx_len) & (
            q_pos[:, None] - ctx_idx[None, :] < cfg.sliding_window
        )
        own_live = jnp.ones((q_blk, q_blk), dtype=jnp.bool_)
        mask = jnp.concatenate([ctx_live, own_live], axis=1)[None, :, :]
        scores = jnp.where(mask, scores, jnp.float32(-1e30))
        probs = jax.nn.softmax(scores, axis=-1)
        out_req = jnp.einsum("hqk,kd->qhd", probs, v_all)  # [4, hq, hd]
        req_outs.append(out_req.reshape(q_blk, hq * hd).astype(jnp.bfloat16))
    return jnp.concatenate(req_outs, axis=0)


def dflash_draft_block_ref(
    w: Mapping[str, Any],
    x: Mapping[str, Any],
    kv: Sequence[jax.Array],
    *,
    b: int,
    block_size: int = 4,
    tp: int = 1,
    axis_name: str = "model",
    cfg: DFlashMKConfig | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Pure-JAX reference implementing exact DFlash2 5-layer draft + head top-k math.

    Runs on CPU (tp=1) or inside jax.shard_map (tp=8) to verify K2 parity.

    Args:
      w: Per-rank weight mapping (anvil_dflash_draft_mk.py schema).
      x: Step input mapping (emb, cos, sin, kv_lens, page_indices).
      kv: Sequence of per-layer fused KV pool buffers.
      b: Number of active requests.
      block_size: Tokens per DFlash block (4 or 8).
      tp: Tensor-parallel world size (1 for CPU unit tests, 8 for TPU).
      axis_name: Mesh axis name when tp > 1.
      cfg: Optional explicit DFlashMKConfig.

    Returns:
      Tuple (cand_ids [gamma*b, k] int32, cand_vals [gamma*b, k] f32, draft_h [gamma*b, H] bf16).
    """
    c = (
        cfg.validate()
        if cfg is not None
        else DFlashMKConfig.for_muse_spark(
            b=b,
            block_size=block_size,
            tp=tp,
            kv_dtype="fp8_e4m3" if kv[0].dtype == jnp.float8_e4m3fn else "bfloat16",
        )
    )
    rows = b * c.block_size

    def fp8_linear(inp: jax.Array, w8k: jax.Array, scale: jax.Array) -> jax.Array:
        return jnp.dot(inp.astype(jnp.float32), w8k.astype(jnp.float32)) * scale.astype(
            jnp.float32
        )

    def maybe_psum(arr: jax.Array) -> jax.Array:
        if tp == 1:
            return arr
        return jax.lax.psum(arr.astype(jnp.float32), axis_name).astype(jnp.bfloat16)

    h = x["emb"][:rows].astype(jnp.bfloat16)
    if c.emb_is_partial and tp > 1:
        h = maybe_psum(h)
    cos = x["cos"][:rows].reshape(rows, 1, c.head_dim // 2)
    sin = x["sin"][:rows].reshape(rows, 1, c.head_dim // 2)
    residual: jax.Array | None = None

    for layer in range(c.n_layers):
        if residual is None:
            residual = h
            h = _ref_rmsnorm(h, w["in_norm_w"][layer], c.rms_eps)
        else:
            residual = (residual.astype(jnp.float32) + h.astype(jnp.float32)).astype(
                jnp.bfloat16
            )
            h = _ref_rmsnorm(residual, w["in_norm_w"][layer], c.rms_eps)

        c_attn = fp8_linear(
            h, w["attn_conv_w"][layer], w["attn_conv_s"][layer]
        ).reshape(rows, 2, c.conv_taps, c.conv_groups)
        h_conv = _ref_grouped_conv(h, c_attn[:, 0], w["attn_conv_base0"][layer], cfg=c)

        qkv = fp8_linear(h_conv, w["qkv_w"][layer], w["qkv_s"][layer]).astype(
            jnp.bfloat16
        )
        q = qkv[:, : c.q_dim].reshape(rows, c.q_heads, c.head_dim)
        k = qkv[:, c.q_dim : c.q_dim + c.kv_dim].reshape(rows, c.kv_heads, c.head_dim)
        v = qkv[:, c.q_dim + c.kv_dim :].reshape(rows, c.kv_heads, c.head_dim)
        q = _ref_neox_rope(_ref_rmsnorm(q, w["q_norm_w"][layer], c.rms_eps), cos, sin)
        k = _ref_neox_rope(_ref_rmsnorm(k, w["k_norm_w"][layer], c.rms_eps), cos, sin)

        attn_out = _ref_swa_attention(
            q,
            k,
            v,
            kv[layer],
            x["kv_lens"],
            x["page_indices"],
            cfg=c,
        )
        o_local = fp8_linear(attn_out, w["o_w"][layer], w["o_s"][layer]).astype(
            jnp.bfloat16
        )
        o_out = maybe_psum(o_local)
        o_out = _ref_grouped_conv(
            o_out, c_attn[:, 1], w["attn_conv_base1"][layer], cfg=c
        )
        residual = (residual.astype(jnp.float32) + o_out.astype(jnp.float32)).astype(
            jnp.bfloat16
        )
        h = _ref_rmsnorm(residual, w["post_norm_w"][layer], c.rms_eps)

        c_mlp = fp8_linear(h, w["mlp_conv_w"][layer], w["mlp_conv_s"][layer]).reshape(
            rows, 2, c.conv_taps, c.conv_groups
        )
        h_mlp = _ref_grouped_conv(h, c_mlp[:, 0], w["mlp_conv_base0"][layer], cfg=c)
        gu = fp8_linear(h_mlp, w["gate_up_w"][layer], w["gate_up_s"][layer])
        act = (jax.nn.silu(gu[:, : c.inter_local]) * gu[:, c.inter_local :]).astype(
            jnp.bfloat16
        )
        d_local = fp8_linear(act, w["down_w"][layer], w["down_s"][layer]).astype(
            jnp.bfloat16
        )
        d_out = maybe_psum(d_local)
        h = _ref_grouped_conv(d_out, c_mlp[:, 1], w["mlp_conv_base1"][layer], cfg=c)

    assert residual is not None
    residual = (residual.astype(jnp.float32) + h.astype(jnp.float32)).astype(
        jnp.bfloat16
    )
    h_final = _ref_rmsnorm(residual, w["final_norm_w"], c.rms_eps)
    draft_h = h_final.reshape(b, c.block_size, c.hidden)[:, 1:, :].reshape(
        b * c.gamma, c.hidden
    )

    logits = fp8_linear(draft_h, w["head_w"], w["head_s"])
    col_idx = jnp.arange(c.v_pad, dtype=jnp.int32)
    logits = jnp.where(col_idx[None, :] < c.v_local, logits, -jnp.inf)
    loc_vals, loc_idx = jax.lax.top_k(logits, c.top_k)
    me = jax.lax.axis_index(axis_name) if tp > 1 else jnp.int32(0)
    loc_ids = loc_idx.astype(jnp.int32) + me * jnp.int32(c.v_local)
    if tp > 1:
        all_vals = jax.lax.all_gather(loc_vals, axis_name, axis=1, tiled=True)
        all_ids = jax.lax.all_gather(loc_ids, axis_name, axis=1, tiled=True)
        cand_vals, pick = jax.lax.top_k(all_vals, c.top_k)
        cand_ids = jnp.take_along_axis(all_ids, pick, axis=1)
    else:
        cand_vals, cand_ids = loc_vals, loc_ids

    cand_vals = cand_vals.astype(jnp.float32) * jnp.float32(c.output_multiplier)
    if c.final_logit_softcapping is not None:
        cap = jnp.float32(c.final_logit_softcapping)
        cand_vals = jnp.tanh(cand_vals / cap) * cap
    return cand_ids, cand_vals, draft_h


class DFlashDraftMegakernel:
    """Serving-side manager holding packed K2 weights and per-bucket compiled callables.

    Args:
      packed_weights: Pre-packed DFlashPackedWeights built once at model load.
      tp: Tensor-parallel world size (must be 8 in serving).
      conv_slice: Whether to enable Stage 4 column-sliced kernel_projection.
      kv_dtype: Draft KV pool dtype ("fp8_e4m3" or "bfloat16").
      axis_name: Mesh axis name (default "model").
    """

    def __init__(
        self,
        *,
        packed_weights: DFlashPackedWeights,
        tp: int = 8,
        block_size: int = 4,
        conv_slice: bool = True,
        kv_dtype: str = "fp8_e4m3",
        axis_name: str = "model",
    ) -> None:
        if tp != 8:
            raise NotImplementedError(
                f"DFlashDraftMegakernel requires TP=8 in serving, got tp={tp}"
            )
        self.packed_weights = packed_weights
        self.tp = tp
        self.block_size = block_size
        self.conv_slice = conv_slice
        self.kv_dtype = kv_dtype
        self.axis_name = axis_name
        self._configs: dict[int, DFlashMKConfig] = {}

    def config_for(self, b: int) -> DFlashMKConfig:
        """Return (and cache) the validated DFlashMKConfig for batch size b."""
        if b not in self._configs:
            self._configs[b] = DFlashMKConfig.for_muse_spark(
                b=b,
                block_size=self.block_size,
                conv_slice=self.conv_slice,
                tp=self.tp,
                kv_dtype=self.kv_dtype,
            )
        return self._configs[b]

    def precompile(self, batch_sizes: Sequence[int]) -> None:
        """Build and cache kernel wrappers for every serving batch bucket."""
        for b in batch_sizes:
            _cached_draft_call(self.config_for(b), self.axis_name)

    def __call__(
        self, x: Mapping[str, Any], kv: Sequence[jax.Array], *, b: int
    ) -> tuple[tuple[jax.Array, jax.Array, jax.Array], list[jax.Array]]:
        """Execute K2 for batch size b using the pre-packed weights."""
        return dflash_draft_block(
            self.packed_weights,
            x,
            kv,
            b=b,
            block_size=self.block_size,
            conv_slice=self.conv_slice,
            tp=self.tp,
            axis_name=self.axis_name,
            cfg=self.config_for(b),
        )
