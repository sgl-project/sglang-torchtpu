# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Prefill tiles with transposed scores: S^T = K Q^T, O^T = V P^T.

The standard tile computes scores [(token, q head) rows, keys] and is bound by
MXU result pops: every f32 [8, 256] half of a QK or PV matmul is popped, the
PV result is as wide as a vreg although the head is 64 lanes, and the running
max / sum need cross-lane reductions and lane-replicated carries. With keys
along sublanes and (token, q head) rows along lanes:

* the column max and sum are elementwise across vregs (no cross-lane work),
* m, l and alpha are one lane vector per 128 rows instead of [rows, 128],
* O^T = V^T P^T is [head_dim, rows], 4x fewer MXU rows and result pops than
  P V, and a block of ones rows in V^T yields l for free,
* K streams through the MXU as the LHS; with fp8 K and fp8 q it takes one
  MXU op per 32 keys. q is quantized to fp8 here (a bf16 q would be upcast
  with K and double the MXU issue), so this path is not bit-exact with the
  standard tile.

One compute block is bq_c tokens x q heads = 128k lanes; scratch carries are
m [KV, 1, rows] and acc [KV, head_dim + 16, rows] in f32, and Q^T is built
once per (sequence, q block) in VMEM.
"""

import contextlib
import dataclasses
import math
import os

import jax
import jax.experimental.pallas as pl
import jax.experimental.pallas.tpu as pltpu
import jax.numpy as jnp
from jax import lax

from sglang_tpu.attention.pallas.batched_rpa import configs, utils

LOG2E = 1.0 / math.log(2.0)

# Minimax cubic for 2^f on [0, 1): max rel. error ~1e-4 (below bf16's 2^-8).
_EXP2_C = (1.0, 0.69583356, 0.22606716, 0.07802460)


def _exp2_valu(s: jax.Array) -> jax.Array:
    """exp2 on the VALU (no EUP): 2^floor(x) via the exponent bits times a cubic.

    Lets a share of the softmax exponentials bypass the single EUP, which is the
    binding unit of the unshifted streaming tile.
    """
    x = jnp.maximum(s.astype(jnp.float32), -126.0)
    xi = jnp.floor(x)
    f = x - xi
    c0, c1, c2, c3 = _EXP2_C
    poly = c0 + f * (c1 + f * (c2 + f * c3))
    scale = lax.bitcast_convert_type((xi.astype(jnp.int32) + 127) << 23, jnp.float32)
    return (poly * scale).astype(s.dtype)


@dataclasses.dataclass(frozen=True)
class LazyQ:
    """The q block left in VMEM: refresh_qt loads one KV head's rows when it rebuilds Q^T."""

    ref: jax.Ref  # u32 [KV * head_rows, aligned_q_head_dim]
    head_rows: int  # u32 rows of one KV head
    dtype: jnp.dtype

    def head(self, kv_head: int) -> jax.Array:
        """[rows, aligned_q_head_dim] of one KV head."""
        return utils.strided_load(
            self.ref, kv_head * self.head_rows, self.head_rows, 1, dtype=self.dtype
        )


def scope(cfgs: configs.RpaConfigs, name: str):
    """A named in-kernel region with transposed_trace, else nothing."""
    if cfgs.serve.transposed_trace:
        return jax.named_scope(name)
    return contextlib.nullcontext()


def refresh_qt(
    q: jax.Array | LazyQ,  # [1, KV, rows, aligned_q_head_dim]
    qt_ref: jax.Ref,  # [KV, aligned_kv_head_dim, rows]
    qkey_ref: jax.Ref,  # SMEM [2]: (s_idx, q_idx) the cached Q^T belongs to
    s_idx: jax.Array,
    q_idx: jax.Array,
    *,
    cfgs: configs.RpaConfigs,
):
    """Rebuilds the fp8 Q^T when the step moved to another (sequence, q block)."""
    changed = jnp.logical_or(s_idx != qkey_ref[0], q_idx != qkey_ref[1])

    @pl.when(changed)
    def _():
        scale = cfgs.model.sm_scale * LOG2E
        hd = cfgs.aligned_kv_head_dim
        for kv_head in range(cfgs.model.num_kv_heads):
            q_h = q.head(kv_head) if isinstance(q, LazyQ) else q[0, kv_head]
            if cfgs.serve.transposed_qt_bf16:
                qt = q_h.T[:hd].astype(jnp.float32) * scale  # [hd, rows]
            else:
                qh = q_h.astype(jnp.float32) * scale  # [rows, aligned_q_head_dim]
                qt = qh.T[:hd]  # [hd, rows]
            info = jnp.finfo(qt_ref.dtype)
            qt = jnp.clip(qt, float(info.min), float(info.max))
            qt_ref[kv_head] = qt.astype(qt_ref.dtype)
        qkey_ref[0] = s_idx
        qkey_ref[1] = q_idx


def skip_group_tokens(cfgs: configs.RpaConfigs) -> int:
    """Query tokens per partial-block loop iteration: the configured group rounded down
    to whole compute blocks, and to a divisor of the q block (the whole block if none)."""
    per = max(1, cfgs.serve.skip_pad_q_group // cfgs.bq_c_sz)
    n_blocks = cfgs.bq_sz // cfgs.bq_c_sz
    while n_blocks % per:
        per -= 1
    return per * cfgs.bq_c_sz


def store_tile(
    step: jax.Array,
    schedule_ref,
    acc_ref: jax.Ref,
    o_vref: jax.Ref,
    *,
    cfgs: configs.RpaConfigs,
    tok_ref: list | tuple = (),
):
    """Normalizes and writes the completed q block on its final k step.

    Factored out so ``kernel.py`` emits ``store()`` once after the
    ``full_tile`` / ``partial_q`` dispatch instead of duplicating it in up to
    four branches (keeping IMEM well inside Percale's 4 MiB limit at bq=1024).
    """
    heads = cfgs.aligned_num_q_heads_per_kv_head
    hd = cfgs.aligned_kv_head_dim
    rows = cfgs.bq_sz * heads
    no_max = cfgs.serve.no_max
    is_last_k = schedule_ref.is_last_k[step, 0] == 1

    def store_tok():
        """o[0] as the q block's [bq, Hkv * G * hd] rows. Per KV head and TOK_TOKENS-token
        slice: bf16 O^T is transposed into tok_ref ([(token, head), hd], i.e. u32 rows
        (token, head pair) holding heads (2m, 2m + 1)); u32 row (t, r) of slot 0 takes heads
        (4r, 4r + 2) at lanes 0..63 and (4r + 1, 4r + 3) at 64..127 (low, high half)."""
        (xt_ref,) = tok_ref
        assert heads == 8 and hd == 64 and cfgs.aligned_q_head_dim == 128
        assert cfgs.bq_sz % configs.TOK_TOKENS == 0
        o_u32 = o_vref.at[0].bitcast(jnp.uint32).reshape(-1, cfgs.aligned_q_head_dim)
        xt_u32 = xt_ref.bitcast(jnp.uint32)  # [(token, head pair), hd]
        nt = configs.TOK_TOKENS
        lo16, hi16 = jnp.uint32(0xFFFF), jnp.uint32(0xFFFF0000)
        for kv_head in range(cfgs.model.num_kv_heads):
            for t0 in range(0, cfgs.bq_sz, nt):
                cols = pl.ds(t0 * heads, nt * heads)
                l = acc_ref[kv_head, hd : hd + 1, cols]
                if no_max and cfgs.serve.skip_pad_q:
                    l = jnp.maximum(l, 1e-30)
                o_t = acc_ref[kv_head, :hd, cols] * pl.reciprocal(l, approx=True)
                o_t = o_t.astype(cfgs.serve.dtype_out)
                if cfgs.serve.out_head_norm_eps is not None:
                    # O^T: a head's values are a column, the norm a sublane reduction
                    o_t = utils.head_norm(
                        o_t, 0, cfgs.model.head_dim, cfgs.serve.out_head_norm_eps
                    )
                xt_ref[...] = o_t.T
                for j in range(2):
                    a = xt_u32[pl.ds(2 * j, nt, 4)]  # heads (4j, 4j + 1)
                    b = xt_u32[pl.ds(2 * j + 1, nt, 4)]  # heads (4j + 2, 4j + 3)
                    w = jnp.concatenate(
                        [(a & lo16) | (b << 16), (a >> 16) | (b & hi16)], axis=1
                    )
                    r = kv_head * 2 + j
                    o_u32[pl.ds(t0 * 4 + r, nt, 4)] = w
        if no_max:
            acc_ref[...] = jnp.zeros_like(acc_ref)

    def store():
        outs = []
        for kv_head in range(cfgs.model.num_kv_heads):
            acc = acc_ref[kv_head]  # [acc rows, rows]
            l = acc[hd : hd + 1]
            if no_max and cfgs.serve.skip_pad_q:
                # Skipped groups keep acc == 0 (l == 0): output 0 there, not NaN.
                # Exact for real rows, whose l >= 2^-64 (a query sees its own key).
                l = jnp.maximum(l, 1e-30)
            o_t = acc[:hd] * pl.reciprocal(l, approx=True)
            if cfgs.serve.out_head_norm_eps is not None:
                o_t = utils.head_norm(
                    o_t.astype(cfgs.serve.dtype_out),
                    0,
                    cfgs.model.head_dim,
                    cfgs.serve.out_head_norm_eps,
                )
            pad = cfgs.aligned_q_head_dim - hd
            if pad:
                o_t = jnp.concatenate([o_t, jnp.zeros((pad, rows), o_t.dtype)], axis=0)
            outs.append(
                o_t.T.astype(cfgs.serve.dtype_out)
            )  # [rows, aligned_q_head_dim]
        out = jnp.stack(outs, axis=0)
        o_u32_vref = o_vref.at[0].bitcast(jnp.uint32)
        out_ref = o_u32_vref.reshape(-1, cfgs.aligned_q_head_dim)
        out = pltpu.bitcast(out, out_ref.dtype).reshape(out_ref.shape)
        utils.strided_store(out_ref, 0, out_ref.shape[0], 1, out)
        if no_max:
            # No alpha == 0 restart without a running max: clear for the next block.
            acc_ref[...] = jnp.zeros_like(acc_ref)

    lax.cond(
        is_last_k, store_tok if cfgs.serve.transposed_out_tok else store, lambda: None
    )


def _head(x: jax.Array, kv_head) -> jax.Array:
    """x[0, kv_head] of [1, KV, rows, cols] fp8; a traced head (transposed_kv_loop)
    selects among the heads' u32 words."""
    if isinstance(kv_head, int):
        return x[0, kv_head]
    words = [pltpu.bitcast(x[0, h], jnp.uint32) for h in range(x.shape[1])]
    out = words[0]
    for h in range(1, len(words)):
        out = jnp.where(kv_head == h, words[h], out)
    return pltpu.bitcast(out, x.dtype)


def tile(
    step: jax.Array,
    k: jax.Array,  # [1, KV, aligned_kv_head_dim, bkv] fp8
    v: jax.Array,  # [1, KV, aligned_kv_head_dim, bkv] fp8
    schedule_ref,
    m_ref: jax.Ref,  # [KV, 1, rows] f32, base-2 running max
    acc_ref: jax.Ref,  # [KV, acc_rows, rows] f32: O^T, then l in row aligned_kv_head_dim
    qt_ref: jax.Ref,  # [KV, aligned_kv_head_dim, rows] fp8
    o_vref: jax.Ref,
    *,
    processed_q_len: jax.Array,
    processed_kv_len: jax.Array,
    apply_mask: bool,
    cfgs: configs.RpaConfigs,
    q_rows: jax.Array | None = None,
    emit_store: bool = True,
):
    """``q_rows``: the q block's real queries when it may be partial. Its compute blocks
    then run in a loop over skip_group_tokens groups up to the last query. With
    no_max this is the unshifted streaming tile (skipped groups keep acc == 0, which
    store_tile() clears after every q block); else ``_tile_shifted``, where the groups
    past the last query only set m to -inf, so the next q block starts clean."""
    heads = cfgs.aligned_num_q_heads_per_kv_head
    hd = cfgs.aligned_kv_head_dim
    bkv = cfgs.bkv_sz
    lanes = cfgs.bq_c_sz * heads
    offset = processed_kv_len - processed_q_len  # kv index of the first query
    # QK-normed q and k bound |s| (log2 units) far inside exp2's range.
    no_max = cfgs.serve.no_max
    if cfgs.serve.transposed_kv_loop and (not no_max or cfgs.serve.transposed_chunk_vt):
        raise ValueError("transposed_kv_loop needs no_max and not transposed_chunk_vt")

    if apply_mask:
        kv_iota = lax.broadcasted_iota(jnp.int32, (bkv, lanes), 0)
        q_iota = lax.broadcasted_iota(jnp.int32, (bkv, lanes), 1) // heads
        q_kv_diff = q_iota - kv_iota

    # Partial q blocks (skip_pad_q): groups of compute blocks covering
    # skip_group_tokens tokens; only the groups up to the last real query run.
    group_tokens = skip_group_tokens(cfgs)
    per_group = group_tokens // cfgs.bq_c_sz
    n_groups = cfgs.bq_sz // group_tokens
    grouped = q_rows is not None and n_groups > 1
    live_groups = (
        jnp.clip((q_rows + group_tokens - 1) // group_tokens, 1, n_groups)
        if grouped
        else None
    )

    if no_max:
        # Unshifted softmax (QK-normed models: |base-2 score| <= ~64, so exp2
        # cannot overflow bf16 / the f32 sums): stream the tile in key chunks so a
        # chunk's scores and probabilities never leave vregs, and drop the running
        # max, its reduction and the alpha rescale. acc is cleared after each
        # finished q block in store_tile(), so skipped groups keep acc == 0.
        kc_cap = cfgs.serve.transposed_key_chunk or min(bkv, 1536)
        kc = math.gcd(bkv, min(bkv, kc_cap))
        chunk_vt = cfgs.serve.transposed_chunk_vt

        def head_body(kv_head):
            kh = _head(k, kv_head)  # [hd, bkv] fp8
            ones_rows = cfgs.acct_scratch_shape[1] - hd
            vt = None
            if not chunk_vt:
                vt = jnp.concatenate(
                    [
                        _head(v, kv_head).astype(jnp.bfloat16),
                        jnp.ones((ones_rows, bkv), jnp.bfloat16),
                    ],
                    axis=0,
                )  # [acc rows, bkv]

            def q_chunk(
                bq_start, cs, kh=kh, vt=vt, kv_head=kv_head, ones_rows=ones_rows
            ):
                qt = qt_ref[kv_head, :, cs]  # [hd, lanes] fp8
                o_t = None
                for c0 in range(0, bkv, kc):
                    s = lax.dot_general(
                        kh[:, c0 : c0 + kc],
                        qt,
                        (((0,), (0,)), ((), ())),
                        preferred_element_type=(
                            jnp.bfloat16
                            if cfgs.serve.transposed_s_bf16
                            else jnp.float32
                        ),
                    ).astype(jnp.bfloat16)  # [kc, lanes]
                    if apply_mask:
                        diff = q_kv_diff[c0 : c0 + kc]
                        mask = diff >= offset - bq_start
                        if (window := cfgs.model.sliding_window) is not None:
                            mask = jnp.logical_and(
                                mask, diff < window + offset - bq_start
                            )
                        s = jnp.where(mask, s, cfgs.model.mask_value)
                    every = cfgs.serve.transposed_valu_exp2_every
                    if every and (c0 // kc) % every == every - 1:
                        p = _exp2_valu(s)  # this chunk's exponentials on the VALU
                    else:
                        p = jnp.exp2(s)  # [kc, lanes] bf16 on the EUP
                    if chunk_vt:
                        # Only this chunk's V^T (+ ones rows) is live: fewer vregs held
                        # across the q-chunk loop (the whole [acc rows, bkv] spills).
                        vt_c = jnp.concatenate(
                            [
                                v[0, kv_head, :, c0 : c0 + kc].astype(jnp.bfloat16),
                                jnp.ones((ones_rows, kc), jnp.bfloat16),
                            ],
                            axis=0,
                        )
                    else:
                        vt_c = vt[:, c0 : c0 + kc]
                    part = lax.dot_general(
                        vt_c,
                        p,
                        (((1,), (0,)), ((), ())),
                        preferred_element_type=jnp.float32,
                    )  # [acc rows, lanes]
                    o_t = part if o_t is None else o_t + part
                acc_ref[kv_head, :, cs] = acc_ref[kv_head, :, cs] + o_t

            n_qc = cfgs.bq_sz // cfgs.bq_c_sz
            loop_unroll = int(os.environ.get("SGLANG_TPU_RPA_QCHUNK_LOOP", "0"))
            # Masked boundary tiles run at most 1-2 times per q block on global
            # layers; rolling them when total compute blocks > 32 keeps hot
            # full_tile 100% unrolled while holding kernel IMEM well inside
            # Percale's 4 MiB budget at bq=1024.
            mask_loop_unroll = (
                4
                if (
                    apply_mask
                    and not loop_unroll
                    and n_qc * cfgs.model.num_kv_heads > 32
                )
                else loop_unroll
            )
            if grouped:
                sub = math.gcd(per_group, 2 if apply_mask else 4)
                steps_per_group = per_group // sub
                sub_tokens = sub * cfgs.bq_c_sz
                sub_lanes = sub * lanes

                def run_group(
                    s_idx,
                    carry,
                    q_chunk=q_chunk,
                    sub=sub,
                    sub_tokens=sub_tokens,
                    sub_lanes=sub_lanes,
                ):
                    for j in range(sub):
                        bq_start = s_idx * sub_tokens + j * cfgs.bq_c_sz
                        lane0 = pl.multiple_of(s_idx * sub_lanes + j * lanes, lanes)
                        q_chunk(bq_start, pl.ds(lane0, lanes))
                    return carry

                lax.fori_loop(0, live_groups * steps_per_group, run_group, 0)
            elif mask_loop_unroll and n_qc > 1:

                def body(i, carry, q_chunk=q_chunk):
                    bq_start = i * cfgs.bq_c_sz
                    cs = pl.ds(pl.multiple_of(i * lanes, lanes), lanes)
                    q_chunk(bq_start, cs)
                    return carry

                lax.fori_loop(0, n_qc, body, 0, unroll=min(mask_loop_unroll, n_qc))
            else:
                for bq_start in range(0, cfgs.bq_sz, cfgs.bq_c_sz):
                    q_chunk(bq_start, slice(bq_start * heads, bq_start * heads + lanes))

        if (
            cfgs.serve.transposed_kv_loop
            and not apply_mask
            and not cfgs.serve.transposed_kv_unroll & 1
        ):
            pl.loop(0, cfgs.model.num_kv_heads)(head_body)
        else:
            for kv_head in range(cfgs.model.num_kv_heads):
                head_body(kv_head)
    else:
        _tile_shifted(
            step,
            k,
            v,
            schedule_ref,
            m_ref,
            acc_ref,
            qt_ref,
            q_kv_diff=q_kv_diff if apply_mask else None,
            offset=offset,
            apply_mask=apply_mask,
            cfgs=cfgs,
            grouped=grouped,
            live_groups=live_groups,
        )

    if emit_store:
        store_tile(step, schedule_ref, acc_ref, o_vref, cfgs=cfgs)


def _tile_shifted(
    step,
    k,
    v,
    schedule_ref,
    m_ref,
    acc_ref,
    qt_ref,
    *,
    q_kv_diff,
    offset,
    apply_mask,
    cfgs,
    grouped=False,
    live_groups=None,
):
    """The online-softmax transposed tile (running base-2 max).

    With ``grouped`` (skip_pad_q on a partial q block) the compute blocks run in a
    loop over the ``live_groups`` groups up to the last query; the groups past it
    only set m to -inf, so the next q block starts clean (acc stays finite).
    """
    heads = cfgs.aligned_num_q_heads_per_kv_head
    hd = cfgs.aligned_kv_head_dim
    bkv = cfgs.bkv_sz
    lanes = cfgs.bq_c_sz * heads
    group_tokens = skip_group_tokens(cfgs)
    per_group = group_tokens // cfgs.bq_c_sz
    n_groups = cfgs.bq_sz // group_tokens
    group_lanes = group_tokens * heads

    def block(kv_head, kh, vt, bq_start, cs):
        """One compute block: queries [bq_start, bq_start + bq_c_sz) of the q block,
        lanes ``cs`` (a static slice, or a pl.ds at a traced lane offset)."""
        qt = qt_ref[kv_head, :, cs]  # [hd, lanes] fp8
        s = lax.dot_general(
            kh, qt, (((0,), (0,)), ((), ())), preferred_element_type=jnp.float32
        )  # [bkv, lanes]
        s = s.astype(jnp.bfloat16)
        if apply_mask:
            # key index kv_iota + processed_kv_len <= query index
            # q_iota + bq_start + processed_q_len, i.e. q_kv_diff >= offset - bq_start.
            mask = q_kv_diff >= offset - bq_start
            if (window := cfgs.model.sliding_window) is not None:
                mask = jnp.logical_and(mask, q_kv_diff < window + offset - bq_start)
            s = jnp.where(mask, s, cfgs.model.mask_value)
        m_prev = m_ref[kv_head, :, cs]  # [1, lanes]
        m_cur = jnp.max(s, axis=0, keepdims=True).astype(jnp.float32)
        m_new = jnp.maximum(m_prev, m_cur)
        alpha = jnp.exp2(m_prev - m_new)
        p = jnp.exp2(s - m_new.astype(jnp.bfloat16))  # [bkv, lanes] bf16
        if cfgs.serve.transposed_fp8_p:
            # p in (0, 1] and V fp8: one 8-bit MXU pass for O^T (and l).
            o_t = lax.dot_general(
                vt.astype(jnp.float8_e4m3fn),
                p.astype(jnp.float8_e4m3fn),
                (((1,), (0,)), ((), ())),
                preferred_element_type=jnp.float32,
            )
        else:
            o_t = lax.dot_general(
                vt, p, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
            )  # [acc rows, lanes]: O^T rows, then the row sums
        acc_ref[kv_head, :, cs] = alpha * acc_ref[kv_head, :, cs] + o_t
        # A finished q block starts its next one from -inf (alpha == 0 then
        # clears acc and l).
        m_ref[kv_head, :, cs] = jnp.where(
            schedule_ref.is_last_k[step, 0], -jnp.inf, m_new
        )

    for kv_head in range(cfgs.model.num_kv_heads):
        kh = k[0, kv_head]  # [hd, bkv] fp8, contracted on dim 0: the MXU LHS
        ones_rows = cfgs.acct_scratch_shape[1] - hd
        vt = jnp.concatenate(
            [
                v[0, kv_head].astype(jnp.bfloat16),
                jnp.ones((ones_rows, bkv), jnp.bfloat16),
            ],
            axis=0,
        )  # [acc rows, bkv]
        if not grouped:
            for bq_start in range(0, cfgs.bq_sz, cfgs.bq_c_sz):
                cs = slice(bq_start * heads, bq_start * heads + lanes)
                block(kv_head, kh, vt, bq_start, cs)
            continue

        def run_group(g, carry, kv_head=kv_head, kh=kh, vt=vt):
            for j in range(per_group):
                bq_start = g * group_tokens + j * cfgs.bq_c_sz
                lane0 = pl.multiple_of(g * group_lanes + j * lanes, lanes)
                block(kv_head, kh, vt, bq_start, pl.ds(lane0, lanes))
            return carry

        def reset_group(g, carry, kv_head=kv_head):
            lane0 = pl.multiple_of(g * group_lanes, group_lanes)
            m_ref[kv_head, :, pl.ds(lane0, group_lanes)] = jnp.full(
                (1, group_lanes), -jnp.inf, jnp.float32
            )
            return carry

        lax.fori_loop(0, live_groups, run_group, 0)
        lax.fori_loop(live_groups, n_groups, reset_group, 0)


TRI_CHUNK = 128  # keys per chunk of tile_tri: K and V^T hold keys along lanes


def tri_offsets(cfgs: configs.RpaConfigs) -> tuple[int, ...]:
    """First query minus first key of the masked tiles tile_tri covers: every multiple of
    gcd(bq, bkv) whose tile is neither full nor empty (contexts aligned to that gcd)."""
    w = cfgs.model.sliding_window
    bq, bkv = cfgs.bq_sz, cfgs.bkv_sz
    g = math.gcd(bq, bkv)
    out = []
    for r in range(-(bq // g) * g, bkv + (w or 0) + g, g):
        empty = r + bq - 1 < 0 or (w is not None and r - (bkv - 1) >= w)
        full = r >= bkv - 1 and (w is None or r + bq - 1 < w)
        if not empty and not full:
            out.append(r)
    assert len(out) <= 4, (bq, bkv, w, out)
    return tuple(out)


def _tri_range(rel: int, q_lo: int, q_hi: int, cfgs: configs.RpaConfigs):
    """Static visible key range [a, b) (TRI_CHUNK aligned) of one compute block (queries
    q_lo..q_hi of the tile) and the starts of its TRI_CHUNK chunks that need the mask."""
    w = cfgs.model.sliding_window
    bkv, c = cfgs.bkv_sz, TRI_CHUNK
    live, masked = [], []
    for a in range(0, bkv, c):
        b = min(bkv, a + c)
        d_min, d_max = (
            rel + q_lo - (b - 1),
            rel + q_hi - a,
        )  # query - key over the chunk
        if d_max < 0 or (w is not None and d_min >= w):
            continue
        live.append(a)
        if not (d_min >= 0 and (w is None or d_max < w)):
            masked.append(a)
    if not live:
        return None
    return live[0], min(bkv, live[-1] + c), masked


def tile_tri(
    k: jax.Array,  # [1, KV, aligned_kv_head_dim, bkv] fp8
    v: jax.Array,  # [1, KV, aligned_kv_head_dim, bkv] fp8
    acc_ref: jax.Ref,
    qt_ref: jax.Ref,
    *,
    rel: int,
    cfgs: configs.RpaConfigs,
):
    """The unshifted streaming tile of a masked tile with a static first query minus first
    key (rel): each compute block scores only its visible key range, one QK and one PV
    matmul, with an additive mask on the boundary chunks (shared static patterns)."""
    assert cfgs.serve.no_max
    heads = cfgs.aligned_num_q_heads_per_kv_head
    hd = cfgs.aligned_kv_head_dim
    bkv = cfgs.bkv_sz
    lanes = cfgs.bq_c_sz * heads
    w = cfgs.model.sliding_window
    c = TRI_CHUNK
    s_dtype = jnp.bfloat16 if cfgs.serve.transposed_s_bf16 else jnp.float32
    biases = {}

    def bias(d0: int) -> jax.Array:
        """0 / -3e4 for key row r, lane l of a chunk whose query - key is d0 + l // heads - r."""
        if d0 not in biases:
            d = (
                lax.broadcasted_iota(jnp.int32, (c, lanes), 1) // heads
                - lax.broadcasted_iota(jnp.int32, (c, lanes), 0)
                + d0
            )
            ok = d >= 0
            if w is not None:
                ok = jnp.logical_and(ok, d < w)
            biases[d0] = jnp.where(ok, 0.0, -3e4).astype(jnp.bfloat16)
        return biases[d0]

    ones_rows = cfgs.acct_scratch_shape[1] - hd

    def head_kv(kv_head):
        vt = jnp.concatenate(
            [
                _head(v, kv_head).astype(jnp.bfloat16),
                jnp.ones((ones_rows, bkv), jnp.bfloat16),
            ],
            axis=0,
        )
        return _head(k, kv_head), vt  # K after V^T: the unrolled kernel's op order

    blocks = []
    for bq_start in range(0, cfgs.bq_sz, cfgs.bq_c_sz):
        rng = _tri_range(rel, bq_start, bq_start + cfgs.bq_c_sz - 1, cfgs)
        if rng is not None:
            blocks.append((bq_start, rng))

    def head_blocks(kv_head, kh, vt):
        for bq_start, rng in blocks:
            a, b, masked = rng
            cs = slice(bq_start * heads, bq_start * heads + lanes)
            s = lax.dot_general(
                kh[:, a:b],
                qt_ref[kv_head, :, cs],
                (((0,), (0,)), ((), ())),
                preferred_element_type=s_dtype,
            ).astype(jnp.bfloat16)  # [b - a, lanes]
            if masked:
                pieces, r = [], a
                for m0 in masked:
                    if m0 > r:
                        pieces.append(s[r - a : m0 - a])
                    pieces.append(s[m0 - a : m0 - a + c] + bias(rel + bq_start - m0))
                    r = m0 + c
                if r < b:
                    pieces.append(s[r - a :])
                s = jnp.concatenate(pieces, axis=0) if len(pieces) > 1 else pieces[0]
            p = jnp.exp2(s)
            o_t = lax.dot_general(
                vt[:, a:b],
                p,
                (((1,), (0,)), ((), ())),
                preferred_element_type=jnp.float32,
            )
            acc_ref[kv_head, :, cs] = acc_ref[kv_head, :, cs] + o_t

    if cfgs.serve.transposed_kv_loop and not cfgs.serve.transposed_kv_unroll & 2:

        @pl.loop(0, cfgs.model.num_kv_heads)
        def _(kv_head):
            biases.clear()  # bias values are traced inside the loop body
            head_blocks(kv_head, *head_kv(kv_head))

    else:
        kvs = [head_kv(h) for h in range(cfgs.model.num_kv_heads)]
        for kv_head in range(cfgs.model.num_kv_heads):
            head_blocks(kv_head, *kvs[kv_head])
