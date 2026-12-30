# SPDX-License-Identifier: Apache-2.0
"""Torch custom-op wrappers for sparse-MLA fused query preparation kernels."""

from __future__ import annotations

import torch

from sglang_tpu.attention.pallas.mla_sparse.query_prep import (
    absorbed_padded_key_query,
    absorbed_padded_query,
    absorbed_padded_query_heads,
    padded_head_dim,
    roped_key,
    unpack_window_queries,
)
from sglang_tpu.pallas_jax_op import cpu_export_jax_op

_OPS: dict = {}


def build_padded_query_op(*, head_major: bool = False, token_major: bool = False):
    """Torch op for ``[q_nope @ w_kc, rope(q_pe), 0]`` per head."""
    token_major = head_major and token_major
    key = ("padded_query", head_major, token_major)
    if key in _OPS:
        return _OPS[key]
    suffix = ("_hmt" if token_major else "_hm") if head_major else ""

    def _wrapped(q, w_kc, cos_sin, rot):
        return absorbed_padded_query(
            q, w_kc, cos_sin, rot, head_major=head_major, token_major_out=token_major
        )

    op = cpu_export_jax_op(
        f"sglang_tpu_pallas::mla_absorbed_padded_query{suffix}",
        _wrapped,
        fake_impl=lambda q, w_kc, cos_sin, rot: q.new_empty(
            (q.shape[0], w_kc.shape[0], padded_head_dim(w_kc.shape[2], rot.shape[0]))
        ),
    )
    _OPS[key] = op
    return op


def build_padded_key_query_op(*, head_major: bool = False, token_major: bool = False):
    """Torch op for padded query plus roped ``k_pe`` in one kernel."""
    token_major = head_major and token_major
    key = ("padded_key_query", head_major, token_major)
    if key in _OPS:
        return _OPS[key]
    suffix = ("_hmt" if token_major else "_hm") if head_major else ""

    def _wrapped(q, w_kc, cos_sin, rot, k_pe):
        return absorbed_padded_key_query(
            q,
            w_kc,
            cos_sin,
            rot,
            k_pe,
            head_major=head_major,
            token_major_out=token_major,
        )

    op = cpu_export_jax_op(
        f"sglang_tpu_pallas::mla_absorbed_padded_key_query{suffix}",
        _wrapped,
        fake_impl=lambda q, w_kc, cos_sin, rot, k_pe: (
            q.new_empty(
                (
                    q.shape[0],
                    w_kc.shape[0],
                    padded_head_dim(w_kc.shape[2], rot.shape[0]),
                )
            ),
            torch.empty_like(k_pe),
        ),
    )
    _OPS[key] = op
    return op


def build_key_rope_op():
    """Torch op for standalone roped ``k_pe`` (SGLANG_TPU_DSA_QUERY_PREP_KEY_FIRST)."""
    key = ("key_rope",)
    if key in _OPS:
        return _OPS[key]
    op = cpu_export_jax_op(
        "sglang_tpu_pallas::mla_key_rope",
        roped_key,
        fake_impl=lambda k_pe, cos_sin, rot: k_pe.new_empty(
            k_pe.shape, dtype=cos_sin.dtype
        ),
    )
    _OPS[key] = op
    return op


def build_padded_heads_query_op(with_key: bool):
    """Torch op for head-major padded query (optionally with roped ``k_pe``)."""
    key = ("padded_heads_query", with_key)
    if key in _OPS:
        return _OPS[key]
    suffix = "k" if with_key else ""
    op_name = f"sglang_tpu_pallas::mla_absorbed_padded_query_heads{suffix}"

    def _heads(q, w_kc, cos_sin, rot, k_pe):
        out, key_out = absorbed_padded_query_heads(
            q, w_kc, cos_sin, rot, k_pe, with_key=with_key
        )
        return out.reshape(q.shape[0], w_kc.shape[0], out.shape[-1]), key_out

    def _qfake(q, w_kc, rot):
        return q.new_empty(
            (q.shape[0], w_kc.shape[0], padded_head_dim(w_kc.shape[2], rot.shape[0]))
        )

    if with_key:
        op = cpu_export_jax_op(
            op_name,
            lambda q, w_kc, cos_sin, rot, k_pe: _heads(q, w_kc, cos_sin, rot, k_pe),
            fake_impl=lambda q, w_kc, cos_sin, rot, k_pe: (
                _qfake(q, w_kc, rot),
                torch.empty_like(k_pe),
            ),
        )
    else:
        op = cpu_export_jax_op(
            op_name,
            lambda q, w_kc, cos_sin, rot: _heads(q, w_kc, cos_sin, rot, None)[0],
            fake_impl=lambda q, w_kc, cos_sin, rot: _qfake(q, w_kc, rot),
        )
    _OPS[key] = op
    return op


def build_window_query_unpack_op():
    """Torch op unpacking ``[world, rows, heads, d]`` to ``[rows, world * heads, d]``."""
    key = ("window_query_unpack",)
    if key in _OPS:
        return _OPS[key]
    op = cpu_export_jax_op(
        "sglang_tpu_pallas::mla_unpack_window_queries",
        unpack_window_queries,
        fake_impl=lambda x: x.new_empty(
            (x.shape[1], x.shape[0] * x.shape[2], x.shape[3])
        ),
    )
    _OPS[key] = op
    return op
