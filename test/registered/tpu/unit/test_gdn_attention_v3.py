"""Correctness tests for the vendored Pallas fused Conv1D + GDN kernel.

The kernel lives in ``sglang_tpu.attention.pallas.gdn`` (public entry
``fused_conv1d_gdn``). These tests build small ragged batches and compare the
kernel output and updated conv/recurrent state against an in-file pure-JAX
eager reference that runs the gated-delta-rule sequence-by-sequence.

Cases covered (kernel vs. reference, bf16-ish tolerance):

* single long prefill
* mixed multi-sequence prefill
* decode-only batch
* mixed prefill + decode in one call
* padded batches (trailing dummy sequences)

Multi-tile state pipeline regressions, ported with vllm-project/vllm-torchtpu#1927
(a later tile's state load must not overwrite an in-flight checkpoint store):

* CPU interpret-mode DMA race detection (decode + prefill, and a W=8 verify)
* multi-tile batched decode keeps every sequence's state (fp32 / bf16)
* multi-tile W=8 verify windows write the right checkpoints

Plus two state-plumbing invariants:

* ``has_initial_state=False`` masks a stale (non-zero) slot so a fresh
  prefill matches a fresh-zero slot bit-for-bit.
* ``has_initial_state=True`` continues a chunked prefill from the slot's
  state, matching the equivalent single-shot prefill.

The kernel is pure JAX/Pallas and requires a TPU device; tests are skipped
otherwise, except the race test, which runs in CPU interpret mode. They do **not** depend on torch_tpu or the SGLang server runtime.

Adapted from vllm-torchtpu ``tests/kernels/test_gdn_attention_v3.py``.

Usage:
    python test/registered/tpu/unit/test_gdn_attention_v3.py
"""

from __future__ import annotations

import math
import unittest

from sglang.test.ci.ci_register import register_tpu_ci
from sglang.test.ci.gate_matrix import sweep
from sglang.test.test_utils import CustomTestCase

register_tpu_ci(est_time=300, suite="stage-a-test-tpu-unit", chips=1)
# The reachable-tile sweep is ~45% of this file. The gate walks one head split;
# the nightly walks every served one.
register_tpu_ci(est_time=450, suite="nightly-tpu-4-v7", nightly=True)


def _has_jax() -> bool:
    try:
        import jax  # noqa: F401
    except Exception:
        return False
    return True


def _has_jax_tpu() -> bool:
    if not _has_jax():
        return False
    import jax

    try:
        return any("TPU" in d.device_kind for d in jax.devices())
    except Exception:
        return False


_SKIP_REASON = "Requires JAX with a TPU device"


if _has_jax():
    import sys

    import jax
    import jax.numpy as jnp
    import numpy as np


def _l2_normalize(x, eps: float = 1e-6):
    x_f32 = x.astype(jnp.float32)
    norm = jnp.sqrt(jnp.sum(x_f32 * x_f32, axis=-1, keepdims=True) + eps)
    return (x_f32 / norm).astype(x.dtype)


def _gdn_attention_ref(
    qkv,
    b,
    a,
    conv_state,
    recurrent_state,
    conv_weight,
    conv_bias,
    a_log,
    dt_bias,
    query_start_loc,
    state_indices,
    distribution,
    seq_lens,
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
    kernel_size: int,
):
    """Eager GDN attention, sequence-by-sequence, in float32.

    Bypasses the ragged-masking complexity of the kernel by slicing each
    sequence out of the packed batch using ``query_start_loc``.
    """
    num_tokens = qkv.shape[0]
    num_valid_seqs = int(distribution[2])

    out_mixed_qkv = jnp.zeros_like(qkv)
    new_conv_state = jnp.array(conv_state)
    new_recurrent_state = jnp.array(recurrent_state)
    output = jnp.zeros((num_tokens, n_v * d_v), dtype=qkv.dtype)

    # Part 1: causal depthwise conv1d per sequence.
    for req_idx in range(num_valid_seqs):
        s = int(state_indices[req_idx])
        start = int(query_start_loc[req_idx])
        end = int(query_start_loc[req_idx + 1])
        query_len = end - start
        if query_len <= 0:
            continue

        has_init = bool((seq_lens[req_idx] - query_len) > 0)
        if has_init:
            c_state = new_conv_state[s]
        else:
            c_state = jnp.zeros_like(new_conv_state[s])
            new_recurrent_state = new_recurrent_state.at[s].set(
                jnp.zeros_like(new_recurrent_state[s])
            )

        X = qkv[start:end]
        x_full = jnp.concatenate([c_state, X], axis=0)
        acc = jnp.zeros((query_len, qkv.shape[-1]), dtype=jnp.float32)
        for k in range(kernel_size):
            acc += (
                x_full[k : k + query_len].astype(jnp.float32)
                * conv_weight[:, 0, k].astype(jnp.float32)[None, :]
            )
        if conv_bias is not None:
            acc += conv_bias.astype(jnp.float32)[None, :]
        conv_out = acc.astype(qkv.dtype)
        new_conv_state = new_conv_state.at[s].set(x_full[-(kernel_size - 1) :])
        out_mixed_qkv = out_mixed_qkv.at[start:end].set(conv_out)

    out_mixed_qkv = jax.nn.silu(out_mixed_qkv)

    # Part 2: gated-delta-rule recurrence per sequence.
    for req_idx in range(num_valid_seqs):
        s = int(state_indices[req_idx])
        start = int(query_start_loc[req_idx])
        end = int(query_start_loc[req_idx + 1])
        query_len = end - start
        if query_len <= 0:
            continue

        r_state = new_recurrent_state[s]
        qkv_seq = out_mixed_qkv[start:end]
        key_dim = n_kq * d_k
        q_seq = qkv_seq[:, :key_dim].reshape(query_len, n_kq, d_k)
        k_seq = qkv_seq[:, key_dim : key_dim * 2].reshape(query_len, n_kq, d_k)
        v_seq = qkv_seq[:, key_dim * 2 :].reshape(query_len, n_v, d_v)

        repeat_factor = n_v // n_kq
        if repeat_factor > 1:
            q_seq = jnp.repeat(q_seq, repeat_factor, axis=1)
            k_seq = jnp.repeat(k_seq, repeat_factor, axis=1)

        q_seq = _l2_normalize(q_seq)
        k_seq = _l2_normalize(k_seq)
        v_seq = v_seq.astype(jnp.float32)

        b_seq = b[start:end]
        a_seq = a[start:end]

        beta_seq = jax.nn.sigmoid(b_seq.astype(jnp.float32))
        g_seq = -jnp.exp(a_log.astype(jnp.float32))[None, :] * jax.nn.softplus(
            a_seq.astype(jnp.float32) + dt_bias.astype(jnp.float32)[None, :]
        )

        def step_fn(carry_state, xs):
            q_t, k_t, v_t, beta_t, g_t = xs
            q_t = q_t * (d_k**-0.5)
            exp_g = jnp.exp(g_t)

            k_state = jnp.einsum("hd, hdm -> hm", k_t, carry_state)
            v_diff = v_t - exp_g[:, None] * k_state
            v_new = beta_t[:, None] * v_diff

            q_state = jnp.einsum("hd, hdm -> hm", q_t, carry_state)
            q_k = jnp.sum(q_t * k_t, axis=-1, keepdims=True)
            out_step = exp_g[:, None] * q_state + q_k * v_new

            k_v_new = jnp.einsum("hd, hm -> hdm", k_t, v_new)
            new_state = carry_state * exp_g[:, None, None] + k_v_new

            return (new_state.astype(recurrent_state.dtype), out_step.astype(qkv.dtype))

        final_r_state, out_seq = jax.lax.scan(
            step_fn, r_state, (q_seq, k_seq, v_seq, beta_seq, g_seq)
        )
        new_recurrent_state = new_recurrent_state.at[s].set(final_r_state)
        output = output.at[start:end].set(out_seq.reshape(query_len, n_v * d_v))

    return (new_conv_state, new_recurrent_state), output


def gdn_attention_spec_ref(
    qkv: jnp.ndarray,
    b: jnp.ndarray,
    a: jnp.ndarray,
    conv_state: jnp.ndarray,
    recurrent_state: jnp.ndarray,
    conv_weight: jnp.ndarray,
    conv_bias: jnp.ndarray | None,
    a_log: jnp.ndarray,
    dt_bias: jnp.ndarray,
    query_start_loc: jnp.ndarray,
    state_indices: jnp.ndarray,
    read_offsets: jnp.ndarray,
    num_spec_seqs: int,
    seq_lens: jnp.ndarray,
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
    kernel_size: int,
) -> tuple[tuple[jnp.ndarray, jnp.ndarray], jnp.ndarray]:
    """Reference for SPEC mode: per-token state checkpoints with read offsets.

    Sequence s reads its initial state from slot
    `state_indices[s] + read_offsets[s]` and writes the state after window
    position t to slot `state_indices[s] + t`.
    """
    num_tokens = qkv.shape[0]
    new_conv_state = jnp.array(conv_state)
    new_recurrent_state = jnp.array(recurrent_state)
    output = jnp.zeros((num_tokens, n_v * d_v), dtype=qkv.dtype)

    for req_idx in range(num_spec_seqs):
        base = int(state_indices[req_idx])
        read_slot = base + int(read_offsets[req_idx])
        start = int(query_start_loc[req_idx])
        end = int(query_start_loc[req_idx + 1])
        query_len = end - start
        if query_len <= 0:
            continue

        has_init = bool((seq_lens[req_idx] - query_len) > 0)
        c_state = (
            conv_state[read_slot] if has_init else jnp.zeros_like(conv_state[read_slot])
        )
        r_state = (
            recurrent_state[read_slot]
            if has_init
            else jnp.zeros_like(recurrent_state[read_slot])
        )

        # Conv1D with per-token windows.
        X = qkv[start:end]
        x_full = jnp.concatenate([c_state, X], axis=0)
        acc = jnp.zeros((query_len, qkv.shape[-1]), dtype=jnp.float32)
        for k in range(kernel_size):
            acc += (
                x_full[k : k + query_len].astype(jnp.float32)
                * conv_weight[:, 0, k].astype(jnp.float32)[None, :]
            )
        if conv_bias is not None:
            acc += conv_bias.astype(jnp.float32)[None, :]
        conv_out = jax.nn.silu(acc).astype(qkv.dtype)
        for t in range(query_len):
            new_conv_state = new_conv_state.at[base + t].set(
                x_full[t + 1 : t + kernel_size]
            )

        # Recurrent GDN with per-token states.
        key_dim = n_kq * d_k
        q_seq = conv_out[:, :key_dim].reshape(query_len, n_kq, d_k)
        k_seq = conv_out[:, key_dim : key_dim * 2].reshape(query_len, n_kq, d_k)
        v_seq = conv_out[:, key_dim * 2 :].reshape(query_len, n_v, d_v)

        repeat_factor = n_v // n_kq
        if repeat_factor > 1:
            q_seq = jnp.repeat(q_seq, repeat_factor, axis=1)
            k_seq = jnp.repeat(k_seq, repeat_factor, axis=1)

        q_seq = _l2_normalize(q_seq)
        k_seq = _l2_normalize(k_seq)
        v_seq = v_seq.astype(jnp.float32)

        beta_seq = jax.nn.sigmoid(b[start:end].astype(jnp.float32))
        g_seq = -jnp.exp(a_log.astype(jnp.float32))[None, :] * jax.nn.softplus(
            a[start:end].astype(jnp.float32) + dt_bias.astype(jnp.float32)[None, :]
        )

        def step_fn(carry_state, xs):
            q_t, k_t, v_t, beta_t, g_t = xs
            q_t = q_t * (d_k**-0.5)
            exp_g = jnp.exp(g_t)

            k_state = jnp.einsum("hd, hdm -> hm", k_t, carry_state)
            v_diff = v_t - exp_g[:, None] * k_state
            v_new = beta_t[:, None] * v_diff

            q_state = jnp.einsum("hd, hdm -> hm", q_t, carry_state)
            q_k = jnp.sum(q_t * k_t, axis=-1, keepdims=True)
            out_step = exp_g[:, None] * q_state + q_k * v_new

            k_v_new = jnp.einsum("hd, hm -> hdm", k_t, v_new)
            new_state = carry_state * exp_g[:, None, None] + k_v_new
            new_state = new_state.astype(recurrent_state.dtype)

            return new_state, (out_step.astype(qkv.dtype), new_state)

        _, (out_seq, states_seq) = jax.lax.scan(
            step_fn, r_state, (q_seq, k_seq, v_seq, beta_seq, g_seq)
        )
        for t in range(query_len):
            new_recurrent_state = new_recurrent_state.at[base + t].set(states_seq[t])
        output = output.at[start:end].set(out_seq.reshape(query_len, n_v * d_v))

    return (new_conv_state, new_recurrent_state), output


_SERVED_GDN_HEADS = ((2, 8), (8, 32), (16, 64))
_SERVED_KDA_HEADS = ((3, 3), (12, 12), (4, 4), (32, 32))
_TOKEN_BUCKETS = (16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192)
_SLOT_COUNTS = (8, 16, 32, 64, 128, 256, 384, 512)


def _reachable_tile_batches(
    n_kq: int,
    n_v: int,
    state_dtype,
    window: int,
    attention_mode=None,
) -> list[dict]:
    """One batch per reachable decode or mixed tile size across serving buckets."""
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    from sglang_tpu.attention.pallas.gdn import compute_gdn, config, tiling

    if attention_mode is None:
        attention_mode = config.AttentionMode.GDN
    d_k = d_v = 128
    kernel_size = 4
    dim = 2 * n_kq * d_k + n_v * d_v
    num_lanes = pltpu.get_tpu_info().num_lanes
    batch_align = math.lcm(2, compute_gdn.INVERT_BLOCK)
    decode_limit = config.GDNConfig.get_vmem_limit_bytes(window)
    mixed_limit = config.GDNConfig.get_vmem_limit_bytes(1)

    seen_decode: set[int] = set()
    seen_mixed: set[int] = set()
    batches = []
    for batch_size in _TOKEN_BUCKETS:
        for num_seqs in _SLOT_COUNTS:
            if batch_size <= window:
                continue
            padded = pl.cdiv(batch_size, batch_align) * batch_align
            dec, mix = tiling.get_tile_sizes(
                batch_size=batch_size,
                num_seqs=num_seqs,
                padded_batch_size=padded,
                n_kq=n_kq,
                n_v=n_v,
                d_k=d_k,
                d_v=d_v,
                kernel_size=kernel_size,
                conv_state_dim_size=dim,
                act_out_dtype=jnp.dtype(jnp.bfloat16),
                recurrent_state_dtype=jnp.dtype(state_dtype),
                num_lanes=num_lanes,
                decode_vmem_limit_bytes=decode_limit,
                mixed_vmem_limit_bytes=mixed_limit,
                window_size=window,
                attention_mode=attention_mode,
            )
            if (dec in seen_decode and mix in seen_mixed) or (
                window > 1 and len(batches) > 0 and dec in seen_decode
            ):
                continue
            batched_only = (mix in seen_mixed) or (window > 1 and len(batches) > 0)
            prefill_only = (dec in seen_decode) and not batched_only
            seen_decode.add(dec)
            seen_mixed.add(mix)
            if batched_only:
                num_decode = min(num_seqs, batch_size // window)
                lengths = [window] * num_decode + [0] * (num_seqs - num_decode)
                distribution = [num_decode, num_decode, num_decode]
            elif prefill_only:
                lengths = [batch_size] + [0] * (num_seqs - 1)
                distribution = [0, 1, 1]
            else:
                lengths = [window, batch_size - window] + [0] * (num_seqs - 2)
                distribution = [1, 2, 2]
            batches.append(
                dict(
                    max_reqs=num_seqs,
                    lengths=lengths,
                    q_loc=[0, *np.cumsum(lengths)],
                    distribution=distribution,
                    batched_only=batched_only,
                    prefill_only=prefill_only,
                )
            )
    assert batches, f"No reachable tile pairs for n_v={n_v}, window={window}"
    return batches


def _active_state_slots(
    state_indices,
    distribution,
    lengths,
    num_valid_seqs: int,
    num_spec_tokens: int,
):
    """Return active conv and recurrent state slot indices as an int32 JAX array."""
    active_slots = []
    if num_spec_tokens > 0:
        for i in range(int(distribution[0])):
            base = int(state_indices[i])
            active_slots.extend(base + t for t in range(int(lengths[i])))
        for i in range(int(distribution[0]), num_valid_seqs):
            active_slots.append(int(state_indices[i]))
    else:
        active_slots = [int(state_indices[i]) for i in range(num_valid_seqs)]
    return jnp.asarray(active_slots, dtype=jnp.int32)


@unittest.skipIf(not _has_jax_tpu(), _SKIP_REASON)
class TestGDNAttentionV3(CustomTestCase):
    """Compare the Pallas fused Conv1D+GDN kernel against an eager reference."""

    KQ_HEAD_DIM = 128
    V_HEAD_DIM = 128
    N_KQ = 2
    N_V = 8
    KERNEL_SIZE = 4

    # (name, max_reqs, lengths, q_loc, distribution)
    CASES = [
        ("prefill", 1, [8192], [0, 8192], [0, 0, 3]),
        ("mixed", 3, [256, 128, 128], [0, 256, 384, 512], [0, 3, 3]),
        ("decode_only", 64, [1] * 64, list(range(65)), [64, 64, 64]),
        (
            "mixed_prefill_decode",
            11,
            [1] * 8 + [128, 128, 256],
            [0, 1, 2, 3, 4, 5, 6, 7, 8, 136, 264, 520],
            [8, 11, 11],
        ),
        (
            "padded_mixed_prefill",
            16,
            [128, 64, 32, 16, 8],
            [0, 128, 192, 224, 240, 248] + [1] * 11,
            [0, 5, 5],
        ),
        (
            "padded_decode_only",
            512,
            [1] * 64,
            list(range(65)) + [1] * 448,
            [64, 64, 64],
        ),
        # Regression: batches whose token count is NOT a multiple of the
        # invert-triangular block (16) previously crashed chunked_gdn
        # ("array split does not result in an equal division"). The wrapper now
        # pads the token axis so the chunk stays a valid block multiple.
        ("prefill_nonmult16_40", 1, [40], [0, 40], [0, 1, 1]),
        ("prefill_below_block_10", 1, [10], [0, 10], [0, 1, 1]),
        ("mixed_nonmult16_total40", 3, [1, 1, 38], [0, 1, 2, 40], [2, 3, 3]),
    ]

    def _kernel(self):
        from sglang_tpu.attention.pallas.gdn import fused_conv1d_gdn

        return jax.jit(
            fused_conv1d_gdn,
            static_argnames=["n_kq", "n_v", "d_k", "d_v", "kernel_size"],
        )

    def test_kernel_matches_reference(self):
        d_k, d_v = self.KQ_HEAD_DIM, self.V_HEAD_DIM
        n_kq, n_v, K = self.N_KQ, self.N_V, self.KERNEL_SIZE
        kernel = self._kernel()

        for name, max_reqs, lengths, q_loc, distribution in self.CASES:
            with self.subTest(case=name):
                num_tokens = sum(lengths)
                q_loc = jnp.array(q_loc)
                distribution = jnp.array(distribution, dtype=jnp.int32)
                # slot 0 is the reserved null block; real slots start at 1.
                state_indices = jnp.arange(1, max_reqs + 1)
                num_blocks = max_reqs + 1

                rngs = iter(jax.random.split(jax.random.key(0), 12))
                query = jax.random.normal(next(rngs), (num_tokens, n_kq * d_k))
                key = jax.random.normal(next(rngs), (num_tokens, n_kq * d_k))
                value = jax.random.normal(next(rngs), (num_tokens, n_v * d_v))
                b = jax.random.normal(next(rngs), (num_tokens, n_v))
                a = jax.random.normal(next(rngs), (num_tokens, n_v))

                conv_dim = n_kq * d_k * 2 + n_v * d_v
                conv_state = jnp.zeros((num_blocks, K - 1, conv_dim))
                recurrent_state = jnp.zeros((num_blocks, n_v, d_k, d_v))
                conv_weight = jax.random.normal(next(rngs), (conv_dim, 1, K))
                conv_bias = jax.random.normal(next(rngs), (conv_dim,))
                a_log = jax.random.normal(next(rngs), (n_v,))
                dt_bias = jax.random.normal(jax.random.key(0), (n_v,))

                mixed_qkv = jnp.concatenate([query, key, value], axis=-1)
                # Fresh slots: seq_lens == query_lens (context_len == 0).
                seq_lens = jnp.asarray(
                    q_loc[1 : max_reqs + 1] - q_loc[:max_reqs], dtype=jnp.int32
                )

                kwargs = dict(
                    qkv=mixed_qkv,
                    b=b,
                    a=a,
                    conv_state=conv_state,
                    recurrent_state=recurrent_state,
                    conv_weight=conv_weight,
                    conv_bias=conv_bias,
                    a_log=a_log,
                    dt_bias=dt_bias,
                    query_start_loc=q_loc,
                    state_indices=state_indices,
                    distribution=distribution,
                    seq_lens=seq_lens,
                    n_kq=n_kq,
                    n_v=n_v,
                    d_k=d_k,
                    d_v=d_v,
                    kernel_size=K,
                )

                ref_states, ref_out = _gdn_attention_ref(**kwargs)
                (conv_k, rec_k), out_k = kernel(**kwargs)

                np.testing.assert_allclose(out_k, ref_out, rtol=2e-2, atol=2e-2)
                np.testing.assert_allclose(conv_k, ref_states[0], rtol=2e-2, atol=2e-2)
                np.testing.assert_allclose(rec_k, ref_states[1], rtol=2e-2, atol=2e-2)

    def test_has_initial_state_zeros_stale_slot(self):
        """A fresh prefill on a stale (non-zero) slot must match a fresh-zero slot."""
        d_k, d_v = self.KQ_HEAD_DIM, self.V_HEAD_DIM
        n_kq, n_v, K = self.N_KQ, self.N_V, self.KERNEL_SIZE
        kernel = self._kernel()

        max_reqs = 2
        lengths = [64, 64]
        q_loc = jnp.array([0, 64, 128])
        distribution = jnp.array([0, 2, 2], dtype=jnp.int32)
        num_tokens = sum(lengths)
        state_indices = jnp.arange(1, max_reqs + 1)
        num_blocks = max_reqs + 1

        rngs = iter(jax.random.split(jax.random.key(7), 12))
        query = jax.random.normal(next(rngs), (num_tokens, n_kq * d_k))
        key = jax.random.normal(next(rngs), (num_tokens, n_kq * d_k))
        value = jax.random.normal(next(rngs), (num_tokens, n_v * d_v))
        b = jax.random.normal(next(rngs), (num_tokens, n_v))
        a = jax.random.normal(next(rngs), (num_tokens, n_v))

        conv_dim = n_kq * d_k * 2 + n_v * d_v
        conv_zero = jnp.zeros((num_blocks, K - 1, conv_dim))
        rec_zero = jnp.zeros((num_blocks, n_v, d_k, d_v))
        stale_conv = jax.random.normal(next(rngs), (num_blocks, K - 1, conv_dim))
        stale_rec = jax.random.normal(next(rngs), (num_blocks, n_v, d_k, d_v))
        # Slot 0 (null block) stays zero.
        conv_stale = conv_zero.at[1:].set(stale_conv[1:])
        rec_stale = rec_zero.at[1:].set(stale_rec[1:])

        conv_weight = jax.random.normal(next(rngs), (conv_dim, 1, K))
        conv_bias = jax.random.normal(next(rngs), (conv_dim,))
        a_log = jax.random.normal(next(rngs), (n_v,))
        dt_bias = jax.random.normal(next(rngs), (n_v,))
        mixed_qkv = jnp.concatenate([query, key, value], axis=-1)
        seq_lens = jnp.asarray(lengths, dtype=jnp.int32)  # context_len == 0

        common = dict(
            qkv=mixed_qkv,
            b=b,
            a=a,
            conv_weight=conv_weight,
            conv_bias=conv_bias,
            a_log=a_log,
            dt_bias=dt_bias,
            query_start_loc=q_loc,
            state_indices=state_indices,
            distribution=distribution,
            seq_lens=seq_lens,
            n_kq=n_kq,
            n_v=n_v,
            d_k=d_k,
            d_v=d_v,
            kernel_size=K,
        )

        (conv_f, rec_f), out_f = kernel(
            conv_state=conv_zero, recurrent_state=rec_zero, **common
        )
        (conv_s, rec_s), out_s = kernel(
            conv_state=conv_stale, recurrent_state=rec_stale, **common
        )

        np.testing.assert_allclose(out_f, out_s, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(
            conv_f[1 : max_reqs + 1], conv_s[1 : max_reqs + 1], rtol=1e-5, atol=1e-5
        )
        np.testing.assert_allclose(
            rec_f[1 : max_reqs + 1], rec_s[1 : max_reqs + 1], rtol=1e-5, atol=1e-5
        )

    def test_has_initial_state_preserves_continuation(self):
        """Chunked prefill continued from a slot must match the single-shot prefill."""
        d_k, d_v = self.KQ_HEAD_DIM, self.V_HEAD_DIM
        n_kq, n_v, K = self.N_KQ, self.N_V, self.KERNEL_SIZE
        kernel = self._kernel()

        half, full = 32, 64
        state_indices = jnp.array([1])
        num_blocks = 2

        rngs = iter(jax.random.split(jax.random.key(11), 12))
        query = jax.random.normal(next(rngs), (full, n_kq * d_k))
        key = jax.random.normal(next(rngs), (full, n_kq * d_k))
        value = jax.random.normal(next(rngs), (full, n_v * d_v))
        b = jax.random.normal(next(rngs), (full, n_v))
        a = jax.random.normal(next(rngs), (full, n_v))

        conv_dim = n_kq * d_k * 2 + n_v * d_v
        conv_weight = jax.random.normal(next(rngs), (conv_dim, 1, K))
        conv_bias = jax.random.normal(next(rngs), (conv_dim,))
        a_log = jax.random.normal(next(rngs), (n_v,))
        dt_bias = jax.random.normal(next(rngs), (n_v,))

        mixed = jnp.concatenate([query, key, value], axis=-1)
        conv_zero = jnp.zeros((num_blocks, K - 1, conv_dim))
        rec_zero = jnp.zeros((num_blocks, n_v, d_k, d_v))

        static = dict(
            conv_weight=conv_weight,
            conv_bias=conv_bias,
            a_log=a_log,
            dt_bias=dt_bias,
            state_indices=state_indices,
            n_kq=n_kq,
            n_v=n_v,
            d_k=d_k,
            d_v=d_v,
            kernel_size=K,
        )

        (_, _), out_ref = kernel(
            qkv=mixed,
            b=b,
            a=a,
            conv_state=conv_zero,
            recurrent_state=rec_zero,
            query_start_loc=jnp.array([0, full]),
            distribution=jnp.array([0, 1, 1], dtype=jnp.int32),
            seq_lens=jnp.array([full], dtype=jnp.int32),
            **static,
        )

        (conv_a, rec_a), out_a = kernel(
            qkv=mixed[:half],
            b=b[:half],
            a=a[:half],
            conv_state=conv_zero,
            recurrent_state=rec_zero,
            query_start_loc=jnp.array([0, half]),
            distribution=jnp.array([0, 1, 1], dtype=jnp.int32),
            seq_lens=jnp.array([half], dtype=jnp.int32),
            **static,
        )

        # context_len = full - half > 0 => has_initial_state = True.
        (_, _), out_b = kernel(
            qkv=mixed[half:],
            b=b[half:],
            a=a[half:],
            conv_state=conv_a,
            recurrent_state=rec_a,
            query_start_loc=jnp.array([0, half]),
            distribution=jnp.array([0, 1, 1], dtype=jnp.int32),
            seq_lens=jnp.array([full], dtype=jnp.int32),
            **static,
        )

        np.testing.assert_allclose(out_a, out_ref[:half], rtol=2e-2, atol=2e-2)
        np.testing.assert_allclose(out_b, out_ref[half:], rtol=2e-2, atol=2e-2)

    def test_spec_mode_checkpoints(self):
        for lengths, offsets, prefills in [
            ([5, 3, 1], [2, 0, 4], []),
            ([5, 1, 3, 2, 4], [0, 1, 2, 3, 4], []),
            ([5, 2], [3, 1], [64]),
        ]:
            with self.subTest(lengths=lengths, offsets=offsets, prefills=prefills):
                self._check_spec_mode_checkpoints(lengths, offsets, prefills)

    def _check_spec_mode_checkpoints(self, spec_lengths, read_offsets, prefill_lengths):
        """SPEC mode: initial state comes from `base + read_offset` and one
        state checkpoint per window position lands at `base + t`, matching a
        token-by-token eager reference. Prefill sequences in the same batch
        keep the original PER_SEQ behavior (read/write the base slot)."""
        from sglang_tpu.attention.pallas.gdn import wrapper

        kq_head_dim = 128
        v_head_dim = 128
        n_kq = 2
        n_v = 8
        kernel_size = 4
        num_spec_tokens = 4
        window = num_spec_tokens + 1

        lengths = list(spec_lengths) + list(prefill_lengths)
        num_seqs = len(lengths)
        num_spec_seqs = len(spec_lengths)
        num_tokens = sum(lengths)
        q_loc = jnp.array(np.concatenate([[0], np.cumsum(lengths)]), dtype=jnp.int32)
        distribution = jnp.array(
            [num_spec_seqs, num_spec_seqs, num_seqs], dtype=jnp.int32
        )

        # Slot groups of `window` consecutive slots per sequence; slot 0 is
        # the null block.
        state_indices = jnp.array(
            [1 + i * window for i in range(num_seqs)], dtype=jnp.int32
        )
        num_blocks = 1 + num_seqs * window
        read_offsets_arr = jnp.array(
            list(read_offsets) + [0] * len(prefill_lengths), dtype=jnp.int32
        )

        rngs = iter(jax.random.split(jax.random.key(3), 12))
        conv_dim = (n_kq * kq_head_dim) * 2 + n_v * v_head_dim

        mixed_qkv = jax.random.normal(next(rngs), (num_tokens, conv_dim))
        b = jax.random.normal(next(rngs), (num_tokens, n_v))
        a = jax.random.normal(next(rngs), (num_tokens, n_v))

        # Every slot holds a distinct random state so a read from the wrong
        # slot (or a write to the wrong slot) is caught.
        conv_state = jax.random.normal(
            next(rngs), (num_blocks, kernel_size - 1, conv_dim)
        )
        recurrent_state = jax.random.normal(
            next(rngs), (num_blocks, n_v, kq_head_dim, v_head_dim)
        )

        conv_weight = jax.random.normal(next(rngs), (conv_dim, 1, kernel_size))
        conv_bias = jax.random.normal(next(rngs), (conv_dim,))
        A_log = jax.random.normal(next(rngs), (n_v,))
        dt_bias = jax.random.normal(next(rngs), (n_v,))

        # All sequences continue an existing context (has_initial=True) for
        # the spec windows; prefills start fresh (context_len = 0).
        seq_lens = jnp.array(
            [16 + sl for sl in spec_lengths] + list(prefill_lengths), dtype=jnp.int32
        )

        run_jitted = jax.jit(
            wrapper.fused_conv1d_gdn,
            static_argnames=[
                "n_kq",
                "n_v",
                "d_k",
                "d_v",
                "kernel_size",
                "num_spec_tokens",
            ],
        )

        (new_conv, new_rec), output = run_jitted(
            mixed_qkv,
            b,
            a,
            conv_state,
            recurrent_state,
            conv_weight,
            conv_bias,
            A_log,
            dt_bias,
            q_loc,
            state_indices,
            distribution,
            seq_lens,
            read_offsets_arr,
            n_kq=n_kq,
            n_v=n_v,
            d_k=kq_head_dim,
            d_v=v_head_dim,
            kernel_size=kernel_size,
            num_spec_tokens=num_spec_tokens,
        )

        # Reference: spec windows token-by-token with checkpoints.
        (ref_conv, ref_rec), ref_output = gdn_attention_spec_ref(
            qkv=mixed_qkv,
            b=b,
            a=a,
            conv_state=conv_state,
            recurrent_state=recurrent_state,
            conv_weight=conv_weight,
            conv_bias=conv_bias,
            a_log=A_log,
            dt_bias=dt_bias,
            query_start_loc=q_loc,
            state_indices=state_indices,
            read_offsets=read_offsets_arr,
            num_spec_seqs=num_spec_seqs,
            seq_lens=seq_lens,
            n_kq=n_kq,
            n_v=n_v,
            d_k=kq_head_dim,
            d_v=v_head_dim,
            kernel_size=kernel_size,
        )
        # Reference for the prefill tail: original eager reference over the
        # same buffers (spec sequences excluded via the distribution).
        if prefill_lengths:
            spec_token_end = int(q_loc[num_spec_seqs])
            (ref_conv, ref_rec), prefill_output = _gdn_attention_ref(
                qkv=mixed_qkv[spec_token_end:],
                b=b[spec_token_end:],
                a=a[spec_token_end:],
                conv_state=ref_conv,
                recurrent_state=ref_rec,
                conv_weight=conv_weight,
                conv_bias=conv_bias,
                a_log=A_log,
                dt_bias=dt_bias,
                query_start_loc=q_loc[num_spec_seqs:] - q_loc[num_spec_seqs],
                state_indices=state_indices[num_spec_seqs:],
                distribution=jnp.array(
                    [0, 0, num_seqs - num_spec_seqs], dtype=jnp.int32
                ),
                seq_lens=seq_lens[num_spec_seqs:],
                n_kq=n_kq,
                n_v=n_v,
                d_k=kq_head_dim,
                d_v=v_head_dim,
                kernel_size=kernel_size,
            )
            ref_output = ref_output.at[spec_token_end:].set(prefill_output)

        np.testing.assert_allclose(output, ref_output, rtol=2e-2, atol=2e-2)

        # Verify every written checkpoint slot; untouched slots must keep
        # their original contents.
        touched = set()
        for i, sl in enumerate(spec_lengths):
            base = int(state_indices[i])
            touched.update(range(base, base + sl))
        for i in range(len(prefill_lengths)):
            touched.add(int(state_indices[num_spec_seqs + i]))
        for slot in range(num_blocks):
            expected_conv = ref_conv[slot] if slot in touched else conv_state[slot]
            expected_rec = ref_rec[slot] if slot in touched else (recurrent_state[slot])
            np.testing.assert_allclose(
                new_conv[slot],
                expected_conv,
                rtol=2e-2,
                atol=2e-2,
                err_msg=f"conv checkpoint mismatch at slot {slot}",
            )
            np.testing.assert_allclose(
                new_rec[slot],
                expected_rec,
                rtol=2e-2,
                atol=2e-2,
                err_msg=f"recurrent checkpoint mismatch at slot {slot}",
            )

    def test_batched_decode_initial_state_parity(self):
        """Multi-tile batched decode keeps every sequence's own state."""
        from sglang_tpu.attention.pallas.gdn import wrapper

        n_kq, n_v, d_k, d_v, kernel_size = 2, 8, 128, 128, 4
        dim = 2 * n_kq * d_k + n_v * d_v
        num_seqs = 256
        decode_tile = 4

        # Slot 0 is the reserved null block; real slots start at 1.
        block_ids = jnp.arange(num_seqs + 1, dtype=jnp.float32)
        init_conv = jnp.broadcast_to(
            block_ids[:, None, None] * jnp.float32(1e-2),
            (num_seqs + 1, kernel_size - 1, dim),
        ).astype(jnp.bfloat16)
        qkv = jnp.zeros((num_seqs, dim), dtype=jnp.bfloat16)
        b = jnp.full((num_seqs, n_v), -20.0, dtype=jnp.bfloat16)
        a = jnp.full((num_seqs, n_v), -20.0, dtype=jnp.bfloat16)
        conv_weight = jnp.zeros((dim, 1, kernel_size), dtype=jnp.bfloat16)
        conv_bias = jnp.zeros((dim,), dtype=jnp.bfloat16)
        a_log = jnp.full((n_v,), -20.0, dtype=jnp.float32)
        dt_bias = jnp.full((n_v,), -20.0, dtype=jnp.float32)
        kwargs = dict(
            qkv=qkv,
            b=b,
            a=a,
            conv_weight=conv_weight,
            conv_bias=conv_bias,
            a_log=a_log,
            dt_bias=dt_bias,
            query_start_loc=jnp.arange(num_seqs + 1, dtype=jnp.int32),
            state_indices=jnp.arange(1, num_seqs + 1, dtype=jnp.int32),
            distribution=jnp.array([num_seqs] * 3, dtype=jnp.int32),
            seq_lens=jnp.full((num_seqs,), 11, dtype=jnp.int32),
            n_kq=n_kq,
            n_v=n_v,
            d_k=d_k,
            d_v=d_v,
            kernel_size=kernel_size,
        )

        for state_dtype in (jnp.float32, jnp.bfloat16):
            init_rec = jnp.broadcast_to(
                block_ids[:, None, None, None] * jnp.float32(1e-2),
                (num_seqs + 1, n_v, d_k, d_v),
            ).astype(state_dtype)
            (conv_ref, rec_ref), out_ref = _gdn_attention_ref(
                conv_state=init_conv, recurrent_state=init_rec, **kwargs
            )
            for rep in range(3):
                with self.subTest(state_dtype=jnp.dtype(state_dtype).name, rep=rep):
                    (conv_out, rec_out), out = wrapper.fused_conv1d_gdn(
                        conv_state=init_conv.copy(),
                        recurrent_state=init_rec.copy(),
                        decode_tile_size=decode_tile,
                        **kwargs,
                    )
                    rec_np = np.asarray(rec_out, dtype=np.float32)
                    ref_np = np.asarray(rec_ref, dtype=np.float32)
                    bad = np.where(
                        np.max(np.abs(rec_np - ref_np), axis=(1, 2, 3)) > 1e-5
                    )[0]
                    self.assertEqual(
                        bad.size, 0, f"corrupted recurrent slots: {bad.tolist()}"
                    )
                    np.testing.assert_allclose(conv_out, conv_ref, rtol=1e-5, atol=1e-5)
                    np.testing.assert_allclose(out, out_ref, rtol=1e-5, atol=1e-5)

    def test_spec_window_checkpoints_multi_tile(self):
        """W=8 verify over several multi-sequence tiles writes each sequence's
        own checkpoints, including checkpoint 0."""
        from sglang_tpu.attention.pallas.gdn import wrapper

        n_kq, n_v, d_k, d_v, kernel_size = 2, 4, 128, 128, 4
        dim = 2 * n_kq * d_k + n_v * d_v
        window = 8
        num_seqs = 16
        batch_size = num_seqs * window
        num_blocks = num_seqs * window + 8

        rngs = iter(jax.random.split(jax.random.key(314), 10))
        qkv = jax.random.normal(next(rngs), (batch_size, dim), dtype=jnp.bfloat16)
        b = jax.random.normal(next(rngs), (batch_size, n_v), dtype=jnp.bfloat16)
        a = jax.random.normal(next(rngs), (batch_size, n_v), dtype=jnp.bfloat16)
        conv_w = jax.random.normal(
            next(rngs), (dim, 1, kernel_size), dtype=jnp.bfloat16
        )
        conv_b = jax.random.normal(next(rngs), (dim,), dtype=jnp.bfloat16)
        a_log = jax.random.normal(next(rngs), (n_v,), dtype=jnp.float32)
        dt_bias = jax.random.normal(next(rngs), (n_v,), dtype=jnp.float32)
        # Keep the live-slot RNG draws identical while leaving slot 0 reserved.
        init_conv = jnp.pad(
            jax.random.normal(
                next(rngs), (num_blocks, kernel_size - 1, dim), dtype=jnp.bfloat16
            ),
            ((1, 0), (0, 0), (0, 0)),
        )
        init_rec = jnp.pad(
            jax.random.normal(
                next(rngs), (num_blocks, n_v, d_k, d_v), dtype=jnp.float32
            ),
            ((1, 0), (0, 0), (0, 0), (0, 0)),
        )

        q_loc = jnp.arange(0, batch_size + 1, window, dtype=jnp.int32)
        state_indices = 1 + jnp.arange(num_seqs, dtype=jnp.int32) * window
        read_offsets = jnp.array([s % window for s in range(num_seqs)], jnp.int32)
        seq_lens = jnp.full((num_seqs,), window + 10, dtype=jnp.int32)

        (conv_ref, rec_ref), out_ref = gdn_attention_spec_ref(
            qkv=qkv,
            b=b,
            a=a,
            conv_state=init_conv,
            recurrent_state=init_rec,
            conv_weight=conv_w,
            conv_bias=conv_b,
            a_log=a_log,
            dt_bias=dt_bias,
            query_start_loc=q_loc,
            state_indices=state_indices,
            read_offsets=read_offsets,
            num_spec_seqs=num_seqs,
            seq_lens=seq_lens,
            n_kq=n_kq,
            n_v=n_v,
            d_k=d_k,
            d_v=d_v,
            kernel_size=kernel_size,
        )

        for rep in range(3):
            (conv_out, rec_out), out = wrapper.fused_conv1d_gdn(
                qkv=qkv,
                b=b,
                a=a,
                conv_state=init_conv.copy(),
                recurrent_state=init_rec.copy(),
                conv_weight=conv_w,
                conv_bias=conv_b,
                a_log=a_log,
                dt_bias=dt_bias,
                query_start_loc=q_loc,
                state_indices=state_indices,
                distribution=jnp.array([num_seqs] * 3, dtype=jnp.int32),
                seq_lens=seq_lens,
                read_offsets=read_offsets,
                n_kq=n_kq,
                n_v=n_v,
                d_k=d_k,
                d_v=d_v,
                kernel_size=kernel_size,
                num_spec_tokens=window - 1,
                decode_tile_size=4,
            )
            np.testing.assert_allclose(out, out_ref, rtol=1e-2, atol=1e-2)
            for s in range(num_seqs):
                base = int(state_indices[s])
                for name, got, want in (
                    ("conv", conv_out, conv_ref),
                    ("recurrent", rec_out, rec_ref),
                ):
                    np.testing.assert_allclose(
                        got[base : base + window],
                        want[base : base + window],
                        rtol=1e-2,
                        atol=1e-2,
                        err_msg=f"rep={rep} seq={s} {name} checkpoints",
                    )

    def test_null_slot_and_tail_bounds_spec_window(self):
        """Null slot 0, negative/OOB state indices, and tail slots never
        spill into adjacent live slots or corrupt reads via read_offsets."""
        from sglang_tpu.attention.pallas.gdn import wrapper

        n_kq, n_v, d_k, d_v, kernel_size = 1, 2, 128, 128, 4
        dim = 2 * n_kq * d_k + n_v * d_v
        window = 3
        num_blocks = 8

        rngs = iter(jax.random.split(jax.random.key(2657), 8))
        qkv = jax.random.normal(next(rngs), (6, dim), dtype=jnp.bfloat16)
        b = jax.random.normal(next(rngs), (6, n_v), dtype=jnp.bfloat16)
        a = jax.random.normal(next(rngs), (6, n_v), dtype=jnp.bfloat16)
        conv_w = jax.random.normal(
            next(rngs), (dim, 1, kernel_size), dtype=jnp.bfloat16
        )
        conv_b = jax.random.normal(next(rngs), (dim,), dtype=jnp.bfloat16)
        a_log = jax.random.normal(next(rngs), (n_v,), dtype=jnp.float32)
        dt_bias = jax.random.normal(next(rngs), (n_v,), dtype=jnp.float32)
        conv_markers = (
            jnp.arange(num_blocks, dtype=jnp.float32)[:, None, None] * 100.0
        ).astype(jnp.bfloat16)
        init_conv = jnp.broadcast_to(conv_markers, (num_blocks, kernel_size - 1, dim))
        rec_markers = (
            jnp.arange(num_blocks, dtype=jnp.float32)[:, None, None, None] * 100.0
        )
        init_rec = jnp.broadcast_to(rec_markers, (num_blocks, n_v, d_k, d_v))
        q_loc = jnp.array([0, 3, 6], dtype=jnp.int32)
        common = dict(
            qkv=qkv,
            b=b,
            a=a,
            conv_weight=conv_w,
            conv_bias=conv_b,
            a_log=a_log,
            dt_bias=dt_bias,
            query_start_loc=q_loc,
            distribution=jnp.array([2, 2, 2], dtype=jnp.int32),
            n_kq=n_kq,
            n_v=n_v,
            d_k=d_k,
            d_v=d_v,
            kernel_size=kernel_size,
            num_spec_tokens=window - 1,
            decode_tile_size=2,
        )

        # 1) Null slot 0 + active slot 4: slots 0..3 and 7 must stay bit-exact,
        # and read_offset=2 on slot 0 must not read live slot 2.
        (conv_out, rec_out), out_a = wrapper.fused_conv1d_gdn(
            conv_state=init_conv.copy(),
            recurrent_state=init_rec.copy(),
            state_indices=jnp.array([0, 4], dtype=jnp.int32),
            seq_lens=jnp.array([5, 5], dtype=jnp.int32),
            read_offsets=jnp.array([2, 0], dtype=jnp.int32),
            **common,
        )
        alt_conv = init_conv.at[2].set(999.0)
        alt_rec = init_rec.at[2].set(999.0)
        (_, _), out_b = wrapper.fused_conv1d_gdn(
            conv_state=alt_conv,
            recurrent_state=alt_rec,
            state_indices=jnp.array([0, 4], dtype=jnp.int32),
            seq_lens=jnp.array([5, 5], dtype=jnp.int32),
            read_offsets=jnp.array([2, 0], dtype=jnp.int32),
            **common,
        )
        np.testing.assert_array_equal(np.asarray(out_a[:3]), np.asarray(out_b[:3]))
        for untouched in (0, 1, 2, 3, 7):
            np.testing.assert_array_equal(
                np.asarray(conv_out[untouched]), np.asarray(init_conv[untouched])
            )
            np.testing.assert_array_equal(
                np.asarray(rec_out[untouched]), np.asarray(init_rec[untouched])
            )

        # 2) Tail slot at num_blocks - 1 with window=3 only updates last slot;
        # negative/OOB state indices leave the entire pool untouched.
        (conv_tail, rec_tail), _ = wrapper.fused_conv1d_gdn(
            conv_state=init_conv.copy(),
            recurrent_state=init_rec.copy(),
            state_indices=jnp.array([-1, num_blocks - 1], dtype=jnp.int32),
            seq_lens=jnp.array([3, 3], dtype=jnp.int32),
            read_offsets=jnp.array([0, 0], dtype=jnp.int32),
            **common,
        )
        np.testing.assert_array_equal(
            np.asarray(conv_tail[:-1]), np.asarray(init_conv[:-1])
        )
        np.testing.assert_array_equal(
            np.asarray(rec_tail[:-1]), np.asarray(init_rec[:-1])
        )

    def test_external_state_source_null_and_ckpt_bounds(self):
        """ExternalStateIn/OutBufferedRef skip null slot 0 and OOB checkpoints."""
        from sglang_tpu.attention.pallas.gdn import config, wrapper

        n_kq, n_v, d_k, d_v, kernel_size = 1, 2, 128, 128, 4
        dim = 2 * n_kq * d_k + n_v * d_v
        window = 3
        num_ckpts = 6
        plan = config.StateSourcePlan(
            stride=17,
            conv=config.StateRegion(
                kb0=0,
                nblocks=1,
                row0=0,
                nrows=16,
                view_dtype=jnp.float32,
                lane_split=1,
                rows_used=12,
            ),
            recurrent=config.StateRegion(
                kb0=1,
                nblocks=16,
                row0=0,
                nrows=16,
                view_dtype=jnp.float32,
                lane_split=1,
                rows_used=256,
            ),
            whole_block_dma=True,
        )
        rngs = iter(jax.random.split(jax.random.key(2658), 8))
        qkv = jax.random.normal(next(rngs), (6, dim), dtype=jnp.bfloat16)
        b = jax.random.normal(next(rngs), (6, n_v), dtype=jnp.bfloat16)
        a = jax.random.normal(next(rngs), (6, n_v), dtype=jnp.bfloat16)
        conv_w = jax.random.normal(
            next(rngs), (dim, 1, kernel_size), dtype=jnp.bfloat16
        )
        conv_b = jax.random.normal(next(rngs), (dim,), dtype=jnp.bfloat16)
        a_log = jax.random.normal(next(rngs), (n_v,), dtype=jnp.float32)
        dt_bias = jax.random.normal(next(rngs), (n_v,), dtype=jnp.float32)

        markers = jnp.arange(num_ckpts, dtype=jnp.float32)[:, None, None, None] * 10.0
        init_src = jnp.broadcast_to(markers, (num_ckpts, plan.stride, 16, 128)).reshape(
            num_ckpts * plan.stride, 16, 128
        )
        src_out, _ = wrapper.fused_conv1d_gdn(
            qkv=qkv,
            b=b,
            a=a,
            conv_state=None,
            recurrent_state=None,
            conv_weight=conv_w,
            conv_bias=conv_b,
            a_log=a_log,
            dt_bias=dt_bias,
            query_start_loc=jnp.array([0, 3, 6], dtype=jnp.int32),
            state_indices=jnp.array([0, 1], dtype=jnp.int32),
            distribution=jnp.array([2, 2, 2], dtype=jnp.int32),
            seq_lens=jnp.array([5, 5], dtype=jnp.int32),
            read_offsets=jnp.array([1, 0], dtype=jnp.int32),
            ckpt_indices=jnp.array([[0, 4, 99], [1, 2, 3]], dtype=jnp.int32),
            n_kq=n_kq,
            n_v=n_v,
            d_k=d_k,
            d_v=d_v,
            kernel_size=kernel_size,
            state_source=init_src.copy(),
            state_plan=plan,
            num_spec_tokens=window - 1,
            decode_tile_size=2,
        )
        src_np = np.asarray(src_out).reshape(num_ckpts, plan.stride, 16, 128)
        init_np = np.asarray(init_src).reshape(num_ckpts, plan.stride, 16, 128)
        for untouched in (0, 4, 5):
            np.testing.assert_array_equal(src_np[untouched], init_np[untouched])
        for written in (1, 2, 3):
            self.assertGreater(
                float(np.max(np.abs(src_np[written] - init_np[written]))), 0.0
            )

    def test_dynamic_tiling_with_mixed_and_decode_parity(self):
        """Dynamic tile sizing matches explicit static tile overrides on TPU."""
        from sglang_tpu.attention.pallas.gdn import wrapper

        d_k, d_v = self.KQ_HEAD_DIM, self.V_HEAD_DIM
        kernel_size = self.KERNEL_SIZE

        for n_kq, n_v, decode_Lens, prefill_lens in (
            (2, 8, [1] * 16, [128, 64]),
            (8, 32, [1] * 8, [128]),
            (16, 64, [1] * 4, [64]),
        ):
            with self.subTest(n_kq=n_kq, n_v=n_v):
                lengths = decode_Lens + prefill_lens
                num_decode = len(decode_Lens)
                num_seqs = len(lengths)
                num_tokens = sum(lengths)
                q_loc = jnp.array(
                    np.concatenate([[0], np.cumsum(lengths)]), dtype=jnp.int32
                )
                distribution = jnp.array(
                    [num_decode, num_seqs, num_seqs], dtype=jnp.int32
                )
                state_indices = jnp.arange(1, num_seqs + 1, dtype=jnp.int32)
                num_blocks = num_seqs + 1
                dim = 2 * n_kq * d_k + n_v * d_v

                rngs = iter(jax.random.split(jax.random.key(42 + n_v), 10))
                qkv = jax.random.normal(
                    next(rngs), (num_tokens, dim), dtype=jnp.bfloat16
                )
                b = jax.random.normal(next(rngs), (num_tokens, n_v), dtype=jnp.bfloat16)
                a = jax.random.normal(next(rngs), (num_tokens, n_v), dtype=jnp.bfloat16)
                conv_state = jax.random.normal(
                    next(rngs),
                    (num_blocks, kernel_size - 1, dim),
                    dtype=jnp.bfloat16,
                )
                rec_state = jax.random.normal(
                    next(rngs),
                    (num_blocks, n_v, d_k, d_v),
                    dtype=jnp.float32,
                )
                conv_weight = jax.random.normal(
                    next(rngs), (dim, 1, kernel_size), dtype=jnp.bfloat16
                )
                conv_bias = jax.random.normal(next(rngs), (dim,), dtype=jnp.bfloat16)
                a_log = jax.random.normal(next(rngs), (n_v,), dtype=jnp.float32)
                dt_bias = jax.random.normal(next(rngs), (n_v,), dtype=jnp.float32)
                seq_lens = jnp.array(
                    [16 + length for length in decode_Lens] + prefill_lens,
                    dtype=jnp.int32,
                )

                common = dict(
                    qkv=qkv,
                    b=b,
                    a=a,
                    conv_weight=conv_weight,
                    conv_bias=conv_bias,
                    a_log=a_log,
                    dt_bias=dt_bias,
                    query_start_loc=q_loc,
                    state_indices=state_indices,
                    distribution=distribution,
                    seq_lens=seq_lens,
                    n_kq=n_kq,
                    n_v=n_v,
                    d_k=d_k,
                    d_v=d_v,
                    kernel_size=kernel_size,
                )
                (conv_dyn, rec_dyn), out_dyn = wrapper.fused_conv1d_gdn(
                    conv_state=conv_state.copy(),
                    recurrent_state=rec_state.copy(),
                    **common,
                )
                (conv_stat, rec_stat), out_stat = wrapper.fused_conv1d_gdn(
                    conv_state=conv_state.copy(),
                    recurrent_state=rec_state.copy(),
                    decode_tile_size=min(4, 64 // n_v),
                    mixed_tile_size=64,
                    **common,
                )
                np.testing.assert_allclose(out_dyn, out_stat, rtol=1e-2, atol=1e-2)
                np.testing.assert_allclose(conv_dyn, conv_stat, rtol=1e-2, atol=1e-2)
                np.testing.assert_allclose(rec_dyn, rec_stat, rtol=1e-2, atol=1e-2)

    def test_gdn_v3_dynamic_tiling_spec_verify_matches_static(self):
        """SPEC verify with dynamic decode tile (>1) matches static tile=1."""
        from sglang_tpu.attention.pallas.gdn import wrapper

        n_kq, n_v = 2, 8
        d_k = d_v = 128
        kernel_size = 4
        num_spec_tokens = 3
        window = num_spec_tokens + 1
        spec_lengths = [4, 3, 2, 4, 1, 3, 4, 2]
        prefill_lengths = [64]
        lengths = spec_lengths + prefill_lengths
        num_spec_seqs = len(spec_lengths)
        num_seqs = len(lengths)
        num_tokens = sum(lengths)

        q_loc = jnp.array(np.concatenate([[0], np.cumsum(lengths)]), dtype=jnp.int32)
        distribution = jnp.array(
            [num_spec_seqs, num_spec_seqs, num_seqs], dtype=jnp.int32
        )
        state_indices = jnp.array(
            [1 + i * window for i in range(num_seqs)], dtype=jnp.int32
        )
        num_blocks = 1 + num_seqs * window
        read_offsets = jnp.array(
            [1, 0, 2, 3, 0, 1, 2, 0] + [0] * len(prefill_lengths),
            dtype=jnp.int32,
        )
        seq_lens = jnp.array(
            [20 + sl for sl in spec_lengths] + prefill_lengths, dtype=jnp.int32
        )

        dim = 2 * n_kq * d_k + n_v * d_v
        rngs = iter(jax.random.split(jax.random.key(99), 10))
        qkv = jax.random.normal(next(rngs), (num_tokens, dim), dtype=jnp.bfloat16)
        b = jax.random.normal(next(rngs), (num_tokens, n_v), dtype=jnp.bfloat16)
        a = jax.random.normal(next(rngs), (num_tokens, n_v), dtype=jnp.bfloat16)
        conv_state = jax.random.normal(
            next(rngs),
            (num_blocks, kernel_size - 1, dim),
            dtype=jnp.bfloat16,
        )
        rec_state = jax.random.normal(
            next(rngs), (num_blocks, n_v, d_k, d_v), dtype=jnp.float32
        )
        conv_weight = jax.random.normal(
            next(rngs), (dim, 1, kernel_size), dtype=jnp.bfloat16
        )
        conv_bias = jax.random.normal(next(rngs), (dim,), dtype=jnp.bfloat16)
        a_log = jax.random.normal(next(rngs), (n_v,), dtype=jnp.float32)
        dt_bias = jax.random.normal(next(rngs), (n_v,), dtype=jnp.float32)

        common = dict(
            qkv=qkv,
            b=b,
            a=a,
            conv_weight=conv_weight,
            conv_bias=conv_bias,
            a_log=a_log,
            dt_bias=dt_bias,
            query_start_loc=q_loc,
            state_indices=state_indices,
            distribution=distribution,
            seq_lens=seq_lens,
            read_offsets=read_offsets,
            n_kq=n_kq,
            n_v=n_v,
            d_k=d_k,
            d_v=d_v,
            kernel_size=kernel_size,
            num_spec_tokens=num_spec_tokens,
        )
        (conv_dyn, rec_dyn), out_dyn = wrapper.fused_conv1d_gdn(
            conv_state=conv_state.copy(),
            recurrent_state=rec_state.copy(),
            **common,
        )
        (conv_stat, rec_stat), out_stat = wrapper.fused_conv1d_gdn(
            conv_state=conv_state.copy(),
            recurrent_state=rec_state.copy(),
            decode_tile_size=1,
            mixed_tile_size=64,
            **common,
        )
        np.testing.assert_allclose(out_dyn, out_stat, rtol=1e-2, atol=1e-2)
        np.testing.assert_allclose(conv_dyn, conv_stat, rtol=1e-2, atol=1e-2)
        np.testing.assert_allclose(rec_dyn, rec_stat, rtol=1e-2, atol=1e-2)

    def test_per_seq_boundary_read_after_write(self):
        """Multi-sequence PER_SEQ batch where sequence boundary crosses tiles."""
        from sglang_tpu.attention.pallas.gdn import wrapper

        n_kq, n_v = 2, 8
        d_k = d_v = 128
        kernel_size = 4
        lengths = [100, 150, 80]
        num_seqs = len(lengths)
        num_tokens = sum(lengths)
        q_loc = jnp.array(np.concatenate([[0], np.cumsum(lengths)]), dtype=jnp.int32)
        distribution = jnp.array([0, num_seqs, num_seqs], dtype=jnp.int32)
        state_indices = jnp.arange(1, num_seqs + 1, dtype=jnp.int32)
        num_blocks = num_seqs + 1
        dim = 2 * n_kq * d_k + n_v * d_v

        rngs = iter(jax.random.split(jax.random.key(77), 10))
        qkv = jax.random.normal(next(rngs), (num_tokens, dim), dtype=jnp.bfloat16)
        b = jax.random.normal(next(rngs), (num_tokens, n_v), dtype=jnp.bfloat16)
        a = jax.random.normal(next(rngs), (num_tokens, n_v), dtype=jnp.bfloat16)
        conv_state = jax.random.normal(
            next(rngs),
            (num_blocks, kernel_size - 1, dim),
            dtype=jnp.bfloat16,
        )
        rec_state = jax.random.normal(
            next(rngs), (num_blocks, n_v, d_k, d_v), dtype=jnp.float32
        )
        conv_weight = jax.random.normal(
            next(rngs), (dim, 1, kernel_size), dtype=jnp.bfloat16
        )
        conv_bias = jax.random.normal(next(rngs), (dim,), dtype=jnp.bfloat16)
        a_log = jax.random.normal(next(rngs), (n_v,), dtype=jnp.float32)
        dt_bias = jax.random.normal(next(rngs), (n_v,), dtype=jnp.float32)
        seq_lens = jnp.array([32 + length for length in lengths], dtype=jnp.int32)

        kwargs = dict(
            qkv=qkv,
            b=b,
            a=a,
            conv_state=conv_state,
            recurrent_state=rec_state,
            conv_weight=conv_weight,
            conv_bias=conv_bias,
            a_log=a_log,
            dt_bias=dt_bias,
            query_start_loc=q_loc,
            state_indices=state_indices,
            distribution=distribution,
            seq_lens=seq_lens,
            n_kq=n_kq,
            n_v=n_v,
            d_k=d_k,
            d_v=d_v,
            kernel_size=kernel_size,
        )
        (ref_conv, ref_rec), ref_out = _gdn_attention_ref(**kwargs)
        (got_conv, got_rec), got_out = wrapper.fused_conv1d_gdn(
            **{
                **kwargs,
                "conv_state": conv_state.copy(),
                "recurrent_state": rec_state.copy(),
            }
        )
        np.testing.assert_allclose(got_out, ref_out, rtol=2e-2, atol=2e-2)
        np.testing.assert_allclose(got_conv, ref_conv, rtol=2e-2, atol=2e-2)
        np.testing.assert_allclose(got_rec, ref_rec, rtol=2e-2, atol=2e-2)

    def test_qwen3_5_397b_parallelism_execution(self):
        """End-to-end TPU execution across Qwen3.5-397B TP8/DP4TP2/DP8 head counts."""
        from sglang_tpu.attention.pallas.gdn import wrapper

        d_k = d_v = 128
        kernel_size = 4
        for n_kq, n_v in ((2, 8), (8, 32), (16, 64)):
            with self.subTest(n_kq=n_kq, n_v=n_v):
                lengths = [1, 1, 1, 1, 128, 64]
                num_decode = 4
                num_seqs = len(lengths)
                num_tokens = sum(lengths)
                q_loc = jnp.array(
                    np.concatenate([[0], np.cumsum(lengths)]), dtype=jnp.int32
                )
                distribution = jnp.array(
                    [num_decode, num_seqs, num_seqs], dtype=jnp.int32
                )
                state_indices = jnp.arange(1, num_seqs + 1, dtype=jnp.int32)
                num_blocks = num_seqs + 1
                dim = 2 * n_kq * d_k + n_v * d_v

                rngs = iter(jax.random.split(jax.random.key(100 + n_v), 10))
                qkv = jax.random.normal(
                    next(rngs), (num_tokens, dim), dtype=jnp.bfloat16
                )
                b = jax.random.normal(next(rngs), (num_tokens, n_v), dtype=jnp.bfloat16)
                a = jax.random.normal(next(rngs), (num_tokens, n_v), dtype=jnp.bfloat16)
                conv_state = jnp.zeros(
                    (num_blocks, kernel_size - 1, dim), dtype=jnp.bfloat16
                )
                rec_state = jnp.zeros((num_blocks, n_v, d_k, d_v), dtype=jnp.float32)
                conv_weight = jax.random.normal(
                    next(rngs), (dim, 1, kernel_size), dtype=jnp.bfloat16
                )
                conv_bias = jax.random.normal(next(rngs), (dim,), dtype=jnp.bfloat16)
                a_log = jax.random.normal(next(rngs), (n_v,), dtype=jnp.float32)
                dt_bias = jax.random.normal(next(rngs), (n_v,), dtype=jnp.float32)
                seq_lens = jnp.array(lengths, dtype=jnp.int32)

                kwargs = dict(
                    qkv=qkv,
                    b=b,
                    a=a,
                    conv_state=conv_state,
                    recurrent_state=rec_state,
                    conv_weight=conv_weight,
                    conv_bias=conv_bias,
                    a_log=a_log,
                    dt_bias=dt_bias,
                    query_start_loc=q_loc,
                    state_indices=state_indices,
                    distribution=distribution,
                    seq_lens=seq_lens,
                    n_kq=n_kq,
                    n_v=n_v,
                    d_k=d_k,
                    d_v=d_v,
                    kernel_size=kernel_size,
                )
                (ref_conv, ref_rec), ref_out = _gdn_attention_ref(**kwargs)
                (got_conv, got_rec), got_out = wrapper.fused_conv1d_gdn(
                    **{
                        **kwargs,
                        "conv_state": conv_state.copy(),
                        "recurrent_state": rec_state.copy(),
                    }
                )
                np.testing.assert_allclose(got_out, ref_out, rtol=2e-2, atol=2e-2)
                np.testing.assert_allclose(got_conv, ref_conv, rtol=2e-2, atol=2e-2)
                np.testing.assert_allclose(got_rec, ref_rec, rtol=2e-2, atol=2e-2)

    def test_every_reachable_tile_matches_reference(self):
        """Every reachable (T, C) tile pair across served GDN heads matches reference."""
        from sglang_tpu.attention.pallas.gdn import config, wrapper

        d_k = d_v = 128
        kernel_size = 4
        for n_kq, n_v in sweep(_SERVED_GDN_HEADS, ((8, 32),)):
            for state_dtype in (jnp.bfloat16, jnp.float32):
                for window in (1, 4):
                    for batch in _reachable_tile_batches(
                        n_kq,
                        n_v,
                        state_dtype,
                        window,
                        config.AttentionMode.GDN,
                    ):
                        max_reqs = batch["max_reqs"]
                        lengths = batch["lengths"]
                        q_loc = jnp.array(batch["q_loc"], dtype=jnp.int32)
                        distribution = jnp.array(batch["distribution"], dtype=jnp.int32)
                        num_tokens = int(q_loc[-1])
                        num_spec_tokens = window - 1
                        with self.subTest(
                            n_v=n_v,
                            state_dtype=str(state_dtype),
                            window=window,
                            max_reqs=max_reqs,
                            tokens=num_tokens,
                        ):
                            w_sz = num_spec_tokens + 1
                            state_indices = jnp.array(
                                [1 + i * w_sz for i in range(max_reqs)],
                                dtype=jnp.int32,
                            )
                            num_blocks = 1 + max_reqs * w_sz
                            dim = 2 * n_kq * d_k + n_v * d_v
                            rngs = iter(
                                jax.random.split(
                                    jax.random.key(max_reqs + num_tokens), 10
                                )
                            )
                            qkv = jax.random.normal(
                                next(rngs),
                                (num_tokens, dim),
                                dtype=jnp.bfloat16,
                            )
                            b = jax.random.normal(
                                next(rngs),
                                (num_tokens, n_v),
                                dtype=jnp.bfloat16,
                            )
                            a = jax.random.normal(
                                next(rngs),
                                (num_tokens, n_v),
                                dtype=jnp.bfloat16,
                            )
                            conv_state = jnp.zeros(
                                (num_blocks, kernel_size - 1, dim),
                                dtype=jnp.bfloat16,
                            )
                            rec_state = jnp.zeros(
                                (num_blocks, n_v, d_k, d_v), dtype=state_dtype
                            )
                            conv_weight = jax.random.normal(
                                next(rngs),
                                (dim, 1, kernel_size),
                                dtype=jnp.bfloat16,
                            )
                            conv_bias = jax.random.normal(
                                next(rngs), (dim,), dtype=jnp.bfloat16
                            )
                            a_log = jax.random.normal(
                                next(rngs), (n_v,), dtype=jnp.float32
                            )
                            dt_bias = jax.random.normal(
                                next(rngs), (n_v,), dtype=jnp.float32
                            )
                            seq_lens = jnp.array(lengths, dtype=jnp.int32)
                            kwargs = dict(
                                qkv=qkv,
                                b=b,
                                a=a,
                                conv_state=conv_state,
                                recurrent_state=rec_state,
                                conv_weight=conv_weight,
                                conv_bias=conv_bias,
                                a_log=a_log,
                                dt_bias=dt_bias,
                                query_start_loc=q_loc,
                                state_indices=state_indices,
                                distribution=distribution,
                                seq_lens=seq_lens,
                                n_kq=n_kq,
                                n_v=n_v,
                                d_k=d_k,
                                d_v=d_v,
                                kernel_size=kernel_size,
                            )
                            num_valid_seqs = int(distribution[2])
                            if num_spec_tokens > 0:
                                read_offsets = jnp.zeros(max_reqs, dtype=jnp.int32)
                                num_spec_seqs = int(distribution[0])
                                (ref_conv, ref_rec), ref_out = gdn_attention_spec_ref(
                                    qkv=qkv,
                                    b=b,
                                    a=a,
                                    conv_state=conv_state,
                                    recurrent_state=rec_state,
                                    conv_weight=conv_weight,
                                    conv_bias=conv_bias,
                                    a_log=a_log,
                                    dt_bias=dt_bias,
                                    query_start_loc=q_loc,
                                    state_indices=state_indices,
                                    read_offsets=read_offsets,
                                    num_spec_seqs=num_spec_seqs,
                                    seq_lens=seq_lens,
                                    n_kq=n_kq,
                                    n_v=n_v,
                                    d_k=d_k,
                                    d_v=d_v,
                                    kernel_size=kernel_size,
                                )
                                if num_valid_seqs > num_spec_seqs:
                                    spec_end = int(q_loc[num_spec_seqs])
                                    (ref_conv, ref_rec), prefill_out = (
                                        _gdn_attention_ref(
                                            qkv=qkv[spec_end:],
                                            b=b[spec_end:],
                                            a=a[spec_end:],
                                            conv_state=ref_conv,
                                            recurrent_state=ref_rec,
                                            conv_weight=conv_weight,
                                            conv_bias=conv_bias,
                                            a_log=a_log,
                                            dt_bias=dt_bias,
                                            query_start_loc=q_loc[num_spec_seqs:]
                                            - q_loc[num_spec_seqs],
                                            state_indices=state_indices[num_spec_seqs:],
                                            distribution=jnp.array(
                                                [0, 0, num_valid_seqs - num_spec_seqs],
                                                dtype=jnp.int32,
                                            ),
                                            seq_lens=seq_lens[num_spec_seqs:],
                                            n_kq=n_kq,
                                            n_v=n_v,
                                            d_k=d_k,
                                            d_v=d_v,
                                            kernel_size=kernel_size,
                                        )
                                    )
                                    ref_out = ref_out.at[spec_end:].set(prefill_out)
                            else:
                                (ref_conv, ref_rec), ref_out = _gdn_attention_ref(
                                    **kwargs
                                )
                            call_kwargs = dict(
                                kwargs,
                                conv_state=conv_state.copy(),
                                recurrent_state=rec_state.copy(),
                                batched_only=batch.get("batched_only", False),
                                prefill_only=batch.get("prefill_only", False),
                            )
                            if num_spec_tokens > 0:
                                call_kwargs["read_offsets"] = read_offsets
                                call_kwargs["num_spec_tokens"] = num_spec_tokens
                            (got_conv, got_rec), got_out = wrapper.fused_conv1d_gdn(
                                **call_kwargs
                            )
                            np.testing.assert_allclose(
                                got_out, ref_out, rtol=3e-2, atol=3e-2
                            )
                            active_slots = _active_state_slots(
                                state_indices=state_indices,
                                distribution=distribution,
                                lengths=lengths,
                                num_valid_seqs=num_valid_seqs,
                                num_spec_tokens=num_spec_tokens,
                            )
                            np.testing.assert_allclose(
                                got_conv[active_slots],
                                ref_conv[active_slots],
                                rtol=3e-2,
                                atol=3e-2,
                            )
                            np.testing.assert_allclose(
                                got_rec[active_slots],
                                ref_rec[active_slots],
                                rtol=3e-2,
                                atol=3e-2,
                            )


class TestGDNTileSelection(CustomTestCase):
    """CPU-runnable tests for VMEM accounting, tile selection, and solver block sizes."""

    def _with_tpu7x_mesh(self, fn):
        try:
            device = jax.sharding.AbstractDevice(
                device_kind="TPU7x", num_cores=1, platform="tpu"
            )
        except TypeError:
            device = jax.sharding.AbstractDevice(device_kind="TPU7x", num_cores=1)
        mesh = jax.sharding.AbstractMesh(
            axis_sizes=(1,),
            axis_names=("x",),
            abstract_device=device,
        )
        with jax.sharding.use_abstract_mesh(mesh):
            return fn()

    def test_qwen3_5_397b_parallelism_tile_selection(self):
        """Tile selection across Qwen3.5-397B TP8, DP4TP2, and DP8 topologies."""
        from jax.experimental.pallas import tpu as pltpu

        from sglang_tpu.attention.pallas.gdn import config, tiling

        def _check():
            num_lanes = pltpu.get_tpu_info().num_lanes
            d_k = d_v = 128
            kernel_size = 4
            vmem_64m = 64 * 1024 * 1024
            limit_w1 = config.GDNConfig.get_vmem_limit_bytes(
                1, vmem_capacity_bytes=vmem_64m
            )
            limit_w4 = config.GDNConfig.get_vmem_limit_bytes(
                4, vmem_capacity_bytes=vmem_64m
            )
            self.assertEqual(limit_w1, int(0.80 * vmem_64m))
            self.assertEqual(limit_w4, int(0.90 * vmem_64m))

            for n_kq, n_v, state_dt, w_sz, expected in (
                # TP8 (2, 8): decode T=8, prefill C=128
                (2, 8, jnp.float32, 1, (8, 128)),
                (2, 8, jnp.float32, 4, (8, 128)),
                (2, 8, jnp.bfloat16, 1, (8, 128)),
                # DP4TP2 (8, 32): decode T=4 at W=1, T=2 at W=4, prefill C=128
                (8, 32, jnp.float32, 1, (4, 128)),
                (8, 32, jnp.float32, 4, (2, 128)),
                (8, 32, jnp.bfloat16, 4, (4, 128)),
                # DP8 (16, 64): decode T=2 at W=1, T=1 at W=4, prefill C=64 in f32 & bf16
                (16, 64, jnp.float32, 1, (2, 64)),
                (16, 64, jnp.float32, 4, (1, 64)),
                (16, 64, jnp.bfloat16, 1, (2, 64)),
            ):
                dim = 2 * n_kq * d_k + n_v * d_v
                got = tiling.get_tile_sizes(
                    batch_size=512,
                    num_seqs=64,
                    padded_batch_size=512,
                    n_kq=n_kq,
                    n_v=n_v,
                    d_k=d_k,
                    d_v=d_v,
                    kernel_size=kernel_size,
                    conv_state_dim_size=dim,
                    act_out_dtype=jnp.dtype(jnp.bfloat16),
                    recurrent_state_dtype=jnp.dtype(state_dt),
                    num_lanes=num_lanes,
                    decode_vmem_limit_bytes=limit_w4 if w_sz > 1 else limit_w1,
                    mixed_vmem_limit_bytes=limit_w1,
                    window_size=w_sz,
                    attention_mode=config.AttentionMode.GDN,
                )
                self.assertEqual(got, expected)

        self._with_tpu7x_mesh(_check)

    def test_gdn_vmem_declared_bytes_matches_create_allocs(self):
        """Declared VMEM bytes equal create_allocs + scratch + weights to 0 B."""
        from jax.experimental.pallas import tpu as pltpu

        from sglang_tpu.attention.pallas.gdn import config, memory_ref, tiling

        def _check():
            num_lanes = pltpu.get_tpu_info().num_lanes
            d_k = d_v = 128
            kernel_size = 4
            dummy_arr_dt = jnp.dtype(jnp.float32)
            dummy_out_dt = jnp.dtype(jnp.bfloat16)

            for n_kq, n_v, tile_sz, is_decode, w_sz, rec_dt, out_bufs in (
                (2, 8, 8, True, 1, jnp.float32, 2),
                (2, 8, 8, True, 4, jnp.float32, 2),
                (8, 32, 4, True, 1, jnp.float32, 2),
                (16, 64, 2, True, 1, jnp.bfloat16, 2),
                # Single-buffered state outputs (attention-DP KDA verify).
                (64, 64, 1, True, 4, jnp.float32, 1),
                (2, 8, 128, False, 1, jnp.float32, 2),
                (16, 64, 64, False, 1, jnp.float32, 2),
            ):
                dim = 2 * n_kq * d_k + n_v * d_v
                aligned_dim = tiling.align_to(dim, num_lanes)
                cfg = config.GDNConfig(
                    mode=(
                        config.GDNMode.BATCHED if is_decode else config.GDNMode.PER_SEQ
                    ),
                    dtypes=config.Dtypes(
                        act_in=jnp.dtype(jnp.float32),
                        act_out=jnp.dtype(jnp.bfloat16),
                        compute=jnp.dtype(jnp.float32),
                        recurrent_state=jnp.dtype(rec_dt),
                        conv_state=jnp.dtype(jnp.float32),
                    ),
                    batch_size=tile_sz,
                    dim_size=aligned_dim,
                    kernel_size=kernel_size,
                    tile_size=tile_sz,
                    num_kq_heads=n_kq,
                    num_v_heads=n_v,
                    kq_head_dim=d_k,
                    v_head_dim=d_v,
                    num_buffers=2,
                    state_out_buffers=out_bufs,
                    window_size=w_sz,
                    attention_mode=config.AttentionMode.GDN,
                )
                dummy_meta = memory_ref.MetadataRef(
                    num_tiles=None,
                    p_id_to_s_idx=None,
                    p_id_to_r_base=None,
                    p_id_to_r_size=None,
                    p_id_is_first_tile=None,
                    p_id_is_last_tile=None,
                    s_idx_has_initial_state=None,
                    s_idx_to_state_indices=None,
                    s_idx_to_read_offset=None,
                )
                allocs = memory_ref.create_allocs(
                    metadata_ref=dummy_meta,
                    qkv_ref=dummy_arr_dt,
                    b_ref=dummy_arr_dt,
                    a_ref=dummy_arr_dt,
                    out_ref=dummy_out_dt,
                    conv_state_ref=dummy_arr_dt,
                    recurrent_state_ref=jnp.dtype(rec_dt),
                    cfg=cfg,
                )
                declared_allocs_bytes = sum(
                    int(np.prod(a.window_ref.shape))
                    * jnp.dtype(a.window_ref.dtype).itemsize
                    for a in allocs
                    if a.window_ref is not None
                )
                scratch_shapes = cfg.get_scratch_shape_dict()
                declared_scratch_bytes = sum(
                    int(np.prod(s.shape)) * 4
                    for s in scratch_shapes.values()
                    if s is not None
                )
                weights_bytes = (kernel_size + 1) * aligned_dim * 4 + (
                    2 * tiling.align_to(n_v, num_lanes) * 4
                )
                total_declared = (
                    declared_allocs_bytes + declared_scratch_bytes + weights_bytes
                )
                vmem_declared = tiling.get_vmem_declared_bytes(
                    tile_b=cfg.seq_tile_size,
                    chunk_sz=cfg.chunk_size,
                    n_kq=n_kq,
                    n_v=n_v,
                    d_k=d_k,
                    d_v=d_v,
                    kernel_size=kernel_size,
                    act_out_bytes=2,
                    rec_state_bytes=jnp.dtype(rec_dt).itemsize,
                    num_lanes=num_lanes,
                    conv_state_dim_size=aligned_dim,
                    is_decode=is_decode,
                    window_size=w_sz,
                    attention_mode=config.AttentionMode.GDN,
                    state_out_buffers=out_bufs,
                )
                self.assertEqual(vmem_declared, total_declared)

        self._with_tpu7x_mesh(_check)

    def test_tile_sizes_with_split_state_slots_at_w1(self):
        """Split state in/out slots (state_slots = 1 + W = 2 at W=1) are counted."""
        from jax.experimental.pallas import tpu as pltpu

        from sglang_tpu.attention.pallas.gdn import config, tiling

        def _check():
            num_lanes = pltpu.get_tpu_info().num_lanes
            d_k = d_v = 128
            kernel_size = 4
            n_kq, n_v = 16, 64
            dim = 2 * n_kq * d_k + n_v * d_v
            vmem_64m = 64 * 1024 * 1024
            limit_w1 = config.GDNConfig.get_vmem_limit_bytes(
                1, vmem_capacity_bytes=vmem_64m
            )
            # At n_v=64, 1 sequence in f32 uses 2 state slots * 2 buffers = 16 MiB
            # for recurrent state alone; T=4 would exceed the 51.20 MiB W=1 limit,
            # and decode_tile_target(64, 64) = 2 fits within limit_w1.
            dec_tile, mix_tile = tiling.get_tile_sizes(
                batch_size=64,
                num_seqs=64,
                padded_batch_size=64,
                n_kq=n_kq,
                n_v=n_v,
                d_k=d_k,
                d_v=d_v,
                kernel_size=kernel_size,
                conv_state_dim_size=dim,
                act_out_dtype=jnp.dtype(jnp.bfloat16),
                recurrent_state_dtype=jnp.dtype(jnp.float32),
                num_lanes=num_lanes,
                decode_vmem_limit_bytes=limit_w1,
                mixed_vmem_limit_bytes=limit_w1,
                window_size=1,
                attention_mode=config.AttentionMode.GDN,
            )
            self.assertEqual((dec_tile, mix_tile), (2, 64))

        self._with_tpu7x_mesh(_check)

    def test_kda_vmem_and_tile_sizes_across_parallelism(self):
        """KDA VMEM accounting, tile picks, and solver block sizes across TP/DP/MTP."""
        from jax.experimental.pallas import tpu as pltpu

        from sglang_tpu.attention.pallas.gdn import config, memory_ref, tiling

        def _check():
            num_lanes = pltpu.get_tpu_info().num_lanes
            d_k = d_v = 128
            kernel_size = 4
            vmem_64m = 64 * 1024 * 1024
            limit_w1 = config.GDNConfig.get_vmem_limit_bytes(
                1, vmem_capacity_bytes=vmem_64m
            )
            limit_w4 = config.GDNConfig.get_vmem_limit_bytes(
                4, vmem_capacity_bytes=vmem_64m
            )

            # 1. Kimi-Linear-48B DP8/TP1 (n_kq=32, n_v=32), C=128 in f32 is
            # 59,884,032 B (> 51.20 MiB), so dynamic tiling selects (4, 64).
            dim_32 = 2 * 32 * d_k + 32 * d_v
            est_kda_c128 = tiling.get_vmem_estimate_bytes(
                tile_b=1,
                chunk_sz=128,
                n_kq=32,
                n_v=32,
                d_k=d_k,
                d_v=d_v,
                kernel_size=kernel_size,
                act_out_bytes=2,
                rec_state_bytes=4,
                num_lanes=num_lanes,
                conv_state_dim_size=dim_32,
                is_decode=False,
                window_size=1,
                attention_mode=config.AttentionMode.KDA,
            )
            self.assertEqual(est_kda_c128, 59_884_032)
            self.assertGreater(est_kda_c128, limit_w1)

            dp8_dec, dp8_mix = tiling.get_tile_sizes(
                batch_size=128,
                num_seqs=64,
                padded_batch_size=128,
                n_kq=32,
                n_v=32,
                d_k=d_k,
                d_v=d_v,
                kernel_size=kernel_size,
                conv_state_dim_size=dim_32,
                act_out_dtype=jnp.dtype(jnp.bfloat16),
                recurrent_state_dtype=jnp.dtype(jnp.float32),
                num_lanes=num_lanes,
                decode_vmem_limit_bytes=limit_w1,
                mixed_vmem_limit_bytes=limit_w1,
                window_size=1,
                attention_mode=config.AttentionMode.KDA,
            )
            self.assertEqual((dp8_dec, dp8_mix), (4, 64))

            # 2. Tile picks across served KDA head configs (W=1, W=4, W=8).
            # Once n_v >= HEADS_PER_GROUP (8), KDA caps prefill chunks at
            # MAX_KDA_FULL_GROUP_CHUNK (64) where the intra-chunk pipeline saturates.
            for n_kq, n_v, w_sz, expected in (
                (3, 3, 1, (16, 128)),
                (3, 3, 4, (16, 128)),
                (3, 3, 8, (8, 128)),
                (12, 12, 1, (8, 64)),
                (12, 12, 4, (4, 64)),
                (12, 12, 8, (2, 64)),
                (4, 4, 1, (16, 128)),
                (4, 4, 4, (16, 128)),
                (4, 4, 8, (8, 128)),
                (32, 32, 1, (4, 64)),
                (32, 32, 4, (2, 64)),
                (32, 32, 8, (1, 64)),
            ):
                dim = 2 * n_kq * d_k + n_v * d_v
                got = tiling.get_tile_sizes(
                    batch_size=512,
                    num_seqs=64,
                    padded_batch_size=512,
                    n_kq=n_kq,
                    n_v=n_v,
                    d_k=d_k,
                    d_v=d_v,
                    kernel_size=kernel_size,
                    conv_state_dim_size=dim,
                    act_out_dtype=jnp.dtype(jnp.bfloat16),
                    recurrent_state_dtype=jnp.dtype(jnp.float32),
                    num_lanes=num_lanes,
                    decode_vmem_limit_bytes=limit_w4 if w_sz > 1 else limit_w1,
                    mixed_vmem_limit_bytes=limit_w1,
                    window_size=w_sz,
                    attention_mode=config.AttentionMode.KDA,
                )
                self.assertEqual(got, expected)

            # 3. Verify triangular_block_size across served KDA and GDN head counts.
            for mode, n_v, expected_block in (
                (config.AttentionMode.KDA, 3, 16),
                (config.AttentionMode.KDA, 4, 16),
                (config.AttentionMode.KDA, 12, 8),
                (config.AttentionMode.KDA, 32, 8),
                (config.AttentionMode.GDN, 8, 16),
                (config.AttentionMode.GDN, 16, 8),
                (config.AttentionMode.GDN, 24, 4),
                (config.AttentionMode.GDN, 32, 4),
                (config.AttentionMode.GDN, 64, 2),
            ):
                cfg_b = config.GDNConfig(
                    mode=config.GDNMode.PER_SEQ,
                    dtypes=config.Dtypes(
                        act_in=jnp.dtype(jnp.float32),
                        act_out=jnp.dtype(jnp.bfloat16),
                        compute=jnp.dtype(jnp.float32),
                        recurrent_state=jnp.dtype(jnp.float32),
                        conv_state=jnp.dtype(jnp.float32),
                    ),
                    batch_size=64,
                    dim_size=3 * n_v * d_k,
                    kernel_size=kernel_size,
                    tile_size=64,
                    num_kq_heads=n_v,
                    num_v_heads=n_v,
                    kq_head_dim=d_k,
                    v_head_dim=d_v,
                    attention_mode=mode,
                )
                self.assertEqual(cfg_b.triangular_block_size, expected_block)

            # 4. Declared VMEM bytes for KDA match create_allocs + scratch + weights.
            dummy_arr_dt = jnp.dtype(jnp.float32)
            dummy_out_dt = jnp.dtype(jnp.bfloat16)
            for n_kq, n_v, tile_sz, is_decode, w_sz in (
                (3, 3, 16, True, 4),
                (12, 12, 4, True, 4),
                (4, 4, 16, True, 4),
                (32, 32, 2, True, 4),
                (32, 32, 64, False, 1),
            ):
                dim = 2 * n_kq * d_k + n_v * d_v
                aligned_dim = tiling.align_to(dim, num_lanes)
                cfg = config.GDNConfig(
                    mode=(
                        config.GDNMode.BATCHED if is_decode else config.GDNMode.PER_SEQ
                    ),
                    dtypes=config.Dtypes(
                        act_in=jnp.dtype(jnp.float32),
                        act_out=jnp.dtype(jnp.bfloat16),
                        compute=jnp.dtype(jnp.float32),
                        recurrent_state=jnp.dtype(jnp.float32),
                        conv_state=jnp.dtype(jnp.float32),
                    ),
                    batch_size=tile_sz,
                    dim_size=aligned_dim,
                    kernel_size=kernel_size,
                    tile_size=tile_sz,
                    num_kq_heads=n_kq,
                    num_v_heads=n_v,
                    kq_head_dim=d_k,
                    v_head_dim=d_v,
                    num_buffers=2,
                    window_size=w_sz,
                    attention_mode=config.AttentionMode.KDA,
                )
                dummy_meta = memory_ref.MetadataRef(
                    num_tiles=None,
                    p_id_to_s_idx=None,
                    p_id_to_r_base=None,
                    p_id_to_r_size=None,
                    p_id_is_first_tile=None,
                    p_id_is_last_tile=None,
                    s_idx_has_initial_state=None,
                    s_idx_to_state_indices=None,
                    s_idx_to_read_offset=None,
                )
                allocs = memory_ref.create_allocs(
                    metadata_ref=dummy_meta,
                    qkv_ref=dummy_arr_dt,
                    b_ref=dummy_arr_dt,
                    a_ref=dummy_arr_dt,
                    out_ref=dummy_out_dt,
                    conv_state_ref=dummy_arr_dt,
                    recurrent_state_ref=dummy_arr_dt,
                    cfg=cfg,
                )
                declared_allocs_bytes = sum(
                    int(np.prod(a.window_ref.shape))
                    * jnp.dtype(a.window_ref.dtype).itemsize
                    for a in allocs
                    if a.window_ref is not None
                )
                scratch_shapes = cfg.get_scratch_shape_dict()
                declared_scratch_bytes = sum(
                    int(np.prod(s.shape)) * 4
                    for s in scratch_shapes.values()
                    if s is not None
                )
                weights_bytes = (kernel_size + 1) * aligned_dim * 4 + (
                    tiling.align_to(n_v, num_lanes)
                    + tiling.align_to(n_v * d_k, num_lanes)
                ) * 4
                total_declared = (
                    declared_allocs_bytes + declared_scratch_bytes + weights_bytes
                )
                vmem_declared = tiling.get_vmem_declared_bytes(
                    tile_b=cfg.seq_tile_size,
                    chunk_sz=cfg.chunk_size,
                    n_kq=n_kq,
                    n_v=n_v,
                    d_k=d_k,
                    d_v=d_v,
                    kernel_size=kernel_size,
                    act_out_bytes=2,
                    rec_state_bytes=4,
                    num_lanes=num_lanes,
                    conv_state_dim_size=aligned_dim,
                    is_decode=is_decode,
                    window_size=w_sz,
                    attention_mode=config.AttentionMode.KDA,
                )
                self.assertEqual(vmem_declared, total_declared)

        self._with_tpu7x_mesh(_check)

    def test_reachable_tile_batches_active_slot_indexing(self):
        """Reachable-tile batches and active slot indexing match a NumPy gather oracle across W=1 and W=4."""
        for window, num_spec_tokens in ((1, 0), (4, 3)):
            batches = self._with_tpu7x_mesh(
                lambda w=window: _reachable_tile_batches(2, 8, jnp.bfloat16, w)
            )
            self.assertGreater(len(batches), 0)
            batch = batches[0]
            max_reqs = batch["max_reqs"]
            lengths = batch["lengths"]
            distribution = jnp.asarray(batch["distribution"], dtype=jnp.int32)
            num_valid_seqs = int(distribution[2])
            state_indices = jnp.arange(1, max_reqs + 1, dtype=jnp.int32) * window
            active_slots = _active_state_slots(
                state_indices=state_indices,
                distribution=distribution,
                lengths=lengths,
                num_valid_seqs=num_valid_seqs,
                num_spec_tokens=num_spec_tokens,
            )
            self.assertIsInstance(active_slots, jax.Array)
            self.assertEqual(active_slots.dtype, jnp.int32)
            expected = (
                [window + t for t in range(window)] + [2 * window]
                if num_spec_tokens > 0
                else [1, 2]
            )
            self.assertEqual(active_slots.tolist(), expected)
            num_blocks = max_reqs * window + 2
            conv = jnp.arange(num_blocks * 3 * 16, dtype=jnp.bfloat16).reshape(
                num_blocks, 3, 16
            )
            rec = jnp.arange(num_blocks * 2 * 4 * 4, dtype=jnp.float32).reshape(
                num_blocks, 2, 4, 4
            )
            np.testing.assert_array_equal(
                np.asarray(conv[active_slots]),
                np.asarray(conv)[np.asarray(expected)],
            )
            np.testing.assert_array_equal(
                np.asarray(rec[active_slots]),
                np.asarray(rec)[np.asarray(expected)],
            )

    def test_mixed_tile_size_power_of_two_and_radix_cap(self):
        """GDN triangular_block_size is always a power of two and mixed_tile_size respects max_mixed_tile_size."""
        importlib = __import__("importlib")
        pltpu = importlib.import_module("jax.experimental.pallas.tpu")
        config = importlib.import_module("sglang_tpu.attention.pallas.gdn.config")
        tiling = importlib.import_module("sglang_tpu.attention.pallas.gdn.tiling")

        def _check():
            dtypes = config.Dtypes(
                act_in=jnp.dtype(jnp.float32),
                act_out=jnp.dtype(jnp.bfloat16),
                compute=jnp.dtype(jnp.float32),
                recurrent_state=jnp.dtype(jnp.float32),
                conv_state=jnp.dtype(jnp.float32),
            )
            for mode in (config.AttentionMode.GDN, config.AttentionMode.KDA):
                for n_v in range(1, 65):
                    cfg = config.GDNConfig(
                        mode=config.GDNMode.PER_SEQ,
                        dtypes=dtypes,
                        batch_size=128,
                        dim_size=3 * n_v * 128,
                        kernel_size=4,
                        tile_size=64,
                        num_kq_heads=n_v,
                        num_v_heads=n_v,
                        kq_head_dim=128,
                        v_head_dim=128,
                        attention_mode=mode,
                    )
                    b = cfg.triangular_block_size
                    self.assertIn(b, (2, 4, 8, 16))
                    self.assertEqual(cfg.chunk_size % b, 0)

            num_lanes = pltpu.get_tpu_info().num_lanes
            vmem_limit = config.GDNConfig.get_vmem_limit_bytes(1)
            for max_cap, expected_full, expected_resumed, expected_short in (
                (None, 128, 80, 48),
                (128, 128, 80, 48),
                (64, 64, 64, 48),
            ):
                _, mix_full = tiling.get_tile_sizes(
                    batch_size=193,
                    num_seqs=1,
                    padded_batch_size=208,
                    n_kq=2,
                    n_v=4,
                    d_k=128,
                    d_v=128,
                    kernel_size=4,
                    conv_state_dim_size=2 * 2 * 128 + 4 * 128,
                    act_out_dtype=jnp.dtype(jnp.bfloat16),
                    recurrent_state_dtype=jnp.dtype(jnp.float32),
                    num_lanes=num_lanes,
                    decode_vmem_limit_bytes=vmem_limit,
                    mixed_vmem_limit_bytes=vmem_limit,
                    max_mixed_tile_size=max_cap,
                )
                _, mix_resumed = tiling.get_tile_sizes(
                    batch_size=65,
                    num_seqs=1,
                    padded_batch_size=80,
                    n_kq=2,
                    n_v=4,
                    d_k=128,
                    d_v=128,
                    kernel_size=4,
                    conv_state_dim_size=2 * 2 * 128 + 4 * 128,
                    act_out_dtype=jnp.dtype(jnp.bfloat16),
                    recurrent_state_dtype=jnp.dtype(jnp.float32),
                    num_lanes=num_lanes,
                    decode_vmem_limit_bytes=vmem_limit,
                    mixed_vmem_limit_bytes=vmem_limit,
                    max_mixed_tile_size=max_cap,
                )
                _, mix_short = tiling.get_tile_sizes(
                    batch_size=40,
                    num_seqs=1,
                    padded_batch_size=48,
                    n_kq=2,
                    n_v=4,
                    d_k=128,
                    d_v=128,
                    kernel_size=4,
                    conv_state_dim_size=2 * 2 * 128 + 4 * 128,
                    act_out_dtype=jnp.dtype(jnp.bfloat16),
                    recurrent_state_dtype=jnp.dtype(jnp.float32),
                    num_lanes=num_lanes,
                    decode_vmem_limit_bytes=vmem_limit,
                    mixed_vmem_limit_bytes=vmem_limit,
                    max_mixed_tile_size=max_cap,
                )
                self.assertEqual(mix_full, expected_full)
                self.assertEqual(mix_resumed, expected_resumed)
                self.assertEqual(mix_short, expected_short)

        self._with_tpu7x_mesh(_check)

    def test_tiling_vmem_limit_and_chunk_divisibility_guards(self):
        """Calibrated VMEM cap, clip_mixed_tile_size, and solver divisibility asserts."""
        from unittest import mock

        from sglang_tpu.attention.pallas.gdn import (
            compute_gdn,
            compute_kda,
            config,
            tiling,
        )

        # Calibrated VMEM cap clamps larger-VMEM chips to 64 MiB * fraction.
        def _check_calibrated():
            cap_64m = config.GDNConfig.CALIBRATED_VMEM_CAPACITY_BYTES
            self.assertEqual(
                config.GDNConfig.get_tiling_vmem_limit_bytes(1),
                int(config.GDNConfig.DEFAULT_VMEM_FRACTION * cap_64m),
            )
            with mock.patch.object(
                config.GDNConfig,
                "get_vmem_limit_bytes",
                side_effect=lambda w=1, vmem_capacity_bytes=None: int(
                    (
                        config.GDNConfig.WINDOWED_VMEM_FRACTION
                        if w > 1
                        else config.GDNConfig.DEFAULT_VMEM_FRACTION
                    )
                    * (
                        128 * 1024 * 1024
                        if vmem_capacity_bytes is None
                        else vmem_capacity_bytes
                    )
                ),
            ):
                self.assertEqual(
                    config.GDNConfig.get_tiling_vmem_limit_bytes(1),
                    int(config.GDNConfig.DEFAULT_VMEM_FRACTION * cap_64m),
                )
                self.assertEqual(
                    config.GDNConfig.get_tiling_vmem_limit_bytes(4),
                    int(config.GDNConfig.WINDOWED_VMEM_FRACTION * cap_64m),
                )

        self._with_tpu7x_mesh(_check_calibrated)

        # clip_mixed_tile_size rounds non-aligned sizes down to a power of two,
        # while preserving 16-aligned multiples when align=16.
        for mixed, batch, align, expected in (
            (64, 24, None, 16),
            (64, 48, None, 32),
            (128, 80, None, 64),
            (128, 80, 16, 80),
            (128, 48, 16, 48),
            (64, 24, 16, 16),
            (128, 12, 16, 8),
            (128, 1, 16, 1),
        ):
            self.assertEqual(
                tiling.clip_mixed_tile_size(mixed, batch, align=align), expected
            )

        # Non-dividing triangular block size fails loudly in both GDN and KDA.
        with jax.default_device(jax.devices("cpu")[0]):
            t = jnp.tril(jnp.ones((2, 128, 128), dtype=jnp.float32))
            with self.assertRaisesRegex(AssertionError, "divisible"):
                compute_gdn.invert_triangular_matrix(t, block_size=5)

            kda_bad_cfg = config.GDNConfig(
                mode=config.GDNMode.PER_SEQ,
                dtypes=config.Dtypes(
                    act_in=jnp.dtype(jnp.bfloat16),
                    act_out=jnp.dtype(jnp.bfloat16),
                    compute=jnp.dtype(jnp.float32),
                    recurrent_state=jnp.dtype(jnp.float32),
                    conv_state=jnp.dtype(jnp.bfloat16),
                ),
                batch_size=24,
                dim_size=2 * 2 * 128 + 8 * 128,
                kernel_size=4,
                tile_size=24,
                num_kq_heads=2,
                num_v_heads=8,
                kq_head_dim=128,
                v_head_dim=128,
                attention_mode=config.AttentionMode.KDA,
            )
            self.assertEqual(kda_bad_cfg.triangular_block_size, 16)
            with self.assertRaisesRegex(AssertionError, "divisible"):
                compute_kda.chunked_kda_per_seq(
                    q_large=jnp.zeros((2, 24, 128), dtype=jnp.float32),
                    k_large=jnp.zeros((2, 24, 128), dtype=jnp.float32),
                    v_large=jnp.zeros((8, 24, 128), dtype=jnp.float32),
                    gating_log=jnp.zeros((8, 24, 128), dtype=jnp.float32),
                    beta=jnp.zeros((1, 24, 8), dtype=jnp.float32),
                    state_prev=jnp.zeros((8, 128, 128), dtype=jnp.float32),
                    cfg=kda_bad_cfg,
                )


@unittest.skipIf(not _has_jax(), "Requires JAX")
class TestGDNRecurrentBatchedContraction(CustomTestCase):
    """CPU checks for batched fused [k, q] recurrent GDN and KDA contractions (#2349)."""

    @staticmethod
    def _gdn_per_seq_oracle(
        real_sizes,
        q_compact,
        k_compact,
        v_compact,
        b_compact,
        a_compact,
        state_prev,
        a_log,
        dt_bias,
        cfg,
    ):
        from sglang_tpu.attention.pallas.gdn import compute_gdn

        compute_dtype = cfg.dtypes.compute
        mask_dtype = compute_gdn.get_mask_dtype(compute_dtype)
        iota = jax.lax.broadcasted_iota(
            mask_dtype, (cfg.seq_tile_size, 1, cfg.chunk_size, 1, 1), 2
        )
        mask = iota < real_sizes.reshape(-1, 1, 1, 1, 1).astype(mask_dtype)
        q_m = compute_gdn.l2_norm(
            jnp.where(mask, q_compact.astype(compute_dtype), 0)
        ) * (cfg.kq_head_dim**-0.5)
        k_m = compute_gdn.l2_norm(jnp.where(mask, k_compact.astype(compute_dtype), 0))
        v_m = jnp.where(mask, v_compact.astype(compute_dtype), 0)
        beta = compute_gdn.fused_transpose_broadcast(
            jnp.where(mask, jax.nn.sigmoid(b_compact.astype(compute_dtype)), 0),
            src_dim=4,
            dst_dim=1,
        )[:, : cfg.num_v_heads]
        a_log_v = a_log.reshape(1, 1, 1, 1, -1).astype(compute_dtype)
        dt_bias_v = dt_bias.reshape(1, 1, 1, 1, -1).astype(compute_dtype)
        gating = compute_gdn.fused_transpose_broadcast(
            jnp.exp(
                jnp.where(
                    mask,
                    -jnp.exp(a_log_v)
                    * jax.nn.softplus(a_compact.astype(compute_dtype) + dt_bias_v),
                    0,
                )
            ),
            src_dim=4,
            dst_dim=1,
        )[:, : cfg.num_v_heads]

        outs, states = [], []
        for s_idx in range(cfg.seq_tile_size):
            st = state_prev[s_idx]
            s_out, s_st = [], []
            for c_idx in range(cfg.chunk_size):
                q_c = jnp.repeat(q_m[s_idx, :, c_idx], cfg.v_per_kq_head, axis=0)
                k_c = jnp.repeat(k_m[s_idx, :, c_idx], cfg.v_per_kq_head, axis=0)
                v_c = v_m[s_idx, :, c_idx]
                k_ct = compute_gdn.fused_transpose_broadcast(k_c, src_dim=2, dst_dim=1)
                st_u = st * gating[s_idx, :, c_idx]
                v_u = jax.lax.dot(
                    k_c,
                    st_u,
                    dimension_numbers=(((2,), (1,)), ((0,), (0,))),
                    preferred_element_type=jnp.float32,
                ).astype(compute_dtype)
                v_new = beta[s_idx, :, c_idx] * (v_c - v_u)
                st = st_u + k_ct * v_new
                out_c = jax.lax.dot(
                    q_c,
                    st,
                    dimension_numbers=(((2,), (1,)), ((0,), (0,))),
                    preferred_element_type=jnp.float32,
                ).astype(compute_dtype)
                s_out.append(out_c[:, 0, :])
                if c_idx >= cfg.chunk_size - cfg.window_size:
                    s_st.append(st)
            outs.append(jnp.stack(s_out, axis=0))
            states.append(jnp.stack(s_st, axis=0))
        return jnp.stack(outs, axis=0), jnp.stack(states, axis=0)

    def test_recurrent_gdn_batched_contraction_parity_and_jaxpr(self):
        from jax.sharding import AbstractDevice, AbstractMesh, use_abstract_mesh

        from sglang_tpu.attention.pallas.gdn import compute_gdn, config

        seq_tile_size, num_kq_heads, num_v_heads = 8, 2, 8
        kq_head_dim, v_head_dim, aligned_v_heads = 128, 128, 128
        cpu = jax.devices("cpu")[0]
        mesh = AbstractMesh(
            (), (), (), abstract_device=AbstractDevice("TPU7x", 1, "tpu")
        )
        with jax.default_device(cpu), use_abstract_mesh(mesh):
            for window_size in (1, 4):
                with self.subTest(window_size=window_size):
                    cfg = config.GDNConfig(
                        mode=config.GDNMode.BATCHED,
                        dtypes=config.Dtypes(
                            act_in=jnp.dtype(jnp.bfloat16),
                            act_out=jnp.dtype(jnp.bfloat16),
                            compute=jnp.dtype(jnp.float32),
                            recurrent_state=jnp.dtype(jnp.float32),
                            conv_state=jnp.dtype(jnp.bfloat16),
                        ),
                        batch_size=seq_tile_size * window_size,
                        dim_size=2 * num_kq_heads * kq_head_dim
                        + num_v_heads * v_head_dim,
                        kernel_size=4,
                        tile_size=seq_tile_size,
                        window_size=window_size,
                        num_kq_heads=num_kq_heads,
                        num_v_heads=num_v_heads,
                        kq_head_dim=kq_head_dim,
                        v_head_dim=v_head_dim,
                    )
                    real_sizes = jnp.array(
                        [1, 1, 1, 1, 1, 1, 0, 1]
                        if window_size == 1
                        else [4, 3, 2, 1, 4, 2, 0, 3],
                        dtype=jnp.int32,
                    )
                    rngs = iter(jax.random.split(jax.random.key(40 + window_size), 8))
                    call_args = (
                        real_sizes,
                        jax.random.normal(
                            next(rngs),
                            (seq_tile_size, num_kq_heads, window_size, 1, kq_head_dim),
                            jnp.float32,
                        ),
                        jax.random.normal(
                            next(rngs),
                            (seq_tile_size, num_kq_heads, window_size, 1, kq_head_dim),
                            jnp.float32,
                        ),
                        jax.random.normal(
                            next(rngs),
                            (seq_tile_size, num_v_heads, window_size, 1, v_head_dim),
                            jnp.float32,
                        ),
                        jax.random.normal(
                            next(rngs),
                            (seq_tile_size, 1, window_size, 1, aligned_v_heads),
                            jnp.float32,
                        ),
                        jax.random.normal(
                            next(rngs),
                            (seq_tile_size, 1, window_size, 1, aligned_v_heads),
                            jnp.float32,
                        ),
                        jax.random.normal(
                            next(rngs),
                            (seq_tile_size, num_v_heads, kq_head_dim, v_head_dim),
                            jnp.float32,
                        ),
                        jax.random.normal(next(rngs), (aligned_v_heads,), jnp.float32),
                        jax.random.normal(next(rngs), (aligned_v_heads,), jnp.float32),
                        cfg,
                    )
                    jaxpr = jax.make_jaxpr(
                        compute_gdn.recurrent_gdn, static_argnums=(9,)
                    )(*call_args)
                    dot_eqns = [
                        e for e in jaxpr.jaxpr.eqns if e.primitive.name == "dot_general"
                    ]
                    self.assertEqual(len(dot_eqns), window_size)
                    for eqn in dot_eqns:
                        self.assertEqual(
                            eqn.invars[0].aval.shape,
                            (seq_tile_size * num_v_heads, 2, kq_head_dim),
                        )
                        self.assertEqual(
                            eqn.invars[1].aval.shape,
                            (seq_tile_size * num_v_heads, kq_head_dim, v_head_dim),
                        )

                    out, state = compute_gdn.recurrent_gdn(*call_args)
                    ref_out, ref_state = self._gdn_per_seq_oracle(*call_args)
                    np.testing.assert_allclose(
                        np.asarray(out), np.asarray(ref_out), rtol=1e-4, atol=1e-4
                    )
                    np.testing.assert_allclose(
                        np.asarray(state), np.asarray(ref_state), rtol=1e-4, atol=1e-4
                    )
                    # Masked-out sequence 6 keeps its state untouched and outputs 0.
                    np.testing.assert_array_equal(np.asarray(out[6]), 0.0)
                    np.testing.assert_array_equal(
                        np.asarray(state[6, -1]), np.asarray(call_args[6][6])
                    )
                    if window_size == 4:
                        np.testing.assert_array_equal(
                            np.asarray(state[1, 3]), np.asarray(state[1, 2])
                        )
                        np.testing.assert_array_equal(
                            np.asarray(state[3, 3]), np.asarray(state[3, 0])
                        )

    def test_recurrent_kda_batched_contraction_parity_and_jaxpr(self):
        from jax.sharding import AbstractDevice, AbstractMesh, use_abstract_mesh

        from sglang_tpu.attention.pallas.gdn import compute_kda, config

        seq_tile_size, num_v_heads = 8, 4
        kq_head_dim, v_head_dim, aligned_v_heads = 128, 128, 128
        cpu = jax.devices("cpu")[0]
        mesh = AbstractMesh(
            (), (), (), abstract_device=AbstractDevice("TPU7x", 1, "tpu")
        )
        with jax.default_device(cpu), use_abstract_mesh(mesh):
            for window_size, gate_lower_bound in ((1, None), (4, -5.0)):
                with self.subTest(
                    window_size=window_size, gate_lower_bound=gate_lower_bound
                ):
                    cfg = config.GDNConfig(
                        mode=config.GDNMode.BATCHED,
                        dtypes=config.Dtypes(
                            act_in=jnp.dtype(jnp.bfloat16),
                            act_out=jnp.dtype(jnp.bfloat16),
                            compute=jnp.dtype(jnp.float32),
                            recurrent_state=jnp.dtype(jnp.float32),
                            conv_state=jnp.dtype(jnp.bfloat16),
                        ),
                        batch_size=seq_tile_size * window_size,
                        dim_size=3 * num_v_heads * kq_head_dim,
                        kernel_size=4,
                        tile_size=seq_tile_size,
                        window_size=window_size,
                        num_kq_heads=num_v_heads,
                        num_v_heads=num_v_heads,
                        kq_head_dim=kq_head_dim,
                        v_head_dim=v_head_dim,
                        attention_mode=config.AttentionMode.KDA,
                        gate_lower_bound=gate_lower_bound,
                    )
                    real_sizes = jnp.array(
                        [1, 1, 1, 1, 1, 1, 0, 1]
                        if window_size == 1
                        else [4, 3, 2, 1, 4, 2, 0, 3],
                        dtype=jnp.int32,
                    )
                    rngs = iter(jax.random.split(jax.random.key(60 + window_size), 8))
                    call_args = (
                        real_sizes,
                        jax.random.normal(
                            next(rngs),
                            (seq_tile_size, num_v_heads, window_size, 1, kq_head_dim),
                            jnp.float32,
                        ),
                        jax.random.normal(
                            next(rngs),
                            (seq_tile_size, num_v_heads, window_size, 1, kq_head_dim),
                            jnp.float32,
                        ),
                        jax.random.normal(
                            next(rngs),
                            (seq_tile_size, num_v_heads, window_size, 1, v_head_dim),
                            jnp.float32,
                        ),
                        jax.random.normal(
                            next(rngs),
                            (seq_tile_size, 1, window_size, 1, aligned_v_heads),
                            jnp.float32,
                        ),
                        jax.random.normal(
                            next(rngs),
                            (seq_tile_size, num_v_heads, window_size, 1, kq_head_dim),
                            jnp.float32,
                        ),
                        jax.random.normal(
                            next(rngs),
                            (seq_tile_size, num_v_heads, kq_head_dim, v_head_dim),
                            jnp.float32,
                        ),
                        jax.random.normal(next(rngs), (num_v_heads,), jnp.float32),
                        jax.random.normal(
                            next(rngs), (num_v_heads, kq_head_dim), jnp.float32
                        ),
                        cfg,
                    )
                    jaxpr = jax.make_jaxpr(
                        compute_kda.recurrent_kda, static_argnums=(9,)
                    )(*call_args)
                    dot_eqns = [
                        e for e in jaxpr.jaxpr.eqns if e.primitive.name == "dot_general"
                    ]
                    self.assertEqual(len(dot_eqns), window_size)
                    for eqn in dot_eqns:
                        self.assertEqual(
                            eqn.invars[0].aval.shape,
                            (seq_tile_size * num_v_heads, 2, kq_head_dim),
                        )
                        self.assertEqual(
                            eqn.invars[1].aval.shape,
                            (seq_tile_size * num_v_heads, kq_head_dim, v_head_dim),
                        )

                    out, state = compute_kda.recurrent_kda(*call_args)

                    # Per-sequence reference with SGLang's act_out beta rounding
                    # on speculative verify windows (window_size > 1).
                    iota = jax.lax.broadcasted_iota(
                        jnp.int32, (seq_tile_size, 1, window_size, 1, 1), 2
                    )
                    mask = iota < real_sizes.reshape(-1, 1, 1, 1, 1)
                    q_m = compute_kda._l2_norm_f32(
                        jnp.where(mask, call_args[1], 0.0)
                    ) * (kq_head_dim**-0.5)
                    k_m = compute_kda._l2_norm_f32(jnp.where(mask, call_args[2], 0.0))
                    v_m = jnp.where(mask, call_args[3], 0.0)
                    beta = jnp.where(mask, jax.nn.sigmoid(call_args[4]), 0.0)
                    if window_size > 1:
                        beta = beta.astype(cfg.dtypes.act_out).astype(jnp.float32)
                    beta = jnp.swapaxes(beta, 1, 4)[:, :num_v_heads, :, 0, :]
                    g_log = jnp.where(
                        mask,
                        compute_kda.activate_gate(
                            call_args[5],
                            call_args[7].reshape(1, num_v_heads, 1, 1, 1),
                            call_args[8].reshape(1, num_v_heads, 1, 1, kq_head_dim),
                            cfg,
                        ),
                        0.0,
                    )
                    g_dec = jnp.exp(g_log)[:, :, :, 0, :]
                    ref_outs, ref_states = [], []
                    for s_idx in range(seq_tile_size):
                        st = call_args[6][s_idx]
                        s_out, s_st = [], []
                        for c_idx in range(window_size):
                            q_c = q_m[s_idx, :, c_idx, 0, :]
                            k_c = k_m[s_idx, :, c_idx, 0, :]
                            v_c = v_m[s_idx, :, c_idx, 0, :]
                            st = st * g_dec[s_idx, :, c_idx, :, None]
                            pred = jnp.einsum("hk,hkv->hv", k_c, st)
                            delta = beta[s_idx, :, c_idx] * (v_c - pred)
                            st = st + k_c[:, :, None] * delta[:, None, :]
                            s_out.append(jnp.einsum("hk,hkv->hv", q_c, st))
                            s_st.append(st)
                        ref_outs.append(jnp.stack(s_out, axis=0))
                        ref_states.append(jnp.stack(s_st, axis=0))
                    ref_out = jnp.stack(ref_outs, axis=0)
                    ref_state = jnp.stack(ref_states, axis=0)

                    np.testing.assert_allclose(
                        np.asarray(out), np.asarray(ref_out), rtol=1e-4, atol=1e-4
                    )
                    np.testing.assert_allclose(
                        np.asarray(state), np.asarray(ref_state), rtol=1e-4, atol=1e-4
                    )
                    np.testing.assert_array_equal(np.asarray(out[6]), 0.0)
                    np.testing.assert_array_equal(
                        np.asarray(state[6, -1]), np.asarray(call_args[6][6])
                    )
                    if window_size == 4:
                        np.testing.assert_array_equal(
                            np.asarray(state[1, 3]), np.asarray(state[1, 2])
                        )
                        np.testing.assert_array_equal(
                            np.asarray(state[3, 3]), np.asarray(state[3, 0])
                        )

    def test_fused_conv1d_gdn_and_kda_lower_for_tpu7x(self):
        """Batched recurrent GDN and KDA lower cleanly to TPU7x MLIR at decode and verify."""
        from jax import export
        from jax.sharding import AbstractDevice, AbstractMesh, use_abstract_mesh

        from sglang_tpu.attention.pallas.gdn import config, wrapper

        mesh = AbstractMesh(
            (), (), (), abstract_device=AbstractDevice("TPU7x", 1, "tpu")
        )
        d_k = d_v = 128
        kernel_size = 4
        with use_abstract_mesh(mesh):
            for mode, n_kq, n_v, num_spec_tokens, gate_lower_bound in (
                (config.AttentionMode.GDN, 2, 8, 0, None),
                (config.AttentionMode.GDN, 2, 8, 3, None),
                (config.AttentionMode.KDA, 4, 4, 0, None),
                (config.AttentionMode.KDA, 4, 4, 3, -5.0),
            ):
                with self.subTest(mode=mode.value, num_spec_tokens=num_spec_tokens):
                    window = num_spec_tokens + 1
                    num_seqs = 16
                    tokens = num_seqs * window
                    num_blocks = 1 + num_seqs * window + 1
                    dim = 2 * n_kq * d_k + n_v * d_v
                    is_kda = mode == config.AttentionMode.KDA
                    args = (
                        jax.ShapeDtypeStruct((tokens, dim), jnp.bfloat16),
                        jax.ShapeDtypeStruct((tokens, n_v), jnp.bfloat16),
                        jax.ShapeDtypeStruct(
                            (tokens, n_v * d_k if is_kda else n_v), jnp.bfloat16
                        ),
                        jax.ShapeDtypeStruct(
                            (num_blocks, kernel_size - 1, dim), jnp.float32
                        ),
                        jax.ShapeDtypeStruct((num_blocks, n_v, d_k, d_v), jnp.float32),
                        jax.ShapeDtypeStruct((dim, 1, kernel_size), jnp.bfloat16),
                        jax.ShapeDtypeStruct((n_v,), jnp.float32),
                        jax.ShapeDtypeStruct(
                            (n_v, d_k) if is_kda else (n_v,), jnp.float32
                        ),
                        jax.ShapeDtypeStruct((num_seqs + 1,), jnp.int32),
                        jax.ShapeDtypeStruct((num_seqs,), jnp.int32),
                        jax.ShapeDtypeStruct((3,), jnp.int32),
                        jax.ShapeDtypeStruct((num_seqs,), jnp.int32),
                        jax.ShapeDtypeStruct((num_seqs,), jnp.int32),
                    )
                    fn = jax.jit(
                        lambda qkv, b, a, cs, rs, cw, a_log, dtb, qsl, si, dist, sl, ro: (
                            wrapper.fused_conv1d_gdn(
                                qkv=qkv,
                                b=b,
                                a=a,
                                conv_state=cs,
                                recurrent_state=rs,
                                conv_weight=cw,
                                conv_bias=None,
                                a_log=a_log,
                                dt_bias=dtb,
                                query_start_loc=qsl,
                                state_indices=si,
                                distribution=dist,
                                seq_lens=sl,
                                read_offsets=ro if num_spec_tokens > 0 else None,
                                n_kq=n_kq,
                                n_v=n_v,
                                d_k=d_k,
                                d_v=d_v,
                                kernel_size=kernel_size,
                                num_spec_tokens=num_spec_tokens,
                                attention_mode=mode,
                                gate_lower_bound=gate_lower_bound,
                                batched_only=True,
                            )
                        )
                    )
                    exported = export.export(fn, platforms=("tpu",))(*args)
                    self.assertIn("tpu_custom_call", exported.mlir_module())


@unittest.skipIf(not _has_jax(), "Requires JAX")
class TestGDNStatePipelineRace(CustomTestCase):
    """CPU interpret-mode vector-clock race detection on the state pipeline."""

    def _races_per_call(self, num_spec_tokens: int) -> list[bool]:
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import AbstractDevice, AbstractMesh, use_abstract_mesh

        from sglang_tpu.attention.pallas.gdn import wrapper

        n_kq, n_v, d_k, d_v, kernel_size = 1, 2, 128, 128, 4
        dim = 2 * n_kq * d_k + n_v * d_v
        window = num_spec_tokens + 1
        # 6 decode/verify sequences at tile 2 (step 2 reuses step 0's slot),
        # then 3 one-token PER_SEQ tiles that do the same.
        num_decode, num_seqs = 6, 9
        lengths = [window] * num_decode + [1] * (num_seqs - num_decode)
        num_tokens = sum(lengths)
        num_blocks = 1 + num_seqs * window

        cpu = jax.devices("cpu")[0]
        with jax.default_device(cpu):
            rngs = iter(jax.random.split(jax.random.key(0), 9))
            qkv = jax.random.normal(next(rngs), (num_tokens, dim), jnp.bfloat16)
            b = jax.random.normal(next(rngs), (num_tokens, n_v), jnp.bfloat16)
            a = jax.random.normal(next(rngs), (num_tokens, n_v), jnp.bfloat16)
            conv_w = jax.random.normal(next(rngs), (dim, 1, kernel_size), jnp.bfloat16)
            conv_b = jax.random.normal(next(rngs), (dim,), jnp.bfloat16)
            a_log = jax.random.normal(next(rngs), (n_v,), jnp.float32)
            dt_bias = jax.random.normal(next(rngs), (n_v,), jnp.float32)
            init_conv = jax.random.normal(
                next(rngs), (num_blocks, kernel_size - 1, dim), jnp.bfloat16
            )
            init_rec = jax.random.normal(
                next(rngs), (num_blocks, n_v, d_k, d_v), jnp.float32
            )
            q_loc = jnp.array(np.concatenate([[0], np.cumsum(lengths)]), jnp.int32)
            read_offsets = None
            if num_spec_tokens:
                read_offsets = jnp.array(
                    [s % window for s in range(num_seqs)], jnp.int32
                )

        # jax has no InterpretParams.on_race; read each pallas_call's verdict
        # before its clean-up barrier drops the shared state.
        mosaic_interpret = sys.modules[pltpu.reset_tpu_interpret_mode_state.__module__]
        races_per_call: list[bool] = []
        orig_clear = mosaic_interpret._clear_shared_memory

        def _record_and_clear():
            races = mosaic_interpret.races
            if races is not None:
                races_per_call.append(bool(races.races_found))
            orig_clear()

        mesh = AbstractMesh(
            (), (), (), abstract_device=AbstractDevice("TPU7x", 1, "tpu")
        )
        pltpu.reset_tpu_interpret_mode_state()
        mosaic_interpret._clear_shared_memory = _record_and_clear
        try:
            with (
                jax.default_device(cpu),
                use_abstract_mesh(mesh),
                pltpu.force_tpu_interpret_mode(
                    pltpu.InterpretParams(
                        detect_races=True,
                        dma_execution_mode="eager",
                        skip_floating_point_ops=False,
                        vector_clock_size=128,
                    )
                ),
            ):
                (conv_out, rec_out), out = wrapper.fused_conv1d_gdn(
                    qkv=qkv,
                    b=b,
                    a=a,
                    conv_state=init_conv,
                    recurrent_state=init_rec,
                    conv_weight=conv_w,
                    conv_bias=conv_b,
                    a_log=a_log,
                    dt_bias=dt_bias,
                    query_start_loc=q_loc,
                    state_indices=1 + jnp.arange(num_seqs, dtype=jnp.int32) * window,
                    distribution=jnp.array(
                        [num_decode, num_seqs, num_seqs], dtype=jnp.int32
                    ),
                    seq_lens=jnp.full((num_seqs,), 11, dtype=jnp.int32),
                    read_offsets=read_offsets,
                    n_kq=n_kq,
                    n_v=n_v,
                    d_k=d_k,
                    d_v=d_v,
                    kernel_size=kernel_size,
                    num_spec_tokens=num_spec_tokens,
                    decode_tile_size=2,
                    # Interpret mode cannot reshape refs on the C > 1 chunked
                    # path; one-token prefills run at C = 1.
                    mixed_tile_size=1,
                )
                jax.block_until_ready((conv_out, rec_out, out))
        finally:
            mosaic_interpret._clear_shared_memory = orig_clear
            pltpu.reset_tpu_interpret_mode_state()
        return races_per_call

    def test_state_pipeline_has_no_dma_race(self):
        for num_spec_tokens in (0, 7):
            with self.subTest(num_spec_tokens=num_spec_tokens):
                races = self._races_per_call(num_spec_tokens)
                # One verdict per pallas_call: the batched and PER_SEQ kernels.
                self.assertEqual(len(races), 2, races)
                self.assertFalse(any(races), f"DMA race per pallas_call: {races}")

    def test_null_slot_and_tail_bounds_in_interpret_mode(self):
        """Null slot 0 and out-of-bounds state indices never spill or overflow."""
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import AbstractDevice, AbstractMesh, use_abstract_mesh

        from sglang_tpu.attention.pallas.gdn import wrapper

        n_kq, n_v, d_k, d_v, kernel_size = 1, 2, 128, 128, 4
        dim = 2 * n_kq * d_k + n_v * d_v
        window, num_blocks = 3, 8
        cpu = jax.devices("cpu")[0]
        with jax.default_device(cpu):
            rngs = iter(jax.random.split(jax.random.key(2657), 8))
            qkv = jax.random.normal(next(rngs), (6, dim), jnp.bfloat16)
            b = jax.random.normal(next(rngs), (6, n_v), jnp.bfloat16)
            a = jax.random.normal(next(rngs), (6, n_v), jnp.bfloat16)
            conv_w = jax.random.normal(next(rngs), (dim, 1, kernel_size), jnp.bfloat16)
            conv_b = jax.random.normal(next(rngs), (dim,), jnp.bfloat16)
            a_log = jax.random.normal(next(rngs), (n_v,), jnp.float32)
            dt_bias = jax.random.normal(next(rngs), (n_v,), jnp.float32)
            init_conv = jnp.broadcast_to(
                (
                    jnp.arange(num_blocks, dtype=jnp.float32)[:, None, None] * 100.0
                ).astype(jnp.bfloat16),
                (num_blocks, kernel_size - 1, dim),
            )
            init_rec = jnp.broadcast_to(
                jnp.arange(num_blocks, dtype=jnp.float32)[:, None, None, None] * 100.0,
                (num_blocks, n_v, d_k, d_v),
            )
            common = dict(
                qkv=qkv,
                b=b,
                a=a,
                conv_weight=conv_w,
                conv_bias=conv_b,
                a_log=a_log,
                dt_bias=dt_bias,
                query_start_loc=jnp.array([0, 3, 6], jnp.int32),
                distribution=jnp.array([2, 2, 2], jnp.int32),
                n_kq=n_kq,
                n_v=n_v,
                d_k=d_k,
                d_v=d_v,
                kernel_size=kernel_size,
                num_spec_tokens=window - 1,
                decode_tile_size=2,
                mixed_tile_size=1,
            )

        mesh = AbstractMesh(
            (), (), (), abstract_device=AbstractDevice("TPU7x", 1, "tpu")
        )
        mosaic_interpret = sys.modules[pltpu.reset_tpu_interpret_mode_state.__module__]
        races_per_call: list[bool] = []
        orig_clear = mosaic_interpret._clear_shared_memory

        def _record_and_clear():
            races = mosaic_interpret.races
            if races is not None:
                races_per_call.append(bool(races.races_found))
            orig_clear()

        pltpu.reset_tpu_interpret_mode_state()
        mosaic_interpret._clear_shared_memory = _record_and_clear
        try:
            with (
                jax.default_device(cpu),
                use_abstract_mesh(mesh),
                pltpu.force_tpu_interpret_mode(
                    pltpu.InterpretParams(
                        detect_races=True,
                        dma_execution_mode="eager",
                        skip_floating_point_ops=False,
                        vector_clock_size=128,
                    )
                ),
            ):
                # Null slot 0 + active slot 4: slots 0..3 and 7 untouched.
                (conv_a, rec_a), out_a = wrapper.fused_conv1d_gdn(
                    conv_state=jnp.array(init_conv, copy=True),
                    recurrent_state=jnp.array(init_rec, copy=True),
                    state_indices=jnp.array([0, 4], jnp.int32),
                    seq_lens=jnp.array([5, 5], jnp.int32),
                    read_offsets=jnp.array([2, 0], jnp.int32),
                    **common,
                )
                (_, _), out_b = wrapper.fused_conv1d_gdn(
                    conv_state=init_conv.at[2].set(999.0),
                    recurrent_state=init_rec.at[2].set(999.0),
                    state_indices=jnp.array([0, 4], jnp.int32),
                    seq_lens=jnp.array([5, 5], jnp.int32),
                    read_offsets=jnp.array([2, 0], jnp.int32),
                    **common,
                )
                # Repeated null slots [0, 0] and OOB indices [-1, num_blocks - 1]
                (conv_tail, rec_tail), _ = wrapper.fused_conv1d_gdn(
                    conv_state=jnp.array(init_conv, copy=True),
                    recurrent_state=jnp.array(init_rec, copy=True),
                    state_indices=jnp.array([-1, num_blocks - 1], jnp.int32),
                    seq_lens=jnp.array([3, 3], jnp.int32),
                    read_offsets=jnp.array([0, 0], jnp.int32),
                    **common,
                )
                (conv_zeros, rec_zeros), _ = wrapper.fused_conv1d_gdn(
                    conv_state=jnp.array(init_conv, copy=True),
                    recurrent_state=jnp.array(init_rec, copy=True),
                    state_indices=jnp.array([0, 0], jnp.int32),
                    seq_lens=jnp.array([3, 3], jnp.int32),
                    read_offsets=jnp.array([0, 0], jnp.int32),
                    **common,
                )
                jax.block_until_ready(
                    (
                        conv_a,
                        rec_a,
                        out_a,
                        out_b,
                        conv_tail,
                        rec_tail,
                        conv_zeros,
                        rec_zeros,
                    )
                )
        finally:
            mosaic_interpret._clear_shared_memory = orig_clear
            pltpu.reset_tpu_interpret_mode_state()

        self.assertFalse(
            any(races_per_call), f"DMA race per pallas_call: {races_per_call}"
        )
        np.testing.assert_array_equal(np.asarray(out_a[:3]), np.asarray(out_b[:3]))
        for untouched in (0, 1, 2, 3, 7):
            np.testing.assert_array_equal(
                np.asarray(conv_a[untouched]), np.asarray(init_conv[untouched])
            )
            np.testing.assert_array_equal(
                np.asarray(rec_a[untouched]), np.asarray(init_rec[untouched])
            )
        np.testing.assert_array_equal(
            np.asarray(conv_tail[:-1]), np.asarray(init_conv[:-1])
        )
        np.testing.assert_array_equal(
            np.asarray(rec_tail[:-1]), np.asarray(init_rec[:-1])
        )
        np.testing.assert_array_equal(np.asarray(conv_zeros), np.asarray(init_conv))
        np.testing.assert_array_equal(np.asarray(rec_zeros), np.asarray(init_rec))


if __name__ == "__main__":
    unittest.main()
