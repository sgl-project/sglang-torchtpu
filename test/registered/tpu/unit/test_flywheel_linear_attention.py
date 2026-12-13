"""flywheel-tpu's fused Conv1D + GDN kernel against the in-tree Pallas kernel.

Both kernels get the operands TpuGDNAttnBackend passes (bf16 qkv/b/a and conv
weights, fp32 state pools, slot 0 the null block) on ragged batches: fresh
prefill, decode, decodes mixed with extends from cached state, and padding
rows. Outputs and updated state rows must agree.
"""

import unittest

from sglang.test.ci.ci_register import register_tpu_ci
from sglang.test.test_utils import CustomTestCase

register_tpu_ci(est_time=120, suite="stage-a-test-tpu-unit", chips=1)


def _has_jax_tpu() -> bool:
    try:
        import jax

        return any("TPU" in d.device_kind for d in jax.devices())
    except Exception:
        return False


def _has_flywheel() -> bool:
    try:
        import flywheel_tpu.linear_attention  # noqa: F401
    except ImportError:
        return False
    return True


if _has_jax_tpu():
    import jax
    import jax.numpy as jnp
    import numpy as np

KERNEL_SIZE = 4
HEAD_DIM = 128
NUM_SLOTS = 9
PAD_TOKENS = 24


@unittest.skipUnless(_has_jax_tpu() and _has_flywheel(), "needs a TPU and flywheel-tpu")
class TestFlywheelLinearAttention(CustomTestCase):
    def _run_both(self, *, n_kq, n_v, q_lens, ctx_lens, num_decode, seed=0):
        from flywheel_tpu.linear_attention import fused_conv1d_gdn

        from sglang_tpu.attention.pallas.gdn import fused_conv1d_gdn as intree_kernel
        from sglang_tpu.attention.pallas.gdn.config import AttentionMode

        num_seqs = len(q_lens)
        dim = (2 * n_kq + n_v) * HEAD_DIM
        num_tokens = sum(q_lens) + PAD_TOKENS
        keys = iter(jax.random.split(jax.random.key(seed), 10))

        def normal(shape, dtype, scale=1.0):
            return (scale * jax.random.normal(next(keys), shape)).astype(dtype)

        qkv = normal((num_tokens, dim), jnp.bfloat16)
        b = normal((num_tokens, n_v), jnp.bfloat16)
        a = normal((num_tokens, n_v), jnp.bfloat16)
        conv_weight = normal((dim, 1, KERNEL_SIZE), jnp.bfloat16, 0.5)
        a_log = normal((n_v,), jnp.float32)
        dt_bias = normal((n_v,), jnp.float32)
        # Cached state for continuing sequences; the null slot stays zero.
        conv_state = normal((NUM_SLOTS, KERNEL_SIZE - 1, 1, dim), jnp.float32)
        rec_state = normal((NUM_SLOTS, n_v, HEAD_DIM, HEAD_DIM), jnp.float32, 0.1)
        conv_state = conv_state.at[0].set(0)
        rec_state = rec_state.at[0].set(0)

        query_start_loc = jnp.asarray(np.cumsum([0, *q_lens]), jnp.int32)
        state_indices = jnp.arange(1, num_seqs + 1, dtype=jnp.int32)
        distribution = jnp.asarray([num_decode, num_decode, num_seqs], jnp.int32)
        seq_lens = jnp.asarray([q + c for q, c in zip(q_lens, ctx_lens)], jnp.int32)
        common = dict(
            n_kq=n_kq, n_v=n_v, d_k=HEAD_DIM, d_v=HEAD_DIM, kernel_size=KERNEL_SIZE
        )
        operands = (
            qkv,
            b,
            a,
            conv_state,
            rec_state,
            conv_weight,
            None,
            a_log,
            dt_bias,
            query_start_loc,
            state_indices,
            distribution,
            seq_lens,
        )

        def fresh(i, x):
            # The kernels donate both state pools.
            return jnp.array(x, copy=True) if i in (3, 4) else x

        intree_operands = [fresh(i, x) for i, x in enumerate(operands)]
        (want_conv, want_rec), want_out = intree_kernel(
            *intree_operands,
            attention_mode=AttentionMode.GDN,
            **common,
        )
        (got_conv, got_rec), got_out = fused_conv1d_gdn(
            *[fresh(i, x) for i, x in enumerate(operands)], state_indices, **common
        )

        live = slice(1, num_seqs + 1)
        real = sum(q_lens)
        np.testing.assert_allclose(
            np.asarray(got_out[:real], np.float32).reshape(real, -1),
            np.asarray(want_out[:real], np.float32).reshape(real, -1),
            rtol=2e-2,
            atol=2e-2,
        )
        np.testing.assert_allclose(
            np.asarray(got_conv[live]),
            np.asarray(want_conv[live]),
            rtol=1e-5,
            atol=1e-5,
        )
        np.testing.assert_allclose(
            np.asarray(got_rec[live]), np.asarray(want_rec[live]), rtol=2e-2, atol=2e-2
        )
        # Slots outside the batch are untouched.
        np.testing.assert_array_equal(
            np.asarray(got_rec[num_seqs + 1 :]), np.asarray(rec_state[num_seqs + 1 :])
        )

    def test_fresh_prefill(self):
        self._run_both(n_kq=16, n_v=32, q_lens=[300, 77], ctx_lens=[0, 0], num_decode=0)

    def test_decode(self):
        self._run_both(
            n_kq=16,
            n_v=32,
            q_lens=[1] * 6,
            ctx_lens=[40, 7, 1, 300, 2, 99],
            num_decode=6,
        )

    def test_decode_mixed_with_extend(self):
        self._run_both(
            n_kq=16,
            n_v=32,
            q_lens=[1, 1, 130, 5],
            ctx_lens=[12, 64, 200, 0],
            num_decode=2,
        )

    def test_equal_heads(self):
        # Qwen3.5-0.8B / 2B: as many value heads as key heads.
        self._run_both(
            n_kq=16, n_v=16, q_lens=[1, 1, 64], ctx_lens=[3, 9, 70], num_decode=2
        )

    def test_tp_sharded_heads(self):
        # Qwen3.5-35B-A3B at TP4.
        self._run_both(n_kq=4, n_v=8, q_lens=[1, 200], ctx_lens=[30, 0], num_decode=1)


if __name__ == "__main__":
    unittest.main()
