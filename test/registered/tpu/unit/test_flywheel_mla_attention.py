"""The flywheel MLA backend's JAX step against a NumPy reference.

``flywheel_mla_attention`` gets the operands ``TpuFlywheelMlaAttnBackend``
passes: the MLA v2 latent cache, RPA v3's rectangular page table and a
padded batch whose padding rows carry stale kv_lens and point at a live
request's page. The output must match MQA attention over each request's
logical latents, and the cache must hold every request's latents with the
padding rows' pages untouched.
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
        import flywheel_tpu.softmax_attention.mla.decode  # noqa: F401
    except ImportError:
        return False
    return True


if _has_jax_tpu():
    import jax.numpy as jnp
    import numpy as np

LATENT = 512
ROPE = 64
ROW = 640
PAGE_SIZE = 128
SM_SCALE = 192**-0.5
NUM_PAD_ROWS = 2


@unittest.skipUnless(_has_jax_tpu() and _has_flywheel(), "needs a TPU and flywheel-tpu")
class TestFlywheelMlaAttention(CustomTestCase):
    def _run(self, *, lens, num_heads, is_decode, fp8=False, seed=0):
        from sglang_tpu.attention_flywheel_mla import flywheel_mla_attention

        rng = np.random.default_rng(seed)
        cache_dtype = jnp.float8_e4m3fn if fp8 else jnp.bfloat16
        packing = 4 if fp8 else 2
        kv_scale = 0.5 if fp8 else None
        live = len(lens)
        num_seqs = live + NUM_PAD_ROWS
        pages = [-(-kv // PAGE_SIZE) for _, kv in lens]
        pages_per_seq = max(pages)
        num_pages = sum(pages) + 4
        pool = rng.permutation(num_pages).astype(np.int32)

        def as_cache(x):
            # The values the cache stores, in f32.
            x = jnp.asarray(x / (kv_scale or 1.0)).astype(cache_dtype)
            return np.asarray(x.astype(jnp.float32)) * (kv_scale or 1.0)

        cache = np.zeros((num_pages, PAGE_SIZE, ROW), np.float32)
        page_indices = np.zeros((num_seqs, pages_per_seq), np.int32)
        q_nope, q_pe, new_c, new_pe, want = [], [], [], [], []
        cursor = 0
        for i, (q_len, kv_len) in enumerate(lens):
            own = pool[cursor : cursor + pages[i]]
            cursor += pages[i]
            page_indices[i, : pages[i]] = own
            page_indices[i, pages[i] :] = own[-1]
            kv_c = as_cache(rng.standard_normal((kv_len, LATENT)))
            k_pe = as_cache(rng.standard_normal((kv_len, ROPE)))
            for t in range(kv_len - q_len):
                cache[own[t // PAGE_SIZE], t % PAGE_SIZE, :LATENT] = kv_c[t]
                cache[own[t // PAGE_SIZE], t % PAGE_SIZE, LATENT : LATENT + ROPE] = (
                    k_pe[t]
                )
            qn = rng.standard_normal((q_len, num_heads, LATENT)).astype(np.float32)
            qp = rng.standard_normal((q_len, num_heads, ROPE)).astype(np.float32)
            qn = np.asarray(jnp.asarray(qn, jnp.bfloat16), np.float32)
            qp = np.asarray(jnp.asarray(qp, jnp.bfloat16), np.float32)
            q_nope.append(qn)
            q_pe.append(qp)
            new_c.append(kv_c[kv_len - q_len :])
            new_pe.append(k_pe[kv_len - q_len :])
            scores = (qn @ kv_c.T + qp @ k_pe.T) * SM_SCALE  # [q, H, kv]
            pos = kv_len - q_len + np.arange(q_len)[:, None, None]
            scores = np.where(np.arange(kv_len) <= pos, scores, -np.inf)
            probs = np.exp(scores - scores.max(-1, keepdims=True))
            want.append((probs / probs.sum(-1, keepdims=True)) @ kv_c)
        # Padding rows: stale kv_lens, pages of request 0.
        page_indices[live:] = page_indices[0]
        kv_lens = np.array([kv for _, kv in lens] + [7] * NUM_PAD_ROWS, np.int32)
        q_lens = [q for q, _ in lens] + [0] * NUM_PAD_ROWS
        cu_q_lens = np.concatenate([[0], np.cumsum(q_lens)]).astype(np.int32)
        num_tokens = num_seqs if is_decode else int(cu_q_lens[-1]) + 5

        def tokens(parts, width):
            # Padding tokens are ones, so a stray padding-row append shows.
            x = np.concatenate(parts)
            return np.concatenate([x, np.ones((num_tokens - len(x), *width))])

        ql_nope = tokens(q_nope, (num_heads, LATENT))
        ql_pe = tokens(q_pe, (num_heads, ROPE))
        kv_c_new = tokens(new_c, (LATENT,))
        k_pe_new = tokens(new_pe, (ROPE,))

        def to_cache_dtype(x):
            return jnp.asarray(x / (kv_scale or 1.0)).astype(cache_dtype)

        out, got_cache = flywheel_mla_attention(
            jnp.asarray(ql_nope, jnp.bfloat16),
            jnp.asarray(ql_pe, jnp.bfloat16),
            to_cache_dtype(kv_c_new),
            to_cache_dtype(k_pe_new),
            to_cache_dtype(cache).reshape(
                num_pages, PAGE_SIZE // packing, packing, ROW
            ),
            jnp.asarray(kv_lens),
            jnp.asarray(page_indices.reshape(-1)),
            jnp.asarray(cu_q_lens),
            jnp.asarray([live, live, live] if is_decode else [0, 0, live], jnp.int32),
            sm_scale=SM_SCALE,
            kv_scale=kv_scale,
            is_decode=is_decode,
        )

        real = int(cu_q_lens[live])
        tol = 6e-2 if fp8 else 3e-2
        np.testing.assert_allclose(
            np.asarray(out[:real], np.float32), np.concatenate(want), atol=tol, rtol=tol
        )
        got = np.asarray(got_cache.astype(jnp.float32)).reshape(cache.shape)
        got = got * (kv_scale or 1.0)
        for i, (q_len, kv_len) in enumerate(lens):
            for j, t in enumerate(range(kv_len - q_len, kv_len)):
                slot = page_indices[i, t // PAGE_SIZE], t % PAGE_SIZE
                cache[slot][:LATENT] = new_c[i][j]
                cache[slot][LATENT : LATENT + ROPE] = new_pe[i][j]
        # Every page: the new latents written, nothing else changed.
        np.testing.assert_array_equal(
            got[..., : LATENT + ROPE], cache[..., : LATENT + ROPE]
        )

    def test_decode(self):
        lens = [(1, 1), (1, 127), (1, 128), (1, 129), (1, 1000)]
        self._run(lens=lens, num_heads=16, is_decode=True)

    def test_decode_fp8(self):
        lens = [(1, 5), (1, 300), (1, 256)]
        self._run(lens=lens, num_heads=16, is_decode=True, fp8=True)

    def test_prefill_with_prefix(self):
        lens = [(300, 300), (1, 129), (77, 400), (128, 256)]
        self._run(lens=lens, num_heads=16, is_decode=False)

    def test_prefill_fp8(self):
        lens = [(200, 200), (64, 500)]
        self._run(lens=lens, num_heads=16, is_decode=False, fp8=True)

    def test_prefill_more_heads(self):
        lens = [(100, 100), (50, 180)]
        self._run(lens=lens, num_heads=128, is_decode=False)


if __name__ == "__main__":
    unittest.main()
