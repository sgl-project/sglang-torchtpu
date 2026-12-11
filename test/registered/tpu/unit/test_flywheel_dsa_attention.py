"""The flywheel DSA backend's JAX step against a NumPy reference.

``flywheel_dsa_attention`` gets the operands ``TpuFlywheelDsaAttnBackend``
passes: flywheel's split fp8 latent cache, RPA v3's rectangular page table,
the indexer's top-k rows (positions within the request, ``-1`` unused) and a
padded batch whose padding rows carry stale kv_lens and point at a live
request's page. Each token's output must match MQA attention over the
latents its row chose, and the cache must hold every request's latents.
"""

import unittest

from sglang.test.ci.ci_register import register_tpu_ci
from sglang.test.test_utils import CustomTestCase

register_tpu_ci(est_time=180, suite="stage-a-test-tpu-unit", chips=1)


def _has_jax_tpu() -> bool:
    try:
        import jax

        return any("TPU" in d.device_kind for d in jax.devices())
    except Exception:
        return False


def _has_flywheel_dsa() -> bool:
    try:
        import flywheel_tpu.sparse_attention.dsa.attention  # noqa: F401
    except ImportError:
        return False
    return True


if _has_jax_tpu():
    import jax.numpy as jnp
    import numpy as np

LATENT = 512
ROPE = 64
PAGE_SIZE = 128
SM_SCALE = 256**-0.5
KV_SCALE = 0.5
NUM_PAD_ROWS = 2


def _fp8_values(x):
    """x as the fp8 cache stores it (scaled by KV_SCALE), in f32."""
    q = jnp.asarray(x / KV_SCALE).astype(jnp.float8_e4m3fn)
    return np.asarray(q.astype(jnp.float32)) * KV_SCALE


def _topk_row(rng, *, position, top_k, short):
    """A row as the indexer returns it: every key when there are at most
    top_k, else top_k of them (``short`` of those left -1, as the pooled
    indexer leaves its unused tail)."""
    row = np.full(top_k, -1, np.int32)
    if position + 1 <= top_k:
        row[: position + 1] = rng.permutation(position + 1)
    else:
        picked = rng.choice(position + 1, top_k - short, replace=False)
        row[: len(picked)] = picked
    return row


@unittest.skipUnless(
    _has_jax_tpu() and _has_flywheel_dsa(), "needs a TPU and flywheel-tpu"
)
class TestFlywheelDsaAttention(CustomTestCase):
    def _run(self, *, lens, num_heads, top_k, is_decode, zero_rope=False, seed=0):
        from flywheel_tpu.sparse_attention.dsa.cache_write import (
            dsa_cache_shapes,
            dsa_cache_write,
        )

        from sglang_tpu.attention_flywheel_dsa import flywheel_dsa_attention

        rng = np.random.default_rng(seed)
        live = len(lens)
        num_seqs = live + NUM_PAD_ROWS
        pages = [-(-kv // PAGE_SIZE) for _, kv in lens]
        pages_per_seq = max(pages)
        num_pages = sum(pages) + 4
        pool = rng.permutation(num_pages).astype(np.int32)
        page_indices = np.zeros((num_seqs, pages_per_seq), np.int32)
        cursor = 0
        for i, p in enumerate(pages):
            page_indices[i, :p] = pool[cursor : cursor + p]
            page_indices[i, p:] = pool[cursor + p - 1]
            cursor += p
        page_indices[live:] = page_indices[0]

        kv_c = [_fp8_values(rng.standard_normal((kv, LATENT))) for _, kv in lens]
        k_pe = [
            np.zeros((kv, ROPE), np.float32)
            if zero_rope
            else _fp8_values(rng.standard_normal((kv, ROPE)))
            for _, kv in lens
        ]
        nope_shape, rope_shape = dsa_cache_shapes(num_pages, PAGE_SIZE)
        nope_cache = jnp.zeros(nope_shape, jnp.int32)
        rope_cache = jnp.zeros(rope_shape, jnp.int32)
        block_table = jnp.asarray(page_indices)

        def fp8(x):
            return jnp.asarray(x / KV_SCALE).astype(jnp.float8_e4m3fn)

        # The prefixes, written by flywheel's own writer.
        prefix = [kv - q for q, kv in lens]
        if any(prefix):
            cu = np.concatenate([[0], np.cumsum(prefix + [0] * NUM_PAD_ROWS)])
            nope_cache, rope_cache = dsa_cache_write(
                fp8(np.concatenate([c[:n] for c, n in zip(kv_c, prefix)])),
                fp8(np.concatenate([r[:n] for r, n in zip(k_pe, prefix)])),
                nope_cache,
                rope_cache,
                jnp.asarray(cu, jnp.int32),
                jnp.asarray(prefix + [0] * NUM_PAD_ROWS, jnp.int32),
                block_table,
            )

        q_nope, q_pe, rows, want = [], [], [], []
        for i, (q_len, kv_len) in enumerate(lens):
            qn = rng.standard_normal((q_len, num_heads, LATENT))
            qp = (
                np.zeros((q_len, num_heads, ROPE))
                if zero_rope
                else rng.standard_normal((q_len, num_heads, ROPE))
            )
            qn = np.asarray(jnp.asarray(qn, jnp.bfloat16), np.float32)
            qp = np.asarray(jnp.asarray(qp, jnp.bfloat16), np.float32)
            q_nope.append(qn)
            q_pe.append(qp)
            for t in range(q_len):
                pos = kv_len - q_len + t
                row = _topk_row(rng, position=pos, top_k=top_k, short=t % 3)
                rows.append(row)
                keys = row[row >= 0]
                scores = (qn[t] @ kv_c[i][keys].T + qp[t] @ k_pe[i][keys].T) * SM_SCALE
                probs = np.exp(scores - scores.max(-1, keepdims=True))
                want.append((probs / probs.sum(-1, keepdims=True)) @ kv_c[i][keys])

        kv_lens = np.array([kv for _, kv in lens] + [7] * NUM_PAD_ROWS, np.int32)
        q_lens = [q for q, _ in lens] + [0] * NUM_PAD_ROWS
        cu_q_lens = np.concatenate([[0], np.cumsum(q_lens)]).astype(np.int32)
        real = int(cu_q_lens[live])
        num_tokens = num_seqs if is_decode else real + 5

        def tokens(parts, width, fill=1.0):
            # Padding tokens are ones, so a stray padding-row write shows.
            x = np.concatenate(parts)
            return np.concatenate(
                [x, np.full((num_tokens - len(x), *width), fill, x.dtype)]
            )

        out, got_nope, got_rope = flywheel_dsa_attention(
            jnp.asarray(tokens(q_nope, (num_heads, LATENT)), jnp.bfloat16),
            jnp.asarray(tokens(q_pe, (num_heads, ROPE)), jnp.bfloat16),
            fp8(tokens([c[kv - q :] for c, (q, kv) in zip(kv_c, lens)], (LATENT,))),
            fp8(tokens([r[kv - q :] for r, (q, kv) in zip(k_pe, lens)], (ROPE,))),
            nope_cache,
            rope_cache,
            jnp.asarray(kv_lens),
            jnp.asarray(page_indices.reshape(-1)),
            jnp.asarray(cu_q_lens),
            jnp.asarray([live, live, live] if is_decode else [0, 0, live], jnp.int32),
            jnp.asarray(tokens([np.stack(rows)], (top_k,), fill=-1)),
            sm_scale=SM_SCALE,
            kv_scale=KV_SCALE,
        )

        np.testing.assert_allclose(
            np.asarray(out[:real], np.float32), np.stack(want), atol=6e-2, rtol=6e-2
        )
        # The caches must equal a write of every request's whole latents.
        full_nope, full_rope = dsa_cache_write(
            fp8(np.concatenate(kv_c)),
            fp8(np.concatenate(k_pe)),
            jnp.zeros(nope_shape, jnp.int32),
            jnp.zeros(rope_shape, jnp.int32),
            jnp.asarray(
                np.concatenate(
                    [[0], np.cumsum(kv_lens[:live].tolist() + [0] * NUM_PAD_ROWS)]
                ),
                jnp.int32,
            ),
            jnp.asarray(kv_lens[:live].tolist() + [0] * NUM_PAD_ROWS, jnp.int32),
            block_table,
        )
        np.testing.assert_array_equal(np.asarray(got_nope), np.asarray(full_nope))
        np.testing.assert_array_equal(np.asarray(got_rope), np.asarray(full_rope))

    def test_decode(self):
        lens = [(1, 1), (1, 129), (1, 300), (1, 1000)]
        self._run(lens=lens, num_heads=16, top_k=256, is_decode=True)

    def test_prefill_with_prefix(self):
        lens = [(300, 300), (1, 129), (77, 400), (128, 256)]
        self._run(lens=lens, num_heads=16, top_k=256, is_decode=False)

    def test_long_prefill_masked_dense(self):
        # Long enough that flywheel routes it to masked-dense attention.
        self._run(lens=[(2048, 2048)], num_heads=16, top_k=256, is_decode=False)

    def test_glm_5_3_flash_rank_shape(self):
        # GLM-5.3-Flash at TP8 (its TPU7x recipe): 8 heads, no rope, the pooled
        # indexer's 2048 + 3 positions padded to 2176 slots.
        lens = [(600, 2500), (1, 2300), (1, 40)]
        self._run(lens=lens, num_heads=8, top_k=2176, is_decode=False, zero_rope=True)

    def test_glm_5_3_flash_rank_shape_decode(self):
        lens = [(1, 2500), (1, 2049), (1, 40)]
        self._run(lens=lens, num_heads=8, top_k=2176, is_decode=True, zero_rope=True)


if __name__ == "__main__":
    unittest.main()
