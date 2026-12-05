# SPDX-License-Identifier: Apache-2.0
"""The gathered sparse MLA DCP prefill against the unsharded step.

SGLANG_TPU_DCP_GATHERED_PREFILL (sglang_tpu/dcp_gathered_prefill.py): an
extend stores the latents each rank owns in its stripes and reads the pages of
the whole stripe page table back (``store_sparse_mla_kv_dcp_and_gather``);
the group's pages put together into an unsharded cache feed the unsharded
``sparse_mla_attention_fused`` with each rank's own query heads. Simulates a
group of ``_DCP`` ranks on one chip and checks:

* the stripes hold exactly what ``sparse_mla_attention_dcp`` (#2350's
  prefill) writes for the same step;
* the gathered step's output equals the unsharded step's, for the page-major
  (zero-padded all-reduce) and the rank-major (DMA all-gather) assembly, at a
  test-sized and a serving-sized page table (138 widened pages per row, as
  Kimi-K3.1 at 139264 tokens and DCP8), with a padded token bucket and a
  padding sequence slot, a sequence shorter than one widened page, and a
  second chunk over the cached prefix;
* (several chips) the DCP-group all-gather puts every byte at its sender's
  DCP rank for several groups on the mesh, 8- and 16-bit, with a partial last
  chunk.

The CPU side (dense page table, assembly over a threaded group, the backend's
routing): test/registered/unit/hardware_backend/tpu/test_sparse_mla_dcp.py.

Usage:
    python test/registered/tpu/unit/test_sparse_mla_dcp_gathered_prefill.py
"""

import os
import sys

from sglang.test.ci.ci_register import register_tpu_ci

register_tpu_ci(est_time=240, suite="stage-a-test-tpu-unit", chips=4)

# Standalone raw-JAX kernel test, not a TorchTPU runtime process: select the
# physical backend before the first JAX import below.
assert "jax" not in sys.modules
os.environ["JAX_PLATFORMS"] = "tpu"

import unittest

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np

from sglang.test.test_utils import CustomTestCase
from sglang_tpu.attention.pallas.mla_sparse_dcp import sparse_mla_attention_dcp
from sglang_tpu.attention.pallas.mla_sparse_dcp_gather import (
    store_sparse_mla_kv_dcp_and_gather,
)
from sglang_tpu.attention.pallas.mla_sparse_fused import (
    NOPE_DIM,
    ROPE_DIM,
    sparse_mla_attention_fused,
)
from sglang_tpu.dcp_gathered_prefill import dense_page_indices

_DCP = 4
_PAGE = 128
_TOPK = 2048
_HEADS = 16  # the DCP group's query heads; each rank attends _HEADS // _DCP
_SM_SCALE = float(256**-0.5)
_FP8 = ml_dtypes.float8_e4m3fn
# Sequences longer than top-k plus shorter ones; the last is shorter than one
# widened page (page_size * dcp): ranks 2 and 3 own none of its first chunk.
_SEQ_LENS = (2900, 2304, 700, 200)
_TOKENS = 8192  # padded prefill bucket
_CHUNK = 256  # a second prefill chunk per sequence
# A padding sequence slot (length 0) after the real ones, as a padded batch
# bucket has: distribution[2] counts only the real ones.
_SLOTS = len(_SEQ_LENS) + 1
# Widened pages per row of the stripe table: test-sized, and serving-sized
# (Kimi-K3.1, 139264 tokens at page_size 128 and DCP8: 136, rounded up).
_PAGES_PER_SEQ = 40
_SERVING_PAGES_PER_SEQ = 138
# Own heads vs the all-head call (see _check).
_MAX_ABS_DIFF = 0.02
_MEAN_ABS_DIFF = 0.001


def _cdiv(a: int, b: int) -> int:
    return -(-a // b)


class _Layout:
    """Page tables of the unsharded caches and of the DCP stripes.

    The stripe table maps each widened page (page_size * dcp positions) of a
    row to one page id, the same on every rank; unused slots and the padding
    slot name page 0, as an unfilled request-to-token row does.
    """

    def __init__(self, rng, pages_per_seq: int):
        max_len = max(_SEQ_LENS) + _CHUNK
        self.ref_pages_per_seq = _cdiv(max_len, _PAGE)
        self.ref_pages = rng.permutation(_SLOTS * self.ref_pages_per_seq).astype(
            np.int32
        )
        self.ref_num_pages = len(self.ref_pages)
        need = [_cdiv(n + _CHUNK, _PAGE * _DCP) for n in _SEQ_LENS]
        self.shard_pages = sum(need) + 1
        ids = rng.permutation(np.arange(1, self.shard_pages))
        stripe = np.zeros((_SLOTS, pages_per_seq), np.int32)
        offset = 0
        for seq, n in enumerate(need):
            stripe[seq, :n] = ids[offset : offset + n]
            offset += n
        self.pages_per_seq = pages_per_seq
        self.stripe = jnp.asarray(stripe.reshape(-1))


def _metadata(q_lens, prefix_lens):
    """(kv_lens, cu_q_lens, distribution) of an MLA extend over ``_SLOTS``
    slots, the last a padding slot."""
    q_lens = list(q_lens) + [0]
    kv = [p + q for p, q in zip(list(prefix_lens) + [0], q_lens)]
    cu = np.zeros(_SLOTS + 1, np.int32)
    cu[1:] = np.cumsum(q_lens)
    return (
        jnp.asarray(np.asarray(kv, np.int32)),
        jnp.asarray(cu),
        jnp.asarray(np.array([0, 0, len(_SEQ_LENS)], np.int32)),
    )


def _inputs(rng, num_tokens):
    def bf16(*shape):
        return jnp.asarray(rng.standard_normal(shape, np.float32), jnp.bfloat16)

    def fp8(*shape):
        return jnp.asarray(rng.standard_normal(shape, np.float32).astype(_FP8))

    return dict(
        ql_nope=bf16(num_tokens, _HEADS, NOPE_DIM),
        q_pe=bf16(num_tokens, _HEADS, ROPE_DIM),
        new_kv_c=fp8(num_tokens, NOPE_DIM),
        new_k_pe=fp8(num_tokens, ROPE_DIM),
    )


def _topk_rows(rng, q_lens, prefix_lens, num_tokens) -> jax.Array:
    """i32[num_tokens, _TOPK]: for each real token at position p of its row,
    up to _TOPK distinct positions in [0, p], valid ones first, -1 after."""
    rows = np.full((num_tokens, _TOPK), -1, np.int32)
    t = 0
    for q, prefix in zip(q_lens, prefix_lens):
        for i in range(q):
            p = prefix + i
            picked = (
                np.arange(p + 1)
                if p + 1 <= _TOPK
                else np.sort(rng.choice(p + 1, _TOPK, replace=False))
            )
            rows[t, : len(picked)] = picked
            t += 1
    return jnp.asarray(rows)


def _nope_cache(num_pages):
    return jnp.zeros((num_pages, _PAGE, 4, 128), jnp.uint8)


def _rope_cache(num_pages):
    return jnp.zeros((num_pages, _PAGE // 4, 4, 128), jnp.uint8)


def _rank(r: int) -> jax.Array:
    return jnp.asarray([r], jnp.int32)


def _assemble(rank_pages, *, rank_major: bool) -> jax.Array:
    """``assemble_dense_pages`` for simulated ranks: page-major (dense page
    ``g * dcp + r`` is rank r's ``rank_pages[r][g]``, the all-reduce), or
    rank-major (``r * G + g``, the DMA all-gather)."""
    stacked = np.stack([np.asarray(p) for p in rank_pages], axis=0 if rank_major else 1)
    return jnp.asarray(stacked.reshape(-1, *stacked.shape[2:]))


def _dense_table(pages_per_seq: int, *, rank_major: bool) -> jax.Array:
    table = dense_page_indices(
        num_seqs=_SLOTS,
        pages_per_seq=pages_per_seq,
        dcp=_DCP,
        rank_major=rank_major,
        device="cpu",
    )
    return jnp.asarray(table.numpy())


@unittest.skipUnless(
    any(d.platform == "tpu" for d in jax.devices()), "needs a TPU device"
)
class TestSparseMlaDcpGatheredPrefill(CustomTestCase):
    """A first prefill chunk from empty caches and a second over the cached
    prefix, as the server runs them under SGLANG_TPU_DCP_GATHERED_PREFILL,
    against the unsharded server."""

    def _step_reference(self, x, meta, rows, pages, nope, rope):
        kv_lens, cu, dist = meta
        return sparse_mla_attention_fused(
            x["ql_nope"], x["q_pe"], x["new_kv_c"], x["new_k_pe"], nope, rope,
            kv_lens, pages, cu, dist, rows, sm_scale=_SM_SCALE, k_scale=1.0,
        )  # fmt: skip

    def _step_gathered(self, x, meta, rows, layout, stripes, *, rank_major):
        """Per rank: store + read back; then the group's assembly and the
        unsharded op with each rank's own heads. Returns the output of every
        head at once over the gathered cache, the ranks' own-head outputs side
        by side, and the updated stripes."""
        kv_lens, cu, dist = meta
        new_stripes, nope_pages, rope_pages = [], [], []
        for r in range(_DCP):
            n_pages, r_pages, nope, rope = store_sparse_mla_kv_dcp_and_gather(
                x["new_kv_c"], x["new_k_pe"], *stripes[r], kv_lens, layout.stripe,
                cu, dist, _rank(r), layout.stripe, dcp_size=_DCP,
            )  # fmt: skip
            new_stripes.append((nope, rope))
            nope_pages.append(n_pages)
            rope_pages.append(r_pages)
        dense_nope = _assemble(nope_pages, rank_major=rank_major)
        dense_rope = _assemble(rope_pages, rank_major=rank_major)
        table = _dense_table(layout.pages_per_seq, rank_major=rank_major)
        # Every head at once: the same op over the same keys and rows as the
        # unsharded step, so its output must match bit for bit.
        full, _, _ = sparse_mla_attention_fused(
            x["ql_nope"], x["q_pe"], x["new_kv_c"], x["new_k_pe"],
            jnp.copy(dense_nope), jnp.copy(dense_rope), kv_lens, table, cu, dist,
            rows, sm_scale=_SM_SCALE, k_scale=1.0,
        )  # fmt: skip
        heads = _HEADS // _DCP
        outs = []
        for r in range(_DCP):
            own = slice(r * heads, (r + 1) * heads)
            # The op donates its caches; each rank works on its own copy.
            out, _, _ = sparse_mla_attention_fused(
                x["ql_nope"][:, own], x["q_pe"][:, own], x["new_kv_c"],
                x["new_k_pe"], jnp.copy(dense_nope), jnp.copy(dense_rope),
                kv_lens, table, cu, dist, rows, sm_scale=_SM_SCALE, k_scale=1.0,
            )  # fmt: skip
            outs.append(np.asarray(out, np.float32))
        return (
            np.asarray(full, np.float32),
            np.concatenate(outs, axis=1),
            new_stripes,
        )

    def _check(self, *, rank_major: bool, pages_per_seq: int = _PAGES_PER_SEQ):
        rng = np.random.default_rng(0)
        layout = _Layout(rng, pages_per_seq)
        ref_pages = jnp.asarray(layout.ref_pages)
        ref_caches = (
            _nope_cache(layout.ref_num_pages),
            _rope_cache(layout.ref_num_pages),
        )
        stripes = [
            (_nope_cache(layout.shard_pages), _rope_cache(layout.shard_pages))
            for _ in range(_DCP)
        ]
        chunks = (
            (_TOKENS, list(_SEQ_LENS), [0] * len(_SEQ_LENS)),
            (_CHUNK * len(_SEQ_LENS), [_CHUNK] * len(_SEQ_LENS), list(_SEQ_LENS)),
        )
        for step, (tokens, q_lens, prefix) in enumerate(chunks):
            with self.subTest(chunk=step):
                x = _inputs(rng, tokens)
                meta = _metadata(q_lens, prefix)
                rows = _topk_rows(rng, q_lens, prefix, tokens)
                want, *ref_caches = self._step_reference(
                    x, meta, rows, ref_pages, *ref_caches
                )
                full, own, stripes = self._step_gathered(
                    x, meta, rows, layout, stripes, rank_major=rank_major
                )
                real = sum(q_lens)
                want = np.asarray(want, np.float32)[:real]
                np.testing.assert_array_equal(full[:real], want)
                # Each rank's own heads: a narrower call may tile the heads
                # differently, so only to bf16 rounding.
                self.assertTrue(np.isfinite(own[:real]).all())
                diff = np.abs(own[:real] - want)
                self.assertLess(float(diff.max()), _MAX_ABS_DIFF)
                self.assertLess(float(diff.mean()), _MEAN_ABS_DIFF)

    def test_page_major_assembly(self):
        self._check(rank_major=False)

    def test_rank_major_assembly(self):
        self._check(rank_major=True)

    def test_serving_sized_page_table(self):
        # The gather reads every slot of the table: the dense ids reach far
        # past the live pages.
        for rank_major in (False, True):
            with self.subTest(rank_major=rank_major):
                self._check(rank_major=rank_major, pages_per_seq=_SERVING_PAGES_PER_SEQ)

    def test_stripes_match_the_sharded_prefill(self):
        """The store writes the stripes #2350's sparse_mla_attention_dcp
        writes, so decode after a gathered prefill reads the same cache."""
        rng = np.random.default_rng(1)
        layout = _Layout(rng, _PAGES_PER_SEQ)
        x = _inputs(rng, _TOKENS)
        q_lens = list(_SEQ_LENS)
        prefix = [0] * len(_SEQ_LENS)
        kv_lens, cu, dist = _metadata(q_lens, prefix)
        rows = _topk_rows(rng, q_lens, prefix, _TOKENS)
        for r in range(_DCP):
            with self.subTest(rank=r):
                _, _, nope, rope = store_sparse_mla_kv_dcp_and_gather(
                    x["new_kv_c"], x["new_k_pe"], _nope_cache(layout.shard_pages),
                    _rope_cache(layout.shard_pages), kv_lens, layout.stripe, cu,
                    dist, _rank(r), layout.stripe, dcp_size=_DCP,
                )  # fmt: skip
                _, _, want_nope, want_rope = sparse_mla_attention_dcp(
                    x["ql_nope"], x["q_pe"], x["new_kv_c"], x["new_k_pe"],
                    _nope_cache(layout.shard_pages),
                    _rope_cache(layout.shard_pages), kv_lens, layout.stripe, cu,
                    dist, rows, _rank(r), sm_scale=_SM_SCALE, k_scale=1.0,
                    dcp_size=_DCP,
                )  # fmt: skip
                np.testing.assert_array_equal(np.asarray(nope), np.asarray(want_nope))
                np.testing.assert_array_equal(np.asarray(rope), np.asarray(want_rope))


@unittest.skipUnless(
    sum(d.platform == "tpu" for d in jax.devices()) >= 2, "needs several TPU chips"
)
class TestDcpGroupAllGather(CustomTestCase):
    """SGLANG_TPU_DCP_PREFILL_ALL_GATHER moves the gathered prefill history
    with this kernel in chunks through VMEM; every byte must land in the slot
    of the DCP rank the caller passes, for several DCP groups on the mesh,
    across several chunks and a partial last one, for 8- and 16-bit pages."""

    def _check(self, *, group: int, dtype, rows: int):
        from jax.sharding import Mesh
        from jax.sharding import PartitionSpec as P

        from sglang_tpu.kernels.dcp_group_all_gather import dcp_group_all_gather

        devices = jax.devices()
        world = len(devices)
        rng = np.random.default_rng(5)
        x = rng.integers(0, 113, size=(world, rows, 128)).astype(dtype)
        # DCP rank != mesh position: the slot must follow the rank argument.
        ranks = np.array([(d % group + 3) % group for d in range(world)], np.int32)
        mesh = Mesh(np.array(devices), ("model",))
        fn = jax.jit(
            jax.shard_map(
                lambda a, r: dcp_group_all_gather(a[0], r, group_size=group)[None],
                mesh=mesh,
                in_specs=(P("model"), P("model")),
                out_specs=P("model"),
                check_vma=False,
            )
        )
        got = np.asarray(fn(jnp.asarray(x), jnp.asarray(ranks)))
        for d in range(world):
            first = d - d % group
            want = np.empty((group, rows, 128), x.dtype)
            want[ranks[first : first + group]] = x[first : first + group]
            np.testing.assert_array_equal(got[d], want, f"device {d}")

    def test_gather_equals_stack_by_dcp_rank(self):
        from sglang_tpu.kernels.dcp_group_all_gather import chunk_rows

        world = len(jax.devices())
        for group in sorted({world, world // 2} - {0, 1}):
            for dtype, size in ((np.uint8, 1), (jnp.bfloat16, 2)):
                rows = 2 * chunk_rows(size) + 3616  # three chunks, the last partial
                with self.subTest(group=group, dtype=np.dtype(dtype).name):
                    self._check(group=group, dtype=dtype, rows=rows)


if __name__ == "__main__":
    unittest.main()
