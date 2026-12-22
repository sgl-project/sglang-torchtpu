"""Numerics of the multimodal_gen TPU splash attention backend.

Every dispatch branch of ``tpu_attention`` is checked against a float32
reference: the custom Pallas kernel (non-causal attention over at least 512
keys, including ragged KV tails, text cross-attention and a short
sequence-parallel query shard), stock ``make_splash_mha`` for causal shapes,
short query shards and fewer than 512 aligned keys (including zero-padded KV,
whose padded keys must not take softmax weight), and the SDPA fallback.

The numeric tests skip on chips other than TPU7x, as torch_tpu names the chip
from PCI; on TPU7x the Pallas kernels must be available. Each asserts which
path ran, so a lane without the kernels cannot pass by comparing SDPA with
SDPA.
"""

from sglang.test.ci.ci_register import register_tpu_ci
from sglang.test.ci.gate_matrix import sweep

register_tpu_ci(est_time=200, suite="stage-a-test-tpu-unit", chips=1)
# The gate runs one live-length layout per feature; the nightly runs them all.
register_tpu_ci(
    est_time=300,
    suite="nightly-tpu-4-v7",
    nightly=True,
    labels=["singlehost", "infra", "diffusion"],
)

import importlib.util
import math
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

from sglang.test.test_utils import CustomTestCase


def _skip_if_no_tpu() -> bool:
    try:
        return importlib.util.find_spec("torch_tpu") is None
    except Exception:
        return True


def _reference(q, k, v, scale, is_causal):
    """float32 attention on CPU, chunked over queries."""
    q, k, v = q.float(), k.float(), v.float()
    q_seq, kv_seq = q.shape[2], k.shape[2]
    out = torch.empty_like(q)
    for start in range(0, q_seq, 1024):
        stop = min(start + 1024, q_seq)
        scores = torch.matmul(q[:, :, start:stop], k.transpose(-2, -1)) * scale
        if is_causal:
            rows = torch.arange(start, stop)[:, None]
            cols = torch.arange(kv_seq)[None, :]
            scores = scores.masked_fill(cols > rows, float("-inf"))
        out[:, :, start:stop] = torch.matmul(torch.softmax(scores, dim=-1), v)
    return out


def _rel_l2(got, want):
    return ((got.float() - want).norm() / want.norm()).item()


def _reference_lse(q, k, scale):
    """float32 natural-log log-sum-exp of the scaled scores, [B, H, S]."""
    return torch.logsumexp(
        torch.matmul(q.float(), k.float().transpose(-2, -1)) * scale, dim=-1
    )


def _kv_info(row_offset, real_keys):
    return torch.tensor([row_offset, real_keys], dtype=torch.int32).to("tpu")


def _inputs(
    batch,
    heads,
    q_seq,
    kv_seq,
    *,
    kv_heads=None,
    q_gain=1.0,
    negative_scores=False,
):
    gen = torch.Generator().manual_seed(q_seq * 7919 + kv_seq)
    shape_q = (batch, heads, q_seq, 128)
    shape_kv = (batch, kv_heads or heads, kv_seq, 128)
    q = torch.randn(shape_q, generator=gen) * q_gain
    k = torch.randn(shape_kv, generator=gen)
    v = torch.randn(shape_kv, generator=gen)
    if negative_scores:
        # Every real logit is strongly negative (mean -64 / sqrt(128) = -5.7),
        # so a zero-padded key (logit 0) would dominate the softmax if it were
        # not masked.
        direction = torch.ones(128) / 128**0.5
        q = q * 0.1 + 8.0 * direction
        k = k * 0.1 - 8.0 * direction
    return q.bfloat16(), k.bfloat16(), v.bfloat16()


def _kernel_calls(graphs, ops=("diffusion_flash_attention", "diffusion_splash_mha")):
    """Calls of each kernel op in ``ops`` in the FX graphs Dynamo compiled."""
    names = [
        str(node.target).split(".")[1]
        for graph in graphs
        for node in graph.graph.nodes
        if node.op == "call_function"
        and str(node.target).startswith("sglang_tpu_pallas.")
    ]
    return tuple(names.count(op) for op in ops)


def _ring_spy(tsa):
    """Counts the calls of the ring kernel op."""
    return patch.object(tsa, "_FLASH_RING_OP", wraps=tsa._FLASH_RING_OP)


# (flash, make_splash_mha) kernel calls of each path.
_PATH_CALLS = {"flash": (1, 0), "splash": (0, 1), "sdpa": (0, 0)}


@unittest.skipIf(_skip_if_no_tpu(), "torch_tpu not available")
class TestTpuSplashAttentionNumerics(CustomTestCase):
    def _kernels(self):
        """The backend module with its ops registered; skips off TPU7x.

        The chip is torch_tpu's PCI name ("TPU v7"; "7" also matches a
        respelling such as "TPU v7x"), the raw name the backend maps to a
        Pallas device kind. Read without the backend's jax imports and mapping,
        a broken detection on TPU7x fails, not skips.
        """
        import torch_tpu  # noqa: F401

        from sglang_tpu.multimodal_gen import tpu_splash_attn as tsa

        try:
            chip = torch.tpu.get_device_properties().name
        except RuntimeError as e:
            self.skipTest(f"No recognized TPU attached: {e}")
        if "7" not in chip:
            self.skipTest(f"Pallas kernels are TPU7x-only, this chip is {chip!r}")
        self.assertTrue(
            tsa._check_splash_available(),
            f"{chip}: Pallas kernels unavailable, tpu_splash_attn would run SDPA "
            "(cause in the logged warning)",
        )
        tsa._register_ops()
        return tsa

    def _check(
        self,
        batch,
        heads,
        q_seq,
        kv_seq,
        *,
        expect,
        is_causal=False,
        scale=128**-0.5,
        attend=None,
        **kwargs,
    ):
        """``expect`` is the path that must run: "flash", "splash" or "sdpa".

        ``attend(q, k, v)`` computes ``[B, H, S, D]`` attention from device
        tensors; the default is ``tpu_attention``.
        """
        tsa = self._kernels()
        if attend is None:

            def attend(q, k, v):
                return tsa.tpu_attention(q, k, v, scale=scale, is_causal=is_causal)

        q, k, v = _inputs(batch, heads, q_seq, kv_seq, **kwargs)
        with (
            patch.object(tsa, "_FLASH_OP", wraps=tsa._FLASH_OP) as flash,
            patch.object(tsa, "_SPLASH_MHA_OP", wraps=tsa._SPLASH_MHA_OP) as splash,
        ):
            got = attend(q.to("tpu"), k.to("tpu"), v.to("tpu"))
        calls = (flash.call_count, splash.call_count)
        self.assertEqual(calls, _PATH_CALLS[expect], expect)
        self._assert_accurate(got.to("cpu"), q, k, v, scale, is_causal)

    def _assert_accurate(self, got, q, k, v, scale, is_causal):
        """``got`` against float32 attention: rel-L2 < 1e-2, max abs < 2e-2.

        The bounds are fixed, so only the kernel decides the verdict; torch_tpu
        bf16 SDPA's error on the same inputs is reported for comparison.
        """
        if k.shape[1] != q.shape[1]:
            k = k.repeat_interleave(q.shape[1] // k.shape[1], dim=1)
            v = v.repeat_interleave(q.shape[1] // v.shape[1], dim=1)
        want = _reference(q, k, v, scale, is_causal)
        sdpa = F.scaled_dot_product_attention(
            q.to("tpu"), k.to("tpu"), v.to("tpu"), scale=scale, is_causal=is_causal
        ).to("cpu")
        self.assertEqual(got.shape, want.shape)
        self.assertEqual(got.dtype, torch.bfloat16)
        self.assertFalse(torch.isnan(got).any().item())
        rel, sdpa_rel = _rel_l2(got, want), _rel_l2(sdpa, want)
        err = (got.float() - want).abs().max().item()
        sdpa_err = (sdpa.float() - want).abs().max().item()
        print(
            f"{self._testMethodName}: rel-L2 {rel:.3e} (sdpa {sdpa_rel:.3e}), "
            f"max abs {err:.3e} (sdpa {sdpa_err:.3e})"
        )
        # Relative L2 over the whole output: a padded key taking softmax weight
        # stays under a max-abs bound but moves rel-L2 by ~1e-1.
        self.assertLess(rel, 1e-2, f"rel-L2 (bf16 SDPA {sdpa_rel:.3e})")
        self.assertLess(err, 2e-2, f"max abs (bf16 SDPA {sdpa_err:.3e})")

    # Custom kernel: non-causal, q_seq >= 256, kv_seq >= 512.
    def test_custom_two_blocks_and_a_ragged_tail(self):
        # 4608 = 2 * 2048 + 512.
        self._check(1, 4, 4608, 4608, expect="flash")

    def test_custom_whole_kv_blocks(self):
        # 4096 = 2 * 2048: no partial last block.
        self._check(1, 2, 4096, 4096, expect="flash")

    def test_custom_single_kv_block(self):
        # One KV block: the first, last and only grid step coincide.
        self._check(1, 2, 2048, 2048, expect="flash")

    def test_custom_softmax_scale(self):
        # A scale other than head_dim ** -0.5, which equals the default.
        self._check(1, 2, 4128, 4128, expect="flash", scale=0.05)

    def test_custom_ragged_kv_tail(self):
        # 4128 = 2 * 2048 + 32: the last KV block is a 32-row partial block.
        self._check(1, 2, 4128, 4128, expect="flash")

    def test_custom_odd_kv_tail(self):
        # 8191 = 3 * 2048 + 2047: an odd-length partial last block.
        self._check(1, 2, 8191, 8191, expect="flash")

    def test_custom_short_query_shard(self):
        # A sequence-parallel query shard attending the gathered KV.
        self._check(1, 2, 880, 3520, expect="flash")

    def test_custom_batched(self):
        # B=2, as with batched CFG.
        self._check(2, 2, 8190, 8190, expect="flash")

    def test_custom_high_logit_gain(self):
        # Large logits make the softmax peaked and amplify rounding.
        self._check(1, 2, 8190, 8190, expect="flash", q_gain=8.0)

    def test_custom_negative_scores(self):
        self._check(1, 2, 4128, 4128, expect="flash", negative_scores=True)

    def test_custom_largest_block_q(self):
        # q = kv >= 12800 picks block_q=6400, the top of the VMEM model; the
        # second query block starts at row 6400.
        self._check(1, 1, 12800, 12800, expect="flash")

    # Text cross-attention on the custom kernel: long query, short KV.
    def test_cross_attention_aligned_kv(self):
        self._check(1, 4, 4096, 512, expect="flash")

    def test_cross_attention_ragged_query(self):
        # No block size divides 4100 query rows; the edge block is masked.
        self._check(1, 4, 4100, 512, expect="flash")

    def test_cross_attention_unaligned_kv(self):
        # 600 keys: a ragged last KV block.
        self._check(1, 2, 18900, 600, expect="flash", negative_scores=True)

    def test_cross_attention_long_query(self):
        # Short KV leaves VMEM for the largest query block.
        self._check(1, 2, 37800, 512, expect="flash")

    def test_cross_attention_capped_block_q_wide_kv(self):
        # 18944 = 2 x 9472 rows at block_kv=1280: block_q at the cap, the
        # tightest VMEM point of the short-KV regime.
        self._check(1, 2, 18944, 1280, expect="flash")

    # make_splash_mha, long query against fewer than 512 aligned keys.
    def test_splash_mha_cross_attention(self):
        for kv_seq in (256, 384):
            with self.subTest(kv_seq=kv_seq):
                self._check(1, 2, 4096, kv_seq, expect="splash")

    def test_cross_attention_kv_not_multiple_of_1024(self):
        self._check(1, 2, 4096, 1536, expect="flash", negative_scores=True)

    # Medium shapes (custom kernel) and causal (make_splash_mha).
    def test_medium_ragged_kv(self):
        # 1000 keys: a ragged last KV block.
        self._check(1, 4, 1000, 1000, expect="flash", negative_scores=True)

    def test_medium_aligned(self):
        self._check(1, 2, 1024, 1024, expect="flash")

    def test_short_query_long_padded_kv(self):
        # q_seq < 256 with kv > 512: make_splash_mha with segment-id masking.
        self._check(1, 2, 200, 4128, expect="splash", negative_scores=True)

    def test_short_query_medium_padded_kv(self):
        # q_seq < 256 with 512 < kv <= 1024: 700 keys pad to 768, masked.
        self._check(1, 2, 200, 700, expect="splash", negative_scores=True)

    def test_long_query_unaligned_kv(self):
        # 1024 < kv < 2048, not 128-aligned: a ragged last KV block.
        self._check(1, 2, 4096, 1500, expect="flash", negative_scores=True)

    def test_causal_padded(self):
        self._check(1, 2, 1000, 1000, expect="splash", is_causal=True)

    def test_splash_high_logit_gain(self):
        # make_splash_mha pre-scales q in bf16; peaked softmaxes amplify that.
        self._check(1, 2, 1000, 1000, expect="splash", is_causal=True, q_gain=8.0)

    # Short or unaligned-short KV stays on SDPA.
    def test_short_sequences(self):
        self._check(1, 4, 300, 77, expect="sdpa")

    def test_unaligned_short_kv(self):
        self._check(1, 2, 4096, 300, expect="sdpa")

    def test_gqa(self):
        self._check(1, 4, 4608, 4608, kv_heads=2, expect="flash")

    def test_gqa_make_splash_mha(self):
        self._check(1, 4, 4096, 256, kv_heads=2, expect="splash")

    def test_varlen_segments_use_sdpa(self):
        from sglang_tpu.multimodal_gen import tpu_splash_attn

        impl = tpu_splash_attn.TpuSplashAttentionImpl(
            num_heads=2, head_size=128, causal=False, softmax_scale=128**-0.5
        )
        lens = (3000, 2500)
        q, k, v = (
            torch.randn(sum(lens), 2, 128, dtype=torch.bfloat16) for _ in range(3)
        )
        cu = torch.tensor([0, lens[0], sum(lens)], dtype=torch.int32)
        with patch.object(
            tpu_splash_attn, "tpu_attention", side_effect=AssertionError("kernel")
        ):
            got = impl.forward_varlen(
                q.to("tpu"),
                k.to("tpu"),
                v.to("tpu"),
                cu_seqlens=cu.to("tpu"),
                max_seqlen=max(lens),
                cu_seqlens_host=(0, lens[0], sum(lens)),
            ).to("cpu")
        start = 0
        for n in lens:
            seg = slice(start, start + n)
            want = _reference(
                q[None, seg].transpose(1, 2),
                k[None, seg].transpose(1, 2),
                v[None, seg].transpose(1, 2),
                128**-0.5,
                False,
            ).transpose(1, 2)[0]
            self.assertLess((got[seg].float() - want).abs().max().item(), 2e-2)
            start += n

    def test_lse_matches_reference(self):
        tsa = self._kernels()
        scale = 128**-0.5
        for batch, heads, q_seq, kv_seq in ((1, 2, 4608, 4608), (2, 2, 880, 4128)):
            with self.subTest(q_seq=q_seq, kv_seq=kv_seq), _ring_spy(tsa) as ring:
                q, k, v = _inputs(batch, heads, q_seq, kv_seq)
                want = _reference(q, k, v, scale, False)
                want_lse = _reference_lse(q, k, scale)
                out, lse = tsa.tpu_attention_with_lse(
                    q.to("tpu"), k.to("tpu"), v.to("tpu"), scale
                )
                self.assertEqual(ring.call_count, 1)
                out, lse = out.to("cpu"), lse.to("cpu")
                self.assertEqual(lse.shape, want_lse.shape)
                self.assertEqual(lse.dtype, torch.float32)
                self.assertLess((out.float() - want).abs().max().item(), 2e-2)
                self.assertLess((lse - want_lse).abs().max().item(), 2e-2)

    def test_impl_returns_softmax_lse(self):
        # The ring merge's contract: [b, s, h, d] output, [b, h, s] LSE.
        tsa = self._kernels()
        impl = tsa.TpuSplashAttentionImpl(
            num_heads=2, head_size=128, causal=False, softmax_scale=128**-0.5
        )
        q, k, v = _inputs(1, 2, 4608, 4608)
        with _ring_spy(tsa) as ring:
            out, lse = impl.forward(
                *(t.transpose(1, 2).to("tpu") for t in (q, k, v)),
                None,
                return_softmax_lse=True,
            )
        self.assertEqual(ring.call_count, 1)
        want = _reference(q, k, v, 128**-0.5, False).transpose(1, 2)
        self.assertEqual(out.shape, want.shape)
        self.assertLess((out.to("cpu").float() - want).abs().max().item(), 2e-2)
        want_lse = _reference_lse(q, k, 128**-0.5)
        self.assertLess((lse.to("cpu") - want_lse).abs().max().item(), 2e-2)

    def test_ring_step_skips_keys_past_the_real_count(self):
        # Keys past the real count are sequence-parallel padding; NaN there
        # proves they never contribute.
        tsa = self._kernels()
        scale = 128**-0.5
        for q_seq, kv_seq, real in ((4608, 4624, 4600), (2048, 8192, 6150)):
            with self.subTest(kv_seq=kv_seq, real=real), _ring_spy(tsa) as ring:
                q, k, v = _inputs(1, 2, q_seq, kv_seq)
                k[:, :, real:], v[:, :, real:] = float("nan"), float("nan")
                want = _reference(q, k[:, :, :real], v[:, :, :real], scale, False)
                out, carry = tsa.tpu_ring_attention_step(
                    q.to("tpu"),
                    k.to("tpu"),
                    v.to("tpu"),
                    _kv_info(0, real),
                    None,
                    scale,
                )
                self.assertEqual(ring.call_count, 1)
                out = out.to("cpu").float()
                self.assertFalse(torch.isnan(out).any().item())
                self.assertFalse(torch.isnan(carry[1].to("cpu")).any().item())
                self.assertLess((out - want).abs().max().item(), 2e-2)

    def test_ring_step_resumes_an_earlier_partial(self):
        # Two key halves, the second step resuming the first, equal attention
        # over all keys.
        tsa = self._kernels()
        scale = 128**-0.5
        q, k, v = _inputs(1, 2, 4608, 2 * 4600)
        want = _reference(q, k, v, scale, False)
        qt = q.to("tpu")
        halves = [(t[:, :, :4600].to("tpu"), t[:, :, 4600:].to("tpu")) for t in (k, v)]
        with _ring_spy(tsa) as ring:
            _, carry = tsa.tpu_ring_attention_step(
                qt, halves[0][0], halves[1][0], _kv_info(0, 4600), None, scale
            )
            out, _ = tsa.tpu_ring_attention_step(
                qt, halves[0][1], halves[1][1], _kv_info(0, 4600), carry, scale
            )
        self.assertEqual(ring.call_count, 2)
        # The partial output is carried in float32; only the result is bf16.
        self.assertEqual(carry[0].dtype, torch.float32)
        self.assertEqual(out.dtype, torch.bfloat16)
        self.assertLess((out.to("cpu").float() - want).abs().max().item(), 2e-2)

    def test_ring_step_picks_shard_and_key_count_at_run_time(self):
        # Stacked shards with batch 2 and GQA: the row offset and real-key
        # count arrive as data, resuming the local shard's softmax, as the
        # padded ring does. NaN past the real keys proves they are unused.
        tsa = self._kernels()
        scale = 128**-0.5
        batch, heads, kv_heads, shard_len = 2, 4, 2, 4624
        gen = torch.Generator().manual_seed(0)

        def randn(*shape):
            return torch.randn(shape, generator=gen).bfloat16()

        q = randn(batch, heads, 4608, 128)
        k_local, v_local = (
            randn(batch, kv_heads, shard_len, 128),
            randn(batch, kv_heads, shard_len, 128),
        )
        k_stack, v_stack = (
            randn(2 * batch, kv_heads, shard_len, 128),
            randn(2 * batch, kv_heads, shard_len, 128),
        )
        for peer, real in ((0, shard_len), (1, 4600), (1, 2100)):
            with self.subTest(peer=peer, real=real), _ring_spy(tsa) as ring:
                kk, vv = k_stack.clone(), v_stack.clone()
                rows = slice(peer * batch, (peer + 1) * batch)
                kk[rows, :, real:], vv[rows, :, real:] = float("nan"), float("nan")
                keys = torch.cat([k_local, kk[rows, :, :real]], dim=2)
                values = torch.cat([v_local, vv[rows, :, :real]], dim=2)
                want = _reference(
                    q,
                    keys.repeat_interleave(heads // kv_heads, 1),
                    values.repeat_interleave(heads // kv_heads, 1),
                    scale,
                    False,
                )
                qt = q.to("tpu")
                _, carry = tsa.tpu_ring_attention_step(
                    qt,
                    k_local.to("tpu"),
                    v_local.to("tpu"),
                    _kv_info(0, shard_len),
                    None,
                    scale,
                )
                out, _ = tsa.tpu_ring_attention_step(
                    qt,
                    kk.to("tpu"),
                    vv.to("tpu"),
                    _kv_info(peer * batch * kv_heads, real),
                    carry,
                    scale,
                )
                self.assertEqual(ring.call_count, 2)
                out = out.to("cpu").float()
                self.assertFalse(torch.isnan(out).any().item())
                self.assertLess((out - want).abs().max().item(), 2e-2)

    def test_ring_step_over_an_empty_shard_resumes_exactly(self):
        tsa = self._kernels()
        scale = 128**-0.5
        q, k, v = _inputs(1, 2, 4608, 4608)
        qt, kt, vt = q.to("tpu"), k.to("tpu"), v.to("tpu")
        with _ring_spy(tsa) as ring:
            empty_out, carry = tsa.tpu_ring_attention_step(
                qt, kt, vt, _kv_info(0, 0), None, scale
            )
            out, _ = tsa.tpu_ring_attention_step(
                qt, kt, vt, _kv_info(0, 4608), carry, scale
            )
        self.assertEqual(ring.call_count, 2)
        self.assertTrue(torch.all(empty_out.to("cpu") == 0))
        want = _reference(q, k, v, scale, False)
        self.assertLess((out.to("cpu").float() - want).abs().max().item(), 2e-2)

    def test_ring_carry_crosses_an_empty_later_shard_unchanged(self):
        # A trailing peer of a padded ring holds no real keys: its step keeps
        # the carry bit for bit, and the next step resumes from it.
        tsa = self._kernels()
        scale = 128**-0.5
        q, k, v = _inputs(1, 2, 4608, 3 * 4608)
        qt = q.to("tpu")
        shards = [
            (k_shard.to("tpu"), v_shard.to("tpu"))
            for k_shard, v_shard in zip(k.chunk(3, dim=2), v.chunk(3, dim=2))
        ]
        with _ring_spy(tsa) as ring:
            _, carry = tsa.tpu_ring_attention_step(
                qt, *shards[0], _kv_info(0, 4608), None, scale
            )
            _, after_empty = tsa.tpu_ring_attention_step(
                qt, *shards[1], _kv_info(0, 0), carry, scale
            )
            out, _ = tsa.tpu_ring_attention_step(
                qt, *shards[2], _kv_info(0, 4608), after_empty, scale
            )
        self.assertEqual(ring.call_count, 3)
        for kept, carried in zip(carry, after_empty):
            self.assertTrue(torch.equal(kept.to("cpu"), carried.to("cpu")))
        keys = torch.cat([k[:, :, :4608], k[:, :, 2 * 4608 :]], dim=2)
        values = torch.cat([v[:, :, :4608], v[:, :, 2 * 4608 :]], dim=2)
        self._assert_accurate(out.to("cpu"), q, keys, values, scale, False)

    def test_three_ring_steps_carry_the_log_sum_exp(self):
        tsa = self._kernels()
        scale = 128**-0.5
        q, k, v = _inputs(1, 2, 4608, 3 * 4608)
        qt = q.to("tpu")
        carry = None
        with _ring_spy(tsa) as ring:
            for step in range(3):
                shard = slice(step * 4608, (step + 1) * 4608)
                out, carry = tsa.tpu_ring_attention_step(
                    qt,
                    k[:, :, shard].to("tpu"),
                    v[:, :, shard].to("tpu"),
                    _kv_info(0, 4608),
                    carry,
                    scale,
                )
                seen = slice(0, (step + 1) * 4608)
                with self.subTest(step=step):
                    # The kernel carries a base-2 log-sum-exp, replicated over
                    # NUM_SUBLANES rows.
                    lse = carry[1][:, :, 0].to("cpu") * math.log(2.0)
                    want_lse = _reference_lse(q, k[:, :, seen], scale)
                    self.assertLess((lse - want_lse).abs().max().item(), 2e-2)
                    self._assert_accurate(
                        out.to("cpu"), q, k[:, :, seen], v[:, :, seen], scale, False
                    )
        self.assertEqual(ring.call_count, 3)

    def test_ring_step_under_torch_compile(self):
        from torch._dynamo.testing import CompileCounterWithBackend

        tsa = self._kernels()
        scale = 128**-0.5

        def two_steps(q, k, v, info_a, info_b):
            _, carry = tsa.tpu_ring_attention_step(q, k, v, info_a, None, scale)
            out, _ = tsa.tpu_ring_attention_step(q, k, v, info_b, carry, scale)
            return out

        q, k, v = _inputs(1, 2, 4608, 2 * 4608)
        stacked = [torch.cat(t.chunk(2, dim=2), dim=0) for t in (k, v)]
        want = _reference(q, k, v, scale, False)
        torch._dynamo.reset()
        counter = CompileCounterWithBackend("tpu")
        compiled = torch.compile(two_steps, backend=counter, dynamic=False)
        got = compiled(
            q.to("tpu"),
            stacked[0].to("tpu"),
            stacked[1].to("tpu"),
            _kv_info(0, 4608),
            _kv_info(2, 4608),
        ).to("cpu")
        # Both steps are the ring kernel op, traced through its fake.
        ring_op = ("diffusion_flash_attention_ring",)
        self.assertEqual(_kernel_calls(counter.graphs, ring_op), (2,))
        self.assertLess((got.float() - want).abs().max().item(), 2e-2)

    def _live_length_impl(self):
        tsa = self._kernels()
        impl = tsa.TpuSplashAttentionImpl(
            num_heads=7,
            head_size=128,
            causal=False,
            softmax_scale=128**-0.5,
            packed_trailing_padding=True,
        )
        self.assertTrue(impl.trailing_padding_on_device)
        return tsa, impl

    def test_live_length_varlen(self):
        # MiniMax H3's packed [0, used, total] layout, read on device: one
        # kernel call, padding rows zero, live rows attend live keys only.
        tsa, impl = self._live_length_impl()
        for total, used in ((512, 300), (2560, 1500), (2560, 2048), (4608, 4100)):
            q, k, v = (
                torch.randn(total, 7, 128, dtype=torch.bfloat16) for _ in range(3)
            )
            cu = torch.tensor([0, used, total], dtype=torch.int32)
            with patch.object(
                tsa, "_FLASH_LIVE_LENGTH_OP", wraps=tsa._FLASH_LIVE_LENGTH_OP
            ) as kernel:
                got = impl.forward_varlen(
                    q.to("tpu"),
                    k.to("tpu"),
                    v.to("tpu"),
                    cu_seqlens=cu.to("tpu"),
                    max_seqlen=total,
                ).to("cpu")
            self.assertEqual(kernel.call_count, 1, (total, used))
            self.assertEqual(got.shape, q.shape)
            self.assertTrue((got[used:] == 0).all(), (total, used))
            live = slice(0, used)
            want = _reference(
                q[None, live].transpose(1, 2),
                k[None, live].transpose(1, 2),
                v[None, live].transpose(1, 2),
                128**-0.5,
                False,
            ).transpose(1, 2)[0]
            err = (got[live].float() - want).abs().max().item()
            self.assertLess(err, 2e-2, (total, used))

    def _live_length_run(self, tsa, impl, q, k, v, used):
        """``forward_varlen`` over ``[S, 7, 128]`` rows with ``used`` live
        rows; asserts one live-length kernel call."""
        total = q.shape[0]
        cu = torch.tensor([0, used, total], dtype=torch.int32)
        with patch.object(
            tsa, "_FLASH_LIVE_LENGTH_OP", wraps=tsa._FLASH_LIVE_LENGTH_OP
        ) as kernel:
            got = impl.forward_varlen(
                q.to("tpu"),
                k.to("tpu"),
                v.to("tpu"),
                cu_seqlens=cu.to("tpu"),
                max_seqlen=total,
            ).to("cpu")
        self.assertEqual(kernel.call_count, 1, (total, used))
        self.assertEqual(got.shape, q.shape)
        return got

    def _check_live_length(
        self, total, used, *, nan_padding=False, large_logits=False, max_abs=2e-2
    ):
        """Live rows against float32 attention over the live rows; padding
        rows exactly zero."""
        tsa, impl = self._live_length_impl()
        gen = torch.Generator().manual_seed(total * 7919 + used)
        q, k, v = (torch.randn(total, 7, 128, generator=gen) for _ in range(3))
        if large_logits:
            # MiniMax-H3's q_norm / k_norm weights reach ~37: query rows scaled
            # log-uniformly in [1.25, 10] and keys ramped 4 -> 8 over the rows
            # put the row max of the scaled logits at ~50-400 (log2 units),
            # still growing in the block that holds the last live key.
            gain = torch.empty(total, 1, 1).uniform_(
                math.log(1.25), math.log(10.0), generator=gen
            )
            q = q * gain.exp()
            k = k * torch.linspace(4.0, 8.0, total)[:, None, None]
        q, k, v = (t.bfloat16() for t in (q, k, v))
        if nan_padding:
            for t in (q, k, v):
                t[used:] = float("nan")
        got = self._live_length_run(tsa, impl, q, k, v, used)
        self.assertTrue((got[used:] == 0).all(), (total, used))
        live = got[:used]
        self.assertFalse(torch.isnan(live).any().item(), (total, used))
        q_live, k_live, v_live = (t[None, :used].transpose(1, 2) for t in (q, k, v))
        want = _reference(q_live, k_live, v_live, 128**-0.5, False).transpose(1, 2)[0]
        rel, err = _rel_l2(live, want), (live.float() - want).abs().max().item()
        # The running-max flash kernel on the live rows, for comparison.
        flash = tsa.tpu_attention(q_live.to("tpu"), k_live.to("tpu"), v_live.to("tpu"))
        flash_err = (flash.to("cpu").transpose(1, 2)[0].float() - want).abs().max()
        print(
            f"live length {total}/{used}: rel-L2 {rel:.3e}, max abs {err:.3e} "
            f"(running-max flash kernel {flash_err.item():.3e})"
        )
        self.assertLess(rel, 1e-2, (total, used))
        self.assertLess(err, max_abs, (total, used))

    def test_fixed_max_dense_parity(self):
        tsa = self._kernels()
        cases = (
            # (batch, heads, kv_heads, q_seq, kv_seq, scale, negative_scores)
            (1, 4, 4, 2048, 2048, 128**-0.5, False),
            (1, 4, 4, 3000, 2500, 128**-0.5, False),
            (1, 8, 2, 2048, 2048, 128**-0.5, False),
            # Non-default scale must be applied inside the fixed update.
            (1, 4, 4, 2048, 2048, 0.15, False),
            # Strongly negative scores: verifies exp2(s - 17) stays normal without underflow.
            (1, 4, 4, 2048, 2048, 128**-0.5, True),
        )
        for batch, heads, kv_heads, q_seq, kv_seq, scale, neg in cases:
            with self.subTest(
                q_seq=q_seq, kv_seq=kv_seq, kv_heads=kv_heads, scale=scale, neg=neg
            ):
                q, k, v = _inputs(
                    batch,
                    heads,
                    q_seq,
                    kv_seq,
                    kv_heads=kv_heads,
                    negative_scores=neg,
                )
                with (
                    patch.object(
                        tsa, "_FLASH_FIXED_MAX_OP", wraps=tsa._FLASH_FIXED_MAX_OP
                    ) as fixed_op,
                    patch.object(tsa, "_FLASH_OP", wraps=tsa._FLASH_OP) as online_op,
                ):
                    got = tsa.tpu_attention(
                        q.to("tpu"),
                        k.to("tpu"),
                        v.to("tpu"),
                        scale=scale,
                        is_causal=False,
                        use_fixed_max=True,
                    ).to("cpu")
                self.assertEqual(fixed_op.call_count, 1)
                self.assertEqual(online_op.call_count, 0)
                self.assertFalse(torch.isnan(got).any().item())
                k_ref = k.repeat_interleave(heads // kv_heads, dim=1)
                v_ref = v.repeat_interleave(heads // kv_heads, dim=1)
                want = _reference(q, k_ref, v_ref, scale, False)
                self.assertLess(_rel_l2(got, want), 1e-2)
                self.assertLess((got.float() - want).abs().max().item(), 2e-2)

    def test_fixed_max_live_length_parity_and_nan_padding(self):
        tsa = self._kernels()
        impl = tsa.TpuSplashAttentionImpl(
            num_heads=7,
            head_size=128,
            causal=False,
            softmax_scale=128**-0.5,
            packed_trailing_padding=True,
        )
        from sglang_tpu.envs import envs

        weights = (torch.ones(128),)
        with envs.SGLANG_TPU_ENABLE_SPLASH_FIXED_MAX.override(True):
            tsa.TpuSplashAttentionImpl.configure_qk_norm(
                layers=[(impl, weights, weights)],
                rope_dim=128,
                rope_style="interleaved",
            )
        self.assertTrue(impl.use_fixed_max)
        for total, used, nan_pad, neg in (
            (512, 300, False, False),
            (2560, 1500, False, False),
            (4608, 4100, True, False),
            # Strongly negative scores + NaN trailing padding: padded keys must neither
            # contribute exp2(-17) nor propagate NaN.
            (4608, 3700, True, True),
            (4608, 1, True, False),
            (4608, 0, True, False),
        ):
            with self.subTest(total=total, used=used, nan_pad=nan_pad, neg=neg):
                q, k, v = _inputs(1, 7, total, total, negative_scores=neg)
                q, k, v = (t[0].transpose(0, 1).contiguous() for t in (q, k, v))
                if nan_pad:
                    for t in (q, k, v):
                        t[used:] = float("nan")
                cu = torch.tensor([0, used, total], dtype=torch.int32)
                with (
                    patch.object(
                        tsa,
                        "_FLASH_LIVE_LENGTH_FIXED_MAX_OP",
                        wraps=tsa._FLASH_LIVE_LENGTH_FIXED_MAX_OP,
                    ) as fixed_op,
                    patch.object(
                        tsa,
                        "_FLASH_LIVE_LENGTH_OP",
                        wraps=tsa._FLASH_LIVE_LENGTH_OP,
                    ) as online_op,
                ):
                    got = impl.forward_varlen(
                        q.to("tpu"),
                        k.to("tpu"),
                        v.to("tpu"),
                        cu_seqlens=cu.to("tpu"),
                        max_seqlen=total,
                    ).to("cpu")
                self.assertEqual(fixed_op.call_count, 1)
                self.assertEqual(online_op.call_count, 0)
                self.assertTrue((got[used:] == 0).all())
                if used > 0:
                    live = got[:used]
                    self.assertFalse(torch.isnan(live).any().item())
                    want = _reference(
                        q[None, :used].transpose(1, 2),
                        k[None, :used].transpose(1, 2),
                        v[None, :used].transpose(1, 2),
                        128**-0.5,
                        False,
                    ).transpose(1, 2)[0]
                    self.assertLess(_rel_l2(live, want), 1e-2)
                    self.assertLess((live.float() - want).abs().max().item(), 2e-2)

    def test_fixed_max_live_length_parts_parity(self):
        tsa = self._kernels()
        shards, shard_rows, heads, col = 2, 2048, 2, 1
        seq, used = shards * shard_rows, 3500
        q, k, v = _inputs(1, heads, seq, seq, negative_scores=True)
        q, k, v = (t[0].transpose(0, 1).contiguous() for t in (q, k, v))
        for t in (q, k, v):
            t[used:] = float("nan")
        parts = col + 3 * heads
        buf = torch.zeros(shards, parts, shard_rows, 128, dtype=torch.bfloat16)
        for h in range(heads):
            for p, t in enumerate((q, k, v)):
                buf[:, col + 3 * h + p] = t[:, h].view(shards, shard_rows, 128)
        live = torch.tensor([used], dtype=torch.int32)
        got = (
            tsa._FLASH_LIVE_LENGTH_PARTS_FIXED_MAX_OP(
                buf.to("tpu"), live.to("tpu"), 128**-0.5, heads, col
            )
            .to("cpu")
            .permute(0, 2, 1, 3)
            .reshape(seq, heads, 128)
        )
        self.assertTrue((got[used:] == 0).all())
        self.assertFalse(torch.isnan(got[:used]).any().item())
        want = _reference(
            q[None, :used].transpose(1, 2),
            k[None, :used].transpose(1, 2),
            v[None, :used].transpose(1, 2),
            128**-0.5,
            False,
        ).transpose(1, 2)[0]
        self.assertLess(_rel_l2(got[:used], want), 1e-2)
        self.assertLess((got[:used].float() - want).abs().max().item(), 2e-2)

    def test_fixed_max_compile_backend_dispatch(self):
        tsa = self._kernels()
        impl_fixed = tsa.TpuSplashAttentionImpl(
            num_heads=4,
            head_size=128,
            causal=False,
            softmax_scale=128**-0.5,
        )
        from sglang_tpu.envs import envs

        weights = (torch.ones(128),)
        with envs.SGLANG_TPU_ENABLE_SPLASH_FIXED_MAX.override(True):
            tsa.TpuSplashAttentionImpl.configure_qk_norm(
                layers=[(impl_fixed, weights, weights)],
                rope_dim=128,
                rope_style="interleaved",
            )
        impl_online = tsa.TpuSplashAttentionImpl(
            num_heads=4,
            head_size=128,
            causal=False,
            softmax_scale=128**-0.5,
        )

        graphs = []
        compiled_fixed = torch.compile(
            impl_fixed.forward,
            backend=lambda gm, ex: (graphs.append(gm), gm)[1],
        )
        compiled_online = torch.compile(
            impl_online.forward,
            backend=lambda gm, ex: (graphs.append(gm), gm)[1],
        )
        q, k, v = _inputs(1, 4, 2048, 2048)
        q_bshd, k_bshd, v_bshd = (
            t.transpose(1, 2).contiguous().to("tpu") for t in (q, k, v)
        )
        out_fixed = (
            compiled_fixed(q_bshd, k_bshd, v_bshd, None).to("cpu").transpose(1, 2)
        )
        out_online = (
            compiled_online(q_bshd, k_bshd, v_bshd, None).to("cpu").transpose(1, 2)
        )
        self.assertEqual(
            _kernel_calls(
                graphs,
                ("diffusion_flash_attention_fixed_max", "diffusion_flash_attention"),
            ),
            (1, 1),
        )
        want = _reference(q, k, v, 128**-0.5, False)
        self.assertLess(_rel_l2(out_fixed, want), 1e-2)
        self.assertLess(_rel_l2(out_online, want), 1e-2)

    def test_live_length_block_layouts(self):
        # (rows, live rows): the last live key in a full KV block and at a
        # block end, a ragged last query block (5120 at 1792-row blocks),
        # S % 2048 = 1536 with the last live key in the ragged last KV block,
        # a sequence zero-padded to whole blocks (9728), one live row, and
        # sequences up to one 2048 block.
        for total, used in sweep(
            full=(
                (4608, 4388),
                (4608, 4096),
                (5120, 4900),
                (5120, 5120),
                (5632, 5412),
                (5632, 4932),
                (6144, 6144),
                (9728, 9508),
                (4608, 1),
                (2048, 1828),
                (1536, 1400),
                (1024, 1024),
            ),
            gate=(
                (4608, 4388),
                (4608, 4096),
                (5120, 4900),
                (5632, 5412),
                (4608, 1),
                (1536, 1400),
            ),
        ):
            with self.subTest(total=total, used=used):
                self._check_live_length(total, used)

    def test_live_length_nan_padding(self):
        # Padding rows of q, k and v hold NaN, including the rest of the
        # block that holds the last live key.
        for total, used in ((5120, 4609), (5632, 5121), (512, 389)):
            with self.subTest(total=total, used=used):
                self._check_live_length(total, used, nan_padding=True)

    def test_live_length_large_logits(self):
        # Outputs reach ~4 here and a peaked softmax amplifies the bf16
        # rounding of the probabilities: the running-max kernel lands at
        # max abs 1.5e-2 on these inputs, this kernel at up to 2.4e-2.
        for total, used in ((4608, 4500), (5632, 5412), (6144, 6144)):
            with self.subTest(total=total, used=used):
                self._check_live_length(total, used, large_logits=True, max_abs=5e-2)

    def test_live_length_ragged_query_block_ignores_rows_past_the_sequence(self):
        # 5120 rows run as three 1792-row query blocks; the last one holds
        # 1536 rows, and the VMEM rows past them still hold an earlier block's
        # query rows. Those rows must not change the real rows' result: here
        # they are huge, against keys whose scale ramps up over the sequence,
        # so their probability sums overflow chunk after chunk.
        tsa, impl = self._live_length_impl()
        total, block_q, tail = 5120, 1792, 1536
        gen = torch.Generator().manual_seed(5120)
        q, k, v = (torch.randn(total, 7, 128, generator=gen) for _ in range(3))
        k = k * torch.linspace(1.0, 8.0, total)[:, None, None]
        q_huge = q.clone()
        for start in range(0, total - tail, block_q):
            q_huge[start + tail : start + block_q] *= 40.0
        q, q_huge, k, v = (t.bfloat16() for t in (q, q_huge, k, v))
        last = slice(total - tail, total)
        got = self._live_length_run(tsa, impl, q, k, v, total)
        got_huge = self._live_length_run(tsa, impl, q_huge, k, v, total)
        self.assertTrue(torch.equal(got[last], got_huge[last]))

    def test_live_length_varlen_with_host_bounds_uses_sdpa(self):
        # A caller that passes host bounds (H3's token refiner) keeps SDPA.
        tsa, impl = self._live_length_impl()
        q, k, v = (
            torch.randn(1024, 7, 128, dtype=torch.bfloat16).to("tpu") for _ in range(3)
        )
        cu = torch.tensor([0, 1024, 1024], dtype=torch.int32).to("tpu")
        with patch.object(
            tsa, "_FLASH_LIVE_LENGTH_OP", side_effect=AssertionError("kernel")
        ):
            impl.forward_varlen(
                q, k, v, cu_seqlens=cu, max_seqlen=1024, cu_seqlens_host=(0, 1024, 1024)
            )

    def test_backend_impl_layout(self):
        # The attention layer calls the impl with [B, S, H, D] tensors.
        tsa = self._kernels()
        impl = tsa.TpuSplashAttentionImpl(
            num_heads=4, head_size=128, causal=False, softmax_scale=128**-0.5
        )

        def attend(q, k, v):
            out = impl.forward(
                q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), None
            )
            return out.transpose(1, 2)

        self._check(1, 4, 4608, 4608, expect="flash", attend=attend)

    def test_torch_compile_output_layout(self):
        # Dynamo traces the op through its fake impl, whose strides must match
        # the kernel's contiguous output for the layer's reshape to lower.
        from torch._dynamo.testing import CompileCounterWithBackend

        tsa = self._kernels()
        impl = tsa.TpuSplashAttentionImpl(
            num_heads=4, head_size=128, causal=False, softmax_scale=128**-0.5
        )

        def attn(q, k, v):
            out = impl.forward(q, k, v, None)
            return out.reshape(out.shape[0], out.shape[1], -1)

        # Custom kernel, and make_splash_mha with a padded query.
        for q_seq, kv_seq, expect in ((4608, 4608, "flash"), (200, 4128, "splash")):
            with self.subTest(q_seq=q_seq, kv_seq=kv_seq):
                q, k, v = _inputs(1, 4, q_seq, kv_seq)
                torch._dynamo.reset()
                # The tpu backend, recording the graphs it compiles: the
                # kernel op must be in them, traced through its fake.
                counter = CompileCounterWithBackend("tpu")
                compiled = torch.compile(attn, backend=counter, dynamic=False)
                # Contiguous [B, S, H, D], as the layer's projections produce.
                got = compiled(
                    *(t.transpose(1, 2).contiguous().to("tpu") for t in (q, k, v))
                ).to("cpu")
                self.assertEqual(
                    _kernel_calls(counter.graphs), _PATH_CALLS[expect], expect
                )
                self.assertEqual(got.shape, (1, q_seq, 4 * 128))
                got = got.reshape(1, q_seq, 4, 128).transpose(1, 2)
                self._assert_accurate(got, q, k, v, 128**-0.5, False)

    def test_registration_failure_falls_back_to_sdpa(self):
        from sglang_tpu import pallas_jax_op
        from sglang_tpu.multimodal_gen import tpu_splash_attn as tsa

        with (
            patch.object(tsa, "_FLASH_OP", None),
            patch.object(tsa, "_SPLASH_MHA_OP", None),
            patch.object(tsa, "_SPLASH_AVAILABLE", True),
            patch.object(
                pallas_jax_op, "cpu_export_jax_op", side_effect=RuntimeError("boom")
            ),
        ):
            tsa._register_ops()
            self.assertFalse(tsa._SPLASH_AVAILABLE)
            self.assertIsNone(tsa._FLASH_OP)
            impl = tsa.TpuSplashAttentionImpl(
                num_heads=2, head_size=128, causal=False, softmax_scale=128**-0.5
            )
            self.assertFalse(impl.use_splash)

    def test_float32_falls_back_to_sdpa(self):
        from sglang_tpu.multimodal_gen.tpu_splash_attn import (
            tpu_attention,
        )

        q, k, v = (t.float() for t in _inputs(1, 2, 2048, 2048))
        got = tpu_attention(q.to("tpu"), k.to("tpu"), v.to("tpu")).to("cpu")
        self.assertEqual(got.dtype, torch.float32)
        want = _reference(q, k, v, 128**-0.5, False)
        self.assertLess((got - want).abs().max().item(), 2e-2)


class TestTpuSplashDispatch(CustomTestCase):
    """Kernel selection logic: pure Python over shapes, no kernel runs.

    Lives in the TPU lane because importing sglang_tpu needs the TPU stack.
    """

    def setUp(self):
        from jax.experimental.pallas import tpu as pltpu

        self.tpu_info = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)
        patcher = patch.object(pltpu, "get_tpu_info", lambda: self.tpu_info)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_autotune_block_sizes_fit_the_vmem_budget(self):
        from sglang_tpu.multimodal_gen import tpu_splash_attn as tsa

        budget = int(self.tpu_info.vmem_capacity_bytes * tsa._VMEM_BUDGET_FRACTION)
        for q_seq, kv_seq in [
            (880, 3520),
            (4128, 4128),
            (8191, 8191),
            (12800, 12800),
            (75600, 75600),
        ]:
            block_q, block_kv, block_kv_compute = tsa._autotune_block_sizes(
                q_seq, kv_seq
            )
            self.assertLessEqual(
                tsa._score_tile_bytes(block_q, block_kv_compute, 128, block_kv),
                budget,
                (q_seq, kv_seq),
            )
        # Pinned choices: a change here changes the compiled kernels.
        self.assertEqual(tsa._autotune_block_sizes(880, 3520), (512, 2048, 2048))
        self.assertEqual(tsa._autotune_block_sizes(4128, 4128), (2304, 2048, 2048))
        self.assertEqual(tsa._autotune_block_sizes(8191, 8191), (4352, 2048, 2048))
        self.assertEqual(tsa._autotune_block_sizes(12800, 12800), (6400, 2048, 2048))
        self.assertEqual(tsa._autotune_block_sizes(75600, 75600), (6400, 2048, 2048))
        # The budget scales with the capacity it is given.
        self.assertLess(
            tsa._autotune_block_sizes(75600, 75600, 128, 32 * 2**20)[0], 6400
        )

    def test_measured_block_sizes_override_one_ring_step(self):
        from sglang_tpu.multimodal_gen import tpu_splash_attn as tsa

        # The Wan2.2-TI2V-5B 1280x704x121 ring resume step, where a sweep on
        # device beat the model's (4864, 2048, 2048). The same shard on the
        # first ring step or outside a ring keeps the model's pick.
        self.assertEqual(
            tsa._autotune_block_sizes(13640, 13640, 128, carry_bytes_per_q_row=2176),
            (6912, 1024, 1024),
        )
        for carry_bytes_per_q_row in (0, 1088):
            self.assertEqual(
                tsa._autotune_block_sizes(
                    13640, 13640, 128, carry_bytes_per_q_row=carry_bytes_per_q_row
                ),
                (4864, 2048, 2048),
            )

    def test_autotune_mxu_lockstep_prefers_odd_block_q(self):
        from sglang_tpu.multimodal_gen import tpu_splash_attn as tsa

        budget = int(self.tpu_info.vmem_capacity_bytes * tsa._VMEM_BUDGET_FRACTION)
        for seq, odd_bq, even_bq in (
            (4096, 2304, 2048),
            (16384, 3328, 4096),
            (32760, 4864, 4096),
        ):
            with self.subTest(seq=seq):
                got = tsa._autotune_block_sizes(seq, seq)
                self.assertEqual(got, (odd_bq, 2048, 2048))
                self.assertEqual((got[0] // 256) % 2, 1)
                self.assertLessEqual(
                    tsa._score_tile_bytes(got[0], got[2], 128, got[1]), budget
                )
                self.assertEqual(
                    tsa._autotune_block_sizes(seq, seq, mxu_lockstep_penalty=0.0),
                    (even_bq, 2048, 2048),
                )
                self.assertEqual(
                    tsa._autotune_block_sizes(seq, seq, mxus_per_core=1),
                    (even_bq, 2048, 2048),
                )

    def test_flash_call_resolves_mxu_penalty_from_generation(self):
        import jax.numpy as jnp
        from jax.experimental.pallas import tpu as pltpu

        from sglang_tpu.multimodal_gen import tpu_splash_attn as tsa

        # (chip, mxus_per_core, mxu_lockstep_penalty): num_mxus comes from
        # TpuInfo (2 on both v7x and v6e); only v7x is penalized.
        for chip, mxus_per_core, mxu_lockstep_penalty in (
            (pltpu.ChipVersion.TPU_7X, 2, 0.185),
            (pltpu.ChipVersion.TPU_V6E, 2, 0.0),
        ):
            info = pltpu.get_tpu_info_for_chip(chip, 1)
            with (
                self.subTest(chip=chip.name),
                patch.object(pltpu, "get_tpu_info", lambda info=info: info),
                patch.object(
                    tsa, "_autotune_block_sizes", wraps=tsa._autotune_block_sizes
                ) as autotune,
            ):
                tsa._flash_call(
                    4096,
                    4096,
                    128,
                    128**-0.5,
                    num_rows=1,
                    heads=1,
                    kv_heads=1,
                    out_dtype=jnp.bfloat16,
                )
                autotune.assert_called_once_with(
                    4096,
                    4096,
                    128,
                    info.vmem_capacity_bytes,
                    0,
                    mxus_per_core=mxus_per_core,
                    mxu_lockstep_penalty=mxu_lockstep_penalty,
                )

    def test_live_length_kernel_selection(self):
        from sglang_tpu.multimodal_gen.tpu_splash_attn import _live_length_kernel

        # (S, block_q, block_kv, rows run): the lazy-offset kernel above 2048
        # rows, query blocks of at most 2048 rows split evenly. The last KV
        # block holds at most one 512-key edge chunk past whole blocks:
        # S % 2048 = 512 keeps 2048-key blocks; S % 2048 in (1024, 1536) takes
        # 1024-key blocks up to 8192 rows and is zero-padded to whole 2048
        # blocks above; up to 4096 rows the blocks are 1024 keys.
        for seq, block_q, block_kv, rows in (
            (32768, 2048, 2048, 32768),
            (33280, 2048, 2048, 33280),
            (16896, 1920, 2048, 16896),
            (109056, 2048, 2048, 109056),
            (8192, 2048, 2048, 8192),
            (6656, 1664, 2048, 6656),
            (37888, 2048, 2048, 38912),
            (17920, 2048, 2048, 18432),
            (9728, 2048, 2048, 10240),
            (7680, 1920, 1024, 7680),
            (5632, 1920, 1024, 5632),
            (5120, 1792, 1024, 5120),
            (4608, 1536, 2048, 4608),
            (4096, 2048, 1024, 4096),
            (2560, 1280, 1024, 2560),
        ):
            blocks, lazy, got_rows = _live_length_kernel(seq, seq)
            self.assertEqual(
                (blocks, lazy, got_rows),
                ((block_q, block_kv, block_kv), True, rows),
                seq,
            )
            self.assertLessEqual(rows % block_kv, 512, seq)
        # Up to one 2048-row block the running-max kernel keeps its blocks.
        self.assertEqual(
            _live_length_kernel(2048, 2048), ((2048, 1024, 1024), False, 2048)
        )
        for seq in (512, 1024, 1536):
            self.assertEqual(_live_length_kernel(seq, seq), (None, False, seq))

    def test_rejects_non_positive_scale_and_ragged_causal(self):
        from sglang_tpu.multimodal_gen import tpu_splash_attn as tsa

        q = torch.empty((1, 2, 4096, 128), dtype=torch.bfloat16, device="meta")
        k = torch.empty((1, 2, 2048, 128), dtype=torch.bfloat16, device="meta")
        with self.assertRaisesRegex(ValueError, "positive scale"):
            tsa.tpu_attention(q, q, q, scale=-0.1)
        with self.assertRaisesRegex(NotImplementedError, "ragged causal"):
            tsa.tpu_attention(q, k, k, is_causal=True)

    def test_fixed_max_flash_call_validation(self):
        import jax.numpy as jnp

        from sglang_tpu.multimodal_gen import tpu_splash_attn as tsa

        with self.assertRaisesRegex(ValueError, "mutually exclusive"):
            tsa._flash_call(
                2048,
                2048,
                128,
                128**-0.5,
                num_rows=4,
                heads=4,
                kv_heads=4,
                out_dtype=jnp.bfloat16,
                runtime_kv=True,
                rows_in=True,
                lazy_offset=True,
                use_fixed_max=True,
            )
        with self.assertRaisesRegex(ValueError, "does not support resume"):
            tsa._flash_call(
                2048,
                2048,
                128,
                128**-0.5,
                num_rows=4,
                heads=4,
                kv_heads=4,
                out_dtype=jnp.bfloat16,
                resume=True,
                use_fixed_max=True,
            )
        with patch.object(
            tsa, "_autotune_block_sizes", wraps=tsa._autotune_block_sizes
        ) as autotune:
            tsa._flash_call(
                16384,
                16384,
                128,
                128**-0.5,
                num_rows=4,
                heads=4,
                kv_heads=4,
                out_dtype=jnp.bfloat16,
                use_fixed_max=True,
            )
        self.assertEqual(autotune.call_args.kwargs["mxu_lockstep_penalty"], 0.0)

    def test_custom_kernel_selection(self):
        from sglang_tpu.multimodal_gen.tpu_splash_attn import (
            _use_custom_kernel,
        )

        self.assertTrue(_use_custom_kernel(75600, 75600, False))
        self.assertTrue(_use_custom_kernel(880, 3520, False))
        self.assertTrue(_use_custom_kernel(18900, 512, False))
        self.assertFalse(_use_custom_kernel(75600, 256, False))
        self.assertFalse(_use_custom_kernel(200, 4128, False))
        self.assertFalse(_use_custom_kernel(4096, 4096, True))
        # The edges of the custom-kernel regime.
        self.assertFalse(_use_custom_kernel(4096, 511, False))
        self.assertTrue(_use_custom_kernel(4096, 512, False))
        self.assertFalse(_use_custom_kernel(255, 4128, False))
        self.assertTrue(_use_custom_kernel(256, 4128, False))

    def test_cross_attn_block_kv_divides_kv(self):
        from sglang_tpu.multimodal_gen.tpu_splash_attn import (
            _cross_attn_block_kv,
        )

        # The reachable inputs: 128-aligned KV below 512 keys.
        for kv_seq in (128, 256, 384):
            block_kv = _cross_attn_block_kv(kv_seq)
            self.assertEqual(kv_seq % block_kv, 0)
            self.assertLessEqual(block_kv, 256)

    def test_short_kv_query_blocks_are_capped(self):
        from sglang_tpu.multimodal_gen.tpu_splash_attn import (
            _autotune_block_sizes,
        )

        for q_seq, kv_seq in ((75600, 512), (37800, 512), (55800, 1024)):
            self.assertLessEqual(_autotune_block_sizes(q_seq, kv_seq)[0], 9472)
        # Long KV: the VMEM model binds first.
        self.assertEqual(_autotune_block_sizes(75600, 75600), (6400, 2048, 2048))
        self.assertEqual(_autotune_block_sizes(18944, 1280)[0], 9472)

    def test_carry_bytes_per_q_row(self):
        from sglang_tpu.multimodal_gen.tpu_splash_attn import (
            _autotune_block_sizes,
            _carry_bytes_per_q_row,
        )

        # bf16 output (including tpu_attention_with_lse) fits in _VMEM_BUDGET_FRACTION headroom.
        self.assertEqual(_carry_bytes_per_q_row(128, f32_out=False, resume=False), 0)
        # Ring step 0 (f32 output) or short-2D final step (bf16 output, resume=True).
        self.assertEqual(_carry_bytes_per_q_row(128, f32_out=True, resume=False), 1088)
        self.assertEqual(_carry_bytes_per_q_row(128, f32_out=False, resume=True), 1088)
        # Ring middle/resume step (f32 output + f32 resume input).
        self.assertEqual(_carry_bytes_per_q_row(128, f32_out=True, resume=True), 2176)
        self.assertEqual(
            _autotune_block_sizes(13640, 13640, carry_bytes_per_q_row=2176),
            (6912, 1024, 1024),
        )

    def test_splash_mha_blocks(self):
        from sglang_tpu.multimodal_gen.tpu_splash_attn import (
            _splash_mha_block_sizes,
        )

        self.assertEqual(_splash_mha_block_sizes(4096, 384, False), (2048, 128))
        self.assertEqual(_splash_mha_block_sizes(4096, 256, False), (2048, 256))
        self.assertEqual(_splash_mha_block_sizes(4096, 4096, True), (1024, 1024))
        self.assertEqual(_splash_mha_block_sizes(1000, 1000, True), (512, 512))
        self.assertEqual(_splash_mha_block_sizes(200, 4128, False), (256, 256))

    def test_sdpa_fallback_reasons(self):
        from sglang_tpu.multimodal_gen import tpu_splash_attn

        def reason(q_shape, kv_shape, *, is_causal=False, dtype=torch.bfloat16):
            q = torch.empty(q_shape, dtype=dtype, device="meta")
            k = torch.empty(kv_shape, dtype=dtype, device="meta")
            return tpu_splash_attn._sdpa_fallback_reason(q, k, k, is_causal)

        with patch.object(
            tpu_splash_attn, "_check_splash_available", return_value=True
        ):
            self.assertIsNone(reason((1, 4, 4608, 128), (1, 4, 4608, 128)))
            self.assertIsNone(reason((1, 4, 4096, 128), (1, 2, 512, 128)))
            self.assertEqual(reason((1, 4, 300, 128), (1, 4, 77, 128)), "short")
            self.assertEqual(reason((1, 4, 4096, 128), (1, 4, 300, 128)), "short")
            self.assertIsNone(reason((1, 4, 18900, 128), (1, 4, 600, 128)))
            # q < 256 with 512 < kv <= 1024: make_splash_mha, not SDPA.
            self.assertIsNone(reason((1, 4, 200, 128), (1, 4, 700, 128)))
            self.assertEqual(
                reason((1, 4, 1000, 128), (1, 4, 2000, 128), is_causal=True),
                "ragged causal",
            )
            self.assertEqual(
                reason((1, 4, 4608, 64), (1, 4, 4608, 64)), "head_dim=64/64"
            )
            self.assertEqual(reason((1, 3, 4608, 128), (1, 2, 4608, 128)), "heads=3/2")
            self.assertEqual(
                reason((1, 4, 4608, 128), (1, 4, 4608, 128), dtype=torch.float32),
                "dtype=torch.float32/torch.float32/torch.float32",
            )
            self.assertEqual(reason((1, 4, 0, 128), (1, 4, 4608, 128)), "empty")
            q = torch.empty((1, 4, 4608, 128), dtype=torch.bfloat16, device="meta")
            v = torch.empty((1, 4, 4096, 128), dtype=torch.bfloat16, device="meta")
            self.assertTrue(
                tpu_splash_attn._sdpa_fallback_reason(q, q, v, False).startswith(
                    "value shape"
                )
            )
        with patch.object(
            tpu_splash_attn, "_check_splash_available", return_value=False
        ):
            self.assertEqual(
                reason((1, 4, 4608, 128), (1, 4, 4608, 128)), "pallas unavailable"
            )


if __name__ == "__main__":
    unittest.main()
