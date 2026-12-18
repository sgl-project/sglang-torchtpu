# SPDX-License-Identifier: Apache-2.0
"""Unit tests for DeepSeek-V4.1 L2/L8/L14 SparseCore wait fills
(SGLANG_TPU_DSV41_SC_WAIT_FILLS)."""

from __future__ import annotations

import contextlib
import types
import unittest
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=20, suite="base-a-test-cpu")


class _FakeEngramEmbed:
    def __init__(self, rows: int, heads: int = 24, dim: int = 128, hash_index: int = 1):
        self.dim = dim
        self.mxfp4 = False
        self.tpu_hash_index = hash_index
        self.column_bounds = tuple(range(heads + 1))
        self.calls = 0
        self.tpu_hbm_op = self._op
        self.tpu_hbm_table = torch.zeros((4, 4), dtype=torch.int32)
        self.tpu_hbm_scales = torch.zeros((4, 1), dtype=torch.int32)
        self.tpu_hbm_rank = torch.zeros((1, 1), dtype=torch.int32)

    def _op(self, hash_ids, table, scales, op_arg):
        del table, scales, op_arg
        self.calls += 1
        # Deterministic int32 packed words: (tokens, heads) -> flat int32 words
        from sglang_tpu.models.deepseek_v41.engram_host import packed_row_words

        tokens, heads = hash_ids.shape
        rw = packed_row_words(heads, self.dim, 1, mxfp4=False)
        base = hash_ids[:, :1].to(torch.int32)
        cols = torch.arange(rw, dtype=torch.int32)[None, :]
        # Build deterministic valid FP8 bytes + non-invalid scales (127 = 2^0).
        raw_words = heads * (self.dim // 4)
        raw = ((base * 13 + cols[:, :raw_words]) & 0x3F3F3F3F).to(torch.int32)
        sc = torch.full((tokens, rw - raw_words), 0x7F7F7F7F, dtype=torch.int32)
        return torch.cat([raw, sc], dim=1).reshape(-1)


class _FakeWkv:
    def __init__(self, in_dim: int, out_dim: int):
        g = torch.Generator().manual_seed(7)
        self.weight = torch.randn((out_dim, in_dim), generator=g, dtype=torch.bfloat16) * 0.05
        self.calls = 0

    def __call__(self, x: torch.Tensor):
        self.calls += 1
        return torch.nn.functional.linear(x, self.weight), None


class _FakeEngram:
    def __init__(self, rows: int, heads: int = 24, dim: int = 128, hc_mult: int = 4, hidden: int = 32):
        self.embed = _FakeEngramEmbed(rows=rows, heads=heads, dim=dim, hash_index=1)
        self.wkv = _FakeWkv(heads * dim, (hc_mult + 1) * hidden)
        g = torch.Generator().manual_seed(11)
        self.q_weight = torch.randn((hc_mult, hidden), generator=g) * 0.5 + 1.0
        self.k_weight = torch.randn((hc_mult, hidden), generator=g) * 0.5 + 1.0
        self.eps = 1e-6
        self.clamp_value = 1e-6
        self.image_token_id = None

    def baseline_forward(self, x: torch.Tensor, hash_words: torch.Tensor) -> torch.Tensor:
        from sglang.srt.layers.engram import engram_gate
        from sglang_tpu.models.deepseek_v41.engram_host import _hbm_packed_rows, unpack_rows

        heads = len(self.embed.column_bounds) - 1
        packed = _hbm_packed_rows(self.embed, hash_words, heads)
        emb = unpack_rows(packed, tokens=x.shape[0], heads=heads, dim=self.embed.dim, mxfp4=False)
        kv, _ = self.wkv(emb.flatten(-2))
        return engram_gate(x, kv, self.q_weight, self.k_weight, self.eps, self.clamp_value)


class TestScWaitFillsFlagsAndExport(CustomTestCase):
    def test_flag_default_off_and_compile_cache_keyed(self):
        from sglang_tpu import compile_cache
        from sglang_tpu.envs import envs as tpu_envs

        flag = tpu_envs.SGLANG_TPU_DSV41_SC_WAIT_FILLS
        self.assertFalse(flag.default)
        self.assertFalse(flag.get())
        _, fields = compile_cache._scan_kernel_sources(
            compile_cache.kernel_source_roots()
        )
        self.assertIn(flag.name, fields)
        self.assertNotIn(flag.name, compile_cache._ENV_FIELDS_NOT_KEYED)

    def test_barrier_exports_optimization_barrier_on_tpu(self):
        def _b2(a: jax.Array, b: jax.Array):
            return jax.lax.optimization_barrier((a, b))

        exp = jax.export.export(jax.jit(_b2), platforms=["tpu"])(
            jax.ShapeDtypeStruct((6, 512), jnp.int32),
            jax.ShapeDtypeStruct((6, 64), jnp.bfloat16),
        )
        mlir = exp.mlir_module()
        self.assertIn("optimization_barrier", mlir)
        a = jnp.arange(12, dtype=jnp.int32).reshape(6, 2)
        b = jnp.linspace(-1.0, 1.0, 12, dtype=jnp.bfloat16).reshape(6, 2)
        oa, ob = _b2(a, b)
        np.testing.assert_array_equal(np.asarray(oa), np.asarray(a))
        np.testing.assert_array_equal(
            np.asarray(ob.view(jnp.uint16)), np.asarray(b.view(jnp.uint16))
        )

    def test_barrier_preserves_int64_scalars_with_enable_x64(self):
        """Regression for T-613/T-612 commit_in_verify_warm MLIR arg 6 i32->i64:
        11-arg optimization_barrier with 0-D int64 scalars must export tensor<i64>
        under jax.enable_x64() without widening int32 args, and barrier() must
        enable x64 around _barrier_op invocation on TPU."""
        from sglang_tpu.models.deepseek_v41 import sc_wait_fills

        def _b11(
            x0: jax.Array,
            x1: jax.Array,
            x2: jax.Array,
            x3: jax.Array,
            x4: jax.Array,
            x5: jax.Array,
            x6: jax.Array,
            x7: jax.Array,
            x8: jax.Array,
            x9: jax.Array,
            x10: jax.Array,
        ):
            return jax.lax.optimization_barrier(
                (x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10)
            )

        args = (
            jax.ShapeDtypeStruct((6, 5120), jnp.bfloat16),
            jax.ShapeDtypeStruct((1, 5), jnp.int32),
            jax.ShapeDtypeStruct((3,), jnp.int32),
            jax.ShapeDtypeStruct((1,), jnp.int32),
            jax.ShapeDtypeStruct((1,), jnp.int32),
            jax.ShapeDtypeStruct((1,), jnp.bool_),
            jax.ShapeDtypeStruct((), jnp.int64),
            jax.ShapeDtypeStruct((), jnp.int64),
            jax.ShapeDtypeStruct((6,), jnp.int32),
            jax.ShapeDtypeStruct((1, 6), jnp.int32),
            jax.ShapeDtypeStruct((6,), jnp.int32),
        )
        with jax.enable_x64():
            exp = jax.export.export(jax.jit(_b11), platforms=["tpu"])(*args)
        self.assertEqual(exp.in_avals[6].dtype, jnp.dtype("int64"))
        self.assertEqual(exp.in_avals[7].dtype, jnp.dtype("int64"))
        self.assertEqual(exp.in_avals[1].dtype, jnp.dtype("int32"))
        self.assertIn("tensor<i64>", exp.mlir_module())

        # Verify sc_wait_fills.barrier() activates jax.enable_x64() on TPU path.
        seen_x64: list[bool] = []

        class _FakeTpuTensor:
            device = types.SimpleNamespace(type="tpu")

        def _fake_op(*xs):
            seen_x64.append(bool(jax.config.jax_enable_x64))
            return xs

        prev_x64 = bool(jax.config.jax_enable_x64)
        t0, t1 = _FakeTpuTensor(), _FakeTpuTensor()
        with mock.patch.object(sc_wait_fills, "_barrier_op", return_value=_fake_op):
            out = sc_wait_fills.barrier(t0, t1, tag="l14_commit_front:start:L14")
        self.assertEqual(out, (t0, t1))
        self.assertEqual(seen_x64, [True])
        self.assertEqual(bool(jax.config.jax_enable_x64), prev_x64)

    def test_flag_off_invariance(self):
        from sglang_tpu.envs import envs as tpu_envs
        from sglang_tpu.models.deepseek_v41 import l2_verify_mk, sc_wait_fills

        sc_wait_fills.clear_state()
        events = []
        sc_wait_fills._CPU_BARRIER_SPY[0] = lambda tag, xs: events.append(tag)
        try:
            with tpu_envs.SGLANG_TPU_DSV41_SC_WAIT_FILLS.override(False):
                x = torch.randn((6, 32), dtype=torch.bfloat16)
                layer = types.SimpleNamespace(layer_id=2)
                x_out, pending = sc_wait_fills.before_index_prepare(
                    types.SimpleNamespace(layers=[]), layer, x, None
                )
                self.assertIs(x_out, x)
                self.assertIsNone(pending)
                self.assertEqual(events, [])
                with (
                    tpu_envs.SGLANG_TPU_DSV41_L2_VERIFY_MK.override("segment"),
                    tpu_envs.SGLANG_TPU_DSV41_L2_VERIFY_MK_ENGRAM_EXIT.override(False),
                ):
                    specs = l2_verify_mk.hook_specs()
                    targets = [s[0] for s in specs]
                    self.assertNotIn("sglang.srt.layers.engram.Engram.forward", targets)
        finally:
            sc_wait_fills._CPU_BARRIER_SPY[0] = None


class TestEngramWaitFills(CustomTestCase):
    def test_l2_lookup_and_l8_wkv_fills_exact_order_and_bitwise_parity(self):
        from sglang_tpu.envs import envs as tpu_envs
        from sglang_tpu.models.deepseek_v41 import sc_wait_fills

        for rows in (6, 12):
            with self.subTest(rows=rows):
                sc_wait_fills.clear_state()
                engram = _FakeEngram(rows=rows)
                layers = [types.SimpleNamespace(layer_id=i, engram=None) for i in range(16)]
                layers[14].engram = engram
                model = types.SimpleNamespace(layers=layers)

                g = torch.Generator().manual_seed(100 + rows)
                x14 = torch.randn((rows, 4, 32), generator=g, dtype=torch.bfloat16)
                x2 = torch.randn((rows, 32), generator=g, dtype=torch.bfloat16)
                x8 = torch.randn((rows, 32), generator=g, dtype=torch.bfloat16)
                hash_words = torch.randint(0, 1000, (rows * 24,), generator=g, dtype=torch.int32)
                want = engram.baseline_forward(x14, hash_words)

                # Reset call counters for the wait-fill run.
                engram.embed.calls = 0
                engram.wkv.calls = 0
                events: list[str] = []
                sc_wait_fills._CPU_BARRIER_SPY[0] = lambda tag, xs: events.append(tag)

                md = types.SimpleNamespace(
                    selected={1: torch.arange(rows * 8, dtype=torch.int32).reshape(rows, 8)}
                )
                backend = types.SimpleNamespace(get_or_create_metadata=lambda fb: md)
                fb = types.SimpleNamespace(
                    tpu_engram_local_ids=torch.zeros((rows, 2, 24), dtype=torch.int32),
                    tpu_engram_staged=(torch.zeros_like(hash_words), hash_words),
                )

                try:
                    with tpu_envs.SGLANG_TPU_DSV41_SC_WAIT_FILLS.override(True):
                        # L2: lookup runs between L2 start fence and L2 end fence (before gather)
                        _, fill2 = sc_wait_fills.before_index_prepare(model, layers[2], x2, fb)
                        self.assertIsNotNone(fill2)
                        self.assertEqual(engram.embed.calls, 1)
                        self.assertEqual(engram.wkv.calls, 0)
                        events.append("L2:select")
                        fill2.finish(backend, fb, ratio=1)
                        events.append("L2:gather")

                        # L8: wkv runs between L8 start fence and L8 end fence (before gather)
                        _, fill8 = sc_wait_fills.before_index_prepare(
                            model, layers[8], x8, fb, engram_exit_active=False
                        )
                        self.assertIsNotNone(fill8)
                        self.assertEqual(engram.embed.calls, 1)
                        self.assertEqual(engram.wkv.calls, 1)
                        events.append("L8:select")
                        fill8.finish(backend, fb, ratio=1)
                        events.append("L8:gather")

                        # L14: Engram.forward consumes stashed kv (zero recompute of embed/wkv)
                        orig_called = []
                        got = sc_wait_fills.engram_forward_hook(
                            lambda *a, **kw: orig_called.append(1),
                            engram,
                            x14,
                            hash_words.view(rows, 24),
                            fb,
                            input_ids=torch.zeros((rows,), dtype=torch.int32),
                        )
                        self.assertEqual(orig_called, [])
                        self.assertEqual(engram.embed.calls, 1)
                        self.assertEqual(engram.wkv.calls, 1)
                finally:
                    sc_wait_fills._CPU_BARRIER_SPY[0] = None
                    sc_wait_fills.clear_state()

                self.assertEqual(
                    events,
                    [
                        "l2_engram_lookup:start:L2",
                        "L2:select",
                        "l2_engram_lookup:end:L2",
                        "L2:gather",
                        "l8_engram_wkv:start:L8",
                        "L8:select",
                        "l8_engram_wkv:end:L8",
                        "L8:gather",
                    ],
                )
                # Exact bit-for-bit bfloat16 equality (0 uint16 mismatches)
                np.testing.assert_array_equal(
                    got.view(torch.uint16).numpy(),
                    want.view(torch.uint16).numpy(),
                )

    def test_engram_exit_active_skips_l8_wkv_fill(self):
        from sglang_tpu.envs import envs as tpu_envs
        from sglang_tpu.models.deepseek_v41 import sc_wait_fills

        sc_wait_fills.clear_state()
        engram = _FakeEngram(rows=6)
        layers = [types.SimpleNamespace(layer_id=i, engram=None) for i in range(16)]
        layers[14].engram = engram
        model = types.SimpleNamespace(layers=layers)
        sc_wait_fills._ENGRAM_STASH[id(engram)] = ("emb", torch.zeros((6, 24, 128), dtype=torch.bfloat16))
        try:
            with tpu_envs.SGLANG_TPU_DSV41_SC_WAIT_FILLS.override(True):
                _, fill8 = sc_wait_fills.before_index_prepare(
                    model, layers[8], torch.zeros((6, 32), dtype=torch.bfloat16), None,
                    engram_exit_active=True,
                )
                self.assertIsNone(fill8)
                self.assertEqual(engram.wkv.calls, 0)
        finally:
            sc_wait_fills.clear_state()

    def test_prefill_rows_above_max_skips_fills(self):
        from sglang_tpu.envs import envs as tpu_envs
        from sglang_tpu.models.deepseek_v41 import sc_wait_fills

        sc_wait_fills.clear_state()
        engram = _FakeEngram(rows=128)
        layers = [types.SimpleNamespace(layer_id=i, engram=None) for i in range(16)]
        layers[14].engram = engram
        model = types.SimpleNamespace(layers=layers)
        with tpu_envs.SGLANG_TPU_DSV41_SC_WAIT_FILLS.override(True):
            _, fill2 = sc_wait_fills.before_index_prepare(
                model, layers[2], torch.zeros((128, 32), dtype=torch.bfloat16), None
            )
            self.assertIsNone(fill2)

    def test_real_engram_embedding_without_column_bounds_attr(self):
        """Regression for T-592: real EngramEmbedding does not retain a
        ``column_bounds`` attribute; L2 fill must resolve ``heads`` from
        ``local_ids``, ``model.engram_layout``, or ``hash_words`` without
        raising AttributeError and stay bitwise identical to baseline."""
        from sglang.srt.layers.engram import EngramConfig, EngramEmbedding
        from sglang_tpu.envs import envs as tpu_envs
        from sglang_tpu.models.deepseek_v41 import sc_wait_fills

        heads, dim, rows = 24, 128, 6
        bounds = tuple(range(0, (heads + 1) * 4, 4))
        parallel = types.SimpleNamespace(tp_size=1, tp_rank=0, tp_group=None)
        with (
            mock.patch("sglang.srt.layers.engram.get_parallel", return_value=parallel),
            mock.patch(
                "sglang.srt.layers.engram.resolve_engram_config",
                return_value=EngramConfig(),
            ),
        ):
            real_embed = EngramEmbedding(
                num_embeddings=bounds[-1],
                dim=dim,
                layer_id=14,
                column_bounds=bounds,
                mxfp4=False,
            )
        self.assertFalse(hasattr(real_embed, "column_bounds"))

        fake_embed = _FakeEngramEmbed(rows=rows, heads=heads, dim=dim, hash_index=1)
        real_embed.tpu_hash_index = 1
        real_embed.tpu_hbm_op = fake_embed._op
        real_embed.register_buffer("tpu_hbm_table", fake_embed.tpu_hbm_table, persistent=False)
        real_embed.register_buffer("tpu_hbm_scales", fake_embed.tpu_hbm_scales, persistent=False)
        real_embed.register_buffer("tpu_hbm_rank", fake_embed.tpu_hbm_rank, persistent=False)

        engram = _FakeEngram(rows=rows, heads=heads, dim=dim)
        engram.layer_hash_index = 1
        g = torch.Generator().manual_seed(99)
        x14 = torch.randn((rows, 4, 32), generator=g, dtype=torch.bfloat16)
        hash_words = torch.randint(0, 1000, (rows * heads,), generator=g, dtype=torch.int32)
        want = engram.baseline_forward(x14, hash_words)

        # Swap in the real EngramEmbedding (which has no .column_bounds).
        engram.embed = real_embed
        layers = [types.SimpleNamespace(layer_id=i, engram=None) for i in range(16)]
        layers[14].engram = engram

        cases = [
            (
                "local_ids",
                types.SimpleNamespace(layers=layers),
                torch.zeros((rows, 2, heads), dtype=torch.int32),
            ),
            (
                "engram_layout",
                types.SimpleNamespace(
                    layers=layers,
                    engram_layout=types.SimpleNamespace(column_bounds=lambda idx: bounds),
                ),
                None,
            ),
            (
                "hash_words_shape",
                types.SimpleNamespace(layers=layers),
                None,
            ),
        ]
        for mode, model, local_ids in cases:
            with self.subTest(mode=mode):
                sc_wait_fills.clear_state()
                fake_embed.calls = 0
                engram.wkv.calls = 0
                fb = types.SimpleNamespace(
                    tpu_engram_local_ids=local_ids,
                    tpu_engram_staged=(torch.zeros((rows * heads,), dtype=torch.int32), hash_words),
                )
                md = types.SimpleNamespace(selected={1: torch.zeros((rows, 8), dtype=torch.int32)})
                backend = types.SimpleNamespace(get_or_create_metadata=lambda _fb: md)
                try:
                    with (
                        tpu_envs.SGLANG_TPU_DSV41_SC_WAIT_FILLS.override(True),
                        mock.patch(
                            "sglang_tpu.models.deepseek_v41.engram_host.staged_inputs",
                            return_value=(local_ids, fb.tpu_engram_staged),
                        ),
                    ):
                        _, fill2 = sc_wait_fills.before_index_prepare(
                            model, layers[2], torch.randn((rows, 32), dtype=torch.bfloat16), fb
                        )
                        self.assertIsNotNone(fill2)
                        fill2.finish(backend, fb, ratio=1)

                        _, fill8 = sc_wait_fills.before_index_prepare(
                            model, layers[8], torch.randn((rows, 32), dtype=torch.bfloat16), fb
                        )
                        self.assertIsNotNone(fill8)
                        fill8.finish(backend, fb, ratio=1)

                        got = sc_wait_fills.engram_forward_hook(
                            lambda *a, **kw: self.fail("should consume stashed kv"),
                            engram,
                            x14,
                            hash_words.view(rows, heads),
                            fb,
                            input_ids=torch.zeros((rows,), dtype=torch.int32),
                        )
                finally:
                    sc_wait_fills.clear_state()

                self.assertEqual(fake_embed.calls, 1)
                self.assertEqual(engram.wkv.calls, 1)
                np.testing.assert_array_equal(
                    got.view(torch.uint16).numpy(),
                    want.view(torch.uint16).numpy(),
                )


class TestCommitFrontWaitFill(CustomTestCase):
    def test_l14_commit_front_bitwise_parity_all_sim_variants(self):
        from jax import tree_util

        from sglang_tpu.envs import envs as tpu_envs
        from sglang_tpu.experimental.speculative.block_draft_worker import (
            swa_commit_records,
        )
        from sglang_tpu.experimental.speculative.spec_ops import FUSED_ACCEPT
        from sglang_tpu.models.deepseek_v41 import sc_wait_fills

        for bs in (1, 2):
            rows = bs * 6
            for variant in ("sim_dev_top_k", "sim_dev_logits", "sim_top_k", "sim_logits"):
                with self.subTest(bs=bs, variant=variant):
                    sc_wait_fills.clear_state()
                    g = torch.Generator().manual_seed(200 + bs)
                    draft_tokens = torch.randint(10, 500, (bs, 5), generator=g, dtype=torch.int32)
                    seq_lens = torch.randint(100, 1000, (bs,), generator=g, dtype=torch.int32)
                    num_verify_drafts = torch.full((bs,), 5, dtype=torch.int32)
                    live_mask = torch.ones((bs,), dtype=torch.bool)
                    if variant.startswith("sim_dev"):
                        third = torch.tensor([3, 4, 8556380], dtype=torch.int32)
                    else:
                        third = torch.randint(0, 5, (bs,), generator=g, dtype=torch.int32)
                    if variant.endswith("_top_k"):
                        target = torch.randint(10, 500, (rows, 1), generator=g, dtype=torch.int32)
                    else:
                        target = torch.randn((rows, 32), generator=g, dtype=torch.float32)

                    cache_loc = torch.arange(rows, dtype=torch.int32) + 10
                    cache_loc_2d = cache_loc.view(bs, 6)
                    positions = torch.arange(rows, dtype=torch.int32)

                    # Reference (baseline FUSED_ACCEPT + swa_commit_records)
                    accept_inputs = (target, draft_tokens, third, num_verify_drafts, seq_lens, live_mask)
                    want_accept = FUSED_ACCEPT[variant](*accept_inputs)
                    want_swa_loc = swa_commit_records(cache_loc, cache_loc_2d, want_accept.accept_lens)

                    # Build mock commit_in_verify _TraceRecord
                    placeholder_target = torch.zeros_like(target)
                    placeholder_hidden = torch.zeros((rows, 16), dtype=torch.bfloat16)
                    template = (
                        (),
                        dict(
                            target_hidden=placeholder_hidden,
                            cache_loc=cache_loc,
                            positions=positions,
                            cache_loc_2d=cache_loc_2d,
                            accept_variant=variant,
                            accept_inputs=(
                                placeholder_target,
                                draft_tokens,
                                third,
                                num_verify_drafts,
                                seq_lens,
                                live_mask,
                            ),
                        ),
                    )
                    leaves_with_paths, _ = tree_util.tree_flatten_with_path(template)
                    unwired_paths = []
                    unwired_tensors = []
                    for path, leaf in leaves_with_paths:
                        if isinstance(leaf, torch.Tensor) and leaf is not placeholder_hidden and leaf is not placeholder_target:
                            unwired_paths.append(tuple(path))
                            unwired_tensors.append(leaf)

                    record = types.SimpleNamespace(
                        writer_fn=lambda **kw: kw,
                        template=template,
                        paths=tuple(unwired_paths),
                        writer_ctx=None,
                    )
                    events: list[str] = []
                    sc_wait_fills._CPU_BARRIER_SPY[0] = lambda tag, xs: events.append(tag)
                    md = types.SimpleNamespace(
                        selected={1: torch.arange(rows * 8, dtype=torch.int32).reshape(rows, 8)}
                    )
                    backend = types.SimpleNamespace(get_or_create_metadata=lambda fb: md)
                    layers = [types.SimpleNamespace(layer_id=i, engram=None) for i in range(16)]
                    model = types.SimpleNamespace(layers=layers)

                    try:
                        with (
                            tpu_envs.SGLANG_TPU_DSV41_SC_WAIT_FILLS.override(True),
                            mock.patch(
                                "sglang.srt.model_executor.forward_context.set_forward_context",
                                return_value=None,
                            ),
                        ):
                            with sc_wait_fills.armed_commit_front(
                                record, tuple(unwired_tensors), contextlib.nullcontext
                            ) as cf:
                                x14 = torch.randn((rows, 32), dtype=torch.bfloat16)
                                _, fill14 = sc_wait_fills.before_index_prepare(
                                    model, layers[14], x14, None
                                )
                                self.assertIsNotNone(fill14)
                                events.append("L14:select")
                                fill14.finish(backend, None, ratio=1)
                                events.append("L14:gather")
                            self.assertTrue(cf.taken)
                            self.assertIsNotNone(cf.result)
                            got_accept = sc_wait_fills.finish_sim_accept(
                                cf.result, target, draft_tokens, live_mask
                            )
                            got_swa_loc = cf.result.swa_loc
                    finally:
                        sc_wait_fills._CPU_BARRIER_SPY[0] = None
                        sc_wait_fills.clear_state()

                    self.assertEqual(
                        events,
                        [
                            "l14_commit_front:start:L14",
                            "L14:select",
                            "l14_commit_front:end:L14",
                            "L14:gather",
                        ],
                    )
                    # Bitwise equality on EVERY AcceptResult field + swa_loc!
                    for field in (
                        "num_correct_drafts",
                        "bonus_tokens",
                        "accept_tokens",
                        "accept_lens",
                        "next_seq_lens",
                        "window_tokens",
                        "window_seq_lens",
                        "last_steps",
                    ):
                        w = getattr(want_accept, field)
                        g_val = getattr(got_accept, field)
                        self.assertEqual(g_val.dtype, w.dtype, f"dtype mismatch on {field}")
                        np.testing.assert_array_equal(g_val.numpy(), w.numpy(), err_msg=field)
                    np.testing.assert_array_equal(got_swa_loc.numpy(), want_swa_loc.numpy())

    def test_commit_front_fallback_when_l14_not_reached(self):
        from sglang_tpu.envs import envs as tpu_envs
        from sglang_tpu.models.deepseek_v41 import sc_wait_fills

        sc_wait_fills.clear_state()
        t0 = torch.tensor([1, 2], dtype=torch.int32)
        record = types.SimpleNamespace(writer_fn=None, template=((), {}), paths=(), writer_ctx=None)
        with tpu_envs.SGLANG_TPU_DSV41_SC_WAIT_FILLS.override(True):
            with sc_wait_fills.armed_commit_front(record, (t0,), contextlib.nullcontext) as cf:
                pass  # L14 never called
            self.assertFalse(cf.taken)
            self.assertIsNone(cf.result)
            self.assertEqual(cf.fenced_unwired, (t0,))

    def test_commit_front_reuses_precomputed_swa_plans_and_zero_recompute(self):
        from jax import tree_util

        from sglang_tpu.envs import envs as tpu_envs
        from sglang_tpu.models.deepseek_v41 import dspark, sc_wait_fills
        from sglang_tpu.models.deepseek_v41.ops import csa2

        sc_wait_fills.clear_state()
        bs, rows = 2, 12
        g = torch.Generator().manual_seed(303)
        draft_tokens = torch.randint(10, 500, (bs, 5), generator=g, dtype=torch.int32)
        seq_lens = torch.randint(100, 1000, (bs,), generator=g, dtype=torch.int32)
        num_verify_drafts = torch.full((bs,), 5, dtype=torch.int32)
        live_mask = torch.ones((bs,), dtype=torch.bool)
        third = torch.tensor([3, 4, 8556380], dtype=torch.int32)
        target = torch.randint(10, 500, (rows, 1), generator=g, dtype=torch.int32)
        cache_loc = torch.arange(rows, dtype=torch.int32) + 10
        cache_loc_2d = cache_loc.view(bs, 6)
        positions = torch.arange(rows, dtype=torch.int32)
        hidden = torch.randn((rows, 8), generator=g, dtype=torch.bfloat16)

        # Fake 2-stage draft model + KV pool with identical page shapes.
        pages = [torch.zeros((4, 8), dtype=torch.bfloat16) for _ in range(2)]
        pool = types.SimpleNamespace(get_swa_pages=lambda lid: pages[lid])

        def _make_stage(lid: int):
            attn = types.SimpleNamespace(
                layer_id=lid,
                wkv=lambda x: (x, None),
                kv_norm=lambda x: x,
                freqs_cis=torch.ones((1, 8)),
            )
            return types.SimpleNamespace(self_attn=attn)

        draft_model = types.SimpleNamespace(
            stages=[_make_stage(0), _make_stage(1)],
            project_target_hidden=lambda h: h,
        )

        plan_calls: list[torch.Tensor] = []
        publish_calls: list[tuple] = []

        def fake_swa_plan(p, records):
            plan_calls.append(records.clone())
            return (
                records + 1,
                records + 2,
                torch.tensor(0, dtype=torch.int32),
                records + 3,
                records + 4,
            )

        def fake_publish_swa_planned(p, plan, kv):
            publish_calls.append(plan)
            return p + 1

        placeholder_target = torch.zeros_like(target)
        placeholder_hidden = torch.zeros_like(hidden)
        template = (
            (),
            dict(
                target_hidden=placeholder_hidden,
                cache_loc=cache_loc,
                positions=positions,
                cache_loc_2d=cache_loc_2d,
                accept_variant="sim_dev_top_k",
                accept_inputs=(
                    placeholder_target,
                    draft_tokens,
                    third,
                    num_verify_drafts,
                    seq_lens,
                    live_mask,
                ),
            ),
        )
        leaves_with_paths, _ = tree_util.tree_flatten_with_path(template)
        unwired_paths, unwired_tensors = [], []
        for path, leaf in leaves_with_paths:
            if isinstance(leaf, torch.Tensor) and leaf is not placeholder_hidden and leaf is not placeholder_target:
                unwired_paths.append(tuple(path))
                unwired_tensors.append(leaf)

        # Closure without __self__ (mimics torch.no_grad + rank_input wrapper)
        record = types.SimpleNamespace(
            writer_fn=lambda **kw: kw,
            template=template,
            paths=tuple(unwired_paths),
            writer_ctx=None,
            writer_model=draft_model,
            writer_kv_pool=pool,
        )
        md = types.SimpleNamespace(selected={1: torch.zeros((rows, 8), dtype=torch.int32)})
        backend = types.SimpleNamespace(get_or_create_metadata=lambda fb: md)
        layers = [types.SimpleNamespace(layer_id=i, engram=None) for i in range(16)]
        model = types.SimpleNamespace(layers=layers)

        try:
            with (
                tpu_envs.SGLANG_TPU_DSV41_SC_WAIT_FILLS.override(True),
                mock.patch.object(dspark, "_draft_kv_swa_plan", return_value=True),
                mock.patch.object(dspark, "apply_rope", side_effect=lambda x, pos, f: x),
                mock.patch.object(csa2, "swa_plan", side_effect=fake_swa_plan),
                mock.patch.object(csa2, "publish_swa_planned", side_effect=fake_publish_swa_planned),
                mock.patch(
                    "sglang.srt.model_executor.forward_context.set_forward_context",
                    return_value=None,
                ),
            ):
                with sc_wait_fills.armed_commit_front(
                    record, tuple(unwired_tensors), contextlib.nullcontext
                ) as cf:
                    _, fill14 = sc_wait_fills.before_index_prepare(
                        model, layers[14], torch.randn((rows, 32), dtype=torch.bfloat16), None
                    )
                    self.assertIsNotNone(fill14)
                    # swa_plan ran ONCE inside L14 fill!
                    self.assertEqual(len(plan_calls), 1)
                    fill14.finish(backend, None, ratio=1)

                self.assertIsNotNone(cf.result)
                self.assertEqual(len(cf.result.swa_plans), 1)
                with sc_wait_fills.use_commit_front(cf.result):
                    dspark.write_target_hidden_kv(
                        draft_model,
                        main_hidden=hidden,
                        swa_loc=cf.result.swa_loc,
                        positions=positions,
                        pool=pool,
                    )
                # ZERO recomputation of swa_plan inside write_target_hidden_kv!
                self.assertEqual(len(plan_calls), 1)
                # Both stages published using the exact precomputed plan!
                self.assertEqual(len(publish_calls), 2)
                for p in publish_calls:
                    np.testing.assert_array_equal(p[0].numpy(), (cf.result.swa_loc + 1).numpy())
        finally:
            sc_wait_fills.clear_state()


if __name__ == "__main__":
    unittest.main()
