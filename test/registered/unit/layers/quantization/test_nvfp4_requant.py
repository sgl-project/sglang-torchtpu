"""NVFP4 expert requantization to coarse block scales (Muse block-256 & load-time W4A8)."""

import importlib.util
import sys
import types
import unittest
from unittest import mock

import torch

from sglang.test.ci.ci_register import register_cpu_ci, register_tpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.moe.nvfp4_requant import (
    requant_nvfp4_blocks,
    requant_nvfp4_checkpoint_blocks,
    resolve_nvfp4_requant_block_size,
)

register_cpu_ci(est_time=10, suite="base-a-test-cpu")
register_tpu_ci(est_time=10, suite="stage-a-test-tpu-unit", chips=1)

E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def _decode(packed: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    codes = torch.stack((packed & 0xF, packed >> 4), dim=-1).reshape(
        *packed.shape[:-1], -1
    )
    v = E2M1[(codes & 7).long()] * torch.where(codes >= 8, -1.0, 1.0)
    return v * scale.float().repeat_interleave(packed.shape[1] // scale.shape[1], dim=1)


def _decode_checkpoint(
    packed: torch.Tensor,
    scale: torch.Tensor,
    global_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    codes = torch.stack((packed & 0xF, packed >> 4), dim=-1).reshape(
        *packed.shape[:-1], -1
    )
    v = E2M1[(codes & 7).long()] * torch.where(codes >= 8, -1.0, 1.0)
    s = scale.float()
    if global_scale is not None:
        gs = global_scale.float()
        if gs.ndim == 2 and gs.shape[1] > 1:
            half = s.shape[1] // 2
            s = torch.cat(
                (s[:, :half] * gs[:, 0:1, None], s[:, half:] * gs[:, 1:2, None]),
                dim=1,
            )
        else:
            s = s * gs.reshape(gs.shape[0], -1)[:, 0, None, None]
    return v * s.repeat_interleave(codes.shape[-1] // s.shape[-1], dim=-1)


def _reference(packed: torch.Tensor, scale: torch.Tensor, block: int):
    """Nearest e2m1 by argmin over the magnitudes, ties to the even code."""
    w = _decode(packed, scale)
    e, k, n = w.shape
    wb = w.reshape(e, k // block, block, n)
    sb = (wb.abs().amax(dim=2) / 6.0).to(torch.bfloat16)
    q = (wb / torch.where(sb.float() > 0, sb.float(), 1.0)[:, :, None]).clamp(-6, 6)
    d = (q.abs()[..., None] - E2M1).abs()
    near = d == d.amin(dim=-1, keepdim=True)
    idx = torch.where(near, torch.arange(8) % 2, 2).argmin(dim=-1)
    codes = (idx | torch.where(q < 0, 8, 0)).to(torch.uint8).reshape(e, k, n // 2, 2)
    return codes[..., 0] | (codes[..., 1] << 4), sb


def _reference_checkpoint(
    packed: torch.Tensor,
    scale: torch.Tensor,
    block: int,
    *,
    scale_dtype: torch.dtype = torch.bfloat16,
    global_scale: torch.Tensor | None = None,
):
    w = _decode_checkpoint(packed, scale, global_scale)
    e, n, k = w.shape
    wb = w.reshape(e, n, k // block, block)
    sb = (wb.abs().amax(dim=-1) / 6.0).to(scale_dtype)
    sbf = sb.float()
    q = (wb / torch.where(sbf > 0, sbf, 1.0)[..., None]).clamp(-6, 6)
    d = (q.abs()[..., None] - E2M1).abs()
    near = d == d.amin(dim=-1, keepdim=True)
    idx = torch.where(near, torch.arange(8) % 2, 2).argmin(dim=-1)
    codes = (idx | torch.where(q < 0, 8, 0)).to(torch.uint8).reshape(e, n, k // 2, 2)
    return codes[..., 0] | (codes[..., 1] << 4), sb


def _make_checkpoint_layer(
    *,
    experts: int = 4,
    hidden: int = 512,
    intermediate: int = 512,
    group_size: int = 16,
    seed: int = 11,
) -> torch.nn.Module:
    g = torch.Generator().manual_seed(seed)
    layer = torch.nn.Module()
    layer.moe_runner_config = types.SimpleNamespace(
        is_gated=True, activation="silu", routed_scaling_factor=None
    )

    def _param(t: torch.Tensor) -> torch.nn.Parameter:
        return torch.nn.Parameter(t, requires_grad=False)

    layer.register_parameter(
        "w13_weight",
        _param(
            torch.randint(
                0,
                256,
                (experts, 2 * intermediate, hidden // 2),
                dtype=torch.uint8,
                generator=g,
            )
        ),
    )
    layer.register_parameter(
        "w2_weight",
        _param(
            torch.randint(
                0,
                256,
                (experts, hidden, intermediate // 2),
                dtype=torch.uint8,
                generator=g,
            )
        ),
    )
    layer.register_parameter(
        "w13_weight_scale",
        _param(
            (
                torch.rand(
                    experts, 2 * intermediate, hidden // group_size, generator=g
                )
                * 16.0
                + 0.5
            ).to(torch.float8_e4m3fn)
        ),
    )
    layer.register_parameter(
        "w2_weight_scale",
        _param(
            (
                torch.rand(experts, hidden, intermediate // group_size, generator=g)
                * 16.0
                + 0.5
            ).to(torch.float8_e4m3fn)
        ),
    )
    layer.register_parameter(
        "w13_weight_scale_2",
        _param(torch.rand(experts, 2, generator=g) * 0.02 + 0.01),
    )
    layer.register_parameter(
        "w2_weight_scale_2",
        _param(torch.rand(experts, generator=g) * 0.02 + 0.01),
    )
    layer.register_parameter("w13_input_scale", _param(torch.ones(experts, 2)))
    layer.register_parameter("w2_input_scale", _param(torch.ones(experts)))
    return layer


class TestNvfp4Requant(CustomTestCase):
    def _random(self, e=3, k=512, n=256, seed=0):
        g = torch.Generator().manual_seed(seed)
        packed = torch.randint(0, 256, (e, k, n // 2), dtype=torch.uint8, generator=g)
        scale = (torch.rand(e, k // 16, n, generator=g) + 0.25).to(torch.bfloat16)
        return packed, scale

    def test_matches_argmin_reference(self):
        for seed in range(3):
            packed, scale = self._random(seed=seed)
            codes, sb = requant_nvfp4_blocks(packed, scale, 256)
            ref_codes, ref_sb = _reference(packed, scale, 256)
            self.assertEqual(sb.shape, (3, 2, 256))
            self.assertTrue(torch.equal(sb, ref_sb))
            self.assertTrue(torch.equal(codes, ref_codes))

    def test_one_scale_per_block_is_lossless(self):
        """Blocks whose 16 scales already agree (and reach the e2m1 max) requantize to
        themselves."""
        packed, _ = self._random(seed=7)
        packed[:, ::256, :] = (
            0x77  # +6 in both nibbles: every column's block amax is 6 s
        )
        scale = torch.full((3, 512 // 16, 256), 0.375, dtype=torch.bfloat16)
        codes, sb = requant_nvfp4_blocks(packed, scale, 256)
        self.assertTrue(torch.equal(_decode(codes, sb), _decode(packed, scale)))

    def test_ties_round_to_even(self):
        packed = torch.zeros(1, 256, 1, dtype=torch.uint8)
        packed[0, 0, 0] = (
            0x77  # column 0 and 1 amax 6 -> block scale = the stored scale
        )
        scale = torch.ones(1, 16, 2, dtype=torch.bfloat16)
        scale[0, 1] = 0.5  # rows 16..31: 0.5 x 1.5 = 0.75 and 0.5 x 5 is not a code
        packed[0, 16, 0] = 0x33  # 1.5 x 0.5 = 0.75: a tie between 0.5 and 1.0 -> 1.0
        packed[0, 17, 0] = 0x11  # 0.5 x 0.5 = 0.25: a tie between 0 and 0.5 -> 0
        codes, _ = requant_nvfp4_blocks(packed, scale, 256)
        self.assertEqual(int(codes[0, 16, 0]), 0x22)
        self.assertEqual(int(codes[0, 17, 0]), 0x00)

    def test_resolve_requant_block_size(self):
        self.assertEqual(resolve_nvfp4_requant_block_size(8192, 2048, 16, None), 16)
        self.assertEqual(resolve_nvfp4_requant_block_size(8192, 2048, 16, "auto"), 512)
        self.assertEqual(resolve_nvfp4_requant_block_size(1024, 512, 16, "auto"), 512)
        self.assertEqual(resolve_nvfp4_requant_block_size(768, 512, 16, "auto"), 256)
        self.assertEqual(resolve_nvfp4_requant_block_size(1024, 256, 16, "auto"), 256)
        self.assertEqual(resolve_nvfp4_requant_block_size(384, 256, 16, "auto"), 16)
        self.assertEqual(resolve_nvfp4_requant_block_size(8192, 2048, 256, "auto"), 256)
        self.assertEqual(resolve_nvfp4_requant_block_size(8192, 2048, 512, "auto"), 512)
        self.assertEqual(resolve_nvfp4_requant_block_size(1024, 512, 16, 256), 256)
        self.assertEqual(resolve_nvfp4_requant_block_size(1024, 512, 16, 512), 512)
        for bad_target in (True, 128, "invalid"):
            with self.assertRaises(ValueError):
                resolve_nvfp4_requant_block_size(1024, 512, 16, bad_target)
        with self.assertRaises(ValueError):
            resolve_nvfp4_requant_block_size(768, 512, 16, 512)

    def test_checkpoint_requant_matches_reference_block256_and_block512(self):
        g = torch.Generator().manual_seed(17)
        e, n, k = 3, 16, 512
        packed = torch.randint(0, 256, (e, n, k // 2), dtype=torch.uint8, generator=g)
        scale = (torch.rand(e, n, k // 16, generator=g) * 16.0 + 0.5).to(
            torch.float8_e4m3fn
        )
        gs_w13 = torch.rand(e, 2, generator=g) * 0.05 + 0.01
        gs_w2 = torch.rand(e, generator=g) * 0.05 + 0.01

        for block in (256, 512):
            for scale_dtype in (torch.bfloat16, torch.float32):
                for gs in (None, gs_w13, gs_w2):
                    with self.subTest(
                        block=block,
                        scale_dtype=scale_dtype,
                        gs_ndim=None if gs is None else gs.ndim,
                    ):
                        codes, sb = requant_nvfp4_checkpoint_blocks(
                            packed,
                            scale,
                            block,
                            scale_dtype=scale_dtype,
                            global_scale=gs,
                        )
                        ref_codes, ref_sb = _reference_checkpoint(
                            packed,
                            scale,
                            block,
                            scale_dtype=scale_dtype,
                            global_scale=gs,
                        )
                        self.assertEqual(sb.shape, (e, n, k // block))
                        self.assertEqual(sb.dtype, scale_dtype)
                        self.assertTrue(torch.equal(sb, ref_sb))
                        if scale_dtype == torch.bfloat16:
                            self.assertTrue(torch.equal(codes, ref_codes))
                        else:
                            # fp32 amax/6 has 24-bit mantissa, so mid*sbf vs wb/sbf
                            # can differ by 1 ULP right on an exact E2M1 midpoint;
                            # reconstruction error vs the exact block-16 value matches.
                            w_exact = _decode_checkpoint(packed, scale, gs)
                            err_got = (_decode_checkpoint(codes, sb) - w_exact).abs()
                            err_ref = (
                                _decode_checkpoint(ref_codes, ref_sb) - w_exact
                            ).abs()
                            self.assertLess(
                                float((err_got - err_ref).abs().max().item()), 1e-5
                            )

    def test_checkpoint_requant_zero_and_tiny_rows_finite(self):
        packed = torch.zeros(2, 4, 256, dtype=torch.uint8)
        scale = torch.zeros(2, 4, 32, dtype=torch.float32)
        packed[1, 0, :] = 0x19  # -0.5 and +0.5 codes with subnormal scale
        scale[1, 0, :] = 1e-40
        codes, sb = requant_nvfp4_checkpoint_blocks(
            packed, scale, 512, scale_dtype=torch.bfloat16
        )
        self.assertTrue(torch.isfinite(sb.float()).all())
        self.assertEqual(float(sb.float().abs().max().item()), 0.0)
        deq = _decode_checkpoint(codes, sb)
        self.assertTrue(torch.isfinite(deq).all())
        self.assertEqual(float(deq.abs().max().item()), 0.0)

    def test_checkpoint_requant_numerical_accuracy_bounds(self):
        g = torch.Generator().manual_seed(42)
        e, n, k = 2, 64, 512
        w_f32 = torch.randn(e, n, k, generator=g) * 0.1
        # Quantize Gaussian weights to block-16 NVFP4 (e4m3 block scales + fp32 global).
        fmax = float(torch.finfo(torch.float8_e4m3fn).max)
        gs = (w_f32.abs().amax(dim=(1, 2)) / (6.0 * fmax)).clamp(min=1e-12)
        blocks = w_f32.view(e, n, k // 16, 16)
        s16 = (
            (blocks.abs().amax(dim=-1) / (6.0 * gs[:, None, None])).clamp(max=fmax)
        ).to(torch.float8_e4m3fn)
        eff = (s16.float() * gs[:, None, None]).clamp(min=1e-12)
        q = (blocks / eff.unsqueeze(-1)).clamp(-6.0, 6.0)
        d = (q.abs()[..., None] - E2M1).abs()
        idx = d.argmin(dim=-1).to(torch.uint8)
        c16 = (idx | ((q < 0).to(torch.uint8) << 3)).view(e, n, k // 2, 2)
        p16 = c16[..., 0] | (c16[..., 1] << 4)
        ref_b16 = _decode_checkpoint(p16, s16, gs)
        x = torch.randn(16, k, generator=g)

        for block, min_w_cos, min_y_cos in ((256, 0.95, 0.97), (512, 0.94, 0.96)):
            with self.subTest(block=block):
                p_new, s_new = requant_nvfp4_checkpoint_blocks(
                    p16, s16, block, scale_dtype=torch.bfloat16, global_scale=gs
                )
                w_new = _decode_checkpoint(p_new, s_new)
                w_cos = torch.nn.functional.cosine_similarity(
                    w_new.flatten(), ref_b16.flatten(), dim=0
                ).item()
                y_ref = torch.einsum("mk,enk->emn", x, ref_b16)
                y_new = torch.einsum("mk,enk->emn", x, w_new)
                y_cos = torch.nn.functional.cosine_similarity(
                    y_new.flatten(), y_ref.flatten(), dim=0
                ).item()
                self.assertGreater(w_cos, min_w_cos)
                self.assertGreater(y_cos, min_y_cos)


@unittest.skipUnless(importlib.util.find_spec("jax"), "requires JAX")
class TestNvfp4PrepareRequant(CustomTestCase):
    def test_prepare_auto_requant_gmm_v2_and_fused_rs(self):
        from sglang_tpu import fp4_moe

        for use_fused_rs in (False, True):
            with self.subTest(use_fused_rs=use_fused_rs):
                layer = _make_checkpoint_layer(
                    experts=4, hidden=512, intermediate=512, group_size=16, seed=19
                )
                ref_w13, ref_s13 = requant_nvfp4_checkpoint_blocks(
                    layer.w13_weight.data,
                    layer.w13_weight_scale.data,
                    512,
                    scale_dtype=torch.bfloat16,
                    global_scale=layer.w13_weight_scale_2.data,
                )
                ref_w2, ref_s2 = requant_nvfp4_checkpoint_blocks(
                    layer.w2_weight.data,
                    layer.w2_weight_scale.data,
                    512,
                    scale_dtype=torch.bfloat16,
                    global_scale=layer.w2_weight_scale_2.data,
                )
                old_storages = [
                    layer.w13_weight.data.untyped_storage(),
                    layer.w13_weight_scale.data.untyped_storage(),
                    layer.w2_weight.data.untyped_storage(),
                    layer.w2_weight_scale.data.untyped_storage(),
                ]
                fused_rs_mod = types.SimpleNamespace(prepare_fused_moe_rs=mock.Mock())
                # Force multiple chunks (2 experts/chunk) to exercise chunk concat.
                with (
                    mock.patch.object(
                        fp4_moe, "_REQUANT_CHUNK_TARGET_BYTES", 2 * 1024 * 512 * 4
                    ),
                    mock.patch.dict(
                        sys.modules,
                        {"sglang_tpu.moe.pallas.fused_moe_rs_op": fused_rs_mod},
                    ),
                    mock.patch.object(
                        fp4_moe, "_materialize_packed_fp4", side_effect=lambda x: x
                    ),
                ):
                    fp4_moe.prepare_tpu_nvfp4_moe_weights(
                        layer,
                        group_size=16,
                        scale_dtype=torch.bfloat16,
                        use_fused_rs=use_fused_rs,
                        requant_group_size="auto",
                    )

                for st in old_storages:
                    self.assertEqual(st.nbytes(), 0)
                self.assertEqual(fp4_moe.qblock_layout(layer), 0)
                for name in (
                    "w13_weight_scale_2",
                    "w2_weight_scale_2",
                    "w13_input_scale",
                    "w2_input_scale",
                ):
                    self.assertIsNone(layer._parameters[name])

                if use_fused_rs:
                    self.assertTrue(
                        torch.equal(
                            layer.w13_weight, fp4_moe._transpose_packed_fp4(ref_w13)
                        )
                    )
                    self.assertTrue(
                        torch.equal(
                            layer.w2_weight, fp4_moe._transpose_packed_fp4(ref_w2)
                        )
                    )
                    self.assertTrue(
                        torch.equal(
                            layer.w13_weight_scale, ref_s13.permute(0, 2, 1).contiguous()
                        )
                    )
                    self.assertTrue(
                        torch.equal(
                            layer.w2_weight_scale, ref_s2.permute(0, 2, 1).contiguous()
                        )
                    )
                else:
                    self.assertIsNone(layer.w13_weight_scale._base)
                    self.assertIsNone(layer.w2_weight_scale._base)
                    self.assertTrue(
                        torch.equal(
                            layer.w13_weight, ref_w13.permute(0, 2, 1).contiguous()
                        )
                    )
                    self.assertTrue(
                        torch.equal(
                            layer.w2_weight, ref_w2.permute(0, 2, 1).contiguous()
                        )
                    )
                    self.assertTrue(
                        torch.equal(
                            layer.w13_weight_scale,
                            ref_s13.permute(0, 2, 1).contiguous().unsqueeze(2),
                        )
                    )
                    self.assertTrue(
                        torch.equal(
                            layer.w2_weight_scale,
                            ref_s2.permute(0, 2, 1).contiguous().unsqueeze(2),
                        )
                    )

    def test_prepare_auto_requant_padding_block256_and_fallback(self):
        from sglang_tpu import fp4_moe

        # I=256 padded to align_to=512 -> w2 padded along K before block-512 requant.
        padded_layer = _make_checkpoint_layer(
            experts=2, hidden=512, intermediate=256, group_size=16, seed=21
        )
        fp4_moe.prepare_tpu_nvfp4_moe_weights(
            padded_layer,
            group_size=16,
            align_to=512,
            scale_dtype=torch.bfloat16,
            use_fused_rs=False,
            requant_group_size="auto",
        )
        self.assertEqual(tuple(padded_layer.w13_weight_scale.shape), (2, 1, 1, 1024))
        self.assertEqual(tuple(padded_layer.w2_weight_scale.shape), (2, 1, 1, 512))
        # Padded K rows [256..512) of w2 must remain zero codes.
        self.assertEqual(int(padded_layer.w2_weight[:, 128:, :].sum().item()), 0)

        # H=768, I=256 (align_to=256) -> block-256.
        b256_layer = _make_checkpoint_layer(
            experts=2, hidden=768, intermediate=256, group_size=16, seed=22
        )
        fp4_moe.prepare_tpu_nvfp4_moe_weights(
            b256_layer,
            group_size=16,
            align_to=256,
            scale_dtype=torch.bfloat16,
            use_fused_rs=False,
            requant_group_size="auto",
        )
        self.assertEqual(tuple(b256_layer.w13_weight_scale.shape), (2, 3, 1, 512))
        self.assertEqual(tuple(b256_layer.w2_weight_scale.shape), (2, 1, 1, 768))

        # H=384, I=256 (align_to=256) -> non-divisible fallback to block-16.
        fallback_layer = _make_checkpoint_layer(
            experts=2, hidden=384, intermediate=256, group_size=16, seed=23
        )
        fp4_moe.prepare_tpu_nvfp4_moe_weights(
            fallback_layer,
            group_size=16,
            align_to=256,
            scale_dtype=torch.bfloat16,
            use_fused_rs=False,
            requant_group_size="auto",
        )
        self.assertEqual(tuple(fallback_layer.w13_weight_scale.shape), (2, 24, 1, 512))
        self.assertEqual(tuple(fallback_layer.w2_weight_scale.shape), (2, 16, 1, 384))

    def test_prepare_default_preserves_block16(self):
        from sglang_tpu import fp4_moe

        layer = _make_checkpoint_layer(
            experts=2, hidden=512, intermediate=512, group_size=16, seed=24
        )
        fp4_moe.prepare_tpu_nvfp4_moe_weights(
            layer,
            group_size=16,
            scale_dtype=torch.bfloat16,
            use_fused_rs=False,
        )
        self.assertEqual(tuple(layer.w13_weight_scale.shape), (2, 32, 1, 1024))
        self.assertEqual(tuple(layer.w2_weight_scale.shape), (2, 32, 1, 512))


if __name__ == "__main__":
    unittest.main()
