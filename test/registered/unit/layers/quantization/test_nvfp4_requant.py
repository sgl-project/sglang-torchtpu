# SPDX-License-Identifier: Apache-2.0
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
    fold_checkpoint_global_scale,
    requant_nvfp4_blocks,
    requant_nvfp4_checkpoint_blocks,
    resolve_nvfp4_requant_block_size,
)

register_cpu_ci(est_time=10, suite="base-a-test-cpu")
register_tpu_ci(est_time=10, suite="stage-a-test-tpu-unit", chips=1)

E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def _detect_tpu() -> bool:
    if importlib.util.find_spec("torch_tpu") is None:
        return False
    try:
        import torch_tpu  # noqa: F401

        torch.empty(1, device="tpu")
        return True
    except Exception:
        return False


_TPU_AVAILABLE = _detect_tpu()


def _unpack_e2m1(packed: torch.Tensor) -> torch.Tensor:
    codes = torch.stack((packed & 0xF, packed >> 4), dim=-1).reshape(
        *packed.shape[:-1], -1
    )
    return E2M1[(codes & 7).long()] * torch.where(codes >= 8, -1.0, 1.0)


def _decode(packed: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return _unpack_e2m1(packed) * scale.float().repeat_interleave(
        packed.shape[1] // scale.shape[1], dim=1
    )


def _decode_checkpoint(
    packed: torch.Tensor,
    scale: torch.Tensor,
    global_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    v = _unpack_e2m1(packed)
    s = fold_checkpoint_global_scale(scale, global_scale)
    return v * s.repeat_interleave(v.shape[-1] // s.shape[-1], dim=-1)


def _quantize_e2m1_ref(
    wb: torch.Tensor,
    *,
    block_dim: int,
    scale_dtype: torch.dtype,
    out_shape: tuple[int, ...],
) -> tuple[torch.Tensor, torch.Tensor]:
    raw_sb = wb.abs().amax(dim=block_dim) / 6.0
    if scale_dtype == torch.float8_e4m3fn:
        raw_sb = raw_sb.clamp(max=float(torch.finfo(scale_dtype).max))
    sb = raw_sb.to(scale_dtype)
    sbf = sb.float()
    q = (wb / torch.where(sbf > 0, sbf, 1.0).unsqueeze(block_dim)).clamp(-6, 6)
    d = (q.abs()[..., None] - E2M1).abs()
    near = d == d.amin(dim=-1, keepdim=True)
    idx = torch.where(near, torch.arange(8) % 2, 2).argmin(dim=-1)
    codes = (idx | torch.where(q < 0, 8, 0)).to(torch.uint8).reshape(*out_shape, 2)
    return codes[..., 0] | (codes[..., 1] << 4), sb


def _reference(packed: torch.Tensor, scale: torch.Tensor, block: int):
    """Nearest e2m1 by argmin over the magnitudes, ties to the even code."""
    w = _decode(packed, scale)
    e, k, n = w.shape
    return _quantize_e2m1_ref(
        w.reshape(e, k // block, block, n),
        block_dim=2,
        scale_dtype=torch.bfloat16,
        out_shape=(e, k, n // 2),
    )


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
    return _quantize_e2m1_ref(
        w.reshape(e, n, k // block, block),
        block_dim=3,
        scale_dtype=scale_dtype,
        out_shape=(e, n, k // 2),
    )


def _make_checkpoint_layer(
    *,
    experts: int = 4,
    hidden: int = 512,
    intermediate: int = 512,
    seed: int = 11,
    device: str | torch.device = "cpu",
) -> torch.nn.Module:
    g = torch.Generator().manual_seed(seed)
    layer = torch.nn.Module()
    layer.moe_runner_config = types.SimpleNamespace(
        is_gated=True, activation="silu", routed_scaling_factor=None
    )
    f8 = torch.float8_e4m3fn
    tensors = {
        "w13_weight": torch.randint(
            0,
            256,
            (experts, 2 * intermediate, hidden // 2),
            dtype=torch.uint8,
            generator=g,
        ),
        "w2_weight": torch.randint(
            0, 256, (experts, hidden, intermediate // 2), dtype=torch.uint8, generator=g
        ),
        "w13_weight_scale": (
            torch.rand(experts, 2 * intermediate, hidden // 16, generator=g) * 16.0
            + 0.5
        ).to(f8),
        "w2_weight_scale": (
            torch.rand(experts, hidden, intermediate // 16, generator=g) * 16.0 + 0.5
        ).to(f8),
        "w13_weight_scale_2": torch.rand(experts, 2, generator=g) * 0.02 + 0.01,
        "w2_weight_scale_2": torch.rand(experts, generator=g) * 0.02 + 0.01,
        "w13_input_scale": torch.ones(experts, 2),
        "w2_input_scale": torch.ones(experts),
    }
    for name, tensor in tensors.items():
        layer.register_parameter(
            name, torch.nn.Parameter(tensor.to(device), requires_grad=False)
        )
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
        for hidden, inter, src, auto, expected in (
            (8192, 2048, 16, False, 16),
            (8192, 2048, 16, True, 512),
            (768, 512, 16, True, 256),
            (1024, 256, 16, True, 256),
            (384, 256, 16, True, 16),
            (8192, 2048, 256, True, 256),
            (8192, 2048, 512, True, 512),
        ):
            self.assertEqual(
                resolve_nvfp4_requant_block_size(
                    hidden_size=hidden,
                    intermediate_size=inter,
                    source_group_size=src,
                    auto_requant=auto,
                ),
                expected,
            )

    def test_checkpoint_requant_matches_reference(self):
        g = torch.Generator().manual_seed(17)
        e, n, k = 3, 16, 512
        packed = torch.randint(0, 256, (e, n, k // 2), dtype=torch.uint8, generator=g)
        scale = (torch.rand(e, n, k // 16, generator=g) * 16.0 + 0.5).to(
            torch.float8_e4m3fn
        )
        gs_w13 = torch.rand(e, 2, generator=g) * 0.05 + 0.01
        gs_w2 = torch.rand(e, generator=g) * 0.05 + 0.01
        # Large global scale pushes raw_scale > 448 to exercise fp8 clamp.
        packed_clamp = packed.clone()
        packed_clamp[:, :, 0] = 0x77

        for block, scale_dtype, p_in, gs in (
            (512, torch.bfloat16, packed, gs_w13),
            (256, torch.bfloat16, packed, gs_w2),
            (512, torch.float32, packed, None),
            (256, torch.float8_e4m3fn, packed_clamp, torch.full((e,), 100.0)),
        ):
            with self.subTest(block=block, scale_dtype=scale_dtype):
                codes, sb = requant_nvfp4_checkpoint_blocks(
                    p_in, scale, block, scale_dtype=scale_dtype, global_scale=gs
                )
                ref_codes, ref_sb = _reference_checkpoint(
                    p_in, scale, block, scale_dtype=scale_dtype, global_scale=gs
                )
                self.assertEqual(sb.shape, (e, n, k // block))
                self.assertEqual(sb.dtype, scale_dtype)
                self.assertTrue(torch.isfinite(sb.float()).all())
                self.assertTrue(torch.equal(sb, ref_sb))
                if scale_dtype != torch.float32:
                    self.assertTrue(torch.equal(codes, ref_codes))
                else:
                    w_exact = _decode_checkpoint(p_in, scale, gs)
                    err_got = (_decode_checkpoint(codes, sb) - w_exact).abs()
                    err_ref = (_decode_checkpoint(ref_codes, ref_sb) - w_exact).abs()
                    self.assertLess(float((err_got - err_ref).abs().max().item()), 1e-5)

    def test_checkpoint_requant_zero_tiny_and_input_validation(self):
        packed = torch.zeros(2, 4, 256, dtype=torch.uint8)
        scale = torch.zeros(2, 4, 32, dtype=torch.float32)
        packed[1, 0, :] = 0x19  # -0.5 and +0.5 codes with subnormal scale
        scale[1, 0, :] = 1e-40
        codes, sb = requant_nvfp4_checkpoint_blocks(
            packed, scale, 512, scale_dtype=torch.bfloat16
        )
        self.assertTrue(torch.isfinite(sb.float()).all())
        self.assertEqual(float(sb.float().abs().max().item()), 0.0)
        self.assertEqual(float(_decode_checkpoint(codes, sb).abs().max().item()), 0.0)

        for p_bad, s_bad, gs_bad in (
            (packed.to(torch.int8), scale, None),
            (packed, scale[:, :1, :], None),
            (packed, torch.zeros(2, 4, 0), None),
            (packed, scale, torch.ones(3)),
            (packed, scale, torch.ones(2, 3)),
            (packed[:, :3, :], scale[:, :3, :], torch.ones(2, 2)),
        ):
            with self.assertRaises(ValueError):
                requant_nvfp4_checkpoint_blocks(p_bad, s_bad, 512, global_scale=gs_bad)


@unittest.skipUnless(importlib.util.find_spec("jax"), "requires JAX")
class TestNvfp4PrepareRequant(CustomTestCase):
    def _assert_prepared_matches_ref(
        self, layer, fp4_moe, ref_w13, ref_s13, ref_w2, ref_s2, *, use_fused_rs: bool
    ):
        if use_fused_rs:
            pairs = (
                (
                    layer.w13_weight.view(torch.uint8).cpu(),
                    fp4_moe._transpose_packed_fp4(ref_w13),
                ),
                (
                    layer.w2_weight.view(torch.uint8).cpu(),
                    fp4_moe._transpose_packed_fp4(ref_w2),
                ),
                (
                    layer.w13_weight_scale.cpu(),
                    ref_s13.permute(0, 2, 1).contiguous(),
                ),
                (
                    layer.w2_weight_scale.cpu(),
                    ref_s2.permute(0, 2, 1).contiguous(),
                ),
            )
        else:
            self.assertIsNone(layer.w13_weight_scale._base)
            self.assertIsNone(layer.w2_weight_scale._base)
            pairs = (
                (layer.w13_weight.cpu(), ref_w13.permute(0, 2, 1).contiguous()),
                (layer.w2_weight.cpu(), ref_w2.permute(0, 2, 1).contiguous()),
                (
                    layer.w13_weight_scale.cpu(),
                    ref_s13.permute(0, 2, 1).contiguous().unsqueeze(2),
                ),
                (
                    layer.w2_weight_scale.cpu(),
                    ref_s2.permute(0, 2, 1).contiguous().unsqueeze(2),
                ),
            )
        for got, exp in pairs:
            self.assertTrue(torch.equal(got, exp))

    def test_prepare_auto_requant_gmm_v2_and_fused_rs(self):
        from sglang_tpu import fp4_moe

        for use_fused_rs in (False, True):
            with self.subTest(use_fused_rs=use_fused_rs):
                layer = _make_checkpoint_layer(
                    experts=4, hidden=512, intermediate=512, seed=19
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
                    getattr(layer, n).data.untyped_storage()
                    for n in (
                        "w13_weight",
                        "w13_weight_scale",
                        "w2_weight",
                        "w2_weight_scale",
                    )
                ]
                fused_rs_mod = types.SimpleNamespace(prepare_fused_moe_rs=mock.Mock())
                # Force 2 experts/chunk to exercise chunk concat.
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
                        auto_requant=True,
                    )

                self.assertEqual([st.nbytes() for st in old_storages], [0, 0, 0, 0])
                self.assertEqual(fp4_moe.qblock_layout(layer), 0)
                for n in (
                    "w13_weight_scale_2",
                    "w2_weight_scale_2",
                    "w13_input_scale",
                    "w2_input_scale",
                ):
                    self.assertIsNone(layer._parameters[n])

                self._assert_prepared_matches_ref(
                    layer,
                    fp4_moe,
                    ref_w13,
                    ref_s13,
                    ref_w2,
                    ref_s2,
                    use_fused_rs=use_fused_rs,
                )

    @unittest.skipUnless(_TPU_AVAILABLE, "requires TPU")
    def test_prepare_auto_requant_compiled_on_tpu(self):
        from sglang_tpu import fp4_moe

        cpu_ref = _make_checkpoint_layer(
            experts=4, hidden=512, intermediate=512, seed=29
        )
        ref_w13, ref_s13 = requant_nvfp4_checkpoint_blocks(
            cpu_ref.w13_weight.data,
            cpu_ref.w13_weight_scale.data,
            512,
            scale_dtype=torch.bfloat16,
            global_scale=cpu_ref.w13_weight_scale_2.data,
        )
        ref_w2, ref_s2 = requant_nvfp4_checkpoint_blocks(
            cpu_ref.w2_weight.data,
            cpu_ref.w2_weight_scale.data,
            512,
            scale_dtype=torch.bfloat16,
            global_scale=cpu_ref.w2_weight_scale_2.data,
        )

        for use_fused_rs in (False, True):
            with self.subTest(use_fused_rs=use_fused_rs):
                layer = _make_checkpoint_layer(
                    experts=4, hidden=512, intermediate=512, seed=29, device="tpu"
                )
                self.assertEqual(layer.w13_weight.device.type, "tpu")
                self.assertEqual(layer.w2_weight.device.type, "tpu")
                fused_rs_mod = types.SimpleNamespace(prepare_fused_moe_rs=mock.Mock())
                with (
                    mock.patch.object(
                        fp4_moe, "_REQUANT_CHUNK_TARGET_BYTES", 2 * 1024 * 512 * 4
                    ),
                    (
                        mock.patch.dict(
                            sys.modules,
                            {"sglang_tpu.moe.pallas.fused_moe_rs_op": fused_rs_mod},
                        )
                        if use_fused_rs
                        else mock.patch.dict(sys.modules, {})
                    ),
                ):
                    fp4_moe.prepare_tpu_nvfp4_moe_weights(
                        layer,
                        group_size=16,
                        scale_dtype=torch.bfloat16,
                        use_fused_rs=use_fused_rs,
                        auto_requant=True,
                    )

                self._assert_prepared_matches_ref(
                    layer,
                    fp4_moe,
                    ref_w13,
                    ref_s13,
                    ref_w2,
                    ref_s2,
                    use_fused_rs=use_fused_rs,
                )

    def test_prepare_shapes_padding_fp8_multichunk_and_default(self):
        from sglang_tpu import fp4_moe

        # (name, E, H, I, align_to, dtype, auto, exp_s13, exp_s2, w2_zero_from)
        cases = (
            (
                "pad_b512_fp8",
                4,
                512,
                256,
                512,
                torch.float8_e4m3fn,
                True,
                (4, 1, 1, 1024),
                (4, 1, 1, 512),
                128,
            ),
            (
                "block256",
                2,
                768,
                256,
                256,
                torch.bfloat16,
                True,
                (2, 3, 1, 512),
                (2, 1, 1, 768),
                None,
            ),
            (
                "fallback_b16",
                2,
                384,
                256,
                256,
                torch.bfloat16,
                True,
                (2, 24, 1, 512),
                (2, 16, 1, 384),
                None,
            ),
            (
                "default_b16",
                2,
                512,
                512,
                512,
                torch.bfloat16,
                False,
                (2, 32, 1, 1024),
                (2, 32, 1, 512),
                None,
            ),
        )
        for idx, (
            name,
            e,
            h,
            inter,
            align,
            dt,
            auto,
            s13,
            s2,
            zero_from,
        ) in enumerate(cases):
            with self.subTest(case=name):
                layer = _make_checkpoint_layer(
                    experts=e, hidden=h, intermediate=inter, seed=21 + idx
                )
                with mock.patch.object(
                    fp4_moe, "_REQUANT_CHUNK_TARGET_BYTES", 2 * 2 * inter * h * 4
                ):
                    fp4_moe.prepare_tpu_nvfp4_moe_weights(
                        layer,
                        group_size=16,
                        align_to=align,
                        scale_dtype=dt,
                        auto_requant=auto,
                    )
                self.assertEqual(
                    (
                        tuple(layer.w13_weight_scale.shape),
                        tuple(layer.w2_weight_scale.shape),
                    ),
                    (s13, s2),
                )
                self.assertEqual(
                    (layer.w13_weight_scale.dtype, layer.w2_weight_scale.dtype),
                    (dt, dt),
                )
                self.assertIsNone(layer.w13_weight_scale._base)
                self.assertIsNone(layer.w2_weight_scale._base)
                if zero_from is not None:
                    self.assertEqual(
                        int(layer.w2_weight[:, zero_from:, :].sum().item()), 0
                    )


if __name__ == "__main__":
    unittest.main()
