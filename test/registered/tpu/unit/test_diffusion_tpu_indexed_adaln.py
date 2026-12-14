# SPDX-License-Identifier: Apache-2.0
"""Tests for TPU fused indexed AdaLN modulation (B1 & B2).

Covers:
- B1 (``indexed_scale_shift`` + ``indexed_gate``): 0-ULP bit-exactness against
  ``table.index_select(0, indices)`` across mixed ``[text | cond | audio | video]``
  layouts, bf16 & fp32 tables, non-64 row counts, non-128 widths, and random
  indices.
- B2 (``rmsnorm_indexed_scale_shift``): parity against unfused ``nn.RMSNorm``
  followed by indexed modulation, matching TPU bf16 rsqrt rounding tolerances.
- Regional ``torch.compile(backend="tpu")``, env toggles, and install fallback.
"""

import contextlib
import importlib.util
import unittest
from unittest.mock import Mock, patch

import torch
from torch import nn

from sglang.multimodal_gen.runtime.models.dits import minimax_h3 as dit
from sglang.test.ci.ci_register import register_tpu_ci
from sglang.utils import is_in_ci
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.multimodal_gen import indexed_adaln, worker
from sglang_tpu.multimodal_gen.minimax_h3.kernels import (
    adaln_modulate,
)

register_tpu_ci(est_time=60, suite="stage-a-test-tpu-unit", chips=1)

EPS = 1e-5  # MiniMaxH3DiTArchConfig.norm_eps


@contextlib.contextmanager
def _installed(orig_scale_shift=None, orig_gate=None, orig_rmsnorm=None):
    """Run ``adaln_modulate.install()`` and restore module bindings on exit."""
    ss = dit._modulate_scale_shift if orig_scale_shift is None else orig_scale_shift
    gt = dit._modulate_gate if orig_gate is None else orig_gate
    rn = dit._modulate_rmsnorm_scale_shift if orig_rmsnorm is None else orig_rmsnorm
    with (
        patch.object(dit, "_modulate_scale_shift", ss),
        patch.object(dit, "_modulate_gate", gt),
        patch.object(dit, "_modulate_rmsnorm_scale_shift", rn),
        patch.object(adaln_modulate, "_INSTALLED", False),
    ):
        adaln_modulate.install()
        adaln_modulate.install()  # idempotent
        yield (
            dit._modulate_scale_shift,
            dit._modulate_gate,
            dit._modulate_rmsnorm_scale_shift,
        )


def _packed_indices(rows: int, num_entries: int, seed: int = 0) -> torch.Tensor:
    """Build mixed ``[text | cond | audio | video | pad]`` indices."""
    if num_entries == 1:
        return torch.zeros(rows, dtype=torch.long)
    # Place short spans at the front so the first tile crosses multiple
    # modality boundaries while later tiles remain uniform (mirrors H3).
    idx = torch.full((rows,), num_entries - 1, dtype=torch.long)
    boundaries = [
        (0, min(11, rows), 0),
        (11, min(29, rows), min(1, num_entries - 1)),
        (29, min(71, rows), min(2, num_entries - 1)),
        (71, min(rows // 2, rows), min(3, num_entries - 1)),
    ]
    for start, stop, cls in boundaries:
        if start < stop:
            idx[start:stop] = cls
    if rows > 130 and num_entries > 4:
        idx[rows - 5 :] = num_entries - 2
    return idx


def _make_inputs(
    rows: int,
    width: int,
    num_entries: int,
    table_dtype: torch.dtype,
    device: str,
    *,
    random_indices: bool = False,
    seed: int = 7,
):
    gen = torch.Generator().manual_seed(seed + rows * 31 + width + num_entries)
    x = (torch.randn(rows, width, generator=gen) * 2.0).bfloat16()
    other = (torch.randn(rows, width, generator=gen) * 2.0).bfloat16()
    shift = (torch.randn(num_entries, width, generator=gen) * 0.5).to(table_dtype)
    scale = (torch.randn(num_entries, width, generator=gen) * 0.5).to(table_dtype)
    gate = (torch.randn(num_entries, width, generator=gen) * 0.5).to(table_dtype)
    if random_indices:
        indices = torch.randint(0, num_entries, (rows,), generator=gen)
    else:
        indices = _packed_indices(rows, num_entries, seed=seed)
    norm = nn.RMSNorm(width, eps=EPS, dtype=torch.bfloat16)
    with torch.no_grad():
        norm.weight.copy_(1.0 + 0.25 * torch.randn(width, generator=gen))
    return (
        x.to(device),
        other.to(device),
        shift.to(device),
        scale.to(device),
        gate.to(device),
        indices.to(device),
        norm.to(device),
    )


def _ref_scale_shift(x, shift, scale, indices):
    return (
        x * (1.0 + scale.index_select(0, indices)) + shift.index_select(0, indices)
    ).to(torch.bfloat16)


def _ref_gate(x, gate, other, indices):
    return (x + gate.index_select(0, indices) * other).to(torch.bfloat16)


def _assert_rmsnorm_close(test, got, want, scale, indices):
    """Compare B2 fused RMSNorm+modulate against unfused ``norm(x) -> mod``."""
    got_f = got.cpu().float()
    want_f = want.cpu().float()
    test.assertEqual(got_f.shape, want_f.shape)
    # 1 bf16 ULP of normed output scaled by |1 + scale| plus final bf16 rounding.
    scale_rows = scale.cpu().float().index_select(0, indices.cpu())
    bound = want_f.abs() * 2**-6 + (1.0 + scale_rows).abs() * 2**-6 + 2**-126
    max_excess = ((got_f - want_f).abs() - bound).max().item()
    test.assertLessEqual(
        max_excess,
        0.0,
        f"rmsnorm_indexed_scale_shift exceeded 1-ULP bound (max excess={max_excess})",
    )
    mismatch_rate = (got.cpu() != want.cpu()).float().mean().item()
    test.assertLess(
        mismatch_rate,
        1e-3,
        f"rmsnorm_indexed_scale_shift bf16 mismatch rate {mismatch_rate:.6f} >= 1e-3",
    )


class TestIndexedAdalnInstall(unittest.TestCase):
    """Host-only wiring and fallback checks."""

    def test_registration_failure_keeps_original(self):
        orig_ss, orig_gt, orig_rn = Mock(), Mock(), Mock()
        with (
            patch.object(
                indexed_adaln, "_ensure_ops", side_effect=RuntimeError("no ops")
            ),
            patch.object(adaln_modulate.logger, "warning") as warning,
            _installed(orig_ss, orig_gt, orig_rn) as (ss, gt, rn),
        ):
            self.assertIs(ss, orig_ss)
            self.assertIs(gt, orig_gt)
            self.assertIs(rn, orig_rn)
        warning.assert_called()

    def test_worker_installs_patch(self):
        precision = torch.get_float32_matmul_precision()
        try:
            with (
                patch("sglang_tpu.patches._register_aten_fallbacks"),
                patch("sglang_tpu.multimodal_gen.rope.install"),
                patch("sglang_tpu.multimodal_gen.minimax_h3.patches.install"),
                patch(
                    "sglang_tpu.multimodal_gen.minimax_h3.kernels.qk_norm_rope.install"
                ),
                patch("sglang_tpu.multimodal_gen.minimax_h3.ulysses_overlap.install"),
                patch("sglang_tpu.multimodal_gen.noise.install"),
                patch("sglang_tpu.multimodal_gen.qwen_image21.install"),
                patch("sglang_tpu.multimodal_gen.wan_animate_2.install"),
                patch("sglang_tpu.multimodal_gen.qwen_image.install"),
                patch("sglang_tpu.multimodal_gen.hunyuan_image3.install"),
                patch("sglang_tpu.multimodal_gen.lingbot_video_moe.install"),
                patch.object(adaln_modulate, "install") as install,
            ):
                worker.install_runtime_patches()
            install.assert_called_once_with()
        finally:
            torch.set_float32_matmul_precision(precision)

    def test_cpu_tensors_are_ineligible(self):
        x, other, shift, scale, gate, indices, norm = _make_inputs(
            37, 256, 6, torch.bfloat16, "cpu"
        )
        self.assertFalse(
            indexed_adaln.can_use_indexed_scale_shift(
                x, shift, scale, indices, dtype=torch.bfloat16
            )
        )
        self.assertFalse(
            indexed_adaln.can_use_indexed_gate(
                x, gate, other, indices, dtype=torch.bfloat16
            )
        )
        self.assertFalse(
            indexed_adaln.can_use_rmsnorm_indexed_scale_shift(
                x, norm.weight, shift, scale, indices, eps=EPS, dtype=torch.bfloat16
            )
        )


class TestIndexedAdalnJaxInterpret(unittest.TestCase):
    """Host-only JAX Pallas interpret=True bit-exactness checks."""

    @classmethod
    def setUpClass(cls):
        if importlib.util.find_spec("jax") is None:
            raise unittest.SkipTest("jax is not installed")

    def _to_jax(self, tensor: torch.Tensor):
        import jax.numpy as jnp

        if tensor.dtype == torch.bfloat16:
            return jnp.asarray(tensor.float().numpy(), dtype=jnp.bfloat16)
        return jnp.asarray(tensor.numpy())

    def _from_jax_bf16(self, arr) -> torch.Tensor:
        import numpy as np

        return torch.from_numpy(np.asarray(arr, dtype=np.float32)).bfloat16()

    def test_b1_and_b2_interpret_parity(self):
        import jax

        cpu_device = jax.devices("cpu")[0]
        cases = (
            (37, 256, 1, torch.bfloat16, False),
            (37, 160, 6, torch.bfloat16, False),
            (131, 256, 9, torch.bfloat16, False),
            (131, 256, 12, torch.float32, False),
            (73, 256, 9, torch.bfloat16, True),
        )
        with jax.default_device(cpu_device):
            for rows, width, num_entries, table_dtype, rand_idx in cases:
                with self.subTest(
                    rows=rows,
                    width=width,
                    num_entries=num_entries,
                    table_dtype=table_dtype,
                    rand_idx=rand_idx,
                ):
                    x, other, shift, scale, gate, indices, norm = _make_inputs(
                        rows,
                        width,
                        num_entries,
                        table_dtype,
                        "cpu",
                        random_indices=rand_idx,
                    )
                    got_ss = self._from_jax_bf16(
                        indexed_adaln._indexed_scale_shift_jax(
                            self._to_jax(x),
                            self._to_jax(shift),
                            self._to_jax(scale),
                            self._to_jax(indices),
                            interpret=True,
                        )
                    )
                    want_ss = _ref_scale_shift(x, shift, scale, indices)
                    max_ss = (got_ss.float() - want_ss.float()).abs().max().item()
                    rate_ss = (got_ss != want_ss).float().mean().item()
                    if table_dtype == torch.bfloat16:
                        self.assertTrue(
                            torch.equal(got_ss, want_ss),
                            f"B1 indexed_scale_shift interpret mismatch "
                            f"(max_abs={max_ss}, rate={rate_ss:.6f})",
                        )
                    else:
                        # XLA CPU may contract fp32 mul+add into FMA while eager
                        # CPU PyTorch rounds twice, flipping rare bf16 ties.
                        bound = want_ss.float().abs() * 2**-7 + 2**-126
                        self.assertTrue(
                            bool(
                                (
                                    (got_ss.float() - want_ss.float()).abs() <= bound
                                ).all()
                            ),
                            f"B1 fp32 interpret exceeded 1 bf16 ULP (max_abs={max_ss})",
                        )
                        self.assertLess(rate_ss, 1e-3)

                    got_gt = self._from_jax_bf16(
                        indexed_adaln._indexed_gate_jax(
                            self._to_jax(x),
                            self._to_jax(gate),
                            self._to_jax(other),
                            self._to_jax(indices),
                            interpret=True,
                        )
                    )
                    want_gt = _ref_gate(x, gate, other, indices)
                    max_gt = (got_gt.float() - want_gt.float()).abs().max().item()
                    rate_gt = (got_gt != want_gt).float().mean().item()
                    if table_dtype == torch.bfloat16:
                        self.assertTrue(
                            torch.equal(got_gt, want_gt),
                            f"B1 indexed_gate interpret mismatch "
                            f"(max_abs={max_gt}, rate={rate_gt:.6f})",
                        )
                    else:
                        bound = want_gt.float().abs() * 2**-7 + 2**-126
                        self.assertTrue(
                            bool(
                                (
                                    (got_gt.float() - want_gt.float()).abs() <= bound
                                ).all()
                            ),
                            f"B1 fp32 gate interpret exceeded 1 bf16 ULP "
                            f"(max_abs={max_gt})",
                        )
                        self.assertLess(rate_gt, 1e-3)

                    got_rn = self._from_jax_bf16(
                        indexed_adaln._rmsnorm_indexed_scale_shift_jax(
                            self._to_jax(x),
                            self._to_jax(norm.weight.detach()),
                            self._to_jax(shift),
                            self._to_jax(scale),
                            self._to_jax(indices),
                            EPS,
                            interpret=True,
                        )
                    )
                    want_rn = _ref_scale_shift(norm(x), shift, scale, indices)
                    _assert_rmsnorm_close(self, got_rn, want_rn, scale, indices)


class TestIndexedAdalnTpu(unittest.TestCase):
    """Live TPU7x bit-exactness, B2 parity, and torch.compile checks."""

    @classmethod
    def setUpClass(cls):
        if importlib.util.find_spec("torch_tpu") is None:
            if is_in_ci():
                raise RuntimeError("TPU CI requires torch_tpu and a TPU device")
            raise unittest.SkipTest("torch_tpu is not installed")
        from sglang_tpu.env_override import apply_tpu_env_overrides

        apply_tpu_env_overrides()
        import torch_tpu  # noqa: F401

        torch.zeros(1, device="tpu").cpu()

    def test_b1_bit_exact_against_index_select(self):
        cases = (
            (37, 256, 1, torch.bfloat16, False),
            (37, 160, 6, torch.bfloat16, False),
            (131, 5376, 9, torch.bfloat16, False),
            (4864, 5376, 9, torch.bfloat16, False),
            (131, 5376, 12, torch.float32, False),
            (131, 5376, 9, torch.bfloat16, True),
        )
        for rows, width, num_entries, table_dtype, rand_idx in cases:
            with self.subTest(
                rows=rows,
                width=width,
                num_entries=num_entries,
                table_dtype=table_dtype,
                rand_idx=rand_idx,
            ):
                x, other, shift, scale, gate, indices, _ = _make_inputs(
                    rows,
                    width,
                    num_entries,
                    table_dtype,
                    "tpu",
                    random_indices=rand_idx,
                )
                got_ss = indexed_adaln.indexed_scale_shift(x, shift, scale, indices)
                want_ss = _ref_scale_shift(x, shift, scale, indices)
                self.assertTrue(
                    torch.equal(got_ss.cpu(), want_ss.cpu()),
                    "B1 indexed_scale_shift is not bit-exact on TPU",
                )

                got_gt = indexed_adaln.indexed_gate(x, gate, other, indices)
                want_gt = _ref_gate(x, gate, other, indices)
                self.assertTrue(
                    torch.equal(got_gt.cpu(), want_gt.cpu()),
                    "B1 indexed_gate is not bit-exact on TPU",
                )

    def test_b2_rmsnorm_matches_unfused_reference(self):
        cases = (
            (37, 160, 6, torch.bfloat16, False),
            (4864, 5376, 9, torch.bfloat16, False),
            (131, 5376, 12, torch.float32, False),
            (131, 5376, 9, torch.bfloat16, True),
        )
        for rows, width, num_entries, table_dtype, rand_idx in cases:
            with self.subTest(
                rows=rows,
                width=width,
                num_entries=num_entries,
                table_dtype=table_dtype,
                rand_idx=rand_idx,
            ):
                x, _, shift, scale, _, indices, norm = _make_inputs(
                    rows,
                    width,
                    num_entries,
                    table_dtype,
                    "tpu",
                    random_indices=rand_idx,
                )
                got = indexed_adaln.rmsnorm_indexed_scale_shift(
                    x, norm.weight, shift, scale, indices, EPS
                )
                want = _ref_scale_shift(norm(x), shift, scale, indices)
                _assert_rmsnorm_close(self, got, want, scale, indices)

    def test_compiled_b1_and_b2_match_eager(self):
        x, other, shift, scale, gate, indices, norm = _make_inputs(
            256, 5376, 9, torch.bfloat16, "tpu"
        )
        for fused_rmsnorm in (False, True):
            torch._dynamo.reset()
            with (
                self.subTest(fused_rmsnorm=fused_rmsnorm),
                tpu_envs.SGLANG_TPU_OPT_H3_INDEXED_ADALN.override(True),
                _installed(),
                torch.no_grad(),
            ):

                def step(inp, oth, _fused=fused_rmsnorm):
                    h = dit._modulate_rmsnorm_scale_shift(
                        inp,
                        norm,
                        shift,
                        scale,
                        indices,
                        dtype=torch.bfloat16,
                        fused=_fused,
                    )
                    return dit._modulate_gate(
                        inp, gate, h + oth, indices, dtype=torch.bfloat16
                    )

                compiled = torch.compile(step, backend="tpu", dynamic=False)
                eager = step(x, other)
                got = compiled(x, other)
                self.assertTrue(
                    torch.equal(got.cpu(), eager.cpu()),
                    f"compiled != eager (fused_rmsnorm={fused_rmsnorm})",
                )

    def test_dispatch_kill_switch_and_fused_gate(self):
        x, other, shift, scale, gate, indices, norm = _make_inputs(
            37, 256, 6, torch.bfloat16, "tpu"
        )
        sentinel = object()
        orig_ss = Mock(return_value=sentinel)
        orig_gt = Mock(return_value=sentinel)
        orig_rn = Mock(return_value=sentinel)
        with _installed(orig_ss, orig_gt, orig_rn) as (ss, gt, rn):
            with tpu_envs.SGLANG_TPU_OPT_H3_INDEXED_ADALN.override(False):
                self.assertIs(
                    ss(x, shift, scale, indices, dtype=torch.bfloat16), sentinel
                )
                self.assertIs(
                    gt(x, gate, other, indices, dtype=torch.bfloat16), sentinel
                )
                self.assertIs(
                    rn(
                        x,
                        norm,
                        shift,
                        scale,
                        indices,
                        dtype=torch.bfloat16,
                        fused=False,
                    ),
                    sentinel,
                )
                self.assertIs(
                    rn(
                        x,
                        norm,
                        shift,
                        scale,
                        indices,
                        dtype=torch.bfloat16,
                        fused=True,
                    ),
                    sentinel,
                )
            with tpu_envs.SGLANG_TPU_OPT_H3_INDEXED_ADALN.override(True):
                self.assertIsNot(
                    ss(x, shift, scale, indices, dtype=torch.bfloat16), sentinel
                )
                self.assertIsNot(
                    gt(x, gate, other, indices, dtype=torch.bfloat16), sentinel
                )
                self.assertIs(
                    rn(
                        x,
                        norm,
                        shift,
                        scale,
                        indices,
                        dtype=torch.bfloat16,
                        fused=False,
                    ),
                    sentinel,
                )
                self.assertIsNot(
                    rn(
                        x,
                        norm,
                        shift,
                        scale,
                        indices,
                        dtype=torch.bfloat16,
                        fused=True,
                    ),
                    sentinel,
                )


if __name__ == "__main__":
    unittest.main()
