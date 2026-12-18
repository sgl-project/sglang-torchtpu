# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the TPU Wan VAE decode patches (sglang_tpu.multimodal_gen.wan_vae)."""

import contextlib
import os
import sys
import unittest
from unittest.mock import patch

# Host-CPU tests: in the TPU image the diffusion platform and JAX would
# otherwise select the TPU.
os.environ.setdefault("SGLANG_DIFFUSION_PLATFORM_OVERRIDE", "cpu")
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import torch

from sglang.multimodal_gen.configs.models.vaes import WanVAEConfig
from sglang.multimodal_gen.runtime.models.vaes import wanvae
from sglang.test.ci.ci_register import register_tpu_ci
from sglang.test.test_utils import CustomTestCase

register_tpu_ci(est_time=30, suite="stage-a-test-tpu-unit", chips=1)

_REPO_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), os.pardir, os.pardir, os.pardir, os.pardir)
)

# sglang_tpu from the checkout where it is not installed.
if _REPO_ROOT not in sys.path:
    sys.path.append(_REPO_ROOT)

from sglang_tpu.envs import envs  # noqa: E402
from sglang_tpu.multimodal_gen import wan_vae  # noqa: E402


def _tiny_vae(spatial_parallel=False):
    config = WanVAEConfig()
    arch = config.arch_config
    arch.base_dim, arch.z_dim, arch.dim_mult = 8, 4, (1, 2, 2)
    arch.num_res_blocks, arch.temperal_downsample = 1, (False, True)
    config.load_encoder = False
    torch.manual_seed(0)
    if not spatial_parallel:
        return wanvae.AutoencoderKLWan(config).eval()
    # The decoder rank 0 of a two-rank spatial-parallel decode builds.
    from sglang.multimodal_gen.runtime.layers import parallel_conv

    config.parallel_decode_mode = "spatial_shard"
    with (
        patch.object(wanvae.dist, "is_initialized", return_value=True),
        patch.object(wanvae, "get_decode_parallel_world_size", return_value=2),
        patch.object(wanvae, "get_decode_parallel_rank", return_value=0),
        patch.object(parallel_conv, "get_decode_parallel_world_size", return_value=2),
        patch.object(parallel_conv, "get_decode_parallel_rank", return_value=0),
    ):
        return wanvae.AutoencoderKLWan(config).eval()


def _attentions(vae):
    return [m for m in vae.modules() if isinstance(m, wanvae.WanAttentionBlock)]


def _latents(frames=6):
    return torch.randn(1, 4, frames, 4, 4, generator=torch.Generator().manual_seed(4))


@contextlib.contextmanager
def _no_options(options):
    yield


def _recording_conv3d(widths):
    """F.conv3d, appending conv_out's output width (3 or 128) to ``widths``."""
    conv3d = torch.nn.functional.conv3d

    def recording(input, weight, *args, **kwargs):
        if weight.shape[0] in (3, 128):  # conv_out's; the others are wider
            widths.append(weight.shape[0])
        return conv3d(input, weight, *args, **kwargs)

    return recording


class _WanVAECase(CustomTestCase):
    """Every patch stays on the VAE it was given: the classes are untouched."""

    def setUp(self):
        self._attention_forward = wanvae.WanAttentionBlock.__dict__["forward"]

    def tearDown(self):
        self.assertIs(
            wanvae.WanAttentionBlock.__dict__["forward"], self._attention_forward
        )


class TestFullFrameAttention(_WanVAECase):
    def test_each_rank_keeps_its_rows_of_the_whole_frame_attention(self):
        from sglang.multimodal_gen.runtime.layers import parallel_conv

        torch.manual_seed(0)
        block = wanvae.WanAttentionBlock(8)
        x = torch.randn(1, 8, 2, 7, 5)
        with torch.no_grad():
            whole = wanvae.attention_block_forward(block, x)
        forward = wan_vae.full_frame_attention_forward()
        world = 3
        for rank in range(world):
            block.world_size = world
            gathered = []

            def gather(t, parallel_group=None):
                gathered.append(t)
                return x

            def chunk(t, parallel_group=None, rank=rank):
                return torch.tensor_split(t, world, dim=-2)[rank]

            with (
                patch.object(parallel_conv, "gather_height_for_global_op", gather),
                patch.object(parallel_conv, "chunk_height_for_parallel_decode", chunk),
                torch.no_grad(),
            ):
                got = forward(block, chunk(x))
            self.assertEqual(len(gathered), 1)
            torch.testing.assert_close(got, chunk(whole), rtol=0, atol=0)

    def test_one_rank_attends_its_frame_without_collectives(self):
        torch.manual_seed(0)
        block = wanvae.WanAttentionBlock(8)
        x = torch.randn(1, 8, 2, 7, 5)
        forward = wan_vae.full_frame_attention_forward()
        with torch.no_grad():
            torch.testing.assert_close(
                forward(block, x),
                wanvae.attention_block_forward(block, x),
                rtol=0,
                atol=0,
            )

    def test_install_patches_its_vaes_attentions_once(self):
        vae, other = _tiny_vae(), _tiny_vae()
        with (
            envs.SGLANG_TPU_OPT_WAN_VAE_CONV_OUT_CHANNELS.override(None),
            envs.SGLANG_TPU_OPT_WAN_VAE_XLA_OPTIONS.override(None),
        ):
            wan_vae.install(vae)
            forwards = [vars(block)["forward"] for block in _attentions(vae)]
            wan_vae.install(vae)  # a no-op
        self.assertTrue(forwards)
        self.assertEqual(
            [vars(block)["forward"] for block in _attentions(vae)], forwards
        )
        for block, forward in zip(_attentions(vae), forwards):
            self.assertIs(forward.__self__, block)
            self.assertEqual(forward.__name__, "forward")
            self.assertIn("full_frame_attention_forward", forward.__qualname__)
        self.assertFalse(any("forward" in vars(b) for b in _attentions(other)))


class TestInstall(_WanVAECase):
    def test_unset_leaves_the_decode_alone(self):
        vae = _tiny_vae()
        with (
            envs.SGLANG_TPU_OPT_WAN_VAE_CONV_OUT_CHANNELS.override(None),
            envs.SGLANG_TPU_OPT_WAN_VAE_XLA_OPTIONS.override(None),
        ):
            wan_vae.install(vae)
        self.assertNotIn("decode", vars(vae))
        self.assertNotIn("_conv_forward", vars(vae.decoder.conv_out))
        # Only the full-frame attention, which every Wan VAE gets.
        self.assertTrue(all("forward" in vars(b) for b in _attentions(vae)))

    def test_a_bad_variable_patches_nothing(self):
        for conv_out, options in ((0, None), (None, "a")):
            vae = _tiny_vae()
            with (
                self.subTest(conv_out=conv_out, options=options),
                envs.SGLANG_TPU_OPT_WAN_VAE_CONV_OUT_CHANNELS.override(conv_out),
                envs.SGLANG_TPU_OPT_WAN_VAE_XLA_OPTIONS.override(options),
                self.assertRaises(ValueError),
            ):
                wan_vae.install(vae)
            self.assertFalse(any("forward" in vars(b) for b in _attentions(vae)))
            self.assertNotIn(wan_vae._INSTALLED, vars(vae))

    def test_decode_is_wrapped_once_and_passes_on_frames_through(self):
        vae, other = _tiny_vae(), _tiny_vae()
        z = _latents()
        with (
            envs.SGLANG_TPU_OPT_WAN_VAE_CONV_OUT_CHANNELS.override(128),
            envs.SGLANG_TPU_OPT_WAN_VAE_XLA_OPTIONS.override("x=1"),
            self.assertLogs(wan_vae.logger, "INFO") as logs,
        ):
            wan_vae.install(vae)
            patched = (vars(vae)["decode"], vars(vae.decoder.conv_out)["_conv_forward"])
            wan_vae.install(vae)  # idempotent: one wrapper
        self.assertEqual(
            (vars(vae)["decode"], vars(vae.decoder.conv_out)["_conv_forward"]), patched
        )
        self.assertIs(vae.decode.__wrapped__.__func__, wanvae.AutoencoderKLWan.decode)
        self.assertEqual(len(logs.records), 2)  # conv_out and the options, once
        # Only the VAE it was given.
        self.assertNotIn("decode", vars(other))
        self.assertNotIn("_conv_forward", vars(other.decoder.conv_out))
        frames = []
        with (
            patch.object(wan_vae, "_custom_compiler_options", _no_options),
            torch.no_grad(),
        ):
            out = vae.decode(z, on_frames=frames.append)
        # Each decoder call's final frames, once and in order: frame 0, then
        # two for each later latent frame (one temporal 2x upsample).
        self.assertEqual([f.shape[2] for f in frames], [1, 2, 2, 2, 2, 2])
        self.assertTrue(torch.equal(torch.cat(frames, dim=2), out))

    def test_platform_installs_on_wan_vaes_only(self):
        from sglang_tpu.multimodal_gen.platform import TpuOOTPlatform

        vae, other = _tiny_vae(), torch.nn.Linear(2, 2)
        with envs.SGLANG_TPU_OPT_WAN_VAE_CONV_OUT_CHANNELS.override(128):
            for module in (vae, other):
                self.assertIs(TpuOOTPlatform.optimize_vae(module), module)
        self.assertTrue(vars(vae)[wan_vae._INSTALLED])
        self.assertIn("_conv_forward", vars(vae.decoder.conv_out))
        self.assertNotIn(wan_vae._INSTALLED, vars(other))


class TestPaddedConvOut(_WanVAECase):
    def test_values(self):
        with envs.SGLANG_TPU_OPT_WAN_VAE_CONV_OUT_CHANNELS.override(None):
            self.assertIsNone(wan_vae.conv_out_channels())
        with envs.SGLANG_TPU_OPT_WAN_VAE_CONV_OUT_CHANNELS.override(128):
            self.assertEqual(wan_vae.conv_out_channels(), 128)
        with (
            envs.SGLANG_TPU_OPT_WAN_VAE_CONV_OUT_CHANNELS.override(0),
            self.assertRaises(ValueError),
        ):
            wan_vae.conv_out_channels()

    def _install(self, vae, channels=128):
        with envs.SGLANG_TPU_OPT_WAN_VAE_CONV_OUT_CHANNELS.override(channels):
            wan_vae.install(vae)

    def test_padded_conv_out_honors_a_skipped_bias(self):
        vae = _tiny_vae()
        conv = vae.decoder.conv_out
        self.assertTrue(wan_vae.pad_conv_out(vae.decoder, 128))
        self.assertFalse(wan_vae.pad_conv_out(vae.decoder, 128))  # patched already
        x = torch.randn(1, conv.in_channels, 3, 4, 4)
        conv3d = torch.nn.functional.conv3d
        args = (conv.stride, conv.padding, conv.dilation, conv.groups)
        with torch.no_grad():
            for bias in (None, conv.bias):
                torch.testing.assert_close(
                    conv._conv_forward(x, conv.weight, bias),
                    conv3d(x, conv.weight, bias, *args),
                    rtol=0,
                    atol=1e-5,
                )

    def test_padded_conv_out_decodes_the_same_video(self):
        vae = _tiny_vae()
        z = _latents()
        with torch.no_grad():
            expected = vae.decode(z)
        self._install(vae)
        conv = vae.decoder.conv_out
        padded = []
        conv3d = torch.nn.functional.conv3d

        def recording_conv3d(input, weight, bias=None, *args, **kwargs):
            if weight.shape[0] in (3, 128):  # conv_out's; the others are wider
                padded.append((weight, bias))
            return conv3d(input, weight, bias, *args, **kwargs)

        with (
            patch.object(wan_vae.F, "conv3d", recording_conv3d),
            torch.no_grad(),
        ):
            actual = vae.decode(z)
        # Every latent frame's call ran conv_out at 128 output channels: its
        # own weights and bias, then zeros.
        self.assertEqual(len(padded), z.shape[2])
        for weight, bias in padded:
            self.assertEqual(weight.shape[0], 128)
            self.assertTrue(torch.equal(weight[:3], conv.weight))
            self.assertTrue(torch.equal(bias[:3], conv.bias))
            self.assertEqual(int(weight[3:].count_nonzero()), 0)
            self.assertEqual(int(bias[3:].count_nonzero()), 0)
        # The same products and sums, possibly in another order: CPU oneDNN
        # reorders this 8-channel input (the A14B conv_out, 96 channels, is
        # bitwise on CPU).
        torch.testing.assert_close(actual, expected, rtol=0, atol=1e-5)

    def test_causal_decode_runs_padded(self):
        # The decoder called without decode(): causal_decode's chunks, the
        # feature cache carried between them.
        vae, reference = _tiny_vae(), _tiny_vae()
        self._install(vae)
        z = _latents(frames=4)
        widths = []
        with torch.no_grad():
            expected = [reference.causal_decode(c) for c in z.split(2, dim=2)]
            with patch.object(wan_vae.F, "conv3d", _recording_conv3d(widths)):
                actual = [vae.causal_decode(c) for c in z.split(2, dim=2)]
        self.assertEqual(widths, [128] * z.shape[2])
        for got, want in zip(actual, expected):
            torch.testing.assert_close(got, want, rtol=0, atol=1e-5)

    def test_padded_conv_out_follows_a_dtype_move(self):
        # Decoded once, then moved: the padded weights are the module's own.
        vae, reference = _tiny_vae(), _tiny_vae().double()
        self._install(vae)
        z = _latents(frames=2)
        with torch.no_grad():
            vae.decode(z)
            vae.double()
            for decode in ("decode", "causal_decode"):
                with self.subTest(decode=decode):
                    # Both return float32 frames.
                    torch.testing.assert_close(
                        getattr(vae, decode)(z.double()),
                        getattr(reference, decode)(z.double()),
                        rtol=0,
                        atol=1e-6,
                    )

    def test_unsharded_decode_of_a_spatial_parallel_decoder_runs_it_padded(self):
        # Inside disable_spatial_parallel_decode() (a latent with fewer rows
        # than ranks, for one) a spatial-parallel decoder's convolutions run
        # unsharded.
        from sglang.multimodal_gen.runtime.layers import parallel_conv

        vae = _tiny_vae(spatial_parallel=True)
        self.assertIsInstance(
            vae.decoder.conv_out, parallel_conv.SpatialParallelCausalConv3d
        )
        z = _latents(frames=2)
        widths = []
        with parallel_conv.disable_spatial_parallel_decode(), torch.no_grad():
            expected = vae.decode(z)
            self._install(vae)
            with patch.object(wan_vae.F, "conv3d", _recording_conv3d(widths)):
                actual = vae.decode(z)
        self.assertEqual(widths, [128] * z.shape[2])
        torch.testing.assert_close(actual, expected, rtol=0, atol=1e-5)

    def test_padded_weights_follow_the_module_weights(self):
        # Updated in place as the weight updater writes them (param.data.copy_
        # under inference mode, which leaves the version counter alone): the
        # weights, and the bias alone.
        z = _latents(frames=3)
        for name, update in (
            ("weight", lambda conv: conv.weight.data.copy_(conv.weight * 2)),
            ("bias", lambda conv: conv.bias.data.copy_(conv.bias + 1)),
        ):
            vae, reference = _tiny_vae(), _tiny_vae()
            self._install(vae)
            with self.subTest(update=name), torch.no_grad():
                vae.decode(z)
                with torch.inference_mode():
                    update(vae.decoder.conv_out)
                actual = vae.decode(z)
                update(reference.decoder.conv_out)
                # A stale padded copy would decode with the old weights.
                torch.testing.assert_close(
                    actual, reference.decode(z), rtol=0, atol=1e-5
                )

    def test_narrower_target_leaves_conv_out_alone(self):
        vae = _tiny_vae()
        with (
            envs.SGLANG_TPU_OPT_WAN_VAE_XLA_OPTIONS.override(None),
            self.assertNoLogs(wan_vae.logger, "INFO"),
        ):
            self._install(vae, channels=3)
        self.assertFalse(wan_vae.pad_conv_out(vae.decoder, 3))
        with torch.no_grad():
            vae.decode(_latents(frames=2))
        self.assertNotIn("_conv_forward", vae.decoder.conv_out.__dict__)


class TestXlaOptions(_WanVAECase):
    def test_values(self):
        with envs.SGLANG_TPU_OPT_WAN_VAE_XLA_OPTIONS.override(" a = b ,c=d"):
            self.assertEqual(wan_vae.xla_options(), {"a": "b", "c": "d"})
        with envs.SGLANG_TPU_OPT_WAN_VAE_XLA_OPTIONS.override(None):
            self.assertIsNone(wan_vae.xla_options())
        for value in ("a", "=b", "a=", "a=b,a=c", "a=b,"):
            with (
                self.subTest(value=value),
                envs.SGLANG_TPU_OPT_WAN_VAE_XLA_OPTIONS.override(value),
                self.assertRaises(ValueError),
            ):
                wan_vae.xla_options()

    def test_options_scope_the_decode_only(self):
        vae = _tiny_vae()
        z = _latents(frames=2)
        scopes, open_scopes, in_scope = [], [], []

        @contextlib.contextmanager
        def recording(options):
            scopes.append(dict(options))
            open_scopes.append(options)
            try:
                yield
            finally:
                open_scopes.pop()

        decoder_forward = vae.decoder.forward

        def forward(x):
            in_scope.append(bool(open_scopes))
            return decoder_forward(x)

        with envs.SGLANG_TPU_OPT_WAN_VAE_XLA_OPTIONS.override("x=1"):
            wan_vae.install(vae)
        with (
            patch.object(wan_vae, "_custom_compiler_options", recording),
            patch.object(vae.decoder, "forward", forward),
            torch.no_grad(),
        ):
            vae.decode(z)
        self.assertEqual(scopes, [{"x": "1"}])
        # Every decoder call runs inside the scope, which closes with the decode.
        self.assertEqual(in_scope, [True] * z.shape[2])
        self.assertEqual(open_scopes, [])


class TestVaePrecision(unittest.TestCase):
    def test_values(self):
        with envs.SGLANG_TPU_OPT_WAN_VAE_PRECISION.override(None):
            self.assertIsNone(wan_vae.vae_precision())
        for value in ("highest", "high", "medium", " MEDIUM "):
            with (
                self.subTest(value=value),
                envs.SGLANG_TPU_OPT_WAN_VAE_PRECISION.override(value),
            ):
                self.assertEqual(wan_vae.vae_precision(), value.strip().lower())
        for bad in ("bf16", "fp16", "low"):
            with (
                self.subTest(value=bad),
                envs.SGLANG_TPU_OPT_WAN_VAE_PRECISION.override(bad),
                self.assertRaises(ValueError),
            ):
                wan_vae.vae_precision()

    def test_precision_scopes_the_decode_only(self):
        vae = _tiny_vae()
        z = _latents(frames=2)
        orig_prec = torch.get_float32_matmul_precision()
        seen = []
        decoder_forward = vae.decoder.forward

        def forward(x):
            seen.append(torch.get_float32_matmul_precision())
            return decoder_forward(x)

        with envs.SGLANG_TPU_OPT_WAN_VAE_PRECISION.override("medium"):
            wan_vae.install(vae)
        try:
            torch.set_float32_matmul_precision("highest")
            with patch.object(vae.decoder, "forward", forward), torch.no_grad():
                vae.decode(z)
            self.assertEqual(seen, ["medium"] * z.shape[2])
            self.assertEqual(torch.get_float32_matmul_precision(), "highest")
        finally:
            torch.set_float32_matmul_precision(orig_prec)


if __name__ == "__main__":
    unittest.main()
