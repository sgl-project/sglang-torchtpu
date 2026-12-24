# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the TPU Wan VAE decode patches (sglang_tpu.multimodal_gen.wan_vae)."""

import contextlib
import os
import sys
import threading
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


class _FakeDecodeCollective:
    """Barrier-backed in-process all-gather across CPU worker threads."""

    def __init__(self, world_size: int):
        self.world_size = world_size
        self._barrier = threading.Barrier(world_size)
        self._slots: list[torch.Tensor | None] = [None] * world_size

    def all_gather_list(self, rank: int, tensor: torch.Tensor) -> list[torch.Tensor]:
        self._slots[rank] = tensor.detach().clone()
        self._barrier.wait()
        out = [t.clone() for t in self._slots]
        self._barrier.wait()
        return out


class _FakeDecodeGroup:
    def __init__(self, collective: _FakeDecodeCollective, rank: int):
        self._collective = collective
        self.rank_in_group = rank
        self.world_size = collective.world_size
        self.ranks = list(range(self.world_size))
        self.device_group = None
        self.cpu_group = self

    def all_gather(
        self, input_: torch.Tensor, dim: int = -1, separate_tensors: bool = False
    ):
        tensors = self._collective.all_gather_list(self.rank_in_group, input_)
        if separate_tensors:
            return tensors
        return torch.cat(tensors, dim=dim)


def _packed_vae_config(spatial_parallel: bool = False):
    config = WanVAEConfig()
    arch = config.arch_config
    # 96-channel resblocks exercise the 1x2 width-packed Conv3d path.
    arch.base_dim, arch.z_dim, arch.dim_mult = 96, 4, (1, 1)
    arch.num_res_blocks, arch.temperal_downsample = 1, (True,)
    config.load_encoder = False
    if spatial_parallel:
        config.parallel_decode_mode = "spatial_shard"
    return config


class TestFusedDecode(_WanVAECase):
    def test_fused_decode_matches_eager_three_ranks_packed_conv_and_tail_padding(self):
        from sglang.multimodal_gen import envs as gen_envs
        from sglang.multimodal_gen.runtime.layers import parallel_conv

        world_size = 3  # top (rank 0), middle (rank 1), bottom (rank 2)
        # 6 latent frames at chunk_frames=3 -> chunks [0:1], [1:4], [4:6] (partial tail).
        # Height 7 splits unevenly [3, 2, 2]; width 6 is even so 96-ch convs pack 1x2.
        z = torch.randn(1, 4, 6, 7, 6, generator=torch.Generator().manual_seed(7))

        torch.manual_seed(0)
        reference = wanvae.AutoencoderKLWan(_packed_vae_config()).eval()
        with (
            patch.object(gen_envs, "SGLANG_DIFFUSION_WAN_VAE_DECODE_CHUNK_FRAMES", 3),
            torch.no_grad(),
        ):
            expected = reference.decode(z)

        collective = _FakeDecodeCollective(world_size)
        groups = [_FakeDecodeGroup(collective, rank) for rank in range(world_size)]
        tl = threading.local()

        def fake_dist_all_gather(tensor_list, tensor, group=None):
            tensors = group._collective.all_gather_list(group.rank_in_group, tensor)
            for dst, src in zip(tensor_list, tensors, strict=True):
                dst.copy_(src)

        raw_ops = wan_vae._build_fused_ops()
        packed_calls: list[bool] = []
        orig_halo_conv3d = raw_ops["halo_conv3d"]
        orig_halo_conv3d_res = raw_ops["halo_conv3d_res"]

        def recording_halo_conv3d(*args):
            packed_calls.append(bool(args[-1]))
            return orig_halo_conv3d(*args)

        def recording_halo_conv3d_res(*args):
            packed_calls.append(bool(args[-1]))
            return orig_halo_conv3d_res(*args)

        cpu_ops = {
            **raw_ops,
            "halo_conv3d": recording_halo_conv3d,
            "halo_conv3d_res": recording_halo_conv3d_res,
        }

        orig_attn_forward = wanvae.attention_block_forward
        attn_records: dict[int, list[tuple[bool, bool, bool]]] = {
            r: [] for r in range(world_size)
        }

        def recording_attn_forward(block, x, rows=None):
            attn_records[tl.group.rank_in_group].append(
                (
                    bool(wanvae.first_chunk.get()),
                    rows is not None,
                    bool(getattr(block, "_sgl_math_sdpa", False)),
                )
            )
            return orig_attn_forward(block, x, rows=rows)

        vaes = []
        for rank in range(world_size):
            with (
                patch.object(wanvae.dist, "is_initialized", return_value=True),
                patch.object(
                    wanvae, "get_decode_parallel_world_size", return_value=world_size
                ),
                patch.object(wanvae, "get_decode_parallel_rank", return_value=rank),
                patch.object(
                    parallel_conv,
                    "get_decode_parallel_world_size",
                    return_value=world_size,
                ),
                patch.object(
                    parallel_conv, "get_decode_parallel_rank", return_value=rank
                ),
            ):
                vae = wanvae.AutoencoderKLWan(
                    _packed_vae_config(spatial_parallel=True)
                ).eval()
            vae.load_state_dict(reference.state_dict())
            with (
                envs.SGLANG_TPU_ENABLE_WAN_VAE_FUSED_DECODE.override(True),
                envs.SGLANG_TPU_OPT_WAN_VAE_CONV_OUT_CHANNELS.override(None),
                envs.SGLANG_TPU_OPT_WAN_VAE_XLA_OPTIONS.override(None),
                envs.SGLANG_TPU_OPT_WAN_VAE_PRECISION.override(None),
            ):
                wan_vae.install(vae)
            vaes.append(vae)

        outputs_v1: list[torch.Tensor | None] = [None] * world_size
        outputs_v2: list[torch.Tensor | None] = [None] * world_size
        errors: list[BaseException] = []

        def run_rank(rank: int):
            tl.group = groups[rank]
            try:
                with torch.no_grad():
                    outputs_v1[rank] = vaes[rank].decode(z)
                    outputs_v2[rank] = vaes[rank].decode(z)
            except BaseException as exc:  # pragma: no cover - surfaced below
                errors.append(exc)
                collective._barrier.abort()

        with (
            patch.object(wan_vae, "_is_fused_device", lambda _x: True),
            patch.object(wan_vae, "_get_fused_ops", lambda: cpu_ops),
            patch.object(gen_envs, "SGLANG_DIFFUSION_WAN_VAE_DECODE_CHUNK_FRAMES", 3),
            patch.object(wanvae, "attention_block_forward", recording_attn_forward),
            patch.object(
                wanvae, "should_run_spatial_shard_parallel_decode", return_value=True
            ),
            patch.object(wanvae.dist, "is_initialized", return_value=True),
            patch.object(
                wanvae, "get_decode_parallel_world_size", return_value=world_size
            ),
            patch.object(
                wanvae, "get_decode_parallel_rank", lambda: tl.group.rank_in_group
            ),
            patch.object(
                parallel_conv,
                "get_decode_parallel_world_size",
                return_value=world_size,
            ),
            patch.object(
                parallel_conv,
                "get_decode_parallel_rank",
                lambda: tl.group.rank_in_group,
            ),
            patch.object(
                parallel_conv,
                "get_decode_parallel_group_coordinator",
                lambda: tl.group,
            ),
            patch.object(parallel_conv.dist, "all_gather", fake_dist_all_gather),
            patch.object(
                parallel_conv.current_platform,
                "supports_distributed_p2p",
                return_value=False,
            ),
        ):
            threads = [
                threading.Thread(target=run_rank, args=(r,)) for r in range(world_size)
            ]
            for t in threads:
                t.start()
            for t in threads:
                t.join()

        self.assertEqual(errors, [])
        self.assertTrue(packed_calls, "fused path did not run any conv3d ops")
        self.assertTrue(
            any(packed_calls), "96-channel 1x2 width-packed conv path did not execute"
        )
        for rank in range(world_size):
            self.assertEqual(outputs_v1[rank].shape, expected.shape)
            self.assertEqual(outputs_v2[rank].shape, expected.shape)
            torch.testing.assert_close(outputs_v1[rank], expected, rtol=1e-4, atol=1e-4)
            torch.testing.assert_close(outputs_v2[rank], expected, rtol=1e-4, atol=1e-4)
            # Video 1 and video 2 both run chunk 0 with full-frame SDPA
            # (_sgl_math_sdpa=False) and chunks 1 & 2 with sharded math SDPA.
            self.assertEqual(
                attn_records[rank],
                [
                    (True, False, False),
                    (False, True, True),
                    (False, True, True),
                    (True, False, False),
                    (False, True, True),
                    (False, True, True),
                ],
            )
            for attn in _attentions(vaes[rank]):
                self.assertFalse(hasattr(attn, "_sgl_math_sdpa"))

    def test_sharded_math_attention_restores_flag_on_exception(self):
        block = wanvae.WanAttentionBlock(8)
        with (
            patch.object(
                wanvae.WanAttentionBlock, "forward", side_effect=RuntimeError("boom")
            ),
            self.assertRaises(RuntimeError),
        ):
            wan_vae._run_sharded_math_attention(block, torch.randn(1, 8, 1, 2, 2))
        self.assertFalse(hasattr(block, "_sgl_math_sdpa"))

        block._sgl_math_sdpa = False
        with (
            patch.object(
                wanvae.WanAttentionBlock, "forward", side_effect=RuntimeError("boom")
            ),
            self.assertRaises(RuntimeError),
        ):
            wan_vae._run_sharded_math_attention(block, torch.randn(1, 8, 1, 2, 2))
        self.assertIs(block._sgl_math_sdpa, False)


class TestPallasDecode(_WanVAECase):
    def test_spatial_plan_720p_scaling_and_unsupported_shapes(self):
        from sglang_tpu.multimodal_gen import wan_vae_pallas

        for ws, exp_mesh, exp_bh, exp_bt in (
            (8, (2, 4), (8, 12, 8), (4, 4, 8)),
            (4, (1, 4), (8, 12, 8), (4, 4, 8)),
            (2, (1, 2), (4, 6, 4), (4, 4, 8)),
        ):
            with self.subTest(ws=ws):
                plan = wan_vae_pallas._resolve_spatial_plan(90, 160, ws)
                self.assertIsNotNone(plan)
                self.assertEqual((plan.mesh_h, plan.mesh_w), exp_mesh)
                self.assertEqual((plan.bh1, plan.bh2, plan.bh3), exp_bh)
                self.assertEqual((plan.bt1, plan.bt2, plan.bt3), exp_bt)
                self.assertEqual(plan.m1 % 128, 0)
                self.assertEqual(plan.m2 % 128, 0)
                self.assertEqual(plan.m3 % 128, 0)
                self.assertEqual(plan.up2_sub_tiles * plan.up2_r_per_sub, plan.bh2)
                self.assertEqual(plan.up2_r_per_sub * 2, plan.bh3)
                self.assertEqual(plan.nh2 * plan.up2_sub_tiles, plan.nh3)
                self.assertEqual((90 * 160) % plan.attn_bq, 0)
                self.assertEqual((90 * 160) % plan.attn_bkv, 0)

        for ws in (1, 3, 16):
            self.assertIsNone(wan_vae_pallas._resolve_spatial_plan(90, 160, ws))
        self.assertIsNone(wan_vae_pallas._resolve_spatial_plan(17, 19, 8))

    def test_fold_subpixel_matches_nearest_exact_conv2d(self):
        import numpy as np
        import torch.nn.functional as F

        from sglang_tpu.multimodal_gen import wan_vae_pallas

        torch.manual_seed(0)
        x = torch.randn(1, 8, 6, 10)
        w = torch.randn(4, 8, 3, 3)
        b = torch.randn(4)
        expected = F.conv2d(
            F.interpolate(x, scale_factor=2.0, mode="nearest-exact"), w, b, padding=1
        )

        folded = wan_vae_pallas.fold_subpixel_2x3_oihw(w.numpy())
        # Evaluate folded 2x3 kernels on zero-padded input [1, 8, 8, 12]
        xp = F.pad(x, (1, 1, 1, 1))[0]  # (C, H+2, W+2)
        h, ww = x.shape[2], x.shape[3]
        wt = torch.from_numpy(folded["wt"]).reshape(2, 4, 2, 3, 8)
        wb = torch.from_numpy(folded["wb"]).reshape(2, 4, 2, 3, 8)
        out = torch.zeros(1, 4, h * 2, ww * 2)
        for r in range(h):
            for c in range(ww):
                patch_t = xp[:, r : r + 2, c : c + 3]  # (C, 2, 3)
                patch_b = xp[:, r + 1 : r + 3, c : c + 3]
                out[0, :, 2 * r, 2 * c] = (
                    torch.einsum("ohwc,chw->o", wt[0], patch_t) + b
                )
                out[0, :, 2 * r, 2 * c + 1] = (
                    torch.einsum("ohwc,chw->o", wt[1], patch_t) + b
                )
                out[0, :, 2 * r + 1, 2 * c] = (
                    torch.einsum("ohwc,chw->o", wb[0], patch_b) + b
                )
                out[0, :, 2 * r + 1, 2 * c + 1] = (
                    torch.einsum("ohwc,chw->o", wb[1], patch_b) + b
                )
        torch.testing.assert_close(out, expected, rtol=1e-5, atol=1e-5)

        # Verify border tap slices match wt/wb outer columns.
        np.testing.assert_array_equal(
            folded["w00_l"], wt[0, :, :, 0, :].permute(1, 2, 0).numpy()
        )
        np.testing.assert_array_equal(
            folded["w01_r"], wt[1, :, :, 2, :].permute(1, 2, 0).numpy()
        )
        np.testing.assert_array_equal(
            folded["w10_l"], wb[0, :, :, 0, :].permute(1, 2, 0).numpy()
        )
        np.testing.assert_array_equal(
            folded["w11_r"], wb[1, :, :, 2, :].permute(1, 2, 0).numpy()
        )

    def test_pack_and_unpack_conv3d_nk_roundtrip(self):
        import numpy as np

        from sglang_tpu.multimodal_gen import wan_vae_pallas

        torch.manual_seed(1)
        w = torch.randn(6, 4, 3, 3, 3)
        w_nk = wan_vae_pallas.pack_conv3d_oidhw_to_nk(w)
        self.assertEqual(tuple(w_nk.shape), (18, 36))
        w_f0, w_wl, w_wr = wan_vae_pallas.unpack_nk_slices_jax(w_nk.numpy(), 4, 6)
        np.testing.assert_array_equal(
            w_f0, w[:, :, 2, :, :].permute(2, 3, 1, 0).numpy()
        )
        np.testing.assert_array_equal(
            w_wl, w[:, :, :, :, 0].permute(2, 3, 1, 0).numpy()
        )
        np.testing.assert_array_equal(
            w_wr, w[:, :, :, :, 2].permute(2, 3, 1, 0).numpy()
        )

    def test_fast_time_conv_jax_matches_causal_conv3d(self):
        import jax.numpy as jnp

        from sglang_tpu.multimodal_gen import wan_vae_pallas

        torch.manual_seed(2)
        conv = wanvae.WanCausalConv3d(4, 8, (3, 1, 1), padding=(1, 0, 0)).eval()
        x = torch.randn(1, 4, 5, 3, 4, dtype=torch.bfloat16)
        conv_bf16 = conv.to(torch.bfloat16)
        with torch.no_grad():
            y = conv_bf16(x)
            expected = wanvae._interleave_time_pairs(conv_bf16, y, 1, 4, 5, 3, 4)

        x_jax = jnp.asarray(x.permute(0, 2, 3, 4, 1).float().numpy(), jnp.bfloat16)
        w_jax = jnp.asarray(
            conv_bf16.weight.detach().permute(2, 3, 4, 1, 0).float().numpy(),
            jnp.bfloat16,
        )
        b_jax = jnp.asarray(conv_bf16.bias.detach().float().numpy(), jnp.bfloat16)
        got_jax = wan_vae_pallas.fast_time_conv_jax(x_jax, w_jax, b_jax)
        got = (
            torch.from_numpy(
                __import__("numpy").array(got_jax.astype(jnp.float32), copy=True)
            )
            .permute(0, 4, 1, 2, 3)
            .to(torch.bfloat16)
        )
        torch.testing.assert_close(got, expected, rtol=2e-2, atol=2e-2)

    def test_padded_t_lat_and_try_pallas_decode_dispatch(self):
        from sglang.multimodal_gen.runtime.layers import parallel_conv
        from sglang_tpu.multimodal_gen import wan_vae_pallas

        self.assertEqual(wan_vae_pallas._padded_t_lat(21), 21)
        self.assertEqual(wan_vae_pallas._padded_t_lat(16), 17)
        self.assertEqual(wan_vae_pallas._padded_t_lat(2), 5)
        self.assertEqual(wan_vae_pallas._padded_t_lat(5), 5)

        vae = _tiny_vae(spatial_parallel=True)
        z = torch.randn(1, 16, 16, 90, 160)  # partial tail: pads 16 -> 17
        calls = []

        def fake_op(z_loc, rank_sh, *weights):
            calls.append(
                (tuple(z_loc.shape), z_loc.dtype, int(rank_sh.item()), len(weights))
            )
            t_out = 1 + (z_loc.shape[2] - 1) * 4
            return torch.full((1, 3, t_out, 720, 1280), 0.25, dtype=torch.bfloat16)

        class _FakeGroup:
            world_size = 8
            ranks = list(range(8))
            rank_in_group = 3

        received = []

        def multi_cb(frames):
            received.append((tuple(frames.shape), frames.dtype))

        multi_cb.takes_multi_frame_chunks = True

        with (
            patch.object(wan_vae_pallas, "_is_pallas_device", lambda _x: True),
            patch.object(wan_vae_pallas.dist, "is_initialized", return_value=True),
            patch.object(wan_vae_pallas.dist, "get_world_size", return_value=8),
            patch.object(
                parallel_conv,
                "get_decode_parallel_group_coordinator",
                return_value=_FakeGroup(),
            ),
            patch.object(
                wan_vae_pallas, "_get_or_pack_weights", return_value=(torch.zeros(1),)
            ),
            patch.object(wan_vae_pallas, "_build_whole_vae_op", return_value=fake_op),
            patch.object(wan_vae_pallas, "_synchronize_tpu", lambda _ts: None),
        ):
            # Single-frame-only callback is declined cleanly.
            self.assertIsNone(
                wan_vae_pallas.try_pallas_decode(vae, z, on_frames=lambda _f: None)
            )
            self.assertEqual(calls, [])

            # Multi-frame callback runs, trims 65 -> 61 output frames, returns fp32.
            out = wan_vae_pallas.try_pallas_decode(vae, z, on_frames=multi_cb)
            self.assertIsNotNone(out)
            self.assertEqual(tuple(out.shape), (1, 3, 61, 720, 1280))
            self.assertEqual(out.dtype, torch.float32)
            self.assertEqual(calls, [((1, 1, 17, 45, 40, 16), torch.bfloat16, 3, 1)])
            self.assertEqual(received, [((1, 3, 61, 720, 1280), torch.float32)])

    def test_install_pallas_decode_dispatches_and_falls_back(self):
        from sglang_tpu.multimodal_gen import wan_vae_pallas

        vae = _tiny_vae(spatial_parallel=False)
        z = torch.randn(1, 4, 1, 2, 2)
        with (
            envs.SGLANG_TPU_ENABLE_WAN_VAE_PALLAS_DECODE.override(True),
            envs.SGLANG_TPU_ENABLE_WAN_VAE_FUSED_DECODE.override(False),
            envs.SGLANG_TPU_OPT_WAN_VAE_CONV_OUT_CHANNELS.override(None),
            envs.SGLANG_TPU_OPT_WAN_VAE_XLA_OPTIONS.override(None),
            envs.SGLANG_TPU_OPT_WAN_VAE_PRECISION.override(None),
        ):
            wan_vae.install(vae)

        sentinel = torch.full((1, 3, 1, 8, 8), 0.5)
        with patch.object(
            wan_vae_pallas, "try_pallas_decode", return_value=sentinel
        ) as mock_try:
            self.assertIs(vae.decode(z), sentinel)
            mock_try.assert_called_once()

        # Unsupported shapes return None and fall back to eager decode.
        with patch.object(
            wan_vae_pallas, "try_pallas_decode", return_value=None
        ) as mock_try:
            with torch.no_grad():
                out = vae.decode(z)
            mock_try.assert_called_once()
            self.assertEqual(tuple(out.shape), (1, 3, 1, 8, 8))


if __name__ == "__main__":
    unittest.main()
