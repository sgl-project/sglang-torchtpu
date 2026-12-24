# SPDX-License-Identifier: Apache-2.0
"""The TPU ``RotaryEmbedding`` forward and Z-Image RoPE caches (``rope.py``):
cos|sin-cache-only rotations equal to the complex path up to rounding, and
Z-Image blocks that compile without complex tensors."""

import contextlib
import importlib.util
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.multimodal_gen.configs.models.dits.zimage import (
    ZImageArchConfig,
    ZImageDitConfig,
)
from sglang.multimodal_gen.configs.pipeline_configs.zimage import ZImagePipelineConfig
from sglang.multimodal_gen.runtime import platforms
from sglang.multimodal_gen.runtime.distributed.parallel_state import (
    maybe_init_distributed_environment_and_model_parallel,
    model_parallel_is_initialized,
)
from sglang.multimodal_gen.runtime.layers.custom_op import CustomOp
from sglang.multimodal_gen.runtime.layers.rotary_embedding import (
    RotaryEmbedding,
    _apply_rotary_emb_complex,
)
from sglang.multimodal_gen.runtime.layers.rotary_embedding import utils as rope_utils
from sglang.multimodal_gen.runtime.managers.forward_context import set_forward_context
from sglang.multimodal_gen.runtime.models.dits import zimage
from sglang.multimodal_gen.runtime.server_args import server_args as server_args_module
from sglang.multimodal_gen.runtime.utils.torch_compile import (
    compile_matching_submodules,
)
from sglang.multimodal_gen.test.single_test_file.component_accuracy.utils import (
    ensure_distributed_env_defaults,
)
from sglang.multimodal_gen.test.unit.conftest import _make_unit_server_args
from sglang.test.ci.ci_register import register_tpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang.utils import is_in_ci
from sglang_tpu.multimodal_gen import rope, worker
from sglang_tpu.multimodal_gen.platform import TpuOOTPlatform

register_tpu_ci(
    est_time=60,
    suite="nightly-tpu-4-v7",
    nightly=True,
    labels=["singlehost", "diffusion"],
)

HEAD_DIM = 128
# Z-Image and Ming-Image: 30 heads of 128 with axes (32, 48, 48), theta 256; one
# core holds all 30 heads, Ulysses 8 holds 4 of the 32 padded heads.
AXES_DIMS = (32, 48, 48)


@contextlib.contextmanager
def _installed():
    """rope.install() for the duration, restoring what it rebinds."""
    model = zimage.ZImageTransformer2DModel
    with (
        patch.object(rope_utils, "apply_rotary_embedding"),
        patch.object(CustomOp, "_oot_forward_registry", {}),
        patch.object(model, "_build_rope_cache", model.__dict__["_build_rope_cache"]),
    ):
        rope.install()
        yield


def _dispatch_as_tpu(module: torch.nn.Module) -> None:
    """Re-dispatch ``module``'s RotaryEmbeddings as a TPU worker does."""
    with patch.object(platforms, "current_platform", TpuOOTPlatform()):
        for m in module.modules():
            if type(m) is RotaryEmbedding:
                m._forward_method = m.dispatch_forward()


def _rotary() -> RotaryEmbedding:
    module = RotaryEmbedding(
        head_size=HEAD_DIM,
        rotary_dim=HEAD_DIM,
        is_neox_style=False,
        use_precomputed_cache=False,
    )
    _dispatch_as_tpu(module)
    return module


def _tables(seq_len: int, seed: int = 0):
    """Float32 Z-Image cos/sin ``[seq_len, 64]`` for image-grid positions."""
    g = torch.Generator().manual_seed(seed)
    embedder = zimage.RopeEmbedder(
        theta=256.0, axes_dims=AXES_DIMS, axes_lens=(1536, 512, 512)
    )
    ids = torch.stack(
        [
            torch.randint(0, 1536, (seq_len,), generator=g),
            torch.randint(0, 512, (seq_len,), generator=g),
            torch.randint(0, 512, (seq_len,), generator=g),
        ],
        dim=-1,
    )
    return embedder(ids)


def _complex_reference(x, cos, sin):
    freqs = torch.complex(cos.float(), sin.float()).unsqueeze(-2)
    return _apply_rotary_emb_complex(x, freqs)


def _assert_within_one_rounding(test, actual, expected_fp32_math):
    """bf16 outputs at most one bf16 ulp from the complex path's, rarely off."""
    actual, expected = actual.float(), expected_fp32_math.bfloat16().float()
    ulp = expected.abs().clamp_min(2**-126) * 2**-7
    test.assertTrue(bool(((actual - expected).abs() <= ulp).all()))
    test.assertLess((actual != expected).float().mean().item(), 1e-3)


class _GraphRecorder:
    """Dynamo backend recording each graph's call targets and complex values."""

    def __init__(self):
        self.graphs = []

    def __call__(self, gm, example_inputs):
        targets, complex_values = [], []
        for node in gm.graph.nodes:
            if node.op in ("call_function", "call_method"):
                targets.append(str(node.target))
            value = node.meta.get("example_value")
            if isinstance(value, torch.Tensor) and value.dtype.is_complex:
                complex_values.append(node.name)
        self.graphs.append((targets, complex_values))
        return gm.forward


class TestCacheRotationMatchesComplex(CustomTestCase):
    """A cos|sin-cache-only call rotates as ``_apply_rotary_emb_complex`` does."""

    # (batch, local sequence, heads): Ulysses-8 shard with the caption rows,
    # CFG-batched, and one core with all 30 heads.
    SHAPES = ((1, 544, 4), (2, 160, 4), (1, 96, 30))

    def _cases(self, dtype):
        for batch, seq_len, heads in self.SHAPES:
            g = torch.Generator().manual_seed(seq_len)
            q, k = (
                (torch.randn(batch, seq_len, heads, HEAD_DIM, generator=g) * 3).to(
                    dtype
                )
                for _ in range(2)
            )
            cos, sin = _tables(seq_len, seed=heads)
            yield (batch, seq_len, heads), q, k, cos, sin

    def test_float32_is_the_complex_product(self):
        with _installed():
            rotary = _rotary()
            for shape, q, k, cos, sin in self._cases(torch.float32):
                with self.subTest(shape=shape):
                    cache = torch.cat([cos, sin], dim=-1)
                    q_out, k_out = rotary(query=q, key=k, cos_sin_cache=cache)
                    for out, x in ((q_out, q), (k_out, k)):
                        self.assertEqual(out.dtype, torch.float32)
                        torch.testing.assert_close(
                            out, _complex_reference(x, cos, sin), rtol=2e-7, atol=1e-6
                        )

    def test_bfloat16_is_within_one_rounding_of_the_complex_product(self):
        with _installed():
            rotary = _rotary()
            for shape, q, k, cos, sin in self._cases(torch.bfloat16):
                with self.subTest(shape=shape):
                    cache = torch.cat([cos, sin], dim=-1)
                    q_out, k_out = rotary(query=q, key=k, cos_sin_cache=cache)
                    for out, x in ((q_out, q), (k_out, k)):
                        self.assertEqual(out.dtype, torch.bfloat16)
                        reference = _complex_reference(x.float(), cos, sin)
                        _assert_within_one_rounding(self, out, reference)

    def test_cache_rows_follow_the_position_offset(self):
        with _installed():
            rotary = _rotary()
            cos, sin = _tables(96)
            q, k = torch.randn(2, 1, 64, 4, HEAD_DIM).unbind(0)
            q_out, _ = rotary(
                query=q,
                key=k,
                cos_sin_cache=torch.cat([cos, sin], dim=-1),
                position_offset=32,
            )
            torch.testing.assert_close(
                q_out,
                _complex_reference(q, cos[32:], sin[32:]),
                rtol=2e-7,
                atol=1e-6,
            )

    def test_compiled_rotation_has_no_complex_values(self):
        with _installed():
            rotary = _rotary()
            cos, sin = _tables(64)
            cache = torch.cat([cos, sin], dim=-1)
            q, k = torch.randn(2, 1, 64, 4, HEAD_DIM).bfloat16().unbind(0)
            recorder = _GraphRecorder()
            torch._dynamo.reset()
            torch.compile(
                lambda q, k: rotary(query=q, key=k, cos_sin_cache=cache),
                backend=recorder,
                dynamic=False,
            )(q, k)
        self.assertTrue(recorder.graphs)
        for targets, complex_values in recorder.graphs:
            self.assertEqual(complex_values, [])
            self.assertFalse([t for t in targets if "view_as_complex" in t])

    def test_other_calls_keep_forward_native(self):
        cos, sin = _tables(64)
        cache = torch.cat([cos, sin], dim=-1)
        bf16 = torch.randn(2, 1, 64, 4, HEAD_DIM).bfloat16()
        calls = {
            # complex_freqs callers (FLUX.2, MOVA, JoyAI) and cos/sin callers
            # (Wan, LingBot-World) keep their rotation.
            "complex_freqs": (
                bf16,
                dict(complex_freqs=torch.complex(cos, sin).unsqueeze(-2)),
            ),
            "cos_sin": (bf16, dict(cos=cos, sin=sin)),
            "positions": (bf16, dict(cos_sin_cache=cache, positions=torch.arange(64))),
            "float16": (bf16.half(), dict(cos_sin_cache=cache)),
        }
        with _installed():
            rotary = _rotary()
            for name, (qk, kwargs) in calls.items():
                with (
                    self.subTest(call=name),
                    patch.object(
                        RotaryEmbedding, "forward_native", return_value="native"
                    ) as native,
                ):
                    q, k = qk.unbind(0)
                    self.assertEqual(rotary(query=q, key=k, **kwargs), "native")
                    native.assert_called_once()


class TestInstall(CustomTestCase):
    def test_tpu_dispatch_and_z_image_cache_without_complex_table(self):
        cos, sin = _tables(48)
        original = zimage.ZImageTransformer2DModel._build_rope_cache
        with _installed():
            forward = _rotary()._forward_method
            self.assertIs(forward.func, rope.rotary_embedding_forward_tpu)
            self.assertIs(
                rope_utils.apply_rotary_embedding, rope.apply_rotary_embedding_pair_swap
            )
            cache, positions, freqs_complex = (
                zimage.ZImageTransformer2DModel._build_rope_cache((cos, sin))
            )
        self.assertIsNone(freqs_complex)
        self.assertIsNone(positions)
        self.assertTrue(torch.equal(cache, original((cos, sin))[0]))
        # Off TPU the stock builder stays.
        self.assertIsNotNone(
            zimage.ZImageTransformer2DModel._build_rope_cache((cos, sin))[2]
        )


def _tiny_zimage():
    if not model_parallel_is_initialized():
        ensure_distributed_env_defaults()
        with patch.object(worker, "install_runtime_patches"):
            maybe_init_distributed_environment_and_model_parallel(tp_size=1, sp_size=1)
    arch = ZImageArchConfig(
        dim=256,
        num_layers=2,
        n_refiner_layers=1,
        num_attention_heads=2,
        n_kv_heads=2,
        cap_feat_dim=32,
        axes_dims=AXES_DIMS,
    )
    torch.manual_seed(0)
    model = zimage.ZImageTransformer2DModel(
        config=ZImageDitConfig(arch_config=arch), hf_config={}
    ).eval()
    for param in model.parameters():
        param.data.normal_(std=0.02)
    return model.bfloat16()


def _zimage_request(model, side=32, cap_len=20):
    g = torch.Generator().manual_seed(side)
    x = [torch.randn(16, 1, side, side, generator=g).bfloat16()]
    cap = [torch.randn(cap_len, 32, generator=g).bfloat16()]
    batch = SimpleNamespace(
        prompt_embeds=cap,
        negative_prompt_embeds=cap,
        height=side * 8,
        width=side * 8,
        raw_latent_shape=None,
        did_sp_shard_latents=False,
        text_seq_lens=None,
        batch_size=1,
    )
    pipeline = ZImagePipelineConfig()
    pipeline.vae_config.post_init()
    with torch.no_grad(), set_forward_context(current_timestep=0, attn_metadata=None):
        freqs = pipeline.get_freqs_cis(
            cap[0], side * 8, side * 8, torch.device("cpu"), model.rotary_emb, batch
        )
        return model(
            hidden_states=x,
            encoder_hidden_states=cap,
            timestep=torch.tensor([500.0]),
            freqs_cis=freqs,
        )


class TestZImageBlocksCompileWithoutComplex(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        cls._server_args = patch.object(
            server_args_module, "_global_server_args", _make_unit_server_args()
        )
        cls._server_args.start()

    @classmethod
    def tearDownClass(cls):
        cls._server_args.stop()

    def test_regional_graphs_rotate_without_complex_tensors(self):
        model = _tiny_zimage()
        reference = _zimage_request(model)[0]
        recorder = _GraphRecorder()
        with _installed():
            _dispatch_as_tpu(model)
            model._rope_caches.clear()
            torch._dynamo.reset()
            compiled = compile_matching_submodules(
                model,
                compile_kwargs={"backend": recorder, "dynamic": False},
            )
            out = _zimage_request(model)[0]
        self.assertGreater(compiled, 0)
        # The noise refiner, the context refiner and the main layers.
        self.assertGreaterEqual(len(recorder.graphs), 3)
        for targets, complex_values in recorder.graphs:
            self.assertEqual(complex_values, [])
            self.assertFalse(
                [t for t in targets if "complex" in t or "view_as_real" in t]
            )
        # bf16 tolerance: the two rotations differ by at most one rounding.
        torch.testing.assert_close(out, reference)


class TestRealRotationOnDevice(CustomTestCase):
    """XLA's fused float32 math stays within one bf16 rounding of the complex path."""

    @classmethod
    def setUpClass(cls):
        if importlib.util.find_spec("torch_tpu") is None:
            if is_in_ci():
                raise RuntimeError("TPU CI requires torch_tpu and a TPU device")
            raise unittest.SkipTest("torch_tpu is not installed")
        from sglang_tpu.env_override import apply_tpu_env_overrides

        apply_tpu_env_overrides()
        import torch_tpu  # noqa: F401
        import torch_tpu._internal.compile  # noqa: F401

        torch.zeros(1, device="tpu").cpu()

    def test_compiled_z_image_rotation_matches_the_complex_product(self):
        with _installed():
            rotary = _rotary()
            g = torch.Generator().manual_seed(0)
            q, k = (torch.randn(2, 1, 544, 4, HEAD_DIM, generator=g) * 3).bfloat16()
            cos, sin = _tables(544)
            cache = torch.cat([cos, sin], dim=-1)
            compiled = torch.compile(
                lambda q, k, cache: rotary(query=q, key=k, cos_sin_cache=cache),
                backend="tpu",
                dynamic=False,
            )
            outs = compiled(q.to("tpu"), k.to("tpu"), cache.to("tpu"))
        for out, x in zip(outs, (q, k)):
            self.assertEqual(out.device.type, "tpu")
            reference = _complex_reference(x.float(), cos, sin)
            _assert_within_one_rounding(self, out.cpu(), reference)


if __name__ == "__main__":
    unittest.main()
