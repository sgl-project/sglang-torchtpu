"""Code that runs inside a torch.compile'd DiT forward must trace as one graph
and must not recompile from one denoise step to the next."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.multimodal_gen.configs.models.dits.ltx_2 import LTX2Config
from sglang.multimodal_gen.configs.sample.sampling_params import SamplingParams
from sglang.multimodal_gen.runtime.layers.layernorm import FP32LayerNorm
from sglang.multimodal_gen.runtime.layers.rotary_embedding.mrope import (
    OneDRotaryEmbedding,
)
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req
from sglang.multimodal_gen.runtime.pipelines_core.stages.decoding import DecodingStage
from sglang.multimodal_gen.runtime.platforms import current_platform


def _compile(fn):
    torch._dynamo.reset()
    return torch.compile(fn, backend="eager", fullgraph=True)


class TestCompileGraphBreaks(unittest.TestCase):
    def test_fp32_layernorm_traces_without_a_break(self):
        norm = FP32LayerNorm(16, eps=1e-5).to(torch.bfloat16)
        inputs = torch.randn(4, 16, dtype=torch.bfloat16)

        with torch.no_grad():
            # An eager call first fills the fp32 parameter cache.
            expected = norm(inputs)
            torch.testing.assert_close(_compile(norm)(inputs), expected)

    def test_req_delegates_sampling_params_without_a_break(self):
        req = Req(sampling_params=SamplingParams(num_frames=5))

        def frames(x):
            return x * req.num_frames

        self.assertEqual(_compile(frames)(torch.ones(2)).tolist(), [5.0, 5.0])

    def test_model_config_extra_attrs_resolve_without_a_break(self):
        config = LTX2Config()
        config.arch_config.ltx_variant = "ltx_2"

        def scale(x):
            if getattr(config, "ltx_variant", "ltx_2") == "ltx_2_3":
                return x * 2
            return x + getattr(config, "missing_attr", 1)

        self.assertEqual(_compile(scale)(torch.ones(2)).tolist(), [2.0, 2.0])

    def test_1d_rope_traces_without_a_break(self):
        rope = OneDRotaryEmbedding(dim=8)
        pos = torch.arange(6)
        want = rope(pos)
        got = _compile(rope)(pos)
        for g, w in zip(got, want):
            torch.testing.assert_close(g, w)

    def test_platform_amp_query_traces_without_a_break(self):
        def cast(x):
            return x if current_platform.is_amp_supported() else x.float()

        self.assertEqual(_compile(cast)(torch.ones(2)).tolist(), [1.0, 1.0])

    def test_flux2_swiglu_out_traces_without_a_break(self):
        from sglang.multimodal_gen.runtime.models.dits.flux_2 import _flux2_swiglu

        attn = torch.randn(1, 4, 8, dtype=torch.bfloat16)
        mlp_in = torch.randn(1, 4, 16, dtype=torch.bfloat16)

        def fn(h, m):
            buf = h.new_empty((*h.shape[:-1], h.shape[-1] + m.shape[-1] // 2))
            _flux2_swiglu(m, out=buf[..., h.shape[-1] :])
            buf[..., : h.shape[-1]].copy_(h)
            return buf

        with torch.no_grad():
            expected = fn(attn, mlp_in)
            actual = _compile(fn)(attn, mlp_in)
        torch.testing.assert_close(actual, expected)


class TestDenoisingStepTimestep(unittest.TestCase):
    def test_step_timestep_is_not_a_view_of_the_schedule(self):
        from sglang.multimodal_gen.runtime.pipelines_core.stages.denoising import (
            DenoisingStage,
        )

        stage = DenoisingStage.__new__(DenoisingStage)
        stage._select_and_manage_model = MagicMock(return_value=(MagicMock(), 1.0))
        stage._prepare_step_attn_metadata = MagicMock(return_value=None)
        timesteps = torch.linspace(999.0, 0.0, 4)
        ctx = SimpleNamespace(timesteps=timesteps, boundary_timestep=None)

        for step_index, t_host in enumerate(timesteps):
            state = stage._prepare_step_state(
                ctx, None, None, step_index, t_host, timesteps
            )
            # A backend may key compiled executables on the storage offset.
            self.assertEqual(state.t_device.storage_offset(), 0)
            self.assertNotEqual(
                state.t_device.untyped_storage().data_ptr(),
                timesteps.untyped_storage().data_ptr(),
            )
            self.assertEqual(state.t_device.item(), t_host.item())


class _ScaleShift(torch.nn.Module):
    def forward(self, x, shift, scale):
        return x * (1 + scale) + shift


class TestWanStepCounter(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from sglang.multimodal_gen.runtime.distributed import parallel_state

        # One-rank stand-ins for the groups the DiT reads. A real distributed
        # init runs the TPU worker bootstrap, which opens a chip outside the
        # TPU lane's per-file TPU_VISIBLE_CHIPS pin.
        one_rank = SimpleNamespace(
            world_size=1,
            rank_in_group=0,
            ulysses_world_size=1,
            ring_world_size=1,
            all_gather=lambda x, dim=-1: x,
        )
        for name in ("_TP", "_SP"):
            group = patch.object(parallel_state, name, one_rank)
            group.start()
            cls.addClassCleanup(group.stop)

    @staticmethod
    def _tiny_dit(model_cls, config_cls, arch_cls):
        from sglang.multimodal_gen.configs.pipeline_configs.base import (
            PipelineConfig,
        )
        from sglang.multimodal_gen.runtime.server_args import ServerArgs

        with patch.object(PipelineConfig, "from_kwargs", return_value=PipelineConfig()):
            server_args = ServerArgs.from_kwargs(model_path="/fake")
        arch_config = arch_cls(
            num_attention_heads=2,
            attention_head_dim=12,
            in_channels=4,
            out_channels=4,
            text_dim=16,
            freq_dim=16,
            ffn_dim=32,
            num_layers=0,
        )
        with patch(
            "sglang.multimodal_gen.runtime.server_args.server_args._global_server_args",
            server_args,
        ):
            model = model_cls(config_cls(arch_config=arch_config), hf_config={})
        # The counter lives outside the blocks; the CPU fused output norm needs
        # sgl_kernel's CPU build.
        model.norm_out = _ScaleShift()
        return model.eval()

    def _tiny_wan(self):
        from sglang.multimodal_gen.configs.models.dits.wanvideo import (
            WanVideoArchConfig,
            WanVideoConfig,
        )
        from sglang.multimodal_gen.runtime.models.dits.wanvideo import (
            WanTransformer3DModel,
        )

        return self._tiny_dit(WanTransformer3DModel, WanVideoConfig, WanVideoArchConfig)

    def test_counter_stays_put_without_teacache_and_forward_compiles_once(self):
        from sglang.multimodal_gen.runtime.managers.forward_context import (
            set_forward_context,
        )

        model = self._tiny_wan()
        graphs = []

        def count_graphs(gm, example_inputs):
            graphs.append(gm)
            return gm.forward

        torch._dynamo.reset()
        compiled = torch.compile(model, backend=count_graphs)
        req = Req(sampling_params=SamplingParams(enable_teacache=False))
        hidden_states = torch.randn(1, 4, 1, 4, 4)
        encoder_hidden_states = torch.randn(1, 8, 16)
        graphs_after_first_step = None
        with torch.no_grad():
            for step, t in enumerate((999, 666, 333, 0)):
                with set_forward_context(
                    current_timestep=step, attn_metadata=None, forward_batch=req
                ):
                    compiled(hidden_states, encoder_hidden_states, torch.tensor([t]))
                if graphs_after_first_step is None:
                    graphs_after_first_step = len(graphs)

        self.assertEqual(model.cnt, 0)
        self.assertEqual(len(graphs), graphs_after_first_step)

        # A second request with the same parameters reuses the graph: dynamo
        # does not guard on the identity of the per-request Req.
        other_req = Req(sampling_params=SamplingParams(enable_teacache=False))
        with (
            torch.no_grad(),
            set_forward_context(
                current_timestep=0, attn_metadata=None, forward_batch=other_req
            ),
        ):
            compiled(hidden_states, encoder_hidden_states, torch.tensor([999]))
        self.assertEqual(len(graphs), graphs_after_first_step)

    def test_lingbot_world_counts_steps_only_for_teacache(self):
        from sglang.multimodal_gen.configs.models.dits.lingbot_world import (
            LingBotWorldArchConfig,
            LingBotWorldVideoConfig,
        )
        from sglang.multimodal_gen.runtime.managers.forward_context import (
            set_forward_context,
        )
        from sglang.multimodal_gen.runtime.models.dits.lingbot_world import (
            LingBotWorldTransformer3DModel,
        )
        from sglang.multimodal_gen.runtime.models.dits.wanvideo import (
            WanTransformer3DModel,
        )

        # Wan's TeaCache step check, which reads the counter, is borrowed.
        self.assertIs(
            LingBotWorldTransformer3DModel.should_skip_forward_for_cached_states,
            WanTransformer3DModel.should_skip_forward_for_cached_states,
        )
        model = self._tiny_dit(
            LingBotWorldTransformer3DModel,
            LingBotWorldVideoConfig,
            LingBotWorldArchConfig,
        )
        for enable_teacache, expected in ((False, 0), (True, 3)):
            model.cnt = 0
            req = Req(sampling_params=SamplingParams(enable_teacache=enable_teacache))
            with (
                self.subTest(enable_teacache=enable_teacache),
                # The cache itself is out of scope: never skip, never store.
                patch.object(
                    LingBotWorldTransformer3DModel,
                    "should_skip_forward_for_cached_states",
                    return_value=False,
                ),
                patch.object(LingBotWorldTransformer3DModel, "maybe_cache_states"),
                torch.no_grad(),
            ):
                for step, t in enumerate((999, 500, 0)):
                    with set_forward_context(
                        current_timestep=step, attn_metadata=None, forward_batch=req
                    ):
                        model(
                            torch.randn(1, 4, 1, 4, 4),
                            torch.randn(1, 8, 16),
                            torch.tensor([t]),
                        )
                self.assertEqual(model.cnt, expected)


class TestPlatformCompileGates(unittest.TestCase):
    """What a platform lets --enable-torch-compile compile."""

    def test_vae_decode_stays_eager_where_the_platform_cannot_compile_it(self):
        stage = DecodingStage.__new__(DecodingStage)
        decode = MagicMock()
        compiled_callable = MagicMock(target_id=None, compiled_module=None)
        module_path = "sglang.multimodal_gen.runtime.pipelines_core.stages.decoding"

        with patch(
            f"{module_path}.current_platform.supports_vae_torch_compile",
            return_value=False,
        ):
            result = stage._get_vae_decode_fn(
                torch.nn.Module(),
                SimpleNamespace(enable_torch_compile=True),
                decode_fn=decode,
                compiled_callable=compiled_callable,
            )

        self.assertIs(result, decode)
        compiled_callable.get_or_compile.assert_not_called()

    def test_teacache_is_dropped_where_the_platform_recompiles_on_it(self):
        for supported, compile_on, expected in (
            (False, True, False),
            (False, False, True),
            (True, True, True),
        ):
            with (
                self.subTest(supported=supported, enable_torch_compile=compile_on),
                patch.object(
                    current_platform,
                    "supports_teacache_with_torch_compile",
                    return_value=supported,
                ),
            ):
                params = SamplingParams(enable_teacache=True)
                params._drop_teacache_if_it_recompiles(
                    SimpleNamespace(enable_torch_compile=compile_on)
                )
                self.assertEqual(params.enable_teacache, expected)


class _LinearPair(torch.nn.Module):
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.linear = torch.nn.Linear(in_features, out_features, bias=False)

    def forward(self, x):
        return self.linear(x), None


class _SimpleRMSNorm(torch.nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, x):
        return torch.nn.functional.rms_norm(
            x, (x.shape[-1],), self.weight, self.variance_epsilon
        )


class _SdpaAdapter(torch.nn.Module):
    def forward(self, query, key, value, **_kwargs):
        out = torch.nn.functional.scaled_dot_product_attention(
            query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2)
        )
        return out.transpose(1, 2)


class _RecordingSwiGLU(torch.nn.Module):
    def __init__(self, inner):
        super().__init__()
        self.inner = inner
        self.out_args = []

    def forward(self, x, out=None):
        self.out_args.append(out)
        return self.inner(x, out=out)


class TestFlux2ParallelSelfAttentionCompile(unittest.TestCase):
    """Flux2ParallelSelfAttention uses torch.cat off eager CUDA/XPU."""

    @staticmethod
    def _tiny_attention():
        from sglang.multimodal_gen.runtime.models.dits.flux_2 import (
            Flux2ParallelSelfAttention,
            Flux2SwiGLU,
        )

        dim, heads, head_dim, mlp_hidden_dim = 16, 2, 8, 16
        attn = object.__new__(Flux2ParallelSelfAttention)
        torch.nn.Module.__init__(attn)
        attn.local_heads = heads
        attn.head_dim = head_dim
        attn.local_inner_dim = heads * head_dim
        attn.local_mlp_hidden_dim = mlp_hidden_dim
        attn.mlp_mult_factor = 2
        attn.out_dim = dim
        attn._enable_fp8_token_cat = False
        attn._enable_nvfp4_token_cat = False
        attn.to_qkv_mlp_proj = _LinearPair(
            dim, 3 * attn.local_inner_dim + 2 * mlp_hidden_dim
        )
        attn.norm_q = _SimpleRMSNorm(head_dim)
        attn.norm_k = _SimpleRMSNorm(head_dim)
        attn.attn = _SdpaAdapter()
        attn.mlp_act_fn = Flux2SwiGLU()
        attn.to_out = _LinearPair(attn.local_inner_dim + mlp_hidden_dim, dim)
        return attn.to(dtype=torch.bfloat16).eval()

    def test_eager_non_cuda_skips_inplace_swiglu_out(self):
        torch.manual_seed(0)
        attn = self._tiny_attention()
        recorder = _RecordingSwiGLU(attn.mlp_act_fn)
        attn.mlp_act_fn = recorder
        x = torch.randn(1, 4, 16, dtype=torch.bfloat16)

        with torch.no_grad():
            out = attn(x)

        self.assertEqual(out.shape, x.shape)
        self.assertEqual(len(recorder.out_args), 1)
        self.assertIsNone(recorder.out_args[0])

    def test_compiled_forward_uses_single_functional_cat_graph(self):
        torch.manual_seed(0)
        attn = self._tiny_attention()
        x = torch.randn(1, 4, 16, dtype=torch.bfloat16)
        graphs = []

        def capture_graphs(gm, example_inputs):
            graphs.append(gm)
            return gm.forward

        with torch.no_grad():
            expected = attn(x)
            torch._dynamo.reset()
            actual = torch.compile(attn, backend=capture_graphs, fullgraph=True)(x)

        self.assertEqual(len(graphs), 1)
        call_fns = {n.target for n in graphs[0].graph.nodes if n.op == "call_function"}
        call_methods = {
            n.target for n in graphs[0].graph.nodes if n.op == "call_method"
        }
        self.assertIn(torch.cat, call_fns)
        self.assertNotIn("new_empty", call_methods)
        self.assertNotIn("copy_", call_methods)
        torch.testing.assert_close(actual, expected)


if __name__ == "__main__":
    unittest.main()
