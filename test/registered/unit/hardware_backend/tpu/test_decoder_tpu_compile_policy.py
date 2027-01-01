"""Unit tests for decoder TPU compile policy warmup."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

import contextlib
import functools
import sys
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
from parameterized import parameterized

from sglang.srt.compilation.support_torch_compile import (
    NoopCompilePolicy,
    get_torch_compile_policy,
    support_torch_compile,
)
from sglang.srt.configs.mamba_utils import (
    Mamba2CacheParams,
    Mamba2StateDType,
    Mamba2StateShape,
)
from sglang.srt.environ import envs
from sglang.srt.layers.attention.base_attn_backend import AttentionBackend
from sglang.srt.layers.attention.hybrid_linear_attn_backend import (
    HybridLinearAttnBackend,
)
from sglang.srt.layers.dp_attention import DpPaddingMode
from sglang.srt.layers.logits_processor import LogitsMetadata, LogitsProcessorOutput
from sglang.srt.layers.radix_linear_attention import RadixLinearAttention
from sglang.srt.mem_cache.allocator.swa import SWATokenToKVPoolAllocator
from sglang.srt.mem_cache.kv.state_storage import StateStorage
from sglang.srt.mem_cache.memory_pool import (
    HybridLinearKVPool,
    HybridReqToTokenPool,
    MHATokenToKVPool,
)
from sglang.srt.model_executor.forward_batch_info import (
    LogitsOutputMode,
    PPProxyTensors,
)
from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode, ForwardMode
from sglang.srt.observability.compile_timing import CompileTimingRecorder
from sglang.srt.runtime_context import get_context, get_disagg, get_parallel
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo
from sglang.srt.speculative.dflash_info import DFlashVerifyInput
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.test_utils import CustomTestCase
from sglang_tpu import sampler as tpu_sampler_module
from sglang_tpu.attention_gdn_pallas import GdnTracedMetadata, TpuGDNAttnBackend
from sglang_tpu.compilation.bucketer import Bucketer
from sglang_tpu.compilation.compiled_forward_shim import (
    CompiledForwardShim,
    _dp_attn_compute_padding,
    _dp_attn_select_bucket_shape,
)
from sglang_tpu.compilation.decoder_compile_policy import (
    DecoderTpuCompilePolicy,
    Qwen3VLDecoderTpuCompilePolicy,
    _materialize_out,
    _unpad_decoder_outputs,
)
from sglang_tpu.compilation.hybrid_linear_direct_compile import bind_traced_conv_weights
from sglang_tpu.compilation.pending_call import PendingCall
from sglang_tpu.compilation.spec_decode_compile_policy_dflash import (
    DFlashSpecDecodeCompilePolicyMixin,
    _kv_appender_specialization_key,
)
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.experimental.compilation.chain_compile_policy import (
    TpuChainSpecDecodeCompilePolicyMixin,
)
from sglang_tpu.experimental.sampling.sampling_batch_info import HostPaddedSamplingInfo
from sglang_tpu.mamba_pool import TpuMambaPool
from sglang_tpu.sampler import select_logits_output_mode
from sglang_tpu.top_k import (
    PallasDistributedTopKConfig,
    TpuVocabShard,
)


class _FakeAttnBackend:
    """Records ``init_forward_metadata`` calls so tests can assert shape."""

    def __init__(self):
        self.calls: list[tuple[int, int]] = []  # (num_tokens, bs)

    def init_forward_metadata(self, forward_batch):
        self.calls.append(
            (forward_batch.input_ids.shape[0], forward_batch.seq_lens.shape[0])
        )


# Config the compile policies read from the namespace bags; it reaches production
# only by being published (_PolicyTestCase below).
_BASE_CONFIG = {
    "page_size": 1,
    "dp_size": 1,
    "disaggregation_mode": "null",
}

# topk=1 EAGLE3 chain: the verify width is speculative_num_steps + 1.
_SPEC_NUM_STEPS = 3
_EAGLE3_CONFIG = {
    **_BASE_CONFIG,
    "speculative_algorithm": "EAGLE3",
    "speculative_num_steps": _SPEC_NUM_STEPS,
    "speculative_num_draft_tokens": _SPEC_NUM_STEPS + 1,
    "speculative_eagle_topk": 1,
}


_DFLASH_CONFIG = {
    **_BASE_CONFIG,
    "speculative_algorithm": "DFLASH",
    "speculative_num_steps": 0,
    "speculative_num_draft_tokens": 4,
    "speculative_draft_model_path": None,
    "speculative_draft_model_revision": None,
    "torch_compile_max_bs": 4,
}


class _PolicyTestCase(CustomTestCase):
    """Publishes the config the TPU compile policies read from the bags; each
    publish is undone in its own cleanup, so tests cannot leak config."""

    #: Merged underneath whatever a ``publish_config`` call passes.
    config_defaults = _BASE_CONFIG

    def setUp(self):
        super().setUp()
        self.publish_config()

    def publish_config(self, **fields):
        """Publish ``config_defaults`` overlaid with ``fields`` for this test."""
        override = get_context().override_server_args(
            **{**self.config_defaults, **fields}
        )
        override.install()
        self.addCleanup(override.restore)
        return override


class _SpecPolicyTestCase(_PolicyTestCase):
    """Adds the EAGLE3 spec config the spec policies read at construction."""

    config_defaults = _EAGLE3_CONFIG


class _FakeModel(torch.nn.Module):
    """Model stand-in; direct compile walks named_modules for linear-attention weights."""

    def __init__(self, **attrs):
        super().__init__()
        for name, value in attrs.items():
            setattr(self, name, value)


def _model_runner(device="cpu"):
    """Minimal ModelRunner stand-in for unit tests.

    prepare_forward_batch is included because _run_one calls it before
    init_forward_metadata (mirrors the runtime chain installed by
    DecoderTpuCompilePolicy.install()). get_input_embeddings sizes the EAGLE3
    draft's mm_embeds warmup variant."""
    embed_tokens = torch.nn.Embedding(8, 4)
    return SimpleNamespace(
        device=device,
        model=_FakeModel(
            forward=MagicMock(),
            prepare_forward_batch=MagicMock(),
            get_input_embeddings=lambda: embed_tokens,
        ),
        attn_backend=_FakeAttnBackend(),
        req_to_token_pool=SimpleNamespace(),
        token_to_kv_pool=SimpleNamespace(),
        token_to_kv_pool_allocator=SimpleNamespace(
            free_pages=torch.arange(4, dtype=torch.int32)
        ),
        model_config=SimpleNamespace(model_is_mrope=False),
        is_draft_worker=False,
        spec_algorithm=SpeculativeAlgorithm.NONE,
        pp_group=SimpleNamespace(is_first_rank=True, is_last_rank=True),
        prepare_dummy_forward_batch=lambda forward_batch: forward_batch,
    )


def _make_policy(model_runner=None, token_buckets=(64, 256), bs_buckets=(1, 4)):
    if model_runner is None:
        model_runner = _model_runner()
    t_bucketer = Bucketer(name="Token", buckets=list(token_buckets))
    b_bucketer = Bucketer(name="Bs", buckets=list(bs_buckets))
    return DecoderTpuCompilePolicy(
        model_runner=model_runner,
        t_bucketer=t_bucketer,
        b_bucketer=b_bucketer,
        owner=model_runner.model,
    )


def _enable_distributed_top_k(model_runner):
    shard_width = 202_048 // 16
    shard = TpuVocabShard(
        width=shard_width,
        global_vocab_size=202_048,
        org_vocab_size=202_048,
        org_vocab_start=0,
        org_vocab_count=shard_width,
        org_vocab_padded_count=shard_width,
        added_vocab_start=202_048,
        added_vocab_count=0,
    )
    logits_processor = SimpleNamespace(
        distributed_top_k_backend=tpu_sampler_module.TpuDistributedTopK(),
        do_tensor_parallel_all_gather=True,
        do_tensor_parallel_all_gather_dp_attn=False,
    )
    lm_head = SimpleNamespace(
        enable_tp=True,
        num_embeddings=202_048,
        org_vocab_size=202_048,
        tp_size=16,
        num_embeddings_per_partition=shard_width,
        shard_indices=object(),
    )
    config = PallasDistributedTopKConfig(
        shard=shard,
        world_size=16,
        model_rank=0,
        candidate_width=64,
        output_dtype=torch.bfloat16,
    )
    tpu_sampler_module._DISTRIBUTED_TOP_K_STATES[id(logits_processor)] = (
        tpu_sampler_module._DistributedTopKState(
            logits_processor=logits_processor,
            lm_head=lm_head,
            config=config,
            fallback_reason=None,
        )
    )
    model_runner.model.logits_processor = logits_processor
    model_runner.model.lm_head = lm_head
    return model_runner


def _make_distributed_top_k_policy():
    model_runner = _enable_distributed_top_k(_model_runner())
    return _make_policy(model_runner, token_buckets=(64,), bs_buckets=(64,))


def _select_logits_output_mode(policy, forward_batch):
    forward_batch.logits_output_mode = select_logits_output_mode(
        forward_batch, policy.model_runner.model
    )


def _target_and_padding(policy):
    return policy.owner, policy


def _run_cases(policy, mode):
    with get_parallel().override(
        tp_size=2,
        tp_rank=1,
        attn_tp_size=2,
        attn_tp_rank=1,
        moe_tp_size=2,
        moe_tp_rank=1,
    ):
        if mode == ForwardMode.EXTEND:
            policy._precompile_extend()
        else:
            policy._precompile_decode()


class TestDirectCompileExtraModelState(CustomTestCase):
    def test_custom_policy_forwards_kv_pool_without_replacing_runner_pool(self):
        compile_kv_pool = object()

        class CustomPolicy(DecoderTpuCompilePolicy):
            def get_direct_compile_kv_pool(self):
                return compile_kv_pool

        model_runner = _model_runner()
        runner_kv_pool = model_runner.token_to_kv_pool
        policy = CustomPolicy(model_runner=model_runner, owner=model_runner.model)
        compile_module_name = "sglang_tpu.compilation.direct_compile"
        compile_module = ModuleType(compile_module_name)
        compile_module.direct_compile = MagicMock(return_value=MagicMock())

        with patch.dict(sys.modules, {compile_module_name: compile_module}):
            policy._direct_compile(model_runner.model.forward)

        compile_module.direct_compile.assert_called_once()
        self.assertIs(
            compile_module.direct_compile.call_args.kwargs["kv_pool"], compile_kv_pool
        )
        self.assertIs(model_runner.token_to_kv_pool, runner_kv_pool)

    def test_call_and_async_warmup_trace_with_the_same_rank_tensors(self):
        """The async warmup traces the forward too, so it must pass the rank
        tensors the call path passes; without them every precompile fails."""
        model_runner = _model_runner()
        policy = DecoderTpuCompilePolicy(
            model_runner=model_runner, owner=model_runner.model
        )
        compiled = MagicMock()
        compile_module_name = "sglang_tpu.compilation.direct_compile"
        compile_module = ModuleType(compile_module_name)
        compile_module.direct_compile = MagicMock(return_value=compiled)
        rank_tensors = (torch.tensor(0), torch.tensor(1))
        policy_module = "sglang_tpu.compilation.decoder_compile_policy"

        with (
            patch.dict(sys.modules, {compile_module_name: compile_module}),
            patch(
                f"{policy_module}.get_forward_context",
                return_value=SimpleNamespace(
                    attn_backend=SimpleNamespace(forward_metadata=None)
                ),
            ),
            patch(
                f"{policy_module}.get_attention_rank_tensors",
                return_value=rank_tensors,
            ),
        ):
            call, warmup_async = policy._direct_compile(model_runner.model.forward)
            call("input_ids")
            warmup_async("input_ids")

        for recorded in (compiled.call_args, compiled.warmup_async.call_args):
            self.assertIs(recorded.kwargs["attention_rank_tensors"], rank_tensors)

    def test_custom_annotated_policy_forwards_extra_tensor_attrs(self):
        class CustomPolicy(DecoderTpuCompilePolicy):
            model_extra_tensor_attrs = (
                "object_state.value",
                "object_state.weight_alias",
            )

        model = _FakeModel(forward=MagicMock())
        support_torch_compile(model, policy=CustomPolicy)
        policy_cls = get_torch_compile_policy(model)
        self.assertIs(policy_cls, CustomPolicy)

        kv_pool = object()
        model_runner = SimpleNamespace(
            model=model,
            token_to_kv_pool=kv_pool,
            device="cpu",
            is_draft_worker=False,
            pp_group=SimpleNamespace(is_first_rank=True, is_last_rank=True),
        )
        policy = policy_cls(
            model_runner=model_runner,
            owner=model,
            tracer="direct",
        )
        compile_module_name = "sglang_tpu.compilation.direct_compile"
        compile_module = ModuleType(compile_module_name)
        compile_module.direct_compile = MagicMock(return_value=MagicMock())

        with patch.dict(sys.modules, {compile_module_name: compile_module}):
            call, warmup_async = policy._direct_compile(model.forward)

        trace_forward = compile_module.direct_compile.call_args.args[0]
        compiled = compile_module.direct_compile.return_value
        compiled.side_effect = trace_forward
        compiled.warmup_async.side_effect = trace_forward
        backend = AttentionBackend()
        metadata = object()
        backend.forward_metadata = metadata
        forward_batch = SimpleNamespace(forward_mode=ForwardMode.DECODE)
        inputs = (torch.ones(2), None, forward_batch)
        with forward_context(ForwardContext(attn_backend=backend)):
            for invoke in (call, warmup_async):
                with (
                    self.subTest(invoke=invoke.__name__),
                    patch.object(
                        backend,
                        "bind_forward_metadata",
                        wraps=backend.bind_forward_metadata,
                    ) as bind_metadata,
                ):
                    self.assertIs(invoke(*inputs), model.forward.return_value)
                    bind_metadata.assert_called_once_with(metadata, ForwardMode.DECODE)
                    self.assertIs(backend.forward_metadata, metadata)
        self.assertEqual(model.forward.call_count, 2)

        compile_module.direct_compile.assert_called_once()
        kwargs = compile_module.direct_compile.call_args.kwargs
        self.assertIs(kwargs["model"], model)
        self.assertEqual(
            kwargs["model_extra_tensor_attrs"],
            CustomPolicy.model_extra_tensor_attrs,
        )
        self.assertIs(kwargs["kv_pool"], kv_pool)
        self.assertEqual(
            kwargs["specialization_key"], policy._direct_compile_specialization_key
        )
        self.assertIn(
            "forward_batch.extend_input_logprob_token_ids_gpu",
            kwargs["ignored_argnames"],
        )


class _GdnNoInit(TpuGDNAttnBackend):
    def __init__(self, metadata: GdnTracedMetadata):  # skips the JAX op build
        self._set_traced_metadata(metadata)


class _FullKVPool(MHATokenToKVPool):
    def __init__(self, num_layers: int):  # skips allocation
        self.k_buffer = [torch.zeros(2) for _ in range(num_layers)]
        self.v_buffer = [torch.zeros(2) for _ in range(num_layers)]


class _HybridKVPool(HybridLinearKVPool):
    def __init__(self, full_kv_pool: MHATokenToKVPool):  # skips allocation
        self.full_kv_pool = full_kv_pool


class _HybridReqPool(HybridReqToTokenPool):
    def __init__(self, mamba_pool: TpuMambaPool):  # skips allocation
        self.state = StateStorage.empty(self.state_sub_pool)
        self.mamba_pool = mamba_pool


def _linear_attention() -> RadixLinearAttention:
    return RadixLinearAttention(
        layer_id=0,
        num_q_heads=1,
        num_k_heads=1,
        num_v_heads=1,
        head_q_dim=1,
        head_k_dim=1,
        head_v_dim=1,
    )


def _gdn_metadata(fill: int) -> GdnTracedMetadata:
    def tensor():
        return torch.full((2,), fill, dtype=torch.int32)

    return GdnTracedMetadata(
        distribution=tensor(),
        seq_lens=tensor(),
        state_indices=tensor(),
        query_start_loc=tensor(),
        track_indices=None,
        track_end=None,
        read_offsets=tensor(),
    )


def _cpu_mamba_pool(num_layers: int) -> TpuMambaPool:
    shape = Mamba2StateShape.create(
        tp_world_size=1,
        intermediate_size=8,
        n_groups=1,
        num_heads=1,
        head_dim=8,
        state_size=8,
        conv_kernel=4,
    )
    layers = list(range(num_layers))
    return TpuMambaPool(
        size=2,
        spec_state_size=0,
        cache_params=Mamba2CacheParams(
            dtype=Mamba2StateDType(conv=torch.float32, temporal=torch.float32),
            layers=layers,
            shape=shape,
        ),
        mamba_layer_ids=layers,
        device="cpu",
    )


class TestHybridLinearDirectCompile(CustomTestCase):
    def test_trace_binds_each_child_metadata_and_restores_it(self):
        """HybridLinearAttnBackend has no forward_metadata of its own.

        Binding only the wrapper leaves both children reading eager tensors while
        tracing, which bakes one batch's metadata into the executable.
        """
        full = AttentionBackend()
        full.token_to_kv_pool = full.req_to_token_pool = None
        eager_full = object()
        full.forward_metadata = eager_full
        linear = _GdnNoInit(_gdn_metadata(0))
        eager_linear = linear.traced_metadata()
        backend = HybridLinearAttnBackend(
            full_attn_backend=full, linear_attn_backend=linear, full_attn_layers=[0]
        )
        seen = []

        def forward(*_args, **_kwargs):
            seen.append((full.forward_metadata, linear.traced_metadata()))
            return torch.zeros(1)

        model_runner = _model_runner()
        model_runner.model.forward = forward
        policy = DecoderTpuCompilePolicy(
            model_runner=model_runner, owner=model_runner.model
        )
        compile_module_name = "sglang_tpu.compilation.direct_compile"
        compile_module = ModuleType(compile_module_name)
        compile_module.direct_compile = MagicMock(return_value=MagicMock())
        forward_batch = SimpleNamespace(forward_mode=ForwardMode.DECODE)
        graph_full, graph_linear = object(), _gdn_metadata(7)

        with (
            patch.dict(sys.modules, {compile_module_name: compile_module}),
            forward_context(ForwardContext(attn_backend=backend)),
        ):
            call, _ = policy._direct_compile(forward)
            call("input_ids", None, forward_batch)
            trace_forward = compile_module.direct_compile.call_args.args[0]
            trace_forward(
                (graph_full, graph_linear),
                "input_ids",
                None,
                forward_batch,
                attention_rank_tensors=(),
            )

        passed_full, passed_linear = (
            compile_module.direct_compile.return_value.call_args.args[0]
        )
        self.assertIs(passed_full, eager_full)
        self.assertEqual([id(t) for t in passed_linear], [id(t) for t in eager_linear])
        traced_full, traced_linear = seen[-1]
        self.assertIs(traced_full, graph_full)
        self.assertEqual([id(t) for t in traced_linear], [id(t) for t in graph_linear])
        self.assertIs(full.forward_metadata, eager_full)
        self.assertEqual(
            [id(t) for t in linear.traced_metadata()], [id(t) for t in eager_linear]
        )

    def test_kv_pool_swaps_full_kv_then_linear_state(self):
        """get_state and set_state must agree on one layout.

        A split at the wrong index still traces, but hands KV buffers to the GDN
        layers (or the reverse) and silently corrupts both caches.
        """
        num_layers = 2
        full_kv_pool = _FullKVPool(num_layers)
        mamba_pool = _cpu_mamba_pool(num_layers)
        model_runner = _model_runner()
        model_runner.model.gdn = _linear_attention()
        model_runner.token_to_kv_pool = _HybridKVPool(full_kv_pool)
        model_runner.req_to_token_pool = _HybridReqPool(mamba_pool)
        policy = DecoderTpuCompilePolicy(
            model_runner=model_runner, owner=model_runner.model
        )

        kv_pool = policy.get_direct_compile_kv_pool()
        expected = [
            *full_kv_pool.k_buffer,
            *full_kv_pool.v_buffer,
            *mamba_pool.get_state(),
        ]
        self.assertEqual(
            [id(t) for t in kv_pool.get_state()], [id(t) for t in expected]
        )
        replacement = [torch.empty_like(t) for t in expected]
        kv_pool.set_state(replacement)
        num_full = 2 * num_layers
        self.assertEqual(
            [id(t) for t in [*full_kv_pool.k_buffer, *full_kv_pool.v_buffer]],
            [id(t) for t in replacement[:num_full]],
        )
        self.assertEqual(
            [id(t) for t in mamba_pool.get_state()],
            [id(t) for t in replacement[num_full:]],
        )

    def test_kv_pool_without_linear_layers_leaves_linear_state_out(self):
        """An MTP draft shares the target's hybrid pools but runs no GDN layer.

        Lifting the GDN state would copy_ fresh buffers into it on every draft
        forward, so Raiden P/D would move rows of the stale registered buffers.
        """
        full_kv_pool = _FullKVPool(2)
        model_runner = _model_runner()
        model_runner.token_to_kv_pool = _HybridKVPool(full_kv_pool)
        model_runner.req_to_token_pool = _HybridReqPool(_cpu_mamba_pool(2))
        policy = DecoderTpuCompilePolicy(
            model_runner=model_runner, owner=model_runner.model
        )

        self.assertIs(policy.get_direct_compile_kv_pool(), full_kv_pool)

    def test_kv_pool_lifts_topk_capture_buffers(self):
        """Routed-experts / indexer capture writes process-global buffers in forward.

        Unless direct_compile carries them as mutable state, tracing leaves a
        placeholder write in the live buffer and the first read after a forward fails.
        """
        full_kv_pool = _FullKVPool(2)
        model_runner = _model_runner()
        model_runner.token_to_kv_pool = full_kv_pool
        policy = DecoderTpuCompilePolicy(
            model_runner=model_runner, owner=model_runner.model
        )
        experts = SimpleNamespace(device_cache=SimpleNamespace(buffer=torch.zeros(3)))
        indexer = SimpleNamespace(device_cache=SimpleNamespace(buffer=torch.zeros(4)))
        module = "sglang_tpu.compilation.decoder_compile_policy"

        with (
            patch(f"{module}.get_global_experts_capturer", return_value=experts),
            patch(f"{module}.get_global_indexer_capturer", return_value=indexer),
        ):
            kv_pool = policy.get_direct_compile_kv_pool()
        expected = [
            *full_kv_pool.get_state(),
            experts.device_cache.buffer,
            indexer.device_cache.buffer,
        ]
        self.assertEqual(
            [id(t) for t in kv_pool.get_state()], [id(t) for t in expected]
        )
        replacement = [torch.empty_like(t) for t in expected]
        kv_pool.set_state(replacement)
        self.assertEqual(
            [id(t) for t in full_kv_pool.get_state()],
            [id(t) for t in replacement[:4]],
        )
        self.assertIs(experts.device_cache.buffer, replacement[4])
        self.assertIs(indexer.device_cache.buffer, replacement[5])

    def test_trace_derives_conv_weights_from_the_traced_conv1d_weight(self):
        """RadixLinearAttention keeps conv_weights as a view of conv1d.weight.

        Read as-is while tracing, the graph uses a tensor no input provides and
        the compile aborts; lifted as an input, execute re-materializes the view
        on every call. The trace must view the placeholder weight instead.
        """
        layer = torch.nn.Module()
        layer.conv1d = torch.nn.Conv1d(4, 4, 3, groups=4, bias=False)
        eager_view = layer.conv1d.weight.view(4, 3)
        layer.attn = RadixLinearAttention(
            layer_id=0,
            num_q_heads=1,
            num_k_heads=1,
            num_v_heads=1,
            head_q_dim=1,
            head_k_dim=1,
            head_v_dim=1,
            conv_weights=eager_view,
        )
        model = torch.nn.ModuleList([layer])
        placeholder = torch.nn.Parameter(torch.ones(4, 1, 3))
        eager_weight = layer.conv1d.weight
        # direct_compile swaps parameters for placeholders before tracing.
        layer.conv1d.weight = placeholder
        with bind_traced_conv_weights(model):
            self.assertIs(layer.attn.conv_weights._base, placeholder)
            self.assertEqual(tuple(layer.attn.conv_weights.shape), (4, 3))
        layer.conv1d.weight = eager_weight
        self.assertIs(layer.attn.conv_weights, eager_view)


class TestLogitsOutputMode(_PolicyTestCase):
    def test_compiled_logits_ignore_logical_mode_after_tpu_dp_padding(self):
        policy = _make_distributed_top_k_policy()
        forward_batch = policy._make_dummy_forward_batch(
            num_tokens=64, bs=64, mode=ForwardMode.EXTEND
        )

        def consume_mode(value, batch):
            metadata = LogitsMetadata.from_forward_batch(batch)
            return value + int(metadata.forward_mode)

        from sglang_tpu.tpu_platform import TpuSRTPlatform

        with patch(
            "sglang.srt.layers.logits_processor.platforms.current_platform",
            TpuSRTPlatform(),
        ):
            torch._dynamo.reset()
            self.addCleanup(torch._dynamo.reset)
            compiled = torch.compile(consume_mode, backend="eager", fullgraph=True)
            value = torch.zeros(1)
            compiled(value, forward_batch)

            forward_batch._original_forward_mode = ForwardMode.IDLE
            with torch._dynamo.config.patch(error_on_recompile=True):
                result = compiled(value, forward_batch)

        self.assertEqual(result.item(), int(ForwardMode.EXTEND))

    def test_specialization_key_uses_selected_logits_mode(self):
        policy = _make_policy()
        forward_batch = SimpleNamespace(
            forward_mode=ForwardMode.DECODE,
            capture_hidden_mode=CaptureHiddenMode.NULL,
            batch_size=64,
            logits_output_mode=LogitsOutputMode.DISTRIBUTED_TOP_K,
        )
        candidate_key = policy._direct_compile_specialization_key(
            None, torch.arange(64), None, forward_batch
        )
        forward_batch.logits_output_mode = LogitsOutputMode.FULL_VOCAB
        fallback_key = policy._direct_compile_specialization_key(
            None, torch.arange(64), None, forward_batch
        )

        self.assertIs(candidate_key[-1], LogitsOutputMode.DISTRIBUTED_TOP_K)
        self.assertIs(fallback_key[-1], LogitsOutputMode.FULL_VOCAB)
        self.assertEqual(fallback_key[:-1], candidate_key[:-1])

    def test_non_logits_boundary_ignores_logits_output_mode(self):
        policy = _make_policy()
        policy.owner = object()
        forward_batch = SimpleNamespace(
            forward_mode=ForwardMode.DECODE,
            capture_hidden_mode=CaptureHiddenMode.NULL,
            batch_size=64,
            logits_output_mode=LogitsOutputMode.DISTRIBUTED_TOP_K,
        )
        candidate_key = policy._direct_compile_specialization_key(
            None, torch.arange(64), None, forward_batch
        )
        forward_batch.logits_output_mode = LogitsOutputMode.FULL_VOCAB

        self.assertIsNone(candidate_key[-1])
        self.assertEqual(
            candidate_key,
            policy._direct_compile_specialization_key(
                None, torch.arange(64), None, forward_batch
            ),
        )

    def test_mode_selection_uses_the_padded_physical_batch(self):
        policy = _make_distributed_top_k_policy()
        forward_batch = policy._make_dummy_forward_batch(
            num_tokens=1, bs=1, mode=ForwardMode.DECODE
        )

        self.assertIs(forward_batch.logits_output_mode, LogitsOutputMode.FULL_VOCAB)
        policy.prepare_forward_batch(forward_batch)
        _select_logits_output_mode(policy, forward_batch)

        self.assertEqual(forward_batch._tpu_real_b, 1)
        self.assertEqual(forward_batch.batch_size, 64)
        self.assertEqual(forward_batch.sampling_info.uniform_top_k, 50)
        self.assertEqual(forward_batch.sampling_info.top_ks[0].item(), 50)
        self.assertIs(
            forward_batch.logits_output_mode,
            LogitsOutputMode.DISTRIBUTED_TOP_K,
        )

    def test_compiled_logits_do_not_read_eager_logprob_metadata(self):
        policy = _make_distributed_top_k_policy()
        forward_batch = policy._make_dummy_forward_batch(
            num_tokens=64, bs=64, mode=ForwardMode.EXTEND
        )
        forward_batch.return_logprob = True
        forward_batch.top_logprobs_nums = [5] * 64
        forward_batch.token_ids_logprobs = [[3, 7]] * 64
        forward_batch.extend_input_logprob_token_ids_gpu = torch.tensor([3, 7])
        forward_batch.extend_logprob_start_lens_cpu = list(
            forward_batch.extend_seq_lens_cpu
        )

        policy.prepare_forward_batch(forward_batch)
        _select_logits_output_mode(policy, forward_batch)
        logits_processor = policy.model_runner.model.logits_processor
        logits_processor.compute_input_logprobs = False

        def consume_mode(value, batch):
            metadata = LogitsMetadata.from_forward_batch(
                batch,
                compute_input_logprobs=logits_processor.compute_input_logprobs,
            )
            offset = (
                64
                if batch.logits_output_mode is LogitsOutputMode.DISTRIBUTED_TOP_K
                else 0
            )
            return value + offset + int(metadata.extend_return_logprob)

        torch._dynamo.reset()
        self.addCleanup(torch._dynamo.reset)
        compiled = torch.compile(consume_mode, backend="eager", fullgraph=True)
        value = torch.zeros(1)
        for mode in LogitsOutputMode:
            forward_batch.logits_output_mode = mode
            compiled(value, forward_batch)

        forward_batch.top_logprobs_nums = [10] * 64
        forward_batch.token_ids_logprobs = [[11, 13]] * 64
        forward_batch.extend_input_logprob_token_ids_gpu = torch.tensor([11, 13])
        with torch._dynamo.config.patch(error_on_recompile=True):
            for mode in LogitsOutputMode:
                forward_batch.logits_output_mode = mode
                compiled(value, forward_batch)

        logits_metadata = LogitsMetadata.from_forward_batch(
            forward_batch, compute_input_logprobs=False
        )

        self.assertFalse(logits_metadata.extend_return_logprob)
        self.assertIsNone(logits_metadata.top_logprobs_nums)
        self.assertIsNone(logits_metadata.token_ids_logprobs)
        self.assertIsNone(logits_metadata.extend_input_logprob_token_ids_gpu)
        self.assertTrue(forward_batch.return_logprob)
        self.assertEqual(forward_batch.top_logprobs_nums, [10] * 64)
        self.assertEqual(forward_batch.token_ids_logprobs, [[11, 13]] * 64)
        self.assertEqual(
            forward_batch.extend_input_logprob_token_ids_gpu.tolist(), [11, 13]
        )


class TestDecoderOutputUnpadding(CustomTestCase):
    def test_global_top_k_rows_follow_the_real_batch_size(self):
        output = LogitsProcessorOutput(
            next_token_logits=None,
            next_token_global_top_k_logits=torch.randn(4, 8),
            next_token_global_top_k_token_ids=torch.arange(32).reshape(4, 8),
            hidden_states=torch.randn(6, 16),
        )
        forward_batch = SimpleNamespace(
            _tpu_real_q=3,
            _tpu_real_b=2,
            batch_size=4,
            input_ids=torch.arange(6),
            positions=torch.arange(6),
        )

        _unpad_decoder_outputs(output, forward_batch)

        self.assertIsNone(output.next_token_logits)
        self.assertEqual(output.next_token_global_top_k_logits.shape[0], 2)
        self.assertEqual(output.next_token_global_top_k_token_ids.shape[0], 2)
        self.assertEqual(output.hidden_states.shape[0], 3)
        self.assertEqual(forward_batch.batch_size, 2)
        self.assertEqual(forward_batch.input_ids.shape[0], 3)


class TestInstallExtendCap(_PolicyTestCase):
    def _install_policy(self, *, prefill_max_requests, dp_attention):
        model = SimpleNamespace(
            forward=MagicMock(),
            prepare_forward_batch=MagicMock(),
        )
        # install() reads the compile grid and prefill cap from the published config.
        self.publish_config(
            chunked_prefill_size=None,
            max_prefill_tokens=2048,
            torch_compile_max_bs=64,
            prefill_max_requests=prefill_max_requests,
        )
        model_runner = SimpleNamespace(
            model=model,
            forward=MagicMock(),
            is_draft_worker=False,
            pp_group=SimpleNamespace(is_first_rank=True, is_last_rank=True),
            model_config=SimpleNamespace(context_len=4096),
            server_args=SimpleNamespace(
                prefill_max_requests=prefill_max_requests,
                unsafe_save_torch_compile_bundle=None,
                unsafe_load_torch_compile_bundle=None,
            ),
        )
        t_bucketer = Bucketer(name="Token", buckets=[64, 2048])
        b_bucketer = Bucketer(name="Bs", buckets=[16, 32, 64])
        policy = DecoderTpuCompilePolicy(model_runner=model_runner, owner=model)
        policy.backend = "eager"

        with (
            patch(
                "sglang_tpu.compilation.decoder_compile_policy.build_bucketers",
                return_value=(t_bucketer, b_bucketer),
            ),
            patch(
                "sglang_tpu.compilation.decoder_compile_policy.is_dp_attention_enabled",
                return_value=dp_attention,
            ),
            patch(
                "sglang_tpu.compilation.decoder_compile_policy.torch.compile",
                return_value=MagicMock(),
            ),
            patch.object(policy, "_install_dp_idle_as_decode"),
        ):
            self.assertTrue(policy.install())

        return policy

    def test_non_dp_uses_configured_prefill_cap(self):
        policy = self._install_policy(prefill_max_requests=16, dp_attention=False)
        self.assertEqual(policy.extend_bs, 16)

    def test_non_dp_without_prefill_cap_uses_decode_max(self):
        policy = self._install_policy(prefill_max_requests=None, dp_attention=False)
        self.assertEqual(policy.extend_bs, 64)

    def test_dp_attention_uses_decode_max(self):
        policy = self._install_policy(prefill_max_requests=16, dp_attention=True)
        self.assertEqual(policy.extend_bs, 64)

    def test_context_length_does_not_cap_aggregate_chunked_prefill(self):
        model = SimpleNamespace(
            forward=MagicMock(),
            prepare_forward_batch=MagicMock(),
        )
        model_runner = SimpleNamespace(
            model=model,
            forward=MagicMock(),
            is_draft_worker=False,
            pp_group=SimpleNamespace(is_first_rank=True, is_last_rank=True),
            # The context limit applies to each request, while the flattened
            # token dimension covers the aggregate prefill batch.
            model_config=SimpleNamespace(context_len=4096),
            server_args=SimpleNamespace(
                prefill_max_requests=16,
                tpu_compile_tokens=[1024, 4096, 8192],
                tpu_compile_bs=[16],
                unsafe_save_torch_compile_bundle=None,
                unsafe_load_torch_compile_bundle=None,
            ),
        )
        # The 8192 ceiling derives from chunked_prefill_size via the bags;
        # the explicit bucket lists stay on the instance.
        self.publish_config(
            chunked_prefill_size=8192,
            max_prefill_tokens=16384,
            torch_compile_max_bs=16,
        )
        policy = DecoderTpuCompilePolicy(model_runner=model_runner, owner=model)
        policy.backend = "eager"

        with (
            patch(
                "sglang_tpu.compilation.decoder_compile_policy.is_dp_attention_enabled",
                return_value=False,
            ),
            patch(
                "sglang_tpu.compilation.decoder_compile_policy.torch.compile",
                return_value=MagicMock(),
            ),
        ):
            self.assertTrue(policy.install())

        self.assertEqual(policy.t_bucketer.buckets, [1024, 4096, 8192])
        self.assertEqual(policy.t_bucketer.next_bucket(8192), 8192)

    def test_target_model_keeps_outer_compile_boundary(self):
        original_outer = MagicMock(name="outer_forward")
        original_backbone = MagicMock(name="backbone_forward")
        model = SimpleNamespace(
            forward=original_outer,
            model=SimpleNamespace(forward=original_backbone),
            logits_processor=SimpleNamespace(compute_input_logprobs=True),
            prepare_forward_batch=MagicMock(),
        )
        model_runner = SimpleNamespace(
            model=model,
            forward=MagicMock(),
            is_draft_worker=False,
            pp_group=SimpleNamespace(is_first_rank=True, is_last_rank=True),
            model_config=SimpleNamespace(context_len=4096),
            server_args=SimpleNamespace(
                prefill_max_requests=16,
                unsafe_save_torch_compile_bundle=None,
                unsafe_load_torch_compile_bundle=None,
            ),
        )
        # install() reads the compile grid from the bags.
        self.publish_config(
            chunked_prefill_size=None,
            max_prefill_tokens=2048,
            torch_compile_max_bs=64,
        )
        policy = DecoderTpuCompilePolicy(model_runner=model_runner, owner=model)
        policy.backend = "eager"
        compiled_outer = MagicMock(name="compiled_outer")

        with (
            patch(
                "sglang_tpu.compilation.decoder_compile_policy.build_bucketers",
                return_value=(
                    Bucketer(name="Token", buckets=[64, 2048]),
                    Bucketer(name="Bs", buckets=[16, 32, 64]),
                ),
            ),
            patch(
                "sglang_tpu.compilation.decoder_compile_policy.is_dp_attention_enabled",
                return_value=False,
            ),
            patch(
                "sglang_tpu.compilation.decoder_compile_policy.torch.compile",
                return_value=compiled_outer,
            ) as compile_mock,
        ):
            self.assertTrue(policy.install())

        self.assertIs(model.model.forward, original_backbone)
        self.assertFalse(model.logits_processor.compute_input_logprobs)
        self.assertIs(policy.compiled_forward_shim.fn, compiled_outer)
        compile_mock.assert_called_once()
        self.assertIs(compile_mock.call_args.args[0].__wrapped__, original_outer)

    def test_draft_compiles_backbone_and_logits_as_separate_regions(self):
        original_outer = MagicMock(name="outer_forward")
        original_backbone = MagicMock(name="backbone_forward")
        original_logits = MagicMock(name="logits_forward")
        logits_processor = SimpleNamespace(forward=original_logits)
        model = SimpleNamespace(
            forward=original_outer,
            model=SimpleNamespace(forward=original_backbone),
            logits_processor=logits_processor,
            prepare_forward_batch=MagicMock(),
        )
        model_runner = SimpleNamespace(
            model=model,
            forward=MagicMock(),
            is_draft_worker=True,
            pp_group=SimpleNamespace(is_first_rank=True, is_last_rank=True),
            model_config=SimpleNamespace(context_len=4096),
            server_args=SimpleNamespace(
                prefill_max_requests=16,
                unsafe_save_torch_compile_bundle=None,
                unsafe_load_torch_compile_bundle=None,
            ),
        )
        # install() reads the compile grid from the bags.
        self.publish_config(
            chunked_prefill_size=None,
            max_prefill_tokens=2048,
            torch_compile_max_bs=64,
        )
        policy = DecoderTpuCompilePolicy(model_runner=model_runner, owner=model)
        policy.backend = "eager"
        compiled_backbone = MagicMock(name="compiled_backbone")
        compiled_logits = MagicMock(name="compiled_logits")

        with (
            patch(
                "sglang_tpu.compilation.decoder_compile_policy.build_bucketers",
                return_value=(
                    Bucketer(name="Token", buckets=[64, 2048]),
                    Bucketer(name="Bs", buckets=[16, 32, 64]),
                ),
            ),
            patch(
                "sglang_tpu.compilation.decoder_compile_policy.is_dp_attention_enabled",
                return_value=False,
            ),
            patch(
                "sglang_tpu.compilation.decoder_compile_policy.torch.compile",
                side_effect=[compiled_backbone, compiled_logits],
            ) as compile_mock,
        ):
            self.assertTrue(policy.install())

        self.assertEqual(compile_mock.call_count, 2)
        self.assertIs(model.model.forward, compiled_backbone)
        self.assertIs(logits_processor.forward, compiled_logits)
        self.assertIs(policy.compiled_forward_shim.fn, original_outer)

    def test_draft_compiles_direct_draft_model_without_submodule_or_logits_processor(
        self,
    ):
        original_forward = MagicMock(name="direct_draft_forward")
        model = SimpleNamespace(
            forward=original_forward,
            prepare_forward_batch=MagicMock(),
        )
        model_runner = SimpleNamespace(
            model=model,
            forward=MagicMock(),
            is_draft_worker=True,
            pp_group=SimpleNamespace(is_first_rank=True, is_last_rank=True),
            model_config=SimpleNamespace(context_len=4096),
            server_args=SimpleNamespace(
                prefill_max_requests=16,
                unsafe_save_torch_compile_bundle=None,
                unsafe_load_torch_compile_bundle=None,
            ),
        )
        # install() reads the compile grid from the bags.
        self.publish_config(
            chunked_prefill_size=None,
            max_prefill_tokens=2048,
            torch_compile_max_bs=64,
        )
        policy = DecoderTpuCompilePolicy(model_runner=model_runner, owner=model)
        policy.backend = "eager"
        compiled_model = MagicMock(name="compiled_model")

        with (
            patch(
                "sglang_tpu.compilation.decoder_compile_policy.build_bucketers",
                return_value=(
                    Bucketer(name="Token", buckets=[64, 2048]),
                    Bucketer(name="Bs", buckets=[16, 32, 64]),
                ),
            ),
            patch(
                "sglang_tpu.compilation.decoder_compile_policy.is_dp_attention_enabled",
                return_value=False,
            ),
            patch(
                "sglang_tpu.compilation.decoder_compile_policy.torch.compile",
                return_value=compiled_model,
            ) as compile_mock,
        ):
            self.assertTrue(policy.install())

        self.assertEqual(compile_mock.call_count, 1)
        self.assertIs(model.forward, policy.compiled_forward_shim)
        self.assertIs(policy.compiled_forward_shim.fn, compiled_model)


class TestQwen3VLDecoderPolicy(_PolicyTestCase):
    def _forward_batch(self, sampling_info=None):
        return SimpleNamespace(
            _tpu_real_q=3,
            _tpu_real_b=2,
            batch_size=4,
            seq_lens=torch.zeros(4, dtype=torch.int32),
            sampling_info=sampling_info,
            forward_mode=ForwardMode.EXTEND,
        )

    def test_slices_raw_hidden_states_before_logits_processing(self):
        policy = Qwen3VLDecoderTpuCompilePolicy()
        out = torch.arange(20, dtype=torch.float32).reshape(5, 4)

        result = policy.finalize_forward_batch(out, self._forward_batch())

        self.assertEqual(result.shape, (3, 4))

    def test_returns_the_same_tensor_when_no_trim_is_needed(self):
        # A no-op slice still produces a strided view, which torch_tpu
        # materializes as a same-shape identity copy in its own program between
        # decode steps. Identity, not just equality, is what proves no view was
        # created -- assertEqual on the shapes would pass either way.
        policy = Qwen3VLDecoderTpuCompilePolicy()
        forward_batch = self._forward_batch()
        forward_batch._tpu_real_q = 5
        out = torch.arange(20, dtype=torch.float32).reshape(5, 4)

        result = policy.finalize_forward_batch(out, forward_batch)

        self.assertIs(result, out)

    def test_returns_the_same_tensors_in_the_aux_hidden_state_branch(self):
        # The aux branch slices once per captured layer, so a no-op slice here
        # multiplies the identity copies.
        policy = Qwen3VLDecoderTpuCompilePolicy()
        forward_batch = self._forward_batch()
        forward_batch._tpu_real_q = 5
        hidden_states = torch.arange(20, dtype=torch.float32).reshape(5, 4)
        aux = [torch.ones(5, 4), torch.zeros(5, 4)]

        result_hidden, result_aux = policy.finalize_forward_batch(
            (hidden_states, aux), forward_batch
        )

        self.assertIs(result_hidden, hidden_states)
        self.assertIs(result_aux[0], aux[0])
        self.assertIs(result_aux[1], aux[1])

    def test_still_trims_when_the_batch_was_padded(self):
        # The skip must be conditional on the shape, not unconditional.
        policy = Qwen3VLDecoderTpuCompilePolicy()
        forward_batch = self._forward_batch()  # _tpu_real_q=3
        hidden_states = torch.arange(20, dtype=torch.float32).reshape(5, 4)
        aux = [torch.ones(5, 4)]

        result_hidden, result_aux = policy.finalize_forward_batch(
            (hidden_states, aux), forward_batch
        )

        self.assertEqual(result_hidden.shape, (3, 4))
        self.assertEqual(result_aux[0].shape, (3, 4))

    def test_host_padded_extend_keeps_the_bucket_rows(self):
        """The experimental spec worker samples and writes draft KV at the buckets.

        Trimming to the live tokens here would run the eager logits and the draft
        KV writer once per prompt length while serving.
        """
        policy = Qwen3VLDecoderTpuCompilePolicy()
        sampling_info = HostPaddedSamplingInfo(
            temperatures=torch.ones((4, 1)),
            top_ps=torch.ones((4,)),
            top_ks=torch.ones((4,), dtype=torch.int32),
            min_ps=torch.zeros((4,)),
            is_all_greedy=True,
            is_any_greedy=True,
            need_top_p_sampling=False,
            need_top_k_sampling=False,
            need_min_p_sampling=False,
            vocab_size=8,
            device="cpu",
            host_pad_bs=lambda bs: bs,
            real_batch_size=4,
        )
        forward_batch = self._forward_batch(sampling_info)
        hidden_states = torch.zeros(5, 4)
        aux = [torch.ones(5, 4)]

        result_hidden, result_aux = policy.finalize_forward_batch(
            (hidden_states, aux), forward_batch
        )

        self.assertIs(result_hidden, hidden_states)
        self.assertIs(result_aux[0], aux[0])
        self.assertEqual(forward_batch.seq_lens.shape, (4,))

    @staticmethod
    def _policy_for(*, multimodal: bool):
        """Policy whose owner model does / does not expose the VL image path."""
        model = SimpleNamespace()
        if multimodal:
            model.get_image_feature = lambda *args, **kwargs: None
        return Qwen3VLDecoderTpuCompilePolicy(model_runner=SimpleNamespace(model=model))

    def test_rejects_dp_attention_for_a_wrapper_that_does_not_serve_it(self):
        # A wrapper whose image steps or logits run eager collectives hangs
        # under DP attention; fail at install as before.
        policy = self._policy_for(multimodal=True)
        model_name = type(policy.model_runner.model).__name__

        with (
            patch(
                "sglang_tpu.compilation.decoder_compile_policy.is_dp_attention_enabled",
                return_value=True,
            ),
            patch.object(
                DecoderTpuCompilePolicy, "install", return_value=True
            ) as base_install,
        ):
            with self.assertRaisesRegex(NotImplementedError, f"^{model_name}: "):
                policy.install()

        base_install.assert_not_called()

    def test_allows_dp_attention_for_a_wrapper_that_serves_it(self):
        # Kimi opts in: one input_embeds program per image step on every rank
        # and a compiled logits processor.
        policy = self._policy_for(multimodal=True)
        policy.model_runner.model.serves_dp_attention = True

        with (
            patch(
                "sglang_tpu.compilation.decoder_compile_policy.is_dp_attention_enabled",
                return_value=True,
            ),
            patch.object(
                DecoderTpuCompilePolicy, "install", return_value=True
            ) as base_install,
        ):
            self.assertTrue(policy.install())

        base_install.assert_called_once()

    def test_allows_dp_attention_at_text_only_install(self):
        # This policy is also attached to the text-only backbone, where none of
        # the VL machinery the DP restriction covers is reachable.
        policy = self._policy_for(multimodal=False)

        with (
            patch(
                "sglang_tpu.compilation.decoder_compile_policy.is_dp_attention_enabled",
                return_value=True,
            ),
            patch.object(
                DecoderTpuCompilePolicy, "install", return_value=True
            ) as base_install,
        ):
            self.assertTrue(policy.install())

        base_install.assert_called_once()

    def test_restores_extend_metadata_before_logits_processing(self):
        policy = Qwen3VLDecoderTpuCompilePolicy()
        forward_batch = self._forward_batch()
        forward_batch.input_ids = torch.arange(5)
        forward_batch.positions = torch.arange(5)
        forward_batch.out_cache_loc = torch.arange(5)
        forward_batch.extend_seq_lens = torch.tensor([2, 1, 0, 0])
        forward_batch.extend_seq_lens_cpu = [2, 1, 0, 0]
        forward_batch.extend_prefix_lens_cpu = [0, 0, 0, 0]
        forward_batch.extend_logprob_start_lens_cpu = [0, 0, 0, 0]
        forward_batch.mm_input_embeds = torch.zeros(5, 4)
        hidden_states = torch.arange(20, dtype=torch.float32).reshape(5, 4)

        result = policy.finalize_forward_batch(hidden_states, forward_batch)
        last_index = torch.cumsum(forward_batch.extend_seq_lens, dim=0) - 1
        sampled_hidden_states = result[last_index]

        self.assertEqual(forward_batch.batch_size, 2)
        self.assertEqual(forward_batch.extend_seq_lens.tolist(), [2, 1])
        self.assertEqual(forward_batch.extend_seq_lens_cpu, [2, 1])
        self.assertEqual(forward_batch.mm_input_embeds.shape, (3, 4))
        self.assertEqual(sampled_hidden_states.shape, (2, 4))

    def test_direct_warmup_matches_serving_call_convention(self):
        model_runner = _model_runner()
        model_runner.model.get_image_feature = MagicMock()
        model_runner.model.get_input_embeddings = MagicMock(
            return_value=torch.nn.Embedding(2, 4)
        )
        model_runner.model.num_deepstack_embeddings = 2
        forward_batch = SimpleNamespace(
            input_ids=torch.ones(8, dtype=torch.int64),
            positions=torch.arange(8),
            forward_mode=ForwardMode.EXTEND,
            capture_hidden_mode=CaptureHiddenMode.NULL,
            batch_size=2,
            logits_output_mode=LogitsOutputMode.FULL_VOCAB,
        )
        policy = Qwen3VLDecoderTpuCompilePolicy(
            model_runner=model_runner, owner=model_runner.model
        )
        policy._make_dummy_forward_batch = MagicMock(return_value=forward_batch)

        args, kwargs = policy._make_warmup_inputs(
            num_tokens=8,
            bs=2,
            mode=ForwardMode.EXTEND,
            variant="deepstack",
        )

        self.assertEqual(args, ())
        self.assertEqual(
            set(kwargs),
            {
                "input_ids",
                "positions",
                "forward_batch",
                "input_embeds",
                "input_deepstack_embeds",
            },
        )
        deepstack_key = policy._direct_compile_specialization_key(None, **kwargs)
        kwargs.pop("input_deepstack_embeds")
        self.assertNotEqual(
            deepstack_key, policy._direct_compile_specialization_key(None, **kwargs)
        )

    def test_text_only_extend_warms_only_the_text_ids_graphs(self):
        model_runner = _model_runner()
        model_runner.model.get_image_feature = MagicMock()
        model_runner.model.get_input_embeddings = MagicMock()
        model_runner.model.num_deepstack_embeddings = 0
        policy = Qwen3VLDecoderTpuCompilePolicy(
            model_runner=model_runner, owner=model_runner.model
        )
        self.assertEqual(policy._extend_serving_variants(), ("text_only", "text_ids"))
        with tpu_envs.SGLANG_TPU_VL_TEXT_ONLY_EXTEND.override(True):
            self.assertEqual(policy._extend_serving_variants(), ("text_ids",))

    def test_text_ids_warmup_uses_the_positional_serving_convention(self):
        """A multimodal model still serves text-only requests.

        Those call the decoder positionally, and Dynamo guards on len(args), so
        a graph warmed through the input_embeds keyword convention can never
        satisfy them. Warming only the embeds convention left every text graph
        to be compiled lazily at serving time, where the first batch width that
        had not been seen yet tripped fail_on_recompile and killed the server.
        """

        model_runner = _model_runner()
        model_runner.model.get_image_feature = MagicMock()
        model_runner.model.get_input_embeddings = MagicMock(
            return_value=torch.nn.Embedding(2, 4)
        )
        forward_batch = SimpleNamespace(
            input_ids=torch.ones(8, dtype=torch.int64),
            positions=torch.arange(8),
            forward_mode=ForwardMode.DECODE,
            capture_hidden_mode=CaptureHiddenMode.NULL,
            batch_size=8,
            logits_output_mode=LogitsOutputMode.FULL_VOCAB,
        )
        policy = Qwen3VLDecoderTpuCompilePolicy(
            model_runner=model_runner, owner=model_runner.model
        )
        policy._make_dummy_forward_batch = MagicMock(return_value=forward_batch)

        args, kwargs = policy._make_warmup_inputs(
            num_tokens=8,
            bs=8,
            mode=ForwardMode.DECODE,
            variant="text_ids",
        )

        self.assertEqual(kwargs, {})
        self.assertEqual(len(args), 3)
        self.assertIs(args[0], forward_batch.input_ids)
        self.assertIs(args[2], forward_batch)

        # Direct compilation must accept this exact positional call too, and
        # must not reuse its token-ID artifact for an embedding-input program.
        ids_key = policy._direct_compile_specialization_key(None, *args, **kwargs)
        embeds_key = policy._direct_compile_specialization_key(
            None, None, args[1], forward_batch, input_embeds=torch.zeros(8, 4)
        )
        self.assertNotEqual(ids_key, embeds_key)

    def test_slices_hidden_and_aux_tuple(self):
        policy = Qwen3VLDecoderTpuCompilePolicy()
        hidden = torch.zeros(5, 4)
        aux = [torch.ones(5, 4), torch.full((5, 4), 2.0)]

        result_hidden, result_aux = policy.finalize_forward_batch(
            (hidden, aux), self._forward_batch()
        )

        self.assertEqual(result_hidden.shape, (3, 4))
        self.assertEqual([value.shape for value in result_aux], [(3, 4), (3, 4)])

    def test_keeps_pipeline_proxy_tensors_padded_for_next_stage(self):
        policy = Qwen3VLDecoderTpuCompilePolicy()
        out = PPProxyTensors(
            {"hidden_states": torch.zeros(5, 4), "residual": torch.ones(5, 4)}
        )

        result = policy.finalize_forward_batch(out, self._forward_batch())

        self.assertEqual(result["hidden_states"].shape, (5, 4))
        self.assertEqual(result["residual"].shape, (5, 4))

    def test_spec_full_capture_extend_warms_text_ids(self):
        """A speculative multimodal target still serves text-only prefills.

        Those take the positional token-ID call with FULL capture. Warming only
        the input_embeds variant let the server's image warmup request freeze
        compilation first, so the first text prefill tripped fail_on_recompile.
        """

        class _SpecQwenPolicy(
            TpuChainSpecDecodeCompilePolicyMixin, Qwen3VLDecoderTpuCompilePolicy
        ):
            pass

        policy = object.__new__(_SpecQwenPolicy)
        policy.model_runner = SimpleNamespace(model=SimpleNamespace())
        policy.owner = policy.model_runner.model
        policy.t_bucketer = SimpleNamespace(buckets=(1024,))
        policy.b_bucketer = SimpleNamespace(buckets=(1,))
        policy._extend_compile_cap = lambda: 1
        policy._uses_input_embeds = lambda target: True
        policy.make_null_spec_info = MagicMock()
        policy._run_one = MagicMock(return_value=None)

        with patch(
            "sglang_tpu.compilation.spec_decode_compile_policy.get_parallel",
            return_value=SimpleNamespace(tp_rank=1),
        ):
            policy._precompile_extend_full()

        warmed = {
            (call.kwargs["variant"], call.kwargs["capture_hidden_mode"])
            for call in policy._run_one.call_args_list
        }
        self.assertIn(("text_ids", CaptureHiddenMode.FULL), warmed)
        self.assertIn(("text_only", CaptureHiddenMode.FULL), warmed)

    def test_spec_policy_delegates_raw_vl_output_unpadding(self):
        class _SpecQwenPolicy(
            TpuChainSpecDecodeCompilePolicyMixin, Qwen3VLDecoderTpuCompilePolicy
        ):
            pass

        policy = object.__new__(_SpecQwenPolicy)
        forward_batch = self._forward_batch()
        forward_batch.forward_mode = ForwardMode.TARGET_VERIFY
        forward_batch.spec_info = None
        out = torch.arange(20, dtype=torch.float32).reshape(5, 4)

        result = policy.finalize_forward_batch(out, forward_batch)

        self.assertEqual(result.shape, (3, 4))
        self.assertEqual(forward_batch.batch_size, 2)


class TestMakeDummyForwardBatch(_PolicyTestCase):
    """``_make_dummy_forward_batch`` shapes valid + ghost slots correctly."""

    def test_extend_shapes_and_ghost_tokens(self):
        mr = _model_runner()
        policy = _make_policy(mr)
        _, padding = _target_and_padding(policy)
        fb = padding._make_dummy_forward_batch(
            num_tokens=64, bs=4, mode=ForwardMode.EXTEND
        )
        # Token-axis tensors padded to num_tokens; bs=4 valid + 60 ghost.
        self.assertEqual(fb.input_ids.shape[0], 64)
        self.assertEqual(fb.positions.shape[0], 64)
        self.assertEqual(fb.out_cache_loc.shape[0], 64)
        self.assertEqual(fb.input_ids[:4].tolist(), [1, 1, 1, 1])
        self.assertEqual(fb.input_ids[4:].sum().item(), 0)
        self.assertEqual(fb.input_ids.dtype, torch.int64)
        self.assertEqual(fb.positions.dtype, torch.int64)
        self.assertEqual(fb.out_cache_loc.dtype, torch.int32)
        # Per-request tensors at bs.
        self.assertEqual(fb.seq_lens.shape[0], 4)
        self.assertEqual(fb.seq_lens.dtype, torch.int64)
        self.assertEqual(fb.extend_seq_lens.shape[0], 4)
        self.assertEqual(fb.extend_seq_lens.tolist(), [1, 1, 1, 1])
        self.assertEqual(fb.extend_logprob_start_lens_cpu, [0, 0, 0, 0])
        # KV writes go to dummy slot 0 across the whole token range.
        self.assertEqual(fb.out_cache_loc.sum().item(), 0)

    def test_hybrid_swa_uses_full_attention_allocator_dtype(self):
        mr = _model_runner()
        allocator = object.__new__(SWATokenToKVPoolAllocator)
        allocator.full_attn_allocator = SimpleNamespace(
            free_pages=torch.arange(4, dtype=torch.int32)
        )
        mr.token_to_kv_pool_allocator = allocator
        policy = _make_policy(mr)

        fb = policy._make_dummy_forward_batch(
            num_tokens=8, bs=8, mode=ForwardMode.DECODE
        )

        self.assertEqual(fb.out_cache_loc.dtype, torch.int32)

    def test_decode_has_no_extend_fields(self):
        mr = _model_runner()
        policy = _make_policy(mr)
        _, padding = _target_and_padding(policy)
        fb = padding._make_dummy_forward_batch(
            num_tokens=8, bs=8, mode=ForwardMode.DECODE
        )
        # Decode: one query token per running seq.
        self.assertEqual(fb.input_ids.shape[0], 8)
        self.assertEqual(fb.seq_lens.shape[0], 8)
        # Extend fields are None in decode (the path skips them).
        self.assertIsNone(fb.extend_seq_lens)
        self.assertIsNone(fb.extend_prefix_lens)
        self.assertIsNone(fb.extend_num_tokens)
        self.assertIsNone(fb.extend_logprob_start_lens_cpu)

    def test_warmup_carries_num_token_non_padded_when_serving_does(self):
        """Real EP batches carry ``num_token_non_padded`` (init_new plus
        ModelRunner.forward) and the compiled MoE path guards on its presence,
        so a warmup batch without it recompiles on the first real decode and
        dies under fail_on_recompile (two-host tp16/ep16 R1-0528 and V3.1).
        """
        policy = _make_policy()
        policy_module = "sglang_tpu.compilation.decoder_compile_policy"

        with (
            patch(f"{policy_module}.enable_num_token_non_padded", return_value=True),
            patch(
                "sglang.srt.layers.attention.dsa.utils.is_dsa_enable_prefill_cp",
                return_value=False,
            ),
            patch("sglang.srt.layers.cp.utils.is_mla_cp_enabled", return_value=False),
        ):
            fb = policy._make_dummy_forward_batch(
                num_tokens=8, bs=8, mode=ForwardMode.DECODE
            )
        self.assertEqual(fb.global_num_token_non_padded_cpu, 8)
        self.assertEqual(fb.global_num_token_non_padded.item(), 8)
        # Replicated (not attn-TP sharded) warmup keeps the full count.
        self.assertEqual(fb.num_token_non_padded.item(), 8)

        with patch(f"{policy_module}.enable_num_token_non_padded", return_value=False):
            fb = policy._make_dummy_forward_batch(
                num_tokens=8, bs=8, mode=ForwardMode.DECODE
            )
        self.assertIsNone(fb.global_num_token_non_padded)
        self.assertIsNone(fb.num_token_non_padded)

    def test_plain_warmup_uses_serving_sampling_info(self):
        policy = _make_policy()

        fb = policy._make_dummy_forward_batch(
            num_tokens=4,
            bs=4,
            mode=ForwardMode.DECODE,
        )

        self.assertIsInstance(fb.sampling_info, SamplingBatchInfo)
        self.assertEqual(fb.sampling_info.uniform_top_k, 50)
        self.assertEqual(fb.sampling_info.top_ks.tolist(), [50] * 4)
        self.assertIsNone(fb.sampling_info.penalizer_orchestrator)


def _idle_forward_batch(global_num_tokens, *, is_extend_in_batch=False):
    """An idle DP rank's ForwardBatch as init_new builds it, before MLP sync."""
    empty = functools.partial(torch.empty, 0, dtype=torch.int64)
    return SimpleNamespace(
        forward_mode=ForwardMode.IDLE,
        _original_forward_mode=None,
        spec_info=None,
        is_extend_in_batch=is_extend_in_batch,
        global_num_tokens_cpu=global_num_tokens,
        original_global_num_tokens_cpu=global_num_tokens,
        batch_size=0,
        # ScheduleBatch.prepare_for_idle uses int64 regardless of the
        # allocator dtype used by active peers and warmup.
        input_ids=empty(),
        positions=empty(),
        out_cache_loc=empty(),
        seq_lens=empty(),
        seq_lens_cpu=empty(),
        seq_lens_sum=0,
        orig_seq_lens=torch.empty(0, dtype=torch.int32),
        req_pool_indices=empty(),
        req_pool_indices_cpu=empty(),
        # The scheduler's idle batch carries no radix tracking plan.
        mamba_track_indices=None,
        mamba_track_mask=None,
        mamba_track_seqlens=None,
    )


class TestDpIdleDecodeMaterializationScope(_SpecPolicyTestCase):
    def _as_rank(self, attn_dp_rank):
        """Run as attention-DP rank ``attn_dp_rank`` of the published groups."""
        return get_parallel().override(
            tp_rank=attn_dp_rank, attn_tp_rank=0, attn_dp_rank=attn_dp_rank
        )

    def _run_idle_rank(
        self,
        batch,
        *,
        attn_dp_rank,
        allocator_dtype=torch.int32,
        make_policy=_make_policy,
    ):
        dp_size = len(batch.global_num_tokens_cpu)
        self.publish_config(tp_size=dp_size, attn_dp_size=dp_size)
        policy = make_policy()
        policy.model_runner.token_to_kv_pool_allocator.free_pages = torch.arange(
            4, dtype=allocator_dtype
        )
        seen = []
        policy.model_runner.forward = lambda batch: seen.append(
            (batch.forward_mode, batch.out_cache_loc.dtype)
        )
        policy._install_dp_idle_as_decode()
        with _dp_attention(True), self._as_rank(attn_dp_rank):
            policy.model_runner.forward(batch)
        return policy, seen

    def test_plain_idle_decode_matches_warmup_cache_location_dtype(self):
        for dtype in (torch.int32, torch.int64):
            with self.subTest(allocator_dtype=dtype):
                batch = _idle_forward_batch([0, 1])
                policy, seen = self._run_idle_rank(
                    batch, attn_dp_rank=0, allocator_dtype=dtype
                )
                warmup = policy._make_dummy_forward_batch(
                    num_tokens=4, bs=4, mode=ForwardMode.DECODE
                )

                self.assertEqual(
                    seen, [(ForwardMode.DECODE, warmup.out_cache_loc.dtype)]
                )

    def test_idle_decode_rank_keeps_the_busiest_ranks_rows(self):
        """An idle DP rank's decode outputs must not be unpadded to zero rows
        while its peers keep theirs: TPU collectives in the eager tail pair up
        by issue order across ranks, so the busy ranks hang."""
        scheduler_counts = [3, 1, 0]
        batch = _idle_forward_batch(scheduler_counts)
        self._run_idle_rank(batch, attn_dp_rank=2)

        self.assertEqual(batch.seq_lens.tolist(), [1, 1, 1])
        self.assertEqual(batch.out_cache_loc.tolist(), [0, 0, 0])
        self.assertEqual(batch.req_pool_indices.tolist(), [0, 0, 0])
        self.assertEqual(batch.original_global_num_tokens_cpu, [3, 1, 3])
        self.assertEqual(scheduler_counts, [3, 1, 0])

        # MLP sync pads every rank to the shared max before the shim runs.
        batch.global_num_tokens_cpu = [3, 3, 3]
        batch.dp_padding_mode = DpPaddingMode.MAX_LEN
        with self._as_rank(2):
            _, _, real_q_out, real_b_out = _dp_attn_compute_padding(
                batch,
                Bucketer(name="Token", buckets=[64]),
                Bucketer(name="Bs", buckets=[1, 4]),
                real_q=3,
                real_b=3,
            )
        self.assertEqual((real_q_out, real_b_out), (3, 3))

    def test_idle_rank_beside_an_extending_peer_is_left_to_the_extend_path(self):
        # The counts are tokens here: rows built from them would not match any
        # compiled decode shape, and MLP sync materializes the rank as an extend.
        batch = _idle_forward_batch([1024, 0], is_extend_in_batch=True)
        self._run_idle_rank(batch, attn_dp_rank=1, make_policy=_make_policy)

        self.assertEqual(batch.seq_lens.shape, (0,))
        self.assertEqual(batch.original_global_num_tokens_cpu, [1024, 0])


_MAMBA_TRACK_FIELDS = ("mamba_track_indices", "mamba_track_mask", "mamba_track_seqlens")
_IDLE_MODES = [("decode", ForwardMode.DECODE), ("extend", ForwardMode.EXTEND)]


class TestDpIdleMambaTracking(_PolicyTestCase):
    """An idle attention-DP rank runs the compiled graphs its peers run, and
    those were traced with the warmup's mamba tracking plan when the pool is
    hybrid with extra_buffer; a None field there fails the direct_compile
    type guard at the first request."""

    def _policy(self, *, extra_buffer=True, hybrid=True, draft=False):
        self.publish_config(
            tp_size=2,
            attn_dp_size=2,
            disable_radix_cache=False,
            mamba_radix_cache_strategy="extra_buffer" if extra_buffer else "auto",
        )
        model_runner = _model_runner()
        model_runner.is_draft_worker = draft
        if hybrid:
            model_runner.req_to_token_pool = _HybridReqPool(_cpu_mamba_pool(1))
        return _make_policy(model_runner)

    def _materialize_idle(self, policy, mode, batch=None):
        """Build the idle rank 1 batch the way serving does, beside a busy rank 0."""
        if mode.is_decode():
            batch = batch or _idle_forward_batch([3, 0])
            policy.model_runner.forward = lambda forward_batch: None
            policy._install_dp_idle_as_decode()
            rank = get_parallel().override(tp_rank=1, attn_tp_rank=0, attn_dp_rank=1)
            with _dp_attention(True), rank:
                policy.model_runner.forward(batch)
        else:
            batch = batch or _idle_forward_batch([16, 0], is_extend_in_batch=True)
            # prepare_mlp_sync_batch relabels the rank before materializing it.
            batch.forward_mode = ForwardMode.EXTEND
            self.assertTrue(policy.materialize_dp_idle_extend(batch, 16))
        self.assertGreater(batch.seq_lens.shape[0], 0)
        return batch

    def _tracking(self, batch):
        fields = {name: getattr(batch, name) for name in _MAMBA_TRACK_FIELDS}
        return {
            name: None if value is None else (value.dtype, value.device.type)
            for name, value in fields.items()
        }

    @parameterized.expand(_IDLE_MODES)
    def test_idle_rank_gets_the_warmup_tracking_plan(self, _, mode):
        policy = self._policy()
        batch = self._materialize_idle(policy, mode)
        warmup = policy._make_dummy_forward_batch(num_tokens=64, bs=4, mode=mode)

        self.assertIsNotNone(warmup.mamba_track_indices)
        self.assertEqual(self._tracking(batch), self._tracking(warmup))
        rows = batch.seq_lens.shape[0]
        self.assertEqual(batch.mamba_track_indices.shape, (rows,))
        # An all-False mask takes no snapshot for the dummy rows.
        self.assertEqual(batch.mamba_track_mask.tolist(), [False] * rows)

    @parameterized.expand(
        [
            (f"{config_name}_{mode_name}", config, mode)
            for config_name, config in (
                ("no_extra_buffer", dict(extra_buffer=False)),
                ("non_hybrid_pool", dict(hybrid=False)),
                ("draft_worker", dict(draft=True)),
            )
            for mode_name, mode in _IDLE_MODES
        ]
    )
    def test_no_tracking_plan_where_warmup_traced_none(self, _, config, mode):
        policy = self._policy(**config)
        batch = self._materialize_idle(policy, mode)

        self.assertEqual(self._tracking(batch), dict.fromkeys(_MAMBA_TRACK_FIELDS))

    @parameterized.expand(_IDLE_MODES)
    def test_existing_tracking_plan_is_kept(self, _, mode):
        policy = self._policy()
        batch = _idle_forward_batch([3, 0], is_extend_in_batch=mode.is_extend())
        rows = 1 if mode.is_extend() else 3
        indices = torch.zeros(rows, dtype=torch.int64)
        mask = torch.ones(rows, dtype=torch.bool)
        batch.mamba_track_indices, batch.mamba_track_mask = indices, mask
        self._materialize_idle(policy, mode, batch)

        self.assertIs(batch.mamba_track_indices, indices)
        self.assertIs(batch.mamba_track_mask, mask)
        self.assertIsNone(batch.mamba_track_seqlens)


_CP_STRATEGY_PATH = "sglang_tpu.compilation.decoder_compile_policy.get_cp_strategy"
_CP_STRATEGY = SimpleNamespace(cp_size=2, cp_rank=0)


class TestContextParallelWarmupFamily(_PolicyTestCase):
    """The context-parallel extend family must survive both the order the
    policy is constructed in and any ``_precompile_extend`` override."""

    def test_cp_strategy_is_resolved_after_construction(self):
        """The strategy may initialize after the policy is built; a value
        captured at construction would turn off the CP warmup family, batch
        bucketing and embedding wrapper for the process's life, silently."""
        with patch(_CP_STRATEGY_PATH, return_value=None):
            policy = _make_policy()
        with patch(_CP_STRATEGY_PATH, return_value=_CP_STRATEGY):
            self.assertIs(policy._cp_strategy, _CP_STRATEGY)

    def test_extend_warmup_compiles_the_cp_family(self):
        policy = _make_policy(token_buckets=(8, 64), bs_buckets=(1, 4))
        policy._run_one = MagicMock()
        with patch(_CP_STRATEGY_PATH, return_value=_CP_STRATEGY):
            _run_cases(policy, ForwardMode.EXTEND)
        variants = [c.kwargs["variant"] for c in policy._run_one.call_args_list]
        self.assertIn("cp", variants)

    def test_precompile_rejects_an_override_that_drops_the_cp_family(self):
        """Dropping the family is otherwise silent until the first served batch
        recompiles, which fail_on_recompile makes fatal mid-run."""
        policy = _make_policy()
        policy._precompile_extend = MagicMock(return_value=[])
        policy._precompile_decode = MagicMock(return_value=[])
        with (
            patch(_CP_STRATEGY_PATH, return_value=_CP_STRATEGY),
            self.assertRaisesRegex(RuntimeError, "context-parallel extend"),
        ):
            policy.precompile()


_PCP_RING_PATH = (
    "sglang_tpu.compilation.decoder_compile_policy.current_platform.pcp_ring_enabled"
)


class TestContextParallelRingWarmup(_PolicyTestCase):
    """SGLANG_TPU_PCP_MODE=ring: the context-parallel family uses the buckets
    the page-aligned layout can fill and warms the ring with a cached prefix."""

    PAGE = 16

    def _ring_policy(self, token_buckets, bs_buckets=(1, 4)):
        model_runner = _model_runner()
        model_runner.page_size = self.PAGE
        policy = _make_policy(
            model_runner, token_buckets=token_buckets, bs_buckets=bs_buckets
        )
        strategy = SimpleNamespace(cp_size=2, cp_rank=0, ring_capacity=None)
        strategy.set_ring_capacity = lambda rows: setattr(
            strategy, "ring_capacity", rows
        )
        return policy, strategy

    def test_cp_buckets_round_up_to_whole_block_pairs(self):
        """A request reserves two page-aligned blocks on every rank, so local
        buckets round up to multiples of 2 x page size (32), never past the
        largest token bucket."""
        policy, strategy = self._ring_policy(token_buckets=(8, 40, 80, 100))
        cap = policy._extend_compile_cap()
        with (
            patch(_CP_STRATEGY_PATH, return_value=strategy),
            patch(_PCP_RING_PATH, return_value=True),
        ):
            policy._configure_cp_ring()
            self.assertEqual(policy.cp_t_bucketer.buckets, [32, 64, 96])
            self.assertEqual(
                policy._extend_cp_compile_cases(), [(32, cap), (64, cap), (96, cap)]
            )
        self.assertEqual(strategy.ring_capacity, 96)

    def test_gather_mode_keeps_every_bucket_and_configures_nothing(self):
        policy, strategy = self._ring_policy(token_buckets=(8, 32, 48, 64))
        cap = policy._extend_compile_cap()
        with (
            patch(_CP_STRATEGY_PATH, return_value=strategy),
            patch(_PCP_RING_PATH, return_value=False),
        ):
            self.assertIsNone(policy.cp_t_bucketer)
            self.assertEqual(
                policy._extend_cp_compile_cases(),
                [(tokens, cap) for tokens in (8, 32, 48, 64) if tokens >= cap],
            )
        self.assertIsNone(strategy.ring_capacity)

    def test_no_usable_bucket_fails_at_startup(self):
        """Every token bucket is below one block pair (32 tokens)."""
        policy, strategy = self._ring_policy(token_buckets=(8, 24))
        with (
            patch(_CP_STRATEGY_PATH, return_value=strategy),
            patch(_PCP_RING_PATH, return_value=True),
            self.assertRaisesRegex(ValueError, "row unit"),
        ):
            policy._configure_cp_ring()

    def test_warmup_batch_fills_the_bucket_behind_a_cached_logical_page(self):
        """One program serves first chunks and cached prefixes; the warmup has
        a cached prefix so the ring rotates before the first request does."""
        policy, strategy = self._ring_policy(token_buckets=(8, 64))
        captured = {}

        def from_layout(layout, **kwargs):
            captured["layout"], captured["kwargs"] = layout, kwargs
            return SimpleNamespace()

        policy._forward_batch_from_layout = from_layout
        with (
            patch(_CP_STRATEGY_PATH, return_value=strategy),
            patch(_PCP_RING_PATH, return_value=True),
            patch(
                "sglang_tpu.compilation.decoder_compile_policy.is_cp_active",
                return_value=True,
            ),
            patch("sglang_tpu.compilation.decoder_compile_policy.prepare_cp_forward"),
        ):
            policy._configure_cp_ring()
            policy._make_cp_dummy_forward_batch(
                local_tokens=64, bs=4, capture_hidden_mode=CaptureHiddenMode.NULL
            )
        layout = captured["layout"]
        # 64 local rows = two requests' worth of 2 x page blocks at cp 2.
        lens = layout.extend_seq_lens_cpu
        self.assertEqual(
            sum(2 * -(-length // (4 * self.PAGE)) * self.PAGE for length in lens), 64
        )
        prefix = self.PAGE * 2
        self.assertEqual(layout.extend_prefix_lens_cpu, [prefix] * len(lens))
        self.assertEqual(layout.seq_lens_cpu.tolist(), [prefix + n for n in lens])
        self.assertEqual(layout.positions[0].item(), prefix)
        self.assertEqual(strategy.ring_capacity, 64)

    def test_gather_warmup_batch_is_prefix_free(self):
        policy, strategy = self._ring_policy(token_buckets=(8, 64))
        captured = {}
        policy._forward_batch_from_layout = lambda layout, **kwargs: captured.update(
            layout=layout
        )
        with (
            patch(_CP_STRATEGY_PATH, return_value=strategy),
            patch(_PCP_RING_PATH, return_value=False),
            patch(
                "sglang_tpu.compilation.decoder_compile_policy.is_cp_active",
                return_value=True,
            ),
            patch("sglang_tpu.compilation.decoder_compile_policy.prepare_cp_forward"),
        ):
            policy._make_cp_dummy_forward_batch(
                local_tokens=64, bs=4, capture_hidden_mode=CaptureHiddenMode.NULL
            )
        layout = captured["layout"]
        self.assertEqual(layout.extend_prefix_lens_cpu, [0] * 4)
        self.assertEqual(layout.seq_lens_cpu.tolist(), list(layout.extend_seq_lens_cpu))
        self.assertEqual(layout.positions[0].item(), 0)
        self.assertEqual(layout.seq_lens_sum, sum(layout.extend_seq_lens_cpu))


class TestPrecompileLoops(_PolicyTestCase):
    """``precompile`` fires one forward per TPU precompile variant:
    EXTEND covers token buckets at the fixed batch cap, and DECODE varies bs
    (tokens == bs)."""

    def test_compile_timings_include_waits_without_counting_other_queued_work(self):
        for async_warmup in (False, True):
            with self.subTest(async_warmup=async_warmup):
                policy = _make_policy()
                policy.model_runner.draft_model_idx = None
                policy.compile_timing_recorder = CompileTimingRecorder()
                clock = [100.0]

                def run_one(**kwargs):
                    clock[0] += 2.0

                    def execute():
                        clock[0] += 3.0

                    if async_warmup:
                        return PendingCall(execute)
                    execute()
                    return None

                with (
                    patch.object(policy, "_run_one", side_effect=run_one),
                    patch(
                        "sglang_tpu.compilation."
                        "decoder_compile_policy.time.perf_counter",
                        side_effect=lambda: clock[0],
                    ),
                    get_parallel().override(
                        tp_size=2,
                        tp_rank=1,
                        attn_tp_size=2,
                        attn_tp_rank=1,
                        moe_tp_size=2,
                        moe_tp_rank=1,
                    ),
                ):
                    pending = policy._precompile_decode()
                    if async_warmup:
                        self.assertEqual(policy.compile_timing_recorder.snapshot(), [])
                        self.assertEqual(len(pending), 2)
                    clock[0] += 1000.0
                    for call in pending:
                        call.wait()

                steps = policy.compile_timing_recorder.snapshot()
                self.assertEqual([step["batch_size"] for step in steps], [1, 4])
                self.assertEqual(
                    [step["duration_seconds"] for step in steps], [5.0, 5.0]
                )

    def test_extend_iterates_token_buckets_at_fixed_batch_cap(self):
        mr = _model_runner()
        policy = _make_policy(mr, token_buckets=(8, 64, 256), bs_buckets=(1, 4))
        _run_cases(policy, ForwardMode.EXTEND)
        self.assertEqual(mr.model.forward.call_count, 3)
        self.assertEqual(
            mr.attn_backend.calls,
            [(8, 4), (64, 4), (256, 4)],
        )

    def test_extend_warms_null_capture_by_default(self):
        # The other half of the prompt-logprob opt-in. Serving them needs the
        # extend graph warmed with FULL capture, which makes every prefill
        # return all its rows (~8% slower) whether or not anyone asked. With
        # the flag off the warmed variant must stay exactly what it has always
        # been -- this goes red if the choice is ever hardcoded to FULL.
        policy = _make_policy(_model_runner(), token_buckets=(8,), bs_buckets=(1, 4))
        policy._run_one = MagicMock()

        with get_parallel().override(
            tp_size=2,
            tp_rank=1,
            attn_tp_size=2,
            attn_tp_rank=1,
            moe_tp_size=2,
            moe_tp_rank=1,
        ):
            policy._precompile_extend()

        modes = {
            call.kwargs["capture_hidden_mode"]
            for call in policy._run_one.call_args_list
        }
        self.assertEqual(modes, {CaptureHiddenMode.NULL})

    def test_extend_warms_full_capture_when_prompt_logprobs_enabled(self):
        policy = _make_policy(_model_runner(), token_buckets=(8,), bs_buckets=(1, 4))
        policy._run_one = MagicMock()

        with tpu_envs.SGLANG_TPU_ENABLE_PROMPT_LOGPROB.override(True):
            with get_parallel().override(
                tp_size=2,
                tp_rank=1,
                attn_tp_size=2,
                attn_tp_rank=1,
                moe_tp_size=2,
                moe_tp_rank=1,
            ):
                policy._precompile_extend()

        modes = {
            call.kwargs["capture_hidden_mode"]
            for call in policy._run_one.call_args_list
        }
        # One variant, not two: FULL replaces NULL rather than joining it.
        self.assertEqual(modes, {CaptureHiddenMode.FULL})

    def test_warmup_modes_follow_batch_size_cutoff(self):
        policy = _make_distributed_top_k_policy()

        with patch(
            "sglang_tpu.sampler.distributed_top_k_min_batch_size",
            return_value=64,
        ):
            self.assertEqual(
                policy._warmup_logits_output_modes(1),
                (LogitsOutputMode.FULL_VOCAB,),
            )
            self.assertEqual(
                policy._warmup_logits_output_modes(64),
                (
                    LogitsOutputMode.DISTRIBUTED_TOP_K,
                    LogitsOutputMode.FULL_VOCAB,
                ),
            )

    def test_mixed_chunk_adds_fixed_decode_max_column(self):
        mr = _model_runner()
        # _extend_compile_cases reads enable_mixed_chunk off the schedule bag.
        self.publish_config(enable_mixed_chunk=True)
        policy = _make_policy(
            mr,
            token_buckets=(16, 64, 128),
            bs_buckets=(16, 32, 64),
        )
        policy.extend_bs = 16

        _run_cases(policy, ForwardMode.EXTEND)

        self.assertEqual(
            mr.attn_backend.calls,
            [(16, 16), (64, 16), (128, 16), (64, 64), (128, 64)],
        )
        self.assertEqual(
            [call.args[2].forward_mode for call in mr.model.forward.call_args_list],
            [
                ForwardMode.EXTEND,
                ForwardMode.EXTEND,
                ForwardMode.EXTEND,
                ForwardMode.MIXED,
                ForwardMode.MIXED,
            ],
        )

    def test_qwen3_vl_extend_uses_configured_prefill_cap(self):
        mr = _model_runner()
        self.publish_config(enable_mixed_chunk=False)
        mr.model.get_image_feature = MagicMock()
        mr.model.get_input_embeddings = MagicMock(return_value=torch.nn.Embedding(2, 4))
        policy = Qwen3VLDecoderTpuCompilePolicy(
            model_runner=mr,
            t_bucketer=Bucketer(name="Token", buckets=[64, 256]),
            b_bucketer=Bucketer(name="Bs", buckets=[16, 32, 64]),
            owner=mr.model,
        )
        policy.extend_bs = 16
        policy._run_one = MagicMock()

        with get_parallel().override(
            tp_size=2,
            tp_rank=1,
            attn_tp_size=2,
            attn_tp_rank=1,
            moe_tp_size=2,
            moe_tp_rank=1,
        ):
            policy._precompile_extend()

        # 2 token buckets x 2 conventions: the input_embeds one a VL request
        # takes, and the positional one a text-only request takes.
        self.assertEqual(policy._run_one.call_count, 4)
        self.assertEqual(
            {call.kwargs["bs"] for call in policy._run_one.call_args_list},
            {16},
        )
        self.assertEqual(
            {call.kwargs["variant"] for call in policy._run_one.call_args_list},
            {"text_only", "text_ids"},
        )

    def test_qwen3_vl_decode_warms_both_call_conventions(self):
        """Text-only requests reach the decoder positionally, so every batch
        bucket needs a graph in that convention. Warming only the input_embeds
        one left them to compile lazily at serving time, where the first
        unseen batch width tripped fail_on_recompile and killed the server."""

        warmed = self._warmed_decode_variants(decode_embeds_in_language_model=False)
        self.assertEqual(
            warmed,
            {
                (64, "text_only"),
                (128, "text_only"),
                (64, "text_ids"),
                (128, "text_ids"),
            },
        )

    def test_qwen3_vl_decode_embedding_in_graph_warms_one_convention(self):
        """With the embedding in the language model, "text_only" already is the
        serving call (input_ids + mrope positions). "text_ids" would warm 1-D
        positions an mrope decode never passes: one unused graph per bucket."""
        warmed = self._warmed_decode_variants(decode_embeds_in_language_model=True)
        self.assertEqual(warmed, {(64, "text_only"), (128, "text_only")})

    def _warmed_decode_variants(self, *, decode_embeds_in_language_model):
        mr = _model_runner()
        mr.model.get_image_feature = MagicMock()
        mr.model.get_input_embeddings = MagicMock()
        mr.model.decode_embeds_in_language_model = decode_embeds_in_language_model
        policy = Qwen3VLDecoderTpuCompilePolicy(
            model_runner=mr,
            b_bucketer=Bucketer(name="Bs", buckets=[64, 128]),
            owner=mr.model,
        )
        policy._run_one = MagicMock()

        with get_parallel().override(
            tp_size=2,
            tp_rank=1,
            attn_tp_size=2,
            attn_tp_rank=1,
            moe_tp_size=2,
            moe_tp_rank=1,
        ):
            policy._precompile_decode()

        return {
            (call.kwargs["bs"], call.kwargs["variant"])
            for call in policy._run_one.call_args_list
        }

    def test_qwen3_vl_warmup_crosses_logits_modes(self):
        mr = _model_runner()
        mr.model.get_image_feature = MagicMock()
        mr.model.get_input_embeddings = MagicMock(return_value=torch.nn.Embedding(2, 4))
        mr.model.decode_embeds_in_language_model = False
        _enable_distributed_top_k(mr)
        policy = Qwen3VLDecoderTpuCompilePolicy(
            model_runner=mr,
            t_bucketer=Bucketer(name="Token", buckets=[64]),
            b_bucketer=Bucketer(name="Bs", buckets=[64]),
            owner=mr.model,
        )
        policy._run_one = MagicMock()

        with get_parallel().override(
            tp_size=2,
            tp_rank=1,
            attn_tp_size=2,
            attn_tp_rank=1,
            moe_tp_size=2,
            moe_tp_rank=1,
        ):
            policy._precompile_extend()
            policy._precompile_decode()

        # Both calling conventions (input_embeds and positional text ids)
        # warm every logits mode, for EXTEND and DECODE alike.
        self.assertEqual(
            [
                call.kwargs["logits_output_mode"]
                for call in policy._run_one.call_args_list
            ],
            [
                LogitsOutputMode.DISTRIBUTED_TOP_K,
                LogitsOutputMode.FULL_VOCAB,
            ]
            * 4,
        )

    def test_qwen3_vl_warms_mm_embed_placement_for_every_token_bucket(self):
        """A skipped bucket JITs its select on the first real prefill.

        The multimodal merge runs eagerly outside the compiled graph, so it is
        not covered by the graph warmup above; only this loop reaches it. A
        bucket missing here reappears as a mid-serving compile stall.
        """
        mr = _model_runner()
        mr.server_args = SimpleNamespace(enable_mixed_chunk=False)
        mr.model.get_image_feature = MagicMock()
        mr.model.get_input_embeddings = MagicMock(return_value=torch.nn.Embedding(2, 4))
        policy = Qwen3VLDecoderTpuCompilePolicy(
            model_runner=mr,
            t_bucketer=Bucketer(name="Token", buckets=[64, 256]),
            b_bucketer=Bucketer(name="Bs", buckets=[16]),
            owner=mr.model,
        )
        policy.extend_bs = 16
        policy._run_one = MagicMock()

        with (
            patch("sglang_tpu.mm_embed_tpu.apply_host_mm_embeds") as warmed,
            get_parallel().override(
                tp_size=2,
                tp_rank=1,
                attn_tp_size=2,
                attn_tp_rank=1,
                moe_tp_size=2,
                moe_tp_rank=1,
            ),
        ):
            policy._precompile_extend()

        self.assertEqual(
            [call.kwargs["input_embeds"].shape for call in warmed.call_args_list],
            [torch.Size((64, 4)), torch.Size((256, 4))],
        )

    def test_extend_skips_token_bucket_below_bs(self):
        # A 4-token bucket can't hold the fixed 8-req extend cap.
        mr = _model_runner()
        policy = _make_policy(mr, token_buckets=(4, 64), bs_buckets=(1, 8))
        _run_cases(policy, ForwardMode.EXTEND)
        self.assertEqual(mr.model.forward.call_count, 1)
        self.assertEqual(mr.attn_backend.calls, [(64, 8)])

    def test_extend_batch_cap_clamped_to_token_bucket(self):
        # The extend batch cap is clamped to the largest token bucket
        # (_extend_batch_cap = min(token_max, bs_max)), so a lone small token
        # bucket still yields a valid (t, t) shape instead of an empty set.
        mr = _model_runner()
        policy = _make_policy(mr, token_buckets=(4,), bs_buckets=(8,))
        _run_cases(policy, ForwardMode.EXTEND)
        self.assertEqual(mr.model.forward.call_count, 1)
        self.assertEqual(mr.attn_backend.calls, [(4, 4)])

    def test_decode_loop_iterates_bs(self):
        mr = _model_runner()
        policy = _make_policy(mr, token_buckets=(64,), bs_buckets=(1, 4, 8))
        _run_cases(policy, ForwardMode.DECODE)
        self.assertEqual(mr.model.forward.call_count, 3)
        # Decode: tokens == bs for each call.
        self.assertEqual(mr.attn_backend.calls, [(1, 1), (4, 4), (8, 8)])

    def test_precompile_combines_extend_and_decode(self):
        mr = _model_runner()
        policy = _make_policy(mr, token_buckets=(8, 64), bs_buckets=(1, 4))
        with get_parallel().override(
            tp_size=2,
            tp_rank=1,
            attn_tp_size=2,
            attn_tp_rank=1,
            moe_tp_size=2,
            moe_tp_rank=1,
        ):
            policy.precompile()
        # EXTEND: (8,4), (64,4) = 2. DECODE: (1,1), (4,4) = 2.
        self.assertEqual(mr.model.forward.call_count, 4)


class TestRunOneCallsCompiledForward(_SpecPolicyTestCase):
    """``_run_one`` wires the synthesized batch through the same chain
    serving uses: ``prepare_forward_batch`` → ``init_forward_metadata``
    → compiled ``forward``."""

    def test_pipeline_profile_executes_outer_model_synchronously(self):
        mr = _model_runner()
        policy = _make_policy(mr)
        policy.tracer = "direct"
        policy.owner = SimpleNamespace(forward=MagicMock())
        with (
            patch.object(envs.SGLANG_DIRECT_COMPILE_ASYNC, "get", return_value=True),
            patch.object(policy, "_supports_async_warmup", return_value=True),
            patch(
                "sglang_tpu.pp_profile.set_profile_inputs",
                side_effect=lambda policy, batch, args, kwargs, tokens, prefix: (
                    args,
                    kwargs,
                ),
            ),
            patch(
                "sglang_tpu.compilation.decoder_compile_policy.time.perf_counter",
                side_effect=[10.0, 10.25],
            ),
        ):
            elapsed_ms = policy._run_one(
                num_tokens=64, bs=4, mode=ForwardMode.EXTEND, profile_prefix=0
            )
        self.assertEqual(elapsed_ms, 250.0)
        mr.model.forward.assert_called_once()
        policy.owner.forward.assert_not_called()
        policy.owner.forward.warmup_async.assert_not_called()

    def test_run_one_calls_prepare_then_metadata_then_forward(self):
        mr = _model_runner()

        def mark_sequence_sharded(forward_batch):
            forward_batch.attn_tp_sequence_sharded = True
            return forward_batch

        mr.prepare_dummy_forward_batch = MagicMock(side_effect=mark_sequence_sharded)
        policy = _make_policy(mr)
        policy._run_one(num_tokens=64, bs=4, mode=ForwardMode.EXTEND)
        # prepare_forward_batch runs first so model-specific prep hooks
        # (Moss-VL etc.) see precompile too.
        mr.model.prepare_forward_batch.assert_called_once()
        self.assertEqual(mr.attn_backend.calls, [(64, 4)])
        mr.model.forward.assert_called_once()
        # Args: (input_ids, positions, forward_batch). Shapes match bucket.
        args, _ = mr.model.forward.call_args
        self.assertEqual(args[0].shape, (64,))
        self.assertEqual(args[1].shape, (64,))
        self.assertEqual(args[2].batch_size, 4)
        self.assertTrue(args[2].attn_tp_sequence_sharded)
        mr.prepare_dummy_forward_batch.assert_called_once_with(args[2])

    def test_run_one_publishes_the_moe_bound_like_serving(self):
        # ModelRunner._forward_raw publishes the batch's MoE padded-row bound
        # getter; TopK guards on it being set, so warmup must publish it too.
        from sglang.srt.model_executor.forward_context import get_forward_context

        mr = _model_runner()
        seen = {}

        def forward(input_ids, positions, forward_batch, *args, **kwargs):
            ctx = get_forward_context()
            seen["attn_backend"] = ctx.attn_backend
            seen["bound"] = ctx.moe_num_token_non_padded
            seen["batch"] = forward_batch

        mr.model.forward = MagicMock(side_effect=forward)
        policy = _make_policy(mr)
        policy._run_one(num_tokens=64, bs=4, mode=ForwardMode.EXTEND)
        self.assertIs(seen["attn_backend"], mr.attn_backend)
        self.assertIsNotNone(seen["bound"])
        self.assertIs(seen["bound"].__self__, seen["batch"])

    def test_run_one_uses_no_grad_not_inference_mode(self):
        mr = _model_runner()
        policy = _make_policy(mr)
        cm = MagicMock()
        with (
            patch(
                "sglang_tpu.compilation.decoder_compile_policy.torch.no_grad",
                return_value=cm,
            ) as no_grad,
            patch(
                "sglang_tpu.compilation.decoder_compile_policy.torch.inference_mode",
                side_effect=AssertionError("inference_mode should not be used"),
            ),
        ):
            policy._run_one(num_tokens=64, bs=4, mode=ForwardMode.EXTEND)
        no_grad.assert_called_once_with()
        cm.__enter__.assert_called_once()

    def test_draft_warmup_keeps_target_dp_gather_width(self):
        from sglang.srt.distributed import parallel_state
        from sglang.srt.runtime_context import get_flags

        self.publish_config(tp_size=8, attn_dp_size=4)
        policy = _make_policy()
        batch = SimpleNamespace()
        group = SimpleNamespace(world_size=2, rank_in_group=0)
        with (
            get_flags().dp.override(enabled=True),
            get_parallel().override(attn_dp_rank=0),
            patch.object(parallel_state, "_TP", group),
            parallel_state.patch_tensor_parallel_group(group, owns_attention=True),
        ):
            self.assertEqual(get_parallel().attn_dp_size, 1)
            policy.set_dp_attention_metadata(batch, 64, 4, ForwardMode.EXTEND)

        self.assertEqual(batch.global_num_tokens_cpu, [64] * 4)
        self.assertEqual(batch.global_num_tokens_gpu.tolist(), [64] * 4)
        self.assertEqual(batch.global_num_tokens_for_logprob_gpu.tolist(), [4] * 4)

    def test_dp_attention_metadata_uploads_without_blocking(self):
        # The host-padded spec worker sets this metadata on every DP-attention
        # forward: a pageable torch.tensor(..., device=) would wait for the
        # device queue on each step.
        from sglang.srt.runtime_context import get_flags

        self.publish_config(tp_size=8, attn_dp_size=4)
        policy = _make_policy()
        batch = SimpleNamespace()
        uploads = []
        real_to = torch.Tensor.to

        def record_to(tensor, *args, **kwargs):
            uploads.append(kwargs.get("non_blocking"))
            return real_to(tensor, *args, **kwargs)

        real_tensor = torch.tensor

        def no_device_tensor(*args, **kwargs):
            assert "device" not in kwargs, "blocking device upload"
            return real_tensor(*args, **kwargs)

        with (
            get_flags().dp.override(enabled=True),
            patch.object(torch.Tensor, "to", record_to),
            patch(
                "sglang_tpu.compilation.decoder_compile_policy.torch.tensor",
                side_effect=no_device_tensor,
            ),
        ):
            policy.set_dp_attention_metadata(batch, 64, 4, ForwardMode.TARGET_VERIFY)
        self.assertEqual(uploads, [True, True])
        self.assertEqual(batch.global_num_tokens_gpu.tolist(), [64] * 4)
        self.assertEqual(batch.global_num_tokens_for_logprob_gpu.tolist(), [4] * 4)

    def test_dp_attention_uploads_both_counts_without_blocking(self):
        self.publish_config(tp_size=4, attn_dp_size=2)
        policy = _make_policy(_model_runner(device="meta"))
        batch = SimpleNamespace()
        uploads = []
        real_to = torch.Tensor.to

        def record_to(tensor, device, *, non_blocking=False):
            self.assertEqual(tensor.device.type, "cpu")
            self.assertEqual(tensor.dtype, torch.int64)
            uploads.append((tensor.tolist(), non_blocking))
            return real_to(tensor, device, non_blocking=non_blocking)

        with patch.object(torch.Tensor, "to", record_to):
            policy.set_dp_attention_metadata(batch, 16, 4, ForwardMode.TARGET_VERIFY)

        self.assertEqual(uploads, [([16, 16], True), ([4, 4], True)])
        self.assertEqual(batch.global_num_tokens_gpu.device.type, "meta")
        self.assertEqual(batch.global_num_tokens_for_logprob_gpu.device.type, "meta")

    def test_materialize_out_syncs_global_top_k_and_flagged_kv_side_effects(self):
        global_top_k_logits = torch.zeros(1)
        global_top_k_token_ids = torch.zeros(1, dtype=torch.int32)
        kv0 = torch.ones(1)
        kv1 = torch.ones(1) * 2
        pool = SimpleNamespace(
            start_layer=2,
            layer_num=2,
            get_fused_kv_buffer=MagicMock(side_effect=[kv0, kv1]),
        )
        forward_batch = SimpleNamespace(
            attn_backend=SimpleNamespace(requires_kv_sync_after_compile=True),
            token_to_kv_pool=pool,
        )
        # torch_tpu isn't installed on the CPU runners this suite targets; stub
        # the module tree so _materialize_out's
        # `from torch_tpu._internal.sync.sync import synchronize` resolves and is
        # patchable (patch.dict also overrides a real torch_tpu on a TPU host).
        tt = ModuleType("torch_tpu")
        tt._internal = ModuleType("torch_tpu._internal")
        tt._internal.sync = ModuleType("torch_tpu._internal.sync")
        tt._internal.sync.sync = ModuleType("torch_tpu._internal.sync.sync")
        tt._internal.sync.sync.synchronize = MagicMock()
        stubs = {
            "torch_tpu": tt,
            "torch_tpu._internal": tt._internal,
            "torch_tpu._internal.sync": tt._internal.sync,
            "torch_tpu._internal.sync.sync": tt._internal.sync.sync,
        }
        with (
            patch.dict(sys.modules, stubs),
            patch("torch_tpu._internal.sync.sync.synchronize") as sync,
        ):
            _materialize_out(
                LogitsProcessorOutput(
                    next_token_logits=None,
                    next_token_global_top_k_logits=global_top_k_logits,
                    next_token_global_top_k_token_ids=global_top_k_token_ids,
                ),
                forward_batch.attn_backend,
                forward_batch.token_to_kv_pool,
            )
        sync.assert_called_once()
        tensors, kwargs = sync.call_args
        self.assertEqual(
            tensors[0], [global_top_k_logits, global_top_k_token_ids, kv0, kv1]
        )
        self.assertEqual(kwargs, {"wait": True})
        self.assertEqual(pool.get_fused_kv_buffer.call_args_list[0].args, (2,))
        self.assertEqual(pool.get_fused_kv_buffer.call_args_list[1].args, (3,))

        for result in (kv0, (kv0, {"aux": kv1})):
            with self.subTest(result_type=type(result).__name__):
                with (
                    patch.dict(sys.modules, stubs),
                    patch("torch_tpu._internal.sync.sync.synchronize") as sync,
                ):
                    _materialize_out(result, SimpleNamespace(), None)
                expected = [kv0] if isinstance(result, torch.Tensor) else [kv0, kv1]
                sync.assert_called_once_with(expected, wait=True)


_DECODER_POLICY = "sglang_tpu.compilation.decoder_compile_policy."


@contextlib.contextmanager
def _dp_attention(enabled: bool):
    """Override DP attention for policy tests."""
    with (
        patch(_DECODER_POLICY + "is_dp_attention_enabled", return_value=enabled),
        patch(
            "sglang.srt.layers.dp_attention.is_dp_attention_enabled",
            return_value=enabled,
        ),
    ):
        yield


class _DFlashPolicy(DFlashSpecDecodeCompilePolicyMixin, DecoderTpuCompilePolicy):
    pass


class TestDFlashCompilePolicy(_PolicyTestCase):
    """Unit tests for DFlash compile policy KV append compilation, padding, and warmup."""

    config_defaults = _DFLASH_CONFIG

    def _make_dflash_policy(
        self,
        token_buckets=(16, 64),
        bs_buckets=(1, 4),
        hidden_size=16,
        target_hidden_size=32,
        draft_token_num=4,
        is_draft_worker=True,
        pp_group=SimpleNamespace(is_first_rank=True, is_last_rank=True),
        tracer="dynamo",
    ):
        model = _FakeModel(
            fc=SimpleNamespace(in_features=target_hidden_size),
            forward=MagicMock(),
            prepare_forward_batch=MagicMock(),
            project_target_hidden=lambda h: h[:, :hidden_size],
        )
        model_runner = SimpleNamespace(
            device="cpu",
            dtype=torch.float32,
            model=model,
            attn_backend=_FakeAttnBackend(),
            req_to_token_pool=SimpleNamespace(
                size=16, req_to_token=torch.zeros(16, 4096, dtype=torch.int64)
            ),
            token_to_kv_pool=SimpleNamespace(),
            token_to_kv_pool_allocator=SimpleNamespace(
                free_pages=torch.arange(4, dtype=torch.int32)
            ),
            model_config=SimpleNamespace(hidden_size=hidden_size, model_is_mrope=False),
            is_draft_worker=is_draft_worker,
            pp_group=SimpleNamespace(is_first_rank=True, is_last_rank=True),
            spec_algorithm=SpeculativeAlgorithm.DFLASH,
            prepare_dummy_forward_batch=lambda forward_batch: forward_batch,
        )
        # _infer_dflash_block_size reads get_spec() at construction; publish the block size.
        self.publish_config(speculative_num_draft_tokens=draft_token_num)
        t_bucketer = Bucketer(name="Token", buckets=list(token_buckets))
        b_bucketer = Bucketer(name="Bs", buckets=list(bs_buckets))
        policy = _DFlashPolicy(
            model_runner=model_runner,
            t_bucketer=t_bucketer,
            b_bucketer=b_bucketer,
            owner=model_runner.model,
            tracer=tracer,
        )
        # install() normally creates this; these tests construct the policy directly.
        policy.compiled_forward_shim = CompiledForwardShim(model.forward, policy=policy)
        return policy, model_runner

    def test_infer_dflash_block_size_from_server_args_and_fallback(self):
        policy, mr = self._make_dflash_policy(draft_token_num=8)
        self.assertEqual(policy.draft_token_num, 8)

        # Republish without block size or draft model: the fallback comes from the spec bag.
        self.publish_config(speculative_num_draft_tokens=None)
        new_policy = _DFlashPolicy(
            model_runner=mr,
            t_bucketer=policy.t_bucketer,
            b_bucketer=policy.b_bucketer,
            owner=mr.model,
        )
        self.assertEqual(new_policy.draft_token_num, 16)

    def test_infer_dflash_hidden_sizes(self):
        policy, mr = self._make_dflash_policy(
            hidden_size=64, target_hidden_size=128, is_draft_worker=True
        )
        self.assertEqual(policy.dflash_hidden_size, 64)
        self.assertEqual(policy.dflash_target_hidden_size, 128)

        # Non-draft worker returns 0 for dflash_hidden_size.
        non_draft_policy, _ = self._make_dflash_policy(is_draft_worker=False)
        self.assertEqual(non_draft_policy.dflash_hidden_size, 0)
        self.assertEqual(non_draft_policy._infer_dflash_hidden_size(), 0)

        # Fallback when model has no fc layer.
        mr.model = SimpleNamespace()
        self.assertEqual(policy._infer_dflash_target_hidden_size(), 64)

    def test_pad_append_target_hidden_tpu_prefill_extend(self):
        policy, _ = self._make_dflash_policy(token_buckets=(16, 64))

        # 10 tokens pad to next bucket 16; dtypes pass through untouched.
        target_hidden = torch.ones(10, 32)
        cache_loc = torch.arange(10, dtype=torch.int32)
        positions = torch.arange(10, dtype=torch.int32)
        padded = policy.pad_append_target_hidden_tpu(
            target_hidden=target_hidden,
            cache_loc=cache_loc,
            positions=positions,
        )
        self.assertIsNotNone(padded)
        p_target, p_loc, p_pos, p_loc2d, p_commit = padded
        self.assertEqual(p_target.shape, (16, 32))
        self.assertEqual(p_loc.shape, (16,))
        self.assertEqual(p_loc.dtype, torch.int32)
        self.assertEqual(p_pos.shape, (16,))
        self.assertEqual(p_pos.dtype, torch.int32)
        self.assertIsNone(p_loc2d)
        self.assertIsNone(p_commit)

        # Exact match (16 tokens) requires no padding.
        target_hidden_16 = torch.ones(16, 32)
        cache_loc_16 = torch.arange(16, dtype=torch.int64)
        positions_16 = torch.arange(16, dtype=torch.int64)
        padded_16 = policy.pad_append_target_hidden_tpu(
            target_hidden=target_hidden_16,
            cache_loc=cache_loc_16,
            positions=positions_16,
        )
        self.assertIsNotNone(padded_16)
        self.assertEqual(padded_16[0].shape, (16, 32))

        # 0 tokens returns None.
        empty = policy.pad_append_target_hidden_tpu(
            target_hidden=torch.empty(0, 32),
            cache_loc=torch.empty(0, dtype=torch.int64),
            positions=torch.empty(0, dtype=torch.int64),
        )
        self.assertIsNone(empty)

    def test_pad_append_target_hidden_tpu_verify_decode(self):
        policy, _ = self._make_dflash_policy(
            token_buckets=(16,), bs_buckets=(1, 4), draft_token_num=4
        )

        # bs=2 (8 tokens) pads to bs=4 (16 tokens).
        bs, block_size = 2, 4
        target_hidden = torch.ones(bs * block_size, 32)
        cache_loc = torch.arange(bs * block_size, dtype=torch.int64)
        positions = torch.arange(bs * block_size, dtype=torch.int64)
        cache_loc_2d = torch.arange(bs * block_size, dtype=torch.int64).view(
            bs, block_size
        )
        commit_lens = torch.tensor([3, 2], dtype=torch.int32)

        padded = policy.pad_append_target_hidden_tpu(
            target_hidden=target_hidden,
            cache_loc=cache_loc,
            positions=positions,
            cache_loc_2d=cache_loc_2d,
            commit_lens=commit_lens,
        )
        self.assertIsNotNone(padded)
        p_target, p_loc, p_pos, p_loc2d, p_commit = padded
        self.assertEqual(p_target.shape, (16, 32))
        self.assertEqual(p_loc.shape, (16,))
        self.assertEqual(p_pos.shape, (16,))
        self.assertEqual(p_loc2d.shape, (4, 4))
        self.assertEqual(p_commit.shape, (4,))

        # Empty batch (bs=0) returns None.
        empty = policy.pad_append_target_hidden_tpu(
            target_hidden=torch.empty(0, 32),
            cache_loc=torch.empty(0, dtype=torch.int64),
            positions=torch.empty(0, dtype=torch.int64),
            cache_loc_2d=torch.empty(0, block_size, dtype=torch.int64),
            commit_lens=torch.empty(0, dtype=torch.int32),
        )
        self.assertIsNone(empty)

    def test_pad_append_target_hidden_tpu_verify_validation_errors(self):
        policy, _ = self._make_dflash_policy(bs_buckets=(1, 4), draft_token_num=4)
        target_hidden = torch.ones(8, 32)
        cache_loc = torch.arange(8, dtype=torch.int64)
        positions = torch.arange(8, dtype=torch.int64)
        cache_loc_2d = torch.arange(8, dtype=torch.int64).view(2, 4)

        # Missing commit_lens raises ValueError.
        with self.assertRaisesRegex(ValueError, "requires commit_lens"):
            policy.pad_append_target_hidden_tpu(
                target_hidden=target_hidden,
                cache_loc=cache_loc,
                positions=positions,
                cache_loc_2d=cache_loc_2d,
                commit_lens=None,
            )

        # Batch size mismatch raises ValueError.
        mismatched_commit = torch.tensor([3, 2, 1], dtype=torch.int32)
        with self.assertRaisesRegex(ValueError, "batch size mismatch"):
            policy.pad_append_target_hidden_tpu(
                target_hidden=target_hidden,
                cache_loc=cache_loc,
                positions=positions,
                cache_loc_2d=cache_loc_2d,
                commit_lens=mismatched_commit,
            )

    def test_kv_appender_specialization_key_separates_verify_and_extend(self):
        common = dict(
            target_hidden=torch.zeros(8, 32),
            cache_loc=torch.zeros(8, dtype=torch.int32),
            positions=torch.zeros(8, dtype=torch.int64),
        )
        extend_key = _kv_appender_specialization_key(
            **common, cache_loc_2d=None, commit_lens=None
        )
        verify_key = _kv_appender_specialization_key(
            **common,
            cache_loc_2d=torch.zeros(2, 4, dtype=torch.int32),
            commit_lens=torch.zeros(2, dtype=torch.int32),
        )
        self.assertNotEqual(extend_key, verify_key)
        self.assertEqual(
            extend_key,
            _kv_appender_specialization_key(
                target_hidden=torch.ones(8, 32),
                cache_loc=torch.ones(8, dtype=torch.int32),
                positions=torch.ones(8, dtype=torch.int64),
                cache_loc_2d=None,
                commit_lens=None,
            ),
        )
        self.assertNotEqual(
            extend_key,
            _kv_appender_specialization_key(
                **{**common, "cache_loc": torch.zeros(8, dtype=torch.int64)},
                cache_loc_2d=None,
                commit_lens=None,
            ),
        )

    def test_append_target_hidden_uncompiled_raises(self):
        policy, _ = self._make_dflash_policy()
        target_hidden = torch.ones(4, 32)
        cache_loc = torch.arange(4, dtype=torch.int64)
        positions = torch.arange(4, dtype=torch.int64)
        with self.assertRaisesRegex(RuntimeError, "is not compiled"):
            policy.append_target_hidden_to_draft_kv_by_loc_tpu(
                target_hidden=target_hidden,
                cache_loc=cache_loc,
                positions=positions,
            )

    def test_make_null_and_verify_spec_info(self):
        policy, _ = self._make_dflash_policy(draft_token_num=6)
        null_info = policy.make_null_spec_info()
        self.assertIsInstance(null_info, DFlashVerifyInput)
        self.assertEqual(null_info.capture_hidden_mode, CaptureHiddenMode.NULL)
        self.assertEqual(null_info.draft_token_num, 6)

        verify_info = policy.make_verify_spec_info()
        self.assertIsInstance(verify_info, DFlashVerifyInput)
        self.assertEqual(verify_info.capture_hidden_mode, CaptureHiddenMode.FULL)
        self.assertEqual(verify_info.draft_token_num, 6)

    def test_make_dummy_forward_batch_draft_worker(self):
        policy, _ = self._make_dflash_policy(
            hidden_size=32, draft_token_num=4, is_draft_worker=True
        )
        spec_info = policy.make_null_spec_info()
        fb = policy._make_dummy_forward_batch(
            num_tokens=16,
            bs=4,
            mode=ForwardMode.TARGET_VERIFY,
            capture_hidden_mode=CaptureHiddenMode.NULL,
            spec_info=spec_info,
        )
        self.assertEqual(fb.input_embeds.shape, (16, 32))
        self.assertEqual(fb.extend_seq_lens.tolist(), [4] * 4)
        self.assertEqual(fb.extend_prefix_lens.tolist(), [0] * 4)
        self.assertEqual(fb.extend_num_tokens, 16)

    def test_draft_warmup_leaves_global_num_token_non_padded_unset(self):
        """The live DFlash draft batch sets the local ``num_token_non_padded``
        and never the global tensor. direct_compile pins each input's type at
        trace time, so a warmup batch carrying the global tensor makes the
        first live draft forward fail with a type change (gpt-oss-120b DFlash
        e2e).
        """
        policy, _ = self._make_dflash_policy(
            hidden_size=32, draft_token_num=4, is_draft_worker=True
        )
        policy_module = "sglang_tpu.compilation.decoder_compile_policy"
        with (
            patch(f"{policy_module}.enable_num_token_non_padded", return_value=True),
            patch(
                "sglang.srt.layers.attention.dsa.utils.is_dsa_enable_prefill_cp",
                return_value=False,
            ),
            patch("sglang.srt.layers.cp.utils.is_mla_cp_enabled", return_value=False),
        ):
            fb = policy._make_dummy_forward_batch(
                num_tokens=16,
                bs=4,
                mode=ForwardMode.TARGET_VERIFY,
                capture_hidden_mode=CaptureHiddenMode.NULL,
                spec_info=policy.make_null_spec_info(),
            )
        self.assertIsNone(fb.global_num_token_non_padded)
        self.assertIsNotNone(fb.num_token_non_padded)

    def test_dflash_build_disagg_draft_input(self):
        from sglang.srt.speculative.dflash_info_v2 import DFlashDraftInputV2

        batch = SimpleNamespace(
            seq_lens=torch.tensor([10, 20], dtype=torch.int32),
            enable_overlap=False,
            req_pool_indices=torch.tensor([0, 1], dtype=torch.int32),
        )
        last_tokens = torch.tensor([101, 102], dtype=torch.int64)
        future_map = MagicMock()

        draft_input = SpeculativeAlgorithm.DFLASH.build_disagg_draft_input(
            batch, last_tokens, future_map
        )
        self.assertIsInstance(draft_input, DFlashDraftInputV2)
        self.assertTrue(torch.equal(draft_input.bonus_tokens, last_tokens))
        self.assertTrue(torch.equal(draft_input.new_seq_lens, batch.seq_lens))

    def test_target_precompile_pd_modes(self):
        policy, mr = self._make_dflash_policy(
            token_buckets=(8, 64),
            bs_buckets=(1, 4),
            draft_token_num=4,
            is_draft_worker=False,
            pp_group=SimpleNamespace(is_first_rank=True, is_last_rank=True),
        )

        # precompile() reads get_disagg().disaggregation_mode per call; scope each half.
        with (
            get_parallel().override(
                tp_size=2,
                tp_rank=1,
                attn_tp_size=2,
                attn_tp_rank=1,
                moe_tp_size=2,
                moe_tp_rank=1,
            ),
            get_disagg().override(disaggregation_mode="prefill"),
        ):
            policy.precompile()
        # Prefill mode: EXTEND (2), EXTEND(FULL) (4) = 6 calls; DECODE and TARGET_VERIFY skipped.
        self.assertEqual(mr.model.forward.call_count, 6)

        policy_dec, mr_dec = self._make_dflash_policy(
            token_buckets=(8, 64),
            bs_buckets=(1, 4),
            draft_token_num=4,
            is_draft_worker=False,
            pp_group=SimpleNamespace(is_first_rank=True, is_last_rank=True),
        )

        with (
            get_parallel().override(
                tp_size=2,
                tp_rank=1,
                attn_tp_size=2,
                attn_tp_rank=1,
                moe_tp_size=2,
                moe_tp_rank=1,
            ),
            get_disagg().override(disaggregation_mode="decode"),
        ):
            policy_dec.precompile()
        # Decode mode: DECODE (2), TARGET_VERIFY (2) = 4 calls; EXTEND and EXTEND(FULL) skipped.
        self.assertEqual(mr_dec.model.forward.call_count, 4)


class TestDpSyncNumTokens(_PolicyTestCase):
    """DP-agreed speculative widths use compiled shapes."""

    def test_default_policy_uses_generic_collective_alignment(self):
        counts, logprob_counts = NoopCompilePolicy().get_dp_padded_token_counts(
            SimpleNamespace(),
            SimpleNamespace(),
            [5, 0],
            [5, 0],
            attn_tp_size=4,
            cp_align_size=6,
        )

        self.assertEqual(counts, [12, 0])
        self.assertEqual(logprob_counts, [5, 0])

    def test_tpu_policy_aligns_logprob_counts_for_dpa_gather(self):
        policy = _make_policy()
        counts, logprob_counts = policy.get_dp_padded_token_counts(
            SimpleNamespace(is_extend_in_batch=False, spec_info=None),
            policy.model_runner,
            [5, 0],
            [5, 0],
            attn_tp_size=4,
            cp_align_size=1,
        )

        self.assertEqual(counts, [8, 0])
        self.assertEqual(logprob_counts, [8, 0])

    @parameterized.expand(
        [
            ("one_rank_idle", [70, 0], 4096, True, [256, 256]),
            ("both_extend", [70, 9], 4096, True, [256, 256]),
            # An idle peer's dummy request must fit one request's page table.
            ("bucket_exceeds_request_capacity", [70, 0], 128, True, [72, 0]),
            ("no_dp_attention", [70], 4096, False, [72]),
        ]
    )
    def test_dp_extend_counts_are_the_shim_bucket(
        self, _name, live_counts, max_tokens_per_req, dp_attention, expected
    ):
        """A DP extend step pads every rank straight to the bucket the shim runs,
        so peers' dummy rows and host-staged inputs never take a per-length shape."""
        policy = _make_policy()
        policy.model_runner.req_to_token_pool = SimpleNamespace(
            req_to_token=torch.empty(1, max_tokens_per_req)
        )
        forward_batch = SimpleNamespace(
            is_extend_in_batch=True,
            spec_info=None,
            forward_mode=ForwardMode.EXTEND,
        )
        with _dp_attention(dp_attention):
            counts, _ = policy.get_dp_padded_token_counts(
                forward_batch,
                policy.model_runner,
                live_counts,
                [1] * len(live_counts),
                attn_tp_size=4,
                cp_align_size=1,
            )
        self.assertEqual(counts, expected)
        if counts[0] == 256:
            pad_t, _ = _dp_attn_select_bucket_shape(
                forward_batch,
                policy.t_bucketer,
                policy.b_bucketer,
                max_tokens_per_rank=max(counts),
                real_q=live_counts[0],
                real_b=1,
            )
            self.assertEqual(pad_t, 256)


class TestDraftRankInputVocabBounds(CustomTestCase):
    def setUp(self):
        from sglang.srt.layers import vocab_parallel_embedding

        # TPU backend initialization unwraps this dynamic CPU/CUDA compile wrapper.
        # ExitStack rather than enterContext, which is 3.11+.
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(
            patch.object(
                vocab_parallel_embedding,
                "get_masked_input_and_mask",
                getattr(
                    vocab_parallel_embedding.get_masked_input_and_mask,
                    "__wrapped__",
                    vocab_parallel_embedding.get_masked_input_and_mask,
                ),
            )
        )

    def _embedding(self, tp_rank):
        from sglang.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding

        embedding = VocabParallelEmbedding.__new__(VocabParallelEmbedding)
        torch.nn.Module.__init__(embedding)
        embedding.tp_rank = tp_rank
        embedding.tp_size = 4
        embedding.org_vocab_size = 15
        embedding.org_vocab_size_padded = 16
        embedding.num_embeddings = 18
        embedding.num_embeddings_padded = 24
        embedding.shard_indices = VocabParallelEmbedding._get_indices(
            24, 16, 18, 15, tp_rank, 4
        )
        embedding.weight = torch.nn.Parameter(torch.zeros(6, 2))
        return embedding

    def test_rank_input_bounds_match_the_shard_constants(self):
        for tp_rank in range(4):
            with self.subTest(tp_rank=tp_rank):
                embedding = self._embedding(tp_rank)
                ids = torch.arange(18)
                constant = embedding._get_masked_input_and_mask(ids)
                embedding.lift_rank_to_input()
                lifted = embedding._get_masked_input_and_mask(ids)
                for got, want in zip(lifted, constant):
                    torch.testing.assert_close(got, want)
                self.assertNotIn("_rank_input", embedding.state_dict())

    def test_lifting_is_idempotent_and_skips_unsharded(self):
        embedding = self._embedding(1)
        embedding.lift_rank_to_input()
        rank = embedding._rank_input
        embedding.lift_rank_to_input()
        self.assertIs(embedding._rank_input, rank)
        unsharded = self._embedding(0)
        unsharded.tp_size = 1
        unsharded.lift_rank_to_input()
        self.assertEqual(list(unsharded.buffers()), [])


if __name__ == "__main__":
    unittest.main()
