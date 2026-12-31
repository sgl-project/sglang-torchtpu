# SPDX-License-Identifier: Apache-2.0
"""CPU checks for collective policies selected by platform capabilities."""

import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt import platforms
from sglang.srt.distributed import parallel_state
from sglang.srt.layers import dp_attention, logits_processor
from sglang.srt.layers.logits_processor import LogitsMetadata
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.platforms.interface import PlatformCapabilities, SRTPlatform
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

DP_SIZE = 2
HIDDEN = 4
CPU = torch.device("cpu")


def _platform(**fields) -> SRTPlatform:
    """A platform whose class declares the given capability record, as the
    in-tree and plugin platforms do."""
    cls = type(
        "_CapabilityPlatform",
        (SRTPlatform,),
        {"capabilities": PlatformCapabilities(**fields)},
    )
    return cls()


def _rank_uniform_platform() -> SRTPlatform:
    return _platform(uniform_dp_padding=True, rank_uniform_graphs=True)


class TestRankUniformDpGatherScatter(CustomTestCase):
    """The rank-uniform DP gather and scatter, rank by rank on CPU. The TP-group
    all-reduce is replaced by the sum of the buffers every rank hands to it."""

    def setUp(self):
        saved = dict(dp_attention._RANK_TENSORS)

        def restore():
            dp_attention._RANK_TENSORS.clear()
            dp_attention._RANK_TENSORS.update(saved)

        self.addCleanup(restore)

    @staticmethod
    def _set_ranks(attn_dp_rank, attn_tp_rank):
        for axis, rank in (("attn_dp", attn_dp_rank), ("attn_tp", attn_tp_rank)):
            dp_attention._RANK_TENSORS[(axis, CPU)] = torch.tensor(rank)

    @staticmethod
    def _parallel(attn_tp_size, tp_group, attn_tp_group=None):
        return SimpleNamespace(
            attn_cp_size=1,
            attn_dp_size=DP_SIZE,
            attn_tp_size=attn_tp_size,
            tp_group=tp_group,
            attn_tp_group=attn_tp_group,
        )

    @staticmethod
    @contextmanager
    def _on(platform, parallel):
        with (
            patch.object(platforms, "_current_platform", platform),
            patch.object(dp_attention, "get_parallel", return_value=parallel),
            patch.object(dp_attention, "_note_dp_gather_in_prefill_graph"),
            patch.object(dp_attention, "is_dp_gatherv_active", return_value=False),
            patch.object(dp_attention, "world_dp_gather_enabled", return_value=False),
        ):
            yield

    def test_gather_places_each_group_once_and_scatter_returns_it(self):
        rows, attn_tp_size = 3, 2
        groups = [
            torch.arange(rows * HIDDEN, dtype=torch.float32).reshape(rows, HIDDEN)
            + 100 * dp
            for dp in range(DP_SIZE)
        ]
        batch = SimpleNamespace(dp_padding_mode=dp_attention.DpPaddingMode.MAX_LEN)
        contributions = []
        tp_group = SimpleNamespace(
            all_reduce=lambda value: contributions.append(value.clone()) or value
        )
        parallel = self._parallel(attn_tp_size, tp_group)
        for dp in range(DP_SIZE):
            for tp in range(attn_tp_size):
                self._set_ranks(dp, tp)
                with self._on(_rank_uniform_platform(), parallel):
                    dp_attention.dp_gather_replicate(
                        torch.empty(DP_SIZE * rows, HIDDEN), groups[dp].clone(), batch
                    )
        # Only attention-TP rank 0 of each group contributes its rows.
        torch.testing.assert_close(sum(contributions), torch.cat(groups))

        gathered = torch.cat(groups)
        for tp_size in (1, attn_tp_size):
            parallel = self._parallel(tp_size, tp_group)
            for dp in range(DP_SIZE):
                with self.subTest(attn_tp_size=tp_size, dp=dp):
                    self._set_ranks(dp, 0)
                    local = torch.full((rows, HIDDEN), -1.0)
                    with self._on(_rank_uniform_platform(), parallel):
                        dp_attention.dp_scatter(local, gathered, batch)
                    torch.testing.assert_close(local, groups[dp])

    def test_default_platform_gathers_through_reduce_scatter(self):
        attn_tp_group = SimpleNamespace(reduce_scatter_tensor=Mock())
        tp_group = SimpleNamespace(all_gather_into_tensor=Mock())
        parallel = self._parallel(2, tp_group, attn_tp_group)
        parallel.attn_tp_rank = 0
        batch = SimpleNamespace(dp_padding_mode=dp_attention.DpPaddingMode.MAX_LEN)
        with (
            self._on(_platform(), parallel),
            patch.object(
                dp_attention,
                "_dp_gather_rank_uniform_all_reduce",
                side_effect=AssertionError("rank-uniform gather"),
            ),
        ):
            dp_attention.dp_gather_replicate(
                torch.empty(DP_SIZE * 2, HIDDEN), torch.ones(2, HIDDEN), batch
            )
        attn_tp_group.reduce_scatter_tensor.assert_called_once()
        tp_group.all_gather_into_tensor.assert_called_once()

    def test_rank_uniform_scatter_requires_max_len(self):
        batch = SimpleNamespace(dp_padding_mode=dp_attention.DpPaddingMode.SUM_LEN)
        with (
            self._on(_rank_uniform_platform(), self._parallel(2, None)),
            self.assertRaisesRegex(AssertionError, "requires DpPaddingMode"),
        ):
            dp_attention.dp_scatter(
                torch.empty(2, HIDDEN), torch.empty(4, HIDDEN), batch
            )


class _Batch(SimpleNamespace):
    """A forward batch whose fields the test does not set read as None."""

    def __getattr__(self, name):
        return None


class TestLogitsMetadataCapabilities(CustomTestCase):
    def test_padding_and_idle_mode_follow_the_platform(self):
        for platform, padding, mode in (
            (_rank_uniform_platform(), "MAX_LEN", ForwardMode.EXTEND),
            (_platform(uniform_dp_padding=True), "MAX_LEN", ForwardMode.IDLE),
            (_platform(), "SUM_LEN", ForwardMode.IDLE),
        ):
            batch = _Batch(
                forward_mode=ForwardMode.EXTEND,
                _original_forward_mode=ForwardMode.IDLE,
            )
            with (
                self.subTest(capabilities=platform.capabilities),
                patch.object(platforms, "_current_platform", platform),
            ):
                metadata = LogitsMetadata.from_forward_batch(
                    batch, compute_input_logprobs=False
                )
                self.assertEqual(
                    metadata.dp_padding_mode,
                    getattr(dp_attention.DpPaddingMode, padding),
                )
                # A rank-uniform platform keeps the synchronized physical mode.
                self.assertEqual(metadata.forward_mode, mode)


class TestLogitsGathererCapabilities(CustomTestCase):
    def test_multimem_gatherer_needs_triton_not_a_device_name(self):
        execution = SimpleNamespace(
            features=SimpleNamespace(
                enable_fp32_lm_head=False,
                enable_mis=False,
                aux_hidden_state_capture=None,
                return_aux_hidden_state_layer_ids=None,
            ),
            deterministic=SimpleNamespace(rl_on_policy_target=None),
            kernel=SimpleNamespace(sampling_backend="pytorch"),
        )
        parallel = SimpleNamespace(
            enable_dp_lm_head=False,
            enable_tp_lm_head_all_to_all=False,
            tp_size=8,
            attn_dp_size=1,
            tp_group=SimpleNamespace(cpu_group=None),
        )
        # The device name is held fixed: only the capability may decide.
        for is_tpu in (False, True):
            for supports_triton in (True, False):
                with (
                    self.subTest(is_tpu=is_tpu, supports_triton=supports_triton),
                    patch.object(
                        platforms,
                        "_current_platform",
                        _platform(supports_triton=supports_triton),
                    ),
                    patch.object(logits_processor, "_is_tpu", is_tpu),
                    patch.object(logits_processor, "get_exec", return_value=execution),
                    patch.object(
                        logits_processor, "get_parallel", return_value=parallel
                    ),
                    patch.object(
                        logits_processor.triton_symm_mem_ag,
                        "recommended_max_tokens",
                        return_value=128,
                    ),
                    patch.object(
                        logits_processor.triton_symm_mem_ag, "MultimemAllGatherer"
                    ) as gatherer,
                ):
                    logits_processor.LogitsProcessor(SimpleNamespace(vocab_size=128))
                    self.assertIs(gatherer.call_args.kwargs["enabled"], supports_triton)


class TestCollectiveOverrides(CustomTestCase):
    def setUp(self):
        self.enterContext(patch.object(parallel_state, "_ALL_GATHER_OVERRIDE", None))
        self.enterContext(patch.object(parallel_state, "_ALL_REDUCE_OVERRIDE", None))
        self.enterContext(patch.object(parallel_state, "_is_cpu", False))
        platform = _platform(all_reduce_via_registered_op=True)
        self.enterContext(patch.object(platforms, "_current_platform", platform))
        self.group = parallel_state.GroupCoordinator.__new__(
            parallel_state.GroupCoordinator
        )
        self.group.world_size = 2
        self.group.unique_name = "test-group"

    def test_gather_handles_declines_and_unregisters(self):
        value = torch.tensor([3, 4])
        output = torch.empty(4, dtype=value.dtype)

        def gather(group, dst, src):
            self.assertIs(group, self.group)
            dst.copy_(torch.cat((src, src + 2)))
            return True

        with patch.object(parallel_state, "reg_all_gather_into_tensor") as fallback:
            parallel_state.set_all_gather_override(gather)
            self.group.all_gather_into_tensor(output, value)
            torch.testing.assert_close(output, torch.tensor([3, 4, 5, 6]))
            fallback.assert_not_called()
            decline = Mock(return_value=False)
            parallel_state.set_all_gather_override(decline)
            self.group.all_gather_into_tensor(output, value)
            decline.assert_called_once_with(self.group, output, value)
            fallback.assert_called_once_with(output, value, group_name="test-group")
            fallback.reset_mock()
            parallel_state.set_all_gather_override(None)
            self.group.all_gather_into_tensor(output, value)
            decline.assert_called_once()
            fallback.assert_called_once_with(output, value, group_name="test-group")

    def test_reduce_accepts_a_tensor_or_falls_back_in_place(self):
        value = torch.empty(2, device="meta")
        result = torch.empty_like(value)
        override = Mock(side_effect=[result, None])
        with patch.object(parallel_state, "inplace_all_reduce") as fallback:
            parallel_state.set_all_reduce_override(override)
            self.assertIs(self.group.all_reduce(value), result)
            override.assert_called_once_with(self.group, value)
            fallback.assert_not_called()
            self.assertIs(self.group.all_reduce(value), value)
            fallback.assert_called_once_with(value, group_name="test-group")
            fallback.reset_mock()
            parallel_state.set_all_reduce_override(None)
            self.assertIs(self.group.all_reduce(value), value)
            self.assertEqual(override.call_count, 2)
            fallback.assert_called_once_with(value, group_name="test-group")

    def test_cpu_and_single_rank_fast_paths_bypass_overrides(self):
        override = Mock(side_effect=AssertionError("unexpected override"))
        parallel_state.set_all_gather_override(override)
        parallel_state.set_all_reduce_override(override)
        value, output = torch.ones(2), torch.empty(4)
        self.group.local_size = 2
        self.group.device_group = object()
        with (
            patch.object(parallel_state, "_is_cpu", True),
            patch.object(self.group, "_all_gather_into_tensor") as gather,
            patch.object(parallel_state, "is_shm_available", return_value=False),
            patch.object(torch.distributed, "all_reduce") as reduce,
        ):
            self.group.all_gather_into_tensor(output, value)
            gather.assert_called_once_with(output, value)
            self.assertIs(self.group.all_reduce(value), value)
            reduce.assert_called_once_with(value, group=self.group.device_group)
        self.group.world_size = 1
        single = torch.empty(2, device="meta")
        self.assertIs(self.group.all_reduce(single), single)
        self.assertIs(self.group.all_gather(single), single)

    def test_device_communicator_bypasses_reduce_override(self):
        override = Mock(side_effect=AssertionError("unexpected override"))
        parallel_state.set_all_reduce_override(override)
        self.group.hpu_communicator = Mock(disabled=False)
        value = torch.empty(2, device="meta")
        with patch.object(platforms, "_current_platform", _platform()):
            self.group.all_reduce(value)
        self.group.hpu_communicator.all_reduce.assert_called_once_with(value)


class TestCollectiveCapabilities(CustomTestCase):
    def test_uniform_padding_does_not_consult_variable_length_policy(self):
        platform = _platform(uniform_dp_padding=True)
        with (
            patch.object(platforms, "_current_platform", platform),
            patch.object(
                dp_attention,
                "dp_gather_width",
                side_effect=AssertionError("variable padding"),
            ),
        ):
            self.assertEqual(
                dp_attention.DpPaddingMode.get_dp_padding_mode(True, [0, 7]),
                dp_attention.DpPaddingMode.MAX_LEN,
            )

    def test_opaque_collective_uses_registered_op(self):
        coordinator = parallel_state.GroupCoordinator.__new__(
            parallel_state.GroupCoordinator
        )
        coordinator.world_size = 2
        coordinator.unique_name = "test-group"
        value = SimpleNamespace(is_cpu=False)
        platform = _platform(all_reduce_via_registered_op=True)
        with (
            patch.object(platforms, "_current_platform", platform),
            patch.object(parallel_state, "inplace_all_reduce") as reduce,
        ):
            self.assertIs(coordinator.all_reduce(value), value)
        reduce.assert_called_once_with(value, group_name="test-group")

    def test_default_collective_keeps_the_device_communicators(self):
        coordinator = parallel_state.GroupCoordinator.__new__(
            parallel_state.GroupCoordinator
        )
        coordinator.world_size = 2
        coordinator.unique_name = "test-group"
        coordinator.hpu_communicator = Mock(disabled=False)
        value = SimpleNamespace(is_cpu=False)
        with (
            patch.object(platforms, "_current_platform", _platform()),
            patch.object(parallel_state, "inplace_all_reduce") as reduce,
        ):
            result = coordinator.all_reduce(value)
        reduce.assert_not_called()
        coordinator.hpu_communicator.all_reduce.assert_called_once_with(value)
        self.assertIs(result, coordinator.hpu_communicator.all_reduce.return_value)

    def test_host_staged_receive_preserves_requested_device_and_keep_on_host(self):
        coordinator = parallel_state.GroupCoordinator.__new__(
            parallel_state.GroupCoordinator
        )
        coordinator.world_size = 2
        coordinator.rank_in_group = 0
        coordinator.ranks = [0, 1]
        coordinator.device_group = object()
        coordinator.cpu_group = object()
        metadata = parallel_state.TensorMetadata("meta", torch.float32, (2, 3))
        coordinator.recv_object = Mock(return_value=[("value", metadata)])
        platform = _platform(device_p2p=False)
        for keep_on_host in (False, True):
            with (
                self.subTest(keep_on_host=keep_on_host),
                patch.object(platforms, "_current_platform", platform),
                patch.object(torch.distributed, "is_initialized", return_value=True),
                patch.object(torch.distributed, "irecv") as receive,
            ):
                result = coordinator.recv_tensor_dict(keep_on_host=keep_on_host)
            received = receive.call_args.args[0]
            self.assertEqual(received.device.type, "cpu")
            self.assertIs(receive.call_args.kwargs["group"], coordinator.cpu_group)
            self.assertEqual(
                result["value"].device.type, "cpu" if keep_on_host else "meta"
            )
            self.assertEqual(result["value"].shape, (2, 3))

    def test_device_p2p_default_receives_on_original_device(self):
        coordinator = parallel_state.GroupCoordinator.__new__(
            parallel_state.GroupCoordinator
        )
        coordinator.world_size = 2
        coordinator.rank_in_group = 0
        coordinator.ranks = [0, 1]
        coordinator.device_group = object()
        coordinator.cpu_group = object()
        coordinator.recv_object = Mock(
            return_value=[
                ("value", parallel_state.TensorMetadata("meta", torch.float32, (2, 3)))
            ]
        )
        platform = _platform()
        with (
            patch.object(platforms, "_current_platform", platform),
            patch.object(torch.distributed, "is_initialized", return_value=True),
            patch.object(torch.distributed, "irecv") as receive,
        ):
            result = coordinator.recv_tensor_dict()
        self.assertEqual(result["value"].device.type, "meta")
        self.assertIs(receive.call_args.kwargs["group"], coordinator.device_group)

    def test_rank_uniform_graphs_requires_uniform_padding(self):
        with self.assertRaisesRegex(ValueError, "requires uniform_dp_padding"):
            PlatformCapabilities(rank_uniform_graphs=True)
        caps = PlatformCapabilities(rank_uniform_graphs=True, uniform_dp_padding=True)
        self.assertTrue(caps.rank_uniform_graphs)

    def test_traced_padding_mode_reads_the_lazy_platform(self):
        # Production code reads ``platforms.current_platform`` through the
        # module's lazy ``__getattr__`` and ``capabilities`` as a class
        # attribute of the platform; patch the backing field with a platform
        # instance so the traced lookup takes that same path.
        platform = _platform(uniform_dp_padding=True)

        def padded(value):
            mode = dp_attention.DpPaddingMode.get_dp_padding_mode(True, [0, 7])
            return value + int(mode)

        torch._dynamo.reset()
        self.addCleanup(torch._dynamo.reset)
        with (
            patch.object(platforms, "_current_platform", platform),
            patch.object(
                dp_attention,
                "dp_gather_width",
                side_effect=AssertionError("variable padding"),
            ),
        ):
            self.assertNotIn("current_platform", vars(platforms))
            compiled = torch.compile(padded, backend="eager", fullgraph=True)
            result = compiled(torch.zeros(1))
        self.assertEqual(result.item(), int(dp_attention.DpPaddingMode.MAX_LEN))


class TestForwardBatchPlatformSeams(CustomTestCase):
    """ForwardBatch selects req_pool_indices_cpu from req_to_token placement
    and refreshes global_num_tokens_for_logprob_gpu only when compile_policy
    rewrites the counts."""

    def test_init_new_keeps_req_pool_indices_cpu_on_decode_iff_r2t_on_host(self):
        from sglang.srt.model_executor import forward_batch_info

        rows_cpu = torch.tensor([2, 5], dtype=torch.int64)
        for r2t_device, expect_cpu_rows in (("cpu", True), ("meta", False)):
            with self.subTest(r2t_device=r2t_device):
                batch = _Batch(
                    forward_mode=ForwardMode.IDLE,
                    seq_lens=torch.tensor([4, 7], dtype=torch.int64),
                    seq_lens_cpu=torch.tensor([4, 7], dtype=torch.int64),
                    seq_lens_sum=11,
                    input_ids=torch.tensor([1, 2], dtype=torch.int64),
                    req_pool_indices=rows_cpu,
                    req_pool_indices_cpu=rows_cpu,
                    out_cache_loc=torch.tensor([10, 11], dtype=torch.int64),
                    orig_seq_lens=torch.tensor([4, 7], dtype=torch.int32),
                    req_to_token_pool=SimpleNamespace(
                        req_to_token=torch.empty(
                            (8, 16), dtype=torch.int32, device=r2t_device
                        )
                    ),
                    reqs=[],
                    return_logprob=False,
                    is_extend_in_batch=False,
                    spec_algorithm=SimpleNamespace(is_none=lambda: True),
                    return_hidden_states_mode=forward_batch_info.CaptureHiddenMode.NULL,
                )
                model_runner = _Batch(
                    is_draft_worker=False,
                    req_to_token_pool=batch.req_to_token_pool,
                    token_to_kv_pool=SimpleNamespace(),
                    model_config=SimpleNamespace(
                        is_multimodal_gen=False,
                        model_is_mrope=False,
                        hf_config=SimpleNamespace(),
                    ),
                    runner_ids=SimpleNamespace(
                        own_plan=lambda ret: SimpleNamespace(
                            bind=lambda r, ids, cols=None: None
                        )
                    ),
                    device="cpu",
                    lora_manager=None,
                )
                with (
                    patch.object(
                        forward_batch_info,
                        "_maybe_build_forward_token_modalities",
                        return_value=None,
                    ),
                    patch.object(
                        forward_batch_info.ForwardBatch,
                        "_init_num_token_non_padded",
                        lambda self, **kw: None,
                    ),
                    patch.object(
                        forward_batch_info.ForwardBatch,
                        "init_mlp_sync_metadata",
                        lambda self, *a, **kw: None,
                    ),
                ):
                    fb = forward_batch_info.ForwardBatch.init_new(
                        batch,
                        model_runner,
                        capture_hidden_mode=forward_batch_info.CaptureHiddenMode.NULL,
                        return_hidden_states_before_norm=False,
                    )
                if expect_cpu_rows:
                    self.assertIs(fb.req_pool_indices_cpu, rows_cpu)
                else:
                    self.assertIsNone(fb.req_pool_indices_cpu)

    def test_prepare_mlp_sync_batch_copies_logprob_counts_only_when_rewritten(self):
        from sglang.srt.model_executor import forward_batch_info

        for rewritten_counts, expect_copy in (([2, 2], False), ([4, 4], True)):
            with self.subTest(rewritten_counts=rewritten_counts):
                fb = forward_batch_info.ForwardBatch.__new__(
                    forward_batch_info.ForwardBatch
                )
                fb.forward_mode = ForwardMode.DECODE
                fb.batch_size = 2
                fb.is_extend_in_batch = False
                fb.global_num_tokens_cpu = [2, 2]
                fb.global_num_tokens_for_logprob_cpu = [2, 2]
                fb.global_num_tokens_gpu = torch.tensor([2, 2], dtype=torch.int64)
                copied_values = []
                fb.global_num_tokens_for_logprob_gpu = SimpleNamespace(
                    dtype=torch.int64,
                    copy_=Mock(
                        side_effect=lambda src, non_blocking=False: (
                            copied_values.append(src.tolist())
                        )
                    ),
                )
                fb.can_run_dp_prefill_cuda_graph = False
                fb.dp_spec_prefill_coordination_applied = False
                fb.spec_info = None
                fb.seq_lens = torch.tensor([4, 5], dtype=torch.int64)
                fb._pad_inputs_to_size = Mock()

                compile_policy = SimpleNamespace(
                    get_dp_padded_token_counts=lambda self_fb, mr, gnt, gnt_lp, **kw: (
                        list(rewritten_counts),
                        list(rewritten_counts),
                    )
                )
                model_runner = SimpleNamespace(
                    compile_policy=compile_policy,
                    attn_tp_sequence_sharded=lambda n: False,
                    model_config=SimpleNamespace(),
                    is_draft_worker=False,
                    attn_backend=SimpleNamespace(late_layer_num_tokens=lambda b: None),
                )
                with (
                    patch.object(forward_batch_info, "_is_cpu", True),
                    patch.object(
                        forward_batch_info,
                        "_mega_moe_materializes_idle_rank",
                        return_value=False,
                    ),
                    patch.object(
                        forward_batch_info,
                        "_elastic_should_preserve_local_token_counts",
                        return_value=False,
                    ),
                    patch.object(
                        forward_batch_info, "mambaish_config", return_value=None
                    ),
                    patch.object(
                        forward_batch_info,
                        "get_parallel",
                        return_value=SimpleNamespace(attn_tp_size=1),
                    ),
                    patch.object(
                        forward_batch_info,
                        "get_exec",
                        return_value=SimpleNamespace(
                            graph=SimpleNamespace(
                                cuda_graph_config=SimpleNamespace(
                                    prefill=SimpleNamespace(bs=None)
                                )
                            )
                        ),
                    ),
                    patch.object(forward_batch_info, "dp_slot_in", return_value=0),
                    patch.object(forward_batch_info, "set_dp_buffer_len_from_batch"),
                    patch.object(forward_batch_info, "set_is_extend_in_batch"),
                    patch.object(
                        forward_batch_info,
                        "_kernel_writes_metadata",
                        return_value=False,
                    ),
                    patch.object(
                        forward_batch_info.DpPaddingMode,
                        "get_dp_padding_mode",
                        return_value=dp_attention.DpPaddingMode.MAX_LEN,
                    ),
                ):
                    fb.prepare_mlp_sync_batch(model_runner)

                if expect_copy:
                    fb.global_num_tokens_for_logprob_gpu.copy_.assert_called_once()
                    self.assertEqual(copied_values, [[4, 4]])
                else:
                    fb.global_num_tokens_for_logprob_gpu.copy_.assert_not_called()


if __name__ == "__main__":
    unittest.main()
