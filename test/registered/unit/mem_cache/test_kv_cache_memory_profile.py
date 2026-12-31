import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.mem_cache import kv_cache_configurator
from sglang.srt.model_executor.cuda_graph_config import default_cuda_graph_config
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestKVCacheMemoryProfile(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)

        self.configurator = kv_cache_configurator.KVCacheConfigurator.__new__(
            kv_cache_configurator.KVCacheConfigurator
        )
        self.configurator.device = "tpu"
        self.configurator.gpu_id = 0
        self.configurator.pp_size = 1
        self.configurator.mambaish_config = None
        self.configurator.is_draft_worker = False
        self.configurator.model_config = SimpleNamespace(is_multimodal=False)

        stack.enter_context(
            get_context().override_server_args(
                mem_fraction_static=0.75,
                mm_feature_transport=None,
                # Resolved at launch; the budget reads its prefill request cap.
                cuda_graph_config=default_cuda_graph_config(),
            )
        )
        self.platform = stack.enter_context(
            patch.object(kv_cache_configurator, "current_platform")
        )
        self.platform.is_tpu.return_value = True
        self.collect = stack.enter_context(
            patch.object(kv_cache_configurator.gc, "collect")
        )
        self.available_memory = stack.enter_context(
            patch.object(
                kv_cache_configurator, "get_available_gpu_memory", return_value=60
            )
        )
        self.world_group = SimpleNamespace(world_size=16, cpu_group=object())
        stack.enter_context(
            patch.object(
                kv_cache_configurator,
                "get_parallel",
                return_value=SimpleNamespace(
                    launch_world_size=16, world_group=self.world_group
                ),
            )
        )

    def test_tpu_materializes_weights_before_profiling(self):
        events = []
        self.available_memory.return_value = 100

        def synchronize():
            events.append("synchronize")
            # Deferred target and draft allocations consume another 40 GiB.
            self.available_memory.return_value = 60

        def read_memory(*args, **kwargs):
            events.append("read_memory")
            return self.available_memory.return_value

        self.platform.synchronize.side_effect = synchronize
        self.collect.side_effect = lambda: events.append("collect")
        self.available_memory.side_effect = read_memory

        budget = self.configurator._profile_available_bytes(pre_model_load_memory=128)

        self.assertEqual(events, ["synchronize", "collect", "read_memory"])
        self.assertEqual(budget, 28 * (1 << 30))
        self.available_memory.assert_called_once_with(
            "tpu", 0, distributed=True, cpu_group=self.world_group.cpu_group
        )

    def test_non_tpu_also_synchronizes_via_platform_before_profiling(self):
        self.configurator.device = "cuda"
        self.platform.is_tpu.return_value = False

        budget = self.configurator._profile_available_bytes(pre_model_load_memory=128)

        self.assertEqual(budget, 28 * (1 << 30))
        self.platform.synchronize.assert_called_once_with()
        self.collect.assert_called_once_with()

    def test_synchronization_failure_prevents_memory_profiling(self):
        self.platform.synchronize.side_effect = RuntimeError("materialization failed")

        with self.assertRaisesRegex(RuntimeError, "materialization failed"):
            self.configurator._profile_available_bytes(pre_model_load_memory=128)

        self.available_memory.assert_not_called()

    def test_pp_profiles_free_memory_within_stage_tp_group(self):
        tp_group = SimpleNamespace(cpu_group=object())
        self.configurator.pp_size = 2
        with patch.object(
            kv_cache_configurator,
            "get_parallel",
            return_value=SimpleNamespace(
                launch_world_size=8,
                tp_size=4,
                tp_group=tp_group,
                world_group=self.world_group,
            ),
        ):
            budget = self.configurator._profile_available_bytes(
                pre_model_load_memory=128
            )
        self.assertEqual(budget, 28 * (1 << 30))
        self.available_memory.assert_called_once_with(
            "tpu", 0, distributed=True, cpu_group=tp_group.cpu_group
        )

    def test_pp_tp1_profiles_free_memory_locally(self):
        self.configurator.pp_size = 8
        with patch.object(
            kv_cache_configurator,
            "get_parallel",
            return_value=SimpleNamespace(
                launch_world_size=8,
                tp_size=1,
                tp_group=SimpleNamespace(cpu_group=object()),
                world_group=self.world_group,
            ),
        ):
            budget = self.configurator._profile_available_bytes(
                pre_model_load_memory=128
            )
        self.assertEqual(budget, 28 * (1 << 30))
        self.available_memory.assert_called_once_with(
            "tpu", 0, distributed=False, cpu_group=None
        )

    def test_pp_mamba_budget_charges_each_stage_its_own_layers(self):
        from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

        # 8 layers total, 4 mamba layers: [0, 1, 2, 4] -> stage 0 gets 3, stage 1 gets 1.
        mamba_params = SimpleNamespace(layers=[0, 1, 2, 4])
        per_req_all = 4 * (1 << 30)  # 4 GiB across all 4 layers (1 GiB/layer)
        fake_pool_cls = SimpleNamespace(
            cache_bytes_per_request=lambda params: per_req_all
        )
        self.platform.get_mamba_pool_cls.return_value = fake_pool_cls

        def run_stage(pp_rank: int, rest_gb: float) -> float:
            cfg = kv_cache_configurator.KVCacheConfigurator.__new__(
                kv_cache_configurator.KVCacheConfigurator
            )
            cfg.pp_size = 2
            cfg.layer_info = SimpleNamespace(
                start_layer=pp_rank * 4, end_layer=(pp_rank + 1) * 4
            )
            cfg.attn_dp_size = 1
            cfg.model_config = SimpleNamespace(num_hidden_layers=8)
            cfg.mambaish_config = SimpleNamespace(mamba2_cache_params=mamba_params)
            cfg.hybrid_gdn_config = None
            cfg.hybrid_kda_config = object()
            cfg.spec_algorithm = SpeculativeAlgorithm.NONE
            cfg.allocate_intermediate_ssm = False
            cfg.extra_mamba_cache_bytes_per_req = 0
            cfg.extra_mamba_cache_bytes_per_request_row = 0
            with (
                patch.object(
                    kv_cache_configurator.KVCacheConfigurator,
                    "fused_entry_bytes",
                    return_value=None,
                ),
                get_context().override_server_args(max_mamba_cache_size=3),
            ):
                return cfg._handle_max_mamba_cache(rest_gb)

        # Stage 0 (3 layers, 3+1=4 slots -> 12 GiB); stage 1 (1 layer, 4 slots -> 4 GiB).
        self.assertAlmostEqual(run_stage(0, 20.0), 8.0)
        self.assertAlmostEqual(run_stage(1, 10.0), 6.0)


if __name__ == "__main__":
    unittest.main()
