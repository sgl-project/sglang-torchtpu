"""The TPU platform's answers to the pool-configurator and HiCache
prefix-cache seams, in mode A (TpuSRTPlatform) and mode B (TpuOOTPlatform)."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from sglang.srt.model_executor.pool_configurator import (
    DefaultPoolConfigurator,
    HybridSWAPoolConfigurator,
)
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, enter_override
from sglang_tpu.hiradix_cache import create_hiradix_cache
from sglang_tpu.kv_mxint8 import cache_bytes_per_token
from sglang_tpu.platform import TpuOOTPlatform
from sglang_tpu.tpu_platform import TpuSRTPlatform

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

_PLATFORMS = (TpuSRTPlatform, TpuOOTPlatform)


class TestMxint8PoolConfigurator(CustomTestCase):
    def _cls(self, platform_cls, kv_dtype, draft_dtype=None, default=None):
        kvc = SimpleNamespace(kv_cache_dtype_str=kv_dtype)
        with get_context().override_server_args(
            speculative_draft_kv_cache_dtype=draft_dtype
        ):
            return platform_cls().get_pool_configurator_cls(
                kvc, default=default or DefaultPoolConfigurator
            )

    def test_other_formats_keep_the_in_tree_class(self):
        for platform_cls in _PLATFORMS:
            for kv_dtype, draft_dtype in (("auto", None), ("bf16", "fp8_e4m3")):
                with self.subTest(platform=platform_cls.__name__, kv=kv_dtype):
                    self.assertIsNone(self._cls(platform_cls, kv_dtype, draft_dtype))

    def test_mxint8_target_or_draft_gets_the_pricing_subclass(self):
        for platform_cls in _PLATFORMS:
            for default in (DefaultPoolConfigurator, HybridSWAPoolConfigurator):
                for kv_dtype, draft_dtype in (("mxint8", None), ("bf16", "mxint8")):
                    with self.subTest(
                        platform=platform_cls.__name__,
                        default=default.__name__,
                        kv=kv_dtype,
                        draft=draft_dtype,
                    ):
                        cls = self._cls(platform_cls, kv_dtype, draft_dtype, default)
                        self.assertTrue(issubclass(cls, default))
                        # One class per in-tree configurator.
                        self.assertIs(
                            cls, self._cls(platform_cls, kv_dtype, draft_dtype, default)
                        )
                        pricing = object.__new__(cls)
                        self.assertEqual(
                            pricing.mxint8_bytes_per_token(
                                4, 64, 128, group_size=32, layout="merged"
                            ),
                            cache_bytes_per_token(4, 64, 128, group_size=32),
                        )


class TestHiCacheRadixCacheFactory(CustomTestCase):
    def _factory(self, platform_cls, io_backend, **shape):
        enter_override(
            self, get_context().override_server_args(hicache_io_backend=io_backend)
        )
        ctx = SimpleNamespace(
            **{"is_hybrid_ssm": False, "is_hybrid_swa": False, "is_dsa": False, **shape}
        )
        return platform_cls().get_hicache_radix_cache_factory(ctx)

    def test_torch_tpu_on_full_attention_builds_hiradix_cache(self):
        for platform_cls in _PLATFORMS:
            with self.subTest(platform=platform_cls.__name__):
                self.assertIs(
                    self._factory(platform_cls, "torch_tpu"), create_hiradix_cache
                )

    def test_other_models_and_io_backends_keep_the_unified_tree(self):
        for platform_cls in _PLATFORMS:
            for io_backend, shape in (
                ("torch_tpu", {"is_hybrid_swa": True}),
                ("torch_tpu", {"is_hybrid_ssm": True}),
                ("torch_tpu", {"is_dsa": True}),
                ("raiden", {}),
                ("kernel", {}),
            ):
                with self.subTest(
                    platform=platform_cls.__name__, io=io_backend, **shape
                ):
                    self.assertIsNone(self._factory(platform_cls, io_backend, **shape))

    def test_factory_builds_the_cache_and_registers_its_counter(self):
        ctx = SimpleNamespace(params=MagicMock(), server_args=MagicMock())
        ctx.tp_worker = MagicMock()
        with patch("sglang_tpu.hiradix_cache.HiRadixCache") as hiradix:
            cache = create_hiradix_cache(ctx)
        hiradix.assert_called_once_with(params=ctx.params, server_args=ctx.server_args)
        self.assertIs(cache, hiradix.return_value)
        ctx.tp_worker.register_hicache_layer_transfer_counter.assert_called_once_with(
            cache.cache_controller.layer_done_counter
        )


if __name__ == "__main__":
    unittest.main()
