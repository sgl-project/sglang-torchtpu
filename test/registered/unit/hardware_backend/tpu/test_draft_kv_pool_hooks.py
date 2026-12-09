"""CPU contracts for the draft KV pool hooks: a DFlash-family draft on its own
attention backend gets that backend's pool, and the target reserves its padded
bytes per token."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.configs.model_config import AttentionArch
from sglang.srt.model_executor.pool_configurator import (
    HybridSWAPoolConfigurator,
    SWARequestCapPoolConfigurator,
)
from sglang.srt.plugins.hook_registry import HookType
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.hooks import HOOKS
from sglang_tpu.hooks.draft_kv_pool import (
    draft_cell_size_per_token,
    draft_mha_pool_class,
    price_all_swa_dflash_draft_kv,
)

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestDraftKvPoolHook(CustomTestCase):
    def test_draft_runner_takes_its_backend_pool(self):
        original = MagicMock(return_value="platform pool")
        draft = SimpleNamespace(
            is_draft_worker=True,
            speculative_draft_attention_backend="pallas_tpu_rpa_v3",
        )
        with patch(
            "sglang_tpu.tpu_platform._mha_kv_pool_cls", return_value="rpa pool"
        ) as pool_cls:
            self.assertEqual(draft_mha_pool_class(original, draft), "rpa pool")
        pool_cls.assert_called_once_with("pallas_tpu_rpa_v3")
        original.assert_not_called()

    def test_target_and_unresolved_draft_keep_platform_pool(self):
        for runner in (
            SimpleNamespace(
                is_draft_worker=False,
                speculative_draft_attention_backend="pallas_tpu_rpa_v3",
            ),
            SimpleNamespace(
                is_draft_worker=True, speculative_draft_attention_backend=None
            ),
        ):
            with self.subTest(runner=runner):
                original = MagicMock(return_value="platform pool")
                self.assertEqual(
                    draft_mha_pool_class(original, runner), "platform pool"
                )
                original.assert_called_once_with(runner)


class TestDraftCellSizeHook(CustomTestCase):
    @staticmethod
    def _config(num_kv_heads=2, head_dim=64):
        return SimpleNamespace(
            get_num_kv_heads=lambda tp_size: num_kv_heads,
            head_dim=head_dim,
            v_head_dim=head_dim,
        )

    def _cell_size(self, backend, config, layers=5, dtype=torch.bfloat16):
        def generic(
            *, draft_model_config, draft_num_layers, draft_kv_cache_dtype, tp_size
        ):
            heads = draft_model_config.get_num_kv_heads(tp_size)
            dims = draft_model_config.head_dim + draft_model_config.v_head_dim
            return (
                heads
                * dims
                * draft_num_layers
                * torch._utils._element_size(draft_kv_cache_dtype)
            )

        spec = SimpleNamespace(speculative_draft_attention_backend=backend)
        with patch("sglang.srt.runtime_context.get_spec", return_value=spec):
            return draft_cell_size_per_token(
                generic,
                draft_model_config=config,
                draft_num_layers=layers,
                draft_kv_cache_dtype=dtype,
                tp_size=8,
            )

    def test_fused_pool_reserves_padded_head_dim(self):
        # head_dim 64 pads to one 128-lane slot shared by K and V: 2x the generic bytes.
        self.assertEqual(
            self._cell_size("pallas_tpu_rpa_v3", self._config()),
            2 * 2 * 128 * 5 * 2,
        )

    def test_unpadded_geometry_matches_generic(self):
        self.assertEqual(
            self._cell_size("pallas_tpu_rpa_v3", self._config(head_dim=128)),
            2 * 256 * 5 * 2,
        )

    def test_non_fused_or_unresolved_backend_keeps_generic(self):
        for backend in (None, "pallas_tpu_flash"):
            with self.subTest(backend=backend):
                self.assertEqual(
                    self._cell_size(backend, self._config()), 2 * 128 * 5 * 2
                )


class TestPriceAllSwaDflashDraftKvHook(CustomTestCase):
    """All-SWA DFlash drafts are priced per SWA token on HybridSWAPoolConfigurator."""

    _RATIO = 0.0625
    _PAGE_SIZE = 128
    _DRAFT_CELL_SIZE = 2560

    @staticmethod
    def _make_kvc(
        *,
        full_layers=tuple(range(10)),
        swa_layers=tuple(range(10, 40)),
        draft_cell_size=2560,
        draft_model_config=None,
        has_draft_model_config=True,
        is_draft_worker=False,
        is_dflash_family=True,
    ):
        model_config = SimpleNamespace(
            attention_arch=AttentionArch.MHA,
            head_dim=64,
            v_head_dim=64,
            swa_head_dim=64,
            swa_v_head_dim=64,
            get_num_kv_heads=lambda tp, dcp=1: 2 * dcp,
            get_swa_num_kv_heads=lambda tp, dcp=1: 2 * dcp,
            hf_config=SimpleNamespace(),
            hf_text_config=SimpleNamespace(),
        )
        spec_aux_fields = dict(
            eagle_draft_num_layers=None,
            eagle_draft_swa_num_layers=None,
            dflash_draft_num_layers=5 if draft_cell_size else None,
        )
        if has_draft_model_config:
            spec_aux_fields["draft_model_config"] = draft_model_config
        return SimpleNamespace(
            kv_cache_dtype_str="fp8_e4m3",
            kv_cache_dtype=torch.float8_e4m3fn,
            model_config=model_config,
            layer_info=SimpleNamespace(
                full_attention_layer_ids=list(full_layers),
                swa_attention_layer_ids=list(swa_layers),
            ),
            sliding_window_size=2047,
            page_size=128,
            pool_page_size=128,
            attn_dp_size=1,
            pp_size=1,
            pp_group=SimpleNamespace(is_last_rank=True),
            is_draft_worker=is_draft_worker,
            speculative_draft_attention_backend="pallas_tpu_rpa_v3",
            spec_algorithm=SimpleNamespace(
                is_eagle=lambda: False,
                is_standalone=lambda: False,
                is_dflash_family=lambda: is_dflash_family,
            ),
            spec_aux_config=SimpleNamespace(**spec_aux_fields),
            dflash_draft_cell_size_per_token=draft_cell_size,
            dflash_draft_loc_space_scale=1,
            fused_entry_bytes=lambda _kind: None,
            target_window_sub_pool=lambda: None,
        )

    @staticmethod
    def _all_swa_draft_mc():
        return SimpleNamespace(
            is_hybrid_swa=True,
            full_attention_layer_ids=[],
            swa_attention_layer_ids=[0, 1, 2, 3, 4],
        )

    def _build(
        self,
        kvc,
        *,
        cls=HybridSWAPoolConfigurator,
        with_hook=True,
        enable_unified_memory=False,
    ):
        orig_init = HybridSWAPoolConfigurator.__init__

        def hooked_init(self_cfg, kvc_arg, *args, **kwargs):
            res = orig_init(self_cfg, kvc_arg, *args, **kwargs)
            return price_all_swa_dflash_draft_kv(
                res, self_cfg, kvc_arg, *args, **kwargs
            )

        init_patch = (
            patch.object(HybridSWAPoolConfigurator, "__init__", hooked_init)
            if with_hook
            else patch.object(HybridSWAPoolConfigurator, "__init__", orig_init)
        )
        platform = SimpleNamespace(
            dcp_shards_every_kv_pool=lambda: False,
            get_mha_kv_bytes_per_token=lambda **_: None,
        )
        with (
            patch(
                "sglang.srt.model_executor.pool_configurator.current_platform",
                platform,
            ),
            get_context().override_server_args(
                tp_size=8,
                pp_size=1,
                swa_full_tokens_ratio=self._RATIO,
                chunked_prefill_size=4096,
                disable_overlap_schedule=False,
                max_running_requests=8,
                page_size=self._PAGE_SIZE,
                enable_unified_memory=enable_unified_memory,
                disable_radix_cache=cls is SWARequestCapPoolConfigurator,
                disaggregation_mode="null",
                speculative_num_draft_tokens=8,
                speculative_dflash_draft_kv_ring=False,
                speculative_draft_kv_cache_dtype=None,
            ),
            get_parallel().override(
                tp_size=8, attn_tp_size=8, attn_dcp_size=1, pp_size=1
            ),
            init_patch,
        ):
            cfg = cls(kvc)
            pool_cfg = cfg.calculate_pool_sizes(4 << 30, self._PAGE_SIZE)
        return cfg, pool_cfg

    def test_hook_is_registered_after_hybrid_swa_init(self):
        self.assertIn(
            (
                "sglang.srt.model_executor.pool_configurator."
                "HybridSWAPoolConfigurator.__init__",
                price_all_swa_dflash_draft_kv,
                HookType.AFTER,
            ),
            HOOKS,
        )

    def test_all_swa_dflash_draft_is_priced_per_swa_token(self):
        for cls in (HybridSWAPoolConfigurator, SWARequestCapPoolConfigurator):
            with self.subTest(configurator=cls.__name__):
                kvc = self._make_kvc(
                    draft_cell_size=self._DRAFT_CELL_SIZE,
                    draft_model_config=self._all_swa_draft_mc(),
                )
                base_cfg, base_pool = self._build(kvc, cls=cls, with_hook=False)
                hooked_cfg, hooked_pool = self._build(kvc, cls=cls, with_hook=True)

                self.assertEqual(base_cfg._draft_cell_size, self._DRAFT_CELL_SIZE)
                self.assertEqual(base_cfg._draft_swa_cell_size, 0)

                self.assertEqual(hooked_cfg._draft_cell_size, 0)
                self.assertEqual(hooked_cfg._draft_swa_cell_size, self._DRAFT_CELL_SIZE)
                self.assertFalse(hooked_cfg._draft_follows_swa)
                self.assertFalse(hooked_pool.dflash_draft_follows_swa)
                self.assertAlmostEqual(
                    base_cfg._cell_size - hooked_cfg._cell_size,
                    self._DRAFT_CELL_SIZE * (1.0 - self._RATIO),
                )
                self.assertGreater(
                    hooked_pool.full_max_total_num_tokens,
                    base_pool.full_max_total_num_tokens,
                )

    def test_non_all_swa_drafts_are_unchanged(self):
        cases = (
            (
                "mixed_full_and_swa",
                dict(
                    draft_model_config=SimpleNamespace(
                        is_hybrid_swa=True,
                        full_attention_layer_ids=[0],
                        swa_attention_layer_ids=[1, 2, 3, 4],
                    )
                ),
            ),
            (
                "non_swa_draft",
                dict(
                    draft_model_config=SimpleNamespace(
                        is_hybrid_swa=False,
                        full_attention_layer_ids=None,
                        swa_attention_layer_ids=None,
                    )
                ),
            ),
            ("missing_draft_config_attr", dict(has_draft_model_config=False)),
            ("none_draft_config", dict(draft_model_config=None)),
            (
                "draft_worker",
                dict(draft_model_config=self._all_swa_draft_mc(), is_draft_worker=True),
            ),
            (
                "non_dflash_algo",
                dict(
                    draft_model_config=self._all_swa_draft_mc(), is_dflash_family=False
                ),
            ),
            (
                "zero_draft_cell_size",
                dict(draft_model_config=self._all_swa_draft_mc(), draft_cell_size=0),
            ),
        )
        for name, kwargs in cases:
            with self.subTest(case=name):
                kvc = self._make_kvc(**kwargs)
                base_cfg, _ = self._build(kvc, with_hook=False)
                hooked_cfg, _ = self._build(kvc, with_hook=True)
                self.assertEqual(hooked_cfg._draft_cell_size, base_cfg._draft_cell_size)
                self.assertEqual(hooked_cfg._draft_swa_cell_size, 0)
                self.assertEqual(hooked_cfg._cell_size, base_cfg._cell_size)
                self.assertFalse(hooked_cfg._draft_follows_swa)

    def test_all_swa_target_and_unified_memory_are_unchanged(self):
        all_swa_target_kvc = self._make_kvc(
            full_layers=(),
            swa_layers=tuple(range(16)),
            draft_model_config=self._all_swa_draft_mc(),
        )
        base_cfg, _ = self._build(all_swa_target_kvc, with_hook=False)
        hooked_cfg, _ = self._build(all_swa_target_kvc, with_hook=True)
        self.assertEqual(hooked_cfg._draft_cell_size, self._DRAFT_CELL_SIZE)
        self.assertEqual(hooked_cfg._draft_swa_cell_size, 0)
        self.assertEqual(hooked_cfg._cell_size, base_cfg._cell_size)

        unified_kvc = self._make_kvc(draft_model_config=self._all_swa_draft_mc())
        base_u, _ = self._build(
            unified_kvc, with_hook=False, enable_unified_memory=True
        )
        hooked_u, _ = self._build(
            unified_kvc, with_hook=True, enable_unified_memory=True
        )
        self.assertEqual(hooked_u._draft_cell_size, self._DRAFT_CELL_SIZE)
        self.assertEqual(hooked_u._draft_swa_cell_size, 0)
        self.assertEqual(hooked_u._cell_size, base_u._cell_size)


if __name__ == "__main__":
    unittest.main()
