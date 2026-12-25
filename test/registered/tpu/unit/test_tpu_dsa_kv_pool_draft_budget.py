# SPDX-License-Identifier: Apache-2.0
"""The TPU split DSA pool budget charges the EAGLE / MTP draft's layers only on
the runner whose stage builds the draft: every runner when pp_size == 1, else
the last PP stage. An earlier stage charging them would shrink its pool, and
the PP stages agree on the smallest token count. A DFLASH / DSPARK draft's KV
per target token is charged as DefaultPoolConfigurator charges it: the hook
recounts the cell size, and dropping that charge oversizes the target pool."""

from sglang.test.ci.ci_register import register_tpu_ci

register_tpu_ci(est_time=5, suite="stage-a-test-tpu-unit", chips=1)

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.test.test_utils import CustomTestCase

# Bytes per token of one GLM-5.3-Flash indexer layer: latent 512 + index key 64
# + raw key|gate 512.
_LAYER_BYTES = 1088
# The Kimi-K3.1 DFlash draft at TP32: 5 MLA layers served as MHA, each token 3
# heads x (K, V) x 256 padded lanes x bf16 in the fused pool (71% on top of the
# target's 24 x 896 bytes).
_DFLASH_LAYERS, _DFLASH_BYTES = 5, 5 * 3 * 2 * 256 * 2


def _kvc(*, pp_size, is_last_rank, is_draft_worker=False, draft_layers=1, dflash=None):
    """An EAGLE runner, or with dflash=(layers, bytes/token) a DFLASH one."""
    dflash_layers, dflash_bytes = dflash or (None, None)
    return SimpleNamespace(
        model_config=SimpleNamespace(hf_config=object()),
        kv_cache_dtype_str="auto",
        is_draft_worker=is_draft_worker,
        loc_space_scale=1,
        use_mla_backend=True,
        spec_aux_config=SimpleNamespace(
            eagle_draft_num_layers=None if dflash else draft_layers,
            dflash_draft_num_layers=dflash_layers,
        ),
        spec_algorithm=SimpleNamespace(
            is_eagle=lambda: not dflash,
            is_standalone=lambda: False,
            is_dflash_family=lambda: bool(dflash),
        ),
        dflash_draft_cell_size_per_token=dflash_bytes,
        dflash_draft_loc_space_scale=1,
        speculative_draft_attention_backend="pallas_tpu_rpa_v3",
        pp_size=pp_size,
        pp_group=SimpleNamespace(is_last_rank=is_last_rank),
    )


def _cell_size(kvc, *, owned_layers=(3, 5), draft_kv_ring=False) -> int:
    from sglang_tpu.hooks import dsa_kv_pool
    from sglang_tpu.kv_pool import TpuSplitMLATokenToKVPool

    def layer_bytes(kvc, *, layer_ids, all_index_layers, index_dcp=None):
        del kvc, all_index_layers, index_dcp
        return _LAYER_BYTES * len(list(layer_ids))

    configurator = SimpleNamespace(_cell_size=0)
    platform = SimpleNamespace(get_dsa_kv_pool_cls=lambda: TpuSplitMLATokenToKVPool)
    from sglang.srt.runtime_context import get_context, get_parallel

    with (
        get_context().override_server_args(
            speculative_dflash_draft_kv_ring=draft_kv_ring
        ),
        get_parallel().override(attn_dcp_size=1),
        patch("sglang.srt.configs.model_config.is_deepseek_dsa", return_value=True),
        patch("sglang.srt.platforms.current_platform", platform),
        patch.object(dsa_kv_pool, "_split_pool_bytes", side_effect=layer_bytes),
        patch.object(
            dsa_kv_pool, "_attention_layer_ids", return_value=list(owned_layers)
        ),
    ):
        dsa_kv_pool.size_tpu_dsa_kv_pool(None, configurator, kvc)
    return configurator._cell_size


class TestDraftLayersChargedOnTheDraftStage(CustomTestCase):
    def test_single_stage_charges_the_draft(self):
        kvc = _kvc(pp_size=1, is_last_rank=True)
        self.assertEqual(_cell_size(kvc), 3 * _LAYER_BYTES)

    def test_pp_stage_before_the_last_does_not_charge_the_draft(self):
        # GLM-5.3-Flash PP8 prefill: a stage with two indexer layers was charged
        # three, so every stage got 2/3 of the tokens it could hold.
        kvc = _kvc(pp_size=8, is_last_rank=False)
        self.assertEqual(_cell_size(kvc), 2 * _LAYER_BYTES)

    def test_last_pp_stage_charges_the_draft(self):
        kvc = _kvc(pp_size=8, is_last_rank=True)
        self.assertEqual(_cell_size(kvc, owned_layers=(77,)), 2 * _LAYER_BYTES)

    def test_draft_runner_counts_its_own_layers_only(self):
        kvc = _kvc(pp_size=8, is_last_rank=True, is_draft_worker=True)
        self.assertEqual(_cell_size(kvc, owned_layers=(0,)), _LAYER_BYTES)

    def test_without_draft_layers_nothing_is_added(self):
        kvc = _kvc(pp_size=1, is_last_rank=True, draft_layers=0)
        self.assertEqual(_cell_size(kvc), 2 * _LAYER_BYTES)


class TestDflashDraftKvCharged(CustomTestCase):
    def test_target_keeps_the_draft_charge(self):
        kvc = _kvc(pp_size=1, is_last_rank=True, dflash=(_DFLASH_LAYERS, _DFLASH_BYTES))
        self.assertEqual(_cell_size(kvc), 2 * _LAYER_BYTES + _DFLASH_BYTES)

    def test_unresolved_draft_bytes_scale_by_layers(self):
        # As the configurator: (target layers + draft layers) / target layers.
        kvc = _kvc(pp_size=1, is_last_rank=True, dflash=(_DFLASH_LAYERS, None))
        self.assertEqual(_cell_size(kvc), (2 + _DFLASH_LAYERS) * _LAYER_BYTES)

    def test_no_charge_where_no_draft_pool_is_per_token(self):
        dflash = (_DFLASH_LAYERS, _DFLASH_BYTES)
        early = _kvc(pp_size=2, is_last_rank=False, dflash=dflash)
        draft = _kvc(pp_size=1, is_last_rank=True, is_draft_worker=True, dflash=dflash)
        target = _kvc(pp_size=1, is_last_rank=True, dflash=dflash)
        self.assertEqual(_cell_size(early), 2 * _LAYER_BYTES)
        self.assertEqual(_cell_size(draft), 2 * _LAYER_BYTES)
        # A draft KV ring is charged as a fixed pool instead.
        self.assertEqual(_cell_size(target, draft_kv_ring=True), 2 * _LAYER_BYTES)


if __name__ == "__main__":
    unittest.main()
