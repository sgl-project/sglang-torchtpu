# SPDX-License-Identifier: Apache-2.0
"""CPU contracts for Ling CSA's hybrid pool and its TPU memory budget."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from parameterized import parameterized

from sglang.srt.configs.bailing_hybrid import BailingHybridConfig
from sglang.srt.mem_cache import memory_pool
from sglang.srt.runtime_context import get_context
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.dflash_utils import dflash_draft_cell_size_per_token
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.hooks.draft_kv_pool import draft_cell_size_per_token
from sglang_tpu.hooks.dsa_kv_pool import size_tpu_dsa_kv_pool
from sglang_tpu.tpu_platform import TpuSRTPlatform, _validate_dsa

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _ling_config():
    return BailingHybridConfig(
        architectures=["BailingMoeV3ForCausalLM"],
        num_hidden_layers=72,
        layer_group_size=8,
        short_conv_kernel_size=4,
        index_compress_ratio=4,
        index_head_dim=128,
        index_n_heads=32,
        index_topk=2048,
    )


class TestLingCSAPool(CustomTestCase):
    @parameterized.expand(
        [
            ("zero_page", {"page_size": 0}, "--page-size"),
            ("incomplete_row", {"page_size": 24}, "--page-size"),
            ("incomplete_tile", {"page_size": 48}, "--page-size"),
            ("bf16", {"kv_cache_dtype": "bfloat16"}, "fp8_e4m3"),
            ("dense", {"decode_attention_backend": "pallas_tpu_mla"}, "mla_sparse"),
        ]
    )
    def test_rejects_incompatible_split_pool(self, _, overrides, message):
        args = ServerArgs(
            model_path="dummy", attention_backend="pallas_tpu_mla_sparse", **overrides
        )
        with self.assertRaisesRegex(ValueError, message):
            _validate_dsa(args, _ling_config())

    @parameterized.expand(
        [
            ("paged", False, False, False),
            ("raw_ring", True, False, False),
            ("both_rings", True, True, False),
            ("profiled_draft_ring", True, True, True),
        ]
    )
    def test_budget_matches_hybrid_allocations(self, _, raw_ring, draft_ring, profiled):
        hf = _ling_config()
        page_size = 128
        tokens = 2 * page_size
        platform = TpuSRTPlatform()
        with (
            get_context().override_server_args(
                attention_backend="pallas_tpu_mla_sparse",
                kv_cache_dtype="fp8_e4m3",
                page_size=page_size,
                chunked_prefill_size=256,
                max_running_requests=6,
                speculative_dflash_draft_kv_ring=profiled,
                speculative_num_draft_tokens=6,
                speculative_draft_attention_backend="pallas_tpu_rpa_v3",
            ) as args,
            tpu_envs.SGLANG_TPU_DFLASH_DRAFT_KV_RING.override(draft_ring),
            tpu_envs.SGLANG_TPU_DSA_KPOOL_RAW_RING.override(raw_ring),
            patch.object(memory_pool, "current_platform", platform),
            patch("sglang.srt.platforms.current_platform", platform),
        ):
            _validate_dsa(args, hf)
            pool = memory_pool.HybridLinearKVPool(
                size=tokens,
                dtype=torch.float8_e4m3fn,
                page_size=page_size,
                head_num=1,
                head_dim=576,
                full_attention_layer_ids=hf.full_attention_layer_ids,
                device="cpu",
                mamba_pool=None,
                use_mla=True,
                kv_lora_rank=512,
                qk_rope_head_dim=64,
                use_dsa=True,
                index_head_dim=hf.index_head_dim,
                kv_cache_dim=576,
                index_kpool=hf.index_kpool,
            )
            # Three requests per worker plus padding; global layer 71 maps to
            # the ninth (not the 72nd) MLA slot. Page 0 is padding too.
            split = pool.full_kv_pool
            split.attach_raw_ring(4)
            self.assertIs(pool.get_index_key_cache(71), split.index_key_buffer[8])
            self.assertEqual(pool.get_index_key_cache(71).shape, (3, 8, 4, 256))
            self.assertEqual(
                pool.get_kpool_raw_cache(71).shape, (16 if raw_ring else 3, 128, 256)
            )
            # The TPU draft hook charges the expanded MLA draft as RPA:
            # four local heads at TP16, with K and V both padded to 256.
            draft = SimpleNamespace(
                hf_config=SimpleNamespace(sliding_window=2049),
                head_dim=192,
                v_head_dim=128,
                get_num_kv_heads=lambda tp_size: 64 // tp_size,
            )
            draft_cell = draft_cell_size_per_token(
                dflash_draft_cell_size_per_token,
                draft_model_config=draft,
                draft_num_layers=3,
                draft_kv_cache_dtype=torch.float8_e4m3fn,
                tp_size=16,
            )
            self.assertEqual(draft_cell, 6144)
            kvc = SimpleNamespace(
                model_config=SimpleNamespace(hf_config=hf),
                layer_info=SimpleNamespace(start_layer=0, end_layer=72),
                is_draft_worker=False,
                kv_cache_dtype_str="fp8_e4m3",
                pool_page_size=page_size,
                attn_dp_size=2,
                pp_size=1,
                spec_algorithm=SpeculativeAlgorithm.DSPARK,
                spec_aux_config=SimpleNamespace(
                    eagle_draft_num_layers=None,
                    draft_model_config=draft,
                ),
                speculative_draft_attention_backend="pallas_tpu_rpa_v3",
                dflash_draft_cell_size_per_token=draft_cell,
                dflash_draft_loc_space_scale=1,
            )
            scratch = 1024
            budget = SimpleNamespace(_fixed_overhead_bytes=scratch)
            size_tpu_dsa_kv_pool(None, budget, kvc)
            # At width 6 the 2049-token window needs 17 pages plus one
            # alignment page per request. The ring itself has one trash page;
            # the pool allocates one more padding page in either layout.
            draft_rows = (4 * 18 + 1) * page_size if draft_ring else tokens
            draft_bytes = 0 if profiled else (draft_rows + page_size) * draft_cell
            target_cell = 9 * (512 + 128 + 64 + (0 if raw_ring else 512))
            self.assertEqual(
                budget._cell_size, target_cell + (0 if draft_ring else draft_cell)
            )
            self.assertEqual(
                budget._fixed_overhead_bytes + tokens * budget._cell_size,
                scratch + pool.get_kv_size_bytes() + draft_bytes,
            )


if __name__ == "__main__":
    unittest.main()
