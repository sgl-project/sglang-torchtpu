"""K3_PROGRAM's pools through sglang's KV cache configurator on the TPU
platform: the unified pools stand in for the MLA (and DSA) pool, the KDA state
pool binds to them, and the tree checkpoints and matches through both."""

import contextlib
import unittest
from array import array
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.mem_cache import kv_cache_configurator as kcc
from sglang.srt.mem_cache import memory_pool
from sglang.srt.mem_cache.memory_pool import MLATokenToKVPool
from sglang.test.ci.ci_register import register_tpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu import tpu_platform
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.hooks import k3_program as hooks
from sglang_tpu.k3_programs import sglang_pools
from sglang_tpu.k3_programs.kimi_k3.layout import KDA, MLA

# Needs jax (sglang_pools imports the programs' pool layout), which the CPU
# runners do not install; test_k3_programs_nightly.py runs it in the TPU nightly.
register_tpu_ci(
    est_time=30,
    suite="nightly-tpu-4-v7",
    nightly=True,
    disabled="runs in the TPU nightly through test_k3_programs_nightly.py",
)

PAGE = 8192  # one logical block in bf16: 32 ranks x 256 tokens


def _hooked_resolve():
    """KVCacheConfigurator._resolve_kv_pool_class as the registered AROUND
    hook wraps it."""
    resolve = kcc.KVCacheConfigurator._resolve_kv_pool_class

    def hooked(self, **kwargs):
        return hooks.k3_program_pool_class(resolve, self, **kwargs)

    return hooked


class TestPoolClassResolution(CustomTestCase):
    def _configurator(self):
        configurator = kcc.KVCacheConfigurator.__new__(kcc.KVCacheConfigurator)
        configurator.kv_cache_dtype_str = "auto"
        return configurator

    def test_the_unified_pools_stand_in_only_under_k3_program(self):
        platform = mock.MagicMock()
        platform.get_kv_pool_cls.side_effect = lambda *, kind: {
            "mla": sglang_pools.K3UnifiedKVPool
        }.get(kind)
        resolve = _hooked_resolve()
        configurator = self._configurator()
        with mock.patch.object(kcc, "current_platform", platform):
            with mock.patch.object(hooks, "k3_program_active", return_value=True):
                self.assertIs(
                    resolve(configurator, kind="mla", default=MLATokenToKVPool),
                    sglang_pools.K3UnifiedKVPool,
                )
                # Kinds the platform leaves to sglang keep sglang's default.
                self.assertIs(
                    resolve(configurator, kind="dsa", default=object),
                    object,
                )
            # Any other algorithm: sglang's subclass check.
            with mock.patch.object(hooks, "k3_program_active", return_value=False):
                with self.assertRaisesRegex(TypeError, "subclass of MLATokenToKVPool"):
                    resolve(configurator, kind="mla", default=MLATokenToKVPool)


class TestK3PoolsThroughTheConfigurator(CustomTestCase):
    """The colocated K3_PROGRAM layout: hybrid KDA + MLA (Kimi-K3.1: + DSA
    index keys), the TPU platform's classes, a page per logical block."""

    def setUp(self):
        self.platform = tpu_platform.TpuSRTPlatform()
        exec_ = SimpleNamespace(
            kernel=SimpleNamespace(
                attention_backend="pallas_tpu_mla", enable_fp4_indexer=False
            ),
            features=SimpleNamespace(enable_memory_saver=False),
            mamba=SimpleNamespace(enable_int8_mamba_checkpoint=False),
        )
        parallel = SimpleNamespace(attn_tp_size=32, attn_dcp_size=1)
        self.patches = [
            mock.patch.object(kcc, "current_platform", self.platform),
            mock.patch.object(memory_pool, "current_platform", self.platform),
            mock.patch.object(tpu_platform, "_k3_program_selected", return_value=True),
            mock.patch.object(hooks, "k3_program_active", return_value=True),
            mock.patch(
                "sglang.srt.runtime_context.get_model",
                return_value=SimpleNamespace(kv_cache_dtype="auto"),
            ),
            mock.patch(
                "sglang.srt.runtime_context.get_schedule",
                return_value=SimpleNamespace(max_mamba_cache_size=4),
            ),
            mock.patch("sglang.srt.runtime_context.get_exec", return_value=exec_),
            mock.patch.object(kcc, "get_exec", return_value=exec_),
            mock.patch.object(
                kcc, "get_schedule", return_value=SimpleNamespace(page_size=PAGE)
            ),
            mock.patch.object(
                kcc,
                "get_model",
                return_value=SimpleNamespace(
                    kv_cache_dtype="auto", qsa_indexer_dtype="auto"
                ),
            ),
            mock.patch.object(kcc, "get_parallel", return_value=parallel),
            mock.patch(
                "sglang.srt.runtime_context.get_parallel", return_value=parallel
            ),
            mock.patch.object(
                kcc,
                "get_spec",
                return_value=SimpleNamespace(speculative_algorithm="K3_PROGRAM"),
            ),
            mock.patch.object(
                kcc,
                "get_memory",
                return_value=SimpleNamespace(
                    enable_page_major_kv_layout=False,
                    enable_unified_memory=False,
                    enable_hisparse=False,
                ),
            ),
            mock.patch.object(
                kcc,
                "get_disagg",
                return_value=SimpleNamespace(disaggregation_mode="null"),
            ),
            mock.patch.object(kcc, "is_minimax_sparse", return_value=False),
            mock.patch.object(kcc, "is_unlimited_ocr_v2", return_value=False),
            mock.patch.object(kcc, "get_dsa_index_kpool", return_value=1),
            mock.patch.object(kcc, "get_dsa_index_head_dim", return_value=128),
            mock.patch.object(kcc, "get_dsa_index_kpool_compress", return_value=1),
            mock.patch.object(kcc, "calculate_mla_kv_cache_dim", return_value=576),
            mock.patch.object(kcc, "dsa_layer_skips_topk", return_value=False),
            tpu_envs.SGLANG_TPU_K3_PROGRAM_PREFIX_TAILS.override(2),
        ]
        stack = contextlib.ExitStack()
        for patch in self.patches:
            stack.enter_context(patch)
        self.addCleanup(stack.close)
        self.addCleanup(setattr, sglang_pools, "_pending_state_pool", None)

    def _req_pool(self):
        from sglang.srt.mem_cache.memory_pool import HybridReqToTokenPool

        cache_params = SimpleNamespace(
            dtype=SimpleNamespace(conv=torch.bfloat16, temporal=torch.float32),
            shape=SimpleNamespace(),
        )
        return HybridReqToTokenPool(
            size=4,
            mamba_size=4,
            mamba_spec_state_size=4,
            max_context_len=4 * PAGE,
            device="cpu",
            enable_memory_saver=False,
            cache_params=cache_params,
            mamba_layer_ids=list(KDA),
            enable_mamba_extra_buffer=True,
        )

    def _configurator(self, dsa):
        class Configurator(kcc.KVCacheConfigurator):
            pool_page_size = PAGE
            loc_space_scale = 1

        configurator = Configurator.__new__(Configurator)
        configurator.is_draft_worker = False
        configurator.kv_cache_dtype = torch.bfloat16
        configurator.kv_cache_dtype_str = "auto"
        configurator.use_mla_backend = True
        configurator.is_hybrid_swa = False
        configurator.mambaish_config = SimpleNamespace(
            full_attention_layer_ids=list(MLA)
        )
        configurator.device = "cpu"
        configurator.model_config = SimpleNamespace(
            hf_config=SimpleNamespace(),
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            head_dim=192,
            get_num_kv_heads=lambda *args: 1,
        )
        configurator.layer_info = SimpleNamespace(
            start_layer=0, end_layer=93, num_effective_layers=93
        )
        configurator.page_size = PAGE
        configurator.modelslim_cache_layout = None
        configurator.post_capture_kv_active = False
        return configurator

    def _build(self, dsa, *, hooked=True):
        sizes = SimpleNamespace(
            max_total_num_tokens=4 * PAGE,
            full_max_total_num_tokens=4 * PAGE,
            swa_max_total_num_tokens=4 * PAGE,
        )
        req_pool = self._req_pool()
        configurator = self._configurator(dsa)
        with (
            mock.patch.object(kcc, "is_deepseek_dsa", return_value=dsa),
            mock.patch.object(kcc, "is_kimi_k31", return_value=dsa),
            mock.patch.object(
                kcc.KVCacheConfigurator,
                "_resolve_kv_pool_class",
                _hooked_resolve()
                if hooked
                else kcc.KVCacheConfigurator._resolve_kv_pool_class,
            ),
        ):
            pool = configurator._build_token_to_kv_pool(
                sizes=sizes,
                is_dsa_model=dsa,
                is_compressed_kv_model=False,
                req_to_token_pool=req_pool,
                state=req_pool.state,
            )
            allocator = configurator._build_token_to_kv_pool_allocator(
                sizes=sizes,
                token_to_kv_pool=pool,
                is_compressed_kv_model=False,
                req_to_token_pool=req_pool,
                token_to_kv_pool_allocator=None,
            )
        # As KVCacheConfigurator.init_memory_pool binds them.
        req_pool.state.bind_routes(pool.layer_router)
        allocator.state = req_pool.state
        return req_pool, pool, allocator

    def test_the_resolution_check_rejects_the_stand_in(self):
        with self.assertRaisesRegex(TypeError, "K3UnifiedKVPool"):
            self._build(dsa=True, hooked=False)

    def test_the_unified_pools_build_bind_and_hold_state(self):
        from sglang.srt.mem_cache.kv.plan import TREE_STATE
        from sglang.srt.mem_cache.static_kv_storage import kv_storage_of

        for dsa in (True, False):
            with self.subTest(dsa=dsa):
                req_pool, pool, allocator = self._build(dsa)
                self.assertIsInstance(pool, memory_pool.HybridLinearKVPool)
                full = pool.full_kv_pool
                self.assertIsInstance(full, sglang_pools.K3UnifiedKVPool)
                self.assertIs(full.state_pool, req_pool.mamba_pool)
                self.assertEqual(len(full.index_pools), len(MLA) if dsa else 0)
                self.assertEqual(allocator.alloc(PAGE).numel(), PAGE)
                storage = kv_storage_of(req_pool, allocator)
                sub_pool = storage.tree_sub_pool("MAMBA", family=TREE_STATE)
                slots = storage.take_state_slots(sub_pool, 2)
                storage.copy_state(sub_pool, slots[:1], slots[1:2])
                storage.free_state_slots(sub_pool, slots)
                sglang_pools._pending_state_pool = None

    def test_a_finished_turn_checkpoints_and_the_next_turn_resumes(self):
        from sglang.srt.managers.schedule_batch import Req
        from sglang.srt.mem_cache.cache_init_params import CacheInitParams
        from sglang.srt.mem_cache.common import match_kv_cache
        from sglang.srt.mem_cache.static_kv_storage import acquire_rows
        from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
        from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
        from sglang.srt.sampling.sampling_params import SamplingParams
        from sglang.srt.server_args import (
            ServerArgs,
            set_global_server_args_for_scheduler,
        )
        from sglang.test.mem_cache_utils import finish_req
        from sglang.test.tree_slots import tree_slots_of

        req_pool, pool, allocator = self._build(dsa=True)
        server_args = ServerArgs(model_path="dummy", page_size=PAGE)
        server_args._mamba_cache_chunk_size = PAGE
        set_global_server_args_for_scheduler(server_args)
        cache = UnifiedRadixCache(
            params=CacheInitParams(
                req_to_token_pool=req_pool,
                token_to_kv_pool_allocator=allocator,
                page_size=PAGE,
                disable=False,
                tree_slots=tree_slots_of(
                    (ComponentType.FULL, ComponentType.MAMBA), window=None
                ),
                enable_mamba_extra_buffer=True,
            )
        )

        def new_req(rid, length):
            req = Req(
                rid=rid,
                origin_input_text="",
                origin_input_ids=array("q", range(1, length + 1)),
                sampling_params=SamplingParams(temperature=0, max_new_tokens=1),
            )
            acquire_rows(req_pool, req_pool.state, [req])
            req.output_ids = array("q")
            req.lock = None
            req.extra_key = None
            return req

        length = 2 * PAGE + 100
        turn = new_req("turn-1", length)
        turn.kv.kv_committed_len = turn.kv.kv_allocated_len = length
        turn.kv.cache_protected_len = 0
        kv = allocator.alloc(3 * PAGE)
        req_pool.write((turn.kv.req_pool_idx, slice(0, 3 * PAGE)), kv)
        # The prefill tracked the KDA state at its last full page.
        turn.kv.mamba_last_track_seqlen = 2 * PAGE
        turn.last_node = cache.root_node_handle()
        finish_req(cache, turn, length)

        nxt = new_req("turn-2", length + 50)
        match_kv_cache(nxt, cache, nxt.origin_input_ids, cow_mamba=True)
        self.assertEqual(
            cache.prefix_device_indices(nxt).tolist(), kv[: 2 * PAGE].tolist()
        )
        # The checkpoint's state is copied into the next turn's own slot.
        self.assertIsNotNone(getattr(nxt.kv, "mamba_cow_src_index", None))


if __name__ == "__main__":
    unittest.main()
