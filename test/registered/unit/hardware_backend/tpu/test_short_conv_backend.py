# SPDX-License-Identifier: Apache-2.0
"""ShortConv request-to-state mapping and graph metadata lifecycle."""

import importlib.util
import subprocess
import sys
import unittest
from types import SimpleNamespace

import torch

from sglang.srt.layers.attention.base_attn_backend import AttentionBackend
from sglang.srt.layers.attention.hybrid_linear_attn_backend import (
    ShortConvHybridAttnBackend,
)
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpace
from sglang.srt.mem_cache.kv.router import KVLayerRouter
from sglang.srt.mem_cache.kv.state_storage import StateStorage
from sglang.srt.mem_cache.memory_pool import HybridReqToTokenPool
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci, register_tpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.attention_short_conv import TpuShortConvAttnBackend
from sglang_tpu.compilation.hybrid_linear_direct_compile import (
    bind_traced_attention_metadata,
    traced_attention_metadata,
)
from sglang_tpu.mamba_pool import TpuMambaPool, TpuPerLayerState

register_cpu_ci(est_time=5, suite="base-a-test-cpu")
register_tpu_ci(
    est_time=30,
    suite="stage-a-test-tpu-unit",
    chips=1,
    labels=["singlehost", "lfm2", "short-conv"],
)


def _backend(device="cpu"):
    backend = TpuShortConvAttnBackend.__new__(TpuShortConvAttnBackend)
    # A stale mapping on padding row 0 must never expose physical slot 4.
    pool = HybridReqToTokenPool.__new__(HybridReqToTokenPool)
    pool.req_index_to_mamba_index_mapping = torch.tensor([4, 2, 1, 3], device=device)
    virtual_to_physical = torch.tensor([0, 3, 1, 2, 4, -1], device=device)
    backend._state_ids = IdSpace(
        key=(pool.state_sub_pool, id(pool)),
        write=lambda slots: virtual_to_physical[slots].to(torch.int32),
        read_v2p=virtual_to_physical,
        table=virtual_to_physical,
    )

    # Model layers 4 and 9 map to local state layers 1 and 0, respectively.
    state_pool = TpuMambaPool.__new__(TpuMambaPool)
    state_pool.mamba_cache = TpuPerLayerState(
        conv=[[torch.full((5, 2, 1, 128), v, device=device) for v in (0.0, 100.0)]],
        temporal=[torch.empty((5, 1, 0, 128), device=device) for _ in range(2)],
    )
    pool.state = StateStorage(
        sub_pool=pool.state_sub_pool,
        pool=state_pool,
        slots=None,
        layer_map={4: 1, 9: 0},
        short_conv_pool=SimpleNamespace(enabled=False),
        ngram_pool=SimpleNamespace(enabled=False),
    )
    kv_pool = SimpleNamespace(start_layer=4, layer_transfer_counter=None)
    kv_pool.layer_router = KVLayerRouter.from_layer_maps(kv_pool, ())
    pool.state.bind_routes(kv_pool.layer_router)
    backend.token_to_kv_pool = kv_pool
    backend.req_to_token_pool = pool
    backend._metadata = None
    backend._decode_query_start_loc = {}
    return backend


class TestShortConvBackend(CustomTestCase):
    def test_no_buffer_cow_copies_shortconv_state(self):
        """Radix COW must copy the conv-only LFM2 state row."""
        source = torch.arange(4 * 2 * 1 * 3, dtype=torch.float32).reshape(4, 2, 1, 3)
        state = TpuPerLayerState(
            conv=[[source.clone()]],
            temporal=[torch.empty((4, 1, 0, 3), dtype=torch.float32)],
        )
        pool = TpuMambaPool.__new__(TpuMambaPool)
        pool.mamba_cache = state

        pool.copy_from(torch.tensor([1]), torch.tensor([3]))

        torch.testing.assert_close(state.conv[0][0][3], source[1])

    def test_padded_prefill_maps_boundaries_and_physical_slots(self):
        backend = _backend()
        batch = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            req_pool_indices=torch.tensor([2, 3, 1, -1, 0]),
            input_ids=torch.zeros(8, dtype=torch.int64),
            extend_seq_lens=torch.tensor([2, 0, 1, 0, 0], dtype=torch.int32),
            extend_prefix_lens=torch.tensor([0, 0, 7, 0, 0]),
            extend_start_loc=torch.tensor([0, 2, 2, 0, 0]),
        )
        backend.init_forward_metadata(batch)
        metadata = backend.conv_state_metadata(9, batch)
        self.assertEqual(metadata.cache_indices.tolist(), [3, 2, 1, 0, 0])
        self.assertEqual(metadata.query_start_loc.tolist(), [0, 2, 2, 3, 3, 3])
        self.assertEqual(
            metadata.has_initial_state.tolist(), [False, False, True, False, False]
        )

    def test_decode_refreshes_slots_within_the_same_batch_bucket(self):
        backend = _backend()
        batch = SimpleNamespace(
            forward_mode=ForwardMode.DECODE,
            req_pool_indices=torch.tensor([2, -1, 1, 0]),
        )
        backend.init_forward_metadata(batch)
        first = backend.traced_metadata()
        batch.req_pool_indices = torch.tensor([1, 2, -1, 0])
        backend.init_forward_metadata_out_graph(batch)
        current = backend.traced_metadata()
        self.assertEqual(first.cache_indices.tolist(), [3, 0, 1, 0])
        self.assertEqual(current.cache_indices.tolist(), [1, 3, 0, 0])
        self.assertEqual(current.query_start_loc.tolist(), [0, 1, 2, 3, 4])

        self.assertIs(
            backend.conv_state_metadata(9, batch).cache_indices, current.cache_indices
        )

    def test_traced_metadata_restores_after_error_and_keeps_layers_separate(self):
        backend = _backend()
        full_backend = AttentionBackend()
        full_backend.req_to_token_pool = backend.req_to_token_pool
        full_backend.token_to_kv_pool = backend.token_to_kv_pool
        hybrid = ShortConvHybridAttnBackend(full_backend, backend, [0])
        batch = SimpleNamespace(
            forward_mode=ForwardMode.DECODE,
            req_pool_indices=torch.tensor([1]),
        )
        backend.init_forward_metadata(batch)
        full_backend.forward_metadata = object()
        captured = traced_attention_metadata(hybrid)
        batch.req_pool_indices = torch.tensor([2])
        backend.init_forward_metadata(batch)
        full_backend.forward_metadata = object()
        current_full = full_backend.forward_metadata
        current = backend.traced_metadata()
        # A direct pool lookup would bypass the router's layer-wise load-back wait.
        waits = []
        kv_pool = backend.token_to_kv_pool
        kv_pool.layer_transfer_counter = SimpleNamespace(wait_until=waits.append)
        kv_pool.layer_router.load_parts_layer_wise()
        other_layer = backend.conv_state_metadata(4, batch).layer_cache.conv[0]
        state = backend.conv_state_metadata(9, batch).layer_cache.conv[0]
        self.assertEqual(waits, [0, 5])
        self.assertIsNot(state, other_layer)
        self.assertIs(
            state, backend.req_to_token_pool.mamba_pool.mamba2_layer_cache(0).conv[0]
        )
        self.assertIs(
            other_layer,
            backend.req_to_token_pool.mamba_pool.mamba2_layer_cache(1).conv[0],
        )

        with self.assertRaisesRegex(RuntimeError, "trace failed"):
            with bind_traced_attention_metadata(hybrid, captured, ForwardMode.DECODE):
                self.assertIs(full_backend.forward_metadata, captured[0])
                metadata = hybrid.conv_state_metadata(9, batch)
                self.assertEqual(metadata.cache_indices.tolist(), [1])
                self.assertIs(metadata.layer_cache.conv[0], state)
                self.assertIs(
                    hybrid.conv_state_metadata(4, batch).layer_cache.conv[0],
                    other_layer,
                )
                raise RuntimeError("trace failed")

        self.assertIs(backend.traced_metadata(), current)
        self.assertIs(full_backend.forward_metadata, current_full)
        self.assertEqual(
            hybrid.conv_state_metadata(9, batch).cache_indices.tolist(), [3]
        )

    def test_speculative_modes_fail_before_mutating_state(self):
        backend = _backend()
        for mode in (ForwardMode.TARGET_VERIFY, ForwardMode.DRAFT_EXTEND_V2):
            with (
                self.subTest(mode=mode),
                self.assertRaisesRegex(NotImplementedError, "speculation"),
            ):
                backend.init_forward_metadata(SimpleNamespace(forward_mode=mode))


def _check_tpu_metadata():
    backend = _backend("tpu")
    batch = SimpleNamespace(
        forward_mode=ForwardMode.EXTEND,
        req_pool_indices=torch.tensor([2, 3, 1, -1, 0], device="tpu"),
        input_ids=torch.zeros(256, dtype=torch.int64, device="tpu"),
        extend_seq_lens=torch.tensor([128, 0, 65, 3, 0], device="tpu"),
        extend_prefix_lens=torch.tensor([0, 7, 9, 0, 0], device="tpu"),
    )
    backend.init_forward_metadata(batch)
    metadata = backend.conv_state_metadata(9, batch)
    for actual, expected in (
        (metadata.cache_indices, [3, 2, 1, 0, 0]),
        (metadata.query_start_loc, [0, 128, 128, 193, 196, 196]),
    ):
        torch.testing.assert_close(
            actual.cpu(), torch.tensor(expected), check_dtype=False
        )
    torch.testing.assert_close(
        metadata.has_initial_state.cpu(),
        torch.tensor([False, True, True, False, False]),
    )
    batch.forward_mode = ForwardMode.DECODE
    batch.req_pool_indices = torch.tensor([1, 2, -1, 0], device="tpu")
    backend.init_forward_metadata_out_graph(batch)
    metadata = backend.conv_state_metadata(4, batch)
    torch.testing.assert_close(
        metadata.cache_indices.cpu(), torch.tensor([1, 3, 0, 0]), check_dtype=False
    )
    torch.testing.assert_close(
        metadata.query_start_loc.cpu(), torch.arange(5), check_dtype=False
    )


@unittest.skipUnless(importlib.util.find_spec("torch_tpu"), "requires torch_tpu")
class TestShortConvBackendTPU(CustomTestCase):
    def test_metadata_with_server_compiler_flags(self):
        # libtpu reads its flags when torch_tpu loads. A fresh process applies
        # the real server overrides first and contains the former SIGABRT.
        code = (
            "from sglang_tpu.env_override import apply_tpu_env_overrides; "
            "apply_tpu_env_overrides(); "
            "import runpy, sys; "
            "runpy.run_path(sys.argv[1])['_check_tpu_metadata']()"
        )
        result = subprocess.run(
            [sys.executable, "-c", code, __file__],
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
