"""A hybrid sliding-window pool over TPU MHA pools registers with its PD peer.

Runs the registration a prefill and a decode server do at startup, on real
pools, so a core read of a pool attribute the TPU pools lack fails here.
"""

import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from sglang.srt.disaggregation.base.conn import KVArgs, StateType
from sglang.srt.disaggregation.decode import DecodePreallocQueue
from sglang.srt.disaggregation.prefill import PrefillBootstrapQueue
from sglang.srt.disaggregation.utils import KVClassType, TransferBackend
from sglang.srt.mem_cache.allocator import swa
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.mem_cache.static_kv_storage import kv_storage_of
from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang_tpu.kv_pool import (
    TpuBlockMajorMHATokenToKVPool,
    TpuFlywheelKVPool,
    TpuFusedMHATokenToKVPool,
    TpuSeqAlongLaneKVPool,
)

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

PAGE_SIZE = 4
NUM_TOKENS = 32
SLIDING_WINDOW = 8
FULL_LAYERS = [1, 3]
SWA_LAYERS = [0, 2]
POOL_GEOMETRY = dict(
    page_size=PAGE_SIZE, dtype=torch.bfloat16, head_num=1, head_dim=128, device="cpu"
)


class _KVManager:
    """Stands in for the transfer backend's manager, which needs a device."""

    def __init__(self, kv_args, *_args):
        self.kv_args = kv_args


def _kv_class(_backend, class_type):
    return KVArgs if class_type == KVClassType.KVARGS else _KVManager


@pytest.fixture(autouse=True)
def _sublane_tile_without_a_chip():
    # The lane layout rounds head_dim to the chip's sublane tile; any width builds it.
    with patch(
        "sglang_tpu.kv_pool._seq_along_lane_head_dim",
        side_effect=lambda *, head_dim, kv_packing: head_dim,
    ):
        yield


def _swa_pool(pool_cls) -> SWAKVPool:
    return SWAKVPool(
        size=NUM_TOKENS,
        size_swa=NUM_TOKENS,
        swa_attention_layer_ids=SWA_LAYERS,
        full_attention_layer_ids=FULL_LAYERS,
        token_to_kv_pool_class=pool_cls,
        **POOL_GEOMETRY,
    )


def _draft_pool(pool_cls):
    """A speculative draft's plain pool, addressed by the target's page ids."""
    return pool_cls(
        size=NUM_TOKENS, layer_num=1, enable_memory_saver=False, **POOL_GEOMETRY
    )


def _pd_queue(queue_cls, *, pool: SWAKVPool, draft):
    """The queue with what its KV manager setup reads; its constructor needs a
    running scheduler."""
    req_to_token_pool = ReqToTokenPool(
        size=4, max_context_len=NUM_TOKENS, device="cpu", enable_memory_saver=False
    )
    allocator = swa.SWATokenToKVPoolAllocator(
        size=NUM_TOKENS,
        size_swa=NUM_TOKENS,
        page_size=PAGE_SIZE,
        dtype=torch.bfloat16,
        device="cpu",
        kvcache=pool,
        need_sort=False,
    )
    kv_storage_of(req_to_token_pool, allocator).bind_window_retention(
        SLIDING_WINDOW, None
    )
    queue = queue_cls.__new__(queue_cls)
    queue.transfer_backend = TransferBackend.RAIDEN
    queue.tp_rank = 0
    queue.pp_rank = 0
    queue.token_to_kv_pool = pool
    queue.draft_token_to_kv_pool = draft
    queue.draft_kv_ring = None
    queue.req_to_token_pool = req_to_token_pool
    queue.token_to_kv_pool_allocator = allocator
    queue.metadata_buffers = SimpleNamespace(
        get_buf_infos=Mock(return_value=([], [], []))
    )
    queue.is_mla_backend = False
    queue.enable_staging = False
    queue.scheduler = SimpleNamespace(
        tp_worker=SimpleNamespace(
            model_runner=SimpleNamespace(kv_cache_dtype_str="bfloat16")
        ),
        model_config=SimpleNamespace(
            num_hidden_layers=len(FULL_LAYERS) + len(SWA_LAYERS),
            get_total_num_kv_heads=Mock(return_value=1),
            hf_text_config=SimpleNamespace(),
        ),
        req_to_token_pool=req_to_token_pool,
        token_to_kv_pool_allocator=allocator,
        enable_hisparse=False,
        sliding_window_size=SLIDING_WINDOW,
        rust_server=None,
        server_args=SimpleNamespace(),
    )
    return queue


@pytest.mark.parametrize("with_draft", [False, True])
@pytest.mark.parametrize("queue_cls", [PrefillBootstrapQueue, DecodePreallocQueue])
@pytest.mark.parametrize(
    "pool_cls",
    [
        TpuFusedMHATokenToKVPool,
        TpuFlywheelKVPool,
        TpuSeqAlongLaneKVPool,
        TpuBlockMajorMHATokenToKVPool,
    ],
)
def test_swa_pool_registers_its_window_state(pool_cls, queue_cls, with_draft):
    """A PD server of a sliding-window model gets through KV registration: core
    reads only what the TPU MHA pools carry, and is not told their pages are NHD."""
    pool = _swa_pool(pool_cls)
    draft = _draft_pool(pool_cls) if with_draft else None
    queue = _pd_queue(queue_cls, pool=pool, draft=draft)
    module = queue_cls.__module__
    with (
        patch(
            f"{module}.get_parallel",
            return_value=SimpleNamespace(attn_tp_size=1, dp_rank=0),
        ),
        patch(f"{module}.get_kv_class", side_effect=_kv_class),
        # Registration reads the spec, disagg and device config; publish defaults.
        get_context().override_server_args(),
    ):
        kv_args = queue._init_kv_manager().kv_args

    kv_infos = pool.full_kv_pool.get_contiguous_buf_infos()
    if draft is not None:
        kv_infos = tuple(
            target + extra
            for target, extra in zip(kv_infos, draft.get_contiguous_buf_infos())
        )
    assert (
        kv_args.kv_data_ptrs,
        kv_args.kv_data_lens,
        kv_args.kv_item_lens,
    ) == kv_infos
    assert kv_args.state_types == [StateType.SWA]
    window_ptrs, window_lens, window_item_lens = (
        pool.swa_kv_pool.get_contiguous_buf_infos()
    )
    assert kv_args.state_data_ptrs == [window_ptrs]
    assert kv_args.state_data_lens == [window_lens]
    assert kv_args.state_item_lens == [window_item_lens]
    # "nhd" promises separate K and V buffers; core's head-sliced transfer and
    # host receive would then read these fused pages as such.
    assert kv_args.swa_kv_cache_layout != "nhd"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
