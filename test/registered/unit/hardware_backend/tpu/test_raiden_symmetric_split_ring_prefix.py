"""Unit tests for symmetric TP8->TP8 Raiden pull with split MLA, raw ring, and decode prefix cache."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.srt.configs.mamba_utils import KimiLinearCacheParams, KimiLinearStateShape
from sglang.srt.disaggregation.base.conn import KVArgs, KVPoll, StateType
from sglang.srt.disaggregation.common.conn import CommonKVManager
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.mem_cache.memory_pool import HybridLinearKVPool
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.srt.server_args import ServerArgs
from sglang_tpu import kv_pool
from sglang_tpu.disaggregation.raiden import raw_ring_hooks
from sglang_tpu.disaggregation.raiden.common import (
    PORTS_PER_RANK,
    RING_PORT_OFFSET,
    get_raiden_kv_caches,
)
from sglang_tpu.disaggregation.raiden.conn import RaidenKVManager
from sglang_tpu.disaggregation.raiden.sender import RaidenKVSender
from sglang_tpu.kv_pool import TpuSplitMLATokenToKVPool
from sglang_tpu.mamba_pool import TpuMambaPool
from sglang_tpu.tpu_platform import _validate_kpool_raw_ring, _validate_mla_kv_shards

PAGE_TOKENS = 128
NUM_PAGES = 16
RING_SLOTS = 4
RING_PAGES = 3
TP = 8
DSA_LAYERS = [3, 7]
KDA_LAYERS = [0, 1, 2, 4, 5, 6]


def _make_hybrid_split_pool(*, rank: int, ring: bool, seed: int):
    gen = torch.Generator().manual_seed(seed)
    with (
        patch.object(kv_pool, "kpool_raw_ring_pages", return_value=RING_PAGES if ring else 0),
        patch.object(kv_pool, "mla_kv_shards", return_value=TP),
        patch.object(kv_pool, "mla_kv_shard_role", return_value=rank),
        patch.object(kv_pool, "index_kv_shards", return_value=TP),
    ):
        target = TpuSplitMLATokenToKVPool(
            size=NUM_PAGES * PAGE_TOKENS,
            page_size=PAGE_TOKENS,
            dtype=torch.float8_e4m3fn,
            kv_lora_rank=512,
            qk_rope_head_dim=0,
            layer_num=len(DSA_LAYERS),
            device="cpu",
            enable_memory_saver=False,
            index_head_dim=128,
            index_key_layers=[True] * len(DSA_LAYERS),
            index_kpool=4,
        )
        draft = TpuSplitMLATokenToKVPool(
            size=NUM_PAGES * PAGE_TOKENS,
            page_size=PAGE_TOKENS,
            dtype=torch.float8_e4m3fn,
            kv_lora_rank=512,
            qk_rope_head_dim=0,
            layer_num=1,
            device="cpu",
            enable_memory_saver=False,
            index_head_dim=128,
            index_key_layers=[True],
            index_kpool=4,
        )
    if ring:
        target.attach_raw_ring(RING_SLOTS)
        draft.attach_raw_ring(RING_SLOTS)

    for p in (target, draft):
        for buf in (*p.nope_buffer, *p.index_key_buffer, *p.kpool_raw_buffer):
            if buf is not None:
                buf.view(torch.uint8).random_(0, 256, generator=gen)

    shape = KimiLinearStateShape.create(
        tp_world_size=TP, num_heads=16, head_dim=8, conv_kernel_size=4
    )
    mamba = TpuMambaPool(
        size=4,
        spec_state_size=4,
        cache_params=KimiLinearCacheParams(shape=shape, layers=KDA_LAYERS),
        mamba_layer_ids=KDA_LAYERS,
        device="cpu",
    )

    hybrid = object.__new__(HybridLinearKVPool)
    hybrid.full_kv_pool = target
    hybrid.mamba_pool = mamba
    hybrid.full_attention_layer_id_mapping = {
        layer: dense for dense, layer in enumerate(DSA_LAYERS)
    }
    hybrid.use_dsa = True
    groups = get_raiden_kv_caches(hybrid, draft_pool=draft)
    for t in groups.state:
        t.view(torch.uint8).random_(0, 256, generator=gen)
    return hybrid, draft, groups


class _FakeTransferEngine:
    """In-memory stand-in for tpu_sync KVCacheManager that copies pages byte-for-byte."""

    registry: dict[str, "_FakeTransferEngine"] = {}

    def __init__(self, *, kv_caches, local_control_port, max_blocks, num_slots, **kwargs):
        # Verify tpu-sync's invariant: every tensor in one engine has identical block count.
        block_counts = {int(t.shape[0]) for t in kv_caches}
        assert len(block_counts) == 1, f"heterogeneous block counts in one engine: {block_counts}"
        self.kv_caches = list(kv_caches)
        self.max_blocks = max_blocks
        self.num_slots = num_slots
        self.endpoint = f"127.0.0.1:{local_control_port}"
        self.reads: dict[tuple[str, int], list[int]] = {}
        self.sent: list[SimpleNamespace] = []
        self.received: list[SimpleNamespace] = []
        self.registry[self.endpoint] = self

    def register_read(self, req_id: str, uuid: int, block_ids: list[int]) -> bool:
        assert len(block_ids) <= self.max_blocks
        self.reads[(req_id, int(uuid))] = list(block_ids)
        return True

    def start_read(
        self,
        req_id: str,
        uuid: int,
        endpoint: str,
        remote: list[int],
        local: list[int],
    ) -> None:
        peer = self.registry[endpoint]
        registered = peer.reads[(req_id, int(uuid))]
        assert list(remote) == registered, (req_id, remote, registered)
        assert len(remote) == len(local) <= self.max_blocks
        assert len(self.kv_caches) == len(peer.kv_caches)
        for dst_buf, src_buf in zip(self.kv_caches, peer.kv_caches, strict=True):
            assert dst_buf.shape[1:] == src_buf.shape[1:]
            for s, d in zip(remote, local, strict=True):
                dst_buf[d].copy_(src_buf[s])
        peer.sent.append(SimpleNamespace(req_id=req_id, completed_ns=1_000_000))
        self.received.append(SimpleNamespace(req_id=req_id, completed_ns=1_000_000))

    def poll_stats_with_details(self):
        sent, self.sent = self.sent, []
        recv, self.received = self.received, []
        return SimpleNamespace(sent=sent, received=recv, failed=[])


def _make_manager(mode: DisaggregationMode, rank: int, base_port: int, *, ring: bool, seed: int):
    hybrid, draft, groups = _make_hybrid_split_pool(rank=rank, ring=ring, seed=seed)
    aux_buf = torch.zeros(16, dtype=torch.uint8)
    if mode == DisaggregationMode.PREFILL:
        aux_buf.copy_(torch.arange(16, dtype=torch.uint8) + 1)

    kv_args = KVArgs()
    kv_args.engine_rank = rank
    kv_args.kv_data_ptrs = []
    kv_args.kv_data_lens = []
    kv_args.kv_item_lens = []
    kv_args.kv_cache_dtype_str = "fp8_e4m3"
    kv_args.aux_data_ptrs = [aux_buf.data_ptr()]
    kv_args.aux_data_lens = [aux_buf.nbytes]
    kv_args.aux_item_lens = [aux_buf.nbytes]
    kv_args.ib_device = ""
    kv_args.gpu_id = 0
    kv_args.kv_head_num = 1
    kv_args.total_kv_head_num = TP
    kv_args.page_size = PAGE_TOKENS
    kv_args.prefill_pp_size = 1
    kv_args.prefill_attn_cp_size = 1
    kv_args.prefill_start_layer = 0
    kv_args.pp_rank = 0
    kv_args.system_dp_rank = 0
    kv_args.preferred_port = base_port + PORTS_PER_RANK * rank + 9
    kv_args.state_type = StateType.MAMBA
    kv_args.state_types = [StateType.MAMBA]
    kv_args.state_data_ptrs = []
    kv_args.state_data_lens = []
    kv_args.state_item_lens = []

    server_args = ServerArgs(
        model_path="dummy",
        tp_size=TP,
        disaggregation_mode="prefill" if mode == DisaggregationMode.PREFILL else "decode",
        disaggregation_bootstrap_port=8998,
        disaggregation_transfer_backend="raiden",
        context_length=NUM_PAGES * PAGE_TOKENS,
        page_size=PAGE_TOKENS,
    )

    def fake_start_engine(mgr, *, kv_caches, port, max_blocks, num_slots, staging_layers=None):
        eng = _FakeTransferEngine(
            kv_caches=kv_caches,
            local_control_port=port,
            max_blocks=max_blocks,
            num_slots=num_slots,
        )
        return eng.endpoint, eng

    with (
        patch.object(RaidenKVManager, "register_to_bootstrap", lambda self: None),
        patch.object(RaidenKVManager, "_start_engine", fake_start_engine),
        patch.dict("os.environ", {"SGLANG_RAIDEN_KV_PORT": str(base_port)}),
    ):
        mgr = RaidenKVManager(
            kv_args,
            mode,
            server_args,
            is_mla_backend=True,
        )
        mgr.set_kv_caches(groups)
    # Sync peer parallel metadata directly (normally populated via bootstrap HTTP)
    mgr.prefill_tp_size = TP
    mgr.prefill_dp_size = 1
    mgr.prefill_pp_size = 1
    mgr.prefill_attn_cp_size = 1
    mgr.prefill_enable_dp_attention = False
    return mgr, hybrid, draft, groups, aux_buf


def _wire_in_memory(prefill_mgr: RaidenKVManager, decode_mgr: RaidenKVManager):
    endpoints = {
        f"tcp://{prefill_mgr.local_ip}:{prefill_mgr.rank_port}": prefill_mgr,
        f"tcp://{decode_mgr.local_ip}:{decode_mgr.rank_port}": decode_mgr,
    }

    def make_send(src):
        def _send(endpoint: str, parts: list[bytes], is_ipv6: bool = False):
            dst = endpoints[endpoint]
            tag = parts[0]
            dst._message_handlers[tag](parts)

        return _send

    prefill_mgr._send_multipart_locked = make_send(prefill_mgr)
    decode_mgr._send_multipart_locked = make_send(decode_mgr)


@pytest.mark.parametrize(
    "prefix_pages,extra_reserved_decode_page",
    [
        (0, False),  # cold turn: transfer all 6 pages + state + raw_ring
        (4, False),  # partial decode cache hit: transfer 2 suffix pages + state + raw_ring
        (4, True),   # partial hit + extra reserved decode page (exact page boundary prompt!)
        (6, False),  # 100% paged KV hit on decode: 0 KV pages transferred, state + raw_ring still move!
    ],
)
def test_symmetric_tp8_split_ring_and_decode_prefix_cache(
    prefix_pages: int, extra_reserved_decode_page: bool
):
    _FakeTransferEngine.registry.clear()
    rank = 3
    override = get_context().override_server_args(
        host="127.0.0.1",
        disaggregation_bootstrap_port=8998,
        page_size=PAGE_TOKENS,
        tp_size=TP,
        dp_size=1,
        ep_size=1,
        enable_dp_attention=False,
    )
    override.install()
    parallel_ctx = get_parallel().override(
        tp_size=TP,
        attn_tp_size=TP,
        attn_tp_rank=rank,
        attn_cp_size=1,
        attn_cp_rank=0,
        attn_dcp_size=1,
        attn_dcp_rank=0,
        attn_dp_size=1,
        attn_dp_rank=0,
        dp_size=1,
        pp_size=1,
        pp_group=None,
        dist_init_addr=None,
        enable_dsa_cache_layer_split=False,
    )
    parallel_ctx.__enter__()
    try:
        _run_symmetric_tp8_case(rank, prefix_pages, extra_reserved_decode_page)
    finally:
        parallel_ctx.__exit__(None, None, None)
        override.restore()


def _run_symmetric_tp8_case(
    rank: int, prefix_pages: int, extra_reserved_decode_page: bool
):
    p_mgr, p_hybrid, p_draft, p_groups, p_aux = _make_manager(
        DisaggregationMode.PREFILL, rank, 41000, ring=True, seed=101
    )
    d_mgr, d_hybrid, d_draft, d_groups, d_aux = _make_manager(
        DisaggregationMode.DECODE, rank, 42000, ring=True, seed=202
    )
    _wire_in_memory(p_mgr, d_mgr)

    assert RING_PORT_OFFSET == 8 and PORTS_PER_RANK == 10
    assert p_mgr._ring_engine is not None and d_mgr._ring_engine is not None
    assert ":shards=" in p_mgr.kv_layout and ":ring=1" in p_mgr.kv_layout
    assert p_mgr.kv_layout == d_mgr.kv_layout

    room = 77700 + prefix_pages * 10 + int(extra_reserved_decode_page)
    all_src_pages = [2, 4, 6, 8, 10, 12]  # 6 prompt pages
    suffix_src_pages = all_src_pages[prefix_pages:]
    suffix_dst_pages = [1, 3, 5, 7, 9, 11][prefix_pages:]
    local_blocks = list(suffix_dst_pages) + ([14] if extra_reserved_decode_page else [])

    # Snapshot sentinel on reserved page 14 to verify it is NOT overwritten
    reserved_before = d_hybrid.full_kv_pool.nope_buffer[0][14].clone()
    p_ring_page = p_hybrid.full_kv_pool.raw_ring_page(req_slot=1, token=6 * PAGE_TOKENS - 5)
    d_ring_page = d_hybrid.full_kv_pool.raw_ring_page(req_slot=2, token=6 * PAGE_TOKENS - 5)
    p_state_slot, d_state_slot = 1, 2

    bootstrap_infos = [{"rank_ip": p_mgr.local_ip, "rank_port": p_mgr.rank_port}]
    d_mgr.register_decode_request(
        room,
        local_blocks,
        [],
        0,
        bootstrap_infos,
        local_state_rows=[d_groups.committed_state_row(d_state_slot)],
        raw_ring_page=d_ring_page,
        decode_prefix_len=prefix_pages * PAGE_TOKENS,
    )

    sender = RaidenKVSender(p_mgr, f"{p_mgr.local_ip}:8998", room)
    assert p_mgr.finish_bootstrap_if_decode_requested(room)
    popped_prefix = sender.pop_decode_prefix_len()
    assert popped_prefix == prefix_pages * PAGE_TOKENS

    sender.init(len(suffix_src_pages), aux_index=0)
    sender.raw_ring_page = p_ring_page
    assert sender.should_send_kv_chunk(len(suffix_src_pages), last_chunk=True)
    sender.send(
        kv_indices=suffix_src_pages,
        state_indices=[[p_state_slot]],
    )

    # Drain & drive decode pull to completion
    for _ in range(5):
        d_mgr.maybe_start_pull(room)
        p_mgr._drain_engine()
        d_mgr._drain_engine()

    assert d_mgr.is_recv_done(room)
    assert p_mgr.is_send_done(room)
    assert torch.equal(d_aux, p_aux)

    # Verify suffix pages moved byte-for-byte on both target and draft paged buffers
    for dst_pool, src_pool in (
        (d_hybrid.full_kv_pool, p_hybrid.full_kv_pool),
        (d_draft, p_draft),
    ):
        for dst_buf, src_buf in zip(
            (*dst_pool.nope_buffer, *dst_pool.index_key_buffer),
            (*src_pool.nope_buffer, *src_pool.index_key_buffer),
            strict=True,
        ):
            for s, d in zip(suffix_src_pages, suffix_dst_pages, strict=True):
                assert torch.equal(dst_buf[d].view(torch.uint8), src_buf[s].view(torch.uint8))
        # Verify open-pool raw ring page moved on BOTH target and draft!
        for dst_ring, src_ring in zip(
            dst_pool.kpool_raw_buffer, src_pool.kpool_raw_buffer, strict=True
        ):
            assert torch.equal(
                dst_ring[d_ring_page].view(torch.uint8),
                src_ring[p_ring_page].view(torch.uint8),
            )

    if extra_reserved_decode_page:
        assert torch.equal(
            d_hybrid.full_kv_pool.nope_buffer[0][14].view(torch.uint8),
            reserved_before.view(torch.uint8),
        )

    # Verify KDA conv & ssm state moved
    p_row = p_groups.committed_state_row(p_state_slot)
    d_row = d_groups.committed_state_row(d_state_slot)
    for dst_s, src_s in zip(d_groups.state, p_groups.state, strict=True):
        assert torch.equal(dst_s[d_row].view(torch.uint8), src_s[p_row].view(torch.uint8))

    p_mgr.clear_room(room)
    d_mgr.clear_room(room)
    for m in (p_mgr, d_mgr):
        for sock in list(getattr(m, "_socket_cache", {}).values()):
            sock.close(linger=0)


def test_raw_ring_hooks_set_prefill_and_decode_ring_page():
    split = TpuSplitMLATokenToKVPool.__new__(TpuSplitMLATokenToKVPool)
    split.page_size, split.raw_ring_pages_cnt = PAGE_TOKENS, RING_PAGES

    # Decode hook
    queue = SimpleNamespace(token_to_kv_pool=split)
    decode_req = SimpleNamespace(
        kv_receiver=SimpleNamespace(raw_ring_page=None),
        req=SimpleNamespace(kv=SimpleNamespace(req_pool_idx=2), origin_input_ids=[1] * 140, output_ids=[]),
    )
    raw_ring_hooks._send_kv_metadata(
        lambda *a, **k: None, queue, decode_req, [1], PAGE_TOKENS, receive_rows=(64, 140)
    )
    assert decode_req.kv_receiver.raw_ring_page == split.raw_ring_page(2, 139)

    # Prefill hook (Scheduler exposes token_to_kv_pool_allocator.get_kvcache(), not token_to_kv_pool)
    sched = SimpleNamespace(
        token_to_kv_pool_allocator=SimpleNamespace(get_kvcache=lambda: split)
    )
    req = SimpleNamespace(
        disagg_kv_sender=SimpleNamespace(raw_ring_page=None),
        kv=SimpleNamespace(req_pool_idx=3),
        extend_end=140,
        origin_input_ids=[1] * 140,
    )
    raw_ring_hooks._send_kv_chunk(lambda *a, **k: None, sched, req, last_chunk=False)
    assert req.disagg_kv_sender.raw_ring_page is None
    raw_ring_hooks._send_kv_chunk(lambda *a, **k: None, sched, req, last_chunk=True)
    assert req.disagg_kv_sender.raw_ring_page == split.raw_ring_page(3, 139)


def test_platform_validators_accept_raiden_symmetric_shards_and_raw_ring():
    from sglang_tpu.envs import envs as tpu_envs

    hf_cfg = SimpleNamespace(index_kpool=4, kv_lora_rank=512, qk_rope_head_dim=0)
    for mode in ("prefill", "decode"):
        cfg = SimpleNamespace(
            tp_size=8,
            dp_size=1,
            enable_dp_attention=False,
            attn_cp_size=1,
            attn_dp_size=1,
            pp_size=1,
            page_size=128,
            disaggregation_mode=mode,
            disaggregation_transfer_backend="raiden",
            enable_prefill_cp=False,
            use_spmd_compile=False,
            hicache_storage_backend=None,
            chunked_prefill_size=4096,
        )
        with (
            tpu_envs.SGLANG_TPU_DSA_MLA_KV_SHARDS.override(8),
            tpu_envs.SGLANG_TPU_DSA_INDEX_KV_SHARD.override(True),
            tpu_envs.SGLANG_TPU_DSA_KPOOL_RAW_RING.override(True),
            tpu_envs.SGLANG_RAIDEN_PIPELINE_TRANSFER.override(False),
        ):
            _validate_mla_kv_shards(cfg, hf_cfg)
            _validate_kpool_raw_ring(cfg)
