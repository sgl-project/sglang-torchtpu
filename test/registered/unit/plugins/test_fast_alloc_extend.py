# SPDX-License-Identifier: Apache-2.0
"""Parameterized CPU tests for sglang_tpu.hooks.fast_alloc_extend."""

from __future__ import annotations

import pkgutil
from array import array
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from sglang.srt.mem_cache.allocation import alloc_for_extend
from sglang.srt.plugins.hook_registry import HookRegistry
from sglang.test.ci.ci_register import register_cpu_ci
from sglang_tpu import compile_cache
from sglang_tpu.hooks.fast_alloc_extend import (
    fast_alloc_for_extend,
    hook_specs,
    zero_copy_get_fill_ids,
)

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _ForbiddenDevice:
    """Sentinel device that fails loudly if any tensor calls ``.to(batch.device)``."""

    type = "tpu"

    def __repr__(self) -> str:
        return "ForbiddenTpuDevice"


class _FakeReqToTokenPool:
    def __init__(
        self, rows: int = 8, max_ctx: int = 128, *, host_resident: bool = True
    ):
        self.req_to_token = torch.zeros((rows, max_ctx), dtype=torch.int32)
        self.host_resident = host_resident
        self.device = torch.device("cpu")
        self.write_calls: list[tuple[int, slice]] = []
        self.aux_calls: list[tuple[list[int], list[int]]] = []
        self.raise_on_aux = False

    def write(self, indices, values):
        row, col_slice = indices
        self.write_calls.append((int(row), col_slice))
        self.req_to_token[row, col_slice] = values.to(self.req_to_token.dtype)

    def alloc_aux_to_lengths(self, req_pool_indices_cpu, target_seq_lens_cpu):
        self.aux_calls.append(
            (req_pool_indices_cpu.tolist(), target_seq_lens_cpu.tolist())
        )
        if self.raise_on_aux:
            raise RuntimeError("synthetic aux OOM")


class _FakeStorage:
    def __init__(self, next_row: int = 2, relocated_map: dict[int, int] | None = None):
        self._next_row = next_row
        self._relocated = relocated_map or {}
        self.freed: list[torch.Tensor] = []

    def acquire(self, reqs):
        out = []
        for req in reqs:
            if req.kv.holds_kv:
                idx = self._relocated.get(req.kv.req_pool_idx, req.kv.req_pool_idx)
                out.append(idx)
            else:
                idx = self._next_row
                self._next_row += 1
                req.kv.req_pool_idx = idx
                out.append(idx)
        return out

    def free_tokens(self, locs):
        self.freed.append(locs)


def _make_req(
    rid: str,
    *,
    prefix_len: int,
    extend_len: int,
    holds_kv: bool,
    req_pool_idx: int | None = None,
    prefix_slots: torch.Tensor | None = None,
):
    kv = SimpleNamespace(
        holds_kv=holds_kv,
        req_pool_idx=req_pool_idx,
        row_len=prefix_len if holds_kv else 0,
    )

    def set_row_len(n: int):
        kv.row_len = n

    kv.set_row_len = set_row_len
    return SimpleNamespace(
        rid=rid,
        prefix_len=prefix_len,
        extend_len=extend_len,
        extend_end=prefix_len + extend_len,
        kv=kv,
        _prefix_slots=prefix_slots,
    )


def _build_env(
    reqs_spec: list[dict],
    *,
    page_size: int = 16,
    device="cpu",
    relocated_map: dict[int, int] | None = None,
):
    pool = _FakeReqToTokenPool(rows=8, max_ctx=128, host_resident=True)
    reqs = []
    prefix_map = {}
    for spec in reqs_spec:
        plen = spec["prefix_len"]
        elen = spec["extend_len"]
        holds = spec["holds_kv"]
        ridx = spec.get("req_pool_idx")
        pslots = (
            torch.arange(
                spec.get("slot_base", 100),
                spec.get("slot_base", 100) + plen,
                dtype=torch.int64,
            )
            if plen > 0
            else torch.empty((0,), dtype=torch.int64)
        )
        if holds and ridx is not None and plen > 0:
            pool.req_to_token[ridx, :plen] = pslots.to(torch.int32)
        r = _make_req(
            spec["rid"],
            prefix_len=plen,
            extend_len=elen,
            holds_kv=holds,
            req_pool_idx=ridx,
            prefix_slots=pslots,
        )
        reqs.append(r)
        prefix_map[r.rid] = pslots

    handed = []

    class _FakeTreeCache:
        def __init__(self):
            self.page_size = page_size
            self.token_to_kv_pool_allocator = SimpleNamespace(
                page_size=page_size, state=None
            )

        def prefix_device_indices(self, req):
            return prefix_map[req.rid]

        def maybe_hand_to_session(self, req):
            handed.append(req.rid)

    tree_cache = _FakeTreeCache()
    storage = _FakeStorage(next_row=3, relocated_map=relocated_map)
    prefix_lens = [r.prefix_len for r in reqs]
    extend_lens = [r.extend_len for r in reqs]
    seq_lens = [r.prefix_len + r.extend_len for r in reqs]

    batch = SimpleNamespace(
        reqs=reqs,
        device=device,
        input_tensor_device="cpu",
        req_to_token_pool=pool,
        token_to_kv_pool_allocator=tree_cache.token_to_kv_pool_allocator,
        tree_cache=tree_cache,
        hisparse_coordinator=None,
        prefix_lens=prefix_lens,
        extend_lens=extend_lens,
        seq_lens=torch.tensor(seq_lens, dtype=torch.int64),
        seq_lens_cpu=torch.tensor(seq_lens, dtype=torch.int64),
        extend_num_tokens=sum(extend_lens),
        metadata_device=lambda: "cpu",
        is_dllm=lambda: False,
        maybe_evict_swa=lambda: None,
    )
    return batch, pool, storage, handed


def _fake_alloc_paged(
    *,
    tree_cache,
    prefix_lens,
    prefix_lens_cpu,
    seq_lens,
    seq_lens_cpu,
    last_loc,
    extend_num_tokens,
    req_pool_indices,
    batch,
    out_cache_loc_host=None,
):
    # Encode last_loc into allocated slot IDs so any mismatch in last_loc
    # immediately surfaces in out_cache_loc and req_to_token!
    assert prefix_lens.device.type == "cpu"
    assert seq_lens.device.type == "cpu"
    assert last_loc.device.type == "cpu"
    assert req_pool_indices.device.type == "cpu"
    vals = []
    base = 500
    for i in range(len(prefix_lens_cpu)):
        elen = int(seq_lens_cpu[i]) - int(prefix_lens_cpu[i])
        ll = int(last_loc[i].item())
        for k in range(elen):
            vals.append(base + (ll & 0xFFFF) + k)
        base += 100
    t = torch.tensor(vals, dtype=torch.int32)
    if out_cache_loc_host is not None:
        out_cache_loc_host.copy_(t)
        return out_cache_loc_host
    return t


@pytest.mark.parametrize(
    "reqs_spec",
    [
        # Continuing chunked_req alone (aligned and unaligned prefix).
        [
            {
                "rid": "c1",
                "prefix_len": 32,
                "extend_len": 16,
                "holds_kv": True,
                "req_pool_idx": 1,
                "slot_base": 100,
            }
        ],
        [
            {
                "rid": "c2",
                "prefix_len": 25,
                "extend_len": 15,
                "holds_kv": True,
                "req_pool_idx": 0,
                "slot_base": 200,
            }
        ],
        # New warm + cold requests.
        [
            {
                "rid": "n1",
                "prefix_len": 48,
                "extend_len": 12,
                "holds_kv": False,
                "slot_base": 300,
            },
            {
                "rid": "n2",
                "prefix_len": 0,
                "extend_len": 20,
                "holds_kv": False,
                "slot_base": 400,
            },
        ],
        # Mixed continuing chunked_req + warm co-packer + cold co-packer.
        [
            {
                "rid": "chunk",
                "prefix_len": 40,
                "extend_len": 16,
                "holds_kv": True,
                "req_pool_idx": 1,
                "slot_base": 120,
            },
            {
                "rid": "warm",
                "prefix_len": 32,
                "extend_len": 8,
                "holds_kv": False,
                "slot_base": 240,
            },
            {
                "rid": "cold",
                "prefix_len": 0,
                "extend_len": 12,
                "holds_kv": False,
                "slot_base": 360,
            },
        ],
    ],
)
def test_fast_alloc_for_extend_matches_core_and_avoids_device_transfer(reqs_spec):
    ref_batch, ref_pool, ref_storage, ref_handed = _build_env(reqs_spec, device="cpu")
    fast_batch, fast_pool, fast_storage, fast_handed = _build_env(
        reqs_spec, device=_ForbiddenDevice()
    )

    with (
        patch(
            "sglang.srt.mem_cache.allocation.kv_storage_of", return_value=ref_storage
        ),
        patch(
            "sglang.srt.mem_cache.allocation.alloc_req_slots",
            side_effect=lambda s, st, reqs, tc: s.acquire(reqs),
        ),
        patch(
            "sglang.srt.mem_cache.allocation.alloc_paged_token_slots_extend",
            side_effect=_fake_alloc_paged,
        ),
        patch(
            "sglang.srt.mem_cache.allocation.is_cp_sharded_padded", return_value=False
        ),
        patch(
            "sglang.srt.mem_cache.allocation.attention_backends",
            return_value=("pallas_tpu_rpa_v3", "pallas_tpu_rpa_v3"),
        ),
        patch("sglang.srt.mem_cache.allocation.support_triton", return_value=False),
    ):
        ref_out, ref_idx_dev, ref_idx_cpu = alloc_for_extend(ref_batch)

    with (
        patch(
            "sglang_tpu.hooks.fast_alloc_extend.kv_storage_of",
            return_value=fast_storage,
        ),
        patch(
            "sglang.srt.mem_cache.allocation.alloc_req_slots",
            side_effect=lambda s, st, reqs, tc: s.acquire(reqs),
        ),
        patch(
            "sglang.srt.mem_cache.allocation.alloc_paged_token_slots_extend",
            side_effect=_fake_alloc_paged,
        ),
        patch(
            "sglang_tpu.hooks.fast_alloc_extend.is_cp_sharded_padded",
            return_value=False,
        ),
        patch(
            "sglang_tpu.hooks.fast_alloc_extend.attention_backends",
            return_value=("pallas_tpu_rpa_v3", "pallas_tpu_rpa_v3"),
        ),
        patch("sglang_tpu.hooks.fast_alloc_extend.support_triton", return_value=False),
    ):
        # _ForbiddenDevice would raise TypeError on any .to(batch.device) call!
        fast_out, fast_idx_dev, fast_idx_cpu = fast_alloc_for_extend(
            alloc_for_extend, fast_batch
        )

    assert torch.equal(fast_out, ref_out)
    assert torch.equal(fast_idx_dev, ref_idx_dev)
    assert torch.equal(fast_idx_cpu, ref_idx_cpu)
    assert torch.equal(fast_pool.req_to_token, ref_pool.req_to_token)
    assert fast_pool.aux_calls == ref_pool.aux_calls
    assert fast_handed == ref_handed
    assert [r.kv.row_len for r in fast_batch.reqs] == [
        r.kv.row_len for r in ref_batch.reqs
    ]

    # Verify holds_kv prefix rows were NOT redundantly self-copied!
    for spec in reqs_spec:
        if spec["holds_kv"] and spec["prefix_len"] > 0:
            row = spec["req_pool_idx"]
            assert (row, slice(0, spec["prefix_len"])) not in fast_pool.write_calls


def test_fast_alloc_for_extend_relocated_holds_kv_and_aux_rollback():
    reqs_spec = [
        {
            "rid": "reloc",
            "prefix_len": 24,
            "extend_len": 8,
            "holds_kv": True,
            "req_pool_idx": 1,
            "slot_base": 77,
        }
    ]
    batch, pool, storage, _ = _build_env(
        reqs_spec, device=_ForbiddenDevice(), relocated_map={1: 4}
    )
    pool.raise_on_aux = True
    with (
        patch("sglang_tpu.hooks.fast_alloc_extend.kv_storage_of", return_value=storage),
        patch(
            "sglang.srt.mem_cache.allocation.alloc_req_slots",
            side_effect=lambda s, st, reqs, tc: s.acquire(reqs),
        ),
        patch(
            "sglang.srt.mem_cache.allocation.alloc_paged_token_slots_extend",
            side_effect=_fake_alloc_paged,
        ),
        patch(
            "sglang_tpu.hooks.fast_alloc_extend.is_cp_sharded_padded",
            return_value=False,
        ),
        patch(
            "sglang_tpu.hooks.fast_alloc_extend.attention_backends",
            return_value=("pallas_tpu_rpa_v3", "pallas_tpu_rpa_v3"),
        ),
        patch("sglang_tpu.hooks.fast_alloc_extend.support_triton", return_value=False),
        pytest.raises(RuntimeError, match="synthetic aux OOM"),
    ):
        fast_alloc_for_extend(alloc_for_extend, batch)

    # Relocated row copied prefix from row 1 -> row 4 AND rollback freed tokens.
    assert torch.equal(pool.req_to_token[4, :24], pool.req_to_token[1, :24])
    assert len(storage.freed) == 1
    assert storage.freed[0].numel() == 8


@pytest.mark.parametrize(
    "ineligible_reason",
    ["meta_tpu", "input_tpu", "not_host_resident", "dllm", "page_size_1", "hisparse"],
)
def test_fast_alloc_for_extend_falls_back_when_ineligible(ineligible_reason: str):
    reqs_spec = [{"rid": "r0", "prefix_len": 16, "extend_len": 8, "holds_kv": False}]
    batch, pool, _, _ = _build_env(
        reqs_spec,
        page_size=1 if ineligible_reason == "page_size_1" else 16,
    )
    if ineligible_reason == "meta_tpu":
        batch.metadata_device = lambda: "tpu"
    elif ineligible_reason == "input_tpu":
        batch.input_tensor_device = "tpu"
    elif ineligible_reason == "not_host_resident":
        pool.host_resident = False
    elif ineligible_reason == "dllm":
        batch.is_dllm = lambda: True
    elif ineligible_reason == "hisparse":
        batch.hisparse_coordinator = object()

    sentinel = ("orig_called",)
    orig = MagicMock(return_value=sentinel)
    with (
        patch(
            "sglang_tpu.hooks.fast_alloc_extend.is_cp_sharded_padded",
            return_value=False,
        ),
        patch(
            "sglang_tpu.hooks.fast_alloc_extend.attention_backends",
            return_value=("pallas_tpu_rpa_v3", "pallas_tpu_rpa_v3"),
        ),
        patch("sglang_tpu.hooks.fast_alloc_extend.support_triton", return_value=False),
    ):
        assert fast_alloc_for_extend(orig, batch) == sentinel
    orig.assert_called_once_with(batch)


def test_zero_copy_get_fill_ids():
    buf = array("q", [10, 20, 30, 40, 50])
    req_full = SimpleNamespace(full_untruncated_fill_ids=buf, extend_end=5)
    orig = lambda self: self.full_untruncated_fill_ids[: self.extend_end]
    got = zero_copy_get_fill_ids(orig, req_full)
    assert got is buf

    req_chunk = SimpleNamespace(full_untruncated_fill_ids=buf, extend_end=3)
    got_chunk = zero_copy_get_fill_ids(orig, req_chunk)
    assert got_chunk == array("q", [10, 20, 30])
    assert got_chunk is not buf


def test_fast_alloc_hook_specs_and_compile_cache_exclusion():
    specs = hook_specs()
    assert len(specs) == 2
    for target, fn, htype in specs:
        assert callable(fn)
        assert htype is not None
        obj_path, name = target.rsplit(".", 1)
        obj = pkgutil.resolve_name(obj_path)
        assert hasattr(obj, name)
    assert hasattr(HookRegistry, "register")
    assert "SGLANG_TPU_FAST_RADIX_MATCH" in compile_cache._ENV_FIELDS_NOT_KEYED
    assert "SGLANG_TPU_FAST_ALLOC_EXTEND" in compile_cache._ENV_FIELDS_NOT_KEYED


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
