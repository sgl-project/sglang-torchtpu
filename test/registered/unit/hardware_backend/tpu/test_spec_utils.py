"""CPU coverage for TPU host-resident decode cache allocation and spec_utils allocator."""

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

import sglang.srt.speculative.spec_utils as kernels
import sglang_tpu.experimental.speculative.draft_info as draft_info
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("bs", [0, 1, 4, 8])
def test_assign_host_req_to_token_pool_randomized_and_empty(dtype, bs):
    # Seed only CPU tensors: torch.manual_seed also calls the TPU RNG hook
    # when torch_tpu is installed, needlessly initializing its runtime.
    torch.random.default_generator.manual_seed(11)
    table = torch.full((16, 32), -7, dtype=dtype)
    rows = torch.arange(bs, dtype=torch.int32) + 2
    starts = torch.arange(bs, dtype=torch.int64) * 2 + 1
    lengths = torch.arange(bs, dtype=torch.int32) % 4
    ends = starts + lengths
    slots = torch.randint(0, 10000, (int(lengths.sum()),), dtype=dtype)
    expected = table.clone()
    cursor = 0
    for row, start, length in zip(rows, starts, lengths):
        length = int(length)
        expected[int(row), int(start) : int(start) + length] = slots[
            cursor : cursor + length
        ]
        cursor += length

    draft_info._assign_host_req_to_token_pool(rows, table, starts, ends, slots, bs)

    assert torch.equal(table, expected)


def test_assign_host_req_to_token_pool_ignores_padded_rows():
    table = torch.full((4, 16), -1, dtype=torch.int32)
    rows = torch.tensor([2, 3, 1], dtype=torch.int64)
    starts = torch.tensor([3, 7, 11], dtype=torch.int32)
    ends = torch.tensor([5, 9, 13], dtype=torch.int32)
    slots = torch.tensor([101, 102, 201, 202], dtype=torch.int64)
    draft_info._assign_host_req_to_token_pool(rows, table, starts, ends, slots, 2)

    assert torch.equal(table[2, 3:5], torch.tensor([101, 102]))
    assert torch.equal(table[3, 7:9], torch.tensor([201, 202]))
    assert torch.all(table[1] == -1)
    assert table[0, 0] == -1


def test_tpu_host_allocator_fills_paged_host_table():
    table = torch.full((4, 32), -1, dtype=torch.int32)
    host_out = torch.tensor([101, 102, 201, 202], dtype=torch.int32)
    device_out = torch.tensor([1, 2, 3, 4], dtype=torch.int32)
    allocator = SimpleNamespace(page_size=4)
    tree_cache = SimpleNamespace(token_to_kv_pool_allocator=allocator)
    pool = SimpleNamespace(req_to_token=table, host_resident=True)
    host_rows = torch.tensor([2, 3], dtype=torch.int64)
    cur = torch.tensor([5, 7], dtype=torch.int32)
    nxt = torch.tensor([7, 9], dtype=torch.int32)
    with (
        patch.object(draft_info, "get_last_loc", return_value=torch.tensor([1, 2])),
        patch.object(draft_info, "alloc_paged_token_slots_extend") as alloc,
    ):
        alloc.side_effect = lambda *args, **kwargs: (
            kwargs["out_cache_loc_host"].copy_(host_out),
            device_out,
        )[1]
        result = draft_info.allocate_and_assign_decode_cache(
            tree_cache=tree_cache,
            req_to_token_pool=pool,
            req_pool_indices=torch.zeros(2, dtype=torch.int64),
            cur_kv_lens_cpu=cur,
            nxt_kv_lens_cpu=nxt,
            num_needed_tokens=4,
            batch_size=2,
            device=torch.device("cpu"),
            host_req_pool_indices=host_rows,
        )
    assert result is device_out
    assert torch.equal(table[2, 5:7], torch.tensor([101, 102], dtype=torch.int32))
    assert torch.equal(table[3, 7:9], torch.tensor([201, 202], dtype=torch.int32))


def test_tpu_host_allocator_page_size_one_updates_host_table():
    table = torch.full((4, 32), -1, dtype=torch.int32)
    device_out = torch.tensor([11, 12, 13, 14], dtype=torch.int64)
    allocator = SimpleNamespace(page_size=1)
    tree_cache = SimpleNamespace(token_to_kv_pool_allocator=allocator)
    pool = SimpleNamespace(req_to_token=table, host_resident=True)
    host_rows = torch.tensor([1, 3], dtype=torch.int64)
    cur = torch.tensor([2, 4], dtype=torch.int32)
    nxt = torch.tensor([4, 6], dtype=torch.int32)
    with patch.object(
        draft_info, "alloc_token_slots", return_value=device_out
    ) as alloc:
        result = draft_info.allocate_and_assign_decode_cache(
            tree_cache=tree_cache,
            req_to_token_pool=pool,
            req_pool_indices=torch.zeros(2, dtype=torch.int64),
            cur_kv_lens_cpu=cur,
            nxt_kv_lens_cpu=nxt,
            num_needed_tokens=4,
            batch_size=2,
            device=torch.device("cpu"),
            host_req_pool_indices=host_rows,
        )
    assert result is device_out
    alloc.assert_called_once_with(tree_cache, 4)
    assert torch.equal(table[1, 2:4], torch.tensor([11, 12], dtype=torch.int32))
    assert torch.equal(table[3, 4:6], torch.tensor([13, 14], dtype=torch.int32))


def test_allocator_fills_caller_owned_host_allocation():
    table = torch.zeros((4, 32), dtype=torch.int32)
    host_out = torch.tensor([101, 102, 103, 104], dtype=torch.int32)
    device_out = torch.tensor([1, 2, 3, 4], dtype=torch.int32)
    allocator = SimpleNamespace(page_size=4)
    tree_cache = SimpleNamespace(token_to_kv_pool_allocator=allocator)
    pool = SimpleNamespace(req_to_token=table, host_resident=True)
    host_rows = Mock(return_value=torch.tensor([2, 3]))
    cur = torch.tensor([5, 7], dtype=torch.int32)
    nxt = torch.tensor([7, 9], dtype=torch.int32)
    with (
        patch.object(kernels, "get_last_loc", return_value=torch.tensor([1, 2])),
        patch.object(kernels, "alloc_paged_token_slots_extend") as alloc,
        patch.object(kernels, "assign_req_to_token_pool_func") as assign,
    ):
        alloc.side_effect = lambda *args, **kwargs: (
            kwargs["out_cache_loc_host"].copy_(host_out),
            device_out,
        )[1]
        result = kernels.allocate_and_assign_decode_cache(
            tree_cache=tree_cache,
            req_to_token_pool=pool,
            req_pool_indices=torch.zeros(2, dtype=torch.int64),
            cur_kv_lens_cpu=cur,
            nxt_kv_lens_cpu=nxt,
            num_needed_tokens=4,
            batch_size=2,
            device=torch.device("cpu"),
            host_req_pool_indices=host_rows,
        )
    assert result is device_out
    assert torch.equal(assign.call_args.args[4], host_out)
    assert alloc.call_args.kwargs["out_cache_loc_host"] is assign.call_args.args[4]
    host_rows.assert_called_once_with()


def test_allocator_page_size_one_assigns_allocated_slots():
    table = torch.zeros((4, 32), dtype=torch.int32)
    device_out = torch.tensor([11, 12, 13, 14], dtype=torch.int64)
    allocator = SimpleNamespace(page_size=1)
    tree_cache = SimpleNamespace(token_to_kv_pool_allocator=allocator)
    pool = SimpleNamespace(req_to_token=table, host_resident=False)
    cur = torch.tensor([5, 7], dtype=torch.int32)
    nxt = torch.tensor([7, 9], dtype=torch.int32)
    with (
        patch.object(kernels, "alloc_token_slots", return_value=device_out) as alloc,
        patch.object(kernels, "alloc_paged_token_slots_extend") as paged_alloc,
        patch.object(kernels, "assign_req_to_token_pool_func") as assign,
    ):
        result = kernels.allocate_and_assign_decode_cache(
            tree_cache=tree_cache,
            req_to_token_pool=pool,
            req_pool_indices=torch.tensor([2, 3]),
            cur_kv_lens_cpu=cur,
            nxt_kv_lens_cpu=nxt,
            num_needed_tokens=4,
            batch_size=2,
            device=torch.device("cpu"),
        )

    assert result is device_out
    alloc.assert_called_once_with(tree_cache, 4)
    paged_alloc.assert_not_called()
    assert assign.call_args.args[4] is device_out


def test_allocator_page_size_one_handles_empty_batch():
    table = torch.zeros((4, 32), dtype=torch.int32)
    device_out = torch.empty(0, dtype=torch.int64)
    allocator = SimpleNamespace(page_size=1)
    tree_cache = SimpleNamespace(token_to_kv_pool_allocator=allocator)
    pool = SimpleNamespace(req_to_token=table, host_resident=False)
    empty = torch.empty(0, dtype=torch.int32)
    with (
        patch.object(kernels, "alloc_token_slots", return_value=device_out) as alloc,
        patch.object(kernels, "assign_req_to_token_pool_func") as assign,
    ):
        result = kernels.allocate_and_assign_decode_cache(
            tree_cache=tree_cache,
            req_to_token_pool=pool,
            req_pool_indices=empty,
            cur_kv_lens_cpu=empty,
            nxt_kv_lens_cpu=empty,
            num_needed_tokens=0,
            batch_size=0,
            device=torch.device("cpu"),
        )

    assert result is device_out
    alloc.assert_called_once_with(tree_cache, 0)
    assert assign.call_args.args[-1] == 0


def test_allocator_device_resident_uses_paged_device_result():
    table = torch.zeros((4, 32), dtype=torch.int32)
    rows = torch.tensor([2, 3], dtype=torch.int64)
    device_out = torch.tensor([11, 12, 13, 14], dtype=torch.int64)
    allocator = SimpleNamespace(page_size=4)
    tree_cache = SimpleNamespace(token_to_kv_pool_allocator=allocator)
    pool = SimpleNamespace(req_to_token=table, host_resident=False)
    cur = torch.tensor([5, 7], dtype=torch.int32)
    nxt = torch.tensor([7, 9], dtype=torch.int32)
    with (
        patch.object(
            kernels, "get_last_loc", return_value=torch.tensor([1, 2])
        ) as last,
        patch.object(
            kernels, "alloc_paged_token_slots_extend", return_value=device_out
        ) as alloc,
        patch.object(kernels, "assign_req_to_token_pool_func") as assign,
    ):
        result = kernels.allocate_and_assign_decode_cache(
            tree_cache=tree_cache,
            req_to_token_pool=pool,
            req_pool_indices=rows,
            cur_kv_lens_cpu=cur,
            nxt_kv_lens_cpu=nxt,
            num_needed_tokens=4,
            batch_size=2,
            device=torch.device("cpu"),
        )

    assert result is device_out
    last.assert_called_once_with(table, rows, cur)
    assert alloc.call_args.args[1] is cur
    assert alloc.call_args.args[3] is nxt
    assert assign.call_args.args[4] is device_out


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
