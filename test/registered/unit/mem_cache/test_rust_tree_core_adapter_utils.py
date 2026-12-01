"""Unit tests for the device selection shared by native tree adapters."""

import sys
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from sglang.srt.mem_cache.rust_tree_core.adapter_utils import tree_device
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _params(table_device=None, allocator_device=None):
    pool = (
        None
        if table_device is None
        else SimpleNamespace(req_to_token=torch.zeros(1, device=table_device))
    )
    allocator = (
        None if allocator_device is None else SimpleNamespace(device=allocator_device)
    )
    return SimpleNamespace(req_to_token_pool=pool, token_to_kv_pool_allocator=allocator)


def test_follows_a_host_resident_index_table():
    # The KV pool may live on an accelerator while the index table stays on host.
    assert tree_device(_params("cpu", "cuda:1")) == torch.device("cpu")


def test_without_a_table_uses_the_allocator_device():
    assert tree_device(_params(allocator_device="cuda:1")) == torch.device("cuda", 1)
    assert tree_device(_params()) == torch.device("cpu")


def test_bare_cuda_means_the_current_device():
    with mock.patch.object(torch.cuda, "current_device", return_value=3):
        assert tree_device(_params(allocator_device="cuda")) == torch.device("cuda", 3)


def test_bare_device_of_another_accelerator_is_rejected():
    with mock.patch.object(torch.accelerator, "current_accelerator", return_value=None):
        with pytest.raises(ValueError, match="must name its device index"):
            tree_device(_params(allocator_device="xpu"))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
