import sys
from unittest.mock import Mock, patch

import pytest
import torch

from sglang.srt.platforms.interface import PlatformCapabilities, SRTPlatform
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

parallel_state = pytest.importorskip("sglang.srt.distributed.parallel_state")


def _platform(out_of_tree: bool, device: str = "cpu", pynccl: bool = False) -> Mock:
    platform = Mock(spec=SRTPlatform)
    platform.is_out_of_tree.return_value = out_of_tree
    platform.get_group_coordinator_device.side_effect = lambda local_rank: torch.device(
        device
    )
    platform.capabilities = PlatformCapabilities(supports_pynccl=pynccl)
    return platform


def _no_in_tree_device():
    return (
        patch.object(parallel_state, "is_cuda_alike", return_value=False),
        patch.object(parallel_state, "_is_npu", False),
        patch.object(parallel_state, "_is_xpu", False),
        patch.object(parallel_state, "_is_musa", False),
    )


def _with_platform(platform):
    return patch.object(
        parallel_state.platforms, "current_platform", platform, create=True
    )


def test_out_of_tree_platform_chooses_group_device():
    platform = _platform(out_of_tree=True, device="meta")
    p1, p2, p3, p4 = _no_in_tree_device()
    with p1, p2, p3, p4, _with_platform(platform):
        device = parallel_state._group_coordinator_device(3)
    assert device == torch.device("meta")
    platform.get_group_coordinator_device.assert_called_once_with(3)


def test_in_tree_unknown_device_falls_back_to_cpu():
    platform = _platform(out_of_tree=False)
    p1, p2, p3, p4 = _no_in_tree_device()
    with p1, p2, p3, p4, _with_platform(platform):
        device = parallel_state._group_coordinator_device(3)
    assert device == torch.device("cpu")
    platform.get_group_coordinator_device.assert_not_called()


def test_base_platform_defaults():
    platform = SRTPlatform()
    assert platform.get_group_coordinator_device(0) == torch.device("cpu")
    assert platform.capabilities.supports_pynccl is False


@pytest.mark.parametrize(
    "out_of_tree, platform_pynccl, backend, explicit, expected",
    [
        (True, False, "gloo", None, False),
        (True, True, "gloo", None, True),
        (False, False, "gloo", None, False),
        (False, True, "nccl", None, True),
        (False, True, "mooncake", None, False),
        (True, False, "gloo", True, True),
        (False, True, "nccl", False, False),
    ],
)
def test_pynccl_default(out_of_tree, platform_pynccl, backend, explicit, expected):
    platform = _platform(out_of_tree=out_of_tree, pynccl=platform_pynccl)
    platform.is_cuda_alike.return_value = platform_pynccl
    with (
        _with_platform(platform),
        patch.object(parallel_state, "GroupCoordinator") as coordinator,
    ):
        # The fork builds the coordinator through the platform hook.
        platform.get_group_coordinator_cls.return_value = coordinator
        parallel_state.init_model_parallel_group(
            group_ranks=[[0, 1]],
            local_rank=0,
            backend=backend,
            use_pynccl=explicit,
        )
    assert coordinator.call_args.kwargs["use_pynccl"] is expected


@pytest.mark.parametrize("cuda_alike", [False, True])
def test_cuda_only_communicators_follow_is_cuda_alike(cuda_alike):
    platform = _platform(out_of_tree=False, pynccl=cuda_alike)
    platform.is_cuda_alike.return_value = cuda_alike
    with (
        _with_platform(platform),
        patch.object(parallel_state, "_ENABLE_CUSTOM_ALL_REDUCE", True),
        patch.object(parallel_state, "_ENABLE_MSCCLPP", True),
        patch.object(parallel_state, "_ENABLE_TORCH_SYMM_MEM_ALL_REDUCE", True),
        patch.object(parallel_state, "GroupCoordinator") as coordinator,
    ):
        platform.get_group_coordinator_cls.return_value = coordinator
        parallel_state.init_model_parallel_group(
            group_ranks=[[0, 1]],
            local_rank=0,
            backend="tpu_dist" if not cuda_alike else "nccl",
        )
    kwargs = coordinator.call_args.kwargs
    assert kwargs["use_custom_allreduce"] is cuda_alike
    assert kwargs["use_mscclpp"] is cuda_alike
    assert kwargs["use_torch_symm_mem_all_reduce"] is cuda_alike


@pytest.mark.parametrize("out_of_tree, key", [(True, "PrivateUse1"), (False, "CUDA")])
def test_custom_op_dispatch_key(out_of_tree, key):
    from torch.library import Library

    from sglang.srt.utils import custom_op

    lib_name = f"sglang_oot_test_{int(out_of_tree)}"
    lib = Library(lib_name, "FRAGMENT")

    def op(x: torch.Tensor) -> torch.Tensor:
        return x.clone()

    with (
        patch.object(custom_op, "current_platform", _platform(out_of_tree=out_of_tree)),
        patch.object(custom_op, "is_npu", return_value=False),
        patch.object(custom_op, "is_xpu", return_value=False),
        patch.object(custom_op, "is_musa", return_value=False),
    ):
        custom_op.direct_register_custom_op("op", op, mutates_args=[], target_lib=lib)
    assert torch._C._dispatch_has_kernel_for_dispatch_key(f"{lib_name}::op", key)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
