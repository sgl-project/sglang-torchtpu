"""CPU unit tests for sglang_tpu.hooks.swa_host_stale_demotion."""

from types import SimpleNamespace

import pytest
import torch

from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.mem_cache.unified_cache.unified_tree_core import (
    UnifiedLRUList,
    UnifiedTreeNode,
)
from sglang.srt.plugins.hook_registry import HookType, _wrap_fn
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang_tpu.hooks.swa_host_stale_demotion import (  # noqa: E402
    demote_stale_host_swa,
    hook_specs,
)

register_cpu_ci(est_time=5, suite="stage-a-test-cpu")

_COMPONENTS = (ComponentType.FULL, ComponentType.SWA)


def _make_node(
    *,
    has_device: bool = False,
    has_host: bool = True,
    host_lock_ref: int = 0,
    session_ref: int = 0,
    write_through_pending_id=None,
    has_child: bool = False,
) -> UnifiedTreeNode:
    node = UnifiedTreeNode(_COMPONENTS)
    cd = node.component_data[ComponentType.SWA]
    if has_device:
        cd.value = torch.tensor([1, 2], dtype=torch.int64)
    if has_host:
        cd.host_value = torch.tensor([10, 20], dtype=torch.int64)
    cd.host_lock_ref = host_lock_ref
    cd.session_ref = session_ref
    node.write_through_pending_id = write_through_pending_id
    if has_child:
        node.children[0] = UnifiedTreeNode(_COMPONENTS)
    return node


def _drain_eviction_order(
    host_lru: UnifiedLRUList, *, session_enabled: bool
) -> list[int]:
    order: list[int] = []
    if session_enabled:
        host_lru.cursor_begin()
        try:
            cur = host_lru.cursor_next(host_lock=True)
            while cur is not None:
                order.append(cur.id)
                cur = host_lru.cursor_next(host_lock=True)
        finally:
            host_lru.cursor_end()
    else:
        cur = host_lru.get_lru_no_host_lock()
        while cur is not None:
            order.append(cur.id)
            cur = host_lru.get_prev_no_host_lock(cur)
    return order


@pytest.mark.parametrize(
    (
        "flag_on",
        "in_list",
        "has_device",
        "has_host",
        "host_lock_ref",
        "session_ref",
        "pending_id",
        "has_child",
        "expect_first_victim",
    ),
    [
        pytest.param(
            True,
            True,
            False,
            True,
            0,
            0,
            None,
            False,
            True,
            id="host_only_leaf_demoted_to_victim_tail",
        ),
        pytest.param(
            True,
            True,
            False,
            True,
            0,
            0,
            None,
            True,
            True,
            id="host_only_internal_node_demoted_to_victim_tail",
        ),
        pytest.param(
            False,
            True,
            False,
            True,
            0,
            0,
            None,
            False,
            False,
            id="flag_off_noop",
        ),
        pytest.param(
            True,
            True,
            False,
            True,
            1,
            0,
            None,
            False,
            False,
            id="host_locked_skipped",
        ),
        pytest.param(
            True,
            True,
            False,
            False,
            0,
            0,
            None,
            False,
            False,
            id="missing_host_value_skipped",
        ),
        pytest.param(
            True,
            True,
            True,
            True,
            0,
            0,
            None,
            False,
            False,
            id="device_resident_skipped",
        ),
        pytest.param(
            True,
            True,
            False,
            True,
            0,
            0,
            42,
            False,
            False,
            id="pending_write_through_skipped",
        ),
        pytest.param(
            True,
            True,
            False,
            True,
            0,
            1,
            None,
            False,
            False,
            id="session_referenced_stays_protected",
        ),
        pytest.param(
            True,
            False,
            False,
            True,
            0,
            0,
            None,
            False,
            False,
            id="not_in_host_lru_noop",
        ),
    ],
)
def test_demote_stale_host_swa_cases(
    flag_on,
    in_list,
    has_device,
    has_host,
    host_lock_ref,
    session_ref,
    pending_id,
    has_child,
    expect_first_victim,
):
    session_enabled = session_ref > 0
    is_ref = (
        (lambda n: n.component_data[ComponentType.SWA].session_ref > 0)
        if session_enabled
        else None
    )
    host_lru = UnifiedLRUList(
        ComponentType.SWA,
        _COMPONENTS,
        use_host_ptr=True,
        is_referenced=is_ref,
    )
    older_node = _make_node()
    target_node = _make_node(
        has_device=has_device,
        has_host=has_host,
        host_lock_ref=host_lock_ref,
        session_ref=session_ref,
        write_through_pending_id=pending_id,
        has_child=has_child,
    )
    # Insert older first, then target at MRU so older is initially the next victim.
    host_lru.insert_mru(older_node)
    if in_list:
        host_lru.insert_mru(target_node)

    evictable = {ComponentType.SWA: 128}
    protected = {ComponentType.SWA: 64}
    tree_core = SimpleNamespace(
        host_lru_lists={ComponentType.SWA: host_lru},
        component_evictable_size_=evictable,
        component_protected_size_=protected,
    )
    swa_comp = SimpleNamespace(
        _evict_stale_windows_first=flag_on,
        component_type=ComponentType.SWA,
        tree_core=tree_core,
    )

    sentinel = object()
    ret = demote_stale_host_swa(sentinel, swa_comp, target_node)
    assert ret is sentinel
    # Accounting counters must remain untouched.
    assert evictable == {ComponentType.SWA: 128}
    assert protected == {ComponentType.SWA: 64}

    order = _drain_eviction_order(host_lru, session_enabled=session_enabled)
    if expect_first_victim:
        assert order == [target_node.id, older_node.id]
    elif in_list and host_lock_ref == 0:
        assert order[0] == older_node.id


def test_after_hook_registry_end_to_end():
    class _DummySWA:
        component_type = ComponentType.SWA

        def __init__(self, host_lru):
            self._evict_stale_windows_first = True
            self.tree_core = SimpleNamespace(
                host_lru_lists={ComponentType.SWA: host_lru}
            )

        def _demote_swa(self, node):
            return ("core_done", node.id)

    host_lru = UnifiedLRUList(ComponentType.SWA, _COMPONENTS, use_host_ptr=True)
    older = _make_node()
    stale = _make_node()
    host_lru.insert_mru(older)
    host_lru.insert_mru(stale)

    wrapped = _wrap_fn(
        _DummySWA._demote_swa,
        demote_stale_host_swa,
        HookType.AFTER,
    )
    comp = _DummySWA(host_lru)
    assert wrapped(comp, stale) == ("core_done", stale.id)
    assert _drain_eviction_order(host_lru, session_enabled=False) == [
        stale.id,
        older.id,
    ]
    specs = hook_specs()
    assert specs == [
        (
            "sglang.srt.mem_cache.unified_cache.components.swa.SWAComponent._demote_swa",
            demote_stale_host_swa,
            HookType.AFTER,
        )
    ]
