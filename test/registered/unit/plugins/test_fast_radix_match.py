# SPDX-License-Identifier: Apache-2.0
"""Parameterized CPU equivalence tests for sglang_tpu.hooks.fast_radix_match."""

from __future__ import annotations

import pkgutil
from array import array
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from sglang.srt.mem_cache.base_prefix_cache import (
    InsertParams,
    MatchPrefixParams,
)
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.common import touch_waiting_prefix
from sglang.srt.mem_cache.kv.plan import TREE_WINDOW, TreeSlot
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.unified_cache.components import (
    ComponentType,
    FullComponent,
    SWAComponent,
)
from sglang.srt.mem_cache.unified_cache.unified_tree_core import UnifiedTreeCore
from sglang.srt.plugins.hook_registry import HookRegistry
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.tree_slots import slot_of, tree_slots_of
from sglang_tpu.hooks.fast_radix_match import (
    fast_radix_key_match_at,
    fast_unified_tree_match_prefix,
    hook_specs,
    zero_copy_match_kv_cache,
    zero_copy_touch_waiting_prefix,
)

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _make_array(tokens: list[int], typecode: str = "q") -> array:
    return array(typecode, tokens)


def _make_full_tree(
    *,
    page_size: int = 16,
    enable_hicache: bool = True,
    is_eagle: bool = False,
    with_swa: bool = False,
    swa_window_size: int = 32,
) -> UnifiedTreeCore:
    if with_swa:
        full_slot = tree_slots_of((ComponentType.FULL,))[0]
        swa_slot = TreeSlot(component="SWA", family=TREE_WINDOW, window=swa_window_size)
        slots = (full_slot, swa_slot)
    else:
        slots = tree_slots_of((ComponentType.FULL,))

    params = CacheInitParams(
        disable=False,
        req_to_token_pool=None,
        token_to_kv_pool_allocator=(
            SimpleNamespace(has_window_pool=True, device=torch.device("cpu"))
            if with_swa
            else None
        ),
        page_size=page_size,
        is_eagle=is_eagle,
        sliding_window_size=swa_window_size if with_swa else None,
        tree_slots=slots,
    )
    stub_cache = SimpleNamespace(
        enable_session_radix_cache=False,
        kv_storage=MagicMock(),
    )
    components = {
        ComponentType.FULL: FullComponent(
            stub_cache, params, slot_of(params, ComponentType.FULL)
        )
    }
    if with_swa:
        components[ComponentType.SWA] = SWAComponent(stub_cache, params, swa_slot)
    core = UnifiedTreeCore(params, components)
    core.enable_hicache = enable_hicache
    return core


def _insert_tokens(
    tree: UnifiedTreeCore,
    tokens: array,
    *,
    start_slot: int = 1,
    extra_key: str | None = None,
    cache_salt: str | None = None,
    backup_nodes: bool = False,
) -> int:
    key = RadixKey(tokens, extra_key=extra_key, cache_salt=cache_salt)
    aligned = len(tokens) - (1 if tree.is_eagle else 0)
    aligned = (aligned // tree.page_size) * tree.page_size
    val = torch.arange(start_slot, start_slot + aligned, dtype=torch.int64)
    step = tree.begin_insert(InsertParams(key=key, value=val))
    while step.result is None:
        step = tree.resume_insert()
    tree.end_insert()

    if backup_nodes:
        node = tree.node_by_id(step.result.last_device_node)
        while node is not tree.root_node:
            node.component_data[ComponentType.FULL].host_value = torch.arange(
                10000, 10000 + len(node.key), dtype=torch.int64
            )
            if ComponentType.SWA in node.component_data:
                node.component_data[ComponentType.SWA].host_value = torch.arange(
                    20000, 20000 + len(node.key), dtype=torch.int64
                )
            node = node.parent
    return start_slot + aligned


def _node_sig(tree: UnifiedTreeCore, node_id: int | None):
    if node_id is None:
        return None
    node = tree.node_by_id(node_id)
    path: list[tuple[int, ...]] = []
    cur = node
    while cur is not None and cur is not tree.root_node:
        path.append(tuple(cur.key.token_ids[: cur.key._raw_len()]) if cur.key else ())
        cur = cur.parent
    path.reverse()
    return (tuple(path), bool(node.evicted), bool(node.backuped))


def _match_sig(tree: UnifiedTreeCore, res) -> tuple:
    return (
        res.device_prefix_len,
        res.host_hit_length,
        res.full_kv_hit_length,
        _node_sig(tree, res.last_device_node),
        _node_sig(tree, res.last_host_node),
        _node_sig(tree, res.best_match_node),
        _node_sig(tree, res.last_visited_node_id),
        dict(res.window_host_hit_lengths),
        res.swa_branching_seqlen,
    )


@pytest.mark.parametrize("page_size", [1, 16, 64])
@pytest.mark.parametrize("is_bigram", [False, True])
@pytest.mark.parametrize("diverge_at", [0, 1, 15, 16, 17, 63, 64, 127, 256])
@pytest.mark.parametrize("offset", [0, 16])
def test_fast_radix_key_match_at_exact_parity(
    page_size: int, is_bigram: bool, diverge_at: int, offset: int
):
    base = list(range(100, 420))
    a_arr = _make_array(base[:256])
    b_list = list(range(900, 900 + offset)) + list(base[:256])
    if diverge_at < 256:
        b_list[offset + diverge_at] = 999999
    b_arr = _make_array(b_list)

    k0 = RadixKey(a_arr, is_bigram=is_bigram)
    k1 = RadixKey(b_arr, is_bigram=is_bigram, limit=len(b_list) - 3)

    expected = RadixKey.match_at(k0, k1, offset, page_size=page_size)
    actual = fast_radix_key_match_at(
        RadixKey.match_at, k0, k1, offset, page_size=page_size
    )
    assert actual == expected


@pytest.mark.parametrize("page_size", [1, 16, 64])
@pytest.mark.parametrize("is_bigram", [False, True])
@pytest.mark.parametrize("diverge_at", [0, 1, 255, 256, 257, 700, 1024])
@pytest.mark.parametrize("offset", [0, 16])
def test_fast_radix_key_match_at_long_numpy_parity(
    page_size: int, is_bigram: bool, diverge_at: int, offset: int
):
    """Exercise the >= 256-token SIMD numpy galloping + argmax path."""
    base = list(range(100, 100 + 1024))
    a_arr = _make_array(base)
    b_list = list(range(9000, 9000 + offset)) + list(base)
    if diverge_at < 1024:
        b_list[offset + diverge_at] = 9999999
    b_arr = _make_array(b_list)

    k0 = RadixKey(a_arr, is_bigram=is_bigram)
    k1 = RadixKey(b_arr, is_bigram=is_bigram, limit=len(b_list) - 5)

    expected = RadixKey.match_at(k0, k1, offset, page_size=page_size)
    actual = fast_radix_key_match_at(
        RadixKey.match_at, k0, k1, offset, page_size=page_size
    )
    assert actual == expected


@pytest.mark.parametrize("page_size", [16, 64])
@pytest.mark.parametrize("enable_hicache", [False, True])
@pytest.mark.parametrize("is_eagle", [False, True])
@pytest.mark.parametrize("with_swa", [False, True])
def test_fast_match_prefix_equivalence_across_mutations(
    page_size: int, enable_hicache: bool, is_eagle: bool, with_swa: bool
):
    """Compare unhooked vs hooked UnifiedTreeCore across full hits, partial
    splits, device eviction with host backup, host eviction (dead node),
    load_back promotion, new child insertion, limit changes, and reset()."""
    swa_win = page_size * 2
    ref = _make_full_tree(
        page_size=page_size,
        enable_hicache=enable_hicache,
        is_eagle=is_eagle,
        with_swa=with_swa,
        swa_window_size=swa_win,
    )
    fast = _make_full_tree(
        page_size=page_size,
        enable_hicache=enable_hicache,
        is_eagle=is_eagle,
        with_swa=with_swa,
        swa_window_size=swa_win,
    )

    def _run_both(
        arr: array, *, limit: int | None = None, extra_key: str | None = None
    ):
        r_ref = ref.match_prefix(
            MatchPrefixParams(key=RadixKey(arr, extra_key=extra_key, limit=limit))
        )
        r_fast = fast_unified_tree_match_prefix(
            UnifiedTreeCore.match_prefix,
            fast,
            MatchPrefixParams(key=RadixKey(arr, extra_key=extra_key, limit=limit)),
        )
        assert _match_sig(fast, r_fast) == _match_sig(ref, r_ref)
        best_fast = fast.node_by_id(r_fast.best_match_node)
        best_ref = ref.node_by_id(r_ref.best_match_node)
        assert len(best_fast.key or ()) == len(best_ref.key or ())
        return r_ref, r_fast

    # 1. Cold miss (cached as 0-length miss) + repeated miss.
    q_prompt = _make_array(list(range(1, page_size * 4 + 7)))
    _run_both(q_prompt)
    _run_both(q_prompt)
    assert len(fast._tpu_fast_match_cache) == 1

    # 2. Insert prefix of length 2*page_size -> invalidates cached 0-length miss!
    p2 = _make_array(list(range(1, page_size * 2 + 5)))
    next_slot = _insert_tokens(ref, p2, start_slot=1, backup_nodes=enable_hicache)
    _insert_tokens(fast, p2, start_slot=1, backup_nodes=enable_hicache)
    _, r1 = _run_both(q_prompt)
    assert r1.full_kv_hit_length == page_size * 2
    # Repeat: must hit fast path and still refresh last_access_time!
    t_before = fast.node_by_id(r1.best_match_node).last_access_time
    _, r2 = _run_both(q_prompt)
    t_after = fast.node_by_id(r2.best_match_node).last_access_time
    assert t_after > t_before

    # 3. Partial match triggering _split_node on a sibling query.
    # For is_eagle (bigram keys), matching `page_size` bigrams requires
    # `page_size + 1` matching raw tokens.
    shared_raw = page_size + (1 if is_eagle else 0)
    q_div = _make_array(
        list(range(1, shared_raw + 1)) + list(range(5000, 5000 + page_size * 2 + 3))
    )
    _, r_split = _run_both(q_div)
    assert r_split.full_kv_hit_length == page_size
    # Repeated call on split query hits cache; original q_prompt's cached path was
    # split at ancestor so it cleanly invalidates and re-matches 2*page_size!
    _run_both(q_div)
    _, r_after_split = _run_both(q_prompt)
    assert r_after_split.full_kv_hit_length == page_size * 2
    _run_both(q_prompt)

    # 4. Different limit on the same array buffer produces a distinct valid result.
    _, r_capped = _run_both(q_prompt, limit=page_size + 3)
    assert r_capped.full_kv_hit_length == page_size
    _run_both(q_prompt, limit=page_size + 3)

    # 5. Insert longer continuation (4*page_size) -> invalidates tail next_child_key.
    p4 = _make_array(list(range(1, page_size * 4 + 7)))
    s4 = next_slot
    _insert_tokens(ref, p4, start_slot=s4, backup_nodes=enable_hicache)
    _insert_tokens(fast, p4, start_slot=s4, backup_nodes=enable_hicache)
    r_ref_ext, r_ext = _run_both(q_prompt)
    assert r_ext.full_kv_hit_length == page_size * 4
    _run_both(q_prompt)

    # 6. Evict device value on leaf (keeping host backup if enable_hicache).
    leaf_ref = ref.node_by_id(r_ref_ext.last_visited_node_id)
    leaf_fast = fast.node_by_id(r_ext.last_visited_node_id)
    leaf_ref.component_data[ComponentType.FULL].value = None
    leaf_fast.component_data[ComponentType.FULL].value = None
    if with_swa:
        leaf_ref.component_data[ComponentType.SWA].value = None
        leaf_fast.component_data[ComponentType.SWA].value = None
    _, r_ev = _run_both(q_prompt)
    if enable_hicache:
        assert r_ev.full_kv_hit_length == page_size * 4
        assert r_ev.device_prefix_len < page_size * 4
    else:
        assert r_ev.full_kv_hit_length < page_size * 4

    # 7. Promote leaf back to device (simulating load_back) -> cache hit sees new value.
    restored = torch.arange(7000, 7000 + len(leaf_fast.key), dtype=torch.int64)
    leaf_ref.component_data[ComponentType.FULL].value = restored
    leaf_fast.component_data[ComponentType.FULL].value = restored
    if with_swa:
        leaf_ref.component_data[ComponentType.SWA].value = restored
        leaf_fast.component_data[ComponentType.SWA].value = restored
        if leaf_ref.id not in ref.lru_lists[ComponentType.SWA].cache:
            ref.lru_lists[ComponentType.SWA].insert_mru(leaf_ref)
        if leaf_fast.id not in fast.lru_lists[ComponentType.SWA].cache:
            fast.lru_lists[ComponentType.SWA].insert_mru(leaf_fast)
    _, r_prom = _run_both(q_prompt)
    assert r_prom.device_prefix_len == page_size * 4

    # 8. Stateful SWA non-short-circuit check: evict SWA on middle node while
    # keeping FULL resident; cached replay must call every validator identically.
    if with_swa:
        mid_ref = leaf_ref.parent
        mid_fast = leaf_fast.parent
        if mid_ref is not ref.root_node:
            mid_ref.component_data[ComponentType.SWA].value = None
            mid_fast.component_data[ComponentType.SWA].value = None
            _run_both(q_prompt)
            _run_both(q_prompt)

    # 9. In-place append to token_ids array invalidates raw_buf_len cleanly.
    q_prompt.extend([99999] * page_size)
    _run_both(q_prompt)

    # 10. Tree reset replaces root_node and clears cache cleanly.
    ref.reset()
    fast.reset()
    _, r_reset = _run_both(q_prompt)
    assert r_reset.full_kv_hit_length == 0


def test_zero_copy_match_kv_cache_and_touch_waiting_prefix():
    """Verify origin_input_ids is passed without copying when output_ids is empty."""
    origin = _make_array([1, 2, 3, 4])
    seen_token_ids = []

    def fake_match_kv_cache(req, tree_cache, token_ids=None, **kwargs):
        seen_token_ids.append(token_ids)
        return "ok"

    req_empty_out = SimpleNamespace(
        origin_input_ids=origin,
        output_ids=[],
        extra_key=None,
        cache_salt=None,
    )
    assert zero_copy_match_kv_cache(fake_match_kv_cache, req_empty_out, None) == "ok"
    assert seen_token_ids[-1] is origin

    req_with_out = SimpleNamespace(
        origin_input_ids=origin,
        output_ids=[5],
        extra_key=None,
        cache_salt=None,
    )
    zero_copy_match_kv_cache(fake_match_kv_cache, req_with_out, None)
    assert seen_token_ids[-1] is None

    touched_keys = []

    class FakeTree:
        def window_reprefill_tail_tokens(self, req):
            return 0

        def touch_prefix(self, key):
            touched_keys.append(key)

    zero_copy_touch_waiting_prefix(touch_waiting_prefix, req_empty_out, FakeTree())
    assert len(touched_keys) == 1
    assert touched_keys[0].token_ids is origin


def test_hook_specs_targets_resolvable():
    """Every registered HookRegistry target in fast_radix_match resolves cleanly."""
    specs = hook_specs()
    assert len(specs) == 5
    for target, hook_fn, hook_type in specs:
        assert callable(hook_fn)
        assert hook_type is not None
        assert target.startswith("sglang.srt.")
        obj_path, name = target.rsplit(".", 1)
        obj = pkgutil.resolve_name(obj_path)
        assert hasattr(obj, name)
    # Also verify HookRegistry exposes register without error for this module.
    assert hasattr(HookRegistry, "register")


def test_env_default_on_and_compile_cache_unkeyed():
    """SGLANG_TPU_FAST_RADIX_MATCH defaults True, V3 defaults False, both unkeyed."""
    from sglang_tpu.compile_cache import _ENV_FIELDS_NOT_KEYED
    from sglang_tpu.envs import envs

    assert envs.SGLANG_TPU_FAST_RADIX_MATCH.default is True
    assert envs.SGLANG_TPU_FAST_RADIX_MATCH_V3.default is False
    assert "SGLANG_TPU_FAST_RADIX_MATCH" in _ENV_FIELDS_NOT_KEYED
    assert "SGLANG_TPU_FAST_RADIX_MATCH_V3" in _ENV_FIELDS_NOT_KEYED
    with envs.SGLANG_TPU_FAST_RADIX_MATCH.override(False):
        assert envs.SGLANG_TPU_FAST_RADIX_MATCH.get() is False
    with envs.SGLANG_TPU_FAST_RADIX_MATCH.override(True):
        assert envs.SGLANG_TPU_FAST_RADIX_MATCH.get() is True
    with envs.SGLANG_TPU_FAST_RADIX_MATCH_V3.override(True):
        assert envs.SGLANG_TPU_FAST_RADIX_MATCH_V3.get() is True


@pytest.mark.parametrize("page_size", [1, 16])
@pytest.mark.parametrize("gates_prefix_match", [True, False])
def test_fast_radix_match_v3_full_swa_exact_parity(
    page_size: int, gates_prefix_match: bool
):
    """Fused (FULL, SWA) V3 replay matches uncached UnifiedTreeCore exactly."""
    from sglang_tpu.envs import envs

    with envs.SGLANG_TPU_FAST_RADIX_MATCH_V3.override(True):
        swa_win = page_size * 2
        ref = _make_full_tree(
            page_size=page_size,
            enable_hicache=True,
            with_swa=True,
            swa_window_size=swa_win,
        )
        fast = _make_full_tree(
            page_size=page_size,
            enable_hicache=True,
            with_swa=True,
            swa_window_size=swa_win,
        )
        ref.components[1].gates_prefix_match = gates_prefix_match
        fast.components[1].gates_prefix_match = gates_prefix_match

        prompt_a = _make_array(list(range(1, page_size * 5 + 3)))
        _insert_tokens(ref, prompt_a, start_slot=10, backup_nodes=True)
        _insert_tokens(fast, prompt_a, start_slot=10, backup_nodes=True)
        q_prompt = _make_array(list(prompt_a))

        def _run_both(arr: array):
            k1 = RadixKey(arr)
            k2 = RadixKey(arr)
            r_ref = ref.match_prefix(MatchPrefixParams(key=k1))
            r_fast = fast_unified_tree_match_prefix(
                UnifiedTreeCore.match_prefix, fast, MatchPrefixParams(key=k2)
            )
            assert _match_sig(ref, r_ref) == _match_sig(fast, r_fast)
            return r_ref, r_fast

        # Populate V3 fast_path, then replay via _verify_and_replay_full_swa.
        _run_both(q_prompt)
        _run_both(q_prompt)

        # Evict leaf to host only, replay twice (cache hit through V3).
        r_ref_ev, r_fast_ev = _run_both(q_prompt)
        leaf_ref = ref.node_by_id(r_ref_ev.last_visited_node_id)
        leaf_fast = fast.node_by_id(r_fast_ev.last_visited_node_id)
        leaf_ref.component_data[ComponentType.FULL].value = None
        leaf_fast.component_data[ComponentType.FULL].value = None
        leaf_ref.component_data[ComponentType.SWA].value = None
        leaf_fast.component_data[ComponentType.SWA].value = None
        _run_both(q_prompt)
        _run_both(q_prompt)

        # Evict SWA host+device on leaf to exercise tombstone + gates_prefix_match.
        leaf_ref.component_data[ComponentType.SWA].host_value = None
        leaf_fast.component_data[ComponentType.SWA].host_value = None
        _run_both(q_prompt)
        _run_both(q_prompt)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
