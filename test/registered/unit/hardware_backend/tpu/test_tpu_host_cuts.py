"""Exact host cuts on the request path: radix child keys as bytes
(SGLANG_TPU_OPT_RADIX_BYTES_CHILD_KEYS) and the vocabulary check on a Kimi
chat's ids array (SGLANG_TPU_KIMI_TOKENIZER_OPT_ARRAY_VOCAB_CHECK)."""

import random
import unittest
from array import array
from contextlib import contextmanager
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.environ import envs
from sglang.srt.managers.tokenizer_manager import TokenizerManager
from sglang.srt.mem_cache.base_prefix_cache import (
    EvictParams,
    InsertParams,
    MatchPrefixParams,
)
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.hooks import kimi_tokenizer as kt
from sglang_tpu.hooks import radix_child_keys as rck

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

ORIGINAL_CHILD_KEY_AT = RadixKey.child_key_at


@contextmanager
def bytes_child_keys():
    """RadixKey.child_key_at as the registered AROUND hook wraps it."""

    def hooked(self, offset, page_size=1):
        return rck.bytes_child_key_at(ORIGINAL_CHILD_KEY_AT, self, offset, page_size)

    with mock.patch.object(RadixKey, "child_key_at", hooked):
        yield


class TestBytesChildKeys(CustomTestCase):
    def test_equal_exactly_when_the_tuple_keys_are(self):
        rng = random.Random(0)
        page = 64
        pages = [array("q", (rng.randrange(3) for _ in range(page))) for _ in range(40)]
        pages += [array("q", p) for p in pages[:10]]  # equal ids, other objects
        pages.append(array("q", [163839] * (page - 1) + [-1]))
        for extra_key, salt in ((None, None), ("lora", None), (None, "s"), ("a", "s")):
            keys = [RadixKey(p, extra_key, cache_salt=salt) for p in pages]
            new = [
                rck.bytes_child_key_at(ORIGINAL_CHILD_KEY_AT, k, 0, page) for k in keys
            ]
            old = [k.child_key(page) for k in keys]
            for i in range(len(keys)):
                for j in range(len(keys)):
                    self.assertEqual(new[i] == new[j], old[i] == old[j])
                    if new[i] == new[j]:
                        self.assertEqual(hash(new[i]), hash(new[j]))
            if extra_key is None and salt is None:
                self.assertIsInstance(new[0], bytes)
            else:
                self.assertEqual(new[0][0], old[0][0])  # the same namespace

    def test_any_token_container_keys_alike(self):
        ids = [5, 0, 163839, 7] * 8
        as_array = RadixKey(array("q", ids))
        for other in (ids, tuple(ids), array("i", ids)):
            self.assertEqual(
                rck.bytes_child_key_at(ORIGINAL_CHILD_KEY_AT, RadixKey(other), 4, 16),
                rck.bytes_child_key_at(ORIGINAL_CHILD_KEY_AT, as_array, 4, 16),
            )

    def test_single_token_pages_bigrams_and_bounds_keep_the_original(self):
        key = RadixKey(array("q", range(10, 30)))
        for offset in (0, 7):
            self.assertEqual(
                rck.bytes_child_key_at(ORIGINAL_CHILD_KEY_AT, key, offset, 1),
                key.child_key_at(offset, 1),
            )
        bigram = RadixKey(array("q", range(10, 30)), is_bigram=True)
        self.assertEqual(
            rck.bytes_child_key_at(ORIGINAL_CHILD_KEY_AT, bigram, 2, 4),
            bigram.child_key_at(2, 4),
        )
        with self.assertRaises(IndexError):
            rck.bytes_child_key_at(ORIGINAL_CHILD_KEY_AT, key, 18, 4)
        limited = RadixKey(array("q", range(32)), limit=20)
        with self.assertRaises(IndexError):
            rck.bytes_child_key_at(ORIGINAL_CHILD_KEY_AT, limited, 16, 8)


PAGE = 16


def _full_tree():
    """A FULL-only unified radix cache (Python tree core) over CPU pools."""
    from sglang.srt.mem_cache.allocator import TokenToKVPoolAllocator
    from sglang.srt.mem_cache.cache_init_params import CacheInitParams
    from sglang.srt.mem_cache.memory_pool import HybridLinearKVPool, ReqToTokenPool
    from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
    from sglang.test.tree_slots import tree_slots_of

    size = 64 * PAGE
    req_to_token_pool = ReqToTokenPool(
        size=4, max_context_len=size, device="cpu", enable_memory_saver=False
    )
    pool = HybridLinearKVPool(
        size=size,
        dtype=torch.bfloat16,
        page_size=PAGE,
        head_num=1,
        head_dim=8,
        full_attention_layer_ids=[0],
        device="cpu",
        enable_memory_saver=False,
        mamba_pool=None,
    )
    allocator = TokenToKVPoolAllocator(
        size=size, dtype=torch.bfloat16, device="cpu", kvcache=pool, need_sort=False
    )
    with envs.SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND.override("python"):
        tree = UnifiedRadixCache(
            params=CacheInitParams(
                req_to_token_pool=req_to_token_pool,
                token_to_kv_pool_allocator=allocator,
                page_size=PAGE,
                disable=False,
                tree_slots=tree_slots_of((ComponentType.FULL,)),
            )
        )
    assert type(tree.tree_core).__name__ == "UnifiedTreeCore"
    return tree, allocator


def _replay(seed):
    """Sessions whose turns extend each other, branches that diverge inside
    a page, evictions: every match's length and KV, every eviction, and the
    final tree (keys and values, children in order)."""
    from sglang.srt.mem_cache.unified_cache.component_type import (
        BASE_COMPONENT_TYPE,
    )

    tree, allocator = _full_tree()
    rng = random.Random(seed)

    def tokens(n):
        return [rng.randrange(1, 4) for _ in range(n)]

    def path_values(node_id):
        return tree.tree_core.collect_full_device_indices(
            node_id, tree.root_node_handle(None)
        ).tolist()

    sessions = [tokens(rng.randint(PAGE, 3 * PAGE)) for _ in range(3)]
    log = []
    for _ in range(150):
        s = rng.randrange(len(sessions))
        roll = rng.random()
        if roll < 0.15:
            base = sessions[s]
            sessions.append(base[: rng.randrange(len(base) + 1)] + tokens(PAGE))
            continue
        if roll < 0.25:
            evicted = tree.evict(EvictParams(num_tokens=rng.randint(1, 3) * PAGE))
            log.append(("evict", evicted.num_tokens_evicted))
            continue
        sessions[s] = sessions[s] + tokens(rng.randint(1, 2 * PAGE))
        prompt = array("q", sessions[s])
        match = tree.match_prefix(MatchPrefixParams(key=RadixKey(prompt)))
        log.append(
            ("match", match.device_prefix_len, path_values(match.last_device_node))
        )
        aligned = len(prompt) // PAGE * PAGE
        value = allocator.alloc(aligned)
        if value is None:
            tree.evict(EvictParams(num_tokens=aligned))
            value = allocator.alloc(aligned)
        if value is not None:
            result = tree.insert(
                InsertParams(key=RadixKey(prompt[:aligned]), value=value)
            )
            log.append(("insert", result.prefix_len))

    def dump(node, depth=0):
        rows = []
        for child in node.children.values():
            rows.append(
                (
                    depth,
                    child.key.token_ids.tolist(),
                    child.component_data[BASE_COMPONENT_TYPE].value.tolist(),
                )
            )
            rows += dump(child, depth + 1)
        return rows

    return log, dump(tree.tree_core.root_node)


class TestTreeWithBytesChildKeys(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        from sglang.srt.server_args import (
            ServerArgs,
            set_global_server_args_for_scheduler,
        )

        server_args = ServerArgs(model_path="dummy", page_size=PAGE)
        server_args._mamba_cache_chunk_size = PAGE
        set_global_server_args_for_scheduler(server_args)

    def test_same_matches_inserts_evictions_and_tree(self):
        for seed in range(3):
            with self.subTest(seed=seed):
                log, tree = _replay(seed)
                with bytes_child_keys():
                    new_log, new_tree = _replay(seed)
                self.assertGreater(sum(1 for e in log if e[0] == "match" and e[1]), 5)
                self.assertEqual(new_log, log)
                self.assertEqual(new_tree, tree)


class TestArrayVocabCheck(CustomTestCase):
    def _obj(self, ids, with_array=True):
        lst = kt.IdsWithArray(ids)
        if with_array:
            lst.k3_array = array("q", ids)
        return SimpleNamespace(
            input_ids=lst, input_embeds=None, positional_embed_overrides=None
        )

    def _both(self, obj, vocab=100):
        manager = SimpleNamespace(model_config=SimpleNamespace(vocab_size=vocab))
        original = TokenizerManager._validate_input_ids_in_vocab
        outcomes = []
        for check in (
            lambda: original(manager, obj),
            lambda: kt.check_vocab_on_array(original, manager, obj),
        ):
            try:
                outcomes.append(("ok", check()))
            except ValueError as error:
                outcomes.append(("error", str(error)))
        return outcomes

    def test_same_result_and_error_as_the_loop(self):
        rng = random.Random(1)
        cases = [[0, 99, 5], [7], [3, 100, 2], [-1, 5, 200], [99] * 1000]
        cases += [
            [rng.randrange(-3, 103) for _ in range(rng.randint(1, 50))]
            for _ in range(200)
        ]
        for ids in cases:
            loop, fast = self._both(self._obj(ids))
            self.assertEqual(fast, loop, ids)

    def test_falls_back_without_a_matching_array(self):
        original = mock.Mock(return_value=None)
        manager = SimpleNamespace(model_config=SimpleNamespace(vocab_size=10))
        lost = self._obj([1, 2, 3])
        del lost.input_ids[2:]  # a change drops the array
        for obj in (self._obj([1, 2], with_array=False), lost):
            kt.check_vocab_on_array(original, manager, obj)
        self.assertEqual(original.call_count, 2)


if __name__ == "__main__":
    unittest.main()
