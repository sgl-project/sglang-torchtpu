"""A checkpoint insert walks the request's protected prefix by parent links from
its anchor instead of matching the key from the root; the tree it leaves must be
the one the root walk leaves.

Agentic sessions grow by turns and prefill in chunks, so each checkpoint re-walks
a long locked prefix of many nodes. Its key now starts there."""

import random
import unittest
from array import array
from unittest import mock

import torch
from swa_cache_world import PAGE, WINDOW, KVWorld

from sglang.srt.managers.req_types import FINISH_LENGTH
from sglang.srt.managers.schedule_batch import Req
from sglang.srt.mem_cache.allocation import retire_window
from sglang.srt.mem_cache.base_prefix_cache import InsertParams
from sglang.srt.mem_cache.common import checkpoint_kv_cache, release_kv_cache
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.mem_cache.unified_cache.unified_tree_core import UnifiedTreeCore
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

FULL, SWA = ComponentType.FULL, ComponentType.SWA


class _SessionWorld(KVWorld):
    """Turns driven as the scheduler drives them (admission match + lock,
    chunked prefill with a checkpoint after every chunk, decode, release), one
    step per next() so several requests interleave on one tree."""

    def turn(self, prompt, *, chunk, decode):
        req = Req(
            rid=f"r{self.rid}",
            origin_input_text="",
            origin_input_ids=array("q", prompt),
            sampling_params=SamplingParams(temperature=0, max_new_tokens=1 << 20),
        )
        self.rid += 1
        self.req_to_token_pool.alloc([req])
        req.init_next_round_input(tree_cache=self.cache)
        req.lock = self.cache.lock(req.last_node)
        row, pos = req.kv.req_pool_idx, req.prefix_len
        if pos:
            self.req_to_token_pool.write(
                (row, slice(0, pos)), self.cache.prefix_device_indices(req)
            )
        while pos < len(prompt):
            end = min(pos + chunk, len(prompt))
            req.prefix_len, req.extend_end = pos, end
            self.req_to_token_pool.write(
                (row, slice(pos, end)), self._alloc(prompt[pos:end], pos)
            )
            req.kv.kv_committed_len = req.kv.kv_allocated_len = end
            pos = end
            if pos < len(prompt):
                checkpoint_kv_cache(req, self.cache, mid_prefill=True)
                req.init_next_round_input()
                yield
        req.output_ids.append(self._next_token(req))
        checkpoint_kv_cache(req, self.cache)
        yield
        for _ in range(decode):
            self.decode_step(req)
        retire_window(req, req.seqlen - 1, self.cache)
        req.finished_reason = FINISH_LENGTH(length=0)
        release_kv_cache(req, self.cache, checkpoint=True)
        yield list(prompt) + list(req.output_ids[:-1])


def _tokens(rng, n):
    return [rng.randrange(1, 50000) for _ in range(n)]


def _run_sessions(seed, *, anchor, swa_tokens):
    """Interleave growing sessions, branches off a shared prefix, and evictions;
    return the tree's state and how many inserts took the anchor path."""
    rng = random.Random(seed)
    w = _SessionWorld(full_tokens=1 << 15, swa_tokens=swa_tokens)
    shared = _tokens(rng, 5 * PAGE + 3)
    histories = [shared + _tokens(rng, rng.randrange(1, 4 * PAGE)) for _ in range(3)]
    live = {}
    taken = []
    real = UnifiedTreeCore._protected_anchor_path

    def path(core, params, key_len):
        found = real(core, params, key_len) if anchor else None
        taken.append(found is not None)
        return found

    with mock.patch.object(UnifiedTreeCore, "_protected_anchor_path", path):
        for _ in range(60):
            idle = [s for s in range(len(histories)) if s not in live]
            if idle and (not live or rng.random() < 0.4):
                s = rng.choice(idle)
                prompt = histories[s] + _tokens(rng, rng.randrange(1, 3 * PAGE))
                live[s] = w.turn(
                    prompt,
                    chunk=rng.choice([2, 3, 5]) * PAGE,
                    decode=rng.randrange(1, 2 * WINDOW),
                )
            s = rng.choice(sorted(live))
            out = next(live[s])
            if out is not None:
                histories[s] = out
                del live[s]
            if rng.random() < 0.25:
                w.evict(swa_tokens=rng.choice([PAGE, 4 * PAGE, 10**6]))
        for s in list(live):
            for out in live.pop(s):
                if out is not None:
                    histories[s] = out
    w.cache.sanity_check()
    return _state(w.cache.tree_core), sum(taken)


def _values(value):
    return value.tolist() if isinstance(value, torch.Tensor) else value


def _state(core):
    """Every node by its root path, plus the access order and LRU lists, in
    terms that do not depend on node ids or the global access clock."""
    nodes = {}
    order = []

    def visit(node, start):
        name = (start, tuple(node.key.token_ids))
        cd = node.component_data
        nodes[name] = (
            _values(cd[FULL].value),
            _values(cd[SWA].value),
            node.priority,
            node.hit_count,
            node.output_offset,
            node.evicted,
            cd[FULL].lock_ref,
            cd[SWA].lock_ref,
        )
        order.append((node.last_access_time, name))
        for child in sorted(node.children.values(), key=lambda n: n.id):
            visit(child, start + len(node.key))

    visit(core.root_node, 0)
    by_id = {}

    def index(node, start):
        by_id[node.id] = (start, tuple(node.key.token_ids))
        for child in node.children.values():
            index(child, start + len(node.key))

    index(core.root_node, 0)
    lrus = {}
    for ct, lru in core.lru_lists.items():
        pt = lru._pt
        seq = []
        x = lru.head.lru_next[pt]
        while x is not None and x is not lru.tail:
            if x is not lru.mid and x is not lru.cursor:
                seq.append(by_id.get(x.id, ("gone", x.id)))
            x = x.lru_next[pt]
        lrus[ct] = seq
    return nodes, [name for _, name in sorted(order)], lrus


class TestInsertAnchorPath(unittest.TestCase):
    def test_sessions_leave_the_tree_the_root_walk_leaves(self):
        used = 0
        for seed in range(12):
            for swa_tokens in (1 << 15, 24 * PAGE):
                with self.subTest(seed=seed, swa_tokens=swa_tokens):
                    walked, n_root = _run_sessions(
                        seed, anchor=False, swa_tokens=swa_tokens
                    )
                    anchored, n_anchor = _run_sessions(
                        seed, anchor=True, swa_tokens=swa_tokens
                    )
                    self.assertEqual(n_root, 0)
                    used += n_anchor
                    self.assertEqual(anchored[0], walked[0])
                    self.assertEqual(anchored[1], walked[1])
                    self.assertEqual(anchored[2], walked[2])
        self.assertGreater(used, 100)

    def _world_with_chain(self):
        w = _SessionWorld(full_tokens=1 << 14, swa_tokens=1 << 14)
        rng = random.Random(7)
        prompt = _tokens(rng, 9 * PAGE)
        for _ in w.turn(prompt, chunk=2 * PAGE, decode=3):
            pass
        return w, prompt

    def test_falls_back_unless_the_anchor_ends_the_protected_prefix(self):
        w, prompt = self._world_with_chain()
        core = w.cache.tree_core
        match = w.match(prompt + [1])
        anchor = match.last_device_node
        n = match.device_prefix_len
        self.assertGreater(n, 2 * PAGE)
        node, depth = core.node_by_id(anchor), 0
        while node is not core.root_node:
            node, depth = node.parent, depth + 1

        def path(prev, key_len, node_id=anchor):
            return core._protected_anchor_path(
                InsertParams(prev_prefix_len=prev, anchor_node_id=node_id), key_len
            )

        found = path(n, n + PAGE)
        self.assertEqual(len(found), depth)
        self.assertEqual(found[-1].id, anchor)
        self.assertEqual(sum(len(x.key) for x in found), n)
        for prev, key_len, node_id in [
            (n, n + PAGE, None),  # no anchor
            (0, n + PAGE, anchor),  # nothing protected
            (n - PAGE, n + PAGE, anchor),  # the anchor ends elsewhere
            (n, n - PAGE, anchor),  # a key shorter than the prefix
            (n, n + PAGE, 10**9),  # a node no longer in the tree
        ]:
            with self.subTest(prev=prev, key_len=key_len, node_id=node_id):
                self.assertIsNone(path(prev, key_len, node_id))

    def test_insert_reads_the_key_in_place(self):
        """No walk copies the rest of the key at each node."""
        w, prompt = self._world_with_chain()
        key = RadixKey(array("q", prompt + _tokens(random.Random(8), PAGE)))
        value = torch.arange(len(key), dtype=torch.int64) + (1 << 13)
        calls = []
        real = RadixKey.__getitem__

        def counted(self, idx):
            calls.append(idx)
            return real(self, idx)

        with mock.patch.object(RadixKey, "__getitem__", counted):
            w.cache.tree_core.begin_insert(InsertParams(key=key, value=value))
            w.cache.tree_core.end_insert()
        # page_aligned once, and the new tail once.
        self.assertLessEqual(len(calls), 2)


if __name__ == "__main__":
    unittest.main()
