"""SGLANG_OPT_UNIFIED_CACHE_CHUNK_INSERT_STRIDE on a real SWA UnifiedRadixCache, with
another request admitted between a long prompt's deferred chunks.

The deferral keeps a mid-prefill chunk request-owned (advance_unpublished_req)
instead of inserting it. Anything that admits or matches a prefix before the
deferred chunk is published must see a consistent or conservative tree:
  - no match onto the unpublished chunk's pages (a miss, never a stale hit);
  - no page owned twice (the admitted request never receives the deferring
    request's live pages);
  - the deferring request's live KV is never freed by the other request's
    insert, release or an eviction under pool pressure;
  - the end-of-prefill insert publishes the whole prompt (a later match hits it);
  - the tree's own sanity check holds after every step;
and with the stride off (every chunk inserted) the same interleaving only ever
matches more, never less.
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

import random
import unittest
from array import array

import torch

from sglang.srt.environ import envs
from sglang.srt.managers.req_types import FINISH_LENGTH
from sglang.srt.managers.schedule_batch import Req
from sglang.srt.mem_cache.allocator.swa import SWATokenToKVPoolAllocator
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.common import checkpoint_kv_cache, release_kv_cache
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
from sglang.test.tree_slots import tree_slots_of

PAGE, WINDOW = 16, 63
CHUNK = 96
STRIDE = 512  # several chunks per stride: most mid-prefill inserts are deferred


def _tokens(seed: int, n: int) -> list[int]:
    rng = random.Random(seed)
    return [rng.randrange(1, 50000) for _ in range(n)]


class _World:
    def __init__(self, *, full_tokens: int = 8192, swa_tokens: int = 8192):
        set_global_server_args_for_scheduler(
            ServerArgs(model_path="dummy", page_size=PAGE)
        )
        self.rtp = ReqToTokenPool(
            size=16, max_context_len=8192, device="cpu", enable_memory_saver=False
        )
        kv = SWAKVPool(
            size=full_tokens,
            size_swa=swa_tokens,
            page_size=PAGE,
            dtype=torch.bfloat16,
            head_num=1,
            head_dim=8,
            swa_attention_layer_ids=[0, 2],
            full_attention_layer_ids=[1],
            device="cpu",
        )
        self.alloc = SWATokenToKVPoolAllocator(
            size=full_tokens,
            size_swa=swa_tokens,
            page_size=PAGE,
            dtype=torch.bfloat16,
            device="cpu",
            kvcache=kv,
            need_sort=False,
        )
        self.cache = UnifiedRadixCache(
            params=CacheInitParams(
                req_to_token_pool=self.rtp,
                token_to_kv_pool_allocator=self.alloc,
                page_size=PAGE,
                disable=False,
                sliding_window_size=WINDOW,
                tree_slots=tree_slots_of(
                    (ComponentType.FULL, ComponentType.SWA), window=WINDOW
                ),
                eviction_policy="lru",
            )
        )
        self.n = 0

    def _pages(self, n: int) -> torch.Tensor:
        aligned = (n + PAGE - 1) // PAGE * PAGE
        self.alloc.evict_to_free_tokens(self.cache, aligned)
        full = self.alloc.full_attn_allocator.alloc(aligned)
        swa = self.alloc.swa_attn_allocator.alloc(aligned)
        assert full is not None and swa is not None, "pool exhausted"
        self.alloc.set_full_to_swa_mapping(full, swa)
        return full[:n]

    def admit(self, tokens: list[int]) -> Req:
        req = Req(
            rid=f"r{self.n}",
            origin_input_text="",
            origin_input_ids=array("q", tokens),
            sampling_params=SamplingParams(temperature=0, max_new_tokens=1),
        )
        self.n += 1
        self.rtp.alloc([req])
        req.init_next_round_input(tree_cache=self.cache)
        req.lock = self.cache.lock(req.last_node)
        cached = req.prefix_len
        if cached:
            self.rtp.write(
                (req.kv.req_pool_idx, slice(0, cached)),
                self.cache.prefix_device_indices(req),
            )
        req.kv.kv_committed_len = req.kv.kv_allocated_len = cached
        req._pos = cached
        req._published = cached
        return req

    def chunk(self, req: Req) -> bool:
        """Prefill the next chunk; True while more chunks remain (then the
        mid-prefill checkpoint ran, deferred or not)."""
        n = len(req.origin_input_ids)
        pos = req._pos
        end = min(pos + CHUNK, n)
        req.prefix_len, req.extend_end = pos, end
        self.rtp.write((req.kv.req_pool_idx, slice(pos, end)), self._pages(end - pos))
        req.kv.kv_committed_len = req.kv.kv_allocated_len = end
        req._pos = end
        if end < n:
            # What the tree may publish of this request: with the stride, a chunk
            # that crosses a stride boundary inserts up to its own end; the others
            # stay request-owned (checkpoint_kv_cache).
            stride = envs.SGLANG_OPT_UNIFIED_CACHE_CHUNK_INSERT_STRIDE.get()
            if not stride or end // stride != pos // stride:
                req._published = end
            checkpoint_kv_cache(req, self.cache, mid_prefill=True)
            req.init_next_round_input()
            return True
        return False

    def finish(self, req: Req) -> None:
        req.output_ids.append(7)
        checkpoint_kv_cache(req, self.cache)
        req.finished_reason = FINISH_LENGTH(length=0)
        release_kv_cache(req, self.cache, checkpoint=True)

    def live(self, req: Req) -> set[int]:
        row = self.rtp.req_to_token[req.kv.req_pool_idx, : req._pos]
        return set(int(x) for x in row.tolist())

    def live_pages(self, req: Req) -> set[int]:
        return {slot // PAGE for slot in self.live(req)}

    def free_full(self) -> set[int]:
        """Free full-attention page ids (the allocator's free / release lists)."""
        a = self.alloc.full_attn_allocator
        pages = set(int(p) for p in a.free_pages.tolist())
        if hasattr(a, "release_pages") and a.release_pages is not None:
            pages |= set(int(p) for p in a.release_pages.tolist())
        return pages


class TestDeferChunkInsertInterleave(unittest.TestCase):
    PROMPT = 1600  # 17 chunks of 96, 3 stride boundaries at 512

    def _run(self, stride: int, *, pressure: bool):
        with (
            envs.SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND.override("python"),
            envs.SGLANG_OPT_UNIFIED_CACHE_CHUNK_INSERT_STRIDE.override(stride),
        ):
            w = _World(full_tokens=4096 if pressure else 8192)
            a_tokens = _tokens(1, self.PROMPT)
            a = w.admit(a_tokens)
            hits = []
            step = 0
            while w.chunk(a):
                step += 1
                if step % 3:
                    continue
                # Between A's chunks: B shares A's prompt up to here, then diverges.
                done = a._pos
                b_tokens = a_tokens[:done] + _tokens(1000 + step, 200)
                b = w.admit(b_tokens)
                hits.append(b.prefix_len)
                # (1) B never matches past what A has published: with the stride
                # on, the end of the last chunk that crossed a stride boundary.
                if stride:
                    self.assertLessEqual(b.prefix_len, a._published)
                a_live = w.live(a)
                # (2) B's matched prefix may be tree-owned pages A also maps
                # (shared), but nothing B allocates is one of A's live pages.
                matched = set(
                    int(x)
                    for x in w.rtp.req_to_token[b.kv.req_pool_idx, : b.prefix_len]
                )
                while w.chunk(b):
                    pass
                b_new = w.live(b) - matched
                self.assertFalse(b_new & a_live, f"step {step}: double allocation")
                w.finish(b)
                if pressure:
                    w.alloc.evict_to_free_tokens(w.cache, 2048)
                # (3) A's live KV survives B's insert, release and the eviction.
                self.assertFalse(
                    w.live_pages(a) & w.free_full(),
                    f"step {step}: A's live KV was freed",
                )
                w.cache.sanity_check()
            w.finish(a)
            w.cache.sanity_check()
            # (4) The end-of-prefill insert published the whole prompt.
            c = w.admit(a_tokens + [5, 6, 7])
            final_hit = c.prefix_len
            return hits, final_hit

    def test_deferred_chunks_are_conservative_and_safe(self):
        for pressure in (False, True):
            with self.subTest(pressure=pressure):
                on_hits, on_final = self._run(STRIDE, pressure=pressure)
                off_hits, off_final = self._run(0, pressure=pressure)
                self.assertTrue(on_hits)
                # Deferral only ever matches less (or equal) between chunks.
                for on, off in zip(on_hits, off_hits):
                    self.assertLessEqual(on, off)
                # ... and not vacuously: some mid-prompt match was shortened.
                self.assertTrue(any(on < off for on, off in zip(on_hits, off_hits)))
                if not pressure:
                    self.assertEqual(on_final, off_final)
                    self.assertGreaterEqual(on_final, self.PROMPT // PAGE * PAGE - PAGE)


if __name__ == "__main__":
    unittest.main()
