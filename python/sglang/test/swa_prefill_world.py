"""A real hybrid-SWA ``UnifiedRadixCache`` on CPU pools, driven through the
PD-prefill tree-cache calls, for tests of the SWA cache policies on any tree
core (the Python core and the Rust cores alike)."""

from __future__ import annotations

import random
from array import array
from types import SimpleNamespace

import torch

from sglang.srt.managers.req_types import FINISH_LENGTH
from sglang.srt.managers.schedule_batch import Req
from sglang.srt.mem_cache.allocator.swa import SWATokenToKVPoolAllocator
from sglang.srt.mem_cache.base_prefix_cache import MatchPrefixParams
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.common import checkpoint_kv_cache, release_kv_cache
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.static_kv_storage import kv_storage_of
from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
from sglang.test.tree_slots import tree_slots_of

# A 2047-token window on 512-token pages, scaled 1/32: a window spans 4 pages.
PAGE, WINDOW = 16, 63


class PrefillWorld:
    """A real UnifiedRadixCache driven through the PD-prefill tree-cache calls:
    admission match + lock, per-chunk alloc and checkpoint_kv_cache, the final
    checkpoint_kv_cache, then release_kv_cache once the transfer is done."""

    def __init__(self, *, full_tokens: int, swa_tokens: int):
        set_global_server_args_for_scheduler(
            ServerArgs(model_path="dummy", page_size=PAGE)
        )
        self.req_to_token_pool = ReqToTokenPool(
            size=16, max_context_len=8192, device="cpu", enable_memory_saver=False
        )
        kv_pool = SWAKVPool(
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
        self.allocator = SWATokenToKVPoolAllocator(
            size=full_tokens,
            size_swa=swa_tokens,
            page_size=PAGE,
            dtype=torch.bfloat16,
            device="cpu",
            kvcache=kv_pool,
            need_sort=False,
        )
        # As the cache builder does: the storage owns the window's kept tail.
        kv_storage_of(self.req_to_token_pool, self.allocator).bind_window_retention(
            WINDOW, None
        )
        self.cache = UnifiedRadixCache(
            params=CacheInitParams(
                req_to_token_pool=self.req_to_token_pool,
                token_to_kv_pool_allocator=self.allocator,
                page_size=PAGE,
                disable=False,
                sliding_window_size=WINDOW,
                tree_slots=tree_slots_of(
                    (ComponentType.FULL, ComponentType.SWA), window=WINDOW
                ),
                eviction_policy="lru",
            )
        )
        self.rid = 0

    def _alloc(self, n: int) -> torch.Tensor:
        aligned = (n + PAGE - 1) // PAGE * PAGE
        self.allocator.evict_to_free_tokens(self.cache, aligned)
        a = self.allocator
        full = a.full_attn_allocator.alloc(aligned)
        swa = a.swa_attn_allocator.alloc(aligned)
        assert full is not None and swa is not None, "pool exhausted"
        a.set_full_to_swa_mapping(full, swa)
        return full[:n]

    def prefill(
        self,
        tokens: list[int],
        chunk: int,
        media: tuple[int, int] | None = None,
        *,
        decode: int = 0,
        output: int = 7,
    ) -> int:
        """Returns the cached prefix length. ``decode`` output tokens (the first is
        ``output``) get KV before the request finishes, so they enter the tree.
        ``media`` is the [start, end) token span of one multimodal item."""
        req = Req(
            rid=f"r{self.rid}",
            origin_input_text="",
            origin_input_ids=array("q", tokens),
            sampling_params=SamplingParams(temperature=0, max_new_tokens=1),
        )
        if media is not None:
            # Only the item token offsets (inclusive) matter to the cache.
            req.multimodal_inputs = SimpleNamespace(
                mm_items=[SimpleNamespace(offsets=[(media[0], media[1] - 1)])]
            )
        self.rid += 1
        self.req_to_token_pool.alloc([req])
        req.init_next_round_input(tree_cache=self.cache)
        req.lock = self.cache.lock(req.last_node)
        cached = req.prefix_len
        row = req.kv.req_pool_idx
        if cached:
            self.req_to_token_pool.write(
                (row, slice(0, cached)), self.cache.prefix_device_indices(req)
            )
        req.kv.kv_committed_len = req.kv.kv_allocated_len = cached
        pos = cached
        while pos < len(tokens):
            end = min(pos + chunk, len(tokens))
            req.prefix_len, req.extend_end = pos, end
            self.req_to_token_pool.write((row, slice(pos, end)), self._alloc(end - pos))
            req.kv.kv_committed_len = req.kv.kv_allocated_len = end
            pos = end
            if pos < len(tokens):
                checkpoint_kv_cache(req, self.cache)
                req.init_next_round_input()
        req.output_ids.append(output)
        checkpoint_kv_cache(req, self.cache)
        if decode:
            n = len(tokens)
            # The first slots continue the prompt's last page.
            rem = min(-n % PAGE, decode)
            parts = []
            if rem:
                last = self.req_to_token_pool.req_to_token[row, n - 1 : n]
                parts.append(last + torch.arange(1, rem + 1, dtype=last.dtype))
            if decode > rem:
                parts.append(self._alloc(decode - rem).to(torch.int32))
            self.req_to_token_pool.write((row, slice(n, n + decode)), torch.cat(parts))
            req.output_ids.extend([output + 1] * (decode - 1))
            req.kv.kv_committed_len = req.kv.kv_allocated_len = n + decode
        req.finished_reason = FINISH_LENGTH(length=0)
        release_kv_cache(req, self.cache, checkpoint=True)
        return cached

    def match(self, tokens: list[int]):
        return self.cache.match_prefix(
            MatchPrefixParams(
                key=RadixKey(array("q", tokens), None, limit=len(tokens) - 1)
            )
        )


def random_tokens(seed: int, n: int) -> list[int]:
    """``n`` token ids drawn from ``seed``; the same seed gives the same prompt."""
    rng = random.Random(seed)
    return [rng.randrange(1, 50000) for _ in range(n)]


# The stale-window scenarios: 96-token chunks (1.5 windows, as 3072-token chunks
# against a 2047-token window) and prefixes of 1025 tokens.
STALE_CHUNK = 96
STALE_PREFIX = 1024 + 1


def session_hits(
    world: PrefillWorld,
    sessions: int,
    *,
    prefix_len: int = STALE_PREFIX,
    chunk: int = STALE_CHUNK,
) -> int:
    """Sessions whose revisit hits the full (page-floored) prefix: ``sessions``
    prefixes prefilled once each, then revisited in order. The SWA pool is sized
    to fit every tail but not every prefix's stale chunk-boundary windows."""
    prefixes = [random_tokens(100 + s, prefix_len) for s in range(sessions)]
    for prefix in prefixes:
        world.prefill(prefix, chunk)
    hits = [world.prefill(prefix, chunk) for prefix in prefixes]
    world.cache.sanity_check()
    return sum(1 for hit in hits if hit == prefix_len // PAGE * PAGE)


def conversation_hits(
    world: PrefillWorld, conversations: int, turns: int, *, chunk: int = STALE_CHUNK
) -> int:
    """Revisits that hit the previous turn's whole prompt. Each turn's prompt is
    the previous prompt plus three pages, and its output token completes a page
    that the next turn does not send back, so every turn leaves an abandoned
    output leaf."""
    prompts = [random_tokens(200 + c, 8 * PAGE - 1) for c in range(conversations)]
    hits = 0
    for turn in range(turns):
        for c in range(conversations):
            # The previous turn's prompt ends one token before a page boundary.
            previous = len(prompts[c]) - 3 * PAGE
            cached = world.prefill(prompts[c], chunk, decode=1)
            hits += turn > 0 and cached == previous // PAGE * PAGE
            prompts[c] = prompts[c] + random_tokens(1000 * c + turn, 3 * PAGE)
    world.cache.sanity_check()
    return hits
