"""CPU checks of the Rust TreeCore on TPU (sglang_tpu/rust_tree_core.py).

DSV4.1 on TPU keeps a FULL-only tree whose index tensors live on the host
req_to_token table while the allocator reports device "tpu". The caches here
reproduce that split with an allocator that reports a device neither the
registry nor the native binding accepts ("meta"), over a host pool.

- selection: the gate, the registry fallback it lifts and the reasons it keeps;
- op-trace differential: one generated serving-shaped op stream (admit = match
  + lock, finish = insert + unlock, probes, evictions) applied in lockstep to a
  Python-core cache and a Rust-core cache, comparing every observation: prefix
  lengths, matched KV indices, the matched path's node key spans, cache sizes,
  eviction totals and the freed indices in order;
- served-order scheduler replay: SPF calc_priority + admission over a waiting
  queue with the DSV4.1 match options on, comparing the admitted order and
  every request's prefix.
"""

from __future__ import annotations

import collections
import os
import random
import unittest
from array import array
from typing import Optional
from unittest import mock

import torch

from sglang.srt.environ import envs
from sglang.srt.mem_cache.allocator import TokenToKVPoolAllocator
from sglang.srt.mem_cache.base_prefix_cache import (
    EvictParams,
    InsertParams,
    MatchPrefixParams,
)
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool, ReqToTokenPool
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.unified_cache import tree_core_registry as registry
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang.test.tree_slots import tree_slots_of
from sglang_tpu import rust_tree_core
from sglang_tpu.rust_tree_core import (
    RUST_TPU_BACKEND,
    register_rust_tpu_tree_cores,
    resolve_rust_tpu_backend,
)

register_cpu_ci(est_time=120, suite="base-a-test-cpu")

# The allocator's device as the cache sees it on TPU: neither CPU nor CUDA.
_ACCEL = torch.device("meta")


def _rust_available() -> Optional[str]:
    try:
        from sglang.srt.mem_cache.rust_tree_core import extension  # noqa: F401
    except Exception as exc:  # noqa: BLE001
        return f"Rust TreeCore extension unavailable: {exc!r}"
    return None


_SKIP = _rust_available()


class _Accelerator:
    """The allocator, reporting the accelerator's device like a TPU pool."""

    def __init__(self, allocator):
        self._allocator = allocator
        self.device = _ACCEL

    def __getattr__(self, name):
        if name == "_allocator":  # copy.copy probes before __dict__ exists
            raise AttributeError(name)
        return getattr(self._allocator, name)


def _cache_params(page_size: int, kv_size: int, max_context_len: int):
    set_global_server_args_for_scheduler(
        ServerArgs(model_path="dummy", page_size=page_size)
    )
    rtp = ReqToTokenPool(
        size=64,
        max_context_len=max_context_len,
        device="cpu",
        enable_memory_saver=False,
    )
    pool = MHATokenToKVPool(
        size=kv_size,
        page_size=page_size,
        dtype=torch.bfloat16,
        head_num=1,
        head_dim=8,
        layer_num=1,
        device="cpu",
        enable_memory_saver=False,
    )
    allocator = TokenToKVPoolAllocator(
        size=kv_size, dtype=torch.bfloat16, device="cpu", kvcache=pool, need_sort=False
    )
    from sglang.srt.mem_cache.static_kv_storage import kv_storage_of

    kv_storage_of(rtp, allocator).bind_window_retention(None, {})
    params = CacheInitParams(
        req_to_token_pool=rtp,
        token_to_kv_pool_allocator=_Accelerator(allocator),
        page_size=page_size,
        disable=False,
        tree_slots=tree_slots_of((ComponentType.FULL,)),
    )
    return params, allocator, rtp


def build_cache(
    backend: str,
    *,
    page_size: int = 4,
    kv_size: int = 4096,
    max_context_len: int = 8192,
):
    """A FULL-only cache on the given TreeCore backend, TPU-shaped devices."""
    register_rust_tpu_tree_cores()
    params, allocator, rtp = _cache_params(page_size, kv_size, max_context_len)
    params.tree_core_backend = backend
    cache = UnifiedRadixCache(params=params)
    return cache, allocator, rtp


# ---------------------------------------------------------------------------
# Op-trace differential
# ---------------------------------------------------------------------------


class _Runner:
    """One cache under the op stream; every op returns a comparable observation."""

    def __init__(
        self, backend: str, page_size: int, kv_size: int, max_context_len: int
    ):
        self.cache, self.allocator, _ = build_cache(
            backend,
            page_size=page_size,
            kv_size=kv_size,
            max_context_len=max_context_len,
        )
        self.page = page_size
        self.freed: list[torch.Tensor] = []
        free, alloc = self.allocator.free, self.allocator.alloc
        # Slot ownership, so a double free (or a free of a tree-owned slot)
        # fails the harness itself.
        is_free = torch.ones(kv_size + 1, dtype=torch.bool)
        is_free[0] = False

        def checked_alloc(n):
            out = alloc(n)
            if out is not None:
                assert not bool(is_free[out].logical_not().any()), (
                    "allocated a live slot"
                )
                is_free[out] = False
            return out

        def recording_free(free_index):
            idx = free_index.detach().to("cpu", torch.int64)
            assert not bool(is_free[idx].any()), "double free"
            is_free[idx] = True
            self.freed.append(idx.clone())
            return free(free_index)

        self.allocator.alloc = checked_alloc
        self.allocator.free = recording_free
        self.is_free = is_free
        self.held: dict[int, tuple] = {}  # request id -> (lock, prefix indices)

    def _sizes(self):
        c = self.cache
        return (
            c.evictable_size(),
            c.protected_size(),
            c.full_evictable_size(),
            c.full_protected_size(),
            self.allocator.available_size(),
        )

    def check_ownership(self):
        """No slot the tree holds is on the allocator's free list."""
        held = self.cache.tree_core.all_values_flatten().to("cpu", torch.int64)
        assert not bool(self.is_free[held].any()), "the tree holds a freed slot"

    def _take_freed(self):
        out = torch.cat(self.freed) if self.freed else torch.empty(0, dtype=torch.int64)
        self.freed = []
        return out

    def _match(self, tokens):
        r = self.cache.match_prefix(MatchPrefixParams(key=RadixKey(array("q", tokens))))
        n = r.device_prefix_len
        indices = self.cache.path_device_indices(r.last_device_node)[:n]
        path = self.cache.tree_core.collect_path_info([r.last_device_node])[0]
        spans = tuple(
            (p.path_start, p.path_end, p.full_value_len, p.num_children) for p in path
        )
        return r, (n, r.host_hit_length, r.full_kv_hit_length, indices, spans)

    def _alloc(self, n):
        if n <= 0:
            return torch.empty(0, dtype=torch.int64), 0
        short = n - self.allocator.available_size()
        evicted = 0
        if short > 0:
            evicted = self.cache.evict(EvictParams(num_tokens=short)).num_tokens_evicted
        if self.allocator.available_size() < n:
            return None, evicted
        return self.allocator.alloc(n), evicted

    def apply(self, op):
        kind = op[0]
        if kind == "admit":
            _, rid, tokens = op
            r, obs = self._match(tokens)
            lock = self.cache.lock(r.last_device_node)
            self.held[rid] = (lock, obs[3], tokens)
            out = ("admit", obs)
        elif kind == "finish":
            _, rid, tokens = op
            lock, prefix, _ = self.held.pop(rid)
            n = len(tokens) - len(tokens) % self.page
            new, evicted = self._alloc(n - len(prefix))
            if new is None:
                result = ("no_space", evicted)
            else:
                value = torch.cat([prefix, new])[:n]
                # Host req_to_token rows are int32 on TPU.
                value = value.to(torch.int32)
                # The locked prefix is the tree's: as serving passes the
                # request's cache_protected_len.
                res = self.cache.insert(
                    InsertParams(
                        key=RadixKey(array("q", tokens[:n])),
                        value=value,
                        prev_prefix_len=len(prefix),
                    )
                )
                result = ("inserted", res.prefix_len, evicted)
            self.cache.unlock(lock)
            out = ("finish", result)
        elif kind == "probe":
            _, tokens = op
            out = ("probe", self._match(tokens)[1])
        elif kind == "evict":
            _, n = op
            out = (
                "evict",
                self.cache.evict(EvictParams(num_tokens=n)).num_tokens_evicted,
            )
        else:
            raise ValueError(kind)
        self.check_ownership()
        return out + (self._sizes(), self._take_freed())


def serving_ops(seed: int, n_ops: int, page: int, sessions: int = 12, vocab: int = 50):
    """A DSV4.1-shaped op stream: agent sessions sharing a system prompt, each
    turn appending a few pages to its context, admitted (match + lock) and
    finished (insert + unlock) with others in flight; forks off random turns;
    probes at unaligned lengths; explicit evictions."""
    rng = random.Random(seed)
    system = [rng.randrange(1, vocab) for _ in range(rng.randrange(1, 4) * page)]
    ctx = {s: list(system) for s in range(sessions)}
    in_flight: dict[int, list[int]] = {}
    next_rid = 0
    ops = 0
    while ops < n_ops:
        roll = rng.random()
        if roll < 0.35 and len(in_flight) < 6:
            s = rng.randrange(sessions)
            if any(t is ctx[s] for t in in_flight.values()):
                continue
            toks = ctx[s]
            toks += [
                rng.randrange(1, vocab)
                for _ in range(rng.randrange(1, 4) * page + rng.randrange(page))
            ]
            if len(toks) > 6000:
                toks[:] = list(system)
                continue
            in_flight[next_rid] = toks
            yield ("admit", next_rid, list(toks))
            next_rid += 1
        elif roll < 0.70 and in_flight:
            rid = rng.choice(sorted(in_flight))
            toks = in_flight.pop(rid)
            toks += [rng.randrange(1, vocab) for _ in range(rng.randrange(0, 2 * page))]
            yield ("finish", rid, list(toks))
        elif roll < 0.80:
            s = rng.randrange(sessions)
            base = ctx[s]
            cut = rng.randrange(0, len(base) + 1)
            yield (
                "probe",
                base[:cut]
                + [rng.randrange(1, vocab) for _ in range(rng.randrange(0, page))],
            )
        elif roll < 0.88:
            # Fork: a session restarts from a random point of another.
            a, b = rng.randrange(sessions), rng.randrange(sessions)
            if any(t is ctx[a] for t in in_flight.values()):
                continue
            src = ctx[b]
            ctx[a] = src[: rng.randrange(0, len(src) // page + 1) * page]
            continue
        else:
            yield ("evict", rng.randrange(1, 40) * page)
        ops += 1
    for rid in sorted(in_flight):
        yield ("finish", rid, list(in_flight[rid]))


def assert_same(test, a, b, where):
    if isinstance(a, torch.Tensor):
        test.assertTrue(
            isinstance(b, torch.Tensor)
            and a.numel() == b.numel()
            and torch.equal(a, b),
            f"{where}: tensor {a[:8].tolist()}.. ({a.numel()}) vs {b[:8].tolist() if isinstance(b, torch.Tensor) else b}..",
        )
    elif isinstance(a, (tuple, list)):
        test.assertEqual(len(a), len(b), f"{where}: {a!r} vs {b!r}")
        for i, (x, y) in enumerate(zip(a, b)):
            assert_same(test, x, y, f"{where}[{i}]")
    else:
        test.assertEqual(a, b, where)


def run_differential(test, seed, n_ops, page, kv_size, backend_b=RUST_TPU_BACKEND):
    a = _Runner("python", page, kv_size, 8192)
    b = _Runner(backend_b, page, kv_size, 8192)
    test.assertEqual(type(a.cache.tree_core).__name__, "UnifiedTreeCore")
    test.assertEqual(type(b.cache.tree_core).__name__, "RustTpuTreeCore")
    counts = collections.Counter()
    for i, op in enumerate(serving_ops(seed, n_ops, page)):
        assert_same(test, a.apply(op), b.apply(op), f"seed {seed} op {i} {op[0]}")
        counts[op[0]] += 1
    return counts


def _rust_env(**overrides):
    """os.environ without any SGLANG_TPU_DSV41_RUST_TREE_CORE* key, plus overrides
    (so an ambient gate cannot leak into a test)."""
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith("SGLANG_TPU_DSV41_RUST_TREE_CORE")
    }
    env.update(overrides)
    return mock.patch.dict(os.environ, env, clear=True)


@unittest.skipIf(_SKIP, _SKIP or "")
class TestRustTpuSelection(CustomTestCase):
    def _params(self):
        return _cache_params(4, 1024, 1024)[0]

    def test_default_off_keeps_the_registry_fallback(self):
        params = self._params()
        self.assertEqual(registry.resolve_tree_core_backend("rust", params), "python")
        self.assertIn(
            "does not support device meta", registry._rust_fallback_reason(params)
        )
        with envs.SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND.override("rust"):
            self.assertEqual(
                resolve_rust_tpu_backend(
                    registry.resolve_tree_core_backend, "rust", params
                ),
                "python",
            )

    def test_gate_selects_rust_tpu(self):
        params = self._params()
        with mock.patch.dict(os.environ, {"SGLANG_TPU_DSV41_RUST_TREE_CORE": "1"}):
            self.assertEqual(
                resolve_rust_tpu_backend(
                    registry.resolve_tree_core_backend, "rust", params
                ),
                RUST_TPU_BACKEND,
            )
            # An explicit Python selection stays Python.
            self.assertEqual(
                resolve_rust_tpu_backend(
                    registry.resolve_tree_core_backend, "python", params
                ),
                "python",
            )

    def test_gate_keeps_the_other_fallbacks(self):
        params = self._params()
        params.enable_session_radix_cache = True
        with mock.patch.dict(os.environ, {"SGLANG_TPU_DSV41_RUST_TREE_CORE": "1"}):
            self.assertEqual(
                resolve_rust_tpu_backend(
                    registry.resolve_tree_core_backend, "rust", params
                ),
                "python",
            )

    def test_named_backend_keeps_the_fallbacks(self):
        params = self._params()
        params.enable_session_radix_cache = True
        for name in (RUST_TPU_BACKEND,):
            self.assertEqual(
                resolve_rust_tpu_backend(
                    registry.resolve_tree_core_backend, name, params
                ),
                "python",
            )
        params.enable_session_radix_cache = False
        self.assertEqual(
            resolve_rust_tpu_backend(
                registry.resolve_tree_core_backend, RUST_TPU_BACKEND, params
            ),
            RUST_TPU_BACKEND,
        )

    def test_construction_shim_keeps_the_allocator_type(self):
        # Type-based checks (the joint-LRU one) must see the same allocator.
        from sglang.srt.mem_cache.unified_cache.unified_tree_core_interface import (
            uses_joint_lru,
        )

        params = self._params()
        shimmed = rust_tree_core._with_core_device(params, torch.device("cpu"))
        alloc = params.token_to_kv_pool_allocator
        self.assertIs(type(shimmed.token_to_kv_pool_allocator), type(alloc))
        self.assertEqual(shimmed.token_to_kv_pool_allocator.device, torch.device("cpu"))
        self.assertEqual(alloc.device, _ACCEL)
        for policy in ("lru", "joint_lru"):
            params.eviction_policy = shimmed.eviction_policy = policy
            comps = (ComponentType.FULL,)
            self.assertEqual(
                uses_joint_lru(shimmed, comps), uses_joint_lru(params, comps)
            )

    def test_prebuilt_extension_checksum_pin(self):
        from sglang.srt.mem_cache.rust_tree_core.extension import bindings

        env = {
            "SGLANG_TPU_DSV41_RUST_TREE_CORE_EXTENSION": bindings.__file__,
            "SGLANG_TPU_DSV41_RUST_TREE_CORE_EXTENSION_SHA256": "0" * 64,
        }
        # Already imported in this process, so the pin is checked only on a
        # fresh import: drop the module for the call.
        import sys

        name = "sglang.srt.mem_cache.rust_tree_core.mem_cache"
        with mock.patch.dict(os.environ, env), mock.patch.dict(sys.modules):
            sys.modules.pop(name, None)
            reason = rust_tree_core.load_prebuilt_extension()
        self.assertIn("sha256", reason)

    def test_prebuilt_extension_needs_a_pin(self):
        from sglang.srt.mem_cache.rust_tree_core.extension import bindings

        env = {"SGLANG_TPU_DSV41_RUST_TREE_CORE_EXTENSION": bindings.__file__}
        # Refused even when the module is already imported in this process.
        with mock.patch.dict(os.environ, env):
            os.environ.pop("SGLANG_TPU_DSV41_RUST_TREE_CORE_EXTENSION_SHA256", None)
            reason = rust_tree_core.load_prebuilt_extension()
        self.assertIn("no SGLANG_TPU_DSV41_RUST_TREE_CORE_EXTENSION_SHA256 pin", reason)

    def test_required_serves_rust_or_fails_startup(self):
        params = self._params()
        resolve = registry.resolve_tree_core_backend
        req = {"SGLANG_TPU_DSV41_RUST_TREE_CORE_REQUIRED": "1"}
        bad = self._params()
        bad.enable_session_radix_cache = True
        with _rust_env(**req):
            # REQUIRED implies the gate; a named rust_tpu also serves.
            self.assertEqual(
                resolve_rust_tpu_backend(resolve, "rust", params), RUST_TPU_BACKEND
            )
            self.assertEqual(
                resolve_rust_tpu_backend(resolve, RUST_TPU_BACKEND, params),
                RUST_TPU_BACKEND,
            )
            # Where the Python fallback would serve, startup fails instead.
            for name in ("rust", RUST_TPU_BACKEND):
                with self.assertRaisesRegex(RuntimeError, "cannot serve"):
                    resolve_rust_tpu_backend(resolve, name, bad)
            # A non-rust selection cannot satisfy REQUIRED.
            with self.assertRaisesRegex(RuntimeError, "not rust"):
                resolve_rust_tpu_backend(resolve, "python", params)
        # Extension problems fail startup: a missing file, a missing pin, a wrong
        # pin (also with the module already imported in this process).
        from sglang.srt.mem_cache.rust_tree_core.extension import bindings

        for ext, pin, msg in (
            ("/nonexistent/mem_cache.so", "0" * 64, "cannot read"),
            (bindings.__file__, None, "no SGLANG_TPU_DSV41_RUST_TREE_CORE_EXTENSION"),
            (bindings.__file__, "0" * 64, "sha256"),
        ):
            env = dict(req, SGLANG_TPU_DSV41_RUST_TREE_CORE_EXTENSION=ext)
            if pin is not None:
                env["SGLANG_TPU_DSV41_RUST_TREE_CORE_EXTENSION_SHA256"] = pin
            with _rust_env(**env), self.subTest(ext=ext, pin=pin):
                with self.assertRaisesRegex(RuntimeError, msg):
                    resolve_rust_tpu_backend(resolve, "rust", params)
        # Without REQUIRED the same failures keep falling back to Python.
        with _rust_env(SGLANG_TPU_DSV41_RUST_TREE_CORE="1"):
            self.assertEqual(resolve_rust_tpu_backend(resolve, "rust", bad), "python")

    def test_imported_module_is_reused_only_from_the_pinned_file(self):
        import hashlib
        import shutil
        import sys
        import tempfile

        from sglang.srt.mem_cache.rust_tree_core.extension import bindings

        name = "sglang.srt.mem_cache.rust_tree_core.mem_cache"
        self.assertIsNotNone(sys.modules.get(name))
        with open(bindings.__file__, "rb") as f:
            pin = hashlib.sha256(f.read()).hexdigest()
        with _rust_env(
            SGLANG_TPU_DSV41_RUST_TREE_CORE_EXTENSION=bindings.__file__,
            SGLANG_TPU_DSV41_RUST_TREE_CORE_EXTENSION_SHA256=pin,
        ):
            self.assertIsNone(rust_tree_core.load_prebuilt_extension())
        # A byte-identical copy elsewhere passes the pin but is not the file the
        # imported module came from.
        with tempfile.TemporaryDirectory() as d:
            copy_path = os.path.join(d, os.path.basename(bindings.__file__))
            shutil.copyfile(bindings.__file__, copy_path)
            with _rust_env(
                SGLANG_TPU_DSV41_RUST_TREE_CORE_EXTENSION=copy_path,
                SGLANG_TPU_DSV41_RUST_TREE_CORE_EXTENSION_SHA256=pin,
            ):
                reason = rust_tree_core.load_prebuilt_extension()
        self.assertIn("already imported from", reason)

    def test_index_tensors_on_the_accelerator_refuse(self):
        params = self._params()
        params.req_to_token_pool.req_to_token = (
            params.req_to_token_pool.req_to_token.to("meta")
        )
        reason = rust_tree_core.rust_tpu_fallback_reason(params)
        self.assertIn("not on the host", reason)

    def test_core_on_the_host_with_int32_values(self):
        cache, allocator, _ = build_cache(RUST_TPU_BACKEND)
        core = cache.tree_core
        self.assertEqual(type(core).__name__, "RustTpuTreeCore")
        self.assertEqual(core.device, torch.device("cpu"))
        # The adapter keeps the cache's allocator, not the construction shim.
        self.assertIs(core._allocator, cache.token_to_kv_pool_allocator)
        tokens = list(range(1, 13))
        value = allocator.alloc(12).to(torch.int32)
        cache.insert(InsertParams(key=RadixKey(array("q", tokens)), value=value))
        r = cache.match_prefix(
            MatchPrefixParams(key=RadixKey(array("q", tokens + [99])))
        )
        self.assertEqual(r.device_prefix_len, 12)
        got = cache.path_device_indices(r.last_device_node)
        self.assertEqual(got.dtype, torch.int64)
        self.assertEqual(got.device, torch.device("cpu"))
        self.assertTrue(torch.equal(got, value.to(torch.int64)))

    def test_prebuilt_extension_without_a_toolchain(self):
        # A TPU image has no cargo: the gate imports a named extension file.
        import subprocess
        import sys

        from sglang.srt.mem_cache.rust_tree_core.extension import bindings

        code = (
            "import sys, torch\n"
            "sys.path.insert(0, %r)\n"
            "import test_tpu_rust_tree_core as T\n"
            "from sglang_tpu import rust_tree_core as r\n"
            "p = T._cache_params(4, 1024, 1024)[0]\n"
            "print('REASON', r.rust_tpu_fallback_reason(p))\n"
            "m = sys.modules['sglang.srt.mem_cache.rust_tree_core.mem_cache']\n"
            "print('FILE', m.__file__)\n"
        ) % os.path.dirname(os.path.abspath(__file__))
        import hashlib

        env = dict(os.environ)
        env["SGLANG_TPU_DSV41_RUST_TREE_CORE_EXTENSION"] = bindings.__file__
        with open(bindings.__file__, "rb") as f:
            env["SGLANG_TPU_DSV41_RUST_TREE_CORE_EXTENSION_SHA256"] = hashlib.sha256(
                f.read()
            ).hexdigest()
        env["PATH"] = (
            os.pathsep.join(
                d for d in env.get("PATH", "").split(os.pathsep) if "cargo" not in d
            )
            or "/usr/bin:/bin"
        )
        env["CARGO_HOME"] = env["RUSTUP_HOME"] = "/nonexistent"
        out = subprocess.run(
            [sys.executable, "-c", code],
            env=env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=300,
        )
        self.assertIn("REASON None", out.stdout, out.stderr[-2000:])
        self.assertIn(f"FILE {bindings.__file__}", out.stdout)


@unittest.skipIf(_SKIP, _SKIP or "")
class TestRustTpuDifferential(CustomTestCase):
    def test_serving_stream_page4(self):
        for seed in range(3):
            counts = run_differential(self, seed, 1500, page=4, kv_size=3000)
            self.assertGreater(counts["evict"], 0)

    def test_serving_stream_page16_tight_pool(self):
        # A pool that keeps the cache evicting on most finishes.
        run_differential(self, 11, 1500, page=16, kv_size=4096)


# ---------------------------------------------------------------------------
# Served-order scheduler replay
# ---------------------------------------------------------------------------


class _SchedulerReplay:
    """SPF admission rounds over a waiting queue: calc_priority, then the
    admitted requests' init_next_round_input, lock, turn insert and unlock, in
    served order."""

    def __init__(self, backend: str, page: int, seed: int):
        from sglang.srt.managers.schedule_policy import SchedulePolicy

        self.runner = _Runner(backend, page, 6000, 16384)
        self.cache = self.runner.cache
        self.page = page
        self.rng = random.Random(seed)
        self.policy = SchedulePolicy(
            policy="shortest-prefill-first",
            tree_cache=self.cache,
            enable_hierarchical_cache=False,
            enable_priority_scheduling=False,
            schedule_low_priority_values_first=False,
        )

    def make_req(self, rid, tokens, t):
        from sglang.srt.managers.schedule_batch import Req
        from sglang.srt.sampling.sampling_params import SamplingParams

        r = Req(rid, "", array("q", tokens), SamplingParams())
        r.full_untruncated_fill_ids = r.origin_input_ids
        r.time_stats.wait_queue_entry_time = t
        return r


def scheduler_replay(test, backend_b, seed, rounds=60, page=4, sessions=10, admit=2):
    """The same served order through both backends; returns the rounds' trace."""
    a = _SchedulerReplay("python", page, seed)
    b = _SchedulerReplay(backend_b, page, seed)
    rng = random.Random(seed)
    vocab = 40
    system = [rng.randrange(1, vocab) for _ in range(3 * page)]
    ctx = {s: list(system) for s in range(sessions)}
    queue_a, queue_b = [], []
    t = 0.0
    trace = []
    reordered = 0
    for rnd in range(rounds):
        # Arrivals: next turns of sessions not already waiting.
        waiting = {r.rid.split(":")[0] for r in queue_a}
        for s in rng.sample(range(sessions), k=rng.randrange(1, 4)):
            if f"s{s}" in waiting:
                continue
            ctx[s] += [
                rng.randrange(1, vocab)
                for _ in range(rng.randrange(1, 5) * page + rng.randrange(page))
            ]
            if len(ctx[s]) > 4000:
                ctx[s] = list(system)
            t += rng.random()
            rid = f"s{s}:{rnd}"
            queue_a.append(a.make_req(rid, list(ctx[s]), t))
            queue_b.append(b.make_req(rid, list(ctx[s]), t))
        # calc_priority returns the admission order (it sorts a copy); the
        # memo is on, as on the regular prefill path.
        order_a = a.policy.calc_priority(queue_a, allow_match_memo=True)
        order_b = b.policy.calc_priority(queue_b, allow_match_memo=True)
        ids_a, ids_b = [r.rid for r in order_a], [r.rid for r in order_b]
        test.assertEqual(ids_a, ids_b, f"seed {seed} round {rnd}: served order")
        reordered += ids_a != [r.rid for r in queue_a]
        trace.append(ids_a[:admit])
        for ra, rb in zip(order_a[:admit], order_b[:admit]):
            ra.init_next_round_input(a.cache)
            rb.init_next_round_input(b.cache)
            pa = a.cache.prefix_device_indices(ra)
            pb = b.cache.prefix_device_indices(rb)
            test.assertEqual(ra.prefix_len, rb.prefix_len, f"round {rnd} {ra.rid}")
            test.assertTrue(
                torch.equal(pa, pb), f"round {rnd} {ra.rid}: prefix indices"
            )
            for runner, req, prefix in ((a.runner, ra, pa), (b.runner, rb, pb)):
                lock = runner.cache.lock(req.last_node)
                toks = list(req.origin_input_ids)
                n = len(toks) - len(toks) % page
                new, _ = runner._alloc(n - len(prefix))
                if new is not None:
                    value = torch.cat([prefix, new])[:n].to(torch.int32)
                    runner.cache.insert(
                        InsertParams(
                            key=RadixKey(array("q", toks[:n])),
                            value=value,
                            prev_prefix_len=len(prefix),
                        )
                    )
                runner.cache.unlock(lock)
            assert_same(
                test, a.runner._sizes(), b.runner._sizes(), f"round {rnd} sizes"
            )
            assert_same(
                test,
                a.runner._take_freed(),
                b.runner._take_freed(),
                f"round {rnd} frees",
            )
        admitted = {r.rid for r in order_a[:admit]}
        queue_a = [r for r in queue_a if r.rid not in admitted]
        queue_b = [r for r in queue_b if r.rid not in admitted]
    # SPF must actually reorder the arrival queue for the order check to bite.
    test.assertGreater(reordered, rounds // 10, "SPF never reordered the queue")
    return trace


@unittest.skipIf(_SKIP, _SKIP or "")
class TestRustTpuSchedulerReplay(CustomTestCase):
    def test_served_order_matches_with_dsv41_match_options(self):
        # The DSV4.1 c256 recipe's match options; the Rust core ignores the
        # Python-only ones (memo, held-match reuse), so results must agree.
        with (
            envs.SGLANG_OPT_PREFIX_MATCH_NO_COPY.override(True),
            envs.SGLANG_OPT_RADIX_MATCH_MEMO.override(True),
            envs.SGLANG_OPT_TREE_MATCH_REUSE.override(True),
        ):
            for seed in range(2):
                trace = scheduler_replay(self, RUST_TPU_BACKEND, seed)
                self.assertEqual(len(trace), 60)


if __name__ == "__main__":
    unittest.main()
