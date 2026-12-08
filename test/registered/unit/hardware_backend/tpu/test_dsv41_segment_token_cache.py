"""DSV4.1 per-text-segment prompt token cache: bitwise-identical prompt ids through
DeepSeekRecipeChatEncodingAdapter.encode_messages, bounds, gates and counters."""

import json
import os
import random
import threading
import unittest
from contextlib import contextmanager
from unittest import mock

from sglang.srt.parser import deepseek_recipe_renderer as renderer
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, is_in_ci
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.models.deepseek_v41 import segment_token_cache as seg

register_cpu_ci(est_time=240, suite="base-a-test-cpu")

MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
REVISION = "1bae0e1088993b9b82de08f59de5be5a34e42170"
_ORIGINAL_INIT = renderer.DeepSeekRecipe.__init__


def _tokenizer_file():
    from huggingface_hub import hf_hub_download

    try:
        return hf_hub_download(MODEL, "tokenizer.json", revision=REVISION)
    except Exception as error:  # noqa: BLE001
        if is_in_ci():
            raise
        raise unittest.SkipTest(f"the tokenizer is not available: {error}")


@contextmanager
def _hooked(**env):
    """The AFTER DeepSeekRecipe.__init__ hook as the plugin registers it, with
    the cache env on and a fresh per-process state. The differential tests run
    on any `tokenizers` version (ALLOW_UNVALIDATED), so they are the evidence
    for adding one; test_validated_versions_match_this_environment flags it."""
    env.setdefault("SGLANG_TPU_DSV41_SEGMENT_TOKEN_CACHE_ALLOW_UNVALIDATED", True)

    def init(self, *args, **kwargs):
        _ORIGINAL_INIT(self, *args, **kwargs)
        seg.after_recipe_init(None, self, *args, **kwargs)

    seg._STATES.clear()
    overrides = [tpu_envs.SGLANG_TPU_DSV41_SEGMENT_TOKEN_CACHE.override(True)]
    for name, value in env.items():
        overrides.append(getattr(tpu_envs, name).override(value))
    try:
        for override in overrides:
            override.__enter__()
        with mock.patch.object(renderer.DeepSeekRecipe, "__init__", init):
            yield
    finally:
        for override in reversed(overrides):
            override.__exit__(None, None, None)
        seg._STATES.clear()


def _adapter(hf):
    from sglang.srt.entrypoints.openai.serving_deepseek_recipe import (
        DeepSeekRecipeChatEncodingAdapter,
    )

    return DeepSeekRecipeChatEncodingAdapter(
        chat_encoding_spec="dsv41",
        tokenizer=hf,
        reasoning_parser=None,
        tool_call_parser=None,
        chat_hooks=None,
        default_chat_template_kwargs=None,
    )


def _encode(adapter, payload, thinking=False):
    """The public entry, as OpenAIServingChat calls it; (ids, image urls)."""
    from sglang.srt.entrypoints.openai.protocol import ChatCompletionRequest

    request = ChatCompletionRequest.model_validate(
        {"model": "deepseek-v4.1-flash", **payload}
    )
    tools = None
    if request.tools:
        tools = [tool.model_dump() for tool in request.tools]
    image_data = []
    ids = adapter.encode_messages(
        messages=None,
        request=request,
        tools=tools,
        thinking=thinking,
        image_data=image_data,
    )
    return ids, [getattr(image, "url", None) for image in image_data]


class _Base(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        from transformers import PreTrainedTokenizerFast

        path = _tokenizer_file()
        cls.hf = PreTrainedTokenizerFast(tokenizer_file=path)
        with open(path, encoding="utf-8") as f:
            cls.added = [t["content"] for t in json.load(f)["added_tokens"]]
        cls.ref = _adapter(cls.hf)
        assert not isinstance(
            cls.ref.deepseek_recipe._encoding, seg.CachedPromptEncoding
        )

    def _cached_adapter(self):
        adapter = _adapter(self.hf)
        encoding = adapter.deepseek_recipe._encoding
        self.assertIsInstance(encoding, seg.CachedPromptEncoding)
        return adapter, encoding._cache

    def assertSameIds(self, cached, payload, thinking=False, allow_fallback=False):
        """Same ids and image urls as the reference adapter; unless allowed, the
        cached path served them (no silent reference fallback)."""
        ref = _encode(self.ref, payload, thinking)
        encoding = cached.deepseek_recipe._encoding
        before = encoding._cache.snapshot()["fallbacks"]
        got = _encode(cached, payload, thinking)
        if not allow_fallback:
            self.assertEqual(encoding._cache.snapshot()["fallbacks"], before)
        if ref != got:
            ids_r, ids_g = ref[0], got[0]
            at = next(
                (i for i, (a, b) in enumerate(zip(ids_r, ids_g)) if a != b),
                min(len(ids_r), len(ids_g)),
            )
            self.fail(
                f"ids differ at {at}: ref {ids_r[at - 2 : at + 4]} got "
                f"{ids_g[at - 2 : at + 4]} ctx {self.hf.decode(ids_r[max(0, at - 6) : at + 6])!r}"
            )
        return got[0]


def _pieces(added, rng):
    pieces = [
        "Hello world", " leading space", "trailing space ", "  ", "", "\n\nnl\n",
        "\r\nCRLF\r\n", "tabs\t\tx", "x \t \n y", "a  \n", "end   ", "   start",
        "数字123456789", "中文混合English", "カタカナ", "emoji 😀👍🏽👩‍💻", "x́y", "​",
        "\x00\x01\x7f", "\U0010fffd", "$$\\frac{1}{2}$$", "```py\nprint(1)\n```",
        "a" * 300, "1" * 50, " " * 40, "\n" * 7, "Ünïcödé",
    ]  # fmt: skip
    pieces += rng.sample(added, 40)
    for _ in range(60):
        pieces.append(
            "".join(
                chr(
                    rng.choice(
                        [
                            rng.randint(0x20, 0x7E),
                            rng.randint(0xA0, 0x2FFF),
                            rng.randint(0x3000, 0x9FFF),
                            rng.randint(0x1F300, 0x1FAFF),
                            rng.randint(0x300, 0x36F),
                            rng.choice([9, 10, 13, 32]),
                        ]
                    )
                )
                for _ in range(rng.randint(1, 40))
            )
        )
    for token in rng.sample(added, 30):
        k = rng.randint(1, max(1, len(token) - 1))
        pieces += [token[:k], token[k:]]
    return pieces


def _random_payload(rng, pieces, trial):
    messages = [
        {
            "role": "system",
            "content": "".join(rng.choice(pieces) for _ in range(rng.randint(0, 6))),
        }
    ]
    for i in range(rng.randint(1, 8)):
        messages.append(
            {
                "role": "user" if i % 2 == 0 else "assistant",
                "content": "".join(
                    rng.choice(pieces) for _ in range(rng.randint(0, 8))
                ),
            }
        )
    if messages[-1]["role"] != "user":
        messages.append({"role": "user", "content": rng.choice(pieces)})
    payload = {"messages": messages}
    if trial % 3 == 0:
        payload["tools"] = [
            {
                "type": "function",
                "function": {
                    "name": "bash",
                    "description": rng.choice(pieces) or "run",
                    "parameters": {
                        "type": "object",
                        "properties": {"cmd": {"type": "string"}},
                    },
                },
            }
        ]
    return payload


class TestFlagOff(_Base):
    def test_off_registers_nothing(self):
        with tpu_envs.SGLANG_TPU_DSV41_SEGMENT_TOKEN_CACHE.override(False):
            self.assertEqual(seg.hook_specs(), [])
        with tpu_envs.SGLANG_TPU_DSV41_SEGMENT_TOKEN_CACHE.override(True):
            ((target, hook, _),) = seg.hook_specs()
        import pkgutil

        owner, _, attr = target.rpartition(".")
        self.assertIs(pkgutil.resolve_name(owner), renderer.DeepSeekRecipe)
        self.assertEqual(attr, "__init__")
        self.assertIs(hook, seg.after_recipe_init)

    def test_off_adapter_untouched(self):
        adapter = _adapter(self.hf)
        self.assertNotIsInstance(
            adapter.deepseek_recipe._encoding, seg.CachedPromptEncoding
        )
        payload = {"messages": [{"role": "user", "content": "hi </think> there"}]}
        self.assertEqual(_encode(adapter, payload), _encode(self.ref, payload))

    def test_other_specs_and_fastokens_untouched(self):
        with _hooked():
            dsv4 = renderer.DeepSeekRecipe.from_hf_tokenizer("dsv4", self.hf)
            self.assertNotIsInstance(dsv4._encoding, seg.CachedPromptEncoding)


class TestExactness(_Base):
    def test_adversarial_random_conversations(self):
        rng = random.Random(7)
        pieces = _pieces(self.added, rng)
        with _hooked():
            cached, cache = self._cached_adapter()
            total = 0
            # More trials for an extended differential run (e.g. in a new image).
            trials = int(os.environ.get("SGLANG_TEST_SEGMENT_CACHE_TRIALS", "250"))
            for trial in range(trials):
                payload = _random_payload(rng, pieces, trial)
                for thinking in (False, True):
                    try:
                        _encode(self.ref, payload, thinking)
                    except ValueError:
                        with self.assertRaises(ValueError):
                            _encode(cached, payload, thinking)
                        continue
                    self.assertSameIds(cached, payload, thinking)
                    total += 1
            self.assertGreater(total, trials * 1.5)
            self.assertGreater(cache.snapshot()["hits"], 0)

    def test_every_added_token_inside_text_and_at_edges(self):
        with _hooked():
            cached, _ = self._cached_adapter()
            for start in range(0, len(self.added), 48):
                chunk = self.added[start : start + 48]
                user = " x".join(chunk) + " " + chunk[0]
                assistant = chunk[-1] + "\n".join(chunk) + chunk[0]
                payload = {
                    "messages": [
                        {"role": "system", "content": chunk[0] + " sys " + chunk[-1]},
                        {"role": "user", "content": user},
                        {"role": "assistant", "content": assistant},
                        {"role": "user", "content": "".join(chunk)},
                    ]
                }
                for thinking in (False, True):
                    self.assertSameIds(cached, payload, thinking)

    def test_edge_cases(self):
        cases = [
            [{"role": "user", "content": ""}],
            [{"role": "system", "content": ""}, {"role": "user", "content": ""}],
            [{"role": "user", "content": "  "}, {"role": "assistant", "content": ""}],
            [{"role": "user", "content": "a \n \t "}, {"role": "assistant", "content": " "}],
            [{"role": "user", "content": "x" + " " * 5000 + "y" + "\n" * 300}],
            [{"role": "user", "content": "</think><think></think>"}],
            [{"role": "user", "content": "\x00" * 10 + "" * 10}],
            [{"role": "user", "content": "1234567" * 1000}],
            [{"role": "user", "content": "龥" * 3000 + "ゟ゠" + "ヿ" * 10}],
            [{"role": "user", "content": ("word " * 50_000) + "end"}],
            [{"role": "user", "content": "😀" * 20_000}],
        ]  # fmt: skip
        with _hooked():
            cached, _ = self._cached_adapter()
            for messages in cases:
                for thinking in (False, True):
                    with self.subTest(content=messages[0]["content"][:20]):
                        self.assertSameIds(cached, {"messages": messages}, thinking)

    def test_effort_task_continue_and_tool_history(self):
        tool_history = [
            {"role": "user", "content": "weather?"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_0",
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "arguments": '{"location": "Paris </think>"}',
                        },
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_0", "content": "sunny <think>"},
            {"role": "user", "content": "and tomorrow?"},
        ]
        payloads = [
            ({"messages": tool_history, "reasoning_effort": 0.3}, True),
            ({"messages": tool_history, "reasoning_effort": "high"}, True),
            ({"messages": tool_history, "reasoning_effort": 0.5}, False),
            ({"messages": tool_history, "task": "query"}, True),
            ({"messages": tool_history, "task": "action"}, False),
            (
                {
                    "messages": tool_history[:1]
                    + [{"role": "assistant", "content": "It is </think> "}],
                    "continue_final_message": True,
                },
                True,
            ),
            (
                {
                    "messages": tool_history[:1]
                    + [{"role": "assistant", "content": "prefix "}],
                    "continue_final_message": True,
                    "task": "title",
                },
                False,
            ),
        ]
        with _hooked():
            cached, _ = self._cached_adapter()
            for payload, thinking in payloads:
                with self.subTest(payload=sorted(payload)):
                    self.assertSameIds(cached, payload, thinking)

    def test_image_prompt_uses_reference(self):
        payload = {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "what is this?"},
                        {
                            "type": "image_url",
                            "image_url": {"url": "data:image/png;base64,AAAA"},
                        },
                    ],
                }
            ]
        }
        with _hooked():
            cached, cache = self._cached_adapter()
            with (
                mock.patch.object(seg, "_LOG_INTERVAL_S", 0.0),
                mock.patch.object(seg, "log_counters") as log_counters,
            ):
                self.assertSameIds(cached, payload, allow_fallback=True)
            self.assertEqual(cache.snapshot()["fallbacks"], 1)
            log_counters.assert_called_once()  # fallbacks still report counters

    def test_invalid_text_raises_like_reference(self):
        payload = {"messages": [{"role": "user", "content": "bad \ud800 surrogate"}]}
        with _hooked():
            cached, _ = self._cached_adapter()
            try:
                _encode(self.ref, payload)
            except Exception as error:  # noqa: BLE001
                with self.assertRaises(type(error)):
                    _encode(cached, payload)
            else:
                self.assertSameIds(cached, payload)

    def test_truncating_tokenizer_keeps_reference(self):
        from tokenizers import Tokenizer

        tok = Tokenizer.from_str(self.hf.backend_tokenizer.to_str())
        tok.enable_truncation(32768)
        reference = renderer.DeepSeekRecipe("dsv41", tok)
        body = {
            "messages": [{"role": "user", "content": "word " * 40000}],
            "thinking": False,
        }
        expected = reference.encode(body)
        self.assertLess(len(expected), 33000)  # the reference truncates
        with _hooked(), self.assertLogs(seg.logger, level="INFO") as logs:
            recipe = renderer.DeepSeekRecipe("dsv41", tok)
        self.assertNotIsInstance(recipe._encoding, seg.CachedPromptEncoding)
        self.assertTrue(any("the tokenizer truncates" in l for l in logs.output))
        self.assertEqual(recipe.encode(body), expected)


def _agentx_turns(hf, total_tokens, new_tokens, seed):
    """aiperf-shaped conversation (decoded 64-token windows of base-vocabulary
    ids): the previous turn's payload and the next one, which repeats it."""
    rng = random.Random(seed)
    base = hf.backend_tokenizer.get_vocab_size(with_added_tokens=False)
    added = set(hf.backend_tokenizer.get_added_tokens_decoder())

    def text(ntok):
        ids = []
        while len(ids) < ntok:
            ids.extend(
                i for i in (rng.randrange(base) for _ in range(64)) if i not in added
            )
        return hf.decode(ids[:ntok])

    sys_tokens = min(20_000, total_tokens // 4)
    messages = [{"role": "system", "content": text(sys_tokens)}]
    used = sys_tokens
    turn = 0
    while used + 1800 <= total_tokens:
        messages.append({"role": "user", "content": text(1500)})
        messages.append({"role": "assistant", "content": text(300)})
        used += 1800
        turn += 1
    prev = messages + [{"role": "user", "content": text(200)}]
    nxt = prev + [
        {"role": "assistant", "content": text(new_tokens // 4)},
        {"role": "user", "content": text(new_tokens - new_tokens // 4)},
    ]
    return {"messages": prev}, {"messages": nxt}


class TestMultiTurn(_Base):
    def test_changed_history_is_encoded_from_its_own_text(self):
        """The cache keys on exact segment text only: a conversation whose earlier
        turns change (edited, dropped, reordered, truncated, extended, a cached
        segment's prefix) is served from its own text, never from what an earlier
        request sent; each edited segment is a fresh miss."""
        prev, _ = _agentx_turns(self.hf, 20_000, 1_000, seed=5)
        base = prev["messages"]
        user = next(i for i, m in enumerate(base) if m["role"] == "user")
        content = base[user]["content"]

        def edited(i, text):
            return [m if k != i else {**m, "content": text} for k, m in enumerate(base)]

        variants = {
            "one_char": edited(user, content[:100] + "X" + content[101:]),
            "prefix": edited(user, content[: len(content) // 2]),
            "extended": edited(user, content + " more"),
            "trailing_space": edited(user, content + " "),
            "system_changed": edited(0, base[0]["content"][::-1]),
            "dropped_turns": base[:1] + base[user + 2 :],
            "swapped": base[:user] + [base[user + 1], base[user]] + base[user + 2 :],
        }
        # Ample budgets regardless of the caller's env: nothing evicted or oversized.
        budgets = {
            "SGLANG_TPU_DSV41_SEGMENT_TOKEN_CACHE_MAX_TOKENS": 8 * 1024 * 1024,
            "SGLANG_TPU_DSV41_SEGMENT_TOKEN_CACHE_MAX_KEY_BYTES": 64 * 1024 * 1024,
        }
        with _hooked(**budgets):
            cached, cache = self._cached_adapter()
            self.assertSameIds(cached, {"messages": base})
            for name, messages in variants.items():
                with self.subTest(variant=name):
                    before = cache.snapshot()
                    self.assertSameIds(cached, {"messages": messages})
                    after = cache.snapshot()
                    if name == "dropped_turns":
                        # Same texts at new positions: all hits, no miss.
                        self.assertEqual(after["misses"], before["misses"])
                        self.assertGreater(after["hits"], before["hits"])
                    elif name != "swapped":
                        # The edited segment is new text: a miss, not a hit.
                        self.assertGreater(after["misses"], before["misses"])
            before = cache.snapshot()
            self.assertSameIds(cached, {"messages": base})  # the original stays exact
            after = cache.snapshot()
            self.assertEqual(after["misses"], before["misses"])
            self.assertGreater(after["hits"], before["hits"])

    def test_agentx_sized_cold_and_warm(self):
        with _hooked():
            for total, new in ((9_000, 1_000), (50_000, 1_000), (190_000, 4_000), (400_000, 16_000)):  # fmt: skip
                cached, cache = self._cached_adapter()
                prev, nxt = _agentx_turns(self.hf, total, new, seed=total)
                with self.subTest(total=total, phase="cold"):
                    ids = self.assertSameIds(cached, nxt)  # nothing cached yet
                    self.assertGreater(len(ids), total * 0.9)
                seg._STATES.clear()
                cached, cache = self._cached_adapter()  # a fresh cache
                self.assertSameIds(cached, prev)
                before = cache.snapshot()
                with self.subTest(total=total, phase="warm"):
                    self.assertSameIds(cached, nxt)
                after = cache.snapshot()
                self.assertGreater(
                    after["hit_tokens"] - before["hit_tokens"], total * 0.8
                )
                self.assertLess(after["miss_tokens"] - before["miss_tokens"], new * 2)
                seg._STATES.clear()


class TestCacheBounds(CustomTestCase):
    def test_lru_eviction_by_tokens(self):
        from array import array

        cache = seg.SegmentTokenCache(max_tokens=70, max_key_bytes=1 << 20)
        cache.max_entry_tokens = 70  # this test is about eviction, not entry size
        cache.insert([("a", array("I", range(10))), ("b", array("I", range(10)))])
        cache.lookup(["a"])  # a becomes most recent
        cache.insert([(f"c{i}", array("I", range(10))) for i in range(6)])
        self.assertEqual(cache.tokens, 70)
        self.assertIsNone(cache.lookup(["b"])[0])  # least recent evicted
        self.assertIsNotNone(cache.lookup(["a"])[0])
        cache.insert([("d", array("I", range(10)))])
        self.assertEqual(cache.tokens, 70)
        self.assertIsNone(cache.lookup(["c0"])[0])
        self.assertEqual(cache.snapshot()["evictions"], 2)

    def test_key_bytes_budget_counts_wide_strings(self):
        import sys
        from array import array

        wide = "😀" * 100  # 4 bytes per code point
        budget = 8 * (sys.getsizeof(wide) + 8)
        cache = seg.SegmentTokenCache(max_tokens=1 << 20, max_key_bytes=budget)
        cache.insert([(wide + str(i), array("I", [1])) for i in range(12)])
        self.assertLessEqual(cache.key_bytes, budget)
        self.assertLess(len(cache), 12)
        self.assertGreater(cache.snapshot()["evictions"], 0)

    def test_charged_key_bytes_are_released_exactly(self):
        from array import array

        sizes = iter([100, 300, 500, 700, 900])
        cache = seg.SegmentTokenCache(max_tokens=1 << 20, max_key_bytes=1 << 20)
        with mock.patch.object(seg, "_key_bytes", lambda text: next(sizes)):
            cache.insert([("a", array("I", [1])), ("b", array("I", [2]))])
            self.assertEqual(cache.key_bytes, 400)
            cache.insert([("a", array("I", [1, 1]))])  # replace: drops a's 100
            self.assertEqual(cache.key_bytes, 800)
        cache.max_tokens = 0
        cache.insert([])  # evicts everything, whatever getsizeof says now
        self.assertEqual((cache.key_bytes, cache.tokens, len(cache)), (0, 0, 0))

    def test_entry_overhead_counts_against_key_budget(self):
        from array import array

        budget = 64 * 1024
        cache = seg.SegmentTokenCache(max_tokens=1 << 20, max_key_bytes=budget)
        cache.insert([(str(i), array("I", [i])) for i in range(5000)])
        self.assertLessEqual(
            cache.key_bytes + seg._ENTRY_OVERHEAD_BYTES * len(cache), budget
        )
        self.assertLess(len(cache), budget // seg._ENTRY_OVERHEAD_BYTES + 1)

    def test_oversized_entries_are_not_cached(self):
        from array import array

        cache = seg.SegmentTokenCache(max_tokens=800, max_key_bytes=8000)
        cache.insert([("big", array("I", range(101)))])  # > 800 / 8 tokens
        cache.insert([("x" * 2000, array("I", [1]))])  # > 8000 / 8 key bytes
        cache.insert([("ok", array("I", range(100)))])
        self.assertEqual(len(cache), 1)
        self.assertEqual(cache.snapshot()["oversized"], 2)

    def test_request_keeps_ids_after_eviction(self):
        from array import array

        cache = seg.SegmentTokenCache(max_tokens=16, max_key_bytes=1 << 20)
        cache.insert([("a", array("I", [1, 2]))])
        (held,) = cache.lookup(["a"])
        cache.insert([(f"z{i}", array("I", [9, 9])) for i in range(8)])
        self.assertIsNone(cache.lookup(["a"])[0])
        self.assertEqual(list(held), [1, 2])


class TestBoundedAdapter(_Base):
    def test_tiny_budget_oversized_and_evicting_stays_exact(self):
        rng = random.Random(3)
        pieces = _pieces(self.added, rng)
        env = {
            "SGLANG_TPU_DSV41_SEGMENT_TOKEN_CACHE_MAX_TOKENS": 4000,
            "SGLANG_TPU_DSV41_SEGMENT_TOKEN_CACHE_MAX_KEY_BYTES": 40000,
        }
        with _hooked(**env):
            cached, cache = self._cached_adapter()
            for trial in range(60):
                payload = _random_payload(rng, pieces, trial)
                payload["messages"][0]["content"] += "long " * rng.choice([10, 2000])
                try:
                    _encode(self.ref, payload)
                except ValueError:
                    continue
                self.assertSameIds(cached, payload)
            s = cache.snapshot()
            self.assertLessEqual(s["tokens"], 4000)
            self.assertGreater(s["evictions"], 0)
            self.assertGreater(s["oversized"], 0)

    def test_concurrent_encodes(self):
        rng = random.Random(11)
        pieces = _pieces(self.added, rng)
        payloads = []
        for trial in range(48):
            payload = _random_payload(rng, pieces, trial)
            try:
                payloads.append((payload, _encode(self.ref, payload)))
            except ValueError:
                pass
        env = {"SGLANG_TPU_DSV41_SEGMENT_TOKEN_CACHE_MAX_TOKENS": 3000}
        with _hooked(**env):
            cached, cache = self._cached_adapter()
            base = cache.snapshot()["requests"]  # the adapter's boot encode
            errors = []

            def work(offset):
                try:
                    for k in range(3 * len(payloads)):
                        payload, expected = payloads[(offset + k) % len(payloads)]
                        if _encode(cached, payload) != expected:
                            errors.append(offset)
                except Exception as error:  # noqa: BLE001
                    errors.append(error)

            threads = [threading.Thread(target=work, args=(i * 5,)) for i in range(8)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(timeout=300)
            self.assertEqual(errors, [])
            s = cache.snapshot()
            self.assertEqual(s["requests"] - base, 8 * 3 * len(payloads))
            self.assertLessEqual(s["tokens"], 3000)


class TestGates(_Base):
    def test_self_check_mismatch_disables(self):
        real = seg.CachedPromptEncoding._encode_texts

        def corrupt(self, texts):
            out = real(self, texts)
            for ids in out:
                if len(ids) > 3:
                    ids[1] ^= 1
            return out

        with (
            _hooked(),
            mock.patch.object(seg.CachedPromptEncoding, "_encode_texts", corrupt),
            self.assertLogs(seg.logger, level="INFO") as logs,
        ):
            adapter = _adapter(self.hf)
        self.assertNotIsInstance(
            adapter.deepseek_recipe._encoding, seg.CachedPromptEncoding
        )
        self.assertTrue(
            any("used=False why=self-check mismatch" in line for line in logs.output),
            logs.output,
        )
        payload = {"messages": [{"role": "user", "content": "hello there"}]}
        self.assertEqual(_encode(adapter, payload), _encode(self.ref, payload))

    def test_self_check_error_disables(self):
        def boom(self, texts):
            raise RuntimeError("injected")

        with (
            _hooked(),
            mock.patch.object(seg.CachedPromptEncoding, "_encode_texts", boom),
            self.assertLogs(seg.logger, level="INFO") as logs,
        ):
            adapter = _adapter(self.hf)
        self.assertNotIsInstance(
            adapter.deepseek_recipe._encoding, seg.CachedPromptEncoding
        )
        self.assertTrue(any("self-check error" in line for line in logs.output))

    def test_unvalidated_tokenizers_version_falls_back(self):
        with (
            _hooked(SGLANG_TPU_DSV41_SEGMENT_TOKEN_CACHE_ALLOW_UNVALIDATED=False),
            mock.patch.object(
                seg, "VALIDATED_TOKENIZERS_VERSIONS", frozenset({"0.0.0"})
            ),
            mock.patch.object(
                seg, "build_plain_tokenizer", wraps=seg.build_plain_tokenizer
            ) as build,
            self.assertLogs(seg.logger, level="INFO") as logs,
        ):
            adapter = _adapter(self.hf)
        self.assertNotIsInstance(
            adapter.deepseek_recipe._encoding, seg.CachedPromptEncoding
        )
        self.assertTrue(any("not validated" in line for line in logs.output))
        build.assert_not_called()  # the gate runs before any tokenizer is built
        with (
            _hooked(SGLANG_TPU_DSV41_SEGMENT_TOKEN_CACHE_ALLOW_UNVALIDATED=True),
            mock.patch.object(
                seg, "VALIDATED_TOKENIZERS_VERSIONS", frozenset({"0.0.0"})
            ),
            mock.patch.object(seg, "VALIDATED_RECIPE_VERSIONS", frozenset({"0.0.0"})),
        ):
            adapter = _adapter(self.hf)
            self.assertIsInstance(
                adapter.deepseek_recipe._encoding, seg.CachedPromptEncoding
            )

    def test_missing_encode_batch_fast_is_gated(self):
        self.assertIn("encode_batch_fast unavailable", seg._version_gate(False))
        with tpu_envs.SGLANG_TPU_DSV41_SEGMENT_TOKEN_CACHE_ALLOW_UNVALIDATED.override(
            True
        ):
            self.assertIsNone(seg._version_gate(False))

    def test_validated_versions_match_this_environment(self):
        # The suite above is the exactness evidence for these versions.
        tokenizers_version, recipe_version = seg._versions()
        self.assertIn(tokenizers_version, seg.VALIDATED_TOKENIZERS_VERSIONS)
        self.assertIn(recipe_version, seg.VALIDATED_RECIPE_VERSIONS)

    def test_sanitized_plain_tokenizer(self):
        cfg = json.loads(self.hf.backend_tokenizer.to_str())
        cfg["post_processor"] = {
            "type": "TemplateProcessing",
            "single": [
                {"SpecialToken": {"id": "<｜begin▁of▁sentence｜>", "type_id": 0}},
                {"Sequence": {"id": "A", "type_id": 0}},
            ],
            "pair": [{"Sequence": {"id": "A", "type_id": 0}}],
            "special_tokens": {
                "<｜begin▁of▁sentence｜>": {
                    "id": "<｜begin▁of▁sentence｜>",
                    "ids": [0],
                    "tokens": ["<｜begin▁of▁sentence｜>"],
                }
            },
        }
        cfg["truncation"] = {
            "direction": "Right",
            "max_length": 4,
            "strategy": "LongestFirst",
            "stride": 0,
        }
        cfg["padding"] = {
            "strategy": {"Fixed": 64},
            "direction": "Right",
            "pad_to_multiple_of": None,
            "pad_id": 1,
            "pad_type_id": 0,
            "pad_token": "<pad>",
        }
        plain = seg.build_plain_tokenizer(json.dumps(cfg))
        self.assertEqual(plain.get_added_tokens_decoder(), {})
        self.assertIsNone(plain.post_processor)
        self.assertIsNone(plain.truncation)
        self.assertIsNone(plain.padding)
        text = "a long enough text </think> <｜User｜>"
        ids = plain.encode_batch_fast([text], add_special_tokens=False)[0].ids
        self.assertGreater(len(ids), 4)
        self.assertNotIn(self.hf.convert_tokens_to_ids("</think>"), ids)
        cfg["model"]["dropout"] = 0.1
        with self.assertRaises(seg._SanitizeError):
            seg.build_plain_tokenizer(json.dumps(cfg))
        cfg["model"]["dropout"] = None
        for key in ("post_processor", "truncation", "padding"):
            only = json.loads(self.hf.backend_tokenizer.to_str())
            only[key] = cfg[key]
            with self.subTest(reference=key), self.assertRaises(seg._SanitizeError):
                seg.check_reference_tokenizer(json.dumps(only))
        seg.check_reference_tokenizer(self.hf.backend_tokenizer.to_str())


class TestSetupErrors(_Base):
    def test_plain_tokenizer_from_str_failure_keeps_reference(self):
        import tokenizers

        broken = mock.MagicMock()
        broken.from_str.side_effect = Exception("from_str failed")
        with (
            _hooked(),
            mock.patch.object(tokenizers, "Tokenizer", broken),
            self.assertLogs(seg.logger, level="INFO") as logs,
        ):
            adapter = _adapter(self.hf)
        self.assertNotIsInstance(
            adapter.deepseek_recipe._encoding, seg.CachedPromptEncoding
        )
        self.assertTrue(any("from_str failed" in l for l in logs.output), logs.output)
        payload = {"messages": [{"role": "user", "content": "hi"}]}
        self.assertEqual(_encode(adapter, payload), _encode(self.ref, payload))

    def test_tokenizer_without_to_str_keeps_reference(self):
        from types import SimpleNamespace

        sentinel = object()
        recipe = SimpleNamespace(
            model=renderer.MODEL_NAMES["dsv41"],
            _fast_prompt_tokenizer=None,
            hf_tokenizer=object(),
            _encoding=sentinel,
        )
        with _hooked(), self.assertLogs(seg.logger, level="WARNING") as logs:
            seg.after_recipe_init(None, recipe, "dsv41", None)
        self.assertIs(recipe._encoding, sentinel)
        self.assertTrue(any("used=False why=setup_error" in l for l in logs.output))

    def test_added_token_flags_gate(self):
        cfg = json.loads(self.hf.backend_tokenizer.to_str())
        seg.check_reference_tokenizer(json.dumps(cfg))  # DSV4.1 as shipped
        for flag in ("lstrip", "rstrip", "single_word"):
            bad = json.loads(json.dumps(cfg))
            bad["added_tokens"][3][flag] = True
            with self.subTest(flag=flag), self.assertRaises(seg._SanitizeError):
                seg.check_reference_tokenizer(json.dumps(bad))
        bad = json.loads(json.dumps(cfg))
        bad["normalizer"] = {"type": "Lowercase"}
        self.assertTrue(any(t["normalized"] for t in bad["added_tokens"]))
        with self.assertRaises(seg._SanitizeError):
            seg.check_reference_tokenizer(json.dumps(bad))

    def test_states_follow_env_settings(self):
        with _hooked():
            _, small = self._cached_adapter_env(4096)
            _, large = self._cached_adapter_env(8192)
            _, again = self._cached_adapter_env(4096)
        self.assertEqual((small.max_tokens, large.max_tokens), (4096, 8192))
        self.assertIsNot(small, large)
        self.assertIs(small, again)

    def _cached_adapter_env(self, max_tokens):
        with tpu_envs.SGLANG_TPU_DSV41_SEGMENT_TOKEN_CACHE_MAX_TOKENS.override(
            max_tokens
        ):
            return self._cached_adapter()


class TestSelfCheckCorpus(_Base):
    def test_corpus_covers_every_added_token_and_tool_calls(self):
        bodies = seg.self_check_bodies(tuple(self.added))
        text = json.dumps(bodies, ensure_ascii=False)
        missing = [
            token
            for token in self.added
            if json.dumps(token, ensure_ascii=False)[1:-1] not in text
        ]
        self.assertEqual(missing, [])
        self.assertTrue(any(m.get("tool_calls") for b in bodies for m in b["messages"]))
        self.assertTrue(any(m["role"] == "tool" for b in bodies for m in b["messages"]))

    def test_mismatch_on_an_added_token_outside_the_fixed_pieces_disables(self):
        token = "<｜fim▁hole｜>"
        self.assertNotIn(token, "".join(seg._PIECES))
        real = seg.CachedPromptEncoding._encode_texts

        def corrupt(self, texts):
            out = real(self, texts)
            for text, ids in zip(texts, out):
                if token in text:
                    ids.append(0)
            return out

        with (
            _hooked(),
            mock.patch.object(seg.CachedPromptEncoding, "_encode_texts", corrupt),
            self.assertLogs(seg.logger, level="INFO") as logs,
        ):
            adapter = _adapter(self.hf)
        self.assertNotIsInstance(
            adapter.deepseek_recipe._encoding, seg.CachedPromptEncoding
        )
        self.assertTrue(any("self-check mismatch" in l for l in logs.output))


class TestFallbackLogging(_Base):
    def test_unexpected_error_logged_after_expected_fallback(self):
        image = {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {"url": "data:image/png;base64,AAAA"},
                        }
                    ],
                }
            ]
        }
        plain = {"messages": [{"role": "user", "content": "hello"}]}
        with _hooked():
            cached, cache = self._cached_adapter()
            with self.assertLogs(seg.logger, level="INFO") as logs:
                self.assertSameIds(cached, image, allow_fallback=True)
                self.assertSameIds(cached, image, allow_fallback=True)
                with mock.patch.object(
                    seg.CachedPromptEncoding,
                    "_encode_texts",
                    side_effect=RuntimeError("boom"),
                ):
                    self.assertSameIds(cached, plain, allow_fallback=True)
                    self.assertSameIds(cached, plain, allow_fallback=True)
        info = [
            l for l in logs.output if l.startswith("INFO") and "reference encode" in l
        ]
        warn = [l for l in logs.output if l.startswith("WARNING")]
        self.assertEqual(len(info), 1)
        self.assertEqual(len(warn), 1)
        self.assertIn("RuntimeError: boom", warn[0])
        self.assertEqual(cache.snapshot()["fallbacks"], 4)


class TestCounters(_Base):
    def test_engagement_and_counters(self):
        prev, nxt = _agentx_turns(self.hf, 9_000, 1_000, seed=5)
        with _hooked():
            with self.assertLogs(seg.logger, level="INFO") as logs:
                cached, cache = self._cached_adapter()
            self.assertTrue(
                any("site=segment_token_cache used=True" in l for l in logs.output)
            )
            base = cache.snapshot()  # the adapter's boot encode
            ids_prev = self.assertSameIds(cached, prev)
            mid = cache.snapshot()
            self.assertEqual(mid["requests"] - base["requests"], 1)
            # Every newly tokenized segment is cached (no eviction at 8M tokens).
            self.assertEqual(
                mid["miss_tokens"] - base["miss_tokens"], mid["tokens"] - base["tokens"]
            )
            self.assertLessEqual(
                mid["hit_tokens"]
                + mid["miss_tokens"]
                - base["hit_tokens"]
                - base["miss_tokens"],
                len(ids_prev),
            )
            self.assertSameIds(cached, nxt)
            end = cache.snapshot()
            self.assertGreater(end["hits"] - mid["hits"], 5)
            self.assertGreaterEqual(
                end["hit_tokens"] - mid["hit_tokens"], len(ids_prev) * 0.9
            )
            self.assertGreater(end["bytes"], 4 * end["tokens"])
            with self.assertLogs(seg.logger, level="INFO") as logs:
                seg.log_counters(cache)
            line = logs.output[0]
            for field in ("hits=", "misses=", "hit_tokens=", "miss_tokens=", "evictions=", "bytes=", "disabled_reason=none"):  # fmt: skip
                self.assertIn(field, line)


# --- SGLANG_TPU_DSV41_PARALLEL_PROMPT_ENCODE ------------------------------------

_CUT_EDGE_TEXTS = seg._CUT_EDGES + (
    "a\nb",
    "\nA",
    "x\n\nY",
    "  \nq",
    "!\nz",
    "\t\nT",
    "1\na",
    "é\na",
    "\r\nb",
    "\n\r\nb",
    "<think>\nabc",
    "abc\n</think>",
)


@contextmanager
def _parallel(chunk_chars, cache=False, **env):
    """The plugin's hook with PARALLEL_PROMPT_ENCODE on (and the segment cache only
    when ``cache``), fresh per-process state."""
    env.setdefault("SGLANG_TPU_DSV41_SEGMENT_TOKEN_CACHE_ALLOW_UNVALIDATED", True)

    def init(self, *args, **kwargs):
        _ORIGINAL_INIT(self, *args, **kwargs)
        seg.after_recipe_init(None, self, *args, **kwargs)

    seg._STATES.clear()
    overrides = [
        tpu_envs.SGLANG_TPU_DSV41_SEGMENT_TOKEN_CACHE.override(cache),
        tpu_envs.SGLANG_TPU_DSV41_PARALLEL_PROMPT_ENCODE.override(True),
        tpu_envs.SGLANG_TPU_DSV41_PARALLEL_PROMPT_ENCODE_CHUNK_CHARS.override(
            chunk_chars
        ),
    ]
    for name, value in env.items():
        overrides.append(getattr(tpu_envs, name).override(value))
    try:
        for override in overrides:
            override.__enter__()
        with mock.patch.object(renderer.DeepSeekRecipe, "__init__", init):
            yield
    finally:
        for override in reversed(overrides):
            override.__exit__(None, None, None)
        seg._STATES.clear()


def _long_text(rng, pieces, size):
    """Lines of random pieces joined by every cut-edge text, about ``size`` chars."""
    out = []
    total = 0
    while total < size:
        part = rng.choice(pieces) + rng.choice(_CUT_EDGE_TEXTS) + rng.choice(pieces)
        out.append(part)
        total += len(part) + 1
    return "\n".join(out)


class TestSafePieces(CustomTestCase):
    def test_pieces_concatenate_and_cut_only_after_newline_before_letter(self):
        rng = random.Random(3)
        for _ in range(300):
            text = "".join(
                rng.choice(["ab", "\n", "\nA", " ", "1", "中", "!", "\r\n", "\nz", "x"])
                for _ in range(rng.randint(0, 400))
            )
            chunk = rng.randint(1, 60)
            pieces = seg.safe_pieces(text, chunk)
            self.assertEqual("".join(pieces), text)
            self.assertTrue(all(pieces) or text == "")
            at = 0
            for piece in pieces[:-1]:
                at += len(piece)
                self.assertEqual(text[at - 1], "\n")
                self.assertIn(text[at], seg._SAFE_CUT_NEXT)
                self.assertGreaterEqual(len(piece), chunk)

    def test_no_split_when_short_off_or_no_safe_cut(self):
        self.assertEqual(seg.safe_pieces("abc\ndef", 0), ["abc\ndef"])
        self.assertEqual(seg.safe_pieces("abc\ndef", 7), ["abc\ndef"])
        no_cut = "x1 " * 50 + "\n\n " * 50 + "\n1" * 50
        self.assertEqual(seg.safe_pieces(no_cut, 10), [no_cut])
        self.assertEqual(seg.safe_pieces("", 10), [""])


class TestParallelPromptEncode(_Base):
    def test_off_registers_nothing(self):
        # Exactly one proxy wraps recipe._encoding: parallel_prompt_encode.py alone,
        # this module whenever the cache is on.
        from sglang_tpu.models.deepseek_v41 import parallel_prompt_encode as ppe

        for cache in (False, True):
            for parallel in (False, True):
                with tpu_envs.SGLANG_TPU_DSV41_SEGMENT_TOKEN_CACHE.override(cache):
                    with tpu_envs.SGLANG_TPU_DSV41_PARALLEL_PROMPT_ENCODE.override(
                        parallel
                    ):
                        self.assertEqual(len(seg.hook_specs()), int(cache))
                        self.assertEqual(
                            len(ppe.hook_specs()), int(parallel and not cache)
                        )

    def test_registered_hooks_install_one_proxy(self):
        """The hooks both modules register, run as the plugin would: one proxy
        (or none) over the native encoding, and reference ids, in every flag
        combination."""
        from sglang_tpu.models.deepseek_v41 import parallel_prompt_encode as ppe

        proxies = (seg.CachedPromptEncoding, ppe.ParallelPromptEncoding)
        rng = random.Random(31)
        pieces = _pieces(self.added, rng)
        payload = {
            "messages": [
                {"role": "user", "content": _long_text(rng, pieces, 3000)},
                {"role": "assistant", "content": _long_text(rng, pieces, 500)},
                {"role": "user", "content": _long_text(rng, pieces, 2000)},
            ]
        }
        expected_type = {
            (False, False): None,
            (False, True): ppe.ParallelPromptEncoding,
            (True, False): seg.CachedPromptEncoding,
            (True, True): seg.CachedPromptEncoding,
        }
        for (cache, parallel), want in expected_type.items():
            with self.subTest(cache=cache, parallel=parallel):
                overrides = [
                    tpu_envs.SGLANG_TPU_DSV41_SEGMENT_TOKEN_CACHE.override(cache),
                    tpu_envs.SGLANG_TPU_DSV41_PARALLEL_PROMPT_ENCODE.override(parallel),
                    tpu_envs.SGLANG_TPU_DSV41_PARALLEL_PROMPT_ENCODE_CHUNK_CHARS.override(
                        64
                    ),
                    tpu_envs.SGLANG_TPU_DSV41_SEGMENT_TOKEN_CACHE_ALLOW_UNVALIDATED.override(
                        True
                    ),
                ]
                seg._STATES.clear()
                getattr(ppe, "_STATES", {}).clear()
                try:
                    for override in overrides:
                        override.__enter__()
                    hooks = [hook for _, hook, _ in seg.hook_specs() + ppe.hook_specs()]

                    def init(recipe, *args, **kwargs):
                        _ORIGINAL_INIT(recipe, *args, **kwargs)
                        for hook in hooks:
                            hook(None, recipe, *args, **kwargs)

                    with mock.patch.object(renderer.DeepSeekRecipe, "__init__", init):
                        adapter = _adapter(self.hf)
                finally:
                    for override in reversed(overrides):
                        override.__exit__(None, None, None)
                encoding = adapter.deepseek_recipe._encoding
                if want is None:
                    self.assertNotIsInstance(encoding, proxies)
                else:
                    self.assertIs(type(encoding), want)
                    self.assertNotIsInstance(encoding._inner, proxies)
                for thinking in (False, True):
                    self.assertEqual(
                        _encode(adapter, payload, thinking),
                        _encode(self.ref, payload, thinking),
                    )
                seg._STATES.clear()
                getattr(ppe, "_STATES", {}).clear()

    def test_cut_lemma_on_the_tokenizer(self):
        """encode(text) == encode(text[:p]) + encode(text[p:]) at every safe cut p,
        on the sanitized plain tokenizer the proxy encodes with."""
        plain = seg.build_plain_tokenizer(self.hf.backend_tokenizer.to_str())
        rng = random.Random(11)
        pieces = _pieces(self.added, rng)
        enc = lambda t: plain.encode(t, add_special_tokens=False).ids
        checked = 0
        for _ in range(60):
            text = _long_text(rng, pieces, 600)
            full = enc(text)
            for p in range(1, len(text)):
                if text[p - 1] == "\n" and text[p] in seg._SAFE_CUT_NEXT:
                    self.assertEqual(
                        enc(text[:p]) + enc(text[p:]), full, repr(text[p - 20 : p + 20])
                    )
                    checked += 1
        self.assertGreater(checked, 500)

    def test_adversarial_long_conversations_match_reference(self):
        rng = random.Random(17)
        pieces = _pieces(self.added, rng)
        for chunk in (1, 37, 512):
            with _parallel(chunk):
                adapter, cache = self._cached_adapter()
                self.assertIsInstance(cache, seg.NullSegmentCache)
                self.assertEqual(adapter.deepseek_recipe._encoding._chunk_chars, chunk)
                for trial in range(40):
                    payload = _random_payload(rng, pieces, trial)
                    for message in payload["messages"]:
                        if rng.random() < 0.6:
                            message["content"] += _long_text(rng, pieces, 2000)
                    for thinking in (False, True):
                        try:
                            _encode(self.ref, payload, thinking)
                        except ValueError:
                            with self.assertRaises(ValueError):
                                _encode(adapter, payload, thinking)
                            continue
                        self.assertSameIds(adapter, payload, thinking)
                snapshot = cache.snapshot()
                self.assertEqual(snapshot["entries"], 0)
                self.assertEqual(snapshot["hits"], 0)
                self.assertGreater(snapshot["misses"], 0)

    def test_with_segment_cache_cold_and_warm(self):
        rng = random.Random(23)
        pieces = _pieces(self.added, rng)
        with _parallel(64, cache=True):
            adapter, cache = self._cached_adapter()
            self.assertNotIsInstance(cache, seg.NullSegmentCache)
            payload = {
                "messages": [
                    {"role": "user", "content": _long_text(rng, pieces, 5000)},
                    {"role": "assistant", "content": _long_text(rng, pieces, 900)},
                    {"role": "user", "content": _long_text(rng, pieces, 3000)},
                ]
            }
            for _ in range(2):
                self.assertSameIds(adapter, payload, True)
            self.assertGreater(cache.snapshot()["hits"], 0)

    def test_self_check_runs_cut_bodies_and_logs_engagement(self):
        calls = []
        original = seg.cut_check_bodies

        def spy(chunk_chars):
            calls.append(chunk_chars)
            return original(chunk_chars)

        with mock.patch.object(seg, "cut_check_bodies", spy):
            with _parallel(300):
                with self.assertLogs(seg.logger, "INFO") as logs:
                    self._cached_adapter()
        # The configured chunk, then the tiny-chunk pass over 256-char bodies.
        self.assertEqual(calls, [300, 256])
        line = next(l for l in logs.output if "used=True" in l)
        self.assertIn("cache=off parallel_chunk_chars=300", line)

    def test_self_check_mismatch_keeps_reference(self):
        def broken(text, chunk_chars):
            pieces = original(text, chunk_chars)
            return [p.replace("\n", " ") for p in pieces] if len(pieces) > 1 else pieces

        original = seg.safe_pieces
        with mock.patch.object(seg, "safe_pieces", broken):
            with _parallel(64):
                adapter = _adapter(self.hf)
        self.assertNotIsInstance(
            adapter.deepseek_recipe._encoding, seg.CachedPromptEncoding
        )

    def test_agentx_sized_prompt(self):
        rng = random.Random(29)
        pieces = _pieces(self.added, rng)
        payload = {
            "messages": [
                {"role": "system", "content": _long_text(rng, pieces, 20000)},
                {"role": "user", "content": _long_text(rng, pieces, 300000)},
            ]
        }
        with _parallel(8192):
            adapter, _ = self._cached_adapter()
            self.assertSameIds(adapter, payload, True)

    def test_gates_keep_the_reference_or_the_unsplit_cache(self):
        import json as _json

        def off_reason(**kw):
            with _parallel(64, **kw.pop("env", {})):
                with mock.patch.dict(os.environ, kw.pop("environ", {})):
                    with self.assertLogs(seg.logger, "INFO") as logs:
                        adapter = _adapter(self.hf)
            return adapter, "\n".join(logs.output)

        adapter, out = off_reason(environ={"TOKENIZERS_PARALLELISM": "false"})
        self.assertIn("parallel_prompt_encode used=False", out)
        self.assertNotIsInstance(
            adapter.deepseek_recipe._encoding, seg.CachedPromptEncoding
        )
        adapter, out = off_reason(
            env={"SGLANG_TPU_DSV41_PARALLEL_PROMPT_ENCODE_CHUNK_CHARS": 0}
        )
        self.assertIn("CHUNK_CHARS <= 0", out)
        # A pre-tokenizer the argument does not cover: splitting stays off.
        cfg = _json.loads(self.hf.backend_tokenizer.to_str())
        cfg["pre_tokenizer"]["pretokenizers"].insert(
            0,
            {
                "type": "Split",
                "pattern": {"Regex": "x(?=y)"},
                "behavior": "Isolated",
                "invert": False,
            },
        )
        self.assertIsNotNone(seg._proven_split_structure(_json.dumps(cfg)))
        self.assertIsNone(
            seg._proven_split_structure(self.hf.backend_tokenizer.to_str())
        )
        # With the segment cache on, a gated split keeps the (unsplit) cache.
        with mock.patch.dict(os.environ, {"TOKENIZERS_PARALLELISM": "false"}):
            with _parallel(64, cache=True):
                adapter, _ = self._cached_adapter()
        self.assertEqual(adapter.deepseek_recipe._encoding._chunk_chars, 0)


if __name__ == "__main__":
    unittest.main()
