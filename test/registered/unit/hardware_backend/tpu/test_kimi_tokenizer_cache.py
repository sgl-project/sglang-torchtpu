"""A Kimi tokenizer's chat segment encodings reused across requests
(sglang_tpu/hooks/kimi_tokenizer.py): the same ids, new text encoded once."""

import copy
import pickle
import unittest
from array import array
from types import SimpleNamespace

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.hooks import kimi_tokenizer

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class FakeKimiTokenizer:
    """The remote-code tokenizer's shape: chat segments encoded one by one."""

    def __init__(self):
        self.calls = []

    def _encode_text_piece(self, text, allow_special_tokens=True):
        self.calls.append((text, allow_special_tokens))
        return [ord(c) + (0 if allow_special_tokens else 100_000) for c in text]

    def _encode_chat_segments(self, segments):
        token_ids = []
        for segment in segments:
            token_ids.extend(
                self._encode_text_piece(
                    segment.text, allow_special_tokens=segment.allow_special
                )
            )
        return token_ids


def segments(*texts, allow=True):
    return [SimpleNamespace(text=t, allow_special=allow) for t in texts]


class TestSegmentEncodingCache(CustomTestCase):
    def test_same_ids_and_only_new_segments_encoded(self):
        plain, cached = FakeKimiTokenizer(), FakeKimiTokenizer()
        self.assertTrue(kimi_tokenizer.install(cached, 1000))
        turn1 = segments("<|user|>", "hello there", "<|assistant|>")
        turn2 = turn1 + segments("a reply", "<|user|>", "and more")
        for turn in (turn1, turn2):
            self.assertEqual(
                cached._encode_chat_segments(turn), plain._encode_chat_segments(turn)
            )
        # The second turn encoded only the segments it added.
        self.assertEqual(
            [text for text, _ in cached.calls],
            ["<|user|>", "hello there", "<|assistant|>", "a reply", "and more"],
        )
        cache = cached._encode_text_piece
        self.assertEqual((cache.hits, cache.misses), (4, 5))

    def test_allow_special_is_part_of_the_key(self):
        tok = FakeKimiTokenizer()
        kimi_tokenizer.install(tok, 1000)
        a = tok._encode_chat_segments(segments("<|x|>"))
        b = tok._encode_chat_segments(segments("<|x|>", allow=False))
        self.assertNotEqual(a, b)
        self.assertEqual(b, FakeKimiTokenizer()._encode_text_piece("<|x|>", False))
        self.assertEqual(len(tok.calls), 2)

    def test_each_call_returns_a_new_list(self):
        tok = FakeKimiTokenizer()
        kimi_tokenizer.install(tok, 1000)
        first = tok._encode_text_piece("abc")
        first.append(-1)
        self.assertEqual(tok._encode_text_piece("abc"), [97, 98, 99])
        second = tok._encode_text_piece("abc")
        second[0] = -1
        self.assertEqual(tok._encode_text_piece("abc"), [97, 98, 99])

    def test_least_recently_used_out_past_the_budget(self):
        tok = FakeKimiTokenizer()
        kimi_tokenizer.install(tok, 10)
        tok._encode_text_piece("aaaa")
        tok._encode_text_piece("bbbb")
        tok._encode_text_piece("aaaa")  # a is now the most recently used
        tok._encode_text_piece("cccc")  # 12 tokens: b goes
        tok.calls.clear()
        tok._encode_text_piece("aaaa")
        tok._encode_text_piece("cccc")
        self.assertEqual(tok.calls, [])
        tok._encode_text_piece("bbbb")
        self.assertEqual(tok.calls, [("bbbb", True)])
        # A text longer than the whole budget is encoded but never kept.
        tok.calls.clear()
        long = "z" * 11
        self.assertEqual(tok._encode_text_piece(long), [ord("z")] * 11)
        tok._encode_text_piece(long)
        self.assertEqual(tok.calls, [(long, True), (long, True)])
        self.assertLessEqual(tok._encode_text_piece._tokens, 10)

    def test_install_needs_the_method_and_runs_once(self):
        self.assertFalse(kimi_tokenizer.install(SimpleNamespace(), 10))
        tok = FakeKimiTokenizer()
        self.assertTrue(kimi_tokenizer.install(tok, 10))
        cache = tok._encode_text_piece
        self.assertFalse(kimi_tokenizer.install(tok, 10))
        self.assertIs(tok._encode_text_piece, cache)
        with self.assertRaises(ValueError):
            kimi_tokenizer.SegmentEncodingCache(lambda *a, **k: [], 0)

    def test_hook_follows_the_env(self):
        manager = SimpleNamespace(tokenizer=FakeKimiTokenizer())
        with tpu_envs.SGLANG_TPU_KIMI_TOKENIZER_SEGMENT_CACHE_TOKENS.override(0):
            kimi_tokenizer.cache_kimi_segments(None, manager)
        self.assertNotIsInstance(
            manager.tokenizer.__dict__.get("_encode_text_piece"),
            kimi_tokenizer.SegmentEncodingCache,
        )
        with tpu_envs.SGLANG_TPU_KIMI_TOKENIZER_SEGMENT_CACHE_TOKENS.override(64):
            kimi_tokenizer.cache_kimi_segments(None, manager)
        self.assertIsInstance(
            manager.tokenizer._encode_text_piece, kimi_tokenizer.SegmentEncodingCache
        )
        self.assertEqual(manager.tokenizer._encode_text_piece.max_tokens, 64)
        # No tokenizer (skip_tokenizer_init): nothing to do.
        with tpu_envs.SGLANG_TPU_KIMI_TOKENIZER_SEGMENT_CACHE_TOKENS.override(64):
            kimi_tokenizer.cache_kimi_segments(None, SimpleNamespace(tokenizer=None))


class TestIdsArray(CustomTestCase):
    """With ids arrays: a chat's ids come with an int64 array of the same ids,
    which the tokenizer manager takes in place of the list."""

    def _pair(self):
        plain, fast = FakeKimiTokenizer(), FakeKimiTokenizer()
        self.assertTrue(kimi_tokenizer.install(fast, 1000, ids_array=True))
        return plain, fast

    def test_the_array_holds_the_same_ids(self):
        plain, fast = self._pair()
        turn1 = segments("<|user|>", "hello there", "<|assistant|>")
        turn2 = turn1 + segments("a reply", "<x>", allow=False)
        for turn in (turn1, turn2, turn1):
            ids = fast._encode_chat_segments(turn)
            self.assertIsInstance(ids, kimi_tokenizer.IdsWithArray)
            self.assertEqual(ids, plain._encode_chat_segments(turn))
            self.assertEqual(ids.k3_array.typecode, "q")
            self.assertEqual(ids.k3_array.tolist(), list(ids))
        # Encoded once each, as without arrays.
        self.assertEqual(len(fast.calls), 5)
        # A chat with a non-text segment takes the tokenizer's own path.
        odd = [SimpleNamespace(text=b"raw", allow_special=True)]
        fast._encode_text_piece = lambda text, allow_special_tokens=True: [1, 2]
        self.assertNotIsInstance(
            fast._encode_chat_segments(odd), kimi_tokenizer.IdsWithArray
        )

    def test_any_change_to_the_list_drops_the_array(self):
        _, fast = self._pair()
        turn = segments("abc", "de")
        changes = (
            lambda ids: ids.append(1),
            lambda ids: ids.extend([1]),
            lambda ids: ids.insert(0, 1),
            lambda ids: ids.pop(),
            lambda ids: ids.remove(ids[0]),
            lambda ids: ids.clear(),
            lambda ids: ids.sort(),
            lambda ids: ids.reverse(),
            lambda ids: ids.__setitem__(0, 7),
            lambda ids: ids.__delitem__(slice(3, None)),
            lambda ids: ids.__iadd__([1]),
            lambda ids: ids.__imul__(2),
        )
        for change in changes:
            ids = fast._encode_chat_segments(turn)
            self.assertIsNotNone(ids.k3_array)
            change(ids)
            self.assertIsNone(ids.k3_array)
        ids = fast._encode_chat_segments(turn)
        # Copies are plain lists without the array.
        for copy_ in (ids[:], list(ids), ids + [], pickle.loads(pickle.dumps(ids))):
            self.assertIs(type(copy_), list)
            self.assertEqual(copy_, list(ids))
        self.assertIs(type(copy.copy(ids)), list)

    def test_the_manager_takes_the_array(self):
        _, fast = self._pair()
        ids = fast._encode_chat_segments(segments("hello", "world"))
        seen = []

        def original(manager, obj, text, input_ids, *rest):
            seen.append(input_ids)
            return (array("q", input_ids) if input_ids is not None else None), rest

        result, rest = kimi_tokenizer.send_ids_array(
            original, "mgr", "obj", "", ids, None, None, None
        )
        self.assertIs(seen[-1], ids.k3_array)
        self.assertEqual(result, array("q", list(ids)))
        self.assertEqual(rest, (None, None, None))
        # A plain list, or a list changed since (its array dropped), goes as is.
        plain = list(ids)
        kimi_tokenizer.send_ids_array(original, "mgr", "obj", "", plain)
        self.assertIs(seen[-1], plain)
        ids.append(5)
        kimi_tokenizer.send_ids_array(original, "mgr", "obj", "", input_ids=ids)
        self.assertIs(seen[-1], ids)
        kimi_tokenizer.send_ids_array(original, "mgr", "obj", "", None)
        self.assertIsNone(seen[-1])

    def test_hooks_follow_the_env(self):
        with tpu_envs.SGLANG_TPU_KIMI_TOKENIZER_IDS_ARRAY.override(False):
            self.assertEqual(len(kimi_tokenizer.hook_specs()), 1)
        with tpu_envs.SGLANG_TPU_KIMI_TOKENIZER_IDS_ARRAY.override(True):
            specs = kimi_tokenizer.hook_specs()
            self.assertEqual(len(specs), 2)
            self.assertTrue(specs[1][0].endswith("._create_tokenized_object"))
            manager = SimpleNamespace(tokenizer=FakeKimiTokenizer())
            with tpu_envs.SGLANG_TPU_KIMI_TOKENIZER_SEGMENT_CACHE_TOKENS.override(64):
                kimi_tokenizer.cache_kimi_segments(None, manager)
            ids = manager.tokenizer._encode_chat_segments(segments("ab"))
            self.assertEqual(ids.k3_array.tolist(), [97, 98])


if __name__ == "__main__":
    unittest.main()
