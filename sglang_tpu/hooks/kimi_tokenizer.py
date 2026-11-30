"""Reuse a Kimi tokenizer's encodings of chat segments across requests.

Why: a Kimi-K3 chat renders to segments (structural markers, each message's
     text) that the remote-code tokenizer encodes one by one
     (``_encode_text_piece``: a Python pass over every character, then
     tiktoken). An AgentX turn resends the whole session, so every request
     encodes 300k-570k tokens of text the session's last turn already
     encoded: about 1 ms a thousand prompt tokens ahead of the prefill.
How: AFTER TokenizerManager.init_tokenizer_and_processor, when
     SGLANG_TPU_KIMI_TOKENIZER_SEGMENT_CACHE_TOKENS is set and the tokenizer
     has ``_encode_text_piece``, an instance attribute memoizes it on
     ``(allow_special_tokens, text)`` (least recently used out past that many
     cached tokens). The encoding is a function of those arguments alone, so
     the ids are the same; each call returns a new list.
     With SGLANG_TPU_KIMI_TOKENIZER_IDS_ARRAY too, each cached segment also
     keeps its ids as an int64 array, the tokenizer's ``_encode_chat_segments``
     concatenates both (a list carrying the array, which any change to the list
     drops), and AROUND TokenizerManager._create_tokenized_object the array is
     handed over in place of the list, so the manager's ``array("q", ids)``
     copies an array rather than converting a 300k-570k element list.
     With SGLANG_TPU_KIMI_TOKENIZER_OPT_ARRAY_VOCAB_CHECK as well, AROUND
     TokenizerManager._validate_input_ids_in_vocab reads that array's min and
     max (numpy) instead of looping over the list in Python (~16 ms at 377k
     ids); the ids are the same, so is the check and its error. A list that
     lost its array (truncated) takes the original loop.
Upstream seam issue: not filed (the tokenizer is the model's remote code).
Remove when: the tokenizer caches segment encodings itself, or sglang
     tokenizes only a session's new messages.
"""

from __future__ import annotations

import collections
import logging
import threading
from array import array
from typing import Any, Callable

logger = logging.getLogger(__name__)


class SegmentEncodingCache:
    """``encode(text, allow_special_tokens)`` through a memo of up to
    ``max_tokens`` cached token ids (with ``arrays``, each also kept as an
    int64 array)."""

    def __init__(
        self, encode: Callable[..., list[int]], max_tokens: int, arrays: bool = False
    ) -> None:
        if max_tokens <= 0:
            raise ValueError(f"a segment cache of {max_tokens} tokens")
        self._encode = encode
        self.max_tokens = max_tokens
        self.arrays = arrays
        self._entries: collections.OrderedDict[
            tuple[bool, str], tuple[tuple[int, ...], array | None]
        ] = collections.OrderedDict()
        self._tokens = 0
        self._lock = threading.Lock()
        self.hits = self.misses = 0

    def entry(
        self, text: str, allow_special_tokens: bool = True
    ) -> tuple[tuple[int, ...], array | None]:
        """``text``'s ids (a tuple, and with ``arrays`` an int64 array)."""
        key = (bool(allow_special_tokens), text)
        with self._lock:
            found = self._entries.get(key)
            if found is not None:
                self._entries.move_to_end(key)
                self.hits += 1
                return found
        encoded = self._encode(text, allow_special_tokens=allow_special_tokens)
        found = (tuple(encoded), array("q", encoded) if self.arrays else None)
        with self._lock:
            self.misses += 1
            size = len(found[0])
            if size <= self.max_tokens and key not in self._entries:
                self._entries[key] = found
                self._tokens += size
                while self._tokens > self.max_tokens:
                    _, old = self._entries.popitem(last=False)
                    self._tokens -= len(old[0])
        return found

    def __call__(self, text: str, allow_special_tokens: bool = True) -> list[int]:
        if type(text) is not str:
            return self._encode(text, allow_special_tokens=allow_special_tokens)
        return list(self.entry(text, allow_special_tokens)[0])


class IdsWithArray(list):
    """A chat's ids carrying the same ids as an int64 array (``k3_array``);
    any change to the list drops the array. Copies, slices and pickles are
    plain lists."""

    __slots__ = ("k3_array",)

    def __init__(self, *args) -> None:
        super().__init__(*args)
        self.k3_array: array | None = None

    def __reduce__(self):
        return (list, (list(self),))


def _dropping(name: str):
    base = getattr(list, name)

    def method(self, *args, **kwargs):
        self.k3_array = None
        return base(self, *args, **kwargs)

    method.__name__ = name
    return method


for _name in (
    "__setitem__",
    "__delitem__",
    "__iadd__",
    "__imul__",
    "append",
    "extend",
    "insert",
    "pop",
    "remove",
    "clear",
    "sort",
    "reverse",
):
    setattr(IdsWithArray, _name, _dropping(_name))


def chat_segments_encoder(cache: SegmentEncodingCache, original: Callable):
    """The tokenizer's ``_encode_chat_segments`` over ``cache``: each
    segment's ids in turn (as the remote code extends them), returned as an
    IdsWithArray."""

    def _encode_chat_segments(segments):
        segments = list(segments)
        if any(type(segment.text) is not str for segment in segments):
            return original(segments)
        ids, ids_array = IdsWithArray(), array("q")
        extend = list.extend
        for segment in segments:
            piece, piece_array = cache.entry(segment.text, segment.allow_special)
            extend(ids, piece)
            ids_array.extend(piece_array)
        ids.k3_array = ids_array
        return ids

    return _encode_chat_segments


def install(tokenizer: Any, max_tokens: int, ids_array: bool = False) -> bool:
    """Memoize ``tokenizer._encode_text_piece`` (an instance attribute over
    the class's method), and with ``ids_array`` encode chats through
    chat_segments_encoder; False when the tokenizer has no
    ``_encode_text_piece``."""
    encode = getattr(tokenizer, "_encode_text_piece", None)
    if encode is None or isinstance(encode, SegmentEncodingCache):
        return False
    cache = SegmentEncodingCache(encode, max_tokens, arrays=ids_array)
    tokenizer._encode_text_piece = cache
    chat = getattr(tokenizer, "_encode_chat_segments", None)
    if ids_array and chat is not None:
        tokenizer._encode_chat_segments = chat_segments_encoder(cache, chat)
    return True


def cache_kimi_segments(result: None, manager: Any, *args, **kwargs) -> None:
    """AFTER TokenizerManager.init_tokenizer_and_processor."""
    from sglang_tpu.envs import envs as tpu_envs

    max_tokens = tpu_envs.SGLANG_TPU_KIMI_TOKENIZER_SEGMENT_CACHE_TOKENS.get()
    ids_array = tpu_envs.SGLANG_TPU_KIMI_TOKENIZER_IDS_ARRAY.get()
    tokenizer = getattr(manager, "tokenizer", None)
    if (
        max_tokens > 0
        and tokenizer is not None
        and install(tokenizer, max_tokens, ids_array=ids_array)
    ):
        logger.info(
            "Kimi tokenizer: segment encodings cached (up to %d tokens)%s",
            max_tokens,
            ", ids as arrays" if ids_array else "",
        )
    return result


def send_ids_array(
    original, manager: Any, obj: Any, input_text: Any, input_ids=None, *args, **kwargs
):
    """AROUND TokenizerManager._create_tokenized_object: a chat's ids array
    in place of its (unchanged) list."""
    ids_array = getattr(input_ids, "k3_array", None)
    if ids_array is not None and len(ids_array) == len(input_ids):
        input_ids = ids_array
    return original(manager, obj, input_text, input_ids, *args, **kwargs)


def check_vocab_on_array(original, manager: Any, obj: Any, *args, **kwargs) -> None:
    """AROUND TokenizerManager._validate_input_ids_in_vocab: the same check
    on a chat's ids array (min and max), when the ids carry one."""
    input_ids = getattr(obj, "input_ids", None)
    ids_array = getattr(input_ids, "k3_array", None)
    if (
        ids_array is None
        or not len(input_ids)
        or len(ids_array) != len(input_ids)
        or ids_array.typecode != "q"
        or obj.input_embeds is not None
        or obj.positional_embed_overrides is not None
    ):
        return original(manager, obj, *args, **kwargs)
    import numpy as np

    values = np.frombuffer(ids_array, dtype=np.int64)
    min_id, max_id = int(values.min()), int(values.max())
    vocab_size = manager.model_config.vocab_size
    if min_id < 0 or max_id >= vocab_size:
        bad_id = min_id if min_id < 0 else max_id
        raise ValueError(
            f"input_ids contains out-of-vocabulary token id {bad_id}; "
            f"valid range is [0, {vocab_size})."
        )
    return None


def hook_specs() -> list[tuple]:
    from sglang.srt.plugins.hook_registry import HookType
    from sglang_tpu.envs import envs as tpu_envs

    manager = "sglang.srt.managers.tokenizer_manager.TokenizerManager"
    specs = [
        (f"{manager}.init_tokenizer_and_processor", cache_kimi_segments, HookType.AFTER)
    ]
    if tpu_envs.SGLANG_TPU_KIMI_TOKENIZER_IDS_ARRAY.get():
        specs.append(
            (f"{manager}._create_tokenized_object", send_ids_array, HookType.AROUND)
        )
        if tpu_envs.SGLANG_TPU_KIMI_TOKENIZER_OPT_ARRAY_VOCAB_CHECK.get():
            specs.append(
                (
                    f"{manager}._validate_input_ids_in_vocab",
                    check_vocab_on_array,
                    HookType.AROUND,
                )
            )
    return specs
