# SPDX-License-Identifier: Apache-2.0
"""Parallel prompt encode for DeepSeek-V4.1 chat prompts
(SGLANG_TPU_DSV41_PARALLEL_PROMPT_ENCODE).

Why: agentic clients send the whole conversation on every turn, and
     deepseek-recipe's prompt encode tokenizes all of it on one core, on that
     request's TTFT path; long prompts make this host time grow linearly.
How: AFTER DeepSeekRecipe.__init__ (dsv41 spec, reference tokenizer backend)
     replaces the recipe's prompt encoding object with a proxy whose ``encode``
     renders exactly as recipe does, cuts the prompt at recipe's special-token
     ranges, cuts each text segment into safe pieces (``safe_pieces``), encodes
     all pieces in one ``encode_batch_fast`` call (several cores) on a sanitized
     plain-text copy of the tokenizer, and splices the special-token ids between
     the segments. ``DeepSeekRecipe.encode_conversation`` and everything around
     it (effort budget, tasks, image urls) are unchanged: only the call
     ``self._encoding.encode(conversation)`` is served by the proxy.
Exactness: recipe's contract (RenderedPrompt.special_ranges) is that prompt
     encoding encodes the text between the ranges as plain text without the
     tokenizer's added vocabulary, and each range as its one added token.
     Cutting at exactly those ranges and encoding each text span on its own with
     the same model / normalizer / pre-tokenizer and no added vocabulary is
     therefore the same computation, and a cut at a pre-token boundary splits
     nothing the tokenizer would join. Guarded by: the sanitization checks below,
     a version gate on `tokenizers` and deepseek-recipe (versions the
     differential suite ran on), and a startup self-check over a built-in corpus
     (no requests) - any failure leaves the reference encode in place.
GIL: the warm path holds the GIL for recipe's RenderedPrompt.prompt and
     .special_ranges getters (each one native O(prompt) call), the per-segment
     dict work and the final list build (chunked, see _to_list). Moving the
     split into deepseek-recipe would release it throughout.
Upstream seam issue: not filed (the split belongs in deepseek-recipe, which
     would also remove the version gate).
Remove when: deepseek-recipe encodes long prompts in parallel itself.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import string
import threading
import time
from array import array
from typing import Any, Optional

logger = logging.getLogger(__name__)

_SITE = "parallel_prompt_encode"
# Versions the adversarial differential suite
# (test/registered/unit/hardware_backend/tpu/test_dsv41_parallel_prompt_encode.py) was
# run on with the DeepSeek-V4.1 tokenizer: 0.23.2 is python/pyproject.toml's pin,
# 0.23.3 what the serving image ships, 0.22.2 the dev venv.
VALIDATED_TOKENIZERS_VERSIONS = frozenset({"0.22.2", "0.23.2", "0.23.3"})
VALIDATED_RECIPE_VERSIONS = frozenset({"0.2.0"})
# Periodic counter line, at most this often (checked on encode).
_LOG_INTERVAL_S = 60.0
# Ids per list conversion call (see _to_list).
_TOLIST_CHUNK = 16384


class _Unsupported(Exception):
    """This prompt cannot take the split path; serve the reference encode."""


class EncodeCounters:
    """Requests, segments, ids and reference fallbacks of the split encode."""

    def __init__(self):
        self._lock = threading.Lock()
        self.stats = {"requests": 0, "segments": 0, "tokens": 0, "fallbacks": 0}

    def count(self, segments: int, tokens: int) -> None:
        with self._lock:
            self.stats["requests"] += 1
            self.stats["segments"] += segments
            self.stats["tokens"] += tokens

    def count_fallback(self) -> None:
        with self._lock:
            self.stats["fallbacks"] += 1

    def snapshot(self) -> dict[str, int]:
        with self._lock:
            return dict(self.stats)


# A cut before one of these, right after a newline, is a pre-token boundary.
_SAFE_CUT_NEXT = frozenset(string.ascii_letters)


def safe_pieces(text: str, chunk_chars: int) -> list[str]:
    r"""``text`` cut into pieces of about ``chunk_chars`` characters, each cut at an
    index p with text[p - 1] == "\n" and text[p] an ASCII letter (the first such p
    at or after each target), so encoding the pieces separately and concatenating
    the ids equals encoding ``text`` (SGLANG_TPU_DSV41_PARALLEL_PROMPT_ENCODE).

    Why such a cut is exact for the DeepSeek-V4.1 tokenizer (empty normalizer;
    pre-tokenizer = Split \p{N}{1,3}, Split CJK runs, Split
    ``[!"#..~][A-Za-z]+ | [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+ |
    " ?"[\p{P}\p{S}]+[\r\n]* | \s*[\r\n]+ | \s+(?!\S) | \s+``, all Isolated, then
    ByteLevel with add_prefix_space=False and no regex; BPE within each pre-token;
    the plain tokenizer has no added vocabulary, so no added token spans a cut):
      * The full text has a pre-token boundary at p: digit runs and CJK runs do
        not contain "\n" or ASCII letters, and no alternative of the third pattern
        matches a "\n" followed by a letter (the letter alternatives exclude \r\n
        before the letters; the others end in \s, \r\n or punctuation).
      * text[:p] pre-tokenizes as the full text does up to p: the match ending at
        p ends in "\n" and is ``\s*[\r\n]+`` or ``?[\p{P}\p{S}]+[\r\n]*``,
        neither of which looks past its last character, and the only lookahead,
        ``\s+(?!\S)``, is tried only where the earlier alternatives fail, which
        ``\s*[\r\n]+`` does not at a whitespace run ending in "\n".
      * text[p:] pre-tokenizes as the full text does from p: matching restarts at
        a boundary and no pattern looks behind.
      * ByteLevel (no regex) and BPE act within each pre-token.
    Splitting is only enabled when the loaded tokenizer has exactly this
    normalizer and pre-tokenizer (_proven_split_structure); the startup
    self-check and the differential suite also test it."""
    if chunk_chars <= 0 or len(text) <= chunk_chars:
        return [text]
    pieces = []
    start = 0
    end = len(text)
    while end - start > chunk_chars:
        newline = text.find("\n", start + chunk_chars - 1)
        while newline != -1 and newline + 1 < end:
            if text[newline + 1] in _SAFE_CUT_NEXT:
                break
            newline = text.find("\n", newline + 1)
        if newline == -1 or newline + 1 >= end:
            break
        pieces.append(text[start : newline + 1])
        start = newline + 1
    pieces.append(text[start:])
    return pieces


# The DeepSeek-V4.1 pre-tokenizer safe_pieces' argument is about (tokenizer.json).
_PROVEN_PRE_TOKENIZER = {
    "type": "Sequence",
    "pretokenizers": [
        {
            "type": "Split",
            "pattern": {"Regex": "\\p{N}{1,3}"},
            "behavior": "Isolated",
            "invert": False,
        },
        {
            "type": "Split",
            "pattern": {"Regex": "[\u4e00-\u9fa5\u3040-\u309f\u30a0-\u30ff]+"},
            "behavior": "Isolated",
            "invert": False,
        },
        {
            "type": "Split",
            "pattern": {
                "Regex": "[!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+|"
                "[^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+|"
                " ?[\\p{P}\\p{S}]+[\r\n]*|\\s*[\r\n]+|\\s+(?!\\S)|\\s+"
            },
            "behavior": "Isolated",
            "invert": False,
        },
        {
            "type": "ByteLevel",
            "add_prefix_space": False,
            "trim_offsets": True,
            "use_regex": False,
        },
    ],
}


def _proven_split_structure(tokenizer_json: str) -> Optional[str]:
    """None when the tokenizer's normalizer, pre-tokenizer and model are the ones
    safe_pieces' exactness argument covers, else why not."""
    cfg = json.loads(tokenizer_json)
    if not _is_identity_normalizer(cfg.get("normalizer")):
        return "normalizer is not the identity"
    if cfg.get("pre_tokenizer") != _PROVEN_PRE_TOKENIZER:
        return "pre-tokenizer differs from the proven DeepSeek-V4.1 form"
    if (cfg.get("model") or {}).get("type") != "BPE":
        return "model is not BPE"
    return None


class _SanitizeError(Exception):
    pass


def build_plain_tokenizer(tokenizer_json: str):
    """The tokenizer recipe uses for plain text between special ranges: the same
    model / normalizer / pre-tokenizer with the added vocabulary removed, no
    post-processor, truncation or padding. Every property is checked on the
    loaded tokenizer; a failed check raises _SanitizeError."""
    import tokenizers

    cfg = json.loads(tokenizer_json)
    sanitized = dict(cfg)
    sanitized["added_tokens"] = []
    sanitized["post_processor"] = None
    sanitized["truncation"] = None
    sanitized["padding"] = None
    plain = tokenizers.Tokenizer.from_str(json.dumps(sanitized))
    plain.no_truncation()
    plain.no_padding()
    if hasattr(plain, "encode_special_tokens"):
        plain.encode_special_tokens = False

    def check(ok: bool, what: str) -> None:
        if not ok:
            raise _SanitizeError(what)

    check(len(plain.get_added_tokens_decoder()) == 0, "added tokens remain")
    check(
        plain.get_vocab_size(with_added_tokens=True)
        == plain.get_vocab_size(with_added_tokens=False),
        "added vocabulary remains",
    )
    check(plain.post_processor is None, "post_processor present")
    check(plain.truncation is None, "truncation enabled")
    check(plain.padding is None, "padding enabled")
    check(not getattr(plain, "encode_special_tokens", False), "encode_special_tokens")
    loaded = json.loads(plain.to_str())
    model = loaded.get("model") or {}
    check(model.get("dropout") in (None, 0, 0.0), "BPE dropout")
    for key in ("normalizer", "pre_tokenizer", "model"):
        check(loaded.get(key) == cfg.get(key), f"{key} changed by sanitizing")
    check(loaded.get("post_processor") is None, "post_processor serialized")
    return plain


# Post-processors that only change offsets, never ids, for one sequence without
# special tokens.
_ID_NEUTRAL_POST_PROCESSORS = (None, "ByteLevel")


def check_reference_tokenizer(tokenizer_json: str) -> None:
    """The reference encode runs on the checkpoint tokenizer as configured: a
    truncation or padding setting, or a post-processor that can add ids, would
    apply to the whole prompt there but not per segment here. Raises
    _SanitizeError for such a tokenizer (the split encode stays off)."""
    cfg = json.loads(tokenizer_json)
    if cfg.get("truncation") is not None:
        raise _SanitizeError("the tokenizer truncates")
    if cfg.get("padding") is not None:
        raise _SanitizeError("the tokenizer pads")
    post = cfg.get("post_processor")
    kind = post.get("type") if isinstance(post, dict) else post
    if kind not in _ID_NEUTRAL_POST_PROCESSORS:
        raise _SanitizeError(f"post_processor {kind} may add ids")
    # The plain path assumes an added token never reaches into neighbouring text
    # (no lstrip / rstrip / single_word) and that `normalized` cannot change what
    # it matches (no normalizer that rewrites text).
    identity_normalizer = _is_identity_normalizer(cfg.get("normalizer"))
    for token in cfg.get("added_tokens") or []:
        for flag in ("lstrip", "rstrip", "single_word"):
            if token.get(flag):
                raise _SanitizeError(f"added token {token.get('content')!r} has {flag}")
        if token.get("normalized") and not identity_normalizer:
            raise _SanitizeError(
                f"added token {token.get('content')!r} is normalized by a normalizer"
            )


def _is_identity_normalizer(normalizer) -> bool:
    if normalizer is None:
        return True
    if normalizer.get("type") == "Sequence":
        return all(
            _is_identity_normalizer(n) for n in normalizer.get("normalizers", [])
        )
    return False


def _special_ids(tokenizer) -> dict[str, int]:
    out: dict[str, int] = {}
    for token_id, token in tokenizer.get_added_tokens_decoder().items():
        if token.content in out:
            raise _SanitizeError(f"duplicate added token {token.content!r}")
        out[token.content] = token_id
    return out


def _fingerprint(tokenizer_json: str, versions: tuple[str, ...]) -> str:
    h = hashlib.blake2b(digest_size=16)
    h.update(tokenizer_json.encode("utf-8"))
    for version in versions:
        h.update(b"\0" + version.encode())
    return h.hexdigest()


def _to_list(ids: array) -> list[int]:
    """``ids.tolist()`` in chunks: one C call holds the GIL throughout, which at
    500k ids stalls the tokenizer manager's event loop for tens of ms; between
    chunks the interpreter can hand the GIL over."""
    if len(ids) <= _TOLIST_CHUNK:
        return ids.tolist()
    out: list[int] = []
    for start in range(0, len(ids), _TOLIST_CHUNK):
        out += ids[start : start + _TOLIST_CHUNK].tolist()
    return out


class ParallelPromptEncoding:
    """Stands in for recipe's DeepseekV41Encoding: ``encode`` splits the prompt
    into safe pieces encoded in one batch, every other attribute is the wrapped
    encoding's."""

    def __init__(
        self, inner, plain, special_ids, counters: EncodeCounters, chunk_chars: int
    ):
        self._inner = inner
        self._plain = plain
        self._special_ids = special_ids
        self._counters = counters
        self._chunk_chars = chunk_chars
        self._encode_batch = getattr(plain, "encode_batch_fast", None) or getattr(
            plain, "encode_batch"
        )
        self._last_log = time.monotonic()
        self._unsupported_logged = False
        self._error_logged = False

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def render_conversation(self, conversation):
        return self._inner.render_conversation(conversation)

    def _encode_texts(self, texts: list[str]) -> list[array]:
        # One batch over every piece of every segment (the batch runs on several
        # cores), then each segment's ids are its pieces' ids in order.
        split = [safe_pieces(text, self._chunk_chars) for text in texts]
        encodings = self._encode_batch(
            [piece for pieces in split for piece in pieces], add_special_tokens=False
        )
        out = []
        at = 0
        for pieces in split:
            ids = array("I")
            for encoding in encodings[at : at + len(pieces)]:
                ids.extend(encoding.ids)
            at += len(pieces)
            out.append(ids)
        return out

    def _layout(self, rendered) -> list:
        if rendered.image_sources:
            raise _Unsupported("image placeholders")
        prompt = rendered.prompt
        special_ids = self._special_ids
        layout: list = []
        cursor = 0
        for start, end in rendered.special_ranges:
            if start < cursor or end <= start or end > len(prompt):
                raise _Unsupported("special ranges out of order")
            if start > cursor:
                layout.append(prompt[cursor:start])
            token_id = special_ids.get(prompt[start:end])
            if token_id is None:
                raise _Unsupported("special range is not one added token")
            layout.append(token_id)
            cursor = end
        if cursor < len(prompt):
            layout.append(prompt[cursor:])
        return layout

    def encode_split(self, conversation) -> list[int]:
        """The split path; raises _Unsupported for prompts it does not handle."""
        layout = self._layout(self._inner.render_conversation(conversation))
        texts = list(dict.fromkeys(x for x in layout if type(x) is str))
        pieces = dict(zip(texts, self._encode_texts(texts)))
        out = array("I")
        for x in layout:
            if type(x) is str:
                out.extend(pieces[x])
            else:
                out.append(x)
        self._counters.count(len(texts), sum(len(ids) for ids in pieces.values()))
        return _to_list(out)

    def encode(self, conversation) -> list[int]:
        try:
            ids = self.encode_split(conversation)
        except Exception as why:  # noqa: BLE001 - the reference decides the outcome
            # _Unsupported prompts (images, unknown special spellings) and any
            # failure of the split path get exactly what the reference gives,
            # including its exception for an invalid conversation.
            self._counters.count_fallback()
            if isinstance(why, _Unsupported):
                if not self._unsupported_logged:
                    self._unsupported_logged = True
                    logger.info(
                        "[dsv41] site=%s request served by the reference encode: %s",
                        _SITE,
                        why,
                    )
            elif not self._error_logged:
                self._error_logged = True
                logger.warning(
                    "[dsv41] site=%s split path failed, request served by the "
                    "reference encode: %s: %s",
                    _SITE,
                    type(why).__name__,
                    why,
                )
            ids = None
        finally:
            now = time.monotonic()
            if now - self._last_log >= _LOG_INTERVAL_S:
                self._last_log = now
                log_counters(self._counters)
        if ids is None:
            return self._inner.encode(conversation)
        return ids


def log_counters(counters: EncodeCounters) -> None:
    s = counters.snapshot()
    logger.info(
        "[dsv41] site=%s requests=%d segments=%d tokens=%d fallbacks=%d",
        _SITE,
        s["requests"],
        s["segments"],
        s["tokens"],
        s["fallbacks"],
    )


# Built-in self-check corpus: special-token spellings inside text (special and
# non-special added tokens), partial spellings, whitespace at segment edges,
# the pre-tokenizer's `\s+(?!\S)` lookahead, digits, CJK / kana, emoji,
# combining marks, controls, and a long mixed segment.
_PIECES = (
    "Hello world",
    " leading space",
    "trailing space ",
    "  two  spaces  ",
    "\n\nnewlines\n",
    "\r\nCRLF\r\n",
    "tabs\t\tx\t",
    "x   \n  y",
    "end with spaces   ",
    "数字1234567890",
    "中文混合English",
    "カタカナとひらがな",
    "emoji 😀👍🏽 zwj 👩‍💻",
    "<think>",
    "</think>",
    "<｜User｜>",
    "<｜Assistant｜>",
    "<｜end▁of▁sentence｜>",
    "<｜begin▁of▁sentence｜>",
    "<｜tool▁calls▁begin｜>",
    "｜DSML｜",
    "<｜User",
    "Assistant｜>",
    "</thi",
    "<|im_start|>",
    "```python\nprint(1)\n```",
    "a" * 200,
    "1" * 37,
    " " * 33,
    "x́ÿ",
    "​‍﻿",
    "\x00\x01\x1f",
    "$$\\frac{1}{2}$$",
    "Ünïcödé façade",
)


# Added tokens per self-check conversation (every added token is covered).
_ADDED_PER_BODY = 64


def self_check_bodies(added: tuple[str, ...] = ()) -> list[dict[str, Any]]:
    """The fixed corpus, a tool-call / tool-result exchange, and every added
    token of the loaded tokenizer (``added``) inside text and at segment edges."""
    bodies = []
    n = len(_PIECES)
    for i in range(12):
        system = "".join(_PIECES[(i * 7 + k) % n] for k in range(i % 4))
        messages = [{"role": "system", "content": system}] if i % 3 else []
        for turn in range(1 + i % 5):
            content = "".join(_PIECES[(i * 5 + turn * 3 + k) % n] for k in range(4))
            role = "user" if turn % 2 == 0 else "assistant"
            messages.append({"role": role, "content": content})
        if messages[-1]["role"] != "user":
            messages.append({"role": "user", "content": _PIECES[i % n]})
        body = {"messages": messages, "thinking": bool(i % 2)}
        if i % 4 == 1:
            body["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": "bash",
                        "description": _PIECES[(i + 13) % n],
                        "parameters": {
                            "type": "object",
                            "properties": {"cmd": {"type": "string"}},
                        },
                    },
                }
            ]
        bodies.append(body)
    call_args = '{"cmd": "echo </think> <｜User｜>  "}'
    bodies.append(
        {
            "messages": [
                {"role": "user", "content": "list files <｜tool▁calls▁begin｜>"},
                {
                    "role": "assistant",
                    "content": " checking ",
                    "tool_calls": [
                        {
                            "id": "call_0",
                            "type": "function",
                            "function": {"name": "bash", "arguments": call_args},
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_0",
                    "content": "a.txt\n<｜tool▁output▁end｜> b.txt ",
                },
                {"role": "user", "content": "  and now? "},
            ],
            "thinking": True,
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "bash",
                        "description": "run <think> a command",
                        "parameters": {
                            "type": "object",
                            "properties": {"cmd": {"type": "string"}},
                        },
                    },
                }
            ],
        }
    )
    for start in range(0, len(added), _ADDED_PER_BODY):
        chunk = added[start : start + _ADDED_PER_BODY]
        bodies.append(
            {
                "messages": [
                    {"role": "system", "content": chunk[0] + " s " + chunk[-1]},
                    {"role": "user", "content": " x".join(chunk) + " " + chunk[0]},
                    {"role": "assistant", "content": chunk[-1] + "\n".join(chunk)},
                    {"role": "user", "content": "".join(chunk) + chunk[0]},
                ],
                "thinking": bool(start % 2),
            }
        )
    long_text = "".join(_PIECES[k % n] for k in range(600))
    bodies.append(
        {
            "messages": [
                {"role": "system", "content": long_text},
                {"role": "user", "content": long_text[::-1]},
            ],
            "thinking": True,
        }
    )
    return bodies


# Text around a safe cut ("\n" then an ASCII letter) and near-misses that must not
# be cut or must stay exact when a cut lands next to them.
_CUT_EDGES = (
    "word\nabc",
    "trailing spaces   \nabc",
    "punct!!\nabc",
    "punct?\r\nabc",
    "blank lines\n\n\nabc",
    "indent\n  abc",
    "tab\n\tabc",
    "digits 123\n456abc",
    "中文\nabc",
    "カナ\nAbc",
    "emoji 😀\nabc",
    "combining x́\nabc",
    "url http://a.b/c\nabc",
    "code(x)\n{abc}",
    "dash-\n-abc",
    " \n \nabc",
    "\r\n\r\nAbc",
)


def cut_check_bodies(chunk_chars: int) -> list[dict[str, Any]]:
    """Self-check bodies for SGLANG_TPU_DSV41_PARALLEL_PROMPT_ENCODE: segments several
    pieces long, cut next to every edge case, plus long segments with no safe cut."""
    n = len(_PIECES)
    edges = len(_CUT_EDGES)
    lines = []
    size = 0
    k = 0
    while size < 3 * chunk_chars + 1:
        line = _PIECES[k % n] + _CUT_EDGES[k % edges] + _PIECES[(k * 7) % n]
        lines.append(line)
        size += len(line) + 1
        k += 1
    mixed = "\n".join(lines)
    no_cut = ("x1 " * (chunk_chars // 2)) + ("\n\n " * (chunk_chars // 4))
    return [
        {
            "messages": [
                {"role": "system", "content": mixed},
                {"role": "user", "content": mixed[::-1]},
                {"role": "assistant", "content": no_cut},
                {"role": "user", "content": mixed[chunk_chars // 3 :]},
            ],
            "thinking": True,
        }
    ]


def self_check(recipe, encoding: ParallelPromptEncoding) -> Optional[str]:
    """Compare the split encode with the reference encode on the built-in
    corpus. None if all match."""
    scratch = ParallelPromptEncoding(
        encoding._inner,
        encoding._plain,
        encoding._special_ids,
        EncodeCounters(),
        encoding._chunk_chars,
    )
    cases = 0
    added = tuple(sorted(encoding._special_ids, key=encoding._special_ids.get))
    bodies = self_check_bodies(added) + cut_check_bodies(encoding._chunk_chars)
    checks = [(body, scratch, ("configured",)) for body in bodies]
    # The configured chunk cuts only a few edges; a tiny one cuts at every safe
    # position of the cut-edge bodies.
    tiny = ParallelPromptEncoding(
        encoding._inner, encoding._plain, encoding._special_ids, EncodeCounters(), 1
    )
    checks += [(body, tiny, ("tiny",)) for body in cut_check_bodies(256)]
    for body, scratch, phases in checks:
        conversation = recipe.convert(body)
        reference = encoding._inner.encode(conversation)
        for phase in phases:
            got = scratch.encode_split(conversation)
            cases += 1
            if got != reference:
                at = next(
                    (i for i, (a, b) in enumerate(zip(got, reference)) if a != b),
                    min(len(got), len(reference)),
                )
                return f"self-check mismatch ({phase}, case {cases}, token {at})"
    return None


# fingerprint -> ((plain tokenizer, special ids, counters, chunk chars) or None, why off)
_STATES: dict[str, tuple[Optional[tuple], str]] = {}
_STATES_LOCK = threading.Lock()


def _versions() -> tuple[str, str]:
    import importlib.metadata

    import tokenizers

    try:
        recipe_version = importlib.metadata.version("deepseek-recipe")
    except importlib.metadata.PackageNotFoundError:
        recipe_version = "unknown"
    return tokenizers.__version__, recipe_version


def _version_gate(plain_has_fast: bool) -> Optional[str]:
    tokenizers_version, recipe_version = _versions()
    reasons = []
    if tokenizers_version not in VALIDATED_TOKENIZERS_VERSIONS:
        reasons.append(f"tokenizers {tokenizers_version} not validated")
    if recipe_version not in VALIDATED_RECIPE_VERSIONS:
        reasons.append(f"deepseek-recipe {recipe_version} not validated")
    if not plain_has_fast:
        reasons.append("Tokenizer.encode_batch_fast unavailable")
    return "; ".join(reasons) if reasons else None


def install(recipe) -> Optional[ParallelPromptEncoding]:
    """Wrap ``recipe._encoding`` with the split encoding; returns it, or None
    (and logs why) when it stays off. One self-check per process and
    (tokenizer, versions, env settings)."""
    from sglang_tpu.envs import envs as tpu_envs

    tokenizer_json = recipe.hf_tokenizer.to_str()
    settings = (str(_chunk_chars(tpu_envs)),)
    key = _fingerprint(tokenizer_json, _versions() + settings)
    with _STATES_LOCK:
        state = _STATES.get(key)
        if state is None:
            state = _build_state(recipe, tokenizer_json, key, tpu_envs)
            _STATES[key] = state
    parts, reason = state
    if parts is None:
        return None
    plain, special_ids, counters, chunk_chars = parts
    encoding = ParallelPromptEncoding(
        recipe._encoding, plain, special_ids, counters, chunk_chars
    )
    recipe._encoding = encoding
    return encoding


def _chunk_chars(tpu_envs) -> int:
    """Piece size under SGLANG_TPU_DSV41_PARALLEL_PROMPT_ENCODE, else 0 (no split)."""
    if not tpu_envs.SGLANG_TPU_DSV41_PARALLEL_PROMPT_ENCODE.get():
        return 0
    return max(
        0, int(tpu_envs.SGLANG_TPU_DSV41_PARALLEL_PROMPT_ENCODE_CHUNK_CHARS.get())
    )


def _build_state(recipe, tokenizer_json: str, key: str, tpu_envs):
    def off(why: str):
        logger.info("[dsv41] site=%s used=False why=%s", _SITE, why)
        return None, why

    import tokenizers

    # Versions first: nothing below runs on an unvalidated tokenizers build.
    gate = _version_gate(hasattr(tokenizers.Tokenizer, "encode_batch_fast"))
    if gate is not None:
        return off(gate)
    try:
        check_reference_tokenizer(tokenizer_json)
        plain = build_plain_tokenizer(tokenizer_json)
        special_ids = _special_ids(recipe.hf_tokenizer)
    except Exception as error:  # noqa: BLE001 - any failure keeps the reference
        return off(f"sanitize: {type(error).__name__}: {error}")
    chunk_chars = _chunk_chars(tpu_envs)
    if chunk_chars <= 0:
        return off("PARALLEL_PROMPT_ENCODE_CHUNK_CHARS <= 0")
    if os.environ.get("TOKENIZERS_PARALLELISM", "").lower() in (
        "0",
        "false",
        "no",
        "off",
    ):
        return off(
            "TOKENIZERS_PARALLELISM is off (encode_batch would run on one thread)"
        )
    why = _proven_split_structure(tokenizer_json)
    if why is not None:
        return off(why)
    counters = EncodeCounters()
    probe = ParallelPromptEncoding(
        recipe._encoding, plain, special_ids, counters, chunk_chars
    )
    t0 = time.perf_counter()
    try:
        mismatch = self_check(recipe, probe)
    except Exception as error:  # noqa: BLE001 - any failure keeps the reference
        mismatch = f"self-check error: {type(error).__name__}: {error}"
    if mismatch is not None:
        return off(mismatch)
    logger.info(
        "[dsv41] site=%s used=True why=self-check passed in %.0f ms "
        "chunk_chars=%d tokenizers=%s fingerprint=%s",
        _SITE,
        (time.perf_counter() - t0) * 1e3,
        chunk_chars,
        _versions()[0],
        key,
    )
    return (plain, special_ids, counters, chunk_chars), ""


def after_recipe_init(result, recipe, *args, **kwargs):
    """AFTER DeepSeekRecipe.__init__: the dsv41 reference-backend recipe gets the
    split prompt encoding when the self-check passes."""
    from sglang.srt.parser.deepseek_recipe_renderer import MODEL_NAMES

    if recipe.model == MODEL_NAMES["dsv41"] and recipe._fast_prompt_tokenizer is None:
        try:
            install(recipe)
        except Exception as error:  # noqa: BLE001 - never fail the recipe's setup
            logger.warning(
                "[dsv41] site=%s used=False why=setup_error: %s: %s",
                _SITE,
                type(error).__name__,
                error,
            )
    return result


def hook_specs():
    from sglang.srt.plugins.hook_registry import HookType
    from sglang_tpu.envs import envs as tpu_envs

    # With SGLANG_TPU_DSV41_SEGMENT_TOKEN_CACHE, segment_token_cache.py's proxy
    # serves the split encode together with the cache.
    if (
        not tpu_envs.SGLANG_TPU_DSV41_PARALLEL_PROMPT_ENCODE.get()
        or tpu_envs.SGLANG_TPU_DSV41_SEGMENT_TOKEN_CACHE.get()
    ):
        return []
    return [
        (
            "sglang.srt.parser.deepseek_recipe_renderer.DeepSeekRecipe.__init__",
            after_recipe_init,
            HookType.AFTER,
        )
    ]
