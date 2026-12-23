"""The detokenizer's incremental decoding: the DetokenizeHeader the scheduler
builds and sends on a request's first output, and the per-request state, kept
by rid, that turns each row's output ids into text."""

from __future__ import annotations

import logging
from array import array
from collections import OrderedDict
from typing import TYPE_CHECKING, AbstractSet, Callable, Dict, List, Optional, Tuple

import msgspec

from sglang.srt.environ import envs
from sglang.srt.managers.detokenize_byte_tables import decode_utf8

if TYPE_CHECKING:
    from tokenizers import Tokenizer

    from sglang.srt.managers.detokenize_byte_tables import ByteTables
    from sglang.srt.managers.schedule_batch import Req

logger = logging.getLogger(__name__)


PROMPT_TAIL_LEN = 5

# Try a prefix commit when a stalled tail (empty or ending in U+FFFD)
# exceeds this many IDs before the character still being completed.
MAX_UNCOMMITTED_IDS = 16
# A character's continuation bytes span at most 3 more byte tokens.
MAX_CHAR_CONTINUATION_IDS = 3

# Amortize compaction over several characters, well beyond a UTF-8 split.
_UTF8_MAX_BYTES = 4
_WINDOW_LIMIT = 8 * _UTF8_MAX_BYTES

DETOKENIZER_MAX_STATES = envs.SGLANG_DETOKENIZER_MAX_STATES.get()


def _is_chinese_char(cp: int):
    """Checks whether CP is the codepoint of a CJK character."""
    # This defines a "chinese character" as anything in the CJK Unicode block:
    #   https://en.wikipedia.org/wiki/CJK_Unified_Ideographs_(Unicode_block)
    #
    # Note that the CJK Unicode block is NOT all Japanese and Korean characters,
    # despite its name. The modern Korean Hangul alphabet is a different block,
    # as is Japanese Hiragana and Katakana. Those alphabets are used to write
    # space-separated words, so they are not treated specially and handled
    # like the all of the other languages.
    if (
        (cp >= 0x4E00 and cp <= 0x9FFF)
        or (cp >= 0x3400 and cp <= 0x4DBF)  #
        or (cp >= 0x20000 and cp <= 0x2A6DF)  #
        or (cp >= 0x2A700 and cp <= 0x2B73F)  #
        or (cp >= 0x2B740 and cp <= 0x2B81F)  #
        or (cp >= 0x2B820 and cp <= 0x2CEAF)  #
        or (cp >= 0xF900 and cp <= 0xFAFF)
        or (cp >= 0x2F800 and cp <= 0x2FA1F)  #
    ):  #
        return True

    return False


def find_printable_text(text: str):
    """Returns the longest printable substring of text that contains only entire words."""
    # Borrowed from https://github.com/huggingface/transformers/blob/061580c82c2db1de9139528243e105953793f7a2/src/transformers/generation/streamers.py#L99

    # After the symbol for a new line, we flush the cache.
    if text.endswith("\n"):
        return text
    # If the last token is a CJK character, we print the characters.
    elif len(text) > 0 and _is_chinese_char(ord(text[-1])):
        return text
    # Otherwise if the penultimate token is a CJK character, we print the characters except for the last one.
    elif len(text) > 1 and _is_chinese_char(ord(text[-2])):
        return text[:-1]
    # Otherwise, prints until the last space char (simple heuristic to avoid printing incomplete words,
    # which may change with the subsequent token -- there are probably smarter ways to do this!)
    else:
        return text[: text.rfind(" ") + 1]


class DetokenizeHeader(
    msgspec.Struct, frozen=True, kw_only=True, array_like=True, gc=False
):
    """A request's detokenization inputs. The scheduler sends it on the request's
    first output only; the detokenizer keeps it for the request's lifetime and
    decodes each row, the first included, from that row's output_ids."""

    # The prompt tail decoded ahead of the output as context; the output text
    # starts after it.
    prompt_tail_ids: array
    skip_special_tokens: bool
    spaces_between_special_tokens: bool
    no_stop_trim: bool
    http_worker_ipc: Optional[str]
    # Stop strings or regexes: DetokenizeState.step_bytes then holds the text
    # of a row that ends inside a character.
    has_stop_strs: bool = False


def build_detokenize_header(
    req: Req, *, output_prefix_len: int = 0
) -> DetokenizeHeader:
    prompt_ids = req.origin_input_ids_unpadded
    surr_offset = max(len(prompt_ids) - PROMPT_TAIL_LEN, 0)
    prompt_tail_ids = prompt_ids[surr_offset:]
    if output_prefix_len:
        # tokens skipped before the first emission still provide decoding
        # context, but must not become part of the answer
        prompt_tail_ids = array("q", prompt_tail_ids)
        prompt_tail_ids.extend(req.output_ids[:output_prefix_len])
    sampling_params = req.sampling_params
    return DetokenizeHeader(
        prompt_tail_ids=prompt_tail_ids,
        skip_special_tokens=sampling_params.skip_special_tokens,
        spaces_between_special_tokens=sampling_params.spaces_between_special_tokens,
        no_stop_trim=sampling_params.no_stop_trim,
        http_worker_ipc=req.http_worker_ipc,
        has_stop_strs=bool(
            sampling_params.stop_strs or sampling_params.stop_regex_strs
        ),
    )


def _clamp_decode_ids(ids: List[int], vocab_size: Optional[int]) -> List[int]:
    """Map out-of-range token ids to 0 so the tokenizer can decode them.

    Multimodal placeholder ids (e.g. Inkling's negative -101/-102, or radix-cache
    pad-value hashes) are not real vocab tokens; tiktoken-style backends raise
    OverflowError on negative / out-of-range ids. These only appear in the
    surrogate-context prefix (before read_offset) and carry no text, and the clamp
    is applied identically to surr_ids and read_ids, so the incremental
    (read-minus-surr) output text is unchanged.
    """
    hi = vocab_size if vocab_size else None
    return [t if (0 <= t and (hi is None or t < hi)) else 0 for t in ids]


class DetokenizeState(msgspec.Struct):
    """Store the status of incremental decoding."""

    # ----- | --------- read_ids -------|
    # ----- |   surr_ids  |
    # xxxxx | xxxxxxxxxxx | xxxxxxxxxxx |
    # ----- ^ ----------- ^ ----------- ^
    # ----- 1 ----------- 2 ----------- 3
    # 1: surr_offset
    # 2: read_offset
    # 3: last token
    decode_ids: List[int]
    surr_offset: int
    read_offset: int
    header: DetokenizeHeader
    # Output ids received so far; a non-beam row's completion_tokens is this
    # plus the row's output ids.
    num_received_ids: int = 0
    # The last row's text ended incomplete, so offsets did not advance.
    stalled: bool = False
    # Extra IDs held back after a proposed cut split a character.
    cut_backoff: int = 0
    # Offset that's sent to tokenizer for incremental update.
    sent_offset: int = 0
    decoded_text: str = ""
    decoded_text_len: int = 0
    decoded_text_chunks: List[str] = []
    # step_bytes only: the bytes of a character the last row cut; how many of
    # the next characters decoded the context's cut bytes stand for.
    utf8_tail: bytes = b""
    context_chars: int = 0
    # Stable text still waiting for a printable boundary or a stop decision.
    unsent_texts: List[str] = []
    # Window only: the last context character may still be incomplete.
    revisit_last: bool = False
    # First ID not yet checked for compaction, including the previous raw tail.
    filtered_until: int = 0

    @classmethod
    def from_header(
        cls, *, header: DetokenizeHeader, vocab_size: Optional[int]
    ) -> DetokenizeState:
        return cls(
            decode_ids=_clamp_decode_ids(header.prompt_tail_ids, vocab_size),
            surr_offset=0,
            read_offset=len(header.prompt_tail_ids),
            header=header,
        )

    def append_row(
        self,
        *,
        rid: str,
        output_ids: List[int],
        completion_tokens: int,
        is_beam: bool,
        vocab_size: Optional[int],
    ) -> None:
        if not is_beam:
            self._check_continuity(
                rid=rid,
                num_received=self.num_received_ids,
                num_new=len(output_ids),
                completion_tokens=completion_tokens,
            )
            # Resync to the scheduler's count; the two differ only after an alarm.
            self.num_received_ids = completion_tokens
        else:
            # A beam row's completion_tokens counts its returned sequences.
            self.num_received_ids += len(output_ids)
        self.decode_ids.extend(_clamp_decode_ids(output_ids, vocab_size))

    @staticmethod
    def _check_continuity(
        *, rid: str, num_received: int, num_new: int, completion_tokens: int
    ) -> None:
        if num_received + num_new != completion_tokens:
            # Outside CI an alarm only: the row is still decoded and routed.
            msg = (
                f"Output ids of {rid=} do not continue the "
                f"{num_received} received: {num_new} new for "
                f"{completion_tokens} in all."
            )
            if envs.SGLANG_IS_IN_CI.get():
                raise RuntimeError(msg)
            logger.warning(msg)

    def compact_skipped_ids(self, skipped_ids: AbstractSet[int]) -> None:
        """Drop invisible IDs from the active window, keeping the raw stop ID."""
        if not self.header.skip_special_tokens or not skipped_ids:
            return
        ids = self.decode_ids
        start = max(self.surr_offset, self.filtered_until)
        # Leave the last ID for integer stop trimming, even on an empty final
        # row. Revisit it only once a later row supplies a new last ID.
        last = len(ids) - 1
        if start >= last:
            return
        write = start
        removed_before_read = 0
        for i in range(start, last):
            if ids[i] in skipped_ids:
                removed_before_read += i < self.read_offset
            else:
                if write != i:
                    ids[write] = ids[i]
                write += 1
        del ids[write:last]
        self.filtered_until = write
        self.read_offset -= removed_before_read

    def decode_inputs(
        self, *, finished_reason: Optional[Dict], trim_matched_stop: Callable
    ) -> Tuple[List[int], List[int]]:
        """The (read_ids, surr_ids) this row decodes."""
        read_ids = trim_matched_stop(
            self.decode_ids[self.surr_offset :],
            finished_reason,
            self.header.no_stop_trim,
        )
        surr_ids = self.decode_ids[self.surr_offset : self.read_offset]
        return read_ids, surr_ids

    def stalled_commit_cut(self, skipped_ids: AbstractSet[int]) -> Optional[int]:
        """Where to commit a long stalled tail, or None.

        The cut sits before the last MAX_CHAR_CONTINUATION_IDS ids that decode to
        bytes (skipped special tokens do not count), so a character still being
        completed is left out of the commit."""
        if not self.stalled:
            return None
        cut, kept = len(self.decode_ids), 0
        for i in range(len(self.decode_ids) - 1, self.read_offset - 1, -1):
            if self.decode_ids[i] not in skipped_ids:
                cut, kept = i, kept + 1
                if kept == MAX_CHAR_CONTINUATION_IDS:
                    break
        # Fixed-width updates can land on the same incomplete character
        # boundary forever. Try a nearby earlier cut on the next update.
        cut -= self.cut_backoff
        if cut - self.read_offset <= MAX_UNCOMMITTED_IDS:
            return None
        return cut

    def step(
        self,
        *,
        read_text: str,
        surr_text: str,
        finished_reason: Optional[Dict],
        trim_matched_stop: Callable,
        byte_level: Optional[Tokenizer] = None,
        stalled_commit: Optional[Tuple[int, str]] = None,
    ) -> str:
        """Advance by one row's decoded texts; return the text to send."""
        start = len(surr_text) - int(self.revisit_last)
        new_text = read_text[start:]
        if finished_reason is None:
            complete = bool(new_text) and not new_text.endswith("�")
            self.stalled = not complete
            # A later cut can have a shorter printable prefix. Never resend it.
            pending = max(0, self.sent_offset - self.decoded_text_len)
            if self.stalled and stalled_commit is not None:
                cut, cut_text = stalled_commit
                # For UTF-8 byte decoders only the final U+FFFD may still
                # change. Empty IDs can leave it at the cut despite the three
                # reserved IDs, so require a strict prefix of the stalled read.
                if len(cut_text) < len(read_text) and read_text.startswith(cut_text):
                    # Keep the successful alignment until this stall ends.
                    committed = cut_text[start:]
                    self.surr_offset = self.read_offset
                    self.read_offset = cut
                    if self.header.has_stop_strs:
                        # The committed text may still begin a matched stop.
                        self._hold_text(committed)
                        return ""
                    self.append_decoded_text(committed)
                    self.sent_offset = max(self.sent_offset, self.decoded_text_len)
                    return committed[pending:]
                self.cut_backoff = (self.cut_backoff + 1) % _UTF8_MAX_BYTES
            # A split character can hide a stop prefix from the scheduler.
            # As in step_bytes, hold the entire incomplete row until it resolves.
            if complete:
                printable = new_text
            elif self.header.has_stop_strs:
                printable = ""
            else:
                printable = find_printable_text(new_text)
            output = printable[pending:]
            if printable and self.unsent_texts:
                output = "".join(self.unsent_texts) + output
                self.unsent_texts.clear()
            self.sent_offset += len(output)
            if complete:
                self.cut_backoff = 0
                self.append_decoded_text(new_text)
                self.surr_offset = self.read_offset
                self.read_offset = len(self.decode_ids)
                self.revisit_last = False
            elif (
                byte_level is not None
                and len(self.decode_ids) - self.read_offset > _WINDOW_LIMIT
            ):
                self._roll_byte_window(byte_level, start)
            return output

        # Finished: materialize once, trim the matched stop, emit the tail.
        output_str = trim_matched_stop(
            self.get_decoded_text() + new_text,
            finished_reason,
            self.header.no_stop_trim,
        )
        incremental_output = output_str[self.sent_offset :]
        self.sent_offset = len(output_str)
        return incremental_output

    def _roll_byte_window(self, backend: Tokenizer, start: int) -> None:
        """Retire stable text without sending it ahead of a printable boundary."""
        # Leave the last raw ID available to trim, even on an empty final row.
        cut = len(self.decode_ids) - 1
        context = cut - _UTF8_MAX_BYTES
        skip = self.header.skip_special_tokens
        # Four nonempty ByteLevel tokens cover at least the final UTF-8
        # character, even if the first token starts inside another character.
        if not all(backend.decode([i], skip) for i in self.decode_ids[context:cut]):
            return
        prefix = backend.decode(self.decode_ids[self.surr_offset : cut], skip)
        # Only the final replacement character can change on extension.
        self.revisit_last = prefix.endswith("�")
        stable = prefix[start : len(prefix) - int(self.revisit_last)]
        self._hold_text(stable)
        self.surr_offset = context
        self.read_offset = cut

    def _hold_text(self, stable: str) -> None:
        held = stable[max(0, self.sent_offset - self.decoded_text_len) :]
        if held:
            self.unsent_texts.append(held)
        self.append_decoded_text(stable)

    def step_bytes(
        self,
        *,
        byte_tables: ByteTables,
        finished_reason: Optional[Dict],
        trim_matched_stop: Callable,
    ) -> str:
        """Advance by one row, decoding only its own ids' bytes; return the text
        to send. The texts join to a one-shot decode of the output ids."""
        skip = self.header.skip_special_tokens
        if self.read_offset:
            self._carry_context_tail(byte_tables)
        ids = self.decode_ids[self.read_offset :]
        finished = finished_reason is not None
        if finished and ids:
            ids = trim_matched_stop(ids, finished_reason, self.header.no_stop_trim)
        text, self.utf8_tail = decode_utf8(
            self.utf8_tail, byte_tables.join(ids, skip), final=finished
        )
        if self.context_chars and text:
            # The context's cut bytes, as in the window path's surr_text.
            dropped = min(self.context_chars, len(text))
            text = text[dropped:]
            self.context_chars -= dropped
        # Only a cut character's bytes carry over, so the ids are done with.
        self.decode_ids.clear()
        self.surr_offset = self.read_offset = 0
        self.append_decoded_text(text)
        if not finished:
            if text:
                self.unsent_texts.append(text)
            if self.header.has_stop_strs and (
                self.utf8_tail
                or (self.unsent_texts and self.unsent_texts[-1].endswith("\ufffd"))
            ):
                # The scheduler's stop-string prefix check saw U+FFFD here (and it
                # skips regexes), so this text may begin a stop; only a finished
                # row trims, as the window path's printable-prefix hold did.
                return ""
            text = "".join(self.unsent_texts)
            self.unsent_texts.clear()
            self.sent_offset = self.decoded_text_len
            return text

        self.unsent_texts.clear()
        output_str = trim_matched_stop(
            self.get_decoded_text(), finished_reason, self.header.no_stop_trim
        )
        incremental_output = output_str[self.sent_offset :]
        self.sent_offset = len(output_str)
        return incremental_output

    def _carry_context_tail(self, byte_tables: ByteTables) -> None:
        """Start from the bytes of a character the context (prompt tail, output
        prefix) cut; the characters they decode to belong to the context."""
        context = self.decode_ids[: self.read_offset]
        _, tail = decode_utf8(
            b"", byte_tables.join(context, self.header.skip_special_tokens), final=False
        )
        self.utf8_tail = tail
        # Not always one: CPython holds a surrogate prefix (ED A0) that is two.
        self.context_chars = len(tail.decode("utf-8", "replace"))

    def append_decoded_text(self, text: str):
        if text:
            self.decoded_text_chunks.append(text)
            self.decoded_text_len += len(text)

    def get_decoded_text(self) -> str:
        if self.decoded_text_chunks:
            self.decoded_text += "".join(self.decoded_text_chunks)
            self.decoded_text_chunks.clear()
        return self.decoded_text


class LimitedCapacityDict(OrderedDict):
    def __init__(self, capacity: int, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.capacity = capacity

    def __setitem__(self, key, value):
        if len(self) >= self.capacity:
            # Remove the oldest element (first item in the dict)
            self.popitem(last=False)
        # Set the new item
        super().__setitem__(key, value)


class DetokenizeStateTable:
    """The detokenizer's DetokenizeState by rid: started by a request's
    DetokenizeHeader, released by its finished row or a DetokenizeReleaseReq;
    past capacity, the oldest is evicted."""

    def __init__(self, capacity: int):
        self._states = LimitedCapacityDict(capacity=capacity)

    def start(
        self, *, rid: str, header: DetokenizeHeader, vocab_size: Optional[int]
    ) -> DetokenizeState:
        # A request's first output; it replaces any stale state of a reused rid.
        self._states.pop(rid, None)
        s = DetokenizeState.from_header(header=header, vocab_size=vocab_size)
        self._states[rid] = s
        return s

    def get(self, rid: str) -> Optional[DetokenizeState]:
        return self._states.get(rid)

    def release(self, rid: str) -> None:
        self._states.pop(rid, None)
