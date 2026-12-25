import random
import unittest
from array import array
from unittest import mock

from parameterized import parameterized
from tokenizers import (
    AddedToken,
    Tokenizer,
    decoders,
    models,
    normalizers,
    pre_tokenizers,
    trainers,
)
from transformers import PreTrainedTokenizerFast

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.environ import envs
from sglang.srt.managers import multi_tokenizer_mixin
from sglang.srt.managers.detokenize_byte_tables import (
    _bytes_to_unicode,
    build_byte_tables,
)
from sglang.srt.managers.detokenizer_manager import DetokenizerManager
from sglang.srt.managers.incremental_detokenize import (
    MAX_UNCOMMITTED_IDS,
    DetokenizeHeader,
    DetokenizeState,
    DetokenizeStateTable,
)
from sglang.srt.managers.io_struct import (
    BatchTokenIDOutput,
    BeamSearchOutput,
    DetokenizeReleaseReq,
    flatten_output_ids,
)
from sglang.srt.runtime_context import get_context

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

SPECIAL = 100
BYTE_SPECIAL = 300


class _Tokenizer:
    """Renders each id; ids from SPECIAL up are special tokens."""

    is_fast = True

    def decode(self, ids, skip_special_tokens, spaces_between_special_tokens):
        return "".join(
            f"<{t}>" if t >= SPECIAL else f"{t}."
            for t in ids
            if not (skip_special_tokens and t >= SPECIAL)
        )

    def batch_decode(self, ids_list, **kwargs):
        return [self.decode(ids, **kwargs) for ids in ids_list]


class _ByteTokenizer:
    sglang_utf8_byte_decoder = True
    sglang_skipped_special_ids = {BYTE_SPECIAL}
    is_fast = True
    all_special_ids = [BYTE_SPECIAL]

    def __init__(self):
        self.longest = 0

    def decode(self, ids, skip_special_tokens, spaces_between_special_tokens):
        self.longest = max(self.longest, len(ids))
        kept = [t for t in ids if not (skip_special_tokens and t == BYTE_SPECIAL)]
        return bytes(kept).decode("utf-8", errors="replace")

    def batch_decode(self, ids_list, **kwargs):
        return [self.decode(ids, **kwargs) for ids in ids_list]


UNLISTED_SPECIAL = 301


class _UnlistedSpecialTokenizer(_ByteTokenizer):
    """Also drops UNLISTED_SPECIAL, an added special token that all_special_ids
    leaves out, as a fast tokenizer does."""

    sglang_utf8_byte_decoder = True
    sglang_skipped_special_ids = {BYTE_SPECIAL, UNLISTED_SPECIAL}

    def decode(self, ids, skip_special_tokens, spaces_between_special_tokens):
        if skip_special_tokens:
            ids = [t for t in ids if t != UNLISTED_SPECIAL]
        return super().decode(ids, skip_special_tokens, spaces_between_special_tokens)


class _PieceTokenizer(_ByteTokenizer):
    """Byte-level BPE in miniature: an id from 1000 up stands for a run of bytes
    that can end inside one character and start inside the next."""

    sglang_utf8_byte_decoder = True
    sglang_skipped_special_ids = {BYTE_SPECIAL}

    def __init__(self):
        super().__init__()
        self.pieces = []

    def encode(self, data: bytes, width: int):
        ids = []
        for i in range(0, len(data), width):
            ids.append(1000 + len(self.pieces))
            self.pieces.append(data[i : i + width])
        return ids

    def decode(self, ids, skip_special_tokens, spaces_between_special_tokens):
        self.longest = max(self.longest, len(ids))
        data = b"".join(
            self.pieces[t - 1000] if t >= 1000 else bytes([t])
            for t in ids
            if not (skip_special_tokens and t == BYTE_SPECIAL)
        )
        return data.decode("utf-8", errors="replace")


class _MetaspaceTokenizer(_ByteTokenizer):
    """SentencePiece-style: "▁" marks a space, and the decoder strips the leading
    space of whatever it decodes (a Strip(left=1) decoder)."""

    sglang_skipped_special_ids = {BYTE_SPECIAL}
    vocab = {1: "a", 2: "▁Hello", 3: "▁world"}

    def decode(self, ids, skip_special_tokens, spaces_between_special_tokens):
        self.longest = max(self.longest, len(ids))
        text = "".join(
            "<s>" if t == BYTE_SPECIAL else self.vocab[t]
            for t in ids
            if not (skip_special_tokens and t == BYTE_SPECIAL)
        ).replace("▁", " ")
        return text[1:] if text.startswith(" ") else text


def _header(
    prompt_tail_ids,
    *,
    skip_special_tokens=True,
    ipc="worker-a",
    has_stop_strs=False,
    no_stop_trim=False,
):
    return DetokenizeHeader(
        prompt_tail_ids=array("q", prompt_tail_ids),
        skip_special_tokens=skip_special_tokens,
        spaces_between_special_tokens=True,
        no_stop_trim=no_stop_trim,
        http_worker_ipc=ipc,
        has_stop_strs=has_stop_strs,
    )


def _output(sent, rows, *, ipc="worker-a"):
    """rows: (rid, output_ids, header or None, finished). sent: by rid, the
    output ids the scheduler sent so far, which sets each row's completion_tokens."""
    n = len(rows)
    completion_tokens = []
    for rid, ids, header, _ in rows:
        sent[rid] = (0 if header is not None else sent.get(rid, 0)) + len(ids)
        completion_tokens.append(sent[rid])
    headers = [header for _, _, header, _ in rows]
    output_ids_flat, output_ids_offsets = flatten_output_ids(
        ids for _, ids, _, _ in rows
    )
    return BatchTokenIDOutput(
        rids=[rid for rid, _, _, _ in rows],
        finished_reasons=[
            {"type": "length"} if finished else None for *_, finished in rows
        ],
        output_ids_flat=output_ids_flat,
        output_ids_offsets=output_ids_offsets,
        detokenize_headers=headers if any(headers) else None,
        http_worker_ipcs=(
            [ipc if finished else None for *_, finished in rows]
            if any(finished for *_, finished in rows)
            else None
        ),
        reasoning_tokens=[0] * n,
        completion_tokens=completion_tokens,
        input_token_logprobs_val=None,
        input_token_logprobs_idx=None,
        output_token_logprobs_val=None,
        output_token_logprobs_idx=None,
        input_top_logprobs_val=None,
        input_top_logprobs_idx=None,
        output_top_logprobs_val=None,
        output_top_logprobs_idx=None,
        input_token_ids_logprobs_val=None,
        input_token_ids_logprobs_idx=None,
        output_token_ids_logprobs_val=None,
        output_token_ids_logprobs_idx=None,
        output_token_entropy_val=None,
        output_token_sampling_mask=None,
        output_hidden_states=None,
        routed_experts=None,
        indexer_topk=None,
        placeholder_tokens_idx=None,
        placeholder_tokens_val=None,
    )


def _detokenizer(capacity=16):
    detok = DetokenizerManager.__new__(DetokenizerManager)
    detok.tokenizer = _Tokenizer()
    detok.vocab_size = None
    detok.detokenize_state_table = DetokenizeStateTable(capacity=capacity)
    detok.disable_tokenizer_batch_decode = False
    detok.is_tool_call_parser_gpt_oss = False
    detok.tool_close_token_ids = frozenset()
    return detok


class _Drained(Exception):
    pass


def _deliver(detok, outputs):
    """Run the multi-tokenizer event loop over outputs; return each row that
    reaches a tokenizer worker as (worker, rid, text, finished)."""
    queue = list(outputs)
    received = []

    def recv(_socket):
        if not queue:
            raise _Drained
        return queue.pop(0)

    def send(worker, out):
        received.extend(
            (worker, rid, text, reason is not None)
            for rid, text, reason in zip(
                out.rids, out.output_strs, out.finished_reasons
            )
        )

    detok.recv_from_scheduler = None
    detok.soft_watchdog = mock.MagicMock()
    detok.init_request_dispatcher()
    with (
        mock.patch.object(multi_tokenizer_mixin, "sock_recv", side_effect=recv),
        mock.patch.object(
            multi_tokenizer_mixin,
            "get_zmq_socket",
            side_effect=lambda _context, _type, ipc, _bind: ipc,
        ),
        mock.patch.object(multi_tokenizer_mixin, "sock_send", side_effect=send),
    ):
        try:
            detok.multi_http_worker_event_loop()
        except _Drained:
            pass
    return received


class TestDetokenizeState(CustomTestCase):
    def setUp(self) -> None:
        self.enterContext(get_context().override_server_args(kv_canary="none"))

    def test_later_rows_decode_with_the_first_rows_header(self):
        detok = _detokenizer()
        sent = {}
        header = _header([1, 2], skip_special_tokens=False)

        steps = [
            ([3], header, False),
            ([SPECIAL, 4], None, False),
            ([5], None, True),
        ]
        texts = []
        for ids, row_header, finished in steps:
            out = detok.handle_batch_token_id_out(
                _output(sent, [("r", ids, row_header, finished)])
            )
            self.assertEqual(out.http_worker_ipcs, ["worker-a"])
            texts += out.output_strs

        self.assertEqual(texts, ["3.", f"<{SPECIAL}>4.", "5."])
        self.assertIsNone(detok.detokenize_state_table.get("r"))

    def test_new_header_replaces_the_state_of_a_reused_rid(self):
        detok = _detokenizer()
        sent = {}
        detok.handle_batch_token_id_out(
            _output(sent, [("r", [3], _header([1]), False)])
        )

        out = detok.handle_batch_token_id_out(
            _output(sent, [("r", [7], _header([6], ipc="worker-b"), False)])
        )

        self.assertEqual(out.output_strs, ["7."])
        self.assertEqual(out.http_worker_ipcs, ["worker-b"])
        self.assertEqual(list(detok.detokenize_state_table.get("r").decode_ids), [6, 7])

    def test_a_row_without_state_drops_only_its_text(self):
        """A row still in flight when its request was released (overlap scheduling)
        loses only its own text."""
        detok = _detokenizer()
        sent = {}
        detok.handle_batch_token_id_out(
            _output(
                sent,
                [
                    ("gone", [3], _header([1]), False),
                    ("kept", [4], _header([2]), False),
                ],
            )
        )

        detok.init_request_dispatcher()
        detok._request_dispatcher(DetokenizeReleaseReq(rid="gone"))
        self.assertIsNone(detok.detokenize_state_table.get("gone"))
        with self.assertLogs(
            "sglang.srt.managers.detokenizer_manager", level="WARNING"
        ) as logs:
            out = detok.handle_batch_token_id_out(
                _output(sent, [("gone", [], None, False), ("kept", [6], None, False)])
            )

        self.assertIn("rid='gone'", logs.output[0])
        self.assertEqual(out.output_strs, ["", "6."])
        self.assertEqual(out.http_worker_ipcs, [None, "worker-a"])

    def test_a_finished_row_without_state_reaches_its_tokenizer_worker(self):
        detok = _detokenizer(capacity=1)
        sent = {}
        outputs = [
            _output(sent, [("a", [3], _header([1]), False)]),
            _output(sent, [("b", [4], _header([2], ipc="worker-b"), False)]),
            _output(sent, [("a", [5], None, True)]),
        ]

        with self.assertLogs(
            "sglang.srt.managers.detokenizer_manager", level="WARNING"
        ):
            delivered = _deliver(detok, outputs)

        self.assertEqual(
            delivered,
            [
                ("worker-a", "a", "3.", False),
                ("worker-b", "b", "4.", False),
                ("worker-a", "a", "", True),
            ],
        )

    def test_a_finished_row_routes_by_its_ipc_not_the_stored_headers(self):
        """One rid is in flight on two tokenizer workers at once."""
        detok = _detokenizer()
        sent = {}
        outputs = [
            _output(sent, [("r", [3], _header([1]), False)]),
            _output(sent, [("r", [4], _header([2], ipc="worker-b"), False)]),
            _output(sent, [("r", [5], None, True)], ipc="worker-a"),
        ]

        delivered = _deliver(detok, outputs)

        self.assertEqual(
            [(worker, finished) for worker, _, _, finished in delivered],
            [("worker-a", False), ("worker-b", False), ("worker-a", True)],
        )

    def test_an_idle_batch_reaches_no_worker(self):
        """A DP rank with no work still sends a batch; its fan-out must not crash."""
        detok = _detokenizer()
        sent = {}
        outputs = [
            _output(sent, []),
            _output(sent, [("r", [3], _header([1]), True)]),
        ]

        delivered = _deliver(detok, outputs)

        self.assertEqual(delivered, [("worker-a", "r", "3.", True)])

    def test_header_prompt_tail_is_clamped_to_the_vocab(self):
        """Multimodal placeholder ids in the prompt tail decode as 0."""
        table = DetokenizeStateTable(capacity=1)

        s = table.start(rid="r", header=_header([-101, 3, 12]), vocab_size=10)

        self.assertEqual(s.decode_ids, [0, 3, 0])

    def test_a_row_that_does_not_continue_the_received_ids_raises_an_alarm(self):
        """A break warns (raises in CI) and still decodes; beam rows are exempt."""
        detok = _detokenizer()
        sent = {}
        detok.handle_batch_token_id_out(
            _output(sent, [("r", [3], _header([1]), False)])
        )
        with envs.SGLANG_IS_IN_CI.override(True):
            detok.handle_batch_token_id_out(
                _output(sent, [("r", [4], _header([2]), False)])
            )

        skipped = _output({"r": 5}, [("r", [5], None, False)])
        with envs.SGLANG_IS_IN_CI.override(True), self.assertRaises(RuntimeError):
            detok.handle_batch_token_id_out(skipped)
        with envs.SGLANG_IS_IN_CI.override(False):
            with self.assertLogs(
                "sglang.srt.managers.incremental_detokenize", level="WARNING"
            ):
                out = detok.handle_batch_token_id_out(skipped)
            self.assertEqual(out.output_strs, ["5."])
            self.assertEqual(out.http_worker_ipcs, ["worker-a"])

            beam = _output(sent, [("r", [8], None, True)])
            beam.completion_tokens = [9]
            beam.beam_search_output = [BeamSearchOutput(sequences=[])]
            with self.assertNoLogs("sglang.srt.managers", level="WARNING"):
                out = detok.handle_batch_token_id_out(
                    _output({"r": 6}, [("r", [7], None, False)])
                )
                self.assertEqual(out.output_strs, ["7."])
                out = detok.handle_batch_token_id_out(beam)
            self.assertEqual(out.output_strs, ["8."])

    def test_a_split_character_is_held_until_it_completes(self):
        detok = _detokenizer()
        detok.tokenizer = _ByteTokenizer()
        sent = {}
        rows = [
            [0x61] * 2 * MAX_UNCOMMITTED_IDS + [0xE4],
            [BYTE_SPECIAL] * 4,
            [0xB8],
            [0xAD],
            [0x21],
        ]

        texts = [
            detok.handle_batch_token_id_out(
                _output(sent, [("r", ids, _header([0x20]) if i == 0 else None, False)])
            ).output_strs[0]
            for i, ids in enumerate(rows)
        ]

        self.assertEqual("".join(texts), "a" * 2 * MAX_UNCOMMITTED_IDS + "\u4e2d!")

    def test_streamed_text_matches_the_full_decode_for_any_row_split(self):
        data = ("ab \u4e2d\u6587 \U0001f6a8\U0001f6a8 cd\n" * 8).encode() + bytes(
            [0xE4, 0xE4]
        ) * 20
        data += "\u4e2d!".encode()
        rng = random.Random(0)
        for _ in range(50):
            ids = []
            for b in data:
                if rng.random() < 0.08:
                    ids += [BYTE_SPECIAL] * rng.randint(1, 5)
                ids.append(b)
            detok = _detokenizer()
            detok.tokenizer = _ByteTokenizer()
            sent, texts, i = {}, [], 0
            while i < len(ids):
                n = rng.randint(1, 40)
                out = detok.handle_batch_token_id_out(
                    _output(
                        sent,
                        [
                            (
                                "r",
                                ids[i : i + n],
                                _header([0x20]) if i == 0 else None,
                                i + n >= len(ids),
                            )
                        ],
                    )
                )
                texts += out.output_strs
                i += n

            self.assertEqual("".join(texts), data.decode("utf-8", errors="replace"))

    def test_incomplete_character_with_long_skipped_tail_and_stop(self):
        for batch_decode in (True, False):
            with self.subTest(batch_decode=batch_decode):
                detok = _detokenizer()
                detok.disable_tokenizer_batch_decode = not batch_decode
                detok.tokenizer = _ByteTokenizer()
                sent, texts = {}, []
                rows = [[0xE4]] + [[BYTE_SPECIAL] * 2] * 1000
                rows += [[0xB8], [0xAD], [0x21, BYTE_SPECIAL]]
                for i, ids in enumerate(rows):
                    final = i == len(rows) - 1
                    obj = _output(
                        sent,
                        [("r", ids, _header([0x20]) if i == 0 else None, final)],
                    )
                    if final:
                        obj.finished_reasons[0] = {
                            "type": "stop",
                            "matched": BYTE_SPECIAL,
                        }
                    texts += detok.handle_batch_token_id_out(obj).output_strs
                self.assertEqual("".join(texts), "中!")
                self.assertLess(detok.tokenizer.longest, 3 * MAX_UNCOMMITTED_IDS)
                self.assertEqual(sent["r"], sum(map(len, rows)))

    def test_a_tail_that_never_completes_keeps_the_decode_window_bounded(self):
        for tail_id, skip, expected in [
            (0xE4, False, "\ufffd"),
            (BYTE_SPECIAL, True, ""),
        ]:
            with self.subTest(tail_id=tail_id):
                detok = _detokenizer()
                detok.tokenizer = _ByteTokenizer()
                sent = {}
                texts = []
                for i in range(200):
                    header = (
                        _header([0x20], skip_special_tokens=skip) if i == 0 else None
                    )
                    out = detok.handle_batch_token_id_out(
                        _output(sent, [("r", [tail_id, tail_id], header, False)])
                    )
                    texts += out.output_strs
                out = detok.handle_batch_token_id_out(
                    _output(sent, [("r", [0x21], None, True)])
                )
                texts += out.output_strs

                self.assertLess(detok.tokenizer.longest, 3 * MAX_UNCOMMITTED_IDS)
                self.assertEqual("".join(texts), expected * 400 + "!")

    @staticmethod
    def _stream(tokenizer, rows, *, prompt_tail=(0x20,), final_reason=None):
        """Stream rows of output ids for one request, the last row finished;
        return the text sent."""
        detok = _detokenizer()
        detok.tokenizer = tokenizer
        return "".join(
            _stream(
                detok,
                rows,
                prompt_tail_ids=prompt_tail,
                finished_reason=final_reason,
                has_stop_strs=final_reason is not None,
            )
        )

    def test_text_whose_ids_straddle_characters_streams_its_full_decode(self):
        """A byte-level id can end inside one character and start inside the
        next, so a valid stalled tail can go many ids without an id boundary at
        a character boundary. Its text must still stream exactly."""
        texts = {
            "hebrew": "שלום עולם, מה שלומך היום? " * 6,
            "burmese": "မင်္ဂလာပါ ကျေးဇူးတင်ပါတယ် " * 6,
        }
        for name, text in texts.items():
            for width in (2, 3, 5):
                for row in (1, 5, 50, 65):
                    with self.subTest(text=name, width=width, row=row):
                        tokenizer = _PieceTokenizer()
                        ids = tokenizer.encode(text.encode(), width)
                        rows = [ids[i : i + row] for i in range(0, len(ids), row)]
                        self.assertEqual(
                            self._stream(tokenizer, rows, prompt_tail=()), text
                        )

    def test_a_lead_byte_held_behind_many_skipped_specials_completes(self):
        rows = [
            [0x61] * 2 * MAX_UNCOMMITTED_IDS + [0xE4],
            [BYTE_SPECIAL] * 8,
            [0xB8],
            [0xAD],
            [0x21],
        ]

        self.assertEqual(
            self._stream(_ByteTokenizer(), rows),
            "a" * 2 * MAX_UNCOMMITTED_IDS + "中!",
        )

    def test_a_long_skipped_run_keeps_the_leading_space_of_the_next_word(self):
        """Compaction keeps the text before a run of skipped specials as the
        decode context, so a decoder that strips a leading space at the start
        of a decode still sees the space after the run."""
        rows = [[1]] + [[BYTE_SPECIAL] * 5] * 13 + [[2], [3]]

        tokenizer = _MetaspaceTokenizer()
        self.assertEqual(
            self._stream(tokenizer, rows, prompt_tail=(1,)), "a Hello world"
        )
        self.assertLessEqual(tokenizer.longest, 4)

    def test_a_held_row_whose_printable_prefix_shrinks_sends_no_text_twice(self):
        """ "中�" prints "中"; "中é�" prints nothing (neither CJK rule applies and
        there is no space); the next clean row must not send "中" again."""
        rows = [[0xE4, 0xB8, 0xAD, 0xC3], [0xA9, 0xC3], [0xA9], [0x21]]

        self.assertEqual(self._stream(_ByteTokenizer(), rows), "中éé!")

    def test_an_added_special_missing_from_all_special_ids_is_skipped(self):
        """A fast tokenizer drops every added special token; one that
        all_special_ids leaves out must not count toward the ids a stalled
        commit keeps back."""
        rows = [[0x61] * 40 + [0xE4], [UNLISTED_SPECIAL] * 4, [0xB8], [0xAD], [0x21]]

        self.assertEqual(
            self._stream(_UnlistedSpecialTokenizer(), rows), "a" * 40 + "中!"
        )

    def test_a_stalled_commit_sends_no_stop_string_prefix(self):
        """The stop string "X🎉" is matched only on the last row; a stalled
        commit on the row before must not have sent its "X"."""
        emoji = "🎉".encode()
        stop = {"type": "stop", "matched": "X🎉"}
        for partial in (1, 2):
            with self.subTest(partial=partial):
                rows = [
                    [0x61] * 20 + [ord("X")] + list(emoji[:partial]),
                    [BYTE_SPECIAL],
                    list(emoji[partial:]),
                ]
                self.assertEqual(
                    self._stream(_ByteTokenizer(), rows, final_reason=stop),
                    "a" * 20,
                )


class _RewritingTokenizer(PreTrainedTokenizerFast):
    """A remote-code style tokenizer whose decode rewrites its text."""

    rewrite = staticmethod(lambda text, skip_special_tokens: text)

    def decode(self, token_ids, skip_special_tokens=False, **kwargs):
        text = super().decode(
            token_ids, skip_special_tokens=skip_special_tokens, **kwargs
        )
        if isinstance(text, list):  # batch_decode passes the whole batch
            return [self.rewrite(t, skip_special_tokens) for t in text]
        return self.rewrite(text, skip_special_tokens)


class _RewritingCleanupTokenizer(PreTrainedTokenizerFast):
    def clean_up_tokenization(self, text):
        return text.replace("�" * 70 + "!", "ok")


class _BatchRewritingTokenizer(PreTrainedTokenizerFast):
    """A tokenizer whose batched decode alone renders an added token apart."""

    def batch_decode(self, sequences, **kwargs):
        texts = super().batch_decode(sequences, **kwargs)
        return [text.replace("<tool>", "[tool]") for text in texts]


def _byte_level_tokenizer(
    *, decoder=None, clean_up_spaces=False, cls=PreTrainedTokenizerFast, rewrite=None
):
    """A small byte-level BPE tokenizer, with a special and an added token."""
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoder or decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=320,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        special_tokens=["<|eot|>"],
        show_progress=False,
    )
    corpus = ["hello world, it's 中文测试 🎉🎉 שלום עולם ကမ္ဘာပေါ် ab STOP"] * 4
    tok.train_from_iterator(corpus, trainer)
    tok.add_tokens(["<tool>"])
    tokenizer = cls(
        tokenizer_object=tok,
        eos_token="<|eot|>",
        clean_up_tokenization_spaces=clean_up_spaces,
        # transformers skips the cleanup for BPE unless forced.
        clean_up_tokenization_spaces_for_bpe_even_though_it_will_corrupt_output=clean_up_spaces,
    )
    if rewrite is not None:
        tokenizer.rewrite = rewrite
    return tokenizer


def _byte_id(tokenizer, byte: int) -> int:
    return tokenizer.convert_tokens_to_ids(_bytes_to_unicode()[byte])


def _stream(
    detok,
    rows,
    *,
    skip_special_tokens=True,
    finished_reason=None,
    prompt_tail_ids=(),
    has_stop_strs=False,
    no_stop_trim=False,
):
    """Send rows as one request's outputs; the last row finishes it."""
    sent, texts = {}, []
    for i, ids in enumerate(rows):
        header = (
            _header(
                list(prompt_tail_ids),
                skip_special_tokens=skip_special_tokens,
                has_stop_strs=has_stop_strs,
                no_stop_trim=no_stop_trim,
            )
            if i == 0
            else None
        )
        last = i == len(rows) - 1
        obj = _output(sent, [("r", ids, header, last)])
        if last and finished_reason is not None:
            obj.finished_reasons = [dict(finished_reason)]
        texts += detok.handle_batch_token_id_out(obj).output_strs
    return texts


class TestWindowDecode(CustomTestCase):
    def setUp(self):
        self.enterContext(get_context().override_server_args(kv_canary="none"))

    @parameterized.expand(
        [
            ("disabled_grouped", False, False),
            ("disabled_scalar", False, True),
            ("rejected_grouped", True, False),
            ("rejected_scalar", True, True),
        ]
    )
    def test_stalled_window(self, _, rejected, scalar):
        tok = _byte_level_tokenizer()
        if rejected:
            # Same byte alphabet, but not a BPE model.
            tok.backend_tokenizer.model = models.WordLevel(tok.get_vocab())
        tok.backend_tokenizer.add_special_tokens(["<hidden>"])
        hidden = tok.convert_tokens_to_ids("<hidden>")
        self.assertNotIn(hidden, tok.all_special_ids)
        detok = _detokenizer()
        detok.tokenizer = tok
        detok.disable_tokenizer_batch_decode = scalar
        with envs.SGLANG_DETOKENIZER_BYTE_TABLES.override(rejected):
            detok.byte_tables = detok._init_byte_tables()
        self.assertIsNone(detok.byte_tables)

        flower = [_byte_id(tok, b) for b in "🌷".encode()]
        rows = [[_byte_id(tok, 0x80)]] * 180 + [flower[:2]] + [[hidden]] * 180
        rows += [flower[2:], [hidden]]
        texts, longest = self._measure_window(
            detok, rows, finished_reason={"type": "stop", "matched": hidden}
        )
        self.assertEqual(
            "".join(texts), tok.decode(sum(rows, []), skip_special_tokens=True)
        )
        self.assertEqual(texts[-2:], ["�" * 180 + "🌷", ""])
        self.assertLessEqual(longest, 40)

    @staticmethod
    def _measure_window(detok, rows, **kwargs):
        widths = []
        decode_inputs = DetokenizeState.decode_inputs

        def record(state, **flags):
            read, context = decode_inputs(state, **flags)
            widths.append(len(read))
            return read, context

        with mock.patch.object(DetokenizeState, "decode_inputs", record):
            texts = _stream(detok, rows, **kwargs)
        return texts, max(widths)

    @parameterized.expand([("grouped", False), ("scalar", True)])
    def test_normalized_special_can_remain_visible(self, _, scalar):
        tok = _byte_level_tokenizer()
        backend = tok.backend_tokenizer
        backend.normalizer = normalizers.Lowercase()
        backend.add_special_tokens([AddedToken("ABC", special=True, normalized=True)])
        added = backend.token_to_id("ABC")
        last = _byte_id(tok, ord("y"))
        ids = [_byte_id(tok, ord("x"))] * 31 + [added, last]
        detok = _detokenizer()
        detok.tokenizer = tok
        detok.disable_tokenizer_batch_decode = scalar
        expected = tok.decode(ids, skip_special_tokens=True)
        self.assertEqual("".join(_stream(detok, [ids])), expected)
        self.assertEqual(
            "".join(
                _stream(detok, [ids], finished_reason={"type": "stop", "matched": last})
            ),
            tok.decode(ids[:-1], skip_special_tokens=True),
        )

    @parameterized.expand([("grouped", False), ("scalar", True)])
    def test_byte_fallback_revises_the_entire_incomplete_run(self, _, scalar):
        # ByteFallback renders *every* byte as U+FFFD until the run is valid.
        # At stream_interval=21 both the 19-ID cut and the 22-ID read are
        # incomplete. The final two bytes repair all eight characters.
        vocab = {f"<0x{b:02X}>": i for i, b in enumerate("中".encode())}
        backend = Tokenizer(models.WordLevel(vocab))
        backend.decoder = decoders.ByteFallback()
        detok = _detokenizer()
        detok.tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend)
        detok.disable_tokenizer_batch_decode = scalar
        ids = [0, 1, 2] * 8
        self.assertEqual(
            _stream(detok, [ids[:1], ids[1:22], ids[22:]]), ["", "", "中" * 8]
        )

    @parameterized.expand([("grouped", False), ("scalar", True)])
    def test_special_that_is_empty_alone_can_separate_words(self, _, scalar):
        class Separator(_ByteTokenizer):
            def decode(self, ids, **kwargs):
                return "".join(" " if i == BYTE_SPECIAL else "a" for i in ids).strip()

        detok = _detokenizer()
        detok.disable_tokenizer_batch_decode = scalar
        detok.tokenizer = Separator()
        self.assertEqual(_stream(detok, [[1, BYTE_SPECIAL, 1]]), ["a a"])

    def test_compaction_scans_each_nonterminal_id_once(self):
        class CountingSet(set):
            checks = 0

            def __contains__(self, token):
                self.checks += 1
                return super().__contains__(token)

        skipped = CountingSet([BYTE_SPECIAL])
        state = DetokenizeState.from_header(
            header=_header([1, BYTE_SPECIAL, 2]), vocab_size=None
        )
        for _ in range(64):
            state.decode_ids.extend([3, 4, BYTE_SPECIAL])
            state.compact_skipped_ids(skipped)
        self.assertEqual(state.read_offset, 2)
        self.assertEqual(state.decode_ids, [1, 2] + [3, 4] * 64 + [BYTE_SPECIAL])
        self.assertLessEqual(skipped.checks, 3 + 64 * 3)

    def test_repeated_mid_character_cut_does_not_rescan_the_whole_stream(self):
        class MeteredBytes(_ByteTokenizer):
            sglang_utf8_byte_decoder = True
            total = 0

            def decode(self, ids, **kwargs):
                self.total += len(ids)
                return super().decode(ids, **kwargs)

        detok = _detokenizer()
        tok = detok.tokenizer = MeteredBytes()
        # Each update ends one byte into the next character. Always cutting
        # three IDs back would land on another incomplete character.
        ids = list("中".encode()) * 256
        rows = [ids[:1]] + [ids[i : i + 3] for i in range(1, len(ids), 3)]
        self.assertEqual("".join(_stream(detok, rows)), "中" * 256)
        self.assertLess(tok.total, len(rows) * 4 * MAX_UNCOMMITTED_IDS)

    def test_empty_byte_level_tokens_do_not_complete_a_character(self):
        alphabet = _bytes_to_unicode()
        vocab = {alphabet[b]: i for i, b in enumerate("a中".encode())}
        vocab[""] = 4
        backend = Tokenizer(models.WordLevel(vocab))
        backend.decoder = decoders.ByteLevel()
        detok = _detokenizer()
        detok.tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=backend, clean_up_tokenization_spaces=True
        )
        rows = [[0] * 18 + [1], [4] * 3, [2, 3]]
        self.assertEqual(_stream(detok, rows), ["", "", "a" * 18 + "中"])

    def test_byte_decoder_subclass_must_opt_in_to_stalled_commits(self):
        class RewritingBytes(_ByteTokenizer):
            def decode(self, *args, **kwargs):
                return super().decode(*args, **kwargs).replace("�" * 70 + "!", "ok")

        detok = _detokenizer()
        detok.tokenizer = RewritingBytes()
        rows = [[0x80]] * 70 + [[ord("!")]]
        self.assertEqual(_stream(detok, rows), [""] * 70 + ["ok"])

    @parameterized.expand([("hidden", False), ("cleanup", True)])
    def test_stalled_fast_tokenizer_fallback(self, _, cleanup):
        detok = _detokenizer()
        tok = detok.tokenizer = _byte_level_tokenizer(clean_up_spaces=cleanup)
        if cleanup:
            tail = _byte_id(tok, 0xE4)
        else:
            tok.backend_tokenizer.add_special_tokens(
                [AddedToken("abc", special=True, normalized=True)]
            )
            tail = tok.backend_tokenizer.token_to_id("abc")
            self.assertEqual(tok.decode([tail], skip_special_tokens=True), "")
        rows = [[tail] * 2] * 200 + [[_byte_id(tok, ord("!"))]]
        texts, longest = self._measure_window(detok, rows)
        self.assertEqual(
            "".join(texts), tok.decode(sum(rows, []), skip_special_tokens=True)
        )
        self.assertLess(longest, 3 * MAX_UNCOMMITTED_IDS)

    def test_slow_scalar_stalled_window(self):
        detok = _detokenizer()
        detok.disable_tokenizer_batch_decode = True
        tok = detok.tokenizer = _ByteTokenizer()
        tok.is_fast = False
        rows = [[0xE4] * 2] * 200 + [[BYTE_SPECIAL]] * 100 + [[0xB8, 0xAD]]
        self.assertEqual("".join(_stream(detok, rows)), "�" * 399 + "中")
        self.assertLess(tok.longest, 3 * MAX_UNCOMMITTED_IDS)

    def test_visible_special_and_tokenizer_replacement(self):
        detok = _detokenizer()
        tok = detok.tokenizer = _ByteTokenizer()
        tok.all_special_ids = [BYTE_SPECIAL, ord("x")]
        self.assertEqual(_stream(detok, [[ord("x"), ord("!")]]), ["x!"])
        detok.tokenizer = _UnlistedSpecialTokenizer()
        rows = [[0xE4]] + [[UNLISTED_SPECIAL]] * 100 + [[0xB8, 0xAD]]
        texts, longest = self._measure_window(detok, rows)
        self.assertEqual("".join(texts), "中")
        self.assertLess(longest, 3 * MAX_UNCOMMITTED_IDS)

    def test_stalled_commits_respect_each_rows_stop_policy(self):
        detok = _detokenizer()
        detok.tokenizer = _ByteTokenizer()
        sent = {}
        first = _output(
            sent,
            [
                (
                    "trim",
                    [ord("X")] + [0x80] * 20,
                    _header([], has_stop_strs=True),
                    False,
                ),
                ("normal", [ord("a")], _header([]), False),
                ("emit", [0x80] * 20, _header([], skip_special_tokens=False), False),
            ],
        )
        self.assertEqual(
            detok.handle_batch_token_id_out(first).output_strs, ["", "a", ""]
        )
        second = _output(
            sent,
            [
                ("trim", [0x80], None, False),
                ("normal", [ord("b")], None, True),
                ("emit", [0x80], None, False),
            ],
        )
        self.assertEqual(
            detok.handle_batch_token_id_out(second).output_strs, ["", "b", "�" * 18]
        )
        last = _output(
            sent, [("trim", [ord("!")], None, True), ("emit", [ord("!")], None, True)]
        )
        last.finished_reasons[0] = {"type": "stop", "matched": "X" + "�" * 21 + "!"}
        self.assertEqual(
            detok.handle_batch_token_id_out(last).output_strs, ["", "���!"]
        )

    def test_split_characters_across_window_boundaries(self):
        detok = _detokenizer()
        tok = detok.tokenizer = _byte_level_tokenizer()
        ids = [_byte_id(tok, b) for b in "🌷".encode()]
        rows = [ids[:2]] + [ids[2:] + ids[:2]] * 50 + [ids[2:]]
        self.assertEqual(_stream(detok, rows), [""] * 51 + ["🌷" * 51])

    @parameterized.expand([("trim", False), ("keep", True)])
    def test_stop_string_spans_held_windows(self, _, keep):
        detok = _detokenizer()
        tok = detok.tokenizer = _byte_level_tokenizer()
        rows = [tok.encode("ab X", add_special_tokens=False) + [_byte_id(tok, 0x80)]]
        rows += [[_byte_id(tok, 0x80)]] * 90 + [[_byte_id(tok, ord("Y"))]]
        stop = "X" + "�" * 91 + "Y"
        texts = _stream(
            detok,
            rows,
            has_stop_strs=True,
            no_stop_trim=keep,
            finished_reason={"type": "stop", "matched": stop},
        )
        self.assertEqual(texts, [""] * 91 + ["ab " + stop if keep else "ab "])

    @parameterized.expand([("grouped", False), ("scalar", True)])
    def test_custom_decode_holds_incomplete_stop_prefix(self, _, scalar):
        detok = _detokenizer()
        detok.disable_tokenizer_batch_decode = scalar
        tok = detok.tokenizer = _byte_level_tokenizer(cls=_RewritingTokenizer)
        with envs.SGLANG_DETOKENIZER_BYTE_TABLES.override(True):
            detok.byte_tables = detok._init_byte_tables()
        self.assertIsNone(detok.byte_tables)
        ids = [_byte_id(tok, byte) for byte in "X é".encode()]
        for keep in (False, True):
            with self.subTest(keep=keep):
                texts = _stream(
                    detok,
                    [ids[:-1], ids[-1:]],
                    has_stop_strs=True,
                    no_stop_trim=keep,
                    finished_reason={"type": "stop", "matched": "X é"},
                )
                self.assertEqual(texts, ["", "X é" if keep else ""])

    def test_shrinking_printable_prefix_is_not_resent(self):
        detok = _detokenizer()
        tok = detok.tokenizer = _byte_level_tokenizer()
        ids = [_byte_id(tok, b) for b in "星é!é".encode()]
        self.assertEqual(
            _stream(detok, [ids[:4], ids[4:-1], ids[-1:]]), ["星", "", "é!é"]
        )

    @parameterized.expand([("grouped", False), ("scalar", True)])
    def test_skipped_run_keeps_word_spacing_and_stop_id(self, _, scalar):
        backend = Tokenizer(models.WordLevel({"red": 0, "blue": 1}))
        backend.add_special_tokens(["<skip>"])
        detok = _detokenizer()
        detok.tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend)
        detok.disable_tokenizer_batch_decode = scalar
        rows = [[0]] + [[2]] * 80 + [[1] + [2] * 80]
        texts = _stream(detok, rows, finished_reason={"type": "stop", "matched": 2})
        self.assertEqual(texts, ["red"] + [""] * 80 + [" blue"])

    def test_slow_grouped_decode_uses_the_same_skip_set(self):
        class Words:
            is_fast = False
            all_special_ids_set = {2}
            all_special_ids = [1]

            def decode(self, ids):
                return " ".join(map(str, ids))

        detok = _detokenizer()
        detok.tokenizer = Words()
        rows = [[0]] + [[2]] * 80 + [[1]]
        self.assertEqual(_stream(detok, rows), ["0"] + [""] * 80 + [" 1"])

    @parameterized.expand(
        [
            ("grouped", False, _RewritingTokenizer),
            ("scalar", True, _RewritingTokenizer),
            ("cleanup", False, _RewritingCleanupTokenizer),
        ]
    )
    def test_custom_decode_keeps_context(self, _, scalar, cls):
        detok = _detokenizer()
        detok.disable_tokenizer_batch_decode = scalar
        tok = detok.tokenizer = _byte_level_tokenizer(
            cls=cls,
            clean_up_spaces=cls is _RewritingCleanupTokenizer,
            rewrite=lambda text, skip: text.replace("�" * 70 + "!", "ok"),
        )
        with envs.SGLANG_DETOKENIZER_BYTE_TABLES.override(True):
            detok.byte_tables = detok._init_byte_tables()
        rows = [[_byte_id(tok, 0x80)]] * 70 + [[_byte_id(tok, ord("!"))]]
        self.assertEqual(_stream(detok, [sum(rows, [])]), ["ok"])
        self.assertEqual(_stream(detok, rows), [""] * 70 + ["ok"])
        self.assertIsNone(detok.byte_tables)


class TestByteTables(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.tokenizer = _byte_level_tokenizer()
        cls.tables, cls.summary = build_byte_tables(cls.tokenizer)

    def setUp(self) -> None:
        self.enterContext(get_context().override_server_args(kv_canary="none"))
        self.assertIsNotNone(self.tables, self.summary)

    def _detok(self, tokenizer=None):
        detok = _detokenizer()
        detok.tokenizer = tokenizer or self.tokenizer
        detok.byte_tables = self.tables
        return detok

    def test_byte_level_streams_equal_a_one_shot_decode(self):
        """Rows of any size, cut anywhere inside a character, with special and
        added tokens and invalid bytes, stream the one-shot decode."""
        tok = self.tokenizer
        n = len(tok)
        weighted = [_byte_id(tok, b) for b in range(256)]
        weighted += tok.convert_tokens_to_ids(["<|eot|>", "<tool>"])
        rng = random.Random(0)
        for case in range(200):
            ids = [
                rng.choice(weighted) if rng.random() < 0.4 else rng.randrange(n)
                for _ in range(rng.randint(1, 60))
            ]
            rows, rest = [], ids
            while rest:
                width = rng.randint(1, 9)
                rows.append(rest[:width])
                rest = rest[width:]
            for skip in (True, False):
                with self.subTest(case=case, skip_special_tokens=skip):
                    texts = _stream(self._detok(), rows, skip_special_tokens=skip)
                    self.assertEqual(
                        "".join(texts), tok.decode(ids, skip_special_tokens=skip)
                    )

    def test_text_that_never_completes_decodes_only_each_rows_ids(self):
        """A long run of skipped special tokens or stray bytes never sends a
        row's window back to the tokenizer, so no row costs the run's length."""
        tok = self.tokenizer
        eot = tok.convert_tokens_to_ids("<|eot|>")
        stray = _byte_id(tok, 0x80)
        rows = [[eot] * 16] * 100 + [[stray] * 16] * 100
        with (
            mock.patch.object(
                tok, "decode", side_effect=AssertionError("decoded a window")
            ),
            mock.patch.object(
                tok, "batch_decode", side_effect=AssertionError("decoded a window")
            ),
        ):
            texts = _stream(self._detok(), rows)
        self.assertEqual("".join(texts), "\ufffd" * 1600)

    def test_a_row_ending_inside_a_character_waits_for_its_stop_string(self):
        """The text of a row cut inside a character waits, since it may begin a
        stop string; the finished row trims the whole stop string."""
        tok = self.tokenizer
        head = tok.encode("ab ST", add_special_tokens=False)
        tail = tok.encode("OP", add_special_tokens=False)
        rows = [head + [_byte_id(tok, 0xC3)], [_byte_id(tok, 0xA9)] + tail]
        texts = _stream(
            self._detok(),
            rows,
            finished_reason={"type": "stop", "matched": "ST\u00e9OP"},
            has_stop_strs=True,
        )
        self.assertEqual(texts, ["", "ab "])

    def test_a_row_ending_in_an_invalid_byte_waits_for_a_stop_regex(self):
        """A stop regex can match U+FFFD, and the scheduler checks no regex
        prefix, so text ending in one waits; the finished row trims it."""
        tok = self.tokenizer
        rows = [
            tok.encode("ab ST", add_special_tokens=False) + [_byte_id(tok, 0x80)],
            [tok.convert_tokens_to_ids("<|eot|>")],
            tok.encode("OP", add_special_tokens=False),
        ]
        texts = _stream(
            self._detok(),
            rows,
            finished_reason={
                "type": "stop",
                "matched": "ST\ufffdOP",
            },
            has_stop_strs=True,
        )
        self.assertEqual(texts, ["", "", "ab "])

    def test_without_stop_strings_a_cut_row_sends_its_whole_characters(self):
        tok = self.tokenizer
        rows = [
            tok.encode("ab ", add_special_tokens=False) + [_byte_id(tok, 0xC3)],
            [_byte_id(tok, 0xA9)] + tok.encode(" x", add_special_tokens=False),
        ]
        self.assertEqual(_stream(self._detok(), rows), ["ab ", "\u00e9 x"])

    def test_a_held_run_of_cut_characters_streams_a_one_shot_decode(self):
        tok = self.tokenizer
        rows = [[_byte_id(tok, 0xC3)]] * 300 + [[_byte_id(tok, 0xA9)]]
        texts = _stream(self._detok(), rows, has_stop_strs=True)
        self.assertEqual(texts[:-1], [""] * 300)
        self.assertEqual(texts[-1], tok.decode(sum(rows, [])))

    def test_the_prompt_tail_is_context_not_text(self):
        """Output text starts after the context; a character the context cut
        belongs to the context, as in the window path."""
        tok = self.tokenizer
        hi = tok.encode("hi ", add_special_tokens=False)
        ab = tok.encode("ab", add_special_tokens=False)
        zhong = [_byte_id(tok, b) for b in "\u4e2d".encode()]
        cases = [
            (hi, [ab], "ab"),
            (hi + zhong[:2], [[zhong[2]] + ab], "ab"),
            (hi + zhong[:1], [[zhong[1]], [zhong[2]] + ab], "ab"),
            # A surrogate prefix: one cut, two replacement characters.
            (hi + [_byte_id(tok, 0xED), _byte_id(tok, 0xA0)], [ab], "ab"),
            (hi + [_byte_id(tok, 0xED)], [[_byte_id(tok, 0xA0)] + ab], "\ufffdab"),
        ]
        for prompt_tail_ids, rows, want in cases:
            with self.subTest(prompt_tail_ids=prompt_tail_ids):
                texts = _stream(self._detok(), rows, prompt_tail_ids=prompt_tail_ids)
                self.assertEqual("".join(texts), want)

    def test_a_matched_stop_token_is_trimmed_with_special_tokens_kept(self):
        tok = self.tokenizer
        eot = tok.convert_tokens_to_ids("<|eot|>")
        rows = [tok.encode("hello", add_special_tokens=False), [eot]]
        texts = _stream(
            self._detok(),
            rows,
            skip_special_tokens=False,
            finished_reason={"type": "stop", "matched": eot},
        )
        self.assertEqual(texts, ["hello", ""])

    def test_tokenizers_the_tables_cannot_cover_get_none(self):
        cases = {
            "not ByteLevel": _byte_level_tokenizer(decoder=decoders.Metaspace()),
            "space cleanup": _byte_level_tokenizer(clean_up_spaces=True),
            "not fast": _Tokenizer(),
            "decode differs": _byte_level_tokenizer(
                cls=_RewritingTokenizer,
                rewrite=lambda text, skip: text.replace("<tool>", "[tool]"),
            ),
            "a lone id decodes differently": _byte_level_tokenizer(
                cls=_RewritingTokenizer,
                rewrite=lambda text, skip: (
                    "[tool]" if not skip and text == "<tool>" else text
                ),
            ),
            "batched decode differs": _byte_level_tokenizer(
                cls=_BatchRewritingTokenizer
            ),
            "added ids decode together": _byte_level_tokenizer(
                cls=_RewritingTokenizer,
                rewrite=lambda text, skip: text.replace(
                    "<tool><|eot|>", "<tool> <|eot|>"
                ),
            ),
        }
        for name, tok in cases.items():
            with self.subTest(name):
                tables, summary = build_byte_tables(tok)
                self.assertIsNone(tables, summary)

    def test_a_subclass_loading_its_own_tokenizer_gets_the_tables(self):
        """A DetokenizerManager subclass whose init_tokenizer never calls the
        base one still builds the tables for its tokenizer."""
        tok = self.tokenizer

        class _OwnTokenizer(DetokenizerManager):
            def init_tokenizer(self, server_args):
                self.tokenizer = tok

        with (
            envs.SGLANG_DETOKENIZER_BYTE_TABLES.override(True),
            mock.patch.object(DetokenizerManager, "init_ipc_channels"),
            mock.patch.object(DetokenizerManager, "init_running_status"),
            mock.patch.object(DetokenizerManager, "init_request_dispatcher"),
        ):
            detok = _OwnTokenizer(server_args=None, port_args=None)
        self.assertIsNotNone(detok.byte_tables)

    def test_the_switch_off_keeps_the_window(self):
        detok = self._detok()
        with envs.SGLANG_DETOKENIZER_BYTE_TABLES.override(False):
            self.assertIsNone(detok._init_byte_tables())
        with envs.SGLANG_DETOKENIZER_BYTE_TABLES.override(True):
            self.assertIsNotNone(detok._init_byte_tables())


if __name__ == "__main__":
    unittest.main()
