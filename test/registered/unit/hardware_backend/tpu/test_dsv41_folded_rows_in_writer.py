"""SGLANG_TPU_DSV41_FOLDED_ROWS_IN_WRITER: a folded encoder-SWA replay extend
hands the draft KV writer the folded-row drop's index (hooks.
drop_tpu_dsv41_folded_rows) instead of a gathered hidden, and the compiled writer
gathers as its first op.

Through the public entries on CPU: the hook (around core drop_folded_rows) ->
TpuBlockSpecWorker.extend -> _write_extend_draft_kv -> TpuBlockDraftWorker.
write_draft_kv -> the compile policy's padded appender -> the writer
(_write_draft_kv_eager -> _write_draft_kv_tail), with the DeepSeek-V4 per-stage
KV write replaced by a row-wise projection into a KV buffer. Flag on: the draft
KV, the writer's tail and the extend's outputs are bitwise flag off's over token
buckets, live counts (n < bucket, n == bucket, a hidden below its bucket) and
non-folded extends; no gather runs outside the writer; every serving writer
specialization is one the warmup built; a PD prefill still ships gathered rows.

Off TPU the writer runs eagerly; its outputs are cloned, as a TPU program
returns fresh buffers."""

import contextlib
import random
import unittest
from types import SimpleNamespace
from unittest import mock

import torch
from torch.utils._pytree import tree_map

from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.model_executor.encoder_swa_replay import drop_folded_rows
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.compilation import spec_decode_compile_policy_dflash as dflash_policy
from sglang_tpu.compilation.decoder_compile_policy import DecoderTpuCompilePolicy
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.experimental.compilation.block_compile_policy import (
    TpuBlockSpecDecodeCompilePolicyMixin,
)
from sglang_tpu.experimental.speculative import block_draft_worker as bdw
from sglang_tpu.experimental.speculative import block_spec_worker as bsw
from sglang_tpu.models.deepseek_v41 import hooks

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

FLAG = tpu_envs.SGLANG_TPU_DSV41_FOLDED_ROWS_IN_WRITER
BUCKETS = (8, 16, 32)
HIDDEN = 6
SLOTS = 128


def _fresh(out):
    return tree_map(lambda t: t.clone() if isinstance(t, torch.Tensor) else t, out)


class _Policy(TpuBlockSpecDecodeCompilePolicyMixin, DecoderTpuCompilePolicy):
    """The draft compile policy's padded appender, on a shell."""


_Policy.__abstractmethods__ = frozenset()


class _Pool:
    """Stands in for DeepSeekV4TokenToKVPool: one KV buffer of SLOTS rows."""

    def __init__(self):
        self.kv = torch.zeros((SLOTS, HIDDEN), dtype=torch.bfloat16)


_WEIGHT = torch.randn((HIDDEN, HIDDEN), generator=torch.Generator().manual_seed(7))


def _stage_writer(*, draft_model, pool, target_hidden, positions, swa_loc):
    """A row-wise draft KV write: project, rotate by position, scatter."""
    rows = (target_hidden.float() @ _WEIGHT) * torch.cos(positions.float())[:, None]
    keep = swa_loc >= 0
    pool.kv[swa_loc[keep].long()] = rows[keep].to(pool.kv.dtype)
    return pool.kv[:1].float().sum(dim=1)


class _DraftWorker(bdw.TpuBlockDraftWorker):
    swa_ring_pool = None
    full_to_swa = None

    def draft_context(self):
        return contextlib.nullcontext()


_DraftWorker.__abstractmethods__ = frozenset()


class _Writer:
    """The compiled writer as serving sees it: specialization keys recorded,
    fresh output buffers; ``inside`` marks ops traced into its program."""

    def __init__(self, fn):
        self.fn = fn
        self.keys = []
        self.inside = False

    def __call__(self, **kwargs):
        self.keys.append(dflash_policy._kv_appender_specialization_key(**kwargs))
        self.inside = True
        try:
            return _fresh(self.fn(**kwargs))
        finally:
            self.inside = False


class _Gathers:
    """Counts tensor-indexed row gathers, split by inside / outside the writer."""

    def __init__(self, writer):
        self.writer = writer
        self.outside = 0
        self.inside = 0

    def __enter__(self):
        original = torch.Tensor.__getitem__
        gathers = self

        def getitem(t, index):
            if isinstance(index, torch.Tensor) and index.dtype == torch.int64:
                if gathers.writer.inside:
                    gathers.inside += 1
                else:
                    gathers.outside += 1
            return original(t, index)

        self._patch = mock.patch.object(torch.Tensor, "__getitem__", getitem)
        self._patch.__enter__()
        return self

    def __exit__(self, *exc):
        return self._patch.__exit__(*exc)


class _NoPdWorker(bsw.TpuBlockSpecWorker):
    ships_pd_hidden = False


_NoPdWorker.__abstractmethods__ = frozenset()


def _stack():
    """A block spec worker shell over a real draft writer path."""
    policy = object.__new__(_Policy)
    policy.t_bucketer = SimpleNamespace(
        buckets=list(BUCKETS),
        next_bucket=lambda n: next(b for b in BUCKETS if b >= n),
    )
    policy.b_bucketer = None
    policy.dflash_target_hidden_size = HIDDEN
    policy.live_cache_loc_dtype = lambda: torch.int64
    policy.model_runner = SimpleNamespace(
        device="cpu", dtype=torch.bfloat16, spec_algorithm=SpeculativeAlgorithm.DSPARK
    )
    pool = _Pool()
    draft = object.__new__(_DraftWorker)
    draft.model_runner = SimpleNamespace(
        compile_policy=policy, token_to_kv_pool=pool, model=None
    )
    writer = _Writer(draft._write_draft_kv_eager)
    policy._compiled_kv_appender = writer
    worker = object.__new__(_NoPdWorker)
    worker.device = "cpu"
    worker._relay_pad = False
    worker._block_draft_worker = draft
    worker._target_worker = SimpleNamespace(
        model_runner=SimpleNamespace(
            attn_backend=SimpleNamespace(
                decoder_replay=False, folds_encoder_swa_replay=True
            ),
            compile_policy=policy,
            dtype=torch.bfloat16,
        )
    )
    return worker, pool, writer


def _batch(extend):
    n = sum(extend)
    return SimpleNamespace(
        reqs=[object() for _ in extend],
        prefix_lens=[100 * (i + 1) for i in range(len(extend))],
        extend_lens=list(extend),
        out_cache_loc=torch.arange(1, 1 + n, dtype=torch.int64),
        seq_lens=torch.ones(len(extend), dtype=torch.int64),
        forward_mode=ForwardMode.EXTEND,
    )


def _case(seed, *, live, rows, folded_rows):
    """A folded extend: ``rows`` hidden rows (the forward's token bucket),
    ``folded_rows`` scheduled rows (live + replay), ``live`` kept rows."""
    g = torch.Generator().manual_seed(seed)
    hidden = torch.randn((rows, HIDDEN), generator=g).to(torch.bfloat16)
    keep = torch.sort(torch.randperm(folded_rows, generator=g)[:live]).values
    folded = SimpleNamespace(keep_rows=keep, num_rows=folded_rows)
    split = random.Random(seed).randint(1, live) if live > 1 else live
    extend = [split, live - split] if 0 < split < live else [live]
    return hidden, folded, extend


def _serve(worker, hidden, folded, extend, *, folded_extend=True):
    """The target forward's output through the hook (when folded), then the
    block worker's extend from the forward's return on."""
    out = LogitsProcessorOutput(
        next_token_logits=torch.zeros((4, 5)), hidden_states=hidden
    )
    if folded_extend:
        hooks.drop_tpu_dsv41_folded_rows(
            drop_folded_rows, logits_output=out, folded=folded
        )
    result = GenerationBatchResult(
        logits_output=out, next_token_ids=torch.arange(4, dtype=torch.int64)
    )
    worker._target_worker.forward_batch_generation = lambda batch, **kw: result
    batch = _batch(extend)
    with (
        mock.patch.object(bsw.TpuBlockSpecWorker, "sync_target_tokens", lambda s, t: t),
        mock.patch.object(
            bsw.TpuBlockSpecWorker,
            "_extend_result",
            lambda s, b, r, tail, **kw: (r, tail),
        ),
    ):
        got, tail = worker.extend(batch, pp_proxy_tensors=None)
    return got, tail, out


@contextlib.contextmanager
def _env(on):
    with (
        mock.patch.object(hooks, "_FOLDED_ROWS_IN_WRITER", on),
        mock.patch.object(bdw, "DeepSeekV4TokenToKVPool", _Pool),
        mock.patch.object(bdw, "_write_deepseek_v4_draft_kv", _stage_writer),
    ):
        yield


# (live, rows, folded_rows): n < bucket, n == bucket, a hidden below its bucket.
_SHAPES = [
    (5, 8, 7),
    (8, 8, 8),
    (11, 16, 16),
    (16, 16, 16),
    (1, 32, 20),
    (29, 32, 31),
    (32, 32, 32),
    (9, 12, 12),
    (3, 5, 5),
]


class FoldedRowsInWriterTest(CustomTestCase):
    def _run(self, on, seed, shape, *, folded_extend=True):
        live, rows, folded_rows = shape
        hidden, folded, extend = _case(
            seed, live=live, rows=rows, folded_rows=folded_rows
        )
        worker, pool, writer = _stack()
        with _env(on), _Gathers(writer) as gathers:
            got, tail, out = _serve(
                worker, hidden, folded, extend, folded_extend=folded_extend
            )
        return SimpleNamespace(
            kv=pool.kv,
            tail=tail,
            tokens=got.next_token_ids,
            out=out,
            keys=writer.keys,
            gathers=gathers,
        )

    def test_flag_default_off(self):
        self.assertFalse(FLAG.get())
        self.assertFalse(hooks._FOLDED_ROWS_IN_WRITER)

    def test_draft_kv_and_outputs_bitwise(self):
        for shape in _SHAPES:
            for seed in range(4):
                with self.subTest(shape=shape, seed=seed):
                    off = self._run(False, seed, shape)
                    on = self._run(True, seed, shape)
                    self.assertTrue(torch.equal(on.kv, off.kv))
                    self.assertTrue(on.kv.abs().sum() > 0)
                    self.assertTrue(torch.equal(on.tail, off.tail))
                    self.assertTrue(torch.equal(on.tokens, off.tokens))
                    self.assertIsNone(on.out.hidden_states)
                    self.assertIsNone(on.out.hidden_states_row_index)
                    bucket = next(b for b in BUCKETS if b >= shape[1])
                    self.assertEqual(on.keys[0][0], ((bucket, HIDDEN), torch.bfloat16))
                    self.assertEqual(
                        on.keys[0][-1], ("row_index", (bucket,), torch.int64)
                    )

    def test_gather_runs_only_inside_the_writer(self):
        for shape in _SHAPES:
            with self.subTest(shape=shape):
                off = self._run(False, 0, shape)
                on = self._run(True, 0, shape)
                # Flag off: the hook's gather is its own program.
                self.assertEqual((off.gathers.outside, off.gathers.inside), (1, 0))
                self.assertEqual((on.gathers.outside, on.gathers.inside), (0, 1))

    def test_non_folded_extends_unchanged(self):
        for shape in _SHAPES:
            with self.subTest(shape=shape):
                off = self._run(False, 1, shape, folded_extend=False)
                on = self._run(True, 1, shape, folded_extend=False)
                self.assertTrue(torch.equal(on.kv, off.kv))
                self.assertEqual(on.keys, off.keys)
                self.assertFalse(any("row_index" in str(k) for k in on.keys))
                self.assertEqual(on.gathers.outside + on.gathers.inside, 0)

    def test_last_hidden_states_still_gathered(self):
        hidden = torch.arange(16.0).reshape(8, 2)
        out = SimpleNamespace(
            hidden_states=hidden,
            last_hidden_states=hidden + 100,
            hidden_states_token_indices=None,
        )
        folded = SimpleNamespace(keep_rows=torch.tensor([1, 4]), num_rows=8)
        with mock.patch.object(hooks, "_FOLDED_ROWS_IN_WRITER", True):
            hooks.drop_tpu_dsv41_folded_rows(None, logits_output=out, folded=folded)
        index = torch.tensor([1, 4, 7, 7, 7, 7, 7, 7])
        self.assertIs(out.hidden_states, hidden)
        self.assertTrue(torch.equal(out.hidden_states_row_index, index))
        self.assertTrue(torch.equal(out.last_hidden_states, hidden[index] + 100))

    def test_serving_specializations_are_warmed(self):
        def warm(on):
            worker, _, writer = _stack()
            with (
                _env(False),
                FLAG.override(on),
                mock.patch.object(
                    bsw,
                    "get_exec",
                    lambda: SimpleNamespace(
                        features=SimpleNamespace(enable_encoder_swa_bounded_replay=True)
                    ),
                ),
            ):
                worker._warmup_folded_drop_draft_kv()
                enabled = hooks._FOLDED_ROWS_IN_WRITER
            return set(writer.keys), enabled

        warm_on, enabled_on = warm(True)
        warm_off, enabled_off = warm(False)
        self.assertTrue(enabled_on)
        self.assertFalse(enabled_off)
        self.assertEqual(len(warm_on), len(BUCKETS))
        self.assertFalse(any("row_index" in str(k) for k in warm_off))
        served = set()
        for shape in _SHAPES:
            for seed in range(2):
                served.update(self._run(True, seed, shape).keys)
        self.assertLessEqual(served, warm_on)
        self.assertEqual(served, warm_on)

    def test_pd_prefill_ships_gathered_rows_and_skips_the_warmup(self):
        shipped = []

        class _PdWorker(bsw.TpuBlockSpecWorker):
            ships_pd_hidden = True

            def write_pd_hidden(self, batch, target_hidden):
                shipped.append(target_hidden)
                return torch.zeros(1)

        _PdWorker.__abstractmethods__ = frozenset()
        hidden, folded, extend = _case(3, live=5, rows=8, folded_rows=7)
        worker, _, writer = _stack()
        pd = object.__new__(_PdWorker)
        pd.__dict__.update(worker.__dict__)
        index = torch.tensor([*folded.keep_rows.tolist(), 7, 7, 7])
        with _env(False):
            _PdWorker._write_extend_draft_kv(
                pd, _batch(extend), hidden, row_index=index
            )
            _PdWorker._write_extend_draft_kv(pd, _batch(extend), hidden[index])
        self.assertTrue(torch.equal(shipped[0], shipped[1]))
        self.assertEqual(writer.keys, [])
        with (
            _env(False),
            FLAG.override(True),
            mock.patch.object(
                bsw,
                "get_exec",
                lambda: SimpleNamespace(
                    features=SimpleNamespace(enable_encoder_swa_bounded_replay=True)
                ),
            ),
        ):
            pd._warmup_folded_drop_draft_kv()
            self.assertFalse(hooks._FOLDED_ROWS_IN_WRITER)
        self.assertEqual(writer.keys, [])

    def test_pad_rejects_row_index_on_verify_and_misshaped(self):
        worker, _, _ = _stack()
        policy = worker._block_draft_worker.model_runner.compile_policy
        args = dict(
            target_hidden=torch.zeros((6, HIDDEN)),
            cache_loc=torch.zeros(6, dtype=torch.int64),
            positions=torch.zeros(6, dtype=torch.int64),
        )
        with self.assertRaises(ValueError):
            policy.pad_append_target_hidden_tpu(
                row_index=torch.zeros(5, dtype=torch.int64), **args
            )
        with self.assertRaises(ValueError):
            policy.pad_append_target_hidden_tpu(
                row_index=torch.zeros(6, dtype=torch.int64),
                cache_loc_2d=torch.zeros((2, 3), dtype=torch.int64),
                commit_lens=torch.zeros(2, dtype=torch.int64),
                **args,
            )
        padded = policy.pad_append_target_hidden_tpu(
            row_index=torch.tensor([5, 0, 1, 2, 3, 4]), **args
        )
        self.assertEqual(padded[5].tolist(), [5, 0, 1, 2, 3, 4, 6, 7])
        self.assertEqual(tuple(padded[0].shape), (8, HIDDEN))


if __name__ == "__main__":
    unittest.main()
