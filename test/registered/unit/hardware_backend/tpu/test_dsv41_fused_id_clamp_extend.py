"""SGLANG_TPU_DSV41_FUSED_ID_CLAMP_EXTEND: an extend's (or MIXED step's) id
clamp joins FUSED_ID_CLAMP's one-program region when its ids are a launched,
bucket-shaped buffer; the clamped ids and the embedding rows equal the per-op
path's bit for bit, and once serving froze compilation only the buckets the
warmup fused do so (no serving compile)."""

import contextlib
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci
from sglang_tpu.compilation.decoder_compile_policy import DecoderTpuCompilePolicy
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.models.deepseek_v41 import compile_policy
from sglang_tpu.models.deepseek_v41.engram_host import _MM_PAD_SHIFT_VALUE

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

_VOCAB, _HIDDEN, _PAD = 16, 4, 3
_BUCKETS = (512, 1024, 2048)


def _ids(rows, seed=0):
    g = torch.Generator().manual_seed(seed + rows)
    ids = torch.randint(0, _VOCAB, (rows,), generator=g)
    ids[::7] = -1  # padding ids
    ids[3::11] = _MM_PAD_SHIFT_VALUE + 2  # multimodal-shifted ids
    return ids


def _safe(ids):
    return torch.where((ids < 0) | (ids >= _MM_PAD_SHIFT_VALUE), _PAD, ids)


class _Recorder:
    def __init__(self):
        self.regions, self.submitted, self.gathers_in_region = [], [], 0
        self._open = False

    @contextlib.contextmanager
    def region(self, enabled=True):
        self.regions.append(enabled)
        self._open = enabled
        try:
            yield enabled
        finally:
            self._open = False

    def embedding(self, table):
        def lookup(ids):
            self.gathers_in_region += self._open
            return table(ids)

        return lookup


def _policy(recorder, *, extend_flag):
    torch.manual_seed(0)
    table = torch.nn.Embedding(_VOCAB, _HIDDEN)
    model = SimpleNamespace(
        vision=None, get_input_embeddings=lambda: recorder.embedding(table)
    )
    hf_config = SimpleNamespace(
        model_type="deepseek_v41",
        vision_n_layers=0,
        vocab_size=_VOCAB,
        image_token_id=None,
        engram_pad_token_id=_PAD,
    )
    policy = object.__new__(compile_policy.DeepseekV4DecoderTpuCompilePolicy)
    policy.model_runner = SimpleNamespace(
        model=model,
        model_config=SimpleNamespace(hf_config=hf_config),
        is_draft_worker=True,
        attn_backend=SimpleNamespace(decoder_replay=False),
    )
    policy._embeds_outside_graph = True
    policy._embed_rows_pending = False
    policy._embed_rows_max_tokens = 0
    # __init__: FUSED_ID_CLAMP and FUSED_ID_CLAMP_EXTEND.
    policy._fused_id_clamp_extend = extend_flag
    return policy, table


def _prepare(
    policy, recorder, mode, ids, *, frozen=False, pending=(), region=None, defers=True
):
    forward_batch = SimpleNamespace(
        input_ids=ids, input_embeds=None, mm_inputs=None, forward_mode=mode
    )
    with (
        tpu_envs.SGLANG_TPU_DSV41_FUSED_ID_CLAMP.override(True),
        patch.object(DecoderTpuCompilePolicy, "prepare_forward_batch"),
        patch.object(compile_policy, "fused_eager_ops", region or recorder.region),
        patch.object(
            compile_policy, "submit", lambda t: recorder.submitted.append(tuple(t))
        ),
        patch.object(compile_policy, "_compilation_frozen", lambda: frozen),
        patch.object(compile_policy, "pending", lambda t: list(pending)),
        # Per-op eager mode (TorchTPU's role): the region may defer.
        patch.object(compile_policy, "_defers_now", lambda: defers),
    ):
        policy.prepare_forward_batch(forward_batch)
    return forward_batch


@pytest.mark.parametrize("mode", [ForwardMode.EXTEND, ForwardMode.MIXED])
@pytest.mark.parametrize("rows", _BUCKETS)
def test_extend_clamp_fuses_with_bitwise_equal_ids_and_rows(mode, rows):
    ids = _ids(rows)
    off_rec, on_rec = _Recorder(), _Recorder()
    off, table = _policy(off_rec, extend_flag=False)
    on, _ = _policy(on_rec, extend_flag=True)
    off_batch = _prepare(off, off_rec, mode, ids)
    on_batch = _prepare(on, on_rec, mode, ids)

    assert (off_rec.regions, off_rec.submitted) == ([False], [])
    assert on_rec.regions == [True]
    assert len(on_rec.submitted) == 1
    assert torch.equal(on_rec.submitted[0][0], _safe(ids))
    assert on_rec.gathers_in_region == 0  # the gather stays its own program
    assert torch.equal(off_batch.input_embeds, table(_safe(ids)))
    assert torch.equal(on_batch.input_embeds, off_batch.input_embeds)


def test_pending_ids_keep_per_op_programs():
    # The padding still deferred: a fused program would key on the prompt length.
    recorder = _Recorder()
    policy, table = _policy(recorder, extend_flag=True)
    ids = _ids(512)
    batch = _prepare(policy, recorder, ForwardMode.EXTEND, ids, pending=(ids,))

    assert (recorder.regions, recorder.submitted) == ([False], [])
    assert torch.equal(batch.input_embeds, table(_safe(ids)))
    assert not policy.__dict__.get("_extend_clamp_warmed")


def test_warm_key_census_serving_fuses_only_warmed_buckets():
    recorder = _Recorder()
    policy, table = _policy(recorder, extend_flag=True)
    # Warmup: the EXTEND warmup runs the prep at every token bucket.
    for rows in _BUCKETS:
        _prepare(policy, recorder, ForwardMode.EXTEND, _ids(rows))
    assert policy._extend_clamp_warmed == {(r, torch.int64) for r in _BUCKETS}
    assert recorder.regions == [True] * len(_BUCKETS)

    # Serving (compilation frozen): warmed buckets fuse, any other shape does not,
    # and nothing new is recorded.
    recorder.regions.clear()
    for rows in (1024, 777, 2048, 4096):
        ids = _ids(rows, seed=1)
        batch = _prepare(policy, recorder, ForwardMode.MIXED, ids, frozen=True)
        assert torch.equal(batch.input_embeds, table(_safe(ids)))
    assert recorder.regions == [True, False, True, False]
    assert policy._extend_clamp_warmed == {(r, torch.int64) for r in _BUCKETS}
    # Same bucket, another dtype: not the warmed program's input form.
    recorder.regions.clear()
    _prepare(
        policy, recorder, ForwardMode.EXTEND, _ids(1024).to(torch.int32), frozen=True
    )
    assert recorder.regions == [False]


def test_declined_fusion_at_warmup_is_not_recorded_nor_admitted():
    # The region did not defer at warmup (e.g. an eager mode that already
    # defers): no fused program was built, so nothing is recorded and the bucket
    # does not fuse after the freeze even where the region could defer.
    @contextlib.contextmanager
    def declines(enabled=True):
        yield False

    recorder = _Recorder()
    policy, table = _policy(recorder, extend_flag=True)
    ids = _ids(512)
    batch = _prepare(policy, recorder, ForwardMode.EXTEND, ids, region=declines)
    assert recorder.submitted == []
    assert torch.equal(batch.input_embeds, table(_safe(ids)))
    assert not policy.__dict__.get("_extend_clamp_warmed")

    batch = _prepare(policy, recorder, ForwardMode.EXTEND, ids, frozen=True)
    assert recorder.regions == [False]
    assert recorder.submitted == []
    assert torch.equal(batch.input_embeds, table(_safe(ids)))


def test_deferring_eager_mode_declines_before_the_ids():
    # A recipe's global DEFER_AND_FUSE: nothing fuses, nothing is recorded, and
    # pending ids do not warn (the region could not defer anyway).
    compile_policy._EXTEND_CLAMP_PENDING_WARNED.clear()
    recorder = _Recorder()
    policy, table = _policy(recorder, extend_flag=True)
    ids = _ids(512)
    for frozen in (False, True):
        batch = _prepare(
            policy,
            recorder,
            ForwardMode.EXTEND,
            ids,
            frozen=frozen,
            pending=(ids,),
            defers=False,
        )
        assert torch.equal(batch.input_embeds, table(_safe(ids)))
    assert recorder.regions == [False, False]
    assert not policy.__dict__.get("_extend_clamp_warmed")
    assert not compile_policy._EXTEND_CLAMP_PENDING_WARNED


def test_pending_decline_after_freeze_warns_once(caplog):
    compile_policy._EXTEND_CLAMP_PENDING_WARNED.clear()
    recorder = _Recorder()
    policy, table = _policy(recorder, extend_flag=True)
    _prepare(policy, recorder, ForwardMode.EXTEND, _ids(512))
    ids = _ids(512, seed=3)
    with caplog.at_level("WARNING", logger=compile_policy.logger.name):
        for _ in range(2):
            batch = _prepare(
                policy, recorder, ForwardMode.EXTEND, ids, frozen=True, pending=(ids,)
            )
            assert torch.equal(batch.input_embeds, table(_safe(ids)))
    assert recorder.regions == [True, False, False]
    warnings = [r for r in caplog.records if "why=pending_ids" in r.getMessage()]
    assert len(warnings) == 1
    compile_policy._EXTEND_CLAMP_PENDING_WARNED.clear()


@pytest.mark.parametrize(
    "mode",
    [
        ForwardMode.TARGET_VERIFY,
        ForwardMode.DECODE,
        ForwardMode.IDLE,
        ForwardMode.DRAFT_EXTEND_V2,
    ],
)
def test_fixed_token_modes_unchanged_and_not_recorded(mode):
    recorder = _Recorder()
    policy, table = _policy(recorder, extend_flag=True)
    ids = _ids(64)
    batch = _prepare(policy, recorder, mode, ids, frozen=True)

    assert recorder.regions == [True]
    assert torch.equal(batch.input_embeds, table(_safe(ids)))
    assert not policy.__dict__.get("_extend_clamp_warmed")


def test_flag_default_off():
    assert tpu_envs.SGLANG_TPU_DSV41_FUSED_ID_CLAMP_EXTEND.get() is False
    assert (
        compile_policy.DeepseekV4DecoderTpuCompilePolicy._fused_id_clamp_extend is False
    )


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))
