import contextlib
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_tpu_ci
from sglang_tpu.compilation.decoder_compile_policy import DecoderTpuCompilePolicy
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.models.deepseek_v41 import compile_policy
from sglang_tpu.models.deepseek_v41.engram_host import _MM_PAD_SHIFT_VALUE

register_tpu_ci(est_time=5, suite="stage-a-test-tpu-unit", chips=1)

_VOCAB, _HIDDEN, _PAD = 16, 4, 3
# A real id, a negative pad id and an MM-shifted id (both map to the pad id).
_IDS = [5, -1, _MM_PAD_SHIFT_VALUE + 2, 7, 0, 15]
_SAFE_IDS = [5, _PAD, _PAD, 7, 0, 15]


class _Recorder:
    """A region that defers whenever enabled (TorchTPU's role), recording each
    region and every embedding lookup made while one is open."""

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


def _policy(recorder):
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
    # EMBED_ROWS off: __init__ sets these (7d2e79074e reads them before each forward).
    policy._embed_rows_pending = False
    policy._embed_rows_max_tokens = 0
    return policy, table


def _prepare(mode, *, enabled, embeds_outside_graph=True, region=None):
    recorder = _Recorder()
    policy, table = _policy(recorder)
    policy._embeds_outside_graph = embeds_outside_graph
    forward_batch = SimpleNamespace(
        input_ids=torch.tensor(_IDS),
        input_embeds=None,
        mm_inputs=None,
        forward_mode=mode,
    )
    with (
        tpu_envs.SGLANG_TPU_DSV41_FUSED_ID_CLAMP.override(enabled),
        patch.object(DecoderTpuCompilePolicy, "prepare_forward_batch"),
        patch.object(compile_policy, "fused_eager_ops", region or recorder.region),
        patch.object(
            compile_policy, "submit", lambda t: recorder.submitted.append(tuple(t))
        ),
    ):
        policy.prepare_forward_batch(forward_batch)
    return recorder, forward_batch, table(torch.tensor(_SAFE_IDS))


@pytest.mark.parametrize(
    "mode",
    [
        ForwardMode.TARGET_VERIFY,
        ForwardMode.DECODE,
        ForwardMode.IDLE,
        ForwardMode.DRAFT_EXTEND_V2,
    ],
)
def test_fixed_token_modes_fuse_the_clamp_but_not_the_gather(mode):
    # The embedding gather must stay its own program: compiled into a larger
    # program under attention DP, that BF16 gather has returned wrong rows.
    off, off_batch, want = _prepare(mode, enabled=False)
    on, on_batch, _ = _prepare(mode, enabled=True)

    assert (off.regions, off.submitted) == ([False], [])
    assert on.regions == [True]
    assert len(on.submitted) == 1
    assert torch.equal(on.submitted[0][0], torch.tensor(_SAFE_IDS))
    assert on.gathers_in_region == 0
    assert torch.equal(off_batch.input_embeds, want)
    assert torch.equal(on_batch.input_embeds, want)


def test_extend_keeps_per_op_programs():
    # An extend's token count varies per batch: one fused program per length.
    recorder, forward_batch, want = _prepare(ForwardMode.EXTEND, enabled=True)

    assert (recorder.regions, recorder.submitted) == ([False], [])
    assert torch.equal(forward_batch.input_embeds, want)


def test_no_region_without_outside_graph_embedding():
    # Attention DP 1: the graph embeds.
    recorder, forward_batch, _ = _prepare(
        ForwardMode.TARGET_VERIFY, enabled=True, embeds_outside_graph=False
    )

    assert (recorder.regions, recorder.submitted) == ([], [])
    assert forward_batch.input_embeds is None


def test_engagement_line_names_a_region_that_did_not_defer(caplog):
    # A recipe whose global eager mode already defers gets no fused program from
    # the region: the line must say so, not report the env alone.
    compile_policy._ID_CLAMP_LOGGED.clear()

    @contextlib.contextmanager
    def already_deferring(enabled=True):
        yield False

    with caplog.at_level("INFO", logger=compile_policy.logger.name):
        _prepare(ForwardMode.TARGET_VERIFY, enabled=True)
        _prepare(ForwardMode.TARGET_VERIFY, enabled=True, region=already_deferring)
        _prepare(ForwardMode.EXTEND, enabled=True)
        _prepare(ForwardMode.TARGET_VERIFY, enabled=False)

    lines = [
        r.getMessage()
        for r in caplog.records
        if "site=fused_id_clamp" in r.getMessage()
    ]
    assert lines == [
        "[dsv41] site=fused_id_clamp rows=6 used=True",
        "[dsv41] site=fused_id_clamp rows=6 used=False why=no_defer",
    ]


if __name__ == "__main__":
    import sys

    import pytest

    sys.exit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))
