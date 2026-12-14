"""SGLANG_TPU_DSV41_ENGRAM_HBM_DEVICE_HISTORY: the Engram history lives on the
device only, and every step's hash ids equal hash_on_host of the windows the
requests' own token lists give, bit for bit (-1 for padding), across decode,
equal-block and ragged verify, extend, chunked prefill, mixed, prefix hits
mid-sequence, sequence start, image and multimodal-pad tokens, verify commits,
retract re-admission, PD prebuilt rows and padded / idle DP rows.

Runs the device ops on JAX's CPU backend."""

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch

from sglang.srt.model_executor.model_runner_components.ngram_embedding_manager import (
    NgramEmbeddingManager,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang_tpu.models.deepseek_v41 import engram_host, hooks
from sglang_tpu.models.deepseek_v41.engram_host import (
    _MM_PAD_SHIFT_VALUE,
    capture_inputs,
    hash_on_host,
)

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

NGRAM = 3
IMAGE = 7
MM = _MM_PAD_SHIFT_VALUE + 5
NUM_COLS = 4


@pytest.fixture(autouse=True)
def _clear_device_histories():
    """Each test registers hashers in the module-global registry; empty it afterwards
    so later test files see the default (no device history) path."""
    yield
    engram_host._DEVICE_HISTORIES.clear()


def _tables():
    return dict(
        token_map=np.asarray([3, 1, 6, 0, 2, 5, 4, 7], dtype=np.int64),
        multipliers=np.asarray(
            [[100000000000000003, 13, 31], [7, 99999999999999999, 19]],
            dtype=np.int64,
        ),
        primes=np.asarray([[[11, 13], [17, 19]], [[23, 29], [31, 37]]]),
        offsets=np.asarray([[0, 11, 24, 41], [0, 23, 52, 83]]),
        pad_id=3,
    )


def _hasher(num_req_slots=8):
    from sglang.srt.layers.engram import EngramHasher

    tables = _tables()
    hasher = EngramHasher.__new__(EngramHasher)
    torch.nn.Module.__init__(hasher)
    hasher.max_ngram_size = NGRAM
    hasher.pad_id = tables["pad_id"]
    hasher.image_token_id = IMAGE
    for k in ("token_map", "multipliers", "primes", "offsets"):
        hasher.register_buffer(k, torch.as_tensor(tables[k], dtype=torch.int64))
    hasher.history = None
    hasher.init_history(num_req_slots=num_req_slots, device="cpu")
    return hasher


def _mode(kind):
    return SimpleNamespace(
        is_decode=lambda: kind == "decode",
        is_target_verify=lambda: kind == "verify",
        is_extend=lambda: kind in ("extend", "mixed"),
        is_extend_without_speculative=lambda: kind in ("extend", "mixed"),
        is_idle=lambda: kind == "idle",
        is_prebuilt=lambda: kind == "prebuilt",
    )


class _Req:
    """A request whose token list is everything the history has absorbed."""

    def __init__(self, tokens, slot):
        self.origin_input_ids = list(tokens)
        self.output_ids = []
        self.kv = SimpleNamespace(req_pool_idx=slot)

    @property
    def full_untruncated_fill_ids(self):
        return self.origin_input_ids + self.output_ids

    def __len__(self):
        return len(self.origin_input_ids) + len(self.output_ids)


def _want(reqs, starts, lens):
    """hash_on_host of the requests' own windows: the host path's ids."""
    return hash_on_host(
        capture_inputs(reqs, starts, lens, NGRAM).resolve(None),
        **_tables(),
        image_token_id=IMAGE,
    )


def _pad(values, size, fill=0):
    return torch.tensor(list(values) + [fill] * (size - len(values)))


class _Run:
    """One device-owned history driven through scheduler rows (the real core
    _prepare_engram_history behind the TPU hook), staged forwards and verify
    commits (the TPU deferred-commit hook)."""

    def __init__(self, async_upload=False, fused_casts=False):
        from sglang_tpu.envs import envs as tpu_envs

        self.hasher = _hasher()
        with (
            tpu_envs.SGLANG_TPU_DSV41_ENGRAM_HBM_DEVICE_HISTORY.override(True),
            tpu_envs.SGLANG_TPU_DSV41_ENGRAM_ASYNC_UPLOAD.override(async_upload),
            tpu_envs.SGLANG_TPU_DSV41_ENGRAM_FUSED_CASTS.override(fused_casts),
        ):
            engram_host._attach_device_history(
                self.hasher, [(0, None), (1, None)], frozenset({0, 1}), "cpu"
            )
        self.owner = engram_host.device_history(self.hasher)
        self.manager = SimpleNamespace(engram_hasher=self.hasher)
        # slot -> (request, token count) whose tail that slot's row must hold.
        self.live: dict[int, tuple[_Req, int]] = {}

    def schedule(self, kind, reqs, starts=None):
        batch = SimpleNamespace(
            forward_mode=_mode(kind),
            reqs=reqs,
            prefix_lens=starts,
            engram_history=None,
        )
        hooks.tpu_dsv41_flush_engram_before_prebuilt(
            NgramEmbeddingManager._prepare_engram_history, self.manager, batch
        )
        return batch.engram_history

    def check_ids(self, staged, want, num_tokens, live_rows=None):
        assert len(staged) == 2
        for layer in (0, 1):
            got = staged[layer].view(num_tokens, NUM_COLS).to(torch.int64)
            rows = range(want.shape[0]) if live_rows is None else live_rows
            assert torch.equal(got[list(rows)], want[:, layer])
            if live_rows is None:
                assert (got[want.shape[0] :] == -1).all()

    def check_history(self):
        """Every live slot holds its request's last n - 1 tokens: nothing padded
        or idle overwrote it."""
        history = self.owner.history
        assert history.device.type == "cpu" and history.dtype == torch.int32
        assert self.hasher.history is history
        for slot, (req, end) in self.live.items():
            ids = req.full_untruncated_fill_ids[:end][-(NGRAM - 1) :]
            want = torch.tensor(self.hasher.history_row(ids), dtype=torch.int32)
            assert torch.equal(history[slot], want), (slot, history[slot], want)

    def extend(
        self, reqs, starts, lens, *, pad_t, pad_b, scheduler_rows=True, kind="extend"
    ):
        rows = self.schedule(kind, reqs, starts)
        assert rows is None or rows.device.type == "cpu"
        ids, positions = [], []
        for req, s, n in zip(reqs, starts, lens, strict=True):
            ids += req.full_untruncated_fill_ids[s : s + n]
            positions += range(s, s + n)
        real = len(ids)
        fb = SimpleNamespace(
            forward_mode=_mode(kind),
            input_ids=_pad(ids, pad_t),
            positions=_pad(positions, pad_t),
            out_cache_loc=_pad(range(1, real + 1), pad_t),
            req_pool_indices=_pad([r.kv.req_pool_idx for r in reqs], pad_b),
            extend_start_loc=_pad(np.cumsum([0, *lens[:-1]]).tolist(), pad_b),
            extend_seq_lens=_pad(lens, pad_b),
            engram_history=rows if scheduler_rows else None,
        )
        staged = self.owner.stage(fb.input_ids, fb)
        self.check_ids(staged, _want(reqs, starts, lens), pad_t)
        for req, s, n in zip(reqs, starts, lens, strict=True):
            self.live[req.kv.req_pool_idx] = (req, s + n)
        return staged

    def decode(self, reqs, new_tokens, *, pad_b):
        for req, token in zip(reqs, new_tokens, strict=True):
            req.output_ids.append(token)
        bs = len(reqs)
        fb = SimpleNamespace(
            forward_mode=_mode("decode"),
            input_ids=_pad(new_tokens, pad_b),
            positions=_pad([len(r) - 1 for r in reqs], pad_b),
            out_cache_loc=_pad(range(1, bs + 1), pad_b),
            req_pool_indices=_pad([r.kv.req_pool_idx for r in reqs], pad_b),
        )
        staged = self.owner.stage(fb.input_ids, fb)
        self.check_ids(staged, _want(reqs, [len(r) - 1 for r in reqs], [1] * bs), pad_b)
        for req in reqs:
            self.live[req.kv.req_pool_idx] = (req, len(req))

    def verify(self, reqs, blocks, *, pad_b, ragged=False):
        """Hash the draft blocks after each request's tokens (equal width, or
        packed runs of their own widths when ``ragged``); commits nothing."""
        before = self.owner.history.clone()
        widths = [len(b) for b in blocks]
        block = max(widths)
        ids, positions, live_rows, starts = [], [], [], []
        for req, draft in zip(reqs, blocks, strict=True):
            width = len(draft) if ragged else block
            starts.append(len(ids))
            live_rows += range(len(ids), len(ids) + len(draft))
            ids += list(draft) + [0] * (width - len(draft))
            positions += range(len(req), len(req) + width)
        if ragged:
            num_tokens = len(ids) + 2  # graph padding after the last run
            indptr = torch.tensor(
                [*starts, len(ids)] + [len(ids)] * (pad_b - len(reqs))
            )
            layout = SimpleNamespace(qo_indptr_device=indptr, bs=pad_b)
        else:
            num_tokens = pad_b * block
            layout = None
        fb = SimpleNamespace(
            forward_mode=_mode("verify"),
            input_ids=_pad(ids, num_tokens),
            positions=_pad(positions, num_tokens),
            req_pool_indices=_pad([r.kv.req_pool_idx for r in reqs], pad_b),
            ragged_verify_layout=layout,
            spec_info=SimpleNamespace(draft_token_num=block),
        )
        staged = self.owner.stage(fb.input_ids, fb)
        drafted = []
        for req, draft in zip(reqs, blocks, strict=True):
            twin = _Req(req.full_untruncated_fill_ids + list(draft), None)
            drafted.append(twin)
        want = _want(drafted, [len(r) for r in reqs], widths)
        self.check_ids(staged, want, num_tokens, live_rows=live_rows)
        assert torch.equal(self.owner.history, before)

    def commit(self, reqs, blocks, accepted, *, pad_b):
        """The verify's commit through the TPU deferred-commit hook."""
        block = len(blocks[0])
        verify_ids = torch.zeros((pad_b, block), dtype=torch.int64)
        verify_ids[: len(reqs)] = torch.tensor(blocks)
        # Padded rows sit in slot 0 with commit length 0.
        hooks.tpu_dsv41_defer_engram_commit(
            lambda *a, **k: pytest.fail("core commit ran"),
            self.manager,
            verify_ids_2d=verify_ids,
            req_pool_indices=_pad([r.kv.req_pool_idx for r in reqs], pad_b),
            commit_lens=_pad(accepted, pad_b),
        )
        assert not engram_host.has_pending_engram_commits(self.hasher)
        for req, draft, n in zip(reqs, blocks, accepted, strict=True):
            req.output_ids += list(draft[:n])
            self.live[req.kv.req_pool_idx] = (req, len(req))


@pytest.mark.parametrize("async_upload", [False, True])
def test_device_history_steps_match_the_host_hash(async_upload):
    """Decode, verify (equal and ragged), commits, chunked prefill, mixed and
    extends after prefix hits hash bit-identically to hash_on_host; every live
    slot then holds its request's tail, though padded rows index live slot 0.
    Same with SGLANG_TPU_DSV41_ENGRAM_ASYNC_UPLOAD."""
    run = _Run(async_upload=async_upload)
    # Slot 0 is live: padded rows (slot 0, out_cache_loc 0) must leave it alone.
    a = _Req([1, 2, IMAGE, 4, 5, 6, 0, 2, 4], slot=0)
    b = _Req([3, MM, 5, 1, 2, 6], slot=3)
    # Chunked prefill: the first chunk starts the sequence (positions < n - 1).
    run.extend([a, b], [0, 0], [5, 2], pad_t=16, pad_b=4)
    run.check_history()
    # Next chunks from the history the first committed, then from scheduler rows.
    run.extend([a], [5], [2], pad_t=8, pad_b=4, scheduler_rows=False)
    run.extend([a, b], [7, 2], [2, 4], pad_t=8, pad_b=4)
    run.check_history()
    run.decode([a, b], [6, 5], pad_b=4)
    run.decode([a, b], [IMAGE, 2], pad_b=2)
    run.check_history()

    blocks = [[1, 4, 6, 2], [MM, 0, 5, 3]]
    run.verify([a, b], blocks, pad_b=4)
    run.commit([a, b], blocks, [3, 1], pad_b=4)
    run.check_history()
    # The next verify reads the commit (stream order); it applied once.
    engram_host.flush_engram_commits(run.hasher)
    run.check_history()
    blocks = [[2, 5, 1, 0], [6, 6, 1, 2]]
    run.verify([a, b], blocks, pad_b=2)
    run.commit([a, b], blocks, [4, 2], pad_b=2)
    run.verify([a, b], [[1, 2], [3, 4, 5]], pad_b=4, ragged=True)
    run.check_history()

    # Mixed: a new prompt chunk with the two decodes as one-token runs.
    c = _Req([5, 4, 3, 2, 1, 0, 6], slot=5)
    a.output_ids.append(4)
    b.output_ids.append(1)
    run.extend(
        [c, a, b],
        [0, len(a) - 1, len(b) - 1],
        [4, 1, 1],
        pad_t=8,
        pad_b=4,
        kind="mixed",
    )
    run.check_history()
    # A prefix hit mid-sequence on a slot whose row belongs to another request:
    # only the scheduler's rows give the right windows.
    d = _Req([2, 2, 6, IMAGE, 1, 3, 0, 5], slot=3)
    del run.live[3]
    run.extend([d], [4], [4], pad_t=8, pad_b=4)
    d1 = _Req([4, 0, 1, 2, 5], slot=6)
    run.extend([d1], [1], [4], pad_t=8, pad_b=4)  # prefix shorter than n - 1
    run.check_history()


@pytest.mark.parametrize("fused_casts", [False, True])
def test_fused_casts_one_region_per_staged_forward(fused_casts):
    """SGLANG_TPU_DSV41_ENGRAM_FUSED_CASTS: a staged forward casts its request
    slots, token ids and positions inside one fused_eager_ops region and submits
    the three int32 results; the ids still equal hash_on_host. Off, the region
    is entered disabled and nothing is submitted."""
    import contextlib

    from sglang_tpu.models.deepseek_v41 import engram_device_history

    regions, submitted = [], []

    @contextlib.contextmanager
    def region(enabled=True):
        regions.append(enabled)
        yield enabled

    run = _Run(fused_casts=fused_casts)
    a = _Req([1, 2, IMAGE, 4, 5, 6, 0, 2, 4], slot=0)
    b = _Req([3, MM, 5, 1, 2, 6], slot=3)
    # The CPU stand-in device never fuses (test_fused_casts_device_rule); take
    # the TPU branch here to drive the region.
    run.owner._can_fuse = lambda sources: True
    with (
        patch.object(engram_device_history, "fused_eager_ops", region),
        patch.object(
            engram_device_history, "submit", lambda ts: submitted.append(tuple(ts))
        ),
    ):
        run.extend([a, b], [0, 0], [5, 2], pad_t=16, pad_b=4)
        run.extend([a], [5], [2], pad_t=8, pad_b=4, scheduler_rows=False)
        run.extend([a, b], [7, 2], [2, 4], pad_t=8, pad_b=4)
        run.decode([a, b], [6, 5], pad_b=4)
        blocks = [[1, 4, 6, 2], [MM, 0, 5, 3]]
        run.verify([a, b], blocks, pad_b=4)
        run.commit([a, b], blocks, [3, 1], pad_b=4)
    run.check_history()
    assert len(regions) == 5 and all(r is fused_casts for r in regions)
    if not fused_casts:
        assert submitted == []
        return
    assert [len(ts) for ts in submitted] == [3] * 5
    assert all(t.dtype == torch.int32 for ts in submitted for t in ts)
    # The token ids are clamped before the narrowing, inside the region.
    verify_ids = submitted[4][1]
    assert int(verify_ids.max()) <= _MM_PAD_SHIFT_VALUE


def test_fused_casts_device_rule():
    """Fuse only when the owner is a TPU device and every source sits on that
    same device ('tpu' and 'tpu:0' alike): never on a CPU owner, a host source
    or another TPU index."""
    run = _Run(fused_casts=True)
    on = lambda d: SimpleNamespace(device=d)  # noqa: E731
    owner = run.owner
    assert not owner._can_fuse((on("cpu"),) * 3)  # CPU owner
    owner.device = "tpu:0"
    assert owner._can_fuse((on("tpu:0"), on("tpu"), on("tpu:0")))
    assert not owner._can_fuse((on("tpu:0"), on("cpu"), on("tpu:0")))
    assert not owner._can_fuse((on("tpu:1"), on("tpu:0"), on("tpu:0")))
    owner.device = "tpu"
    assert owner._can_fuse((on("tpu:0"),) * 3)


@pytest.mark.parametrize("async_upload", [False, True])
def test_async_upload_queues_the_scheduler_rows(async_upload):
    """SGLANG_TPU_DSV41_ENGRAM_ASYNC_UPLOAD: an extend's host scheduler rows
    (padded to the bucket, clamped, int32) reach the device through the
    non-blocking upload, not a blocking cpu.to(device); off, nothing is queued."""
    from sglang_tpu import host_upload
    from sglang_tpu.models.deepseek_v41 import engram_device_history

    run = _Run(async_upload=async_upload)
    a = _Req([1, 2, IMAGE, 4, 5, 6, 0, 2, 4], slot=0)
    b = _Req([3, MM, 5, 1, 2, 6], slot=3)
    run.extend([a, b], [0, 0], [5, 2], pad_t=16, pad_b=4)
    queued = []

    def spy(t, device):
        queued.append(t)
        return host_upload.upload(t, device)

    with patch.object(engram_device_history, "upload", spy):
        run.extend([a, b], [5, 2], [2, 4], pad_t=8, pad_b=4)
    run.check_history()
    if not async_upload:
        assert queued == []
        return
    want = torch.tensor(
        [
            run.hasher.history_row(a.full_untruncated_fill_ids[:5][-(NGRAM - 1) :]),
            run.hasher.history_row(b.full_untruncated_fill_ids[:2][-(NGRAM - 1) :]),
            [0] * (NGRAM - 1),
            [0] * (NGRAM - 1),
        ],
        dtype=torch.int32,
    )
    rows = [t for t in queued if t.dim() == 2]
    assert len(rows) == 1 and torch.equal(rows[0], want)
    assert all(t.dtype == torch.int32 for t in queued)


def test_retract_readmission_and_prebuilt_rebuild_the_rows():
    """A retracted request whose slot is reused hashes identically after
    re-admission in another slot (scheduler rows from its tokens); a PD prebuilt
    request's first decode reads the row the prebuilt write put on the device."""
    run = _Run()
    a = _Req([1, 2, 3, 4, 5, 6], slot=2)
    run.extend([a], [0], [6], pad_t=8, pad_b=2)
    run.decode([a], [0], pad_b=2)
    # Retract a; another request overwrites slot 2.
    del run.live[2]
    other = _Req([6, 6, 6, 6], slot=2)
    run.extend([other], [0], [4], pad_t=8, pad_b=2)
    # Re-admitted in slot 4 with 5 of its 7 tokens cached.
    a.kv.req_pool_idx = 4
    run.extend([a], [5], [2], pad_t=8, pad_b=2)
    run.decode([a, other], [2, 1], pad_b=2)
    run.check_history()

    # PD decode: prefill sampled token 4 after the prompt; the row before it.
    p = _Req([5, 1, MM, 2], slot=6)
    p.output_ids.append(4)
    assert run.schedule("prebuilt", [p]) is None
    p.output_ids.pop()
    run.live[6] = (p, len(p))
    run.check_history()
    run.decode([p, a], [4, 5], pad_b=4)
    run.check_history()


def test_idle_and_padded_rows_commit_only_to_the_pad_row():
    """An idle DP rank's dummy decode rows and dummy extend request (slot 0,
    out_cache_loc 0) and a raw IDLE batch hash to -1 and change no live slot."""
    run = _Run()
    a = _Req([1, 2, 3, 4], slot=0)
    run.extend([a], [0], [4], pad_t=8, pad_b=2)
    before = run.owner.history.clone()
    zeros = torch.zeros(4, dtype=torch.int64)
    dummy_decode = SimpleNamespace(
        forward_mode=_mode("decode"),
        input_ids=zeros,
        positions=zeros,
        out_cache_loc=zeros,
        req_pool_indices=zeros,
    )
    dummy_extend = SimpleNamespace(
        forward_mode=_mode("extend"),
        input_ids=torch.zeros(8, dtype=torch.int64),
        positions=torch.arange(8),
        out_cache_loc=torch.zeros(8, dtype=torch.int64),
        req_pool_indices=torch.zeros(1, dtype=torch.int64),
        extend_start_loc=torch.zeros(1, dtype=torch.int64),
        extend_seq_lens=torch.tensor([8]),
        engram_history=None,
    )
    idle = SimpleNamespace(forward_mode=_mode("idle"))
    for fb, tokens in ((dummy_decode, 4), (dummy_extend, 8), (idle, 8)):
        staged = run.owner.stage(torch.zeros(tokens, dtype=torch.int64), fb)
        assert all((words == -1).all() for words in staged)
        assert all(words.numel() == tokens * NUM_COLS for words in staged)
    changed = (run.owner.history != before).any(dim=1).nonzero().flatten().tolist()
    assert changed in ([], [run.hasher.pad_row])
    run.check_history()


def test_device_history_checks_and_default_off():
    """The mode needs ENGRAM_HBM=all and MAX_TOKENS at or above the largest
    bucket (checked when the compile policy installs); off, the coordinator
    keeps the host history and the host path."""
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.models.deepseek_v41 import engram_hbm
    from sglang_tpu.models.deepseek_v41.compile_policy import (
        DeepseekV4DecoderTpuCompilePolicy,
    )

    with pytest.raises(ValueError, match="ENGRAM_HBM=all"):
        engram_hbm.check_mode(mode="first", device_hash=True, device_history=True)
    engram_hbm.check_mode(mode="all", device_hash=True, device_history=True)
    engram_hbm.check_device_history(max_tokens=8192, largest_bucket=8192)
    policy = object.__new__(DeepseekV4DecoderTpuCompilePolicy)
    policy.t_bucketer = SimpleNamespace(max_val=8192)
    policy.b_bucketer = SimpleNamespace(max_val=64)
    policy._check_engram_device_history()  # off: no check
    with tpu_envs.SGLANG_TPU_DSV41_ENGRAM_HBM_DEVICE_HISTORY.override(True):
        with pytest.raises(ValueError, match="MAX_TOKENS=64 is below the largest"):
            policy._check_engram_device_history()
        with tpu_envs.SGLANG_TPU_DSV41_ENGRAM_HBM_MAX_TOKENS.override(8192):
            policy._check_engram_device_history()

    embeds = [(i, SimpleNamespace(_shared=True, tpu_hbm_op=None)) for i in (0, 1)]
    model = SimpleNamespace(
        model=SimpleNamespace(
            layers=[
                SimpleNamespace(engram=SimpleNamespace(layer_hash_index=i, embed=e))
                for i, e in embeds
            ]
        ),
        _tpu_host_engram_coordinator=None,
    )
    hasher = _hasher()
    with tpu_envs.SGLANG_TPU_DSV41_ENGRAM_HBM_DEVICE_HISTORY.override(True):
        with pytest.raises(ValueError, match="ENGRAM_HBM=all"):
            engram_host.get_or_create_coordinator(model, hasher, "cpu")
    assert engram_host.device_history(hasher) is None
    assert engram_host.get_or_create_coordinator(model, hasher, "cpu") is not None
    assert engram_host.device_history(hasher) is None


def test_shim_stages_device_ids_without_host_engram():
    """The forward shim stages the device history's ids for the graph and
    restores the batch after; no host Engram staging function runs."""
    from sglang_tpu.compilation.compiled_forward_shim import CompiledForwardShim
    from sglang_tpu.models.deepseek_v41.compile_policy import (
        DeepseekV4DecoderTpuCompilePolicy,
        _EngramCompiledForwardShim,
    )

    run = _Run()
    a = _Req([1, 2, 3, 4], slot=1)
    run.extend([a], [0], [4], pad_t=8, pad_b=2)
    a.output_ids.append(5)
    policy = object.__new__(DeepseekV4DecoderTpuCompilePolicy)
    policy._engram_hasher = run.hasher
    policy.model_runner = SimpleNamespace(
        model=SimpleNamespace(_tpu_host_engram_coordinator=object()), device="cpu"
    )
    shim = object.__new__(_EngramCompiledForwardShim)
    shim.policy = policy
    fb = SimpleNamespace(
        forward_mode=_mode("decode"),
        input_ids=torch.tensor([5, 0]),
        positions=torch.tensor([4, 0]),
        out_cache_loc=torch.tensor([9, 0]),
        req_pool_indices=torch.tensor([1, 0]),
        tpu_engram_local_ids=None,
        tpu_engram_staged=None,
    )
    seen = {}

    def graph(ids, pos, fbatch):
        seen["staged"] = fbatch.tpu_engram_staged
        seen["local"] = fbatch.tpu_engram_local_ids
        return "out"

    def orig_shim(s, fn, ids, pos, fbatch, *a, **kw):
        return fn(ids, pos, fbatch)

    def no_host(*a, **kw):
        raise AssertionError("host Engram staging ran")

    with (
        patch.object(CompiledForwardShim, "_forward", orig_shim),
        patch(
            "sglang_tpu.models.deepseek_v41.compile_policy._stage_host_engram", no_host
        ),
        patch.object(engram_host, "hash_on_host", no_host),
    ):
        assert shim._forward(graph, fb.input_ids, fb.positions, fb) == "out"
    want = _want([a], [4], [1])
    for layer in (0, 1):
        got = seen["staged"][layer].view(2, NUM_COLS).to(torch.int64)
        assert torch.equal(got[:1], want[:, layer]) and (got[1] == -1).all()
    assert seen["local"].shape == (2, 2, NUM_COLS)
    assert fb.tpu_engram_staged is None and fb.tpu_engram_local_ids is None


# A multimodal pad id (MM_PAD_SHIFT_VALUE + hash bits, up to 62 bits wide) whose
# low 32 bits are the ordinary token 3.
WIDE = (1 << 40) + 3


def test_wide_multimodal_ids_clamp_before_int32():
    """Wide multimodal pad ids entering as int64 (extend and decode input ids,
    verify commit ids) are image sentinels, not the vocabulary id their low 32
    bits spell: ids equal hash_on_host's and the history holds the clamped id."""
    assert WIDE >= _MM_PAD_SHIFT_VALUE and WIDE % (1 << 32) == 3
    run = _Run()
    a = _Req([1, 2, WIDE, 4, 5, 6], slot=2)
    run.extend([a], [0], [6], pad_t=8, pad_b=2)
    run.decode([a], [WIDE], pad_b=2)
    run.check_history()
    run.decode([a], [2], pad_b=2)
    blocks = [[WIDE, 6, 1, 0]]
    run.verify([a], blocks, pad_b=2)
    run.commit([a], blocks, [2], pad_b=2)
    run.check_history()
    run.decode([a], [4], pad_b=2)


def test_device_history_check_counts_verify_tokens():
    """A TARGET_VERIFY forward pads to the largest batch bucket times the verify
    width, which can exceed every token bucket: with MAX_TOKENS below it the
    install is refused (else its hash ids would be read as packed rows), and a
    forward above MAX_TOKENS is refused at staging."""
    from sglang_tpu.compilation.spec_decode_compile_policy import (
        BaseSpecDecodeCompilePolicyMixin,
    )
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.models.deepseek_v41.compile_policy import (
        DeepseekV4DecoderTpuCompilePolicy,
    )

    spec_cls = type(
        "SpecPolicy",
        (BaseSpecDecodeCompilePolicyMixin, DeepseekV4DecoderTpuCompilePolicy),
        {},
    )
    policies = []
    for cls in (DeepseekV4DecoderTpuCompilePolicy, spec_cls):
        policy = object.__new__(cls)
        policy.t_bucketer = SimpleNamespace(max_val=256)
        policy.b_bucketer = SimpleNamespace(max_val=64)
        policy.draft_token_num = 6
        policies.append(policy)
    plain, spec = policies
    with (
        tpu_envs.SGLANG_TPU_DSV41_ENGRAM_HBM_DEVICE_HISTORY.override(True),
        tpu_envs.SGLANG_TPU_DSV41_ENGRAM_HBM_MAX_TOKENS.override(256),
    ):
        plain._check_engram_device_history()
        with pytest.raises(ValueError, match="below the largest token bucket 384"):
            spec._check_engram_device_history()
        with tpu_envs.SGLANG_TPU_DSV41_ENGRAM_HBM_MAX_TOKENS.override(384):
            spec._check_engram_device_history()

        run = _Run()
        fb = SimpleNamespace(
            forward_mode=_mode("verify"),
            input_ids=torch.zeros(384, dtype=torch.int64),
            positions=torch.zeros(384, dtype=torch.int64),
            req_pool_indices=torch.zeros(64, dtype=torch.int64),
            ragged_verify_layout=None,
            spec_info=SimpleNamespace(draft_token_num=6),
        )
        with pytest.raises(RuntimeError, match="above"):
            run.owner.stage(fb.input_ids, fb)


def test_warmup_compiles_commit_and_row_writes_without_touching_history():
    """The device history compiles write_rows at every power-of-two admission
    size when it is built, and the block spec worker's warmup runs the verify
    commit at every batch bucket: no live slot changes (only the pad row is
    written), so no accepted verify or PD admission compiles while serving."""
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.experimental.speculative.base_spec_worker import TpuSpecWorker
    from sglang_tpu.experimental.speculative.block_spec_worker import (
        TpuBlockSpecWorker,
    )
    from sglang_tpu.models.deepseek_v41 import engram_device_history

    shapes = {"write": [], "commit": []}
    cpu_ops = engram_device_history._cpu_ops

    def spied_ops(**static):
        ops = cpu_ops(**static)
        for name in shapes:

            def spy(*args, _op=ops[name], _name=name):
                shapes[_name].append(tuple(args[1].shape))
                return _op(*args)

            ops[name] = spy
        return ops

    hasher = _hasher(num_req_slots=8)
    live = torch.arange(1, 1 + 8 * (NGRAM - 1), dtype=torch.int32).view(8, -1)
    hasher.history[:8] = live
    with (
        patch.object(engram_device_history, "_cpu_ops", spied_ops),
        tpu_envs.SGLANG_TPU_DSV41_ENGRAM_HBM_DEVICE_HISTORY.override(True),
    ):
        engram_host._attach_device_history(
            hasher, [(0, None), (1, None)], frozenset({0, 1}), "cpu"
        )
    owner = engram_host.device_history(hasher)
    assert shapes["write"] == [(1,), (2,), (4,), (8,)]
    assert torch.equal(owner.history[:8], live)

    worker = SimpleNamespace(
        target_worker=SimpleNamespace(
            model_runner=SimpleNamespace(
                ngram_embedding_manager=SimpleNamespace(engram_hasher=hasher)
            )
        ),
        _bucket_sizes=lambda: (1, 2, 4, 8),
        num_verify_rows=4,
        device=torch.device("cpu"),
        _sim_accept_compiled_enabled=lambda: False,
        _relay_pad=False,
        # SGLANG_TPU_DSV41_PACKED_RESULT_D2H: commit reads it; off here.
        _packed_result_d2h=False,
    )
    worker._warmup_accept = lambda bs, width: TpuSpecWorker._warmup_accept(
        worker, bs, width
    )
    TpuBlockSpecWorker._warmup_engram_commit_ids(worker)
    assert [s[0] for s in shapes["commit"]] == [1, 2, 4, 8]
    assert torch.equal(owner.history[:8], live)


def _commit_worker(hasher):
    """TpuBlockSpecWorker.commit's collaborators, with the draft KV write stubbed out
    and the ngram manager behind the TPU deferred-commit hook (as served)."""
    import contextlib

    manager = SimpleNamespace(engram_hasher=hasher)
    manager.update_after_verify = lambda **kw: hooks.tpu_dsv41_defer_engram_commit(
        lambda *a, **k: pytest.fail("core commit ran"), manager, **kw
    )
    from sglang_tpu.experimental.speculative.block_spec_worker import (
        TpuBlockSpecWorker,
    )

    fields = dict(
        _target_worker=SimpleNamespace(
            model_runner=SimpleNamespace(ngram_embedding_manager=manager)
        ),
        _draft_swa_candidates=lambda verify_input: None,
        _block_draft_worker=SimpleNamespace(
            draft_context=contextlib.nullcontext, write_draft_kv=lambda **kw: None
        ),
        # Warmup reads it (SGLANG_TPU_SPEC_SIM_ACCEPT_COMPILED); off here.
        _sim_accept_compiled_enabled=lambda: False,
        _relay_pad=False,
        # SGLANG_TPU_DSV41_PACKED_RESULT_D2H: commit reads it; off here.
        _packed_result_d2h=False,
    )
    # A worker without __init__: commit's own helpers resolve from the class,
    # its collaborators are the stubs above.
    worker = TpuBlockSpecWorker.__new__(TpuBlockSpecWorker)
    worker.__dict__.update(fields)
    return worker


def _device_owned_hasher():
    from sglang_tpu.envs import envs as tpu_envs

    hasher = _hasher(num_req_slots=8)
    hasher.history[:8] = torch.arange(1, 1 + 8 * (NGRAM - 1), dtype=torch.int32).view(
        8, -1
    )
    with tpu_envs.SGLANG_TPU_DSV41_ENGRAM_HBM_DEVICE_HISTORY.override(True):
        engram_host._attach_device_history(
            hasher, [(0, None), (1, None)], frozenset({0, 1}), "cpu"
        )
    return hasher


def test_compiled_tail_commit_matches_the_eager_commit_over_steps():
    """SGLANG_TPU_SPEC_COMPILED_TAIL: commit() feeds the device-owned history from one
    compiled ids/int32 program; over consecutive verify commits (padded slot-0 rows,
    -1 tails, multimodal pad ids) the history stays byte-identical to the eager
    committed_verify_ids -> deferred-commit-hook path."""
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.experimental.speculative.block_spec_worker import (
        TpuBlockSpecWorker,
    )
    from sglang_tpu.experimental.speculative.spec_types import SpecState

    rng = np.random.default_rng(0)
    eager_h, compiled_h = _device_owned_hasher(), _device_owned_hasher()
    eager_w, compiled_w = _commit_worker(eager_h), _commit_worker(compiled_h)
    n, pbs = 4, 4
    for step in range(6):
        live = 3 if step % 2 else 2  # padded rows: slot 0, commit length 0
        slots = torch.tensor([2, 5, 7][:live] + [0] * (pbs - live), dtype=torch.int64)
        accepted = rng.integers(0, n + 1, size=live)
        accepted[0] = 1  # commit length 2: the wide id below stays in the n - 1 history
        accept_tokens = torch.full((pbs, n + 1), -1, dtype=torch.int64)
        for i, k in enumerate(accepted):
            accept_tokens[i, : k + 1] = torch.as_tensor(rng.integers(0, 8, size=k + 1))
        # A wide multimodal pad id (low 32 bits spell id 3): clamped before the int32 cast.
        accept_tokens[0, 0] = WIDE
        bonus = torch.as_tensor(rng.integers(0, 8, size=pbs), dtype=torch.int64)
        lens = torch.tensor(
            [k + 1 for k in accepted] + [0] * (pbs - live), dtype=torch.int32
        )
        args = dict(
            batch=None,
            state=SpecState(
                bonus_tokens=bonus,
                seq_lens=torch.zeros(pbs, dtype=torch.int64),
                req_pool_indices=slots,
            ),
            rows=SimpleNamespace(
                cache_locs=torch.zeros(pbs * (n + 1), dtype=torch.int64),
                flat_positions=None,
                flat_cache_locs=None,
            ),
            verify_input=None,
            logits_output=SimpleNamespace(hidden_states=torch.zeros(pbs * (n + 1), 2)),
            accept=SimpleNamespace(
                accept_tokens=accept_tokens,
                accept_lens=lens,
                bonus_tokens=bonus,
                next_seq_lens=torch.zeros(pbs, dtype=torch.int64),
            ),
        )
        TpuBlockSpecWorker.commit(eager_w, **args)
        with tpu_envs.SGLANG_TPU_SPEC_COMPILED_TAIL.override(True):
            TpuBlockSpecWorker.commit(compiled_w, **args)
        eager, compiled = (
            engram_host.device_history(h).history for h in (eager_h, compiled_h)
        )
        assert compiled.dtype == eager.dtype == torch.int32
        assert torch.equal(compiled, eager), step
    assert not torch.equal(
        eager, _device_owned_hasher().history
    )  # the commits did write


def test_compiled_tail_flag_cached_at_worker_init_wins_over_the_env():
    """The block worker reads SGLANG_TPU_SPEC_COMPILED_TAIL once at init
    (_compiled_tail_flag); commit and warmup use that value, not the env (which is
    fixed per process in serving): set opposite to the env, the cached flag decides."""
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.experimental.speculative.base_spec_worker import TpuSpecWorker
    from sglang_tpu.experimental.speculative.block_spec_worker import (
        TpuBlockSpecWorker,
        _compiled_tail_engram_owner,
    )
    from sglang_tpu.models.deepseek_v41 import engram_device_history

    hasher = _device_owned_hasher()
    with tpu_envs.SGLANG_TPU_SPEC_COMPILED_TAIL.override(True):
        assert _compiled_tail_engram_owner(hasher, False) is None
        assert _compiled_tail_engram_owner(None, True) is None
    with tpu_envs.SGLANG_TPU_SPEC_COMPILED_TAIL.override(False):
        assert _compiled_tail_engram_owner(hasher, True) is not None
        assert _compiled_tail_engram_owner(hasher) is None  # None reads the env
    for enabled in (False, True):
        hasher = _device_owned_hasher()
        worker = _commit_worker(hasher)
        worker._compiled_tail_flag = enabled
        worker._bucket_sizes = lambda: (1, 2)
        worker.num_verify_rows = 4
        worker.device = torch.device("cpu")
        worker._warmup_accept = lambda bs, width, w=worker: (
            TpuSpecWorker._warmup_accept(w, bs, width)
        )
        calls = []
        real = engram_device_history.commit_inputs_int32
        with (
            patch.object(
                engram_device_history,
                "commit_inputs_int32",
                lambda *a: calls.append(tuple(a[1].shape)) or real(*a),
            ),
            tpu_envs.SGLANG_TPU_SPEC_COMPILED_TAIL.override(not enabled),
        ):
            TpuBlockSpecWorker._warmup_engram_commit_ids(worker)
        assert calls == ([(1, 4), (2, 4)] if enabled else [])


def test_compiled_tail_warmup_takes_the_compiled_commit_at_every_bucket():
    """With the env on, the block worker's Engram commit warmup runs the compiled
    commit inputs (then the commit op) at every batch bucket and leaves every live
    slot alone; off, it runs the eager path (no compiled region)."""
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.experimental.speculative.base_spec_worker import TpuSpecWorker
    from sglang_tpu.experimental.speculative.block_spec_worker import (
        TpuBlockSpecWorker,
    )
    from sglang_tpu.models.deepseek_v41 import engram_device_history

    for enabled in (False, True):
        hasher = _device_owned_hasher()
        live = hasher.history[:8].clone()
        worker = _commit_worker(hasher)
        worker._bucket_sizes = lambda: (1, 2, 4)
        worker.num_verify_rows = 4
        worker.device = torch.device("cpu")
        worker._warmup_accept = lambda bs, width, w=worker: (
            TpuSpecWorker._warmup_accept(w, bs, width)
        )
        calls = []
        real = engram_device_history.commit_inputs_int32
        with (
            patch.object(
                engram_device_history,
                "commit_inputs_int32",
                lambda *a: calls.append(tuple(a[1].shape)) or real(*a),
            ),
            tpu_envs.SGLANG_TPU_SPEC_COMPILED_TAIL.override(enabled),
        ):
            TpuBlockSpecWorker._warmup_engram_commit_ids(worker)
        assert calls == ([(1, 4), (2, 4), (4, 4)] if enabled else [])
        assert torch.equal(engram_host.device_history(hasher).history[:8], live)


if __name__ == "__main__":
    import sys

    import pytest

    sys.exit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))
