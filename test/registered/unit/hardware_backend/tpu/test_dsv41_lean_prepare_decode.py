"""SGLANG_TPU_DSV41_LEAN_PREPARE_DECODE (experimental/speculative/draft_info.py):
TpuSpecWorker decode prep from Python ints.

Through the plugin's decode-prep hook (hooks/experimental_spec.prepare_spec_decode,
the path ScheduleBatch.prepare_for_decode takes for a TpuSpecWorker batch) into the
real HostPaddedDraftInput.prepare_for_decode, with the env off and on, on twin
batches: every field it sets (batch.seq_lens_cpu / seq_lens_sum, the draft input's
KV lens, verify window candidates, committed lens, pool indices, window rows,
committed flag; each request's KV allocation and decode index) is identical in
value, dtype, shape and contiguity, the candidates never alias the req_to_token
pool, and failures (window out of the table, unreserved KV) raise the same error.
"""

from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.test.ci.ci_register import register_tpu_ci  # noqa: E402
from sglang_tpu.envs import envs as tpu_envs  # noqa: E402
from sglang_tpu.experimental.speculative import draft_info as di  # noqa: E402
from sglang_tpu.experimental.speculative.block_info import (  # noqa: E402
    HostPaddedBlockDraftInput,
)
from sglang_tpu.hooks import experimental_spec  # noqa: E402

register_tpu_ci(est_time=10, suite="stage-a-test-tpu-unit", chips=1)

W = 6  # DSpark verify rows (gamma 5 + bonus)
PAGE = 256


def _batch(
    bs,
    *,
    committed=None,
    allocated=None,
    cols=4096,
    rows=16,
    overlap=True,
    pool_dtype=torch.int32,
):
    committed = committed or [700 + 37 * i for i in range(bs)]
    allocated = allocated or [(c + 2 * W + PAGE - 1) // PAGE * PAGE for c in committed]
    reqs = [
        SimpleNamespace(
            kv=SimpleNamespace(kv_committed_len=c, kv_allocated_len=a),
            decode_batch_idx=3,
            lora_id=None,
        )
        for c, a in zip(committed, allocated)
    ]
    pool = torch.arange(rows * cols, dtype=pool_dtype).reshape(rows, cols)
    return SimpleNamespace(
        reqs=reqs,
        batch_size=lambda: bs,
        req_to_token_pool=SimpleNamespace(host_resident=True, req_to_token=pool),
        maybe_evict_swa=lambda: None,
        sampling_info=SimpleNamespace(
            penalizer_orchestrator=SimpleNamespace(is_required=False)
        ),
        token_to_kv_pool_allocator=SimpleNamespace(page_size=PAGE),
        req_pool_indices_cpu=torch.arange(2, 2 + bs, dtype=torch.int64),
        req_pool_indices=torch.arange(2, 2 + bs, dtype=torch.int64),
        enable_overlap=overlap,
        return_logprob=False,
        has_grammar=False,
        seq_lens_cpu=None,
        seq_lens_sum=None,
        device="cpu",
        tree_cache=None,
        spec_algorithm=SimpleNamespace(is_dflash_family=lambda: False),
    )


def _run(batch, lean, needs_locs=True):
    info = HostPaddedBlockDraftInput(
        bonus_tokens=torch.zeros(batch.batch_size(), dtype=torch.int64),
        new_seq_lens=torch.zeros(batch.batch_size(), dtype=torch.int64),
    )
    info.needs_verify_cache_locs = needs_locs
    batch.spec_info = info
    allocs = []
    with (
        tpu_envs.SGLANG_TPU_DSV41_LEAN_PREPARE_DECODE.override(lean),
        mock.patch.object(di, "max_speculative_num_draft_tokens", lambda: W),
        mock.patch.object(
            di, "get_spec", lambda: SimpleNamespace(speculative_draft_window_size=None)
        ),
        mock.patch.object(
            di, "allocate_and_assign_decode_cache", lambda **kw: allocs.append(kw)
        ),
        mock.patch.object(experimental_spec, "uses_host_batch", lambda b: True),
    ):
        experimental_spec.prepare_spec_decode(lambda b: pytest.fail("core path"), batch)
    return info, allocs


def _state(batch, info, allocs):
    tensors = dict(
        seq_lens_cpu=batch.seq_lens_cpu,
        nxt_kv_lens_cpu=info.nxt_kv_lens_cpu,
        candidates=info.tpu_verify_cache_candidates,
        committed=info.tpu_committed_lens,
        pool_indices=info.tpu_req_pool_indices,
    )
    out = {
        k: None
        if t is None
        else (t.tolist(), t.dtype, tuple(t.shape), t.is_contiguous())
        for k, t in tensors.items()
    }
    out.update(
        seq_lens_sum=(batch.seq_lens_sum, type(batch.seq_lens_sum)),
        nxt_kv_lens_sum=(info.nxt_kv_lens_sum, type(info.nxt_kv_lens_sum)),
        rows=info.tpu_verify_window_rows,
        committed_flag=info.tpu_host_seq_lens_is_committed,
        reqs=[(r.kv.kv_allocated_len, r.decode_batch_idx) for r in batch.reqs],
        allocs=[
            {
                k: (v.tolist() if isinstance(v, torch.Tensor) else v)
                for k, v in kw.items()
                if k not in ("tree_cache", "req_to_token_pool")
            }
            for kw in allocs
        ],
    )
    return out


def _both(make, **kw):
    a, b = make(), make()
    off = _state(a, *_run(a, False, **kw))
    on_info, on_allocs = _run(b, True, **kw)
    return off, _state(b, on_info, on_allocs), b, on_info


@pytest.mark.parametrize("bs", [1, 2, 4, 8])
@pytest.mark.parametrize("pool_dtype", [torch.int32, torch.int64])
def test_same_fields_as_stock(bs, pool_dtype):
    off, on, batch, info = _both(lambda: _batch(bs, pool_dtype=pool_dtype))
    assert on == off
    cand = info.tpu_verify_cache_candidates
    assert cand.untyped_storage().data_ptr() != (
        batch.req_to_token_pool.req_to_token.untyped_storage().data_ptr()
    )
    pool = batch.req_to_token_pool.req_to_token
    before = cand.clone()
    pool.add_(1)  # a later pool write must not reach the planned window
    assert torch.equal(cand, before)


def test_allocation_step_same_as_stock():
    # Committed lengths at a page edge: the reservation needs new slots.
    committed = [PAGE - 3, 2 * PAGE - 1, 5]
    allocated = [PAGE, 2 * PAGE, PAGE]
    off, on, _, _ = _both(lambda: _batch(3, committed=committed, allocated=allocated))
    assert on == off
    assert on["allocs"] and on["allocs"][0]["num_needed_tokens"] > 0


def test_ineligible_window_and_no_cache_locs_same_as_stock():
    off, on, _, info = _both(lambda: _batch(2, overlap=False))
    assert on == off and info.tpu_verify_cache_candidates is None
    off, on, _, info = _both(lambda: _batch(2), needs_locs=False)
    assert on == off and info.tpu_verify_cache_candidates is None


def test_window_past_the_table_raises_like_stock():
    # The slice would clip silently; the lean path falls back to the gather,
    # which raises exactly as before.
    make = lambda: _batch(1, committed=[4090], allocated=[4352], cols=4096)  # noqa: E731
    errors = []
    for lean in (False, True):
        with pytest.raises(IndexError) as exc:
            _run(make(), lean)
        errors.append(str(exc.value))
    assert errors[0] == errors[1]


def test_unreserved_kv_asserts_like_stock():
    make = lambda: _batch(1, committed=[700], allocated=[705])  # noqa: E731
    for lean in (False, True):
        b = make()
        # Skip the reservation (it would raise the allocation) to reach the check.
        with (
            mock.patch.object(
                di,
                "page_aligned_decode_alloc_lens",
                lambda reqs, **k: ([705], [705], 0),
            ),
            pytest.raises(AssertionError, match="two windows of reserved KV"),
        ):
            _run(b, lean)


def test_engagement_line(caplog, monkeypatch):
    import logging

    monkeypatch.setattr(di, "_logged", set())
    caplog.set_level(logging.INFO, logger=di.__name__)
    _run(_batch(1), True)
    _run(_batch(1), False)
    assert (
        "[dsv41] site=lean_prepare_decode used=True why=python_ints_and_row_slices"
        in caplog.text
    )
    assert "[dsv41] site=lean_prepare_decode used=False why=env_off" in caplog.text


def test_candidate_window_rows_guards_fall_back():
    """Empty, mismatched, negative-width or off-host inputs return None (original gather)."""
    import torch

    from sglang_tpu.experimental.speculative import draft_info as di

    table = torch.arange(40, dtype=torch.int32).reshape(4, 10)
    assert di._candidate_window_rows(table, [], [], 4) is None
    assert di._candidate_window_rows(table, [0, 1], [0], 4) is None
    assert di._candidate_window_rows(table, [0], [0], -1) is None
    meta = torch.empty(4, 10, dtype=torch.int32, device="meta")
    assert di._candidate_window_rows(meta, [0], [0], 4) is None
    out = di._candidate_window_rows(table, [1], [2], 4)
    assert out.dtype == torch.int64 and out.tolist() == [[12, 13, 14, 15]]


if __name__ == "__main__":
    import sys

    import pytest

    sys.exit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))
