# SPDX-License-Identifier: Apache-2.0
"""CPU tests for DSV4.1 host Engram overlap, double-buffered DMA, prefetch, and hooks."""

import functools
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch

from sglang.srt.layers.engram import compute_engram_hash_ids
from sglang.test.ci.ci_register import register_cpu_ci
from sglang_tpu.compilation.pending_call import PendingCall
from sglang_tpu.models.deepseek_v41 import engram_host, hooks
from sglang_tpu.models.deepseek_v41.engram_host import (
    _MM_PAD_SHIFT_VALUE,
    HostEngramCoordinator,
    HostEngramInputs,
    PendingTokens,
    PreparedEngramUpload,
    capture_inputs,
    hash_on_host,
    pack_rows,
)

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

NGRAM = 3


def _reference_capture(
    requests,
    starts: list[int],
    lengths: list[int],
    ngram: int,
    pending: PendingTokens | None = None,
) -> HostEngramInputs:
    """Blocking reference for token windows and positions."""
    windows, all_positions = [], []
    shifts = np.arange(ngram, dtype=np.int64)
    for req, start, length in zip(requests, starts, lengths, strict=True):
        if start < 0 or length < 0:
            raise ValueError("Engram chunk start and length must be non-negative")
        if not length:
            continue
        stop = start + length
        lo = max(0, start - ngram + 1)
        prompt, output = req.origin_input_ids, req.output_ids
        prompt_len = len(prompt)
        known_end = prompt_len + len(output)
        source = list(prompt[lo : min(stop, prompt_len)])
        if stop > prompt_len:
            source.extend(output[max(0, lo - prompt_len) : stop - prompt_len])
        for position in range(max(lo, known_end), stop):
            if pending is None:
                raise RuntimeError(
                    f"Engram input token at position {position} is not available on host"
                )
            source.append(pending.read(req, position))
        positions = np.arange(start, stop, dtype=np.int64)
        past = positions[:, None] - shifts
        indices = np.maximum(past - lo, 0)
        windows.append(np.asarray(source, dtype=np.int64)[indices])
        all_positions.append(positions)
    return HostEngramInputs(
        tokens=(
            np.concatenate(windows) if windows else np.empty((0, ngram), dtype=np.int64)
        ),
        positions=(
            np.concatenate(all_positions)
            if all_positions
            else np.empty(0, dtype=np.int64)
        ),
    )


def _request(prompt, output=(), *, beam_group=None, req_pool_idx=None):
    return SimpleNamespace(
        origin_input_ids=list(prompt),
        output_ids=list(output),
        beam_group=beam_group,
        kv=SimpleNamespace(req_pool_idx=req_pool_idx),
    )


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


def _result(tokens):
    """A sampled result whose token copy completes at synchronize()."""
    result = SimpleNamespace(next_token_ids=None)
    event = Mock()

    def complete():
        result.next_token_ids = torch.tensor(tokens)

    event.synchronize.side_effect = complete
    result.copy_done = event
    return result, event


def test_capture_defers_in_flight_token_and_matches_blocking_capture():
    rng = np.random.default_rng(0)
    tables = _tables()
    torch_tables = {k: torch.as_tensor(v) for k, v in tables.items() if k != "pad_id"}
    for _ in range(200):
        reqs, starts, lengths, pend_reqs, pend_pos, sampled = [], [], [], [], [], []
        for _ in range(int(rng.integers(1, 6))):
            prompt = rng.integers(0, 8, int(rng.integers(1, 7))).tolist()
            output = rng.integers(0, 8, int(rng.integers(0, 4))).tolist()
            req = _request(prompt, output)
            known = len(prompt) + len(output)
            if rng.random() < 0.7:  # decode: one token still in flight
                pend_reqs.append(req)
                pend_pos.append(known)
                sampled.append(int(rng.integers(0, 8)))
                starts.append(known)
                lengths.append(1)
            else:  # prefill chunk inside the known tokens
                start = int(rng.integers(0, known))
                starts.append(start)
                lengths.append(int(rng.integers(0, known - start + 1)))
            reqs.append(req)
        order = rng.permutation(len(reqs))
        reqs = [reqs[i] for i in order]
        starts = [starts[i] for i in order]
        lengths = [lengths[i] for i in order]
        result, event = _result(sampled)
        pending = PendingTokens(pend_reqs, pend_pos, result)
        deferred = capture_inputs(reqs, starts, lengths, NGRAM, pending)
        event.synchronize.assert_not_called()
        had_holes = bool(deferred.holes)
        resolved = deferred.resolve(pending)
        assert event.synchronize.call_count == int(had_holes)
        result2, _ = _result(sampled)
        stock = _reference_capture(
            reqs, starts, lengths, NGRAM, PendingTokens(pend_reqs, pend_pos, result2)
        )
        np.testing.assert_array_equal(resolved.tokens, stock.tokens)
        np.testing.assert_array_equal(resolved.positions, stock.positions)
        host_hashed = hash_on_host(resolved, **tables)
        assert torch.equal(host_hashed, hash_on_host(stock, **tables))
        # Verify exact agreement with core torch compute_engram_hash_ids.
        if len(resolved.positions):
            blocked = torch.as_tensor(resolved.positions)[:, None] < torch.arange(NGRAM)
            core_hashed = compute_engram_hash_ids(
                torch.as_tensor(resolved.tokens),
                blocked,
                tables["pad_id"],
                torch_tables["token_map"],
                torch_tables["multipliers"],
                torch_tables["primes"],
                torch_tables["offsets"],
            )
            assert torch.equal(host_hashed, core_hashed)


def test_capture_rejects_missing_token_like_blocking_capture():
    req = _request([1, 2], [3])
    with pytest.raises(RuntimeError, match="not available on host"):
        capture_inputs([req], [3], [1], NGRAM, None)
    with pytest.raises(ValueError, match="non-negative"):
        capture_inputs([req], [-1], [1], NGRAM, None)
    result, _ = _result([5])
    pending = PendingTokens([_request([1])], [1], result)
    deferred = capture_inputs([req], [3], [1], NGRAM, pending)
    with pytest.raises(RuntimeError, match="not available on host"):
        deferred.resolve(pending)


def _table(rows, dim=128, seed=1, mxfp4=False):
    gen = torch.Generator().manual_seed(seed)
    if mxfp4:
        # E2M1 pairs [rows, dim / 2] uint8; every nibble, so -0.0 and 6.0 occur.
        weight = torch.randint(
            0, 256, (rows, dim // 2), dtype=torch.uint8, generator=gen
        )
        scale = torch.randint(
            100, 140, (rows, dim // 32), dtype=torch.uint8, generator=gen
        )
        return weight, scale.view(torch.float8_e8m0fnu)
    weight = torch.randint(0, 127, (rows, dim), dtype=torch.uint8, generator=gen)
    scale = torch.randint(100, 140, (rows, dim // 32), dtype=torch.uint8, generator=gen)
    return weight.view(torch.float8_e4m3fn), scale.view(torch.float8_e8m0fnu)


def _coordinator(
    *,
    image_token_id=None,
    batch_transfer_mod=None,
    layout_mod=None,
    sync_fn=None,
    embeddings=None,
    hbm_layers=frozenset(),
    mxfp4=False,
):
    tables = _tables()
    hasher = SimpleNamespace(
        max_ngram_size=NGRAM,
        **{k: torch.as_tensor(v) for k, v in tables.items() if k != "pad_id"},
        pad_id=tables["pad_id"],
        image_token_id=image_token_id,
        history=None,
    )
    if embeddings is None:
        embeddings = []
        for layer in (0, 1):
            weight, scale = _table(rows=130, seed=layer + 3, mxfp4=mxfp4)
            embeddings.append(
                (
                    layer,
                    SimpleNamespace(
                        weight=weight,
                        scale=scale,
                        dim=128,
                        mxfp4=mxfp4,
                        row_start=0,
                        _shared=True,
                        host_table=SimpleNamespace(layout="shared"),
                        tpu_hash_index=layer,
                        tpu_hbm_op=None,
                    ),
                )
            )
    return (
        HostEngramCoordinator(
            hasher,
            embeddings,
            "cpu",
            batch_transfer_mod=batch_transfer_mod,
            layout_mod=layout_mod,
            sync_fn=sync_fn,
            hbm_layers=hbm_layers,
        ),
        embeddings,
        hasher,
    )


def _batch(
    requests,
    *,
    decode=False,
    idle=False,
    starts=None,
    lengths=None,
    spec_none=True,
    req_pool_indices_cpu=None,
    seq_lens_cpu=None,
):
    mode = SimpleNamespace(
        is_decode=lambda: decode,
        is_extend_without_speculative=lambda: not decode and not idle,
        is_extend=lambda: not decode and not idle,
        is_target_verify=lambda: False,
        is_idle=lambda: idle,
    )
    if seq_lens_cpu is None and decode and starts is not None:
        seq_lens_cpu = torch.tensor([s + 1 for s in starts])
    return SimpleNamespace(
        reqs=requests,
        spec_algorithm=SimpleNamespace(is_none=lambda: spec_none),
        forward_mode=mode,
        prefix_lens=starts,
        extend_lens=lengths,
        seq_lens_cpu=seq_lens_cpu,
        req_pool_indices_cpu=req_pool_indices_cpu,
    )


def test_coordinator_decode_waits_at_first_stage_and_stages_reference_rows():
    coordinator, embeddings, _ = _coordinator()
    a, b = _request([1, 2, 3]), _request([4, 5])
    requests, positions = coordinator.prepare(
        _batch([a, b], starts=[0, 0], lengths=[3, 2])
    )
    result, event = _result([6, 7])
    coordinator.remember(requests, positions, result)
    coordinator.clear_step()
    coordinator.prepare(_batch([b, a], decode=True, starts=[2, 3]))
    event.synchronize.assert_not_called()
    assert coordinator.hashes is None
    staged, uploads, num_cols = coordinator.stage_all(4)
    assert num_cols == 4
    assert len(staged) == 2 and len(uploads) == 2
    event.synchronize.assert_called_once()
    staged_copies = [t.clone() for t in staged]
    coordinator.record_consumers(uploads, [torch.tensor([1])])
    coordinator.clear_step()
    assert coordinator.deferred is None and coordinator.hashes is None

    expected_result, _ = _result([6, 7])
    expected_inputs = _reference_capture(
        [b, a], [2, 3], [1, 1], NGRAM, PendingTokens([a, b], [3, 2], expected_result)
    )
    expected_hashes = hash_on_host(expected_inputs, **_tables())
    for (layer, embedding), rows in zip(embeddings, staged_copies, strict=True):
        expected = pack_rows(
            embedding.weight,
            embedding.scale,
            expected_hashes[:, layer],
            row_start=0,
            padded_tokens=4,
        )
        assert torch.equal(rows, expected)


def test_prefill_hashes_at_prepare_and_rejects_oversized_step():
    coordinator, _, _ = _coordinator()
    req = _request([1, 2, 3, 4])
    coordinator.prepare(_batch([req], starts=[0], lengths=[4]))
    assert coordinator.deferred is None and coordinator.hashes.shape[0] == 4
    with pytest.raises(ValueError, match="exceed"):
        coordinator.stage_all(2)
    coordinator.clear_step()
    coordinator.remember(
        [req], [4], SimpleNamespace(copy_done=None, next_token_ids=[5])
    )
    coordinator.prepare(_batch([req], decode=True, starts=[4]))
    assert coordinator.deferred is not None
    with pytest.raises(ValueError, match="exceed"):
        coordinator.stage_all(0)


def test_hash_on_host_and_coordinator_block_sentinel_and_image_tokens():
    tables = _tables()
    inputs_with_sentinels = HostEngramInputs(
        tokens=np.asarray(
            [
                [-1, 5, 999],
                [2, _MM_PAD_SHIFT_VALUE + 42, 777],
                [2, 4, 6],
            ],
            dtype=np.int64,
        ),
        positions=np.asarray([5, 6, 7], dtype=np.int64),
    )
    equivalent_padded = HostEngramInputs(
        tokens=np.asarray(
            [
                [0, 0, 0],
                [2, 0, 0],
                [2, 0, 0],
            ],
            dtype=np.int64,
        ),
        positions=np.asarray([5, 6, 7], dtype=np.int64),
    )
    got = hash_on_host(inputs_with_sentinels, **tables, image_token_id=4)
    expected = hash_on_host(equivalent_padded, **tables)
    assert torch.equal(got, expected)

    bad_inputs = HostEngramInputs(
        tokens=np.asarray([[2, 99, 1]], dtype=np.int64),
        positions=np.asarray([3], dtype=np.int64),
    )
    with pytest.raises(ValueError, match="outside the compressed token map"):
        hash_on_host(bad_inputs, **tables, image_token_id=4)

    coordinator, embeddings, _ = _coordinator(image_token_id=4)
    req = _request([1, _MM_PAD_SHIFT_VALUE + 7, 2, 4, 5])
    coordinator.prepare(_batch([req], starts=[0], lengths=[5]))
    staged, uploads, _ = coordinator.stage_all(8)
    coordinator.record_consumers(uploads, [torch.tensor([1])])
    ref_req = _request([1, 0, 2, 0, 5])
    ref_inputs = _reference_capture([ref_req], [0], [5], NGRAM)
    ref_inputs.tokens[1] = [0, 0, 0]
    ref_inputs.tokens[2] = [2, 0, 0]
    ref_inputs.tokens[3] = [0, 0, 0]
    ref_inputs.tokens[4] = [5, 0, 0]
    ref_hashes = hash_on_host(ref_inputs, **tables)
    for (layer, embedding), dev_packed in zip(embeddings, staged, strict=True):
        expected_packed = pack_rows(
            embedding.weight,
            embedding.scale,
            ref_hashes[:, layer],
            row_start=0,
            padded_tokens=8,
        )
        assert torch.equal(dev_packed, expected_packed)
    coordinator.clear_step()


def _fake_transport(*, tile=128, corrupt_d2h=False, defer_h2d=False):
    pending_copies = []
    synced = []
    events = []

    def _phys_bytes(t: torch.Tensor) -> int:
        return (-(-t.numel() // tile) * tile) * 4

    def batch_transfer_d2h_sync(src_arrs, dst_arrs):
        assert len(src_arrs) == len(dst_arrs) == 1
        src, dst = src_arrs[0], dst_arrs[0]
        assert dst.device.type == "cpu" and dst.is_contiguous()
        assert dst.nbytes >= _phys_bytes(src)
        n = src.numel()
        dst[:n].copy_(src)
        if corrupt_d2h and n:
            dst[0] ^= 1

    def batch_transfer_h2d(src_arrs, dst_arrs):
        assert len(src_arrs) == len(dst_arrs) == 1
        src, dst = src_arrs[0], dst_arrs[0]
        assert src.device.type == "cpu" and src.is_contiguous()
        assert src.nbytes >= _phys_bytes(dst)
        events.append("h2d_async")
        n = dst.numel()
        snapshot = src[:n].clone()
        done = [False]

        def apply():
            if not done[0]:
                dst.copy_(snapshot)
                done[0] = True

        if not defer_h2d:
            apply()
        else:
            pending_copies.append(apply)
        return SimpleNamespace(wait=apply)

    bt_mod = SimpleNamespace(
        batch_transfer_d2h_sync=batch_transfer_d2h_sync,
        batch_transfer_h2d=batch_transfer_h2d,
    )
    layout_mod = SimpleNamespace(
        get_device_layout_if_materialized=lambda t: ([0], [[tile]], 32)
    )

    def sync_fn(tensors, wait=True):
        events.append(("sync", wait))
        synced.append((list(tensors), wait))

    return bt_mod, layout_mod, sync_fn, pending_copies, synced, events


def test_prepared_engram_upload_dma_lifecycle_and_slot_ping_pong():
    bad_bt, layout_mod, sync_fn, _, _, _ = _fake_transport(corrupt_d2h=True)
    with pytest.raises(RuntimeError, match="layout validation failed"):
        PreparedEngramUpload(
            16, "cpu", batch_transfer_mod=bad_bt, layout_mod=layout_mod, sync_fn=sync_fn
        )

    bt_mod, layout_mod, sync_fn, _, synced, _ = _fake_transport(
        tile=128, defer_h2d=True
    )
    upload = PreparedEngramUpload(
        10, "cpu", batch_transfer_mod=bt_mod, layout_mod=layout_mod, sync_fn=sync_fn
    )
    # Physical allocation rounds 10 words up to the 128-word tile (512 bytes),
    # and host_words is a zero-copy prefix view over host_buffer.
    assert upload.host_buffer.nbytes == 128 * 4
    assert upload.host_words.data_ptr() == upload.host_buffer.data_ptr()
    upload.acquire().copy_(torch.arange(10, dtype=torch.int32))
    upload.start()
    assert not torch.equal(upload.device, torch.arange(10, dtype=torch.int32))
    upload.activate()
    assert torch.equal(upload.device, torch.arange(10, dtype=torch.int32))
    with pytest.raises(RuntimeError, match="Record the Engram consumer"):
        upload.start()
    with pytest.raises(ValueError, match="requires a consumer output"):
        upload.record_consumers([])
    consumer_marker = torch.tensor([99])
    upload.record_consumers([consumer_marker])
    assert len(synced) == 0
    upload.start()
    assert len(synced) == 1
    assert synced[0][0][0] is consumer_marker and synced[0][1] is True
    upload.wait()

    # Coordinator double-buffers (2 slots per layer/bucket) across steps 1/2/3.
    bt_mod, layout_mod, sync_fn, _, synced, _ = _fake_transport(defer_h2d=True)
    coordinator, _, _ = _coordinator(
        batch_transfer_mod=bt_mod, layout_mod=layout_mod, sync_fn=sync_fn
    )
    req1 = _request([1, 2, 3, 4])
    coordinator.prepare(_batch([req1], starts=[0], lengths=[4]))
    staged1, uploads1, _ = coordinator.stage_all(4)
    slot0_step1, slot1_step1 = staged1
    step1_out = torch.tensor([10])
    coordinator.record_consumers(uploads1, [step1_out])
    step1_layer0_snapshot = slot0_step1.clone()
    coordinator.clear_step()

    # Step 2 uses alternate slots without waiting on Step 1's consumers.
    req2 = _request([5, 6, 7, 1])
    coordinator.prepare(_batch([req2], starts=[0], lengths=[4]))
    staged2, uploads2, _ = coordinator.stage_all(4)
    assert len(synced) == 0
    assert staged2[0] is not slot0_step1 and staged2[1] is not slot1_step1
    assert torch.equal(slot0_step1, step1_layer0_snapshot)
    step2_out = torch.tensor([20])
    coordinator.record_consumers(uploads2, [step2_out])
    coordinator.clear_step()

    # Step 3 reuses Slot 0 for both layers, synchronizing Step 1's consumer.
    req3 = _request([2, 4, 6, 0])
    coordinator.prepare(_batch([req3], starts=[0], lengths=[4]))
    staged3, uploads3, _ = coordinator.stage_all(4)
    assert len(synced) == 2
    assert all(s[0][0] is step1_out and s[1] is True for s in synced)
    assert staged3[0] is slot0_step1 and staged3[1] is slot1_step1
    coordinator.record_consumers(uploads3, [torch.tensor([30])])
    coordinator.clear_step()

    # Switching buckets does NOT stall on the previous bucket's in-flight consumers;
    # consumer waits happen lazily in start() only when a slot is actually reused.
    req4 = _request([1, 2])
    coordinator.prepare(_batch([req4], starts=[0], lengths=[2]))
    _, uploads4, _ = coordinator.stage_all(8)
    assert len(synced) == 2  # no cross-bucket wait
    coordinator.record_consumers(uploads4, [torch.tensor([40])])
    coordinator.clear_step()

    # Returning to bucket 4 picks the older alternate slot (Step 2) and waits on
    # Step 2's consumer in start(), leaving Step 3's consumer untouched until next reuse.
    req5 = _request([3, 4, 5, 6])
    coordinator.prepare(_batch([req5], starts=[0], lengths=[4]))
    staged5, uploads5, _ = coordinator.stage_all(4)
    assert len(synced) == 4
    assert all(s[0][0] is step2_out and s[1] is True for s in synced[2:])
    assert staged5[0] is not slot0_step1 and staged5[1] is not slot1_step1
    coordinator.record_consumers(uploads5, [torch.tensor([50])])
    coordinator.clear_step()


def test_coordinator_prefetches_next_chunk_and_handles_prefetch_miss():
    bt_mod, layout_mod, sync_fn, _, _, _ = _fake_transport(defer_h2d=True)
    coordinator, embeddings, _ = _coordinator(
        batch_transfer_mod=bt_mod, layout_mod=layout_mod, sync_fn=sync_fn
    )
    prompt = [1, 2, 3, 4, 5, 6, 7, 0, 2, 4, 6, 1]
    req = _request(prompt)

    # Chunk 1: [0:4]. At finish_forward(4), Chunk 2 [4:8] is prefetched into
    # the inactive upload slots while Chunk 1's active slots stay intact.
    coordinator.prepare(_batch([req], starts=[0], lengths=[4]))
    staged1, uploads1, _ = coordinator.stage_all(4)
    chunk1_values = [t.clone() for t in staged1]
    coordinator.record_consumers(uploads1, [torch.tensor([1])])
    coordinator.finish_forward(4)
    assert coordinator._prefetch is not None
    assert coordinator._prefetch.starts == [4]
    assert coordinator._prefetch.lengths == [4]
    assert set(coordinator._prefetch.uploads.keys()) == {0, 1}
    for dev, snap in zip(staged1, chunk1_values, strict=True):
        assert torch.equal(dev, snap)
    coordinator.clear_step()

    # Chunk 2: [4:8] matches the prefetch and reuses its hashes and staged uploads.
    prefetched_hashes = coordinator._prefetch.hashes
    prefetched_uploads = dict(coordinator._prefetch.uploads)
    coordinator.prepare(_batch([req], starts=[4], lengths=[4]))
    assert coordinator._prefetch is None
    assert coordinator.hashes is prefetched_hashes
    assert coordinator._staged_uploads == prefetched_uploads
    staged2, uploads2, _ = coordinator.stage_all(4)
    for layer, dev in enumerate(staged2):
        assert dev is prefetched_uploads[layer].device
    coordinator.record_consumers(uploads2, [torch.tensor([2])])
    coordinator.finish_forward(4)
    # Chunk 3 [8:12] is also prefetched at the end of Chunk 2.
    assert coordinator._prefetch is not None
    assert coordinator._prefetch.starts == [8]
    coordinator.clear_step()

    expected_chunk2_inputs = _reference_capture([req], [4], [4], NGRAM)
    expected_chunk2_hashes = hash_on_host(expected_chunk2_inputs, **_tables())
    for (layer, embedding), dev in zip(embeddings, staged2, strict=True):
        expected = pack_rows(
            embedding.weight,
            embedding.scale,
            expected_chunk2_hashes[:, layer],
            row_start=0,
            padded_tokens=4,
        )
        assert torch.equal(dev, expected)

    # Prefetch miss: scheduling a different request discards the prefetch.
    other_req = _request([7, 6, 5, 4])
    coordinator.prepare(_batch([other_req], starts=[0], lengths=[4]))
    assert coordinator._prefetch is None
    assert coordinator._staged_uploads == {}
    staged_other, uploads_other, _ = coordinator.stage_all(4)
    coordinator.record_consumers(uploads_other, [torch.tensor([3])])
    expected_other_inputs = _reference_capture([other_req], [0], [4], NGRAM)
    expected_other_hashes = hash_on_host(expected_other_inputs, **_tables())
    for (layer, embedding), dev in zip(embeddings, staged_other, strict=True):
        expected = pack_rows(
            embedding.weight,
            embedding.scale,
            expected_other_hashes[:, layer],
            row_start=0,
            padded_tokens=4,
        )
        assert torch.equal(dev, expected)
    coordinator.clear_step()


@dataclass
class _FakeLogitsOutput:
    next_token_logits: torch.Tensor


def test_hooks_end_to_end_overlap_fallback_idle_and_pending_call():
    bt_mod, layout_mod, sync_fn, _, synced, events = _fake_transport(defer_h2d=True)
    coordinator, embeddings, hasher = _coordinator(
        batch_transfer_mod=bt_mod, layout_mod=layout_mod, sync_fn=sync_fn
    )
    hasher.token_map = hasher.token_map.cpu()

    call_log = []

    def fake_embed_tokens(ids):
        call_log.append(("embed", ids.clone()))
        return torch.zeros(ids.shape[0], 8, dtype=torch.bfloat16)

    layers = [
        SimpleNamespace(engram=SimpleNamespace(layer_hash_index=idx, embed=emb))
        for idx, emb in embeddings
    ]
    model = SimpleNamespace(
        model=SimpleNamespace(layers=layers, engram_hasher=hasher),
        vision=None,
        get_input_embeddings=lambda: fake_embed_tokens,
        _tpu_host_engram_coordinator=coordinator,
    )
    hf_config = SimpleNamespace(
        model_type="deepseek_v41",
        vision_n_layers=0,
        vocab_size=8,
        image_token_id=None,
        engram_pad_token_id=3,
    )
    runner = SimpleNamespace(
        model=model,
        model_config=SimpleNamespace(hf_config=hf_config, use_engram=True),
        is_draft_worker=False,
        device="cpu",
    )
    from sglang_tpu.compilation.compiled_forward_shim import CompiledForwardShim
    from sglang_tpu.models.deepseek_v41.compile_policy import (
        DeepseekV4DecoderTpuCompilePolicy,
        _EngramCompiledForwardShim,
    )

    policy = object.__new__(DeepseekV4DecoderTpuCompilePolicy)
    policy.model_runner = runner
    policy._engram_hasher = hasher
    policy._embeds_outside_graph = True
    policy._embed_rows_pending = False  # EMBED_ROWS off (set by __init__)
    policy._embed_rows_max_tokens = 0
    shim = object.__new__(_EngramCompiledForwardShim)
    shim.policy = policy
    worker = SimpleNamespace(model_runner=runner)

    def make_fb(mode, n_tokens):
        return SimpleNamespace(
            input_ids=torch.zeros(n_tokens, dtype=torch.int64),
            positions=torch.arange(n_tokens, dtype=torch.int64),
            req_pool_indices=torch.zeros(1, dtype=torch.int64),
            out_cache_loc=torch.arange(n_tokens, dtype=torch.int64),
            extend_seq_lens=torch.tensor([n_tokens], dtype=torch.int64),
            extend_start_loc=torch.tensor([0], dtype=torch.int64),
            engram_history=None,
            spec_info=None,
            input_embeds=None,
            mm_inputs=None,
            forward_mode=mode,
            tpu_engram_local_ids=None,
            tpu_engram_staged=None,
        )

    fake_parallel = SimpleNamespace(
        pp_size=1, attn_cp_size=1, attn_dcp_size=1, attn_dp_size=2
    )
    fake_exec = SimpleNamespace(
        features=SimpleNamespace(enable_encoder_swa_bounded_replay=False)
    )

    with (
        patch("sglang.srt.runtime_context.get_parallel", return_value=fake_parallel),
        patch("sglang.srt.runtime_context.get_exec", return_value=fake_exec),
    ):
        # 1. Chunked prefill: flush_consumers(wait=False) happens BEFORE prefetch h2d_async.
        prompt_req = _request([1, 2, 3, 4, 5, 6, 7, 0])
        chunk1_batch = _batch([prompt_req], starts=[0], lengths=[4])
        chunk1_fb = make_fb(chunk1_batch.forward_mode, 4)

        def run_shim(fb, fn, *, unpad_idle=False):
            policy._embed_outside_graph(fb)

            def orig_shim(s, wrapped_fn, ids, pos, fbatch, *a, **kw):
                out = wrapped_fn(ids, pos, fbatch)
                if unpad_idle and not isinstance(out, PendingCall):
                    # Simulate IDLE DP unpadding slicing logits to [:0].
                    return _FakeLogitsOutput(
                        next_token_logits=out.next_token_logits[:0]
                    )
                return out

            with patch.object(CompiledForwardShim, "_forward", orig_shim):
                return shim._forward(fn, fb.input_ids, fb.positions, fb)

        events.clear()
        raw_logits_1 = torch.ones(4, 8)

        def worker_orig_chunk1(w, b):
            run_shim(
                chunk1_fb,
                lambda ids, pos, fb: _FakeLogitsOutput(next_token_logits=raw_logits_1),
            )
            return SimpleNamespace(copy_done=None, next_token_ids=[5])

        hooks.tpu_dsv41_engram_worker_forward(worker_orig_chunk1, worker, chunk1_batch)
        # Flush (sync, False) must precede the chunk-2 prefetch h2d_async calls.
        flush_idx = events.index(("sync", False))
        assert events[flush_idx + 1 :] == ["h2d_async", "h2d_async"]
        assert coordinator._prefetch is not None and coordinator._prefetch.starts == [4]
        assert chunk1_fb.tpu_engram_staged is None
        assert chunk1_fb.input_embeds is not None

        # 2. Overlap decode: embed_tokens runs BEFORE copy_done.synchronize(),
        #    and clamps negative/MM sentinel ids to fallback_id (3).
        dec_req = _request([1, 2, 3])
        prefill_b = _batch([dec_req], starts=[0], lengths=[3])
        res_pending, copy_event = _result([6])

        def track_sync():
            call_log.append(("copy_done_sync", None))
            res_pending.next_token_ids = torch.tensor([6])

        copy_event.synchronize.side_effect = track_sync
        hooks.tpu_dsv41_engram_worker_forward(
            lambda w, b: res_pending, worker, prefill_b
        )
        dec_b = _batch([dec_req], decode=True, starts=[3])
        dec_fb = make_fb(dec_b.forward_mode, 4)
        dec_fb.input_ids = torch.tensor(
            [6, -1, _MM_PAD_SHIFT_VALUE + 5, 2], dtype=torch.int64
        )
        call_log.clear()

        def worker_orig_decode(w, b):
            run_shim(
                dec_fb,
                lambda ids, pos, fb: _FakeLogitsOutput(
                    next_token_logits=torch.ones(4, 8)
                ),
            )
            return SimpleNamespace(copy_done=None, next_token_ids=[7])

        hooks.tpu_dsv41_engram_worker_forward(worker_orig_decode, worker, dec_b)
        assert [tag for tag, _ in call_log] == ["embed", "copy_done_sync"]
        assert torch.equal(
            call_log[0][1], torch.tensor([6, 3, 3, 2], dtype=torch.int64)
        )

        # 3. IDLE DP batch: even though shim unpads output to [:0], wrapped_fn
        #    records the un-sliced raw logits tensor as slot consumer.
        idle_b = _batch([], idle=True)
        idle_fb = make_fb(idle_b.forward_mode, 4)
        raw_idle_logits = torch.full((4, 8), 42.0)

        def worker_orig_idle(w, b):
            out = run_shim(
                idle_fb,
                lambda ids, pos, fb: _FakeLogitsOutput(
                    next_token_logits=raw_idle_logits
                ),
                unpad_idle=True,
            )
            assert out.next_token_logits.shape[0] == 0
            return SimpleNamespace(copy_done=None, next_token_ids=torch.empty(0))

        hooks.tpu_dsv41_engram_worker_forward(worker_orig_idle, worker, idle_b)
        for upload in coordinator._active_uploads.values():
            assert upload.consumers == [raw_idle_logits]

        # 4. PendingCall (warmup/precompile): queuing 3 calls on the same bucket
        #    before calling wait() does not fail needs_consumer, and wait() re-pins
        #    staged fields and records real consumers.
        warm_mode = SimpleNamespace(
            is_decode=lambda: False,
            is_extend_without_speculative=lambda: False,
            is_extend=lambda: False,
            is_target_verify=lambda: False,
            is_idle=lambda: True,
        )
        pendings = []
        observed_staged = []
        for idx in range(3):
            w_fb = make_fb(warm_mode, 4)
            marker = torch.full((4, 8), float(idx + 1))

            def make_pending_fn(expected_marker, fb_ref):
                def _fn(ids, pos, fb):
                    def _exec():
                        assert fb_ref.tpu_engram_staged is not None
                        assert fb_ref.tpu_engram_local_ids is not None
                        observed_staged.append(fb_ref.tpu_engram_staged)
                        return _FakeLogitsOutput(next_token_logits=expected_marker)

                    return PendingCall(_exec)

                return _fn

            p = run_shim(w_fb, make_pending_fn(marker, w_fb))
            assert isinstance(p, PendingCall)
            # Restored immediately after shim returns.
            assert w_fb.tpu_engram_staged is None
            pendings.append((p, marker, w_fb))

        for p, marker, w_fb in pendings:
            res = p.wait()
            assert res.next_token_logits is marker
            assert w_fb.tpu_engram_staged is None
        assert len(observed_staged) == 3

        # 5. Folded CED extend fallback still populates PendingTokens so the
        #    following overlap decode step resolves its hole cleanly.
        ced_exec = SimpleNamespace(
            features=SimpleNamespace(enable_encoder_swa_bounded_replay=True)
        )
        ced_req = _request([1, 2, 3])
        ced_b = _batch([ced_req], starts=[0], lengths=[3])
        ced_res, ced_event = _result([4])
        with patch("sglang.srt.runtime_context.get_exec", return_value=ced_exec):
            hooks.tpu_dsv41_engram_worker_forward(lambda w, b: ced_res, worker, ced_b)
            assert not coordinator.started
        # Next decode step resolves token 4 from ced_res via PendingTokens.
        dec_after_ced = _batch([ced_req], decode=True, starts=[3])
        coordinator.prepare_if_supported(dec_after_ced, parallel=fake_parallel)
        ced_event.synchronize.assert_not_called()
        staged_ced, uploads_ced, _ = coordinator.stage_all(4)
        ced_event.synchronize.assert_called_once()
        coordinator.record_consumers(uploads_ced, [torch.tensor([1])])
        coordinator.clear_step()
        assert len(staged_ced) == 2


def test_fallback_decode_updates_pending_and_clears_stale_pending():
    coordinator, _, hasher = _coordinator()
    model = SimpleNamespace(
        model=SimpleNamespace(engram_hasher=hasher, layers=[]),
        _tpu_host_engram_coordinator=coordinator,
    )
    worker = SimpleNamespace(
        model_runner=SimpleNamespace(
            model_config=SimpleNamespace(use_engram=True),
            is_draft_worker=False,
            model=model,
            device=torch.device("cpu"),
        )
    )
    fake_parallel = SimpleNamespace(pp_size=1, attn_cp_size=1, attn_dcp_size=1)
    fake_exec = SimpleNamespace(
        features=SimpleNamespace(enable_encoder_swa_bounded_replay=False)
    )

    req_a = _request([1, 2, 3])
    beam_req = _request([4, 5, 6, 7], beam_group=object())

    with (
        patch("sglang.srt.runtime_context.get_parallel", return_value=fake_parallel),
        patch("sglang.srt.runtime_context.get_exec", return_value=fake_exec),
    ):
        # Step N-2: fast-path extend on req_a -> samples token 5 at position 3.
        ext_b = _batch([req_a], starts=[0], lengths=[3])
        res_n2, _ = _result([5])
        hooks.tpu_dsv41_engram_worker_forward(lambda w, b: res_n2, worker, ext_b)

        # Step N-1: fallback decode sharing a batch with a beam_group request
        # (including appended beam_tail rows in seq_lens_cpu).
        # Under overlap, token 5 is now committed to req_a.output_ids? Not yet for
        # step N-1, and step N-1 samples token 6 at position 4 (seq_len=4).
        # Next_token_ids is sliced to base rows [beam_req, req_a] -> [7, 6].
        beam_dec_b = _batch(
            [beam_req, req_a],
            decode=True,
            seq_lens_cpu=torch.tensor([5, 4, 5, 5]),
        )
        res_n1, ev_n1 = _result([7, 6])
        hooks.tpu_dsv41_engram_worker_forward(lambda w, b: res_n1, worker, beam_dec_b)
        assert not coordinator.started

        # Step N: beam_req finished; req_a returns to fast-path decode at start=4.
        # Under overlap, req_a.output_ids has step N-2's token [5] (known_end=4),
        # while step N-1's token 6 (pos 4) is still in flight in res_n1.
        req_a.output_ids.append(5)
        dec_n = _batch([req_a], decode=True, starts=[4])
        prepared = coordinator.prepare_if_supported(dec_n, parallel=fake_parallel)
        assert prepared == ([req_a], [5])
        ev_n1.synchronize.assert_not_called()
        hashes = coordinator.resolve()
        ev_n1.synchronize.assert_called_once()
        expected = hash_on_host(
            HostEngramInputs(
                tokens=np.asarray([[6, 5, 3]], dtype=np.int64),
                positions=np.asarray([4], dtype=np.int64),
            ),
            **_tables(),
        )
        assert torch.equal(hashes, expected)
        coordinator.clear_step()

        # Non-recordable fallback (e.g. verify or missing seq_lens_cpu) clears
        # stale PendingTokens rather than keeping an old step's positions.
        assert coordinator.pending is not None
        hooks.tpu_dsv41_engram_worker_forward(
            lambda w, b, is_verify=False: SimpleNamespace(
                copy_done=None, next_token_ids=None
            ),
            worker,
            dec_n,
            is_verify=True,
        )
        assert coordinator.pending is None

        coordinator.remember([req_a], [5], res_n1)
        no_lens_b = _batch([beam_req], decode=True, seq_lens_cpu=None)
        no_lens_b.seq_lens_cpu = None
        hooks.tpu_dsv41_engram_worker_forward(lambda w, b: res_n1, worker, no_lens_b)
        assert coordinator.pending is None


def test_fast_path_commits_hasher_history_for_fallback_decode():
    from sglang.srt.layers.engram import EngramHasher
    from sglang_tpu.models.deepseek_v41.engram_host import host_hash_ids

    tables = _tables()

    def make_real_hasher():
        # Build a lightweight EngramHasher without loading an HF tokenizer.
        h = EngramHasher.__new__(EngramHasher)
        torch.nn.Module.__init__(h)
        h.max_ngram_size = NGRAM
        h.pad_id = tables["pad_id"]
        h.image_token_id = 7
        for k in ("token_map", "multipliers", "primes", "offsets"):
            h.register_buffer(k, torch.as_tensor(tables[k], dtype=torch.int64))
        h.history = None
        h.pad_row = 0
        h.init_history(num_req_slots=16, device="cpu")
        return h

    fast_hasher = make_real_hasher()
    ref_hasher = make_real_hasher()
    # Poison fast_hasher.history with stale tokens from prior slot occupants.
    fast_hasher.history.fill_(5)
    # Slot 9 belongs to a beam request that stays on the fallback path.
    fast_hasher.history[9] = torch.tensor([2, 6], dtype=torch.int32)
    ref_hasher.history[9] = torch.tensor([2, 6], dtype=torch.int32)

    embeddings = []
    for layer in (0, 1):
        weight, scale = _table(rows=130, seed=layer + 3)
        embeddings.append(
            (
                layer,
                SimpleNamespace(
                    weight=weight,
                    scale=scale,
                    dim=weight.shape[1],
                    mxfp4=False,
                    row_start=0,
                    _shared=True,
                    host_table=SimpleNamespace(layout="shared"),
                    tpu_hash_index=layer,
                ),
            )
        )
    coordinator = HostEngramCoordinator(fast_hasher, embeddings, "cpu")

    # 4 requests exercising: normal prompt (A), 1-token prompt pos<n-1 (B),
    # 2-chunk prefill with prefetch hit (C), and wide 62-bit MM pad sentinel (D).
    wide_mm_pad = (1 << 50) + 4
    req_a = _request([1, 2, 3, 4], req_pool_idx=1)
    req_b = _request([6], req_pool_idx=2)
    req_c = _request([0, 1, 2, 3, 4, 5, 6, 7], req_pool_idx=3)
    req_d = _request([1, wide_mm_pad, 5], req_pool_idx=4)
    slots = [1, 2, 3, 4]

    # Step 1: fast-path prefill for A, B, D + chunk 1 of C ([0:4]).
    b1 = _batch(
        [req_a, req_b, req_c, req_d],
        starts=[0, 0, 0, 0],
        lengths=[4, 1, 4, 3],
        req_pool_indices_cpu=torch.tensor(slots, dtype=torch.int64),
    )
    coordinator.prepare(b1)
    _, uploads1, _ = coordinator.stage_all(16)
    coordinator.record_consumers(uploads1, [torch.tensor([1])])
    coordinator.clear_step()

    # Step 2: chunked prefill on C: chunk 1 ([0:4]) -> prefetch -> chunk 2 ([4:8]).
    b_c1 = _batch(
        [req_c],
        starts=[0],
        lengths=[4],
        req_pool_indices_cpu=torch.tensor([3], dtype=torch.int64),
    )
    coordinator.prepare(b_c1)
    _, uploads_c1, _ = coordinator.stage_all(4)
    coordinator.record_consumers(uploads_c1, [torch.tensor([2])])
    coordinator.finish_forward(4)
    coordinator.clear_step()

    b_c2 = _batch(
        [req_c],
        starts=[4],
        lengths=[4],
        req_pool_indices_cpu=torch.tensor([3], dtype=torch.int64),
    )
    coordinator.prepare(b_c2)
    assert coordinator._staged_uploads  # prefetch hit
    _, uploads_c2, _ = coordinator.stage_all(4)
    coordinator.record_consumers(uploads_c2, [torch.tensor([3])])
    coordinator.clear_step()

    # Step 3: fast-path overlap decode on A (token 7 at pos 4) and B (token 2 at pos 1),
    # exercising the req.kv.req_pool_idx fallback when req_pool_indices_cpu is None.
    res_prev, _ = _result([7, 2])
    coordinator.remember([req_a, req_b], [4, 1], res_prev)
    b_dec_fast = _batch(
        [req_a, req_b],
        decode=True,
        starts=[4, 1],
        req_pool_indices_cpu=None,
    )
    coordinator.prepare(b_dec_fast)
    _, uploads_df, _ = coordinator.stage_all(4)
    coordinator.record_consumers(uploads_df, [torch.tensor([4])])
    coordinator.clear_step()

    # Set up reference hasher history identically from the true token histories:
    # A ended at [..., 4, 7]; B ended at [0, 6, 2] -> last 2 = [6, 2];
    # C ended at [..., 6, 7]; D ended at [..., wide_mm_pad, 5] (clamped to MM_PAD).
    ref_hasher.history[1] = torch.tensor([4, 7], dtype=torch.int32)
    ref_hasher.history[2] = torch.tensor([6, 2], dtype=torch.int32)
    ref_hasher.history[3] = torch.tensor([6, 7], dtype=torch.int32)
    ref_hasher.history[4] = torch.tensor(
        ref_hasher.history_row([wide_mm_pad, 5]), dtype=torch.int32
    )

    # Step 4: fallback decode batch (e.g. beam request at slot 9 joined A, B, C, D).
    decode_mode = SimpleNamespace(
        is_decode=lambda: True,
        is_target_verify=lambda: False,
        is_extend=lambda: False,
        # The merged EngramHasher checks is_idle() first.
        is_idle=lambda: False,
    )
    fallback_fb = SimpleNamespace(
        forward_mode=decode_mode,
        spec_info=None,
        positions=torch.tensor([5, 2, 8, 3, 10, 0], dtype=torch.int64),
        req_pool_indices=torch.tensor([1, 2, 3, 4, 9, 0], dtype=torch.int64),
        out_cache_loc=torch.tensor([10, 11, 12, 13, 14, 0], dtype=torch.int64),
        extend_seq_lens=None,
        extend_start_loc=None,
        engram_history=None,
    )
    next_ids = torch.tensor([3, 5, 1, 2, 4, 0], dtype=torch.int64)
    fast_out = host_hash_ids(fast_hasher, next_ids, fallback_fb)
    ref_out = host_hash_ids(ref_hasher, next_ids, fallback_fb)
    assert torch.equal(fast_out, ref_out)
    assert torch.equal(
        fast_hasher.history[[1, 2, 3, 4, 9]], ref_hasher.history[[1, 2, 3, 4, 9]]
    )


def test_direct_tracer_carrying_packed_engram_tensors_end_to_end():
    """Direct tracer carries packed int32 staged tensors via attention metadata."""
    from unittest import mock

    from sglang_tpu.models.deepseek_v41 import compile_policy, hooks
    from sglang_tpu.models.deepseek_v41.engram_host import (
        local_row_ids,
        pack_rows,
        unpack_rows,
    )

    weight, scale = _table(rows=40, seed=19)
    indices = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=torch.int64)
    packed = pack_rows(weight, scale, indices, row_start=0, padded_tokens=4)
    ids = local_row_ids(4, 1, 4, "cpu")
    metadata = SimpleNamespace(engram=None)
    ctx = SimpleNamespace(attn_backend=SimpleNamespace(forward_metadata=metadata))
    embedding = SimpleNamespace(
        dim=weight.shape[1],
        tpu_hash_index=0,
        host_table=SimpleNamespace(layout="shared"),
        tpu_hbm_op=None,
    )

    def fake_compiled_fn(input_ids, positions, forward_batch):
        # Direct tracer rebuilds ForwardBatch from dataclass fields only,
        # dropping the non-dataclass staging attributes.
        rebuilt = SimpleNamespace(tpu_engram_local_ids=None, tpu_engram_staged=None)
        got_ids = hooks.tpu_dsv41_hasher_forward(
            lambda *a, **k: None, "hasher", input_ids, rebuilt
        )
        # Simulate non-CPU device check by calling staged_lookup through hook
        # with metadata fallback (rebuilt has None staging attrs).
        out = hooks.tpu_dsv41_engram_embed_forward(
            lambda *a, **k: None, embedding, ids[:, 0], rebuilt
        )
        return got_ids, out

    carried = compile_policy._carrying_engram(fake_compiled_fn)
    fb = SimpleNamespace(tpu_engram_local_ids=ids, tpu_engram_staged=(packed,))
    with (
        mock.patch.object(compile_policy, "get_forward_context", return_value=ctx),
        mock.patch(
            "sglang.srt.model_executor.forward_context.has_forward_context",
            return_value=True,
        ),
        mock.patch(
            "sglang.srt.model_executor.forward_context.get_forward_context",
            return_value=ctx,
        ),
    ):
        _, out = carried(torch.zeros(4, dtype=torch.int64), torch.arange(4), fb)

    assert metadata.engram is not None
    assert metadata.engram[0] is ids
    assert metadata.engram[1] == (packed,)
    assert metadata.engram[1][0] is packed
    assert torch.equal(out, unpack_rows(packed, tokens=4, heads=4, dim=weight.shape[1]))


def test_tpu_consumer_event_releases_output_tensors_across_slots_and_warmup():
    """TPU stream Events gate slot reuse without pinning output tensors in HBM."""
    import gc
    import sys
    import weakref

    from sglang_tpu.compilation.compiled_forward_shim import CompiledForwardShim
    from sglang_tpu.models.deepseek_v41.compile_policy import (
        DeepseekV4DecoderTpuCompilePolicy,
        _EngramCompiledForwardShim,
    )

    # 1. Default TPU coordinator selects torch.get_device_module("tpu").Event
    #    unless a custom sync_fn overrides synchronization.
    fake_tpu_event_cls = type("FakeTpuEvent", (), {})
    fake_sync_mod = SimpleNamespace(synchronize=lambda tensors, wait=True: None)
    _, default_embeddings, default_hasher = _coordinator()
    with (
        patch(
            "sglang_tpu.models.deepseek_v41.engram_host.torch.device",
            return_value=SimpleNamespace(type="tpu"),
        ),
        patch(
            "sglang_tpu.models.deepseek_v41.engram_host.torch.get_device_module",
            return_value=SimpleNamespace(Event=fake_tpu_event_cls),
        ) as get_dev_mod,
        patch.dict(
            sys.modules,
            {
                "torch_tpu": SimpleNamespace(),
                "torch_tpu._internal": SimpleNamespace(),
                "torch_tpu._internal.sync": SimpleNamespace(),
                "torch_tpu._internal.sync.sync": fake_sync_mod,
            },
        ),
    ):
        tpu_coord = HostEngramCoordinator(default_hasher, default_embeddings, "tpu")
        get_dev_mod.assert_called_once_with("tpu")
        assert tpu_coord._event_cls is fake_tpu_event_cls
        custom_sync_coord = HostEngramCoordinator(
            default_hasher, default_embeddings, "tpu", sync_fn=lambda t, wait=True: None
        )
        assert custom_sync_coord._event_cls is None

    # 2. End-to-end shim + coordinator with recorded stream Events.
    bt_mod, layout_mod, sync_fn, _, synced, events = _fake_transport(defer_h2d=True)
    created_events = []

    class FakeEvent:
        def __init__(self):
            self.idx = len(created_events)
            self.recorded = 0
            self.synced = 0
            created_events.append(self)

        def record(self):
            self.recorded += 1
            events.append(("event_record", self.idx))

        def synchronize(self):
            self.synced += 1
            events.append(("event_sync", self.idx))

    _, embeddings, hasher = _coordinator()
    coordinator = HostEngramCoordinator(
        hasher,
        embeddings,
        "cpu",
        batch_transfer_mod=bt_mod,
        layout_mod=layout_mod,
        sync_fn=sync_fn,
        event_cls=FakeEvent,
    )
    layers = [
        SimpleNamespace(engram=SimpleNamespace(layer_hash_index=idx, embed=emb))
        for idx, emb in embeddings
    ]
    model = SimpleNamespace(
        model=SimpleNamespace(layers=layers, engram_hasher=hasher),
        vision=None,
        get_input_embeddings=lambda: (
            lambda ids: torch.zeros(ids.shape[0], 8, dtype=torch.bfloat16)
        ),
        _tpu_host_engram_coordinator=coordinator,
    )
    runner = SimpleNamespace(
        model=model,
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(
                model_type="deepseek_v41",
                vision_n_layers=0,
                vocab_size=8,
                image_token_id=None,
                engram_pad_token_id=3,
            ),
            use_engram=True,
        ),
        is_draft_worker=False,
        device="cpu",
    )
    policy = object.__new__(DeepseekV4DecoderTpuCompilePolicy)
    policy.model_runner = runner
    policy._engram_hasher = hasher
    policy._embeds_outside_graph = False
    policy._embed_rows_pending = False  # EMBED_ROWS off (set by __init__)
    policy._embed_rows_max_tokens = 0
    shim = object.__new__(_EngramCompiledForwardShim)
    shim.policy = policy
    worker = SimpleNamespace(model_runner=runner)

    def make_fb(mode, n_tokens):
        return SimpleNamespace(
            input_ids=torch.zeros(n_tokens, dtype=torch.int64),
            positions=torch.arange(n_tokens, dtype=torch.int64),
            req_pool_indices=torch.zeros(1, dtype=torch.int64),
            out_cache_loc=torch.arange(n_tokens, dtype=torch.int64),
            extend_seq_lens=torch.tensor([n_tokens], dtype=torch.int64),
            extend_start_loc=torch.tensor([0], dtype=torch.int64),
            engram_history=None,
            spec_info=None,
            input_embeds=None,
            mm_inputs=None,
            forward_mode=mode,
            tpu_engram_local_ids=None,
            tpu_engram_staged=None,
        )

    def run_shim(fb, fn, *, unpad_idle=False):
        def orig_shim(s, wrapped_fn, ids, pos, fbatch, *a, **kw):
            out = wrapped_fn(ids, pos, fbatch)
            if unpad_idle and not isinstance(out, PendingCall):
                return _FakeLogitsOutput(next_token_logits=out.next_token_logits[:0])
            return out

        with patch.object(CompiledForwardShim, "_forward", orig_shim):
            return shim._forward(fn, fb.input_ids, fb.positions, fb)

    fake_parallel = SimpleNamespace(
        pp_size=1, attn_cp_size=1, attn_dcp_size=1, attn_dp_size=1
    )
    fake_exec = SimpleNamespace(
        features=SimpleNamespace(enable_encoder_swa_bounded_replay=False)
    )
    weak_outputs = []

    with (
        patch("sglang.srt.runtime_context.get_parallel", return_value=fake_parallel),
        patch("sglang.srt.runtime_context.get_exec", return_value=fake_exec),
    ):
        # Step 1 (chunked prefill): event.record() precedes prefetch h2d_async,
        # sync_fn is never called, and next_token_logits is NOT retained.
        prompt_req = _request([1, 2, 3, 4, 5, 6, 7, 0])
        b1 = _batch([prompt_req], starts=[0], lengths=[4])
        fb1 = make_fb(b1.forward_mode, 4)
        events.clear()

        def step1_worker(w, b):
            def _fn(ids, pos, fb):
                logits = torch.ones(4, 16)
                weak_outputs.append(weakref.ref(logits))
                return _FakeLogitsOutput(next_token_logits=logits)

            out = run_shim(fb1, _fn)
            del out
            return SimpleNamespace(copy_done=None, next_token_ids=[5])

        hooks.tpu_dsv41_engram_worker_forward(step1_worker, worker, b1)
        gc.collect()
        assert weak_outputs[-1]() is None
        assert len(synced) == 0
        rec_idx = events.index(("event_record", 0))
        assert events[rec_idx + 1 :] == ["h2d_async", "h2d_async"]
        ev0 = created_events[0]
        assert ev0.recorded == 1 and ev0.synced == 0
        for upload in coordinator._active_uploads.values():
            assert upload.consumer_event is ev0
            assert upload.consumers == []

        # Step 2 (chunk-2 prefetch hit on alternate slots): does NOT wait on ev0.
        b2 = _batch([prompt_req], starts=[4], lengths=[4])
        fb2 = make_fb(b2.forward_mode, 4)
        hooks.tpu_dsv41_engram_worker_forward(
            lambda w, b: (
                run_shim(
                    fb2,
                    lambda ids, pos, fb: _FakeLogitsOutput(
                        next_token_logits=torch.ones(4, 16)
                    ),
                ),
                SimpleNamespace(copy_done=None, next_token_ids=[6]),
            )[1],
            worker,
            b2,
        )
        assert ev0.synced == 0
        ev1 = created_events[1]
        assert ev1.recorded == 1 and ev1.synced == 0

        # Step 3 (reuses Step 1's slots on bucket 4): synchronizes ev0 per layer.
        other_req = _request([3, 1, 4, 2])
        b3 = _batch([other_req], starts=[0], lengths=[4])
        fb3 = make_fb(b3.forward_mode, 4)
        events.clear()
        hooks.tpu_dsv41_engram_worker_forward(
            lambda w, b: (
                run_shim(
                    fb3,
                    lambda ids, pos, fb: _FakeLogitsOutput(
                        next_token_logits=torch.ones(4, 16)
                    ),
                ),
                SimpleNamespace(copy_done=None, next_token_ids=[7]),
            )[1],
            worker,
            b3,
        )
        assert ev0.synced == 2
        assert ev1.synced == 0
        # Both slot waits happen before their replacement h2d_async transfers.
        assert events[:4] == [
            ("event_sync", 0),
            "h2d_async",
            ("event_sync", 0),
            "h2d_async",
        ]

        # Step 4 (IDLE DP unpadding on bucket 16): drops un-sliced output tensor.
        idle_b = _batch([], idle=True)
        idle_fb = make_fb(idle_b.forward_mode, 16)

        def idle_worker(w, b):
            def _fn(ids, pos, fb):
                logits = torch.full((16, 16), 9.0)
                weak_outputs.append(weakref.ref(logits))
                return _FakeLogitsOutput(next_token_logits=logits)

            out = run_shim(idle_fb, _fn, unpad_idle=True)
            assert out.next_token_logits.shape[0] == 0
            del out
            return SimpleNamespace(copy_done=None, next_token_ids=torch.empty(0))

        hooks.tpu_dsv41_engram_worker_forward(idle_worker, worker, idle_b)
        gc.collect()
        assert weak_outputs[-1]() is None
        ev_idle = created_events[-1]
        for upload in coordinator._active_uploads.values():
            assert upload.consumer_event is ev_idle
            assert upload.consumers == []
        assert len(synced) == 0

        # Step 5 (PendingCall warmup on bucket 8): 2 executed variants + 1 no-op
        # compile-only PendingCall(lambda: None) preserve real consumer_events
        # and retain zero warmup output tensors.
        warm_mode = SimpleNamespace(
            is_decode=lambda: False,
            is_extend_without_speculative=lambda: False,
            is_extend=lambda: False,
            is_target_verify=lambda: False,
            is_idle=lambda: True,
        )
        warmup_calls = []
        for idx in range(3):
            w_fb = make_fb(warm_mode, 8)

            def make_warm_fn(call_idx):
                def _fn(ids, pos, fb):
                    if call_idx == 2:
                        return PendingCall(lambda: None)

                    def _exec():
                        logits = torch.full((8, 16), float(call_idx + 1))
                        weak_outputs.append(weakref.ref(logits))
                        return _FakeLogitsOutput(next_token_logits=logits)

                    return PendingCall(_exec)

                return _fn

            warmup_calls.append(run_shim(w_fb, make_warm_fn(idx)))

        event_count_before_wait = len(created_events)
        for pending in warmup_calls:
            res = pending.wait()
            del res
        gc.collect()
        # Only the 2 executed warmup variants recorded events; the 3rd no-op
        # PendingCall left Slot 0's recorded event intact.
        assert len(created_events) == event_count_before_wait + 2
        ev_w0, ev_w1 = created_events[-2], created_events[-1]
        for layer_slots in coordinator._uploads_by_layer.values():
            slot0, slot1 = layer_slots[8]
            assert slot0.consumer_event is ev_w0 and slot0.consumers == []
            assert slot1.consumer_event is ev_w1 and slot1.consumers == []
        assert all(ref() is None for ref in weak_outputs)
        # Only pre-wait slot reuse during PendingCall queuing touched sync_fn
        # (on the pre-allocated upload.device buffers, never output tensors).
        assert [t for t, _ in synced] == [
            [coordinator._uploads_by_layer[0][8][0].device],
            [coordinator._uploads_by_layer[1][8][0].device],
        ]


def test_encoder_swa_bounded_replay_fast_path_folded_and_multichunk_prefetch():
    """Folded and cache-miss extends under --enable-encoder-swa-bounded-replay
    stay on the host fast path with exact folded windows and chunk prefetch."""
    coordinator, embeddings, hasher = _coordinator()
    hasher.history = torch.zeros(8, NGRAM - 1, dtype=torch.int32)
    hasher.pad_row = 7
    fake_parallel = SimpleNamespace(pp_size=1, attn_cp_size=1, attn_dcp_size=1)

    # 1. Cache-miss 2-chunk prefill with replay enabled: fast path + prefetch hit.
    miss_req = _request([1, 2, 3, 4, 5, 6, 7, 0], req_pool_idx=1)
    b_miss1 = _batch(
        [miss_req],
        starts=[0],
        lengths=[4],
        req_pool_indices_cpu=torch.tensor([1], dtype=torch.int64),
    )
    b_miss1.encoder_swa_reset = [True]
    prep1 = coordinator.prepare_if_supported(
        b_miss1,
        parallel=fake_parallel,
        enable_encoder_swa_bounded_replay=True,
        folds_encoder_swa_replay=True,
        has_request_window=True,
    )
    assert prep1 == ([miss_req], [4])
    _, up1, _ = coordinator.stage_all(4)
    coordinator.record_consumers(up1, [torch.tensor([1])])
    coordinator.finish_forward(4)
    assert coordinator._prefetch is not None and coordinator._prefetch.starts == [4]
    coordinator.clear_step()

    b_miss2 = _batch(
        [miss_req],
        starts=[4],
        lengths=[4],
        req_pool_indices_cpu=torch.tensor([1], dtype=torch.int64),
    )
    b_miss2.encoder_swa_reset = [False]
    prep2 = coordinator.prepare_if_supported(
        b_miss2,
        parallel=fake_parallel,
        enable_encoder_swa_bounded_replay=True,
        folds_encoder_swa_replay=True,
        has_request_window=True,
    )
    assert prep2 == ([miss_req], [8])
    assert coordinator._staged_uploads  # prefetch hit!
    _, up2, _ = coordinator.stage_all(4)
    coordinator.record_consumers(up2, [torch.tensor([2])])
    coordinator.clear_step()

    # 2. Mixed folded hit + non-reset continuation chunk in one batch:
    #    hit_req has 260 tokens, prefix_len=200 (even) -> replays 128 tokens [72:200]
    #    before chunk [200:220] (folded [72:220] = 148 rows), then chunk 2 [220:240]
    #    (not reset -> 20 rows, prefetches chunk 3 [240:260]).
    rng = np.random.default_rng(123)
    hit_prompt = rng.integers(0, 8, 260).tolist()
    hit_req = _request(hit_prompt, req_pool_idx=2)
    cont_prompt = rng.integers(0, 8, 16).tolist()
    cont_req = _request(cont_prompt, req_pool_idx=3)

    b_fold = _batch(
        [hit_req, cont_req],
        starts=[200, 8],
        lengths=[20, 8],
        req_pool_indices_cpu=torch.tensor([2, 3], dtype=torch.int64),
    )
    b_fold.encoder_swa_reset = [True, False]
    prep_fold = coordinator.prepare_if_supported(
        b_fold,
        parallel=fake_parallel,
        enable_encoder_swa_bounded_replay=True,
        folds_encoder_swa_replay=True,
        has_request_window=True,
    )
    # Sampled token positions stay at prefix_len + extend_len = [220, 16].
    assert prep_fold == ([hit_req, cont_req], [220, 16])
    assert coordinator._next_prompt_spec is None  # suppressed on folded chunk
    staged_fold, up_fold, _ = coordinator.stage_all(256)
    folded_copies = [t.clone() for t in staged_fold]
    coordinator.record_consumers(up_fold, [torch.tensor([3])])
    coordinator.clear_step()

    expected_fold_inputs = _reference_capture(
        [hit_req, cont_req], [72, 8], [148, 8], NGRAM
    )
    expected_fold_hashes = hash_on_host(expected_fold_inputs, **_tables())
    for (layer, embedding), got_rows in zip(embeddings, folded_copies, strict=True):
        expected_rows = pack_rows(
            embedding.weight,
            embedding.scale,
            expected_fold_hashes[:, layer],
            row_start=0,
            padded_tokens=256,
        )
        assert torch.equal(got_rows, expected_rows)
    assert torch.equal(
        hasher.history[2],
        torch.tensor(hit_prompt[218:220], dtype=torch.int32),
    )
    assert torch.equal(
        hasher.history[3],
        torch.tensor(cont_prompt[14:16], dtype=torch.int32),
    )

    # Chunk 2 of hit_req ([220:240], encoder_swa_reset=[False]) resumes prefetching!
    b_hit_c2 = _batch(
        [hit_req],
        starts=[220],
        lengths=[20],
        req_pool_indices_cpu=torch.tensor([2], dtype=torch.int64),
    )
    b_hit_c2.encoder_swa_reset = [False]
    assert coordinator.prepare_if_supported(
        b_hit_c2,
        parallel=fake_parallel,
        enable_encoder_swa_bounded_replay=True,
        folds_encoder_swa_replay=True,
        has_request_window=True,
    ) == ([hit_req], [240])
    _, up_hc2, _ = coordinator.stage_all(32)
    coordinator.record_consumers(up_hc2, [torch.tensor([4])])
    coordinator.finish_forward(32)
    assert coordinator._prefetch is not None and coordinator._prefetch.starts == [240]
    coordinator.clear_step()

    # 3. Odd cached-prefix boundary returns None so core raises its ValueError.
    b_odd = _batch([hit_req], starts=[199], lengths=[10])
    b_odd.encoder_swa_reset = [True]
    assert (
        coordinator.prepare_if_supported(
            b_odd,
            parallel=fake_parallel,
            enable_encoder_swa_bounded_replay=True,
            folds_encoder_swa_replay=True,
            has_request_window=True,
        )
        is None
    )

    # 4. Non-folding backend (folds_encoder_swa_replay=False, has_request_window=True):
    #    cache miss uses fast path; prefix hit falls back (two-pass replay + extend).
    assert coordinator.prepare_if_supported(
        b_miss1,
        parallel=fake_parallel,
        enable_encoder_swa_bounded_replay=True,
        folds_encoder_swa_replay=False,
        has_request_window=True,
    ) == ([miss_req], [4])
    coordinator.clear_step()
    assert (
        coordinator.prepare_if_supported(
            b_fold,
            parallel=fake_parallel,
            enable_encoder_swa_bounded_replay=True,
            folds_encoder_swa_replay=False,
            has_request_window=True,
        )
        is None
    )


def test_speculative_extend_and_ced_combined_fast_path():
    """DSpark speculative EXTEND + IDLE use fast-path DMA/prefetch without pinning pending."""
    coordinator, _, hasher = _coordinator()
    hasher.history = torch.zeros(8, NGRAM - 1, dtype=torch.int32)
    hasher.pad_row = 7
    model = SimpleNamespace(
        model=SimpleNamespace(engram_hasher=hasher, layers=[]),
        _tpu_host_engram_coordinator=coordinator,
    )
    runner = SimpleNamespace(
        model=model,
        model_config=SimpleNamespace(use_engram=True),
        is_draft_worker=False,
        device=torch.device("cpu"),
        attn_backend=SimpleNamespace(folds_encoder_swa_replay=True),
        token_to_kv_pool=SimpleNamespace(request_window=object()),
    )
    worker = SimpleNamespace(model_runner=runner, is_dllm=lambda: False)
    fake_parallel = SimpleNamespace(pp_size=1, attn_cp_size=1, attn_dcp_size=1)
    ced_exec = SimpleNamespace(
        features=SimpleNamespace(enable_encoder_swa_bounded_replay=True)
    )

    prompt = list(range(8)) * 25  # 200 tokens
    spec_req = _request(prompt, req_pool_idx=2)
    # Seed stale pending before speculative extend; hook must clear it to None.
    coordinator.pending = PendingTokens(
        [spec_req], [1], SimpleNamespace(copy_done=None, next_token_ids=[3])
    )

    b_spec_fold = _batch(
        [spec_req],
        starts=[160],
        lengths=[40],
        spec_none=False,
        req_pool_indices_cpu=torch.tensor([2], dtype=torch.int64),
    )
    b_spec_fold.encoder_swa_reset = [True]
    observed_started = []

    def fake_spec_orig(w, b):
        observed_started.append(coordinator.started)
        staged, uploads, _ = coordinator.stage_all(256)
        coordinator.record_consumers(uploads, [torch.tensor([1])])
        assert len(staged) == 2
        return SimpleNamespace(copy_done=None, next_token_ids=torch.tensor([4]))

    with (
        patch("sglang.srt.runtime_context.get_parallel", return_value=fake_parallel),
        patch("sglang.srt.runtime_context.get_exec", return_value=ced_exec),
    ):
        hooks.tpu_dsv41_engram_worker_forward(fake_spec_orig, worker, b_spec_fold)
        assert observed_started == [True]
        assert coordinator.pending is None
        assert torch.equal(
            hasher.history[2], torch.tensor(prompt[198:200], dtype=torch.int32)
        )

        # IDLE DP batch under DSpark also takes the fast path.
        b_spec_idle = _batch([], idle=True, spec_none=False)
        observed_started.clear()
        hooks.tpu_dsv41_engram_worker_forward(
            lambda w, b: (
                observed_started.append(coordinator.started),
                SimpleNamespace(copy_done=None, next_token_ids=torch.empty(0)),
            )[1],
            worker,
            b_spec_idle,
        )
        assert observed_started == [True]

    # Speculative DECODE and MIXED batches cleanly return None.
    b_spec_dec = _batch([spec_req], decode=True, starts=[200], spec_none=False)
    assert coordinator.prepare_if_supported(b_spec_dec, parallel=fake_parallel) is None
    b_spec_mixed = _batch([spec_req], starts=[160], lengths=[40], spec_none=False)
    b_spec_mixed.forward_mode.is_mixed = lambda: True
    assert (
        coordinator.prepare_if_supported(b_spec_mixed, parallel=fake_parallel) is None
    )


def test_target_verify_single_threaded_numpy_staging_matches_engram_hasher():
    """stage_verify matches EngramHasher.forward across block sizes & skips D2H on CPU slots."""
    from sglang.srt.layers.engram import EngramHasher
    from sglang_tpu.models.deepseek_v41.compile_policy import _stage_host_engram
    from sglang_tpu.models.deepseek_v41.engram_host import host_hash_ids

    tables = _tables()

    def make_real_hasher():
        h = EngramHasher.__new__(EngramHasher)
        torch.nn.Module.__init__(h)
        h.max_ngram_size = NGRAM
        h.pad_id = tables["pad_id"]
        h.image_token_id = 7
        for k in ("token_map", "multipliers", "primes", "offsets"):
            h.register_buffer(k, torch.as_tensor(tables[k], dtype=torch.int64))
        h.history = None
        h.pad_row = 0
        h.init_history(num_req_slots=16, device="cpu")
        return h

    fast_hasher = make_real_hasher()
    ref_hasher = make_real_hasher()
    embeddings = []
    for layer in (0, 1):
        weight, scale = _table(rows=130, seed=layer + 9)
        embeddings.append(
            (
                layer,
                SimpleNamespace(
                    weight=weight,
                    scale=scale,
                    dim=weight.shape[1],
                    mxfp4=False,
                    row_start=0,
                    _shared=True,
                    host_table=SimpleNamespace(layout="shared"),
                    tpu_hash_index=layer,
                ),
            )
        )
    coordinator = HostEngramCoordinator(fast_hasher, embeddings, "cpu")
    verify_mode = SimpleNamespace(
        is_decode=lambda: False,
        is_target_verify=lambda: True,
        is_extend=lambda: False,
        is_idle=lambda: False,
    )

    rng = np.random.default_rng(77)
    saw_skip_pos_d2h = False
    saw_short_prompt_fallback = False
    for step_idx in range(60):
        bs = int(rng.integers(1, 7))
        # Test both block < NGRAM (e.g. 1, 2) and block >= NGRAM (e.g. 6).
        block = int(rng.integers(1, 8))
        hist_vals = rng.integers(0, 8, (17, NGRAM - 1), dtype=np.int32)
        # Inject MM pad sentinel into one slot's history periodically.
        if step_idx % 3 == 0:
            hist_vals[2, 0] = _MM_PAD_SHIFT_VALUE
        fast_hasher.history.copy_(torch.from_numpy(hist_vals))
        ref_hasher.history.copy_(torch.from_numpy(hist_vals))

        slots = rng.choice(np.arange(1, 16), size=bs, replace=False).astype(np.int64)
        # Bucket-pad the tail row with reserved slot 0 (select_verify_rows sets
        # positions = seq_lens[:, None] + arange(block), so padded seq_len=0 gives 0..block-1).
        slots[-1] = 0
        base_pos = rng.integers(0, 50, size=bs, dtype=np.int64)
        base_pos[-1] = 0
        positions = (base_pos[:, None] + np.arange(block)[None, :]).reshape(-1)
        tokens = rng.integers(0, 8, size=(bs * block,), dtype=np.int64)
        tokens[-block:] = 0

        class _NoD2HTensor:
            """Simulates a device tensor whose .detach()/.to('cpu') would fail if called."""

            def __init__(self, shape):
                self.shape = shape

            def detach(self):
                raise AssertionError("Unexpected D2H copy on device tensor")

        req_slots_cpu = torch.from_numpy(slots)
        input_ids_t = torch.from_numpy(tokens)
        positions_t = torch.from_numpy(positions)

        bs_live = bs - 1
        # Simulate 1-step overlap lag on live_seq_lens_cpu (0..block tokens behind device).
        lag = rng.integers(0, block, size=bs_live, dtype=np.int64)
        live_host_lens = np.maximum(0, base_pos[:bs_live] - lag)
        can_skip_pos_d2h = bool(np.all(live_host_lens >= NGRAM - 1))
        saw_skip_pos_d2h = saw_skip_pos_d2h or can_skip_pos_d2h
        saw_short_prompt_fallback = saw_short_prompt_fallback or (not can_skip_pos_d2h)
        fast_fb = SimpleNamespace(
            forward_mode=verify_mode,
            spec_info=SimpleNamespace(
                draft_token_num=block,
                live_seq_lens_cpu=torch.from_numpy(live_host_lens),
            ),
            positions=(
                _NoD2HTensor(positions_t.shape) if can_skip_pos_d2h else positions_t
            ),
            req_pool_indices=_NoD2HTensor(req_slots_cpu.shape),
            req_pool_indices_cpu=req_slots_cpu,
            out_cache_loc=_NoD2HTensor((bs * block,)),
            tpu_engram_local_ids=None,
            tpu_engram_staged=None,
        )
        uploads = _stage_host_engram(coordinator, fast_hasher, input_ids_t, fast_fb)
        staged_fast = [t.clone() for t in fast_fb.tpu_engram_staged]
        coordinator.record_consumers(uploads, [torch.tensor([1])])

        ref_fb = SimpleNamespace(
            forward_mode=verify_mode,
            spec_info=SimpleNamespace(draft_token_num=block),
            positions=positions_t,
            req_pool_indices=req_slots_cpu,
            out_cache_loc=torch.zeros(bs * block, dtype=torch.int64),
            extend_seq_lens=None,
            extend_start_loc=None,
            engram_history=None,
        )
        ref_hashes = host_hash_ids(ref_hasher, input_ids_t, ref_fb)
        for (layer, embedding), got_packed in zip(embeddings, staged_fast, strict=True):
            expected_packed = pack_rows(
                embedding.weight,
                embedding.scale,
                ref_hashes[:, layer],
                row_start=0,
                padded_tokens=bs * block,
            )
            assert torch.equal(got_packed, expected_packed)
    assert saw_skip_pos_d2h and saw_short_prompt_fallback

    # Ragged verify (explicit layout or non-uniform token count) must assert.
    ragged_layout_fb = SimpleNamespace(
        forward_mode=verify_mode,
        spec_info=SimpleNamespace(draft_token_num=4),
        # The sync keeps the ragged layout on the forward batch.
        ragged_verify_layout=object(),
        positions=torch.arange(8, dtype=torch.int64),
        req_pool_indices=torch.tensor([1, 2], dtype=torch.int64),
        req_pool_indices_cpu=torch.tensor([1, 2], dtype=torch.int64),
    )
    with pytest.raises(AssertionError, match="ragged verify"):
        coordinator.stage_verify(torch.zeros(8, dtype=torch.int64), ragged_layout_fb)

    unequal_tokens_fb = SimpleNamespace(
        forward_mode=verify_mode,
        spec_info=SimpleNamespace(draft_token_num=4, ragged_verify_layout=None),
        positions=torch.arange(6, dtype=torch.int64),
        req_pool_indices=torch.tensor([1, 2], dtype=torch.int64),
        req_pool_indices_cpu=torch.tensor([1, 2], dtype=torch.int64),
    )
    with pytest.raises(AssertionError, match="ragged verify"):
        coordinator.stage_verify(torch.zeros(6, dtype=torch.int64), unequal_tokens_fb)


def test_deferred_verify_history_commits_order_across_verify_extend_and_prebuilt():
    """Deferred verify commits preserve slot 0, flush before reused-slot EXTEND,
    drain on IDLE steps, and flush before PD PREBUILT history writes."""
    from sglang.srt.layers.engram import EngramHasher
    from sglang_tpu.models.deepseek_v41.compile_policy import _stage_host_engram
    from sglang_tpu.models.deepseek_v41.engram_host import has_pending_engram_commits

    tables = _tables()
    hasher = EngramHasher.__new__(EngramHasher)
    torch.nn.Module.__init__(hasher)
    hasher.max_ngram_size = NGRAM
    hasher.pad_id = tables["pad_id"]
    hasher.image_token_id = None
    for k in ("token_map", "multipliers", "primes", "offsets"):
        hasher.register_buffer(k, torch.as_tensor(tables[k], dtype=torch.int64))
    hasher.init_history(num_req_slots=8, device="cpu")
    # Sentinel in slot 0: bucket-padded commit_lens=0 rows must NEVER overwrite it.
    hasher.history[0] = torch.tensor([7, 7], dtype=torch.int32)
    hasher.history[2] = torch.tensor([1, 2], dtype=torch.int32)
    hasher.history[4] = torch.tensor([3, 4], dtype=torch.int32)

    embeddings = []
    for layer in (0, 1):
        weight, scale = _table(rows=130, seed=layer + 15)
        embeddings.append(
            (
                layer,
                SimpleNamespace(
                    weight=weight,
                    scale=scale,
                    dim=weight.shape[1],
                    mxfp4=False,
                    row_start=0,
                    _shared=True,
                    host_table=SimpleNamespace(layout="shared"),
                    tpu_hash_index=layer,
                ),
            )
        )
    coordinator = HostEngramCoordinator(hasher, embeddings, "cpu")
    manager = SimpleNamespace(engram_hasher=hasher)

    # 1. Queue verify commit on slots [2, 4, 0 (padded)]:
    #    - slot 2 accepts 3 tokens [5, 6, 1, ...] -> new history [6, 1]
    #    - slot 4 accepts 1 token  [5, 2, 3, ...] -> window [3, 4, 5, ...] -> [4, 5]
    #    - slot 0 (padded) has commit_lens=0 -> leaves history[0] == [7, 7]!
    verify_ids_2d = torch.tensor(
        [[5, 6, 1, 0], [5, 2, 3, 0], [6, 6, 6, 6]], dtype=torch.int64
    )
    req_slots = torch.tensor([2, 4, 0], dtype=torch.int64)
    commit_lens = torch.tensor([3, 1, 0], dtype=torch.int32)

    hooks.tpu_dsv41_defer_engram_commit(
        lambda *a, **kw: pytest.fail("Should defer instead of calling original"),
        manager,
        verify_ids_2d=verify_ids_2d,
        req_pool_indices=req_slots,
        commit_lens=commit_lens,
    )
    assert has_pending_engram_commits(hasher)
    # Not applied yet before next host staging point!
    assert torch.equal(hasher.history[2], torch.tensor([1, 2], dtype=torch.int32))

    # 2. Slot 2 finishes and is IMMEDIATELY reused by a new request [0, 3, 5] in EXTEND!
    #    Fast-path stage_all must flush the old verify commit FIRST, then write [3, 5]
    #    into slot 2 while preserving slot 4's newly flushed [4, 5] and slot 0's [7, 7]!
    reused_req = _request([0, 3, 5], req_pool_idx=2)
    ext_b = _batch(
        [reused_req],
        starts=[0],
        lengths=[3],
        spec_none=False,
        req_pool_indices_cpu=torch.tensor([2], dtype=torch.int64),
    )
    coordinator.prepare(ext_b)
    ext_fb = SimpleNamespace(
        forward_mode=ext_b.forward_mode,
        tpu_engram_local_ids=None,
        tpu_engram_staged=None,
    )
    up_ext = _stage_host_engram(
        coordinator, hasher, torch.tensor([0, 3, 5, 0], dtype=torch.int64), ext_fb
    )
    coordinator.record_consumers(up_ext, [torch.tensor([1])])
    coordinator.clear_step()

    assert not has_pending_engram_commits(hasher)
    assert torch.equal(hasher.history[0], torch.tensor([7, 7], dtype=torch.int32))
    assert torch.equal(hasher.history[2], torch.tensor([3, 5], dtype=torch.int32))
    assert torch.equal(hasher.history[4], torch.tensor([4, 5], dtype=torch.int32))

    # 3. IDLE DP step drains queued verify commits so _PENDING_COMMITS never leaks.
    hooks.tpu_dsv41_defer_engram_commit(
        lambda *a, **kw: None,
        manager,
        verify_ids_2d=torch.zeros((2, 4), dtype=torch.int64),
        req_pool_indices=torch.zeros((2,), dtype=torch.int64),
        commit_lens=torch.zeros((2,), dtype=torch.int32),
    )
    assert has_pending_engram_commits(hasher)
    idle_mode = SimpleNamespace(
        is_decode=lambda: False,
        is_target_verify=lambda: False,
        is_extend=lambda: False,
        is_idle=lambda: True,
    )
    idle_fb = SimpleNamespace(
        forward_mode=idle_mode,
        tpu_engram_local_ids=None,
        tpu_engram_staged=None,
    )
    up_idle = _stage_host_engram(
        coordinator, hasher, torch.zeros(4, dtype=torch.int64), idle_fb
    )
    coordinator.record_consumers(up_idle, [torch.tensor([2])])
    assert not has_pending_engram_commits(hasher)
    assert torch.equal(hasher.history[0], torch.tensor([7, 7], dtype=torch.int32))

    # 4. PD PREBUILT hook flushes pending commits BEFORE _prepare_engram_history writes.
    hooks.tpu_dsv41_defer_engram_commit(
        lambda *a, **kw: None,
        manager,
        verify_ids_2d=torch.tensor([[6, 2, 0, 0]], dtype=torch.int64),
        req_pool_indices=torch.tensor([5], dtype=torch.int64),
        commit_lens=torch.tensor([2], dtype=torch.int32),
    )
    assert has_pending_engram_commits(hasher)
    prebuilt_batch = SimpleNamespace(
        forward_mode=SimpleNamespace(is_prebuilt=lambda: True)
    )

    def fake_prepare_prebuilt(mgr, b):
        # Pending commits must already have landed when original runs!
        assert not has_pending_engram_commits(hasher)
        assert torch.equal(hasher.history[5], torch.tensor([6, 2], dtype=torch.int32))
        hasher.history[5] = torch.tensor([1, 4], dtype=torch.int32)

    hooks.tpu_dsv41_flush_engram_before_prebuilt(
        fake_prepare_prebuilt, manager, prebuilt_batch
    )
    assert torch.equal(hasher.history[5], torch.tensor([1, 4], dtype=torch.int32))


def test_speculative_verify_discards_same_bucket_next_chunk_prefetch():
    """Intervening verify/fallback staging on the same bucket must discard prefetch.

    Regression for DSpark + chunked prefill: speculative extend leaves a
    next-chunk prefetch in the inactive bucket slot; verify skips
    prepare_if_supported and stages via use_prestaged=False on the same padded
    token bucket, which would otherwise overwrite the prefetch slot while
    _prefetch.matches still passes on host metadata alone.
    """
    from sglang.srt.layers.engram import EngramHasher
    from sglang_tpu.models.deepseek_v41.compile_policy import _stage_host_engram

    tables = _tables()
    hasher = EngramHasher.__new__(EngramHasher)
    torch.nn.Module.__init__(hasher)
    hasher.max_ngram_size = NGRAM
    hasher.pad_id = tables["pad_id"]
    hasher.image_token_id = 7
    for k in ("token_map", "multipliers", "primes", "offsets"):
        hasher.register_buffer(k, torch.as_tensor(tables[k], dtype=torch.int64))
    hasher.init_history(num_req_slots=8, device="cpu")
    hasher.history[2] = torch.tensor([0, 0], dtype=torch.int32)

    embeddings = []
    for layer in (0, 1):
        weight, scale = _table(rows=130, seed=layer + 23)
        embeddings.append(
            (
                layer,
                SimpleNamespace(
                    weight=weight,
                    scale=scale,
                    dim=weight.shape[1],
                    mxfp4=False,
                    row_start=0,
                    _shared=True,
                    host_table=SimpleNamespace(layout="shared"),
                    tpu_hash_index=layer,
                ),
            )
        )
    coordinator = HostEngramCoordinator(hasher, embeddings, "cpu")
    model = SimpleNamespace(
        model=SimpleNamespace(engram_hasher=hasher, layers=[]),
        _tpu_host_engram_coordinator=coordinator,
    )
    runner = SimpleNamespace(
        model=model,
        model_config=SimpleNamespace(use_engram=True),
        is_draft_worker=False,
        device=torch.device("cpu"),
        attn_backend=SimpleNamespace(folds_encoder_swa_replay=False),
        token_to_kv_pool=SimpleNamespace(request_window=None),
    )
    worker = SimpleNamespace(model_runner=runner, is_dllm=lambda: False)
    fake_parallel = SimpleNamespace(pp_size=1, attn_cp_size=1, attn_dcp_size=1)
    fake_exec = SimpleNamespace(
        features=SimpleNamespace(enable_encoder_swa_bounded_replay=False)
    )

    req_chunked = _request([1, 2, 3, 4, 5, 6, 7, 0], req_pool_idx=1)
    b_c1 = _batch(
        [req_chunked],
        starts=[0],
        lengths=[4],
        spec_none=False,
        req_pool_indices_cpu=torch.tensor([1], dtype=torch.int64),
    )
    b_c2 = _batch(
        [req_chunked],
        starts=[4],
        lengths=[4],
        spec_none=False,
        req_pool_indices_cpu=torch.tensor([1], dtype=torch.int64),
    )
    verify_mode = SimpleNamespace(
        is_decode=lambda: False,
        is_target_verify=lambda: True,
        is_extend=lambda: False,
        is_idle=lambda: False,
    )
    b_ver = SimpleNamespace(
        forward_mode=verify_mode,
        spec_algorithm=SimpleNamespace(is_none=lambda: False),
        reqs=[],
    )
    verify_fb = SimpleNamespace(
        forward_mode=verify_mode,
        spec_info=SimpleNamespace(
            draft_token_num=4,
            live_seq_lens_cpu=torch.tensor([10], dtype=torch.int64),
        ),
        positions=torch.tensor([10, 11, 12, 13], dtype=torch.int64),
        req_pool_indices=torch.tensor([2], dtype=torch.int64),
        req_pool_indices_cpu=torch.tensor([2], dtype=torch.int64),
        tpu_engram_local_ids=None,
        tpu_engram_staged=None,
    )
    verify_ids = torch.zeros(4, dtype=torch.int64)

    with (
        patch("sglang.srt.runtime_context.get_parallel", return_value=fake_parallel),
        patch("sglang.srt.runtime_context.get_exec", return_value=fake_exec),
    ):
        # Step 1: speculative chunk 1 at padded bucket 4 prefetches chunk 2.
        def run_c1(w, b):
            fb = SimpleNamespace(
                forward_mode=b.forward_mode,
                extend_seq_lens_cpu=[4, 0],
                extend_prefix_lens_cpu=[0, 0],
                tpu_engram_local_ids=None,
                tpu_engram_staged=None,
            )
            uploads = _stage_host_engram(
                coordinator, hasher, torch.tensor([1, 2, 3, 4], dtype=torch.int64), fb
            )
            coordinator.record_consumers(uploads, [torch.tensor([1])])
            coordinator.finish_forward(4)
            return SimpleNamespace(copy_done=None, next_token_ids=torch.tensor([0]))

        hooks.tpu_dsv41_engram_worker_forward(run_c1, worker, b_c1)
        assert coordinator._prefetch is not None
        assert coordinator._prefetch.padded_tokens == 4

        # Step 2: intervening TARGET_VERIFY on the exact same padded bucket 4.
        verify_copies = []

        def run_ver(w, b, is_verify=False):
            uploads = _stage_host_engram(coordinator, hasher, verify_ids, verify_fb)
            verify_copies.extend(t.clone() for t in verify_fb.tpu_engram_staged)
            coordinator.record_consumers(uploads, [torch.tensor([2])])
            return SimpleNamespace(copy_done=None, next_token_ids=None)

        hooks.tpu_dsv41_engram_worker_forward(run_ver, worker, b_ver, is_verify=True)
        assert coordinator._prefetch is None

        # Step 3: speculative chunk 2 must NOT reuse the verify-overwritten slot.
        c2_copies = []
        saw_prestaged = []

        def run_c2(w, b):
            saw_prestaged.append(bool(coordinator._staged_uploads))
            fb = SimpleNamespace(
                forward_mode=b.forward_mode,
                extend_seq_lens_cpu=[4, 0],
                extend_prefix_lens_cpu=[4, 0],
                tpu_engram_local_ids=None,
                tpu_engram_staged=None,
            )
            uploads = _stage_host_engram(
                coordinator, hasher, torch.tensor([5, 6, 7, 0], dtype=torch.int64), fb
            )
            c2_copies.extend(t.clone() for t in fb.tpu_engram_staged)
            coordinator.record_consumers(uploads, [torch.tensor([3])])
            return SimpleNamespace(copy_done=None, next_token_ids=torch.tensor([0]))

        hooks.tpu_dsv41_engram_worker_forward(run_c2, worker, b_c2)
        assert saw_prestaged == [False]

    expected_c2_hashes = hash_on_host(
        _reference_capture([req_chunked], [4], [4], NGRAM),
        **tables,
        image_token_id=hasher.image_token_id,
    )
    for (layer, embedding), got_rows, ver_rows in zip(
        embeddings, c2_copies, verify_copies, strict=True
    ):
        expected_rows = pack_rows(
            embedding.weight,
            embedding.scale,
            expected_c2_hashes[:, layer],
            row_start=0,
            padded_tokens=4,
        )
        assert torch.equal(got_rows, expected_rows)
        assert not torch.equal(got_rows, ver_rows)

    # Fallback stage_from_hashes on the same bucket also discards pending prefetch.
    coordinator.prepare(b_c1)
    _, up1, _ = coordinator.stage_all(4)
    coordinator.record_consumers(up1, [torch.tensor([4])])
    coordinator.finish_forward(4)
    coordinator.clear_step()
    assert coordinator._prefetch is not None
    _, up_fb, _ = coordinator.stage_from_hashes(
        torch.zeros((4, 2, 4), dtype=torch.int64), 4
    )
    coordinator.record_consumers(up_fb, [torch.tensor([5])])
    assert coordinator._prefetch is None


def test_stage_all_falls_back_when_folded_extend_lens_drift():
    """stage_all validates predicted extend ranges against ForwardBatch and falls back."""
    from sglang.srt.layers.engram import EngramHasher
    from sglang_tpu.models.deepseek_v41.compile_policy import _stage_host_engram
    from sglang_tpu.models.deepseek_v41.engram_host import host_hash_ids

    tables = _tables()

    def make_real_hasher():
        h = EngramHasher.__new__(EngramHasher)
        torch.nn.Module.__init__(h)
        h.max_ngram_size = NGRAM
        h.pad_id = tables["pad_id"]
        h.image_token_id = 7
        for k in ("token_map", "multipliers", "primes", "offsets"):
            h.register_buffer(k, torch.as_tensor(tables[k], dtype=torch.int64))
        h.history = None
        h.pad_row = 0
        h.init_history(num_req_slots=8, device="cpu")
        return h

    fast_hasher = make_real_hasher()
    ref_hasher = make_real_hasher()
    fast_hasher.history[2] = torch.tensor([7, 7], dtype=torch.int32)
    ref_hasher.history[2] = torch.tensor([7, 7], dtype=torch.int32)

    embeddings = []
    for layer in (0, 1):
        weight, scale = _table(rows=130, seed=layer + 31)
        embeddings.append(
            (
                layer,
                SimpleNamespace(
                    weight=weight,
                    scale=scale,
                    dim=weight.shape[1],
                    mxfp4=False,
                    row_start=0,
                    _shared=True,
                    host_table=SimpleNamespace(layout="shared"),
                    tpu_hash_index=layer,
                ),
            )
        )
    coordinator = HostEngramCoordinator(fast_hasher, embeddings, "cpu")
    fake_parallel = SimpleNamespace(pp_size=1, attn_cp_size=1, attn_dcp_size=1)

    rng = np.random.default_rng(456)
    prompt = rng.integers(0, 8, 260).tolist()
    # Ensure drifted slice ending at 215 has a distinct 2-token tail from 220.
    prompt[213:215] = [1, 2]
    prompt[218:220] = [6, 5]
    hit_req = _request(prompt, req_pool_idx=2)

    b_fold = _batch(
        [hit_req],
        starts=[200],
        lengths=[20],
        req_pool_indices_cpu=torch.tensor([2], dtype=torch.int64),
    )
    b_fold.encoder_swa_reset = [True]
    prep = coordinator.prepare_if_supported(
        b_fold,
        parallel=fake_parallel,
        enable_encoder_swa_bounded_replay=True,
        folds_encoder_swa_replay=True,
        has_request_window=True,
    )
    assert prep == ([hit_req], [220])
    assert coordinator._prepared_extend_ranges == ([72], [148])

    # 1. Matching TPU/DP zero-padded batch buckets stay on the fast path.
    matching_fb = SimpleNamespace(
        forward_mode=b_fold.forward_mode,
        extend_seq_lens_cpu=[148, 0, 0, 0],
        extend_prefix_lens_cpu=[72, 0, 0, 0],
        encoder_swa_replay=False,
    )
    assert coordinator._matches_forward_extend_ranges(matching_fb)

    # 2. Core fold drift (actual batch has [200:215] instead of predicted [72:220]):
    #    _stage_host_engram falls back cleanly to host_hash_ids without corrupting history.
    actual_tokens = torch.tensor(prompt[200:215] + [0] * 17, dtype=torch.int64)
    actual_positions = torch.tensor(list(range(200, 215)) + [0] * 17, dtype=torch.int64)
    actual_hist = torch.tensor([prompt[198:200]], dtype=torch.int32)
    extend_mode = SimpleNamespace(
        is_decode=lambda: False,
        is_target_verify=lambda: False,
        is_extend=lambda: True,
        is_idle=lambda: False,
    )
    drifted_fb = SimpleNamespace(
        forward_mode=extend_mode,
        spec_info=None,
        positions=actual_positions,
        req_pool_indices=torch.tensor([2, 0, 0, 0], dtype=torch.int64),
        out_cache_loc=torch.arange(32, dtype=torch.int64),
        extend_seq_lens=torch.tensor([15, 0, 0, 0], dtype=torch.int32),
        extend_start_loc=torch.tensor([0, 15, 15, 15], dtype=torch.int32),
        extend_seq_lens_cpu=[15, 0, 0, 0],
        extend_prefix_lens_cpu=[200, 0, 0, 0],
        engram_history=actual_hist,
        encoder_swa_replay=False,
        tpu_engram_local_ids=None,
        tpu_engram_staged=None,
    )
    uploads = _stage_host_engram(coordinator, fast_hasher, actual_tokens, drifted_fb)
    got_copies = [t.clone() for t in drifted_fb.tpu_engram_staged]
    coordinator.record_consumers(uploads, [torch.tensor([1])])
    assert not coordinator.started

    ref_hashes = host_hash_ids(ref_hasher, actual_tokens, drifted_fb)
    for (layer, embedding), got_rows in zip(embeddings, got_copies, strict=True):
        expected_rows = pack_rows(
            embedding.weight,
            embedding.scale,
            ref_hashes[:, layer],
            row_start=0,
            padded_tokens=32,
        )
        assert torch.equal(got_rows, expected_rows)
    # History matches the actual [200:215] batch ([1, 2]), NOT predicted [6, 5].
    assert torch.equal(fast_hasher.history[2], torch.tensor([1, 2], dtype=torch.int32))
    assert torch.equal(fast_hasher.history[2], ref_hasher.history[2])

    # 3. Unexpected encoder_swa_replay=True forward also falls back cleanly.
    coordinator.prepare_if_supported(
        b_fold,
        parallel=fake_parallel,
        enable_encoder_swa_bounded_replay=True,
        folds_encoder_swa_replay=True,
        has_request_window=True,
    )
    replay_fb = SimpleNamespace(
        forward_mode=extend_mode,
        extend_seq_lens_cpu=[148, 0, 0, 0],
        extend_prefix_lens_cpu=[72, 0, 0, 0],
        encoder_swa_replay=True,
    )
    assert coordinator.stage_all(256, forward_batch=replay_fb) is None
    assert not coordinator.started


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))


# One Engram layer with two hash columns: primes 5 and 7 (above
# engram_vocab_size - 1), so the column-aligned split over TP 2 is [0, 5) and
# [5, 12) while an equal-row split would be [0, 6) and [6, 12).
_ENGRAM_CONFIG = SimpleNamespace(
    engram_layer_ids=[1],
    engram_max_ngram_size=2,
    engram_n_heads=2,
    engram_vocab_size=5,
    engram_num_embeddings=[12],
    engram_head_dim=128,
)


def _host_engram_embedding(monkeypatch, *, tp_rank: int, tp_size: int):
    """A real EngramEmbedding host table built through the TPU init hook, as on a
    TPU host (no CUDA)."""
    from sglang.srt.arg_groups.engram_config import (
        EngramConfig,
        EngramLookup,
        EngramPlacement,
        EngramReplication,
    )
    from sglang.srt.environ import envs
    from sglang.srt.layers import engram

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(
        engram,
        "get_parallel",
        lambda: SimpleNamespace(tp_size=tp_size, tp_rank=tp_rank, tp_group=None),
    )
    config = EngramConfig(
        placement=EngramPlacement.CPU,
        replication=EngramReplication.NONE,
        lookup=EngramLookup.ALL_REDUCE,
    )
    monkeypatch.setattr(engram, "resolve_engram_config", lambda columns: config)
    # Skip dropping the checkpoint page cache; there is no model directory here.
    monkeypatch.setattr(engram, "_page_cache_dropped", True)
    layout = engram.EngramLayout.from_config(_ENGRAM_CONFIG)
    embedding = engram.EngramEmbedding.__new__(engram.EngramEmbedding)
    with (
        envs.SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE.override(True),
        envs.SGLANG_DSV41_ENGRAM_HOST_TABLE_LAYOUT.override("shared"),
    ):
        hooks.tpu_dsv41_engram_embed_init(
            engram.EngramEmbedding.__init__,
            embedding,
            layout.num_embeddings[0],
            layout.head_dim,
            1,
            column_bounds=layout.column_bounds(0),
        )
    return embedding


def test_engram_host_table_init_needs_no_cuda(monkeypatch):
    """Regression: the TPU init hook built the host table with only
    cudaHostRegister stubbed, and the core later started asking
    torch.cuda.current_device() for its host read order, so every rank died
    at model init on a machine without CUDA."""
    embedding = _host_engram_embedding(monkeypatch, tp_rank=0, tp_size=1)

    assert embedding.host_table is not None
    assert not embedding.shared_host_table_without_ats


def test_engram_row_reader_loads_each_ranks_rows(monkeypatch, tmp_path):
    """Regression: the TPU loader read each rank's Engram rows as an equal-row
    split after the core moved EngramEmbedding to hash-column boundaries, so
    loading rejected every rank's rows. Each rank must read exactly the rows
    its EngramEmbedding owns, and get the checkpoint's bytes."""
    from safetensors.torch import save_file

    from sglang.kernels.ops.quantization.fp4_fake_quant import FP8_BLOCK_SIZE
    from sglang_tpu.models.deepseek_v41 import engram_row_reader as reader

    weight = torch.arange(12 * 128, dtype=torch.float32).remainder(200)
    weight = weight.view(12, 128).to(torch.float8_e4m3fn)
    blocks = 128 // FP8_BLOCK_SIZE
    scale = torch.arange(12 * blocks, dtype=torch.float32).remainder(20).exp2()
    scale = scale.view(12, blocks).to(torch.float8_e8m0fnu)
    names = {"weight": "layers.1.engram.embed.weight"}
    names["scale"] = "layers.1.engram.embed.scale"
    path = str(tmp_path / "model-00001.safetensors")
    save_file({names["weight"]: weight, names["scale"]: scale}, path)
    raw = open(path, "rb").read()

    def read_range(_path, offset, out):
        out.copy_(
            torch.frombuffer(
                bytearray(raw[offset : offset + out.numel()]), dtype=torch.uint8
            )
        )

    monkeypatch.setattr(reader, "_read_range", read_range)
    for tp_rank in range(2):
        embedding = _host_engram_embedding(monkeypatch, tp_rank=tp_rank, tp_size=2)
        ranges = reader.engram_row_ranges(
            names.values(), _ENGRAM_CONFIG, tp_rank=tp_rank, tp_size=2
        )
        shard_of = dict.fromkeys(names.values(), path)
        for name, rows in reader.iter_row_tables(shard_of=shard_of, ranges=ranges):
            param = embedding.weight if name == names["weight"] else embedding.scale
            reader.load_local_rows(None, embedding, param, rows)
        owned = slice(embedding.row_start, embedding.row_start + embedding.rows)
        assert torch.equal(
            embedding.weight.view(torch.uint8), weight[owned].view(torch.uint8)
        )
        assert torch.equal(
            embedding.scale.view(torch.uint8), scale[owned].view(torch.uint8)
        )


def test_engram_child_fills_shared_host_table_in_place(monkeypatch, tmp_path):
    """Regression: the shared (per_node) host table is filled by the row-reader
    child process writing into the table's memfd. Each rank's rows must land at
    its own offsets with the checkpoint's bytes, and the empty blocks the loader
    yields must pass load_local_rows and mark the table loaded."""
    from safetensors.torch import save_file
    from torch import nn

    from sglang.kernels.ops.quantization.fp4_fake_quant import FP8_BLOCK_SIZE
    from sglang.srt.arg_groups.engram_config import (
        EngramConfig,
        EngramLookup,
        EngramPlacement,
        EngramReplication,
    )
    from sglang.srt.environ import envs
    from sglang.srt.layers import engram
    from sglang_tpu.models.deepseek_v41 import engram_row_reader as reader

    weight = torch.arange(12 * 128, dtype=torch.float32).remainder(200)
    weight = weight.view(12, 128).to(torch.float8_e4m3fn)
    blocks = 128 // FP8_BLOCK_SIZE
    scale = torch.arange(12 * blocks, dtype=torch.float32).remainder(20).exp2()
    scale = scale.view(12, blocks).to(torch.float8_e8m0fnu)
    names = ("layers.1.engram.embed.weight", "layers.1.engram.embed.scale")
    path = str(tmp_path / "model-00001.safetensors")
    save_file(dict(zip(names, (weight, scale))), path)

    group = SimpleNamespace(
        rank_in_group=0, barrier=lambda: None, broadcast_object=lambda obj, src: obj
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(engram, "_page_cache_dropped", True)
    config = EngramConfig(
        placement=EngramPlacement.CPU,
        replication=EngramReplication.PER_NODE,
        lookup=EngramLookup.ALL_REDUCE,
    )
    monkeypatch.setattr(engram, "resolve_engram_config", lambda columns: config)
    layout = engram.EngramLayout.from_config(_ENGRAM_CONFIG)
    for tp_rank in range(2):
        monkeypatch.setattr(
            engram,
            "get_parallel",
            lambda: SimpleNamespace(tp_size=2, tp_rank=tp_rank, tp_group=group),
        )
        embedding = engram.EngramEmbedding.__new__(engram.EngramEmbedding)
        with (
            envs.SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE.override(True),
            envs.SGLANG_DSV41_ENGRAM_HOST_TABLE_LAYOUT.override("shared"),
        ):
            hooks.tpu_dsv41_engram_embed_init(
                engram.EngramEmbedding.__init__,
                embedding,
                layout.num_embeddings[0],
                layout.head_dim,
                1,
                column_bounds=layout.column_bounds(0),
            )
        model = nn.Module()
        model.model = nn.Module()
        model.model.layers = nn.ModuleList([nn.Module(), nn.Module()])
        model.model.layers[1].engram = nn.Module()
        model.model.layers[1].engram.embed = embedding

        ranges = reader.engram_row_ranges(
            names, _ENGRAM_CONFIG, tp_rank=tp_rank, tp_size=2
        )
        shared = reader.shared_table_rows(model, ranges)
        assert shared is not None
        embedding.host_table.dirty = False
        for name, block in reader.iter_row_tables(
            shard_of=dict.fromkeys(names, path), ranges=ranges, shared=shared
        ):
            assert block.shape[0] == 0
            param = embedding.weight if name == names[0] else embedding.scale
            reader.load_local_rows(None, embedding, param, block)
        owned = slice(embedding.row_start, embedding.row_start + embedding.rows)
        assert torch.equal(
            embedding.weight[owned].view(torch.uint8), weight[owned].view(torch.uint8)
        )
        assert torch.equal(
            embedding.scale[owned].view(torch.uint8), scale[owned].view(torch.uint8)
        )
        assert embedding.host_table.dirty


def test_encoder_replay_validation_leaves_decoder_replay_off():
    """Regression: the TPU encoder-replay hook runs the V4.1 validator as CUDA,
    which defaults decoder SWA replay on; the TPU attention backend has none,
    so every worker failed at attention init. An unset flag must resolve off."""
    from sglang.srt.arg_groups import deepseek_v4_hook
    from sglang.srt.arg_groups.model_override_base import resolving_view
    from sglang.srt.model_executor.cuda_graph_config import (
        Backend,
        CudaGraphConfig,
        PhaseConfig,
    )
    from sglang.srt.runtime_context import override_platform
    from sglang.srt.server_args import ServerArgs

    args = ServerArgs(
        model_path="local-deepseek-v41",
        attention_backend="dsv4",
        enable_encoder_swa_bounded_replay=True,
        cuda_graph_config=CudaGraphConfig(
            prefill=PhaseConfig(backend=Backend.DISABLED)
        ),
    )
    args._model_config = SimpleNamespace(
        hf_config=SimpleNamespace(model_type="deepseek_v41")
    )
    with (
        override_platform(is_tpu=True, is_cuda=False, is_hip=False),
        patch(
            "sglang.srt.layers.attention.dsv4.unified_kv_gate.is_unified_kv_triton",
            return_value=False,
        ),
    ):
        hooks.allow_tpu_dsv41_encoder_replay(
            deepseek_v4_hook.validate_deepseek_v41_features, args
        )

    assert resolving_view(args).enable_decoder_swa_bounded_replay is False


def test_engram_gate_hook_matches_core_with_image_mask():
    """Regression: core engram_gate gained the image-token mask arguments and
    the TPU gate hook rejected the call at compile tracing. Called as the core
    calls it, the hook must give core's result, image rows keeping x."""
    from sglang.srt.layers.engram import engram_gate

    gen = torch.Generator().manual_seed(0)
    tokens, hc_mult, dim = 5, 4, 64
    x = torch.randn(tokens, hc_mult, dim, generator=gen)
    kv = torch.randn(tokens, (hc_mult + 1) * dim, generator=gen)
    q_weight = torch.randn(dim, generator=gen)
    k_weight = torch.randn(dim, generator=gen)
    input_ids = torch.tensor([3, 7, 3, 9, 7])
    args = (x, kv, q_weight, k_weight, 1e-6, 1e-6, input_ids, 7)

    got = hooks.tpu_dsv41_engram_gate(engram_gate, *args)

    torch.testing.assert_close(got, engram_gate(*args))
    assert torch.equal(got[input_ids == 7], x[input_ids == 7])


def test_text_only_serving_drops_the_engram_image_mask():
    """Text-only serving must run no image-token select in the Engram gates;
    TPU finds no valid window for it."""
    from sglang_tpu.models.deepseek_v41.attention_backend import DSV41TPUAttnBackend

    engram = SimpleNamespace(image_token_id=7)
    model = SimpleNamespace(
        model=SimpleNamespace(
            config=SimpleNamespace(vision_n_layers=2),
            layers=[SimpleNamespace(engram=None), SimpleNamespace(engram=engram)],
        )
    )
    runner = SimpleNamespace(
        model=model, model_config=SimpleNamespace(is_multimodal=False)
    )

    DSV41TPUAttnBackend._drop_text_only_image_mask(runner)

    assert engram.image_token_id is None
    assert model.model.config.vision_n_layers == 0


def test_attention_backend_reports_no_decoder_tail():
    """Regression: TpModelWorker reads attn_backend.tail_forward_metadata after
    every encoder-replay fold, and the TPU V4.1 backend did not define it, so
    the first prefix-cache hit under load killed the scheduler."""
    from sglang_tpu.models.deepseek_v41.attention_backend import DSV41TPUAttnBackend

    backend = object.__new__(DSV41TPUAttnBackend)

    assert backend.tail_forward_metadata is None


def test_next_chunk_prefetch_survives_staging_on_another_bucket():
    """A DSpark verify between two prompt chunks stages on its own (smaller) padded
    bucket, so the next-chunk prefetch keeps its slots and the next chunk takes it;
    staging on the prefetch's own bucket still discards it."""
    coordinator, embeddings, _ = _coordinator()
    prompt = [1, 2, 3, 4, 5, 6, 7, 0, 2, 4, 6, 1, 3, 5, 7, 2, 4, 6]
    req = _request(prompt)

    coordinator.prepare(_batch([req], starts=[0], lengths=[8]))
    staged1, uploads1, _ = coordinator.stage_all(8)
    coordinator.record_consumers(uploads1, [torch.tensor([1])])
    coordinator.finish_forward(8)
    prefetch = coordinator._prefetch
    assert (
        prefetch is not None and prefetch.starts == [8] and prefetch.padded_tokens == 8
    )
    coordinator.clear_step()

    # A verify-shaped step: stage_verify for a non-verify forward returns early,
    # then fallback staging runs on bucket 4. Neither touches the bucket-8 prefetch.
    not_verify = SimpleNamespace(
        forward_mode=SimpleNamespace(is_target_verify=lambda: False)
    )
    assert (
        coordinator.stage_verify(torch.zeros(4, dtype=torch.int64), not_verify) is None
    )
    verify_hashes = hash_on_host(
        _reference_capture([req], [12], [4], NGRAM), **_tables()
    )
    staged_v, uploads_v, _ = coordinator.stage_from_hashes(verify_hashes, 4)
    coordinator.record_consumers(uploads_v, [torch.tensor([2])])
    assert coordinator._prefetch is prefetch
    for upload in prefetch.uploads.values():
        assert all(upload is not u for u in uploads_v)

    # Chunk 2 [8:16] takes the prefetch and stages the reference rows.
    coordinator.prepare(_batch([req], starts=[8], lengths=[8]))
    assert coordinator._prefetch is None
    assert coordinator.hashes is prefetch.hashes
    staged2, uploads2, _ = coordinator.stage_all(8)
    coordinator.record_consumers(uploads2, [torch.tensor([3])])
    expected = hash_on_host(_reference_capture([req], [8], [8], NGRAM), **_tables())
    for (layer, embedding), dev in zip(embeddings, staged2, strict=True):
        assert dev is prefetch.uploads[layer].device
        reference = pack_rows(
            embedding.weight,
            embedding.scale,
            expected[:, layer],
            row_start=0,
            padded_tokens=8,
        )
        assert torch.equal(dev, reference)
    coordinator.clear_step()

    # Same bucket: fallback staging at 8 must drop a bucket-8 prefetch.
    req2 = _request(prompt)
    coordinator.prepare(_batch([req2], starts=[0], lengths=[8]))
    _, uploads3, _ = coordinator.stage_all(8)
    coordinator.record_consumers(uploads3, [torch.tensor([4])])
    coordinator.finish_forward(8)
    assert coordinator._prefetch is not None
    coordinator.clear_step()
    same_hashes = hash_on_host(_reference_capture([req2], [0], [8], NGRAM), **_tables())
    _, uploads4, _ = coordinator.stage_from_hashes(same_hashes, 8)
    coordinator.record_consumers(uploads4, [torch.tensor([5])])
    assert coordinator._prefetch is None


def _fake_hbm_op(hash_ids, table, scales, rank, *, mxfp4=False):
    """The SPMD lookup's contract on one rank holding the whole table: pack_rows of
    the leading non-negative hash rows, padded to every staged row. The shard is
    int32 words; pack_rows reads its bytes."""
    real = int((hash_ids[:, 0] >= 0).sum())
    return pack_rows(
        table.view(torch.uint8),
        scales.view(torch.uint8),
        hash_ids[:real],
        row_start=0,
        padded_tokens=hash_ids.shape[0],
        mxfp4=mxfp4,
    )


def _fake_build_op(layer, plan, dim, mxfp4):
    return functools.partial(_fake_hbm_op, mxfp4=True) if mxfp4 else _fake_hbm_op


def _hbm_twin(mxfp4=False):
    """A host-path coordinator and one whose layer 0 is an HBM layer (world 1)."""
    from sglang_tpu.models.deepseek_v41.engram_hbm import attach_shard

    host, embeddings, host_hasher = _coordinator(mxfp4=mxfp4)
    source = embeddings[0][1]
    embed = torch.nn.Module()
    embed.weight, embed.scale = source.weight, source.scale
    embed.dim, embed.tpu_hash_index = source.dim, 0
    embed.mxfp4 = mxfp4
    primes = _tables()["primes"][0].ravel()
    attach_shard(
        embed,
        hash_index=0,
        column_bounds=tuple(int(x) for x in np.cumsum([0, *primes])),
        world=1,
        rank=0,
        device="cpu",
        build_op=_fake_build_op,
    )
    hbm, _, hbm_hasher = _coordinator(
        embeddings=[(0, embed), embeddings[1]], hbm_layers=frozenset({0})
    )
    for hasher in (host_hasher, hbm_hasher):
        hasher.history = torch.zeros((8, NGRAM - 1), dtype=torch.int32)
    return host, hbm, embeddings[0][1], embed


def _assert_hbm_matches_host(host_staged, hbm_staged, host_embed, embed, real_rows):
    from sglang_tpu.models.deepseek_v41.engram_host import (
        local_row_ids,
        staged_lookup,
    )

    padded = hbm_staged[0].numel() // 4
    # Layer 1 keeps its packed rows; layer 0 carries hash ids, -1 past the batch.
    assert torch.equal(hbm_staged[1], host_staged[1])
    assert torch.all(hbm_staged[0].view(padded, 4)[real_rows:] == -1)
    assert torch.all(hbm_staged[0].view(padded, 4)[:real_rows] >= 0)
    ids = local_row_ids(padded, 2, 4, "cpu")[:, 0]
    got = staged_lookup(embed, ids, hbm_staged)
    assert torch.equal(got, staged_lookup(host_embed, ids, host_staged))
    return ids


@pytest.mark.parametrize("mxfp4", [False, True], ids=["fp8", "mxfp4"])
def test_hbm_layer_stages_hash_ids_and_looks_up_the_host_rows(mxfp4):
    """With layer 0 in HBM, every staging path (extend, next-chunk prefetch,
    fallback hashes) stages its hash ids, and the lookup returns the host path's
    rows, for FP8 and MXFP4 tables."""
    from sglang_tpu.models.deepseek_v41.engram_host import staged_lookup

    host, hbm, host_embed, embed = _hbm_twin(mxfp4)
    prompt = [1, 2, 3, 4, 5, 6, 7, 0, 2, 4, 6, 1, 3, 5, 7, 2, 4, 6]
    reqs = [_request(prompt, req_pool_idx=2) for _ in range(2)]
    # Chunk [0:6] on bucket 8, then [6:12] from the prefetch on bucket 16.
    for start, padded in ((0, 8), (6, 16)):
        staged = []
        for coordinator, req in zip((host, hbm), reqs):
            prefetch = coordinator._prefetch
            coordinator.prepare(
                _batch(
                    [req],
                    starts=[start],
                    lengths=[6],
                    req_pool_indices_cpu=torch.tensor([2]),
                )
            )
            if start:
                assert coordinator.hashes is prefetch.hashes
            out, uploads, _ = coordinator.stage_all(padded)
            staged.append([t.clone() for t in out])
            coordinator.record_consumers(uploads, [torch.tensor([1])])
            coordinator.finish_forward(16)
            coordinator.clear_step()
        ids = _assert_hbm_matches_host(*staged, host_embed, embed, real_rows=6)
    with pytest.raises(AssertionError):
        staged_lookup(embed, ids[:3], staged[1])

    hashes = hash_on_host(
        _reference_capture([_request(prompt)], [3], [5], NGRAM), **_tables()
    )
    staged = []
    for coordinator in (host, hbm):
        out, uploads, _ = coordinator.stage_from_hashes(hashes, 8)
        staged.append([t.clone() for t in out])
        coordinator.record_consumers(uploads, [torch.tensor([2])])
    _assert_hbm_matches_host(*staged, host_embed, embed, real_rows=5)


def test_engram_hbm_off_leaves_host_staging_unchanged(monkeypatch):
    """Off: no hook, no table upload, and the model's coordinator stages packed
    rows for every layer, byte for byte pack_rows."""
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.models.deepseek_v41 import engram_host
    from sglang_tpu.models.deepseek_v41.engram_hbm import prepare_engram_hbm

    _, embeddings, hasher = _coordinator()
    model = SimpleNamespace(
        model=SimpleNamespace(
            layers=[
                SimpleNamespace(
                    engram=SimpleNamespace(layer_hash_index=layer, embed=embed)
                )
                for layer, embed in embeddings
            ]
        ),
        _tpu_host_engram_coordinator=None,
    )
    with tpu_envs.SGLANG_TPU_DSV41_ENGRAM_HBM.override("off"):
        assert hooks.engram_hbm_hook_specs() == []
        prepare_engram_hbm(SimpleNamespace())
        coordinator = engram_host.get_or_create_coordinator(model, hasher, "cpu")
    assert coordinator.hbm_layers == frozenset()
    hashes = hash_on_host(
        _reference_capture([_request([1, 2, 3, 4])], [0], [4], NGRAM), **_tables()
    )
    staged, _, _ = coordinator.stage_from_hashes(hashes, 8)
    for (layer, embed), words in zip(embeddings, staged, strict=True):
        expected = pack_rows(
            embed.weight, embed.scale, hashes[:, layer], row_start=0, padded_tokens=8
        )
        assert torch.equal(words, expected)


def test_engram_hbm_refuses_unsupported_layouts(monkeypatch):
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.models.deepseek_v41 import engram_hbm

    ok = dict(world=8, attn_tp_size=1, attn_dp_size=8, moe_ep_size=8, pp_size=1)
    engram_hbm.check_parallel(**ok)
    for bad in (
        dict(attn_tp_size=2, attn_dp_size=4),
        dict(attn_dp_size=4),
        dict(moe_ep_size=4),
        dict(pp_size=2),
    ):
        with pytest.raises(ValueError, match="attention TP1"):
            engram_hbm.check_parallel(**{**ok, **bad})
    # The TP8 layout: one attention group over the world, any EP (layout 2: EP4).
    tp8 = dict(world=8, attn_tp_size=8, attn_dp_size=1, moe_ep_size=4, pp_size=1)
    engram_hbm.check_parallel(**tp8, tp8_layout=True)
    for bad in (dict(tp8_layout=False), dict(attn_tp_size=4), dict(pp_size=2)):
        with pytest.raises(ValueError, match="TP8 layout"):
            engram_hbm.check_parallel(**{**tp8, "tp8_layout": True, **bad})
    with pytest.raises(ValueError, match="'off', 'first' or 'all'"):
        engram_hbm.hbm_hash_indices("last", (0, 1))

    # Without shared host tables there is nothing to upload from.
    monkeypatch.setattr(engram_hbm, "_parallel_ranks", lambda: (8, 0))
    embed = SimpleNamespace(_shared=False)
    model = SimpleNamespace(
        model=SimpleNamespace(
            layers=[
                SimpleNamespace(engram=SimpleNamespace(layer_hash_index=0, embed=embed))
            ]
        )
    )
    with tpu_envs.SGLANG_TPU_DSV41_ENGRAM_HBM.override("first"):
        with pytest.raises(ValueError, match="shared host Engram tables"):
            engram_hbm.prepare_engram_hbm(model)


@pytest.mark.parametrize("mxfp4", [False, True], ids=["fp8", "mxfp4"])
def test_hbm_layer_keeps_host_rows_above_the_bucket_cap(mxfp4):
    """Buckets above SGLANG_TPU_DSV41_ENGRAM_HBM_MAX_TOKENS stage the HBM layer's
    packed host rows (extend steps keep the overlapped host pack); buckets at or
    below it stage hash ids. staged_lookup agrees with the coordinator either way."""
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.models.deepseek_v41.engram_host import (
        local_row_ids,
        staged_lookup,
    )

    host, hbm, host_embed, embed = _hbm_twin(mxfp4)
    prompt = [1, 2, 3, 4, 5, 6, 7, 0, 2, 4, 6, 1, 3, 5, 7, 2, 4, 6]
    hashes = hash_on_host(
        _reference_capture([_request(prompt)], [3], [5], NGRAM), **_tables()
    )
    with tpu_envs.SGLANG_TPU_DSV41_ENGRAM_HBM_MAX_TOKENS.override(8):
        for padded, stage_ids in ((8, True), (16, False)):
            staged = []
            for coordinator in (host, hbm):
                out, uploads, _ = coordinator.stage_from_hashes(hashes, padded)
                staged.append([t.clone() for t in out])
                coordinator.record_consumers(uploads, [torch.tensor([padded])])
            assert torch.equal(staged[1][0], staged[0][0]) is not stage_ids
            ids = local_row_ids(padded, 2, 4, "cpu")[:, 0]
            got = staged_lookup(embed, ids, staged[1])
            assert torch.equal(got, staged_lookup(host_embed, ids, staged[0]))


def _real_hasher(num_req_slots=8, image_token_id=7):
    from sglang.srt.layers.engram import EngramHasher

    tables = _tables()
    hasher = EngramHasher.__new__(EngramHasher)
    torch.nn.Module.__init__(hasher)
    hasher.max_ngram_size = NGRAM
    hasher.pad_id = tables["pad_id"]
    hasher.image_token_id = image_token_id
    for k in ("token_map", "multipliers", "primes", "offsets"):
        hasher.register_buffer(k, torch.as_tensor(tables[k], dtype=torch.int64))
    hasher.history = None
    hasher.init_history(num_req_slots=num_req_slots, device="cpu")
    return hasher


def _verify_twins():
    """Phase A (layer 0 staged as host hash ids) and phase B (layer 0 hashed on the
    device from the history mirror) coordinators over equal real hashers."""
    from sglang_tpu.models.deepseek_v41.engram_mirror import create_history_mirror

    embeddings = []
    for layer in (0, 1):
        weight, scale = _table(rows=130, seed=layer + 21)
        embeddings.append(
            (
                layer,
                SimpleNamespace(
                    weight=weight,
                    scale=scale,
                    dim=weight.shape[1],
                    mxfp4=False,
                    tpu_hash_index=layer,
                    tpu_hbm_op=None,
                ),
            )
        )
    twins = []
    for device_hash in (False, True):
        hasher = _real_hasher()
        mirror = (
            create_history_mirror(hasher, layers=(0,), device="cpu")
            if device_hash
            else None
        )
        coordinator = HostEngramCoordinator(
            hasher,
            embeddings,
            "cpu",
            hbm_layers=frozenset({0}),
            history_mirror=mirror,
        )
        twins.append((coordinator, hasher, mirror))
    return twins


def _mode(kind):
    return SimpleNamespace(
        is_decode=lambda: kind == "decode",
        is_target_verify=lambda: kind == "verify",
        is_extend=lambda: kind == "extend",
        is_extend_without_speculative=lambda: kind == "extend",
        is_idle=lambda: False,
    )


def _host_hash_fb(kind, input_ids, slots, *, positions, lens=None):
    """A forward batch host_hash_ids hashes (and commits) on the host."""
    lens_t = None if lens is None else torch.tensor(lens)
    return SimpleNamespace(
        forward_mode=_mode(kind),
        spec_info=None,
        positions=torch.tensor(positions),
        req_pool_indices=torch.tensor(slots),
        out_cache_loc=torch.arange(1, len(input_ids) + 1),
        extend_seq_lens=lens_t,
        extend_start_loc=None if lens is None else torch.cumsum(lens_t, 0) - lens_t,
        engram_history=None,
        tpu_engram_local_ids=None,
        tpu_engram_staged=None,
    )


def _verify_fb(slots, positions, block, live_seq_lens):
    return SimpleNamespace(
        forward_mode=_mode("verify"),
        spec_info=SimpleNamespace(
            draft_token_num=block, live_seq_lens_cpu=torch.tensor(live_seq_lens)
        ),
        positions=torch.tensor(positions),
        req_pool_indices=torch.tensor(slots),
        req_pool_indices_cpu=torch.tensor(slots),
        ragged_verify_layout=None,
        tpu_engram_local_ids=None,
        tpu_engram_staged=None,
    )


class _PhaseBRun:
    """Drives the phase A / phase B twins through the same steps and checks them."""

    def __init__(self):
        self.twins = _verify_twins()
        self.mirror = self.twins[1][2]
        self.device_calls = 0
        device_hash = self.mirror.verify_hash_ids

        def counted(**kwargs):
            self.device_calls += 1
            return device_hash(**kwargs)

        self.mirror.verify_hash_ids = counted

    def check_mirror(self):
        hasher = self.twins[1][1]
        assert torch.equal(self.mirror.rows, hasher.history)
        assert torch.equal(hasher.history, self.twins[0][1].history)

    @staticmethod
    def _stage(coordinator, hasher, input_ids, fb):
        from sglang_tpu.models.deepseek_v41.compile_policy import _stage_host_engram

        uploads = _stage_host_engram(coordinator, hasher, input_ids, fb)
        staged = [t.clone() for t in fb.tpu_engram_staged]
        coordinator.record_consumers(uploads, [torch.tensor([1])])
        coordinator.clear_step()
        return staged

    def extend_fast(self, reqs, starts, lengths, slots, padded):
        for coordinator, hasher, _ in self.twins:
            batch = _batch(
                reqs,
                starts=starts,
                lengths=lengths,
                req_pool_indices_cpu=torch.tensor(slots),
            )
            coordinator.prepare(batch)
            fb = SimpleNamespace(
                forward_mode=batch.forward_mode,
                tpu_engram_local_ids=None,
                tpu_engram_staged=None,
            )
            self._stage(coordinator, hasher, torch.zeros(padded, dtype=torch.int64), fb)
        self.check_mirror()

    def host_hash(self, kind, input_ids, slots, positions, lens=None):
        ids = torch.tensor(input_ids)
        for coordinator, hasher, _ in self.twins:
            fb = _host_hash_fb(kind, ids, slots, positions=positions, lens=lens)
            self._stage(coordinator, hasher, ids, fb)
        self.check_mirror()

    def verify(self, slots, base, block, live, tokens, *, device):
        from sglang_tpu.models.deepseek_v41.engram_host import verify_inputs_from_host

        positions = (np.asarray(base)[:, None] + np.arange(block)).reshape(-1)
        ids = torch.tensor(tokens)
        calls = self.device_calls
        staged = [
            self._stage(c, h, ids, _verify_fb(slots, positions, block, live))
            for c, h, _ in self.twins
        ]
        assert self.device_calls - calls == int(device)
        for a, b in zip(*staged, strict=True):
            assert torch.equal(a, b)
        self.check_mirror()
        if device:
            want = hash_on_host(
                verify_inputs_from_host(
                    self.twins[1][1].history,
                    ids,
                    torch.tensor(positions),
                    torch.tensor(slots),
                    block=block,
                    ngram=NGRAM,
                    live_seq_lens_cpu=torch.tensor(live),
                ),
                **_tables(),
                image_token_id=7,
            )[:, 0]
            assert torch.equal(staged[1][0], want.to(torch.int32).reshape(-1))

    def defer(self, verify_ids_2d, slots, commit_lens):
        for _, hasher, _ in self.twins:
            hooks.tpu_dsv41_defer_engram_commit(
                lambda *a, **kw: pytest.fail("verify commits are deferred"),
                SimpleNamespace(engram_hasher=hasher),
                verify_ids_2d=torch.tensor(verify_ids_2d),
                req_pool_indices=torch.tensor(slots),
                commit_lens=torch.tensor(commit_lens, dtype=torch.int32),
            )

    def prebuilt_write(self, slot, row):
        for _, hasher, _ in self.twins:

            def prepare_prebuilt(manager, batch, hasher=hasher):
                hasher.history[slot] = torch.tensor(row, dtype=torch.int32)

            hooks.tpu_dsv41_flush_engram_before_prebuilt(
                prepare_prebuilt,
                SimpleNamespace(engram_hasher=hasher),
                SimpleNamespace(forward_mode=SimpleNamespace(is_prebuilt=lambda: True)),
            )
        self.check_mirror()


def test_device_verify_hash_and_history_mirror_match_the_host_path():
    """Phase B: across extends (fast path and host_hash_ids), decode, verifies,
    deferred commits of every length (0 included), slot reuse and a PD prebuilt
    write, the history mirror equals the host history whenever the host has
    flushed, the device layer-0 verify ids equal hash_on_host's, and every staged
    entry equals phase A's; buckets above the HBM cap stage host rows as phase A."""
    from sglang_tpu.envs import envs as tpu_envs

    run = _PhaseBRun()
    run.extend_fast([_request([1, 2, 3, 4, 5, 6], req_pool_idx=2)], [0], [6], [2], 8)
    run.host_hash(
        "extend", [6, 0, 7, 2, 5, 0, 0, 0], [5], [0, 1, 2, 3, 4, 0, 0, 0], [5]
    )
    run.host_hash("decode", [3, 4], [2, 5], [6, 5])
    # Slot 0 pads the batch; live rows past n - 1 tokens: host-built positions.
    tokens = [1, 7, 2, 3, 4, 5, 6, 0, 0, 0, 0, 0]
    run.verify([2, 5, 0], [7, 6, 0], 4, [7, 6], tokens, device=True)
    # A live row committing nothing writes the pad row, as padding does.
    run.defer([[1, 7, 2, 3], [4, 5, 6, 0], [0, 0, 0, 0]], [2, 5, 0], [3, 0, 0])
    # A live length below n - 1: the host reads the device positions.
    tokens = [2, 2, 1, 0, 5, 3, 1, 6, 0, 0, 0, 0]
    run.verify([2, 5, 0], [10, 6, 0], 4, [10, 1], tokens, device=True)
    run.defer([[2, 2, 1, 0], [5, 3, 1, 6], [0, 0, 0, 0]], [2, 5, 0], [4, 1, 0])
    # Slot 5's request leaves; a new one reuses it after the queued commits.
    run.extend_fast([_request([4, 4, 1, 3, 2], req_pool_idx=5)], [0], [5], [5], 8)
    run.defer([[3, 1, 0, 0]], [2], [2])
    run.prebuilt_write(6, [1, 4])
    tokens = [0, 3, 7, 1, 2, 4, 0, 0]
    run.verify([2, 5, 6, 0], [12, 5, 2, 0], 2, [12, 5, 2], tokens, device=True)
    run.defer([[0, 3], [7, 1], [2, 4], [0, 0]], [2, 5, 6, 0], [2, 1, 2, 0])
    # Above the HBM bucket cap (on a bucket not staged before; the cap is fixed
    # while serving) layer 0 stages host rows.
    tokens = [1, 2, 3, 4, 5, 6, 0, 1, 2]
    with tpu_envs.SGLANG_TPU_DSV41_ENGRAM_HBM_MAX_TOKENS.override(8):
        run.verify([2, 5, 6], [14, 6, 4], 3, [14, 6, 4], tokens, device=False)
    run.verify([2, 5, 6], [14, 6, 4], 2, [14, 6, 4], tokens[:6], device=True)


def test_engram_device_hash_needs_the_first_layer_in_hbm():
    """The device hash flag without SGLANG_TPU_DSV41_ENGRAM_HBM=first refuses to
    start rather than silently staging host ids; off, no mirror is built."""
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.models.deepseek_v41 import engram_host

    _, embeddings, _ = _coordinator()

    def model():
        return SimpleNamespace(
            model=SimpleNamespace(
                layers=[
                    SimpleNamespace(
                        engram=SimpleNamespace(layer_hash_index=layer, embed=embed)
                    )
                    for layer, embed in embeddings
                ]
            ),
            _tpu_host_engram_coordinator=None,
        )

    hasher = _real_hasher()
    with tpu_envs.SGLANG_TPU_DSV41_ENGRAM_HBM_DEVICE_HASH.override(True):
        with pytest.raises(ValueError, match="ENGRAM_HBM=first"):
            engram_host.get_or_create_coordinator(model(), hasher, "cpu")
    coordinator = engram_host.get_or_create_coordinator(model(), hasher, "cpu")
    assert coordinator._history_mirror is None


def test_verify_host_hash_skips_device_layers_bit_identically():
    """stage_verify_host hashes only the layers the device did not: each layer's
    ids equal the all-layer hash's, and a skipped layer's entries are unread zeros."""
    coordinator = _verify_twins()[0][0]
    inputs = HostEngramInputs(
        tokens=np.asarray([[1, 7, 2], [4, 0, 6], [5, 5, 3]], dtype=np.int64),
        positions=np.asarray([0, 4, 9], dtype=np.int64),
    )
    full = coordinator._hash_layers(inputs, [0, 1])
    assert torch.equal(full, hash_on_host(inputs, **_tables(), image_token_id=7))
    late = coordinator._hash_layers(inputs, [1])
    assert torch.equal(late[:, 1], full[:, 1])
    assert not late[:, 0].any()


def _all_hbm_twins(mxfp4=False):
    """A host-path coordinator (every layer packed on the host) and an "all" one
    (both layers in HBM shards, both hashed on the device from the history
    mirror), over equal real hashers and equal table bytes."""
    from sglang_tpu.models.deepseek_v41.engram_hbm import attach_shard
    from sglang_tpu.models.deepseek_v41.engram_mirror import create_history_mirror

    host_embeds, hbm_embeds = [], []
    for layer in (0, 1):
        weight, scale = _table(rows=130, seed=layer + 21, mxfp4=mxfp4)
        host_embeds.append(
            (
                layer,
                SimpleNamespace(
                    weight=weight,
                    scale=scale,
                    dim=128,
                    mxfp4=mxfp4,
                    tpu_hash_index=layer,
                    tpu_hbm_op=None,
                ),
            )
        )
        embed = torch.nn.Module()
        embed.weight, embed.scale = weight, scale
        embed.dim, embed.tpu_hash_index = 128, layer
        embed.mxfp4 = mxfp4
        attach_shard(
            embed,
            hash_index=layer,
            column_bounds=tuple(
                int(x) for x in np.cumsum([0, *_tables()["primes"][layer].ravel()])
            ),
            world=1,
            rank=0,
            device="cpu",
            build_op=_fake_build_op,
        )
        hbm_embeds.append((layer, embed))
    host_hasher, hbm_hasher = _real_hasher(), _real_hasher()
    mirror = create_history_mirror(hbm_hasher, layers=(0, 1), device="cpu")
    host = HostEngramCoordinator(host_hasher, host_embeds, "cpu")
    hbm = HostEngramCoordinator(
        hbm_hasher,
        hbm_embeds,
        "cpu",
        hbm_layers=frozenset({0, 1}),
        history_mirror=mirror,
    )
    return (
        [(host, host_hasher, None), (hbm, hbm_hasher, mirror)],
        host_embeds,
        hbm_embeds,
    )


class _AllHbmRun(_PhaseBRun):
    """Drives the host-path and "all" twins through the same steps. Host
    writers (extends, decode, PD prebuilt) flush both twins, so check_mirror
    holds after them; a verify flushes only the host twin."""

    # engram_host functions that read or stage host Engram for a verify.
    HOST_READS = (
        "flush_engram_commits",
        "start_engram_read",
        "finish_engram_read",
        "_read_to_host",
        "hash_on_host",
        "pack_rows",
        "fill_hash_rows",
    )

    def __init__(self, mxfp4=False):
        self.twins, self.host_embeds, self.hbm_embeds = _all_hbm_twins(mxfp4)
        self.mirror = self.twins[1][2]
        self.device_calls = 0
        device_hash = self.mirror.verify_hash_ids

        def counted(**kwargs):
            self.device_calls += 1
            return device_hash(**kwargs)

        self.mirror.verify_hash_ids = counted

    def verify(self, slots, base, block, live, tokens, *, device, drains=False):
        from sglang_tpu.models.deepseek_v41 import engram_host
        from sglang_tpu.models.deepseek_v41.engram_host import (
            local_row_ids,
            staged_lookup,
            verify_inputs_from_host,
        )

        positions = (np.asarray(base)[:, None] + np.arange(block)).reshape(-1)
        ids = torch.tensor(tokens)
        (host, host_hasher, _), (hbm, hbm_hasher, _) = self.twins
        host_staged = self._stage(
            host, host_hasher, ids, _verify_fb(slots, positions, block, live)
        )
        calls, host_reads = self.device_calls, []

        def spy(name):
            original = getattr(engram_host, name)

            def call(*a, **kw):
                host_reads.append(name)
                return original(*a, **kw)

            return patch.object(engram_host, name, call)

        patches = [spy(name) for name in self.HOST_READS]
        for p in patches:
            p.start()
        try:
            hbm_staged = self._stage(
                hbm, hbm_hasher, ids, _verify_fb(slots, positions, block, live)
            )
        finally:
            for p in patches:
                p.stop()
        assert self.device_calls - calls == int(device)
        if not device:
            # Above the cap: both layers packed on the host, as the host twin.
            assert "flush_engram_commits" in host_reads
            for a, b in zip(host_staged, hbm_staged, strict=True):
                assert torch.equal(a, b)
            self.check_mirror()
            return
        # A drain only submits a non-blocking read of the queued commits.
        assert host_reads == (["start_engram_read", "_read_to_host"] if drains else [])
        # The host twin just flushed every commit; the mirror holds them all.
        assert torch.equal(self.mirror.rows, host_hasher.history)
        want = hash_on_host(
            verify_inputs_from_host(
                host_hasher.history,
                ids,
                torch.tensor(positions),
                torch.tensor(slots),
                block=block,
                ngram=NGRAM,
                live_seq_lens_cpu=torch.tensor(live),
            ),
            **_tables(),
            image_token_id=7,
        )
        padded = len(tokens)
        for layer in (0, 1):
            assert torch.equal(
                hbm_staged[layer], want[:, layer].to(torch.int32).reshape(-1)
            )
            rows = local_row_ids(padded, 2, 4, "cpu")[:, layer]
            got = staged_lookup(self.hbm_embeds[layer][1], rows, hbm_staged)
            assert torch.equal(
                got, staged_lookup(self.host_embeds[layer][1], rows, host_staged)
            )


@pytest.mark.parametrize("mxfp4", [False, True], ids=["fp8", "mxfp4"])
def test_engram_hbm_all_verify_reads_no_host_engram(monkeypatch, mxfp4):
    """SGLANG_TPU_DSV41_ENGRAM_HBM=all: a verify stages both layers' device hash
    ids, bit-identical to hash_on_host, whose HBM lookup gives the host path's
    rows, with no host Engram read (no flush, read, host hash, pack or fill). Its
    commits stay queued until the next host writer (extend, decode, prebuilt)
    flushes them, after which the mirror equals the host history; queued
    commits past _DRAIN_COMMITS drain without blocking and land in order;
    buckets above the HBM cap stage both layers from the host."""
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.models.deepseek_v41 import engram_host

    run = _AllHbmRun(mxfp4)
    hbm_hasher = run.twins[1][1]
    run.extend_fast([_request([1, 2, 3, 4, 5, 6], req_pool_idx=2)], [0], [6], [2], 8)
    run.host_hash(
        "extend", [6, 0, 7, 2, 5, 0, 0, 0], [5], [0, 1, 2, 3, 4, 0, 0, 0], [5]
    )
    run.host_hash("decode", [3, 4], [2, 5], [6, 5])
    tokens = [1, 7, 2, 3, 4, 5, 6, 0, 0, 0, 0, 0]
    run.verify([2, 5, 0], [7, 6, 0], 4, [7, 6], tokens, device=True)
    run.defer([[1, 7, 2, 3], [4, 5, 6, 0], [0, 0, 0, 0]], [2, 5, 0], [3, 0, 0])
    tokens = [2, 2, 1, 0, 5, 3, 1, 6, 0, 0, 0, 0]
    run.verify([2, 5, 0], [10, 6, 0], 4, [10, 1], tokens, device=True)
    run.defer([[2, 2, 1, 0], [5, 3, 1, 6], [0, 0, 0, 0]], [2, 5, 0], [4, 1, 0])
    assert len(engram_host._PENDING_COMMITS[hbm_hasher]) == 2
    # Slot 5's request leaves; the new one's extend applies both queued commits
    # first, then writes its row and re-uploads the mirror.
    run.extend_fast([_request([4, 4, 1, 3, 2], req_pool_idx=5)], [0], [5], [5], 8)
    assert not engram_host.has_pending_engram_commits(hbm_hasher)

    # A decode with no host writer: the third queued commit starts a drain.
    monkeypatch.setattr(engram_host, "_DRAIN_COMMITS", 3)
    tokens = [0, 3, 7, 1, 2, 4, 0, 0]
    for step in range(4):
        base = [12 + 2 * step, 5, 2, 0]
        run.verify(
            [2, 5, 6, 0], base, 2, base[:3], tokens, device=True, drains=step == 3
        )
        run.defer([[0, 3], [7, 1], [2, 4], [0, 0]], [2, 5, 6, 0], [2, 1, 0, 0])
        tokens = tokens[2:] + tokens[:2]
    # Three queued at the fourth verify drained; the fourth commit queued after.
    assert hbm_hasher in engram_host._DRAINS
    assert len(engram_host._PENDING_COMMITS[hbm_hasher]) == 1
    run.prebuilt_write(6, [1, 4])
    assert not engram_host.has_pending_engram_commits(hbm_hasher)
    run.defer([[3, 1, 0, 0]], [2], [2])
    run.host_hash("decode", [5, 1], [2, 6], [21, 3])

    # Above the HBM bucket cap (on a bucket not staged before) both layers
    # stage host rows; the next HBM-bucket verify is device-only again.
    tokens = [1, 2, 3, 4, 5, 6, 0, 1, 2]
    with tpu_envs.SGLANG_TPU_DSV41_ENGRAM_HBM_MAX_TOKENS.override(8):
        run.verify([2, 5, 6], [22, 6, 4], 3, [22, 6, 4], tokens, device=False)
    run.verify([2, 5, 6], [22, 6, 4], 2, [22, 6, 4], tokens[:6], device=True)


def test_engram_hbm_all_refusals_and_upload(monkeypatch):
    """ "all" puts every Engram layer in HBM and needs the device hash.
    prepare_engram_hbm uploads a shard per layer and the coordinator's mirror
    hashes both."""
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.models.deepseek_v41 import engram_hbm, engram_host

    assert engram_hbm.hbm_hash_indices("all", (1, 0)) == (0, 1)
    assert engram_hbm.hbm_hash_indices("first", (0, 1)) == (0,)
    engram_hbm.check_mode(mode="all", device_hash=True)
    engram_hbm.check_mode(mode="first", device_hash=False)
    with pytest.raises(ValueError, match="DEVICE_HASH=1"):
        engram_hbm.check_mode(mode="all", device_hash=False)

    _, host_embeds, _ = _all_hbm_twins()
    embeds = []
    for layer, source in host_embeds:
        embed = torch.nn.Module()
        embed.weight, embed.scale, embed.dim = source.weight, source.scale, source.dim
        embed.mxfp4 = False
        embed._shared = True
        embed.tpu_hbm_op = None
        embeds.append(embed)
    primes = _tables()["primes"]
    model = SimpleNamespace(
        model=SimpleNamespace(
            layers=[
                SimpleNamespace(engram=None),
                *(
                    SimpleNamespace(
                        engram=SimpleNamespace(
                            layer_hash_index=i,
                            embed=embed,
                            q_weight=torch.empty(0),
                        )
                    )
                    for i, embed in enumerate(embeds)
                ),
            ],
            engram_layout=SimpleNamespace(
                column_bounds=lambda i: tuple(
                    int(x) for x in np.cumsum([0, *primes[i].ravel()])
                )
            ),
        ),
        _tpu_host_engram_coordinator=None,
    )
    monkeypatch.setattr(engram_hbm, "_parallel_ranks", lambda: (1, 0))
    monkeypatch.setattr(
        engram_hbm,
        "attach_shard",
        functools.partial(engram_hbm.attach_shard, build_op=_fake_build_op),
    )
    with tpu_envs.SGLANG_TPU_DSV41_ENGRAM_HBM.override("all"):
        with pytest.raises(ValueError, match="DEVICE_HASH=1"):
            engram_hbm.prepare_engram_hbm(model)
        assert all(embed.tpu_hbm_op is None for embed in embeds)
        with tpu_envs.SGLANG_TPU_DSV41_ENGRAM_HBM_DEVICE_HASH.override(True):
            engram_hbm.prepare_engram_hbm(model)
            assert all(embed.tpu_hbm_op is _fake_hbm_op for embed in embeds)
            for embed, layer in zip(embeds, (0, 1)):
                assert embed.tpu_hbm_table.shape[0] == int(primes[layer].sum())
            coordinator = engram_host.get_or_create_coordinator(
                model, _real_hasher(), "cpu"
            )
            # The boot self-test runs the attached op: wrong rows refuse to start.
            monkeypatch.setattr(
                engram_hbm,
                "attach_shard",
                functools.partial(
                    engram_hbm.attach_shard,
                    build_op=lambda *key: lambda *a: _fake_hbm_op(*a) * 0,
                ),
            )
            with pytest.raises(RuntimeError, match="boot self-test, layer 0"):
                engram_hbm.prepare_engram_hbm(model)
    assert coordinator.hbm_layers == frozenset({0, 1})
    assert coordinator._history_mirror.layers == (0, 1)


def test_engram_hbm_attach_shard_uploads_mxfp4_rows():
    """An MXFP4 table uploads its [rows, dim / 2] E2M1 pairs and E8M0 scales as
    int32 words and builds the MXFP4 op; an FP8 table uploads uint8 bytes; a row
    width that does not match the format is refused."""
    from sglang_tpu.models.deepseek_v41.engram_hbm import attach_shard

    weight, scale = _table(rows=50, dim=128, seed=9, mxfp4=True)
    built = []

    def embed_of(mxfp4):
        embed = torch.nn.Module()
        embed.weight, embed.scale, embed.dim, embed.mxfp4 = weight, scale, 128, mxfp4
        return embed

    embed = embed_of(True)
    nbytes = attach_shard(
        embed,
        hash_index=1,
        column_bounds=(0, 20, 50),
        world=2,
        rank=1,
        device="cpu",
        build_op=lambda *key: built.append(key) or "op",
    )
    assert embed.tpu_hbm_op == "op" and built[0][2:] == (128, True)
    # int32 words of the host bytes, bitcast at upload.
    assert embed.tpu_hbm_table.dtype == embed.tpu_hbm_scales.dtype == torch.int32
    assert torch.equal(embed.tpu_hbm_table.view(torch.uint8), weight[20:50])
    assert torch.equal(
        embed.tpu_hbm_scales.view(torch.uint8), scale.view(torch.uint8)[20:50]
    )
    assert nbytes == 30 * (64 + 4)
    # FP8 shards stay uint8 (its lookup exchanges bytes).
    fp8_weight, fp8_scale = _table(rows=50, dim=128, seed=9)
    fp8 = torch.nn.Module()
    fp8.weight, fp8.scale, fp8.dim, fp8.mxfp4 = fp8_weight, fp8_scale, 128, False
    attach_shard(
        fp8,
        hash_index=1,
        column_bounds=(0, 20, 50),
        world=2,
        rank=1,
        device="cpu",
        build_op=lambda *key: "op",
    )
    assert fp8.tpu_hbm_table.dtype == fp8.tpu_hbm_scales.dtype == torch.uint8
    assert torch.equal(fp8.tpu_hbm_table, fp8_weight.view(torch.uint8)[20:50])
    with pytest.raises(ValueError, match="row width"):
        attach_shard(
            embed_of(False),
            hash_index=1,
            column_bounds=(0, 20, 50),
            world=2,
            rank=1,
            device="cpu",
            build_op=lambda *key: "op",
        )


class _VerifyShimRun:
    """The Engram shim over a phase-B coordinator, with a stand-in verify graph
    that records what it sees and spies on the staging steps (one shared log)."""

    def __init__(self):
        from sglang_tpu.compilation.compiled_forward_shim import CompiledForwardShim
        from sglang_tpu.models.deepseek_v41 import engram_host
        from sglang_tpu.models.deepseek_v41.compile_policy import (
            DeepseekV4DecoderTpuCompilePolicy,
            _EngramCompiledForwardShim,
        )

        (self.twin, _, _), (coordinator, hasher, _) = _verify_twins()
        self.coordinator, self.log, self.seen = coordinator, [], {}
        for name in ("stage_verify_device", "stage_verify_host"):
            method = getattr(coordinator, name)

            def spy(*a, _name=name, _method=method, **kw):
                self.log.append(_name)
                return _method(*a, **kw)

            setattr(coordinator, name, spy)
        flush = engram_host.flush_engram_commits

        def flush_spy(*a, **kw):
            self.log.append("flush")
            return flush(*a, **kw)

        self.patches = [
            patch.object(engram_host, "flush_engram_commits", flush_spy),
            patch.object(
                engram_host,
                "start_engram_read",
                self._spy("read_start", engram_host.start_engram_read),
            ),
            patch.object(
                engram_host,
                "finish_engram_read",
                self._spy("read_done", engram_host.finish_engram_read),
            ),
            # The base shim's padding is out of scope: call the graph as is.
            patch.object(
                CompiledForwardShim,
                "_forward",
                lambda s, fn, ids, pos, fb, *a, **kw: fn(ids, pos, fb, *a, **kw),
            ),
        ]

        model = SimpleNamespace(_tpu_host_engram_coordinator=coordinator)
        policy = object.__new__(DeepseekV4DecoderTpuCompilePolicy)
        policy.model_runner = SimpleNamespace(model=model, device="cpu")
        policy._engram_hasher = hasher
        self.shim = object.__new__(_EngramCompiledForwardShim)
        self.shim.policy = policy

    def _spy(self, name, fn):
        def spy(*a, **kw):
            self.log.append(name)
            return fn(*a, **kw)

        return spy

    def single(self, ids, pos, fb):
        self.log.append("single")
        self.seen["single"] = [t.clone() for t in fb.tpu_engram_staged]
        return _FakeLogitsOutput(next_token_logits=torch.ones(ids.shape[0], 4))

    def verify(self):
        """One verify through this shim; returns its output and the rows phase A's
        plain staging builds for the same step."""
        from sglang_tpu.models.deepseek_v41.compile_policy import _stage_host_engram

        block, slots, live = 4, [2, 5, 0], [7, 6]
        positions = (np.asarray([7, 6, 0])[:, None] + np.arange(block)).reshape(-1)
        ids = torch.tensor([1, 7, 2, 3, 4, 5, 6, 0, 0, 0, 0, 0])
        fb = _verify_fb(slots, positions, block, live)
        for p in self.patches:
            p.start()
        try:
            out = self.shim._forward(self.single, ids, fb.positions, fb)
        finally:
            for p in reversed(self.patches):
                p.stop()
        assert fb.tpu_engram_staged is None and fb.tpu_engram_local_ids is None
        twin_fb = _verify_fb(slots, positions, block, live)
        _stage_host_engram(self.twin, self.twin._hasher, ids, twin_fb)
        return out, list(twin_fb.tpu_engram_staged)


def test_verify_shim_stages_every_layer_before_the_single_graph():
    """A verify through the Engram shim: one graph, launched after every layer
    is staged, on the rows phase A's plain staging builds."""
    run = _VerifyShimRun()
    _, want = run.verify()
    assert run.log == ["stage_verify_device", "stage_verify_host", "flush", "single"]
    for got, ref in zip(run.seen["single"], want, strict=True):
        assert torch.equal(got, ref)


def _traced_stage(coordinator, log):
    """Log each layer's upload start and activation on ``coordinator``."""
    start = coordinator._start_layer_upload

    def traced_start(layer_index, padded_tokens, hashes):
        log.append(("start", layer_index))
        upload = start(layer_index, padded_tokens, hashes)
        activate = upload.activate

        def traced_activate():
            log.append(("activate", layer_index))
            return activate()

        upload.activate = traced_activate
        return upload

    coordinator._start_layer_upload = traced_start


def _split_hashes():
    return hash_on_host(
        _reference_capture([_request([1, 2, 3, 4])], [0], [4], NGRAM), **_tables()
    )


def test_stage_layers_without_defer_keeps_its_order_and_result():
    """SGLANG_TPU_DSV41_ENGRAM_SPLIT off (empty defer): every layer is started,
    then every layer is activated, and every layer's words are returned."""
    hashes = _split_hashes()
    coordinator, embeddings, _ = _coordinator()
    log = []
    _traced_stage(coordinator, log)
    staged, uploads, num_cols = coordinator.stage_from_hashes(hashes, 8)
    assert log == [("start", 0), ("start", 1), ("activate", 0), ("activate", 1)]
    assert len(staged) == len(uploads) == 2
    assert num_cols == hashes.shape[2]
    assert coordinator.finish_deferred() is None
    for (layer, embed), words in zip(embeddings, staged, strict=True):
        want = torch.empty_like(words)
        pack_rows(
            embed.weight,
            embed.scale,
            hashes[:, layer],
            row_start=0,
            padded_tokens=8,
            out=want,
        )
        assert torch.equal(words, want)


def test_stage_layers_defers_the_split_layer_until_finish():
    """defer={1}: layer 1 is neither packed nor uploaded before the head; finish
    stages it and returns every layer's words, equal to staging without defer."""
    hashes = _split_hashes()
    reference, _, _ = _coordinator()
    want, _, _ = reference.stage_from_hashes(hashes, 8)

    coordinator, _, _ = _coordinator()
    log = []
    _traced_stage(coordinator, log)
    head, head_uploads, _ = coordinator.stage_from_hashes(
        hashes, 8, defer=frozenset({1})
    )
    assert log == [("start", 0), ("activate", 0)]
    assert len(head) == len(head_uploads) == 1
    assert torch.equal(head[0], want[0])

    staged, tail_uploads = coordinator.finish_deferred()
    assert log[2:] == [("start", 1), ("activate", 1)]
    assert len(tail_uploads) == 1
    assert len(head_uploads) + len(tail_uploads) == len(want)
    assert staged[0] is head[0]
    for got, ref in zip(staged, want, strict=True):
        assert torch.equal(got, ref)
    assert set(coordinator._active_uploads) == {0, 1}
    assert coordinator.finish_deferred() is None


def test_discarded_deferred_stage_reserves_nothing():
    """A forward that fails before its tail: the next staging call drops the
    deferred stage, and layer 1 never took a slot for it."""
    hashes = _split_hashes()
    coordinator, _, _ = _coordinator()
    log = []
    _traced_stage(coordinator, log)
    coordinator.stage_from_hashes(hashes, 8, defer=frozenset({1}))
    coordinator.discard_deferred()
    assert coordinator.finish_deferred() is None
    assert ("start", 1) not in log
    assert 1 not in coordinator._active_uploads


def _deferred_verify_coordinator(monkeypatch, log):
    """A coordinator whose verify takes the deferred device-only-head path:
    layer 0 device-hashed, layer 1 left to the host (defer={1})."""
    coordinator, _, _ = _coordinator()
    coordinator._hasher = object()
    l0 = torch.zeros(8, dtype=torch.int32)
    monkeypatch.setattr(
        coordinator, "stage_verify_device", lambda input_ids, fb: {0: l0}
    )
    monkeypatch.setattr(engram_host, "_count_verify", lambda device_only: None)
    monkeypatch.setattr(
        engram_host,
        "start_engram_read",
        lambda hasher, also_read: log.append("start_read") or ("read", also_read),
    )

    def finish_read(read):
        log.append("finish_read")
        return [t.clone() for t in read[1]]

    monkeypatch.setattr(engram_host, "finish_engram_read", finish_read)
    monkeypatch.setattr(
        engram_host,
        "flush_engram_commits",
        lambda *a, **kw: log.append("flush") or [torch.zeros(8)],
    )

    def stage_verify_host(input_ids, fb, *, device_entries, input_ids_cpu=None):
        log.append(("stage_verify_host", input_ids_cpu is not None))
        return (l0, l0), ["up1"], 2

    monkeypatch.setattr(coordinator, "stage_verify_host", stage_verify_host)
    return coordinator, l0


def test_deferred_verify_reads_before_the_head(monkeypatch):
    """SGLANG_TPU_DSV41_ENGRAM_SPLIT, TARGET_VERIFY with a device-hashed head:
    the draft-token read is submitted by stage_verify (before the head is
    queued), and finish_deferred waits for that read instead of reading again
    behind the head program."""
    log = []
    coordinator, l0 = _deferred_verify_coordinator(monkeypatch, log)
    input_ids = torch.arange(8)
    head, uploads, _ = coordinator.stage_verify(
        input_ids, SimpleNamespace(), defer=frozenset({1})
    )
    assert log == ["start_read"]
    assert head == (l0,) and uploads == []
    staged, tail_uploads = coordinator.finish_deferred()
    assert log == ["start_read", "finish_read", ("stage_verify_host", True)]
    assert tail_uploads == ["up1"] and len(staged) == 2
    assert "flush" not in log


def test_discarded_deferred_verify_applies_its_commits(monkeypatch):
    """A split verify whose forward fails: discard_deferred still waits for the
    started read and applies the commits it took off the queue."""
    log = []
    coordinator, _ = _deferred_verify_coordinator(monkeypatch, log)
    coordinator.stage_verify(torch.arange(8), SimpleNamespace(), defer=frozenset({1}))
    coordinator.discard_deferred()
    assert log == ["start_read", "finish_read"]
    assert coordinator.finish_deferred() is None
