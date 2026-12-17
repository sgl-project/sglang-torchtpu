# SPDX-License-Identifier: Apache-2.0
"""Unit tests for H1 Pre-L01 verify prologue optimizations:
- SGLANG_TPU_DSV41_VERIFY_ROPE_DEDUP (6x -> 1x per-table RoPE dedup)
- SGLANG_TPU_DSV41_VERIFY_META_PREP_FUSED (1-kernel verify metadata + ring-SWA + Engram prep)

Covers default-off + cache-key invariants, flag-off invariance, 100%-bitwise parity across
r6/r12/r24 + multi-request + 64/256-token page-boundary crossings + edge positions,
l2_mk_program pre-gathered StepOperands parity, SWA write preservation, and compatibility
with SHARED_ROPE_ROWS=1 and LEAN_VERIFY=1 / LEAN_VERIFY_TABLE_SOURCES=1.
"""

import contextlib
import os
from types import SimpleNamespace

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from sglang.srt.model_executor.forward_batch_info import ForwardMode  # noqa: E402
from sglang.test.ci.ci_register import register_cpu_ci  # noqa: E402
from sglang_tpu import compile_cache  # noqa: E402
from sglang_tpu.dsv4 import verify_prel01_prep as vp  # noqa: E402
from sglang_tpu.dsv4.rope import cos_sin_rows  # noqa: E402
from sglang_tpu.envs import envs as tpu_envs  # noqa: E402
from sglang_tpu.models.deepseek_v41 import (  # noqa: E402
    attention_backend as ab,
    draft_step_start,
    engram_device_history as edh,
    l2_mk_program as mk_prog,
)
from sglang_tpu.models.deepseek_v41.kernels import engram_hash  # noqa: E402
from sglang_tpu.models.deepseek_v41.kernels.csa2.cache import (  # noqa: E402
    prepare_swa_metadata,
)
from sglang_tpu.models.deepseek_v41.kernels.l2_mk_segment import (  # noqa: E402
    EXPERTS,
    LANE,
    MAX_SELECTED,
    StepOperands,
    prepare_step,
)
from sglang_tpu.models.deepseek_v41.ops.csa2 import _inverse_rope  # noqa: E402

register_cpu_ci(est_time=90, suite="base-a-test-cpu")


def _bits(x) -> np.ndarray:
    a = np.asarray(x)
    return a.view(np.dtype(f"u{a.dtype.itemsize}"))


def _make_lane_table(max_pos: int = 4096, seed: int = 0) -> torch.Tensor:
    assert max_pos % 16 == 0
    rng = np.random.default_rng(seed)
    return torch.from_numpy(rng.standard_normal((max_pos // 2, 128)).astype(np.float32))


def _make_verify_inputs(
    tokens: int,
    requests: int,
    ring_columns: int,
    *,
    pad_tail: int = 0,
    seed: int = 0,
):
    rng = np.random.default_rng(seed)
    positions = np.zeros((tokens,), dtype=np.int32)
    out_cache_loc = np.zeros((tokens,), dtype=np.int32)
    host_rows = np.full((tokens,), -1, dtype=np.int32)
    starts = np.zeros((requests + 1,), dtype=np.int32)
    slots = rng.integers(1, 32, size=(requests,), dtype=np.int32)
    minimum = rng.integers(0, 128, size=(requests,), dtype=np.int32)

    live_total = tokens - pad_tail
    per_req = live_total // requests
    rem = live_total % requests
    cur = 0
    for r in range(requests):
        cnt = per_req + (1 if r < rem else 0)
        starts[r] = cur
        # Cross both 64-token SWA page and 256-token full page boundaries!
        base_p = 253 + r * 61
        for k in range(cnt):
            positions[cur + k] = base_p + k
            out_cache_loc[cur + k] = 1024 + (cur + k) * 4
            host_rows[cur + k] = r
        cur += cnt
    starts[requests] = cur
    return positions, out_cache_loc, host_rows, slots, starts, minimum


def _make_engram_inputs(tokens: int, slots: np.ndarray, starts: np.ndarray, seed: int = 0):
    rng = np.random.default_rng(seed)
    L, N, H = 2, 4, 8
    V = 1024  # multiple of 128 -> exercises all_dma too!
    pad_id = 99091
    image_id = 129264
    mm_shift = 1000000
    token_map = rng.integers(0, pad_id, size=(V,), dtype=np.int32)
    mult = rng.integers(1, 10**12, size=(L, N), dtype=np.int64)
    pool_p = np.array(
        [16777213, 16777199, 11, 13, 65521, 1000003, 9999991, 257], dtype=np.int64
    )
    primes_raw = rng.choice(pool_p, size=(L, N - 1, H))
    offsets_raw = np.concatenate(
        [
            np.zeros((L, 1), dtype=np.int64),
            np.cumsum(primes_raw.reshape(L, -1), axis=1)[:, :-1],
        ],
        axis=1,
    )
    tm, limbs, primes, offsets = engram_hash.hash_tables(
        token_map, mult, primes_raw, offsets_raw, pad_id=pad_id
    )
    history = rng.integers(0, V, size=(65, N - 1), dtype=np.int32)
    history[slots[0], 0] = -1  # negative sentinel in history
    input_ids = rng.integers(0, V, size=(tokens,), dtype=np.int32)
    input_ids[0] = image_id  # image sentinel
    if tokens >= 3:
        input_ids[2] = mm_shift + 5  # multimodal pad sentinel
    e_starts = starts[:-1].copy()
    e_lens = (starts[1:] - starts[:-1]).copy()
    return (
        tm,
        limbs,
        primes,
        offsets,
        history,
        input_ids,
        e_starts,
        e_lens,
        pad_id,
        image_id,
        mm_shift,
    )


# =============================================================================
# 1. Default-off flags, compile-cache keying, and flag-off invariance
# =============================================================================


def test_flags_default_off_and_compile_cache_keyed():
    assert tpu_envs.SGLANG_TPU_DSV41_VERIFY_ROPE_DEDUP.get() is False
    assert tpu_envs.SGLANG_TPU_DSV41_VERIFY_META_PREP_FUSED.get() is False
    assert ab._verify_rope_dedup_enabled() is False
    assert ab._verify_meta_prep_fused_enabled() is False

    # Both flags change the compiled TPU graph, so they MUST remain keyed (F-0086).
    lgc_path = os.path.join(
        os.path.dirname(compile_cache.__file__),
        "compilation",
        "lowered_graph_cache.py",
    )
    lgc_src = open(lgc_path).read()
    for name in (
        "SGLANG_TPU_DSV41_VERIFY_ROPE_DEDUP",
        "SGLANG_TPU_DSV41_VERIFY_META_PREP_FUSED",
    ):
        assert name not in compile_cache._ENV_FIELDS_NOT_KEYED
        assert name not in lgc_src


def test_metadata_pytree_unchanged_and_scratch_resets():
    for field_name in ("rope_rows_even", "rope_rows_padded", "inverse_rope_padded"):
        assert field_name not in ab._METADATA_INPUT_FIELDS

    i32 = lambda n: torch.zeros(n, dtype=torch.int32)  # noqa: E731
    md = ab.DSV41TPUForwardMetadata(
        positions=torch.arange(6, dtype=torch.int32),
        query_start_loc=torch.tensor([0, 6], dtype=torch.int32),
        token_rows=i32(6),
        token_req_pool=i32(6),
        valid=torch.ones(6, dtype=torch.bool),
        compress_valid=torch.ones(6, dtype=torch.bool),
        out_cache_loc=i32(6),
        full_pages=torch.zeros(1, 1, dtype=torch.int32),
        swa_pages=torch.zeros(1, 4, dtype=torch.int32),
        swa_minimum=i32(1),
        low_ratio={},
    )
    md.rope_rows_even[1] = torch.zeros(6, 64)
    md.rope_rows_padded[1] = torch.zeros(16, 64)
    md.inverse_rope_padded[1] = torch.zeros(16, 2, 128)
    leaves, tree = jax.tree_util.tree_flatten(md)
    rebuilt = jax.tree_util.tree_unflatten(tree, leaves)
    assert rebuilt.rope_rows_even == {}
    assert rebuilt.rope_rows_padded == {}
    assert rebuilt.inverse_rope_padded == {}


# =============================================================================
# 2. RoPE 6x -> 1x dedup: bitwise parity + single-gather caching + MK StepOperands
# =============================================================================


@pytest.mark.parametrize("tokens", [6, 12, 24])
def test_rope_prep_pallas_and_torch_bitwise_with_edge_positions(tokens):
    P = 2048  # max_pos = 4096
    rng = np.random.default_rng(tokens)
    t0 = rng.standard_normal((P, 128)).astype(np.float32)
    tc = rng.standard_normal((P, 128)).astype(np.float32)
    pos = rng.integers(0, 2 * P, size=(tokens,), dtype=np.int32)
    pos[:6] = np.array([0, 1, 2 * P - 2, 2 * P - 1, -1, 2 * P + 7], dtype=np.int32)
    even_pos = np.where((pos % 2) == 1, pos - 1, pos).astype(np.int32)
    g = ((tokens + 15) // 16) * 16

    for tbl in (t0, tc):
        want_rr = cos_sin_rows(jnp.asarray(tbl), jnp.asarray(pos)).astype(jnp.float32)
        want_rre = cos_sin_rows(jnp.asarray(tbl), jnp.asarray(even_pos)).astype(jnp.float32)
        want_rrp = cos_sin_rows(
            jnp.asarray(tbl), jnp.pad(jnp.asarray(pos), ((0, g - tokens),))
        ).astype(jnp.float32)
        want_ir = _inverse_rope(jnp.asarray(tbl), jnp.asarray(pos))
        want_irp = jnp.pad(want_ir, ((0, g - tokens), (0, 0), (0, 0)))

        # Pallas single-table kernel (interpret)
        got = vp.verify_rope_prep_pallas(jnp.asarray(tbl), jnp.asarray(pos), interpret=True)
        for a, b in zip(got, (want_rr, want_rre, want_rrp, want_ir, want_irp)):
            np.testing.assert_array_equal(_bits(a), _bits(b))

        # Torch CPU bridge
        got_t = vp.torch_verify_rope_prep(torch.from_numpy(tbl), torch.from_numpy(pos))
        for a, b in zip(got_t, (want_rr, want_rre, want_rrp, want_ir, want_irp)):
            np.testing.assert_array_equal(_bits(a.numpy()), _bits(b))

    # Paired 2-table Pallas kernel (interpret)
    r0, rc = vp.verify_rope_prep_pair_pallas(
        jnp.asarray(t0), jnp.asarray(tc), jnp.asarray(pos), interpret=True
    )
    for tbl, got_pair in ((t0, r0), (tc, rc)):
        ref = vp.verify_rope_prep_jax(jnp.asarray(tbl), jnp.asarray(pos))
        for a, b in zip(got_pair, ref):
            np.testing.assert_array_equal(_bits(a), _bits(b))


def test_backend_rope_dedup_gathers_once_for_both_tables(monkeypatch):
    t0 = _make_lane_table(4096, seed=1)
    tc = _make_lane_table(4096, seed=2)
    pos = torch.tensor([0, 1, 253, 254, 255, 256], dtype=torch.int32)
    md = SimpleNamespace(
        positions=pos,
        rope_rows={},
        rope_rows_even={},
        rope_rows_padded={},
        inverse_rope={},
        inverse_rope_padded={},
    )
    backend = SimpleNamespace(
        _shared_rope_rows_on=True,
        _verify_rope_dedup_on=True,
        rope_owners={0: SimpleNamespace(freqs_cis=t0), 2: SimpleNamespace(freqs_cis=tc)},
    )
    backend._store_rope_bundle = ab.DSV41TPUAttnBackend._store_rope_bundle
    for method in (
        "_unique_lane_rope_tables",
        "_ensure_verify_rope_bundle",
        "_shared_rope_rows_even",
        "_shared_rope_rows_padded",
        "_attention_cos_sin_padded",
        "_attention_cos_sin",
    ):
        setattr(backend, method, getattr(ab.DSV41TPUAttnBackend, method).__get__(backend))

    pair_calls = []
    orig_pair = vp.torch_verify_rope_prep_pair

    def tracked_pair(a, b, p):
        pair_calls.append((id(a), id(b), p.shape[0]))
        return orig_pair(a, b, p)

    monkeypatch.setattr(vp, "torch_verify_rope_prep_pair", tracked_pair)

    # First consumer triggers ONE paired gather for both tables.
    inv0 = backend._attention_cos_sin(t0, md)
    # Every subsequent consumer across L0-1, L2-39, ratio-2 compressor, and MK prepare_step hits cache!
    assert backend._shared_rope_rows_padded(t0, md) is md.rope_rows_padded[id(t0)]
    assert backend._attention_cos_sin_padded(t0, md) is md.inverse_rope_padded[id(t0)]
    assert backend._attention_cos_sin(tc, md) is md.inverse_rope[id(tc)]
    assert backend._shared_rope_rows_even(tc, md) is md.rope_rows_even[id(tc)]
    assert backend._shared_rope_rows_padded(tc, md) is md.rope_rows_padded[id(tc)]
    assert backend._attention_cos_sin_padded(tc, md) is md.inverse_rope_padded[id(tc)]
    assert inv0 is md.inverse_rope[id(t0)]
    assert len(pair_calls) == 1


@pytest.mark.parametrize("tokens,requests", [(6, 1), (12, 2), (24, 4)])
@pytest.mark.parametrize("trow", [False, True])
def test_l2_mk_program_pre_gathered_step_operands_bitwise(tokens, requests, trow):
    rng = np.random.default_rng(tokens * 10 + int(trow))
    t0 = rng.standard_normal((2048, 128)).astype(np.float32)
    pos = rng.integers(0, 4096, size=(tokens,), dtype=np.int32)
    starts = np.arange(0, tokens + 1, tokens // requests, dtype=np.int32)
    swa_meta = rng.integers(0, 200, size=(requests, 6), dtype=np.int32)
    scales = rng.standard_normal((tokens, 512)).astype(np.float32)
    counts = rng.integers(0, 512, size=(tokens,), dtype=np.int32)
    n_live = np.array([tokens], dtype=np.int32)

    inv_rope = _inverse_rope(jnp.asarray(t0), jnp.asarray(pos))
    ref_step = prepare_step(
        jnp.asarray(pos),
        jnp.asarray(t0),
        inv_rope,
        jnp.asarray(starts),
        jnp.asarray(swa_meta),
        jnp.asarray(scales),
        jnp.asarray(counts),
        n_live=jnp.asarray(n_live),
        trow=trow,
    )

    _, _, r_pad, _, inv_pad = vp.verify_rope_prep_pallas(
        jnp.asarray(t0), jnp.asarray(pos), interpret=True
    )
    # Mirror l2_mk_program.py's pre-gathered StepOperands construction:
    g = -(-tokens // 16) * 16
    assert r_pad.shape == (g, 64) and inv_pad.shape == (g, 2, 128)
    scal = jnp.concatenate([
        jnp.asarray(pos),
        jnp.asarray(starts),
        jnp.asarray(swa_meta).reshape(-1),
        jnp.asarray(counts),
        jnp.asarray(n_live).reshape(1),
    ])
    mscale = (
        jnp.asarray(scales).reshape(tokens * (MAX_SELECTED // LANE), LANE)
        if trow
        else jnp.pad(jnp.asarray(scales), ((0, g - tokens), (0, 0)))
    )
    got_step = StepOperands(
        scal=scal,
        cos_sin=r_pad.astype(jnp.float32),
        inv_rope=inv_pad.astype(jnp.float32),
        mscale=mscale,
        rbias=jnp.zeros((tokens, EXPERTS), jnp.float32),
        counts_given=True,
        swa_cols=swa_meta.shape[1] - 2,
    )
    for name in ("scal", "cos_sin", "inv_rope", "mscale", "rbias"):
        np.testing.assert_array_equal(
            _bits(getattr(got_step, name)), _bits(getattr(ref_step, name))
        )
    assert got_step.counts_given == ref_step.counts_given
    assert got_step.swa_cols == ref_step.swa_cols


# =============================================================================
# 3. Verify metadata + ring-SWA + Engram hash + Mega kernel bitwise parity
# =============================================================================


@pytest.mark.parametrize(
    "tokens,requests,ring_columns,pad_tail",
    [
        (6, 1, 256, 0),
        (6, 1, 2048, 2),
        (12, 2, 1024, 0),
        (12, 2, 2048, 3),
        (24, 4, 2048, 0),
        (24, 4, 4096, 5),
    ],
)
def test_meta_prep_and_mega_kernels_bitwise_with_page_crossings(
    tokens, requests, ring_columns, pad_tail
):
    pos, out_loc, hrows, slots, starts, minimum = _make_verify_inputs(
        tokens, requests, ring_columns, pad_tail=pad_tail, seed=tokens + pad_tail
    )
    # Exact unfused ring SWA reference
    logical = np.arange(ring_columns, dtype=np.int32)[None, :]
    swa_pages = slots[:, None] * 4 + 4 + (logical % 4)
    want_swa_meta, want_swa_bounds, raw_recs = prepare_swa_metadata(
        jnp.asarray(swa_pages),
        jnp.asarray(starts),
        jnp.asarray(pos),
        jnp.asarray(minimum),
        page_size=64,
        page_stride=64,
        row_offset=0,
        non_causal=False,
        onehot_requests=True,
    )
    want_valid = (hrows >= 0) & (out_loc > 0)
    want_swa_recs = np.where(want_valid, np.asarray(raw_recs), -1).astype(np.int32)
    # Verify SWA write records are preserved for every valid token (never skipped!)
    assert int(np.sum(want_swa_recs >= 0)) == int(np.sum(want_valid))

    got_meta = vp.verify_meta_prep_pallas(
        jnp.asarray(pos),
        jnp.asarray(out_loc),
        jnp.asarray(hrows),
        jnp.asarray(slots),
        jnp.asarray(starts),
        jnp.asarray(minimum),
        ring_columns=ring_columns,
        ratios=(1, 2),
        non_causal=False,
        interpret=True,
    )
    np.testing.assert_array_equal(np.asarray(got_meta[2]), want_valid)
    np.testing.assert_array_equal(np.asarray(got_meta[4]), np.asarray(want_swa_meta))
    np.testing.assert_array_equal(np.asarray(got_meta[5]), np.asarray(want_swa_bounds))
    np.testing.assert_array_equal(np.asarray(got_meta[6]), want_swa_recs)

    # Also test Engram hash + both mega kernels (regular + all_dma)!
    (
        tm,
        limbs,
        primes,
        offsets,
        history,
        input_ids,
        e_starts,
        e_lens,
        pad_id,
        image_id,
        mm_shift,
    ) = _make_engram_inputs(tokens, slots, starts, seed=tokens + 99)
    pos_e = pos.copy()
    pos_e[0] = 1  # lookback past seq start
    want_eh = edh.verify_hash_ids(
        jnp.asarray(tm),
        jnp.asarray(limbs),
        jnp.asarray(primes),
        jnp.asarray(offsets),
        jnp.asarray(history),
        jnp.asarray(slots),
        jnp.asarray(input_ids),
        jnp.asarray(pos_e),
        jnp.asarray(e_starts),
        jnp.asarray(e_lens),
        pad_id=pad_id,
        image_token_id=image_id,
        mm_pad_shift=mm_shift,
    )
    got_eh = vp.verify_engram_hash_pallas(
        jnp.asarray(tm),
        jnp.asarray(limbs),
        jnp.asarray(primes),
        jnp.asarray(offsets),
        jnp.asarray(history),
        jnp.asarray(slots),
        jnp.asarray(input_ids),
        jnp.asarray(pos_e),
        jnp.asarray(e_starts),
        jnp.asarray(e_lens),
        pad_id=pad_id,
        image_token_id=image_id,
        mm_pad_shift=mm_shift,
        interpret=True,
    )
    np.testing.assert_array_equal(np.asarray(got_eh), np.asarray(want_eh))

    t0 = _make_lane_table(4096, seed=7).numpy()
    tc = _make_lane_table(4096, seed=8).numpy()
    # Test the overlapped 2-kernel split (meta+2xRoPE + Engram) AND the 1-kernel mega!
    mr_meta, mr_r0, mr_rc = vp.verify_meta_and_rope_prep_pallas(
        jnp.asarray(pos_e),
        jnp.asarray(out_loc),
        jnp.asarray(hrows),
        jnp.asarray(slots),
        jnp.asarray(starts),
        jnp.asarray(minimum),
        jnp.asarray(t0),
        jnp.asarray(tc),
        ring_columns=ring_columns,
        ratios=(1, 2),
        non_causal=False,
        interpret=True,
    )
    m_meta, m_r0, m_rc, m_eh = vp.verify_prel01_mega_pallas(
        jnp.asarray(pos_e),
        jnp.asarray(out_loc),
        jnp.asarray(hrows),
        jnp.asarray(slots),
        jnp.asarray(starts),
        jnp.asarray(minimum),
        jnp.asarray(t0),
        jnp.asarray(tc),
        jnp.asarray(tm),
        jnp.asarray(limbs),
        jnp.asarray(primes),
        jnp.asarray(offsets),
        jnp.asarray(history),
        jnp.asarray(slots),
        jnp.asarray(input_ids),
        jnp.asarray(e_starts),
        jnp.asarray(e_lens),
        ring_columns=ring_columns,
        ratios=(1, 2),
        non_causal=False,
        pad_id=pad_id,
        image_token_id=image_id,
        mm_pad_shift=mm_shift,
        interpret=True,
    )
    np.testing.assert_array_equal(np.asarray(m_eh), np.asarray(want_eh))
    ref_meta = vp.verify_meta_prep_jax(
        jnp.asarray(pos_e),
        jnp.asarray(out_loc),
        jnp.asarray(hrows),
        jnp.asarray(slots),
        jnp.asarray(starts),
        jnp.asarray(minimum),
        ring_columns=ring_columns,
        ratios=(1, 2),
        non_causal=False,
    )
    for got_m, got_r0, got_rc in ((mr_meta, mr_r0, mr_rc), (m_meta, m_r0, m_rc)):
        for idx in (0, 1, 2, 4, 5, 6):
            np.testing.assert_array_equal(np.asarray(got_m[idx]), np.asarray(ref_meta[idx]))
        for tbl, got_r in ((t0, got_r0), (tc, got_rc)):
            ref_r = vp.verify_rope_prep_jax(jnp.asarray(tbl), jnp.asarray(pos_e))
            for a, b in zip(got_r, ref_r):
                np.testing.assert_array_equal(_bits(a), _bits(b))
    # Verify pre-packed Engram constant parity (JAX vs Torch).
    lp_j, po_j = vp.pack_engram_hash_consts(
        jnp.asarray(limbs), jnp.asarray(primes), jnp.asarray(offsets)
    )
    lp_t, po_t = vp.pack_engram_hash_consts_torch(
        torch.from_numpy(limbs), torch.from_numpy(primes), torch.from_numpy(offsets)
    )
    np.testing.assert_array_equal(lp_t.numpy(), np.asarray(lp_j))
    np.testing.assert_array_equal(po_t.numpy(), np.asarray(po_j))


# =============================================================================
# 4. End-to-end bind_forward_metadata integration (flag-off vs fused + Engram restore)
# =============================================================================


@pytest.mark.parametrize("rope_dedup", [False, True])
def test_bind_forward_metadata_fused_matches_unfused_and_restores_engram(rope_dedup):
    tokens, requests, ring_columns = 12, 2, 1024
    pos, out_loc, hrows, slots, starts, minimum = _make_verify_inputs(
        tokens, requests, ring_columns, pad_tail=2, seed=17
    )
    (
        tm,
        limbs,
        primes,
        offsets,
        history,
        input_ids,
        e_starts,
        e_lens,
        pad_id,
        image_id,
        mm_shift,
    ) = _make_engram_inputs(tokens, slots, starts, seed=23)
    t0 = _make_lane_table(4096, seed=11)
    tc = _make_lane_table(4096, seed=12)

    dev_map = {
        "host_rows": torch.from_numpy(hrows),
        "req_pool_indices": torch.from_numpy(slots),
        "query_start_loc": torch.from_numpy(starts),
        "swa_minimum": torch.from_numpy(minimum),
    }
    buffers, layout = ab._lift_layout(dev_map, ring_columns=ring_columns, ratios=(1, 2))
    cpu_ops = edh._cpu_ops(pad_row=64, pad_id=pad_id, image_token_id=image_id)
    stage_prog = edh._VerifyStageProgram(cpu_ops["verify"])
    stage_inputs = edh.VerifyStageInputs(
        stage_prog,
        (
            torch.from_numpy(tm),
            torch.from_numpy(limbs),
            torch.from_numpy(primes),
            torch.from_numpy(offsets),
            torch.from_numpy(history),
            torch.from_numpy(slots),
            torch.from_numpy(input_ids),
            torch.from_numpy(pos),
            torch.from_numpy(e_starts),
            torch.from_numpy(e_lens),
        ),
    )

    def make_md():
        md = ab.DSV41TPUForwardMetadata(
            positions=None,
            query_start_loc=None,
            token_rows=None,
            token_req_pool=None,
            valid=None,
            compress_valid=None,
            out_cache_loc=None,
            full_pages=torch.zeros(requests, 4, dtype=torch.int32),
            swa_pages=None,
            swa_minimum=None,
            low_ratio={
                1: ab.LowRatioMetadata(None, None, torch.zeros(requests, 4, dtype=torch.int32)),
                2: ab.LowRatioMetadata(None, None, torch.zeros(requests, 2, dtype=torch.int32)),
            },
            engram=(torch.arange(tokens, dtype=torch.int32), stage_inputs),
        )
        md.rows_in_trace = draft_step_start.RowsInTrace(
            torch.from_numpy(pos), torch.from_numpy(out_loc), buffers, layout
        )
        return md

    class _StubBackend(ab.DSV41TPUAttnBackend):
        def __init__(self, fused: bool, r_dedup: bool):
            self.is_dspark_draft = False
            self._shared_rope_rows_on = True
            self._verify_rope_dedup_on = r_dedup
            self._verify_meta_prep_fused_on = fused
            self.rope_owners = {
                0: SimpleNamespace(freqs_cis=t0),
                2: SimpleNamespace(freqs_cis=tc),
            }
            self.forward_metadata = None

        @contextlib.contextmanager
        def _base_bind(self, md):
            prev = self.forward_metadata
            self.forward_metadata = md
            try:
                yield
            finally:
                self.forward_metadata = prev

    # Run unfused reference vs fused path via bind_forward_metadata
    md_ref = make_md()
    ab.fill_row_fields(md_ref, md_ref.rows_in_trace.expand(ab._row_fields_tensors))
    md_ref.rows_in_trace = None
    ref_swa_meta, _, ref_raw_recs = prepare_swa_metadata(
        jnp.asarray(md_ref.swa_pages.numpy()),
        jnp.asarray(md_ref.query_start_loc.numpy()),
        jnp.asarray(md_ref.positions.numpy()),
        jnp.asarray(md_ref.swa_minimum.numpy()),
        page_size=64,
        page_stride=64,
        row_offset=0,
        non_causal=False,
        onehot_requests=True,
    )
    ref_swa_recs = np.where(md_ref.valid.numpy(), np.asarray(ref_raw_recs), -1).astype(np.int32)
    ref_engram_words = stage_inputs.words()

    md_fused = make_md()
    b_fused = _StubBackend(fused=True, r_dedup=rope_dedup)
    with tpu_envs.SGLANG_TPU_DSV41_VERIFY_META_PREP_FUSED.override(True):
        with tpu_envs.SGLANG_TPU_DSV41_VERIFY_ROPE_DEDUP.override(rope_dedup):
            # Invoke _try_fused_verify_prel01 directly as bind_forward_metadata does
            done = b_fused._try_fused_verify_prel01(md_fused, md_fused.rows_in_trace)
            assert done is True
            with edh.expand_carried_stage(md_fused):
                got_engram_words = md_fused.engram[1]
            # Context exit restored original VerifyStageInputs!
            assert md_fused.engram[1] is stage_inputs

    assert torch.equal(md_fused.positions, md_ref.positions)
    assert torch.equal(md_fused.token_rows, md_ref.token_rows)
    assert torch.equal(md_fused.token_req_pool, md_ref.token_req_pool)
    assert torch.equal(md_fused.valid, md_ref.valid)
    assert torch.equal(md_fused.compress_valid, md_ref.compress_valid)
    assert torch.equal(md_fused.out_cache_loc, md_ref.out_cache_loc)
    assert torch.equal(md_fused.query_start_loc, md_ref.query_start_loc)
    assert torch.equal(md_fused.swa_minimum, md_ref.swa_minimum)
    for r in (1, 2):
        assert torch.equal(md_fused.low_ratio[r].out_loc, md_ref.low_ratio[r].out_loc)
        assert torch.equal(md_fused.low_ratio[r].lengths, md_ref.low_ratio[r].lengths)
    np.testing.assert_array_equal(md_fused.swa_meta.numpy(), np.asarray(ref_swa_meta))
    np.testing.assert_array_equal(md_fused.swa_write_records.numpy(), ref_swa_recs)
    # Zero swa_pages materialized!
    assert md_fused.swa_pages is None
    for got_w, ref_w in zip(got_engram_words, ref_engram_words, strict=True):
        assert torch.equal(got_w, ref_w)
    if rope_dedup:
        assert id(t0) in md_fused.rope_rows_padded
        assert id(tc) in md_fused.rope_rows_even
        assert id(tc) in md_fused.inverse_rope_padded


def test_tpu_jax_op_signatures_have_explicit_return_annotations(monkeypatch):
    """All 6 cpu_export_jax_op bridges must have explicit jax.Array param and
    return annotations accepted by torch_tpu._internal.pallas._verify_signature."""
    import inspect
    import sys
    import types
    import typing

    captured = []

    class _StubOp:
        def register_fake(self, fn):
            return fn

    stub_mod = types.ModuleType("sglang_tpu.pallas_jax_op")

    def _capture(name, fn, **_kw):
        captured.append((name, inspect.signature(fn, follow_wrapped=False)))
        return _StubOp()

    stub_mod.cpu_export_jax_op = _capture
    monkeypatch.setitem(sys.modules, "sglang_tpu.pallas_jax_op", stub_mod)

    factories = (
        vp._tpu_rope_prep_op,
        vp._tpu_rope_prep_pair_op,
        vp._tpu_meta_prep_op,
        vp._tpu_meta_rope_prep_op,
        vp._tpu_engram_hash_op,
        vp._tpu_engram_hash_packed_op,
    )
    for f in factories:
        f.cache_clear()
    try:
        vp._tpu_rope_prep_op()
        vp._tpu_rope_prep_pair_op()
        for ratios in ((), (1,), (1, 2)):
            vp._tpu_meta_prep_op(16, ratios, False)
            vp._tpu_meta_rope_prep_op(16, ratios, False)
        vp._tpu_engram_hash_op(0, None, 0)
        vp._tpu_engram_hash_packed_op(3, 3, 8, 0, None, 0)
    finally:
        for f in factories:
            f.cache_clear()

    expected_arities = {
        "dsv41_verify_rope_prep": 5,
        "dsv41_verify_rope_prep_pair": 10,
        "dsv41_verify_meta_prep_c16_rnone_nc0": 6,
        "dsv41_verify_meta_rope_prep_c16_rnone_nc0": 16,
        "dsv41_verify_meta_prep_c16_r1_nc0": 8,
        "dsv41_verify_meta_rope_prep_c16_r1_nc0": 18,
        "dsv41_verify_meta_prep_c16_r1_2_nc0": 10,
        "dsv41_verify_meta_rope_prep_c16_r1_2_nc0": 20,
        "dsv41_verify_engram_hash_p0_imgnone": 1,
        "dsv41_verify_engram_hash_pk_l3_n3_h8_p0_imgnone": 1,
    }
    assert len(captured) == len(expected_arities)
    for full_name, sig in captured:
        short = full_name.split("::", 1)[1]
        for p in sig.parameters.values():
            assert p.annotation is jax.Array, f"{full_name} param {p.name}: {p.annotation!r}"
        ret = sig.return_annotation
        assert ret is not inspect.Signature.empty, f"{full_name} missing return annotation"
        arity = expected_arities[short]
        if arity == 1:
            assert ret is jax.Array, f"{full_name} return: {ret!r}"
        else:
            assert typing.get_origin(ret) is tuple, f"{full_name} return: {ret!r}"
            args = typing.get_args(ret)
            assert len(args) == arity and all(a is jax.Array for a in args), (
                f"{full_name} expected {arity} jax.Array, got {args!r}"
            )


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))
