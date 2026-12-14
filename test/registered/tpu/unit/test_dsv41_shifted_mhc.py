# SPDX-License-Identifier: Apache-2.0
"""Shifted mHC TorchTPU bridge against the unfused DeepSeek-V4.1 computation."""

import importlib.util
import sys
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
import torch.nn.functional as F

from sglang.test.ci.ci_register import register_tpu_ci
from sglang_tpu.models.deepseek_v41.kernels.mhc import shifted_post_pre_rms as kernel
from sglang_tpu.models.deepseek_v41.ops import mhc as ops
from sglang_tpu.pallas_export import get_pallas_tpu_device_kind

register_tpu_ci(
    est_time=300,
    suite="stage-a-test-tpu-unit",
    chips=1,
    labels=["singlehost", "deepseek-v4.1-flash", "accuracy", "compile"],
)

M, D = 4, 5120
RMS_EPS, HC_EPS, NORM_EPS, SINKHORN_ITERS = 1e-6, 1e-6, 1e-6, 20
RTOLS = (2**-7, 1e-4, 1e-4, 2**-6, 1e-4)


def test_weight_packing_matches_source_layout():
    weight = torch.randn(24, M * D, generator=torch.Generator().manual_seed(23))
    packed = ops.pack_mix_weight(weight)
    with jax.default_device(jax.devices("cpu")[0]):
        jax_packed = kernel.pack_mix_weight(jnp.asarray(weight.numpy()))
    assert packed.shape == (M * D, 128) and packed.is_contiguous()
    assert packed.dtype == torch.bfloat16
    np.testing.assert_array_equal(
        packed.float().numpy(), np.asarray(jax_packed, np.float32)
    )


def test_direct_weight_update_refreshes_the_retained_buffer(monkeypatch):
    model = torch.nn.Module()
    model.layer = torch.nn.Module()
    model.layer.hc_attn_fn = torch.nn.Parameter(
        torch.zeros((M * (M + 2), M * D)), requires_grad=False
    )
    model.layer.norm = torch.nn.Module()
    model.layer.attn_hc = SimpleNamespace(
        fn=model.layer.hc_attn_fn, norm=model.layer.norm
    )
    retained = ops.pack_mix_weight(model.layer.hc_attn_fn)
    model.layer.norm.register_buffer(
        "_tpu_shifted_mhc_mix_weight", retained, persistent=False
    )
    monkeypatch.setattr(ops, "_shifted_op", object())
    model.layer.hc_attn_fn.fill_(0.1)
    ops.refresh_shifted_mhc_after_direct_update(
        model, [("layer.hc_attn_fn", model.layer.hc_attn_fn)]
    )
    assert model.layer.norm._tpu_shifted_mhc_mix_weight is retained
    torch.testing.assert_close(retained, ops.pack_mix_weight(model.layer.hc_attn_fn))


@pytest.fixture(scope="module")
def tpu():
    if importlib.util.find_spec("torch_tpu") is None:
        pytest.skip("requires TorchTPU (#2367)")
    import torch_tpu  # noqa: F401

    if get_pallas_tpu_device_kind() != "TPU7x":
        pytest.skip("the imported Pallas kernel requires TPU7x (vllm-torchtpu #2876)")
    ops.register_shifted_mhc_op()
    return torch.device("tpu")


def _unfused(y, residual, pre, post, comb, fn, scale, base, norm):
    from sglang.srt.models.deepseek_v4 import _hc_split_sinkhorn_torch

    updated = (
        post[..., None] * y[:, None, :]
        + (comb[..., None] * residual[:, :, None, :]).sum(dim=1)
    ).to(y.dtype)
    flat = updated.flatten(1).float()
    mixes = F.linear(flat, fn) * torch.rsqrt(flat.square().mean(-1, True) + RMS_EPS)
    next_pre, next_post, next_comb = _hc_split_sinkhorn_torch(
        mixes[:, None, :], scale, base, M, SINKHORN_ITERS, HC_EPS
    )
    combined = (pre[..., None] * updated).sum(dim=1).to(y.dtype).float()
    normalized = (
        combined * torch.rsqrt(combined.square().mean(-1, True) + NORM_EPS) * norm
    ).to(y.dtype)
    return (
        updated,
        next_post[:, 0, :, None],
        next_comb[:, 0],
        normalized,
        next_pre[:, 0],
    )


def _case(tokens, *, noncancelling=False, near_zero=False, seed=42):
    rng = torch.Generator().manual_seed(seed)

    def normal(*shape):
        return torch.randn(shape, generator=rng)

    y = (normal(tokens, D) * 0.5).bfloat16()
    residual = (normal(tokens, M, D) * 0.5).bfloat16()
    if noncancelling:
        # Use noncancelling activations for the per-element rounding budget.
        # The signed cases use the end-to-end relative L2 budget because BF16
        # rounding of the intermediate residual can dominate near-zero values.
        y, residual = y.abs(), residual.abs()
    pre = normal(tokens, M).sigmoid() + HC_EPS
    post = normal(tokens, M).sigmoid() * 2
    comb = normal(tokens, M, M).softmax(-1)
    fn = normal(M * (M + 2), M * D) * 0.01
    scale = torch.tensor([0.1, 0.2, 0.3])
    base = normal(M * (M + 2)) * 0.1
    norm = (1 + 0.1 * normal(D)).bfloat16()
    if near_zero:
        y, residual = y / 512, residual / 512
    if tokens == 2048:
        # The real prefill graph can pad a 2044-row workload to this bucket.
        y[-4:].zero_()
        residual[-4:].zero_()
    return y, residual, pre, post, comb, fn, scale, base, norm


def _boundary(fn, scale, base, norm, device):
    from sglang.srt.models.deepseek_v4_mhc import HcConfig, HcNextBoundary, HcSubLayer

    norm_module = torch.nn.Module()
    norm_module.register_parameter("weight", torch.nn.Parameter(norm.to(device)))
    norm_module.variance_epsilon = NORM_EPS
    norm_module.register_buffer(
        "_tpu_shifted_mhc_mix_weight",
        ops.pack_mix_weight(fn).to(device),
        persistent=False,
    )
    cfg = HcConfig(M, SINKHORN_ITERS, HC_EPS, RMS_EPS, D, True, False)
    next_hc = HcSubLayer(
        cfg, fn.to(device), scale.to(device), base.to(device), norm_module
    )
    next_boundary = HcNextBoundary(norm_module, False, True, next_hc)
    return next_hc, next_boundary


def _outputs(state):
    next_pre, next_post, next_comb = state.stats
    return state.residual, next_post[..., None], next_comb, state.input.rows, next_pre


OUTPUT_NAMES = ("residual", "next_post", "next_comb", "normalized", "next_pre")


def _check_outputs(actual, reference, *, check_elements=False):
    for name, actual_tensor, expected, rtol in zip(
        OUTPUT_NAMES, actual, reference, RTOLS, strict=True
    ):
        assert actual_tensor.shape == expected.shape, name
        assert actual_tensor.dtype == expected.dtype, name
        got = actual_tensor.cpu().float()
        expected = expected.float()
        assert got.isfinite().all(), name
        diff = (got - expected).abs()
        if check_elements:
            bound = torch.maximum(got.abs(), expected.abs()) * rtol + 1e-6
            assert (diff <= bound).all(), (name, (diff - bound).amax().item())
        denom = torch.linalg.vector_norm(expected).clamp_min(1e-12)
        error = torch.linalg.vector_norm(diff) / denom
        assert error <= 2e-3, (name, error.item())


@pytest.mark.parametrize(
    ("tokens", "check_elements"),
    [
        (16, True),
        (240, True),
        (32, False),
        (48, False),
        (64, False),
        (96, False),
        (288, False),
        (384, False),
        (512, False),
        (1024, False),
        (2048, False),
        (8192, False),
    ],
)
def test_fused_boundary_matches_unfused_torch(tpu, tokens, check_elements):
    y, residual, pre, post, comb, fn, scale, base, norm = _case(
        tokens, noncancelling=check_elements
    )
    ref = _unfused(y, residual, pre, post, comb, fn, scale, base, norm)
    hc, boundary = _boundary(fn, scale, base, norm, tpu)
    coeffs = tuple(tensor.to(tpu) for tensor in (pre, post, comb))
    state = ops.fused_boundary(hc, y.to(tpu), residual.to(tpu), coeffs, boundary, hc)
    assert state is not None and state.pre is coeffs[0]
    _check_outputs(_outputs(state), ref, check_elements=check_elements)


@pytest.mark.parametrize("tokens", [5, 6, 12, 20, 40, 80])
def test_lower_row_floor_pads_small_seams(tpu, tokens, monkeypatch):
    monkeypatch.setenv("SGLANG_TPU_DSV41_SHIFTED_MHC_MIN_ROWS", "1")
    y, residual, pre, post, comb, fn, scale, base, norm = _case(
        tokens, noncancelling=True
    )
    ref = _unfused(y, residual, pre, post, comb, fn, scale, base, norm)
    hc, boundary = _boundary(fn, scale, base, norm, tpu)
    coeffs = tuple(tensor.to(tpu) for tensor in (pre, post, comb))
    state = ops.fused_boundary(hc, y.to(tpu), residual.to(tpu), coeffs, boundary, hc)
    assert state is not None and state.pre is coeffs[0]
    _check_outputs(_outputs(state), ref, check_elements=True)


def test_direct_trace_chains_boundaries_and_reuses_updated_packed_buffer(tpu):
    from sglang_tpu.compilation.direct_compile import direct_compile

    y, residual, pre, post, comb, fn, scale, base, norm = _case(288, near_zero=True)
    hc, boundary = _boundary(fn, scale, base, norm, tpu)
    norm_module = hc.norm

    def chain(y, residual, pre, post, comb, scale, base):
        live_hc = hc._replace(scale=scale, base=base)
        outputs = []
        for _ in range(3):
            state = ops.fused_boundary(
                live_hc, y, residual, (pre, post, comb), boundary, live_hc
            )
            assert state is not None and state.pre is pre
            outputs.append(_outputs(state))
            y, residual = state.input.rows, state.residual
            pre, post, comb = state.stats
        return tuple(outputs)

    compiled = direct_compile(
        chain,
        model=norm_module,
        specialization_key=lambda *args: args[0].shape,
        name="test/shifted_mhc_chain",
        spmd_safe=True,
    )
    inputs = tuple(
        tensor.to(tpu) for tensor in (y, residual, pre, post, comb, scale, base)
    )

    def check(weight):
        results = compiled(*inputs)
        ref_args = (y, residual, pre, post, comb)
        for actual in results:
            ref = _unfused(*ref_args, weight, scale, base, norm)
            _check_outputs(actual, ref)
            streams, next_post, next_comb, normalized, next_pre = ref
            ref_args = (normalized, streams, next_pre, next_post.squeeze(-1), next_comb)
        return results

    before = check(fn)
    retained = norm_module._tpu_shifted_mhc_mix_weight
    updated_fn = -fn
    ops._refresh_packed_buffer(hc._replace(fn=updated_fn.to(tpu)))
    assert norm_module._tpu_shifted_mhc_mix_weight is retained
    after = check(updated_fn)
    assert len(compiled.cache) == 1
    assert not torch.equal(before[0][-1].cpu(), after[0][-1].cpu())


@pytest.mark.parametrize("tokens", [0, 8, 15, 40])
def test_unsupported_token_bucket_falls_back(tpu, tokens):
    cfg = SimpleNamespace(mult=M, hidden=D)
    hc = SimpleNamespace(cfg=cfg)
    y = torch.empty((tokens, D), device=tpu, dtype=torch.bfloat16)
    assert ops.fused_boundary(hc, y, None, None, None, None) is None


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))


def _seam_inputs(tokens, qa, seed=7):
    keys = jax.random.split(jax.random.key(seed), 12)
    normal = jax.random.normal
    args = (
        (normal(keys[0], (tokens, D)) * 0.5).astype(jnp.bfloat16),
        (normal(keys[1], (tokens, M * D)) * 0.5).astype(jnp.bfloat16),
        jax.nn.sigmoid(normal(keys[2], (tokens, M))) * 2,
        jax.nn.softmax(normal(keys[3], (tokens, M, M)), axis=-1),
        (normal(keys[4], (M * D, 128)) * 0.01).astype(jnp.bfloat16),
        jnp.array([0.1, 0.2, 0.3], jnp.float32),
        normal(keys[5], (M * (M + 2),)) * 0.1,
        jax.nn.sigmoid(normal(keys[6], (tokens, M))) + HC_EPS,
        (1 + 0.1 * normal(keys[7], (D,))).astype(jnp.bfloat16),
    )
    if qa:
        args += (
            (normal(keys[8], (D, 1792)) * 8).astype(jnp.float8_e4m3fn),
            jax.random.uniform(keys[9], (1792,), minval=1e-4, maxval=1e-3),
            1 + 0.1 * normal(keys[10], (1280,)),
            1 + 0.1 * normal(keys[11], (512,)),
        )
    return args


def _seam_chain(qa, *args):
    """Three chained seams: each takes the previous value, residual and gates."""
    from sglang_tpu.models.deepseek_v41 import qa_chain_op

    y, residual, post, comb, packed, scale, base, pre, norm = args[:9]
    results = []
    for _ in range(3):
        if qa:
            outs = qa_chain_op._boundary_qa(
                y,
                residual,
                post,
                comb,
                packed,
                scale,
                base,
                pre,
                norm,
                *args[9:],
                RMS_EPS,
                HC_EPS,
                SINKHORN_ITERS,
                NORM_EPS,
                1280,
                1e-6,
            )
        else:
            outs = kernel._shifted_jax(
                y,
                residual,
                post,
                comb,
                packed,
                scale,
                base,
                pre,
                norm,
                RMS_EPS,
                HC_EPS,
                SINKHORN_ITERS,
                NORM_EPS,
            )
        residual, post, comb, y, pre = outs[:5]
        results.extend(outs)
    return results


@pytest.mark.parametrize(
    "tokens,six_rows,qa",
    [(t, False, False) for t in (16, 48, 64)]
    + [(t, True, qa) for t in (6, 12, 24) for qa in (False, True)]
    + [(t, False, True) for t in (16, 48)],
)
def test_unpinned_seam_inputs_are_bitwise_identical(tokens, six_rows, qa, monkeypatch):
    """SGLANG_TPU_DSV41_DECODE_VMEM_SEAM only moves x's memory space: three
    chained seams return the same bits as the HBM-pinned form."""
    if jax.default_backend() != "tpu" or "7" not in jax.devices()[0].device_kind:
        pytest.skip("TPU7x JAX backend (TPU CI)")
    from sglang_tpu.envs import envs as tpu_envs

    monkeypatch.setenv("SGLANG_TPU_DSV41_MHC_SIX_ROWS", "1" if six_rows else "0")
    args = _seam_inputs(tokens, qa)
    outs = []
    for on in (False, True):
        with tpu_envs.SGLANG_TPU_DSV41_DECODE_VMEM_SEAM.override(on):
            outs.append(jax.jit(lambda *a: _seam_chain(qa, *a))(*args))
    for ref, got in zip(*outs, strict=True):
        assert ref.shape == got.shape and ref.dtype == got.dtype
        np.testing.assert_array_equal(
            np.ascontiguousarray(ref).view(np.uint8),
            np.ascontiguousarray(got).view(np.uint8),
        )


# The served torch_tpu compile disables XLA excess precision; JAX defaults keep it.
_AS_SERVED = {"xla_allow_excess_precision": False}


@pytest.mark.parametrize("tokens", [1024, 2048, 4096])
def test_late_prep_large_is_bitwise_as_served(tokens, monkeypatch):
    """SGLANG_TPU_DSV41_MHC_LATE_PREP_LARGE only moves tile 0's gate prep inside
    the seam kernel (after the first activation tiles land, at >= 2048 rows):
    three chained seams compiled as served (xla_allow_excess_precision=False)
    return the same bits with the flag off and on. At 1024 rows the flag does not
    apply (control: same program). A changed input changes the outputs (positive
    control)."""
    if jax.default_backend() != "tpu" or "7" not in jax.devices()[0].device_kind:
        pytest.skip("TPU7x JAX backend (TPU CI)")
    from sglang_tpu.envs import envs as tpu_envs

    monkeypatch.setenv("SGLANG_TPU_DSV41_MHC_SIX_ROWS", "0")
    args = _seam_inputs(tokens, False, seed=29)
    outs = []
    for on in (False, True):
        with tpu_envs.SGLANG_TPU_DSV41_MHC_LATE_PREP_LARGE.override(on):
            assert kernel._early_prep(tokens) == (not on or tokens < 2048)
            run = jax.jit(
                lambda *a: _seam_chain(False, *a), compiler_options=_AS_SERVED
            )
            outs.append(jax.block_until_ready(run(*args)))
            if on:
                changed = list(args)
                changed[0] = changed[0].at[1, 7].set(-changed[0][1, 7] + 1)
                control = jax.block_until_ready(run(*changed))
    for ref, got in zip(*outs, strict=True):
        assert ref.shape == got.shape and ref.dtype == got.dtype
        np.testing.assert_array_equal(
            np.ascontiguousarray(ref).view(np.uint8),
            np.ascontiguousarray(got).view(np.uint8),
        )
    assert not np.array_equal(
        np.ascontiguousarray(control[0]).view(np.uint8),
        np.ascontiguousarray(outs[1][0]).view(np.uint8),
    ), "positive control"


def _poison_vmem(megabytes=48):
    """Fill most of VMEM with 0x11 bytes (finite in fp8 e4m3fn, bf16 and f32), so
    a later kernel that reads a weight chunk it never waited for computes on
    them instead of the bytes an earlier kernel left at the same offset."""
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    rows, block = megabytes * 1024 * 1024 // (128 * 4), 512

    def kernel(out_ref, scratch):
        def fill(i, carry):
            scratch[pl.ds(i * block, block), :] = jnp.full(
                (block, 128), 0x11111111, jnp.int32
            )
            return carry

        jax.lax.fori_loop(0, rows // block, fill, 0)
        out_ref[...] = scratch[pl.ds(rows - 8, 8), :]

    pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((8, 128), jnp.int32),
        scratch_shapes=[pltpu.VMEM((rows, 128), jnp.int32)],
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=(megabytes + 8) * 1024 * 1024
        ),
    )().block_until_ready()


@pytest.mark.parametrize(
    "tokens,rope,six_rows,seam",
    [(t, rope, False, False) for t in (6, 12, 24, 48, 96) for rope in (False, True)]
    + [(t, rope, True, True) for t in (6, 12, 24) for rope in (False, True)]
    + [(48, True, False, True)],
)
def test_qa_overlap_is_bitwise_identical(tokens, rope, six_rows, seam, monkeypatch):
    """The qa overlap schedule only moves DMA issue points and where the qa
    epilogue runs: _boundary_qa(_rope) returns the same bits as the plain
    schedule. The overlap arm runs first, each after VMEM is poisoned, so a missing qa
    weight wait reads the poison rather than a stale copy of the weight."""
    if jax.default_backend() != "tpu" or "7" not in jax.devices()[0].device_kind:
        pytest.skip("TPU7x JAX backend (TPU CI)")
    from sglang_tpu.models.deepseek_v41 import qa_chain_op

    overlap_mode = qa_chain_op._qa_overlap_mode
    monkeypatch.setenv("SGLANG_TPU_DSV41_MHC_SIX_ROWS", "1" if six_rows else "0")
    monkeypatch.setenv("SGLANG_TPU_DSV41_DECODE_VMEM_SEAM", "1" if seam else "0")
    args = _seam_inputs(tokens, qa=True)
    if rope:
        keys = jax.random.split(jax.random.key(11), 2)
        angles = jax.random.uniform(keys[0], (4096, 32), maxval=6.3)
        args += (
            jax.random.randint(keys[1], (tokens,), 0, 4096, jnp.int32),
            jnp.concatenate([jnp.cos(angles), jnp.sin(angles)], axis=1),
        )
    boundary = qa_chain_op._boundary_qa_rope if rope else qa_chain_op._boundary_qa
    tail = (RMS_EPS, HC_EPS, SINKHORN_ITERS, NORM_EPS, 1280, 1e-6)
    outs = {}
    for on in (True, False):
        _poison_vmem()
        monkeypatch.setattr(
            qa_chain_op,
            "_qa_overlap_mode",
            overlap_mode if on else (lambda chunks: False),
        )
        outs[on] = jax.block_until_ready(jax.jit(lambda *a: boundary(*a, *tail))(*args))
    for ref, got in zip(outs[False], outs[True], strict=True):
        assert ref.shape == got.shape and ref.dtype == got.dtype
        assert not np.isnan(np.asarray(ref, np.float32)).any()
        np.testing.assert_array_equal(
            np.ascontiguousarray(ref).view(np.uint8),
            np.ascontiguousarray(got).view(np.uint8),
        )


@pytest.mark.parametrize("tokens", [6, 24, 40, 48, 96, 144])
def test_boundary_qa_rope_from_shared_rows(tokens):
    """SGLANG_TPU_DSV41_SHARED_ROPE_ROWS: the qa-chain epilogue on the forward's
    shared rows (_boundary_qa_rope_rows) returns _boundary_qa_rope's outputs on
    the lane-packed table bit for bit (padded rows get zero rows there, and are
    sliced off), out-of-range positions included; rows of other positions change
    kv (positive control)."""
    if jax.default_backend() != "tpu" or "7" not in jax.devices()[0].device_kind:
        pytest.skip("TPU7x JAX backend (TPU CI)")
    from sglang_tpu.dsv4.rope import cos_sin_rows
    from sglang_tpu.models.deepseek_v41 import qa_chain_op

    args = _seam_inputs(tokens, True, seed=13)
    rng = np.random.default_rng(tokens)
    ang = rng.uniform(0, 6.28, (4097, 32))
    plain = np.concatenate([np.cos(ang), np.sin(ang)], 1).astype(np.float32)
    table = jnp.asarray(np.concatenate([plain, plain[-1:]]).reshape(-1, 128))
    positions = rng.integers(0, 4097, (tokens,))
    positions[:4] = (-1, 4097, 4096, 0)
    positions = jnp.asarray(positions, jnp.int32)
    tail = (RMS_EPS, HC_EPS, SINKHORN_ITERS, NORM_EPS, 1280, 1e-6)
    ref = jax.jit(
        lambda *a: qa_chain_op._boundary_qa_rope(*a, positions, table, *tail)
    )(*args)
    shared = jax.jit(
        lambda rows, *a: qa_chain_op._boundary_qa_rope_rows(*a, rows, *tail)
    )
    got = shared(cos_sin_rows(table, positions), *args)
    bits = lambda a: np.ascontiguousarray(a).view(np.uint8)  # noqa: E731
    for r, g in zip(ref, got, strict=True):
        assert r.shape == g.shape and r.dtype == g.dtype
        np.testing.assert_array_equal(bits(g), bits(r))
    control = shared(cos_sin_rows(table, (positions + 1) % 4097), *args)
    assert not np.array_equal(bits(control[6]), bits(ref[6])), "positive control"
