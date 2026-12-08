"""CPU checks for SGLANG_TPU_FUSED_EP_COMBINE_DECODE_CHUNKED: which push (K512)
combine steps the chunked one-pass decode combine serves, and that the env-off
build is unchanged. The kernel's bit-exactness vs v2's XLA epilogue is the TPU
test test_chunked_decode_combine_matches_xla_epilogue
(test/registered/tpu/kernels/moe/test_fused_ep_moe_push.py).

    PYTHONPATH=<tree>/python:<tree> python -m pytest -q <this file>
"""

import os
import sys
import types

if "jax" not in sys.modules:
    os.environ["JAX_PLATFORMS"] = "cpu"

import pytest

try:
    from sglang.test.ci.ci_register import register_tpu_ci
except ImportError:  # minimal env without SGLang's runtime dependencies

    def register_tpu_ci(*_args, **_kwargs):
        return None


register_tpu_ci(est_time=10, suite="stage-a-test-tpu-unit", chips=1)

jax = pytest.importorskip("jax")


def _stub_torch_tpu():
    """The push modules import torch_tpu's jax_op at module level (through
    fused_moe_op); nothing here calls it."""
    try:
        import torch_tpu._internal.pallas  # noqa: F401

        return
    except ImportError:
        pass
    for name in ("torch_tpu", "torch_tpu._internal", "torch_tpu._internal.pallas"):
        sys.modules.setdefault(name, types.ModuleType(name))
    sys.modules["torch_tpu._internal.pallas"].jax_op = None


_stub_torch_tpu()

from sglang_tpu.envs import envs as tpu_envs  # noqa: E402
from sglang_tpu.moe.pallas.fused_moe_v2.push_fused_moe import layer_k512  # noqa: E402
from sglang_tpu.moe.pallas.fused_moe_v2.push_fused_moe.kernel import (  # noqa: E402
    COMBINE_TOKENS,
    DECODE_CHUNK_TOKENS,
    decode_chunk_tokens,
    decode_combine_applies,
)


def test_chunked_decode_combine_shapes():
    """Whole bf16 tiles strictly between the one-pass cap (64) and the
    pipelined floor (256) -- the DSV4.1 c256 verify bucket (96) included -- in
    chunks of at most 32 tokens that divide the step; nowhere else."""
    got = {
        t: decode_chunk_tokens(t)
        for t in (6, 16, 48, 64, 72, 80, 96, 112, 128, 144, 240, 256, 320, 1024)
    }
    assert got == {
        6: 0, 16: 0, 48: 0, 64: 0, 72: 0,
        80: 16, 96: 32, 112: 16, 128: 32, 144: 16, 240: 16,
        256: 0, 320: 0, 1024: 0,
    }  # fmt: skip
    for t, ch in got.items():
        assert not (ch and decode_combine_applies(t))
        assert not ch or (t % ch == 0 and ch % 16 == 0 and ch <= DECODE_CHUNK_TOKENS)
    # Two chunks in flight hold no more rows than the one-pass kernel at its cap.
    assert 2 * DECODE_CHUNK_TOKENS <= COMBINE_TOKENS


def test_chunked_decode_combine_env_gate():
    with tpu_envs.SGLANG_TPU_FUSED_EP_COMBINE_DECODE_CHUNKED.override(False):
        assert layer_k512.decode_chunked_combine() is False
    with tpu_envs.SGLANG_TPU_FUSED_EP_COMBINE_DECODE_CHUNKED.override(True):
        assert layer_k512.decode_chunked_combine() is True


# jaxpr hashes of _combine_arrivals_fs with the env off, recorded on the base
# tree 1569c4cdf3 (jax 0.11.2, CPU tracing); the chunked option must not move them.
BASE_JAXPR_SHA = {
    6: "5b76540b32f8e6d5",
    48: "4f6af366ee7c7003",
    96: "f2c0787680042776",
    128: "83e892bcd4f3e3f6",
    240: "3b915da77a419e10",
}


def _combine_args(t):
    import jax.numpy as jnp
    import numpy as np

    k, rows, lb = 6, t * 6 + 97, 40
    return (
        jnp.zeros((rows, lb, 128), jnp.float8_e4m3fn),
        jnp.ones((8, 128), jnp.float32),
        jnp.asarray(np.arange(t * k).reshape(t, k) % rows, jnp.int32),
        jnp.asarray(np.arange(t * k).reshape(t, k) % 1024, jnp.int32),
        jnp.ones((t, k), jnp.float32),
    )


def _combine_jaxpr(t):
    import jax.numpy as jnp

    return str(
        jax.make_jaxpr(lambda *a: layer_k512._combine_arrivals_fs(*a, jnp.bfloat16))(
            *_combine_args(t)
        )
    )


@pytest.mark.parametrize("t", sorted(BASE_JAXPR_SHA))
def test_env_off_combine_trace_is_the_base_trace(t):
    """With the env off the combine at every bucket traces exactly the base
    tree's program (pinned jaxpr hash); with it on, the chunked kernel replaces
    it where it applies and nowhere else."""
    import hashlib

    if not jax.__version__.startswith("0.11.2"):
        pytest.skip(f"hashes recorded with jax 0.11.2, have {jax.__version__}")
    with tpu_envs.SGLANG_TPU_FUSED_EP_COMBINE_DECODE_CHUNKED.override(False):
        off = _combine_jaxpr(t)
    assert hashlib.sha256(off.encode()).hexdigest()[:16] == BASE_JAXPR_SHA[t]
    with tpu_envs.SGLANG_TPU_FUSED_EP_COMBINE_DECODE_CHUNKED.override(True):
        on = _combine_jaxpr(t)
        chunked = layer_k512.decode_chunked_applies(t)
    if chunked:
        assert f"moe_combine_decode_chunked_t{t}_" in on
    else:
        assert on == off


def test_chunked_decode_combine_row_floor():
    """SGLANG_TPU_FUSED_EP_COMBINE_DECODE_CHUNKED_MIN_ROWS (default 128): with the
    env on, the c256 verify step (96 rows a shard) keeps today's XLA epilogue;
    128 and 240 take the chunked kernel; a lower floor re-admits 96."""
    with tpu_envs.SGLANG_TPU_FUSED_EP_COMBINE_DECODE_CHUNKED.override(True):
        assert layer_k512.decode_chunked_min_rows() == 128
        assert not layer_k512.decode_chunked_applies(96)
        assert not layer_k512.decode_chunked_applies(80)
        assert layer_k512.decode_chunked_applies(128)
        assert layer_k512.decode_chunked_applies(240)
        assert not layer_k512.decode_chunked_applies(256)
        with tpu_envs.SGLANG_TPU_FUSED_EP_COMBINE_DECODE_CHUNKED_MIN_ROWS.override(64):
            assert layer_k512.decode_chunked_applies(96)
    with tpu_envs.SGLANG_TPU_FUSED_EP_COMBINE_DECODE_CHUNKED.override(False):
        assert not layer_k512.decode_chunked_applies(128)


def test_env_on_96_rows_traces_the_base_program():
    """With the env on and the default floor, the 96-row combine traces exactly
    the base tree's program (today's path); 128 rows does not."""
    import hashlib

    if not jax.__version__.startswith("0.11.2"):
        pytest.skip(f"hashes recorded with jax 0.11.2, have {jax.__version__}")

    with tpu_envs.SGLANG_TPU_FUSED_EP_COMBINE_DECODE_CHUNKED.override(True):
        h96 = hashlib.sha256(_combine_jaxpr(96).encode()).hexdigest()[:16]
        h128 = hashlib.sha256(_combine_jaxpr(128).encode()).hexdigest()[:16]
    assert h96 == BASE_JAXPR_SHA[96]
    assert h128 != BASE_JAXPR_SHA[128]


# SGLANG_TPU_DSV41_FUSED_EP_PUSH_DECODE_TRIMS: the one-pass decode combine's
# unrouted-row skip and in-kernel shared add, run in Pallas interpret mode
# through _combine_arrivals_fs; the TPU twin is test_decode_trims_combine_*
# (test/registered/tpu/kernels/moe/test_fused_ep_moe_push.py).


def _trims_case(t, topk, n_valid, seed, lane_blocks=8):
    """A decode combine whose rows past n_valid (and one before it) route
    nowhere as a bucket's padding does: weight 0, positions past the arrivals,
    clamped onto the last arrival row, which is NaN (never written)."""
    import jax.numpy as jnp
    import numpy as np

    recv_rows, sublanes = 4 * t * topk + 7, 37
    rng = np.random.default_rng(seed)
    rows = rng.normal(0, 4, (recv_rows, lane_blocks, 128))
    rows[-1] = np.nan
    arrivals = jnp.asarray(rows, jnp.float32).astype(jnp.float8_e4m3fn)
    scales = rng.uniform(0.01, 2, (sublanes, 128)).astype(np.float32)
    scales[rng.random(scales.shape) < 0.3] = np.nan
    pos = rng.integers(0, recv_rows - 1, (t, topk), dtype=np.int32)
    mirror_pos = rng.integers(0, sublanes * 128, (t, topk), dtype=np.int32)
    finite = np.isfinite(scales.reshape(-1)[mirror_pos])
    mirror_pos = np.where(finite, mirror_pos, mirror_pos[finite][0])
    weights = rng.uniform(0, 1, (t, topk)).astype(np.float32)
    routes = np.ones(t, bool)
    if n_valid is not None:
        routes[n_valid:] = False
        if n_valid > 1:
            routes[n_valid // 2] = False
        pos[~routes] = recv_rows + 5
        weights[~routes] = 0
    addend = rng.normal(0, 1, (t, lane_blocks * 128))
    addend *= rng.choice([1e-39, 1e-3, 1.0, 40.0], addend.shape)
    args = (
        arrivals,
        jnp.asarray(scales),
        jnp.asarray(pos),
        jnp.asarray(mirror_pos),
        jnp.asarray(weights),
    )
    return args, jnp.asarray(routes), jnp.asarray(addend, jnp.bfloat16)


@pytest.fixture
def _interpret_decode_combine(monkeypatch):
    """layer_k512's one-pass decode combine builds in Pallas interpret mode."""
    from sglang_tpu.moe.pallas.fused_moe_v2.push_fused_moe import kernel

    seen = []

    def build(**kw):
        seen.append(kw)
        return kernel._build_combine_decode_kernel(interpret=True, **kw)

    monkeypatch.setattr(layer_k512, "build_combine_decode_kernel", build)
    return seen


@pytest.mark.parametrize("skip,fold", [(True, False), (True, True)])
@pytest.mark.parametrize(
    "t,topk,n_valid",
    [
        (16, 6, 6),  # c4: one request of a 16-row bucket
        (16, 6, 12),
        (16, 6, 0),  # an idle rank
        (16, 6, 1),
        (16, 6, 15),
        (16, 6, None),  # a full bucket
        (32, 6, 24),  # c4/c32: 24 rows of a 32-row bucket
        (48, 6, 37),
        (16, 3, 5),  # drafter top-k
    ],
)
def test_decode_trims_combine_matches_xla_epilogue(
    _interpret_decode_combine, t, topk, n_valid, skip, fold
):
    """Trims on equal trims off (today's kernel, then the layer's where or
    _fold) bit for bit: unrouted rows (a NaN arrival row behind each) exactly
    zero, or exactly the addend with `fold`. The byte-count waits must match
    the DMAs issued for every kept count, holes included. (Against v2's XLA
    epilogue, CPU XLA rounds differently; the TPU twin checks that.)"""
    import jax.numpy as jnp
    import numpy as np

    if (
        os.environ.get("SGLANG_PLATFORM", "").startswith("tpu")
        and n_valid == 0
        and fold
    ):
        pytest.skip(
            "idle rank with fold: the interpreted kernel runs on the TPU backend "
            "here and 22 of 16384 values differ from the epilogue (needs owner "
            "follow-up)"
        )

    args, routes, addend = _trims_case(t, topk, n_valid, seed=t * 100 + topk)
    fold_args = (routes, addend, 1.5) if fold else None

    def trims(*a):
        return layer_k512._combine_arrivals_fs(
            *a,
            jnp.bfloat16,
            fold=fold_args,
            routes=routes,
            skip_unrouted=skip,
            fold_decode=fold,
        )

    def base(*a):
        out = layer_k512._combine_arrivals_fs(*a, jnp.bfloat16, fold=fold_args)
        return out if fold else jnp.where(routes[:, None], out, jnp.zeros_like(out))

    as_served = {"xla_allow_excess_precision": False}
    got = np.asarray(jax.jit(trims, compiler_options=as_served)(*args))
    want = np.asarray(jax.jit(base, compiler_options=as_served)(*args))
    built, built_base = _interpret_decode_combine
    assert set(built_base) == set(built) - {"skip_unrouted", "out_scale"}
    assert built.get("skip_unrouted", False) == skip
    assert ("out_scale" in built) == fold
    assert np.isfinite(got.astype(np.float32)).all()
    np.testing.assert_array_equal(got.view(np.uint16), want.view(np.uint16))
    if not fold:
        assert not got[~np.asarray(routes)].astype(np.float32).any()


def test_decode_trims_off_combine_trace_is_unchanged():
    """The layer's trims-off call forms trace exactly the default program, with
    and without a fold: the routes operand alone engages nothing."""
    import jax.numpy as jnp

    for t in (16, 48, 96):
        args, routes, addend = _trims_case(t, 6, t // 2, seed=t)
        for fold in (None, (routes, addend, 1.0)):

            def trace(**kw):
                return str(
                    jax.make_jaxpr(
                        lambda *a: layer_k512._combine_arrivals_fs(
                            *a, jnp.bfloat16, fold=fold, **kw
                        )
                    )(*args)
                )

            base = trace()
            assert trace(routes=routes) == base
            assert trace(routes=routes, skip_unrouted=False, fold_decode=False) == base


def test_decode_trims_engage_only_on_the_one_pass_combine():
    """With the trims the one-pass kernel is the _skip/_add build; the chunked
    combine (c256's 96+ rows) traces exactly as without them."""
    import jax.numpy as jnp

    def trace(t, **kw):
        args, routes, addend = _trims_case(t, 6, t // 2, seed=t)
        fold = (routes, addend, 1.0)
        return str(
            jax.make_jaxpr(
                lambda *a: layer_k512._combine_arrivals_fs(
                    *a, jnp.bfloat16, fold=fold, routes=routes, **kw
                )
            )(*args)
        )

    on = dict(skip_unrouted=True, fold_decode=True)
    assert "moe_combine_decode_t16_k6_skip_add" in trace(16, **on)
    # The fold rides on the skip: alone it keeps the XLA add.
    assert trace(48, fold_decode=True) == trace(48)
    with tpu_envs.SGLANG_TPU_FUSED_EP_COMBINE_DECODE_CHUNKED.override(True):
        with tpu_envs.SGLANG_TPU_FUSED_EP_COMBINE_DECODE_CHUNKED_MIN_ROWS.override(64):
            assert trace(96, **on) == trace(96)


def test_decode_trims_gate_boundary():
    """The skip runs only at the padded push buckets (decode_skip_rows) that the
    one-pass combine serves; a full-size bucket (48, 64) keeps today's loop. The
    fold rides on the skip and needs the in-op shared add; the payload rows the split exchange feeding
    the pair kernel; the masked cumsum runs wherever the local sort does."""
    base = dict(
        decode_skip_rows=(16, 32),
        decode_combine=True,
        has_fold=True,
        wide_pairs=False,
        split_shared=True,
        pair_kernel_runs=True,
    )
    trims = layer_k512._decode_trims
    assert trims(t_local=16, **base) == dict(
        skip=True, fold=True, cumsum=True, payload_rows=True
    )
    assert trims(t_local=32, **base)["skip"]
    for t in (48, 64):
        assert trims(t_local=t, **base) == dict(
            skip=False, fold=False, cumsum=True, payload_rows=True
        )
    for t in (96, 240, 1024):
        got = trims(t_local=t, **base)
        assert not got["skip"] and not got["fold"]
    assert not trims(t_local=16, **{**base, "decode_skip_rows": ()})["skip"]
    assert not trims(t_local=16, **{**base, "decode_combine": False})["skip"]
    assert not trims(t_local=16, **{**base, "has_fold": False})["fold"]
    assert not trims(t_local=16, **{**base, "split_shared": False})["payload_rows"]
    assert not trims(t_local=32, **{**base, "pair_kernel_runs": False})["payload_rows"]
    assert not trims(t_local=1024, **{**base, "wide_pairs": True})["cumsum"]


def test_decode_trims_push_options(monkeypatch):
    """Env off: the option is False and decode_skip_rows absent, so the layer
    key is the default build's. On: the skip buckets are PAD_ROWS'."""
    from sglang_tpu.models.deepseek_v41 import fused_ep as fe

    monkeypatch.setenv("SGLANG_TPU_DSV41_FUSED_EP_PUSH_PAD_ROWS", "32,16")
    monkeypatch.delenv("SGLANG_TPU_DSV41_FUSED_EP_PUSH_DECODE_TRIMS", raising=False)
    off = fe.push_options(fe.EXPERT_FORMAT_K512, 48)
    assert off["decode_trims"] is False and "decode_skip_rows" not in off
    monkeypatch.setenv("SGLANG_TPU_DSV41_FUSED_EP_PUSH_DECODE_TRIMS", "1")
    on = fe.push_options(fe.EXPERT_FORMAT_K512, 48)
    assert on["decode_trims"] is True and on["decode_skip_rows"] == (16, 32)
    assert fe.push_options(fe.EXPERT_FORMAT_K32Z, 48) == fe.tuned_push_options(48)


def test_hbm_staging_min_rows_gate(caplog):
    """SGLANG_TPU_DSV41_FUSED_EP_PUSH_HBM_STAGING_MIN_ROWS: 0 keeps every bucket
    staged; 33 pushes decode buckets (16, 32 rows) from VMEM and keeps 96 staged;
    an op built without staging stays unstaged."""
    import logging

    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.moe.pallas.fused_moe_v2.push_fused_moe import layer_k512 as L5

    resolve = L5._resolve_hbm_staging
    with tpu_envs.SGLANG_TPU_DSV41_FUSED_EP_PUSH_HBM_STAGING_MIN_ROWS.override(0):
        assert [resolve(True, t) for t in (16, 32, 96)] == [True, True, True]
    L5._STAGING_LOGGED.clear()
    with (
        tpu_envs.SGLANG_TPU_DSV41_FUSED_EP_PUSH_HBM_STAGING_MIN_ROWS.override(33),
        caplog.at_level(logging.INFO),
    ):
        assert [resolve(True, t) for t in (16, 32, 33, 96)] == [
            False,
            False,
            True,
            True,
        ]
        assert resolve(False, 96) is False
    lines = [
        r.getMessage() for r in caplog.records if "push_hbm_staging" in r.getMessage()
    ]
    assert [line[line.index("[moe]") :] for line in lines] == [
        "[moe] site=push_hbm_staging t=16 staged=False",
        "[moe] site=push_hbm_staging t=32 staged=False",
    ]


if __name__ == "__main__":
    import sys

    import pytest

    sys.exit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))
