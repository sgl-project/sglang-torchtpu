"""CPU checks for the K512 push table kernels' flat segment table: they write
the dispatch segment table as 3 * g * ep flat words, so no [3, g, ep] -> flat
XLA relayout follows the call; every table is the same, word for word, as the
[3, g, ep] store.

Through the production op (fused_ep.make_fused_ep_moe, k512 push, the c4/c32
recipe's push envs) the traced program has no seg relayout. The table
kernel's bitwise check runs in interpret mode; the exchange-table kernels
share the same store code and need a TPU.

    PYTHONPATH=<tree>/python:<tree> python -m pytest -q <this file>
"""

import contextlib
import os
import sys
import types

if "jax" not in sys.modules:
    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ["XLA_FLAGS"] = (
        os.environ.get("XLA_FLAGS", "") + " --xla_force_host_platform_device_count=8"
    )

import pytest

try:
    from sglang.test.ci.ci_register import register_tpu_ci
except ImportError:  # minimal env without SGLang's runtime dependencies

    def register_tpu_ci(*_args, **_kwargs):
        return None


register_tpu_ci(est_time=90, suite="stage-a-test-tpu-unit", chips=1)

jax = pytest.importorskip("jax")


def _stub_torch_tpu():
    """The push modules import torch_tpu's jax_op at module level; nothing
    here calls it."""
    try:
        import torch_tpu._internal.pallas  # noqa: F401

        return
    except ImportError:
        pass
    for name in ("torch_tpu", "torch_tpu._internal", "torch_tpu._internal.pallas"):
        sys.modules.setdefault(name, types.ModuleType(name))
    sys.modules["torch_tpu._internal.pallas"].jax_op = None


_stub_torch_tpu()

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from jax.sharding import NamedSharding  # noqa: E402
from jax.sharding import PartitionSpec as P  # noqa: E402

from sglang_tpu.envs import envs as tpu_envs  # noqa: E402
from sglang_tpu.models.deepseek_v41 import fused_ep as fe  # noqa: E402
from sglang_tpu.moe.pallas.fused_moe_v2.push_fused_moe import (  # noqa: E402
    layer_k512,
    plan_kernel_k512,
)

EP, HID, INTER, G = 8, 5120, 2560, 48
# The universal decode recipe's push envs around the op (c4/c32).
RECIPE = {
    "SGLANG_TPU_DSV41_FUSED_EP_PUSH_SHARED_INOP": True,
    "SGLANG_TPU_FUSED_EP_COMBINE_DECODE_CHUNKED": True,
    "SGLANG_TPU_DSV41_FUSED_EP_PUSH_LARGE_SCHEDULE_MIN_ROWS": 1024,
    "SGLANG_TPU_FUSED_EP_V2_PLAN_KERNEL": False,
    "SGLANG_TPU_FUSED_EP_V2_COMBINE_FUSE_SCALES": True,
    "SGLANG_TPU_FUSED_MOE_SC_GATHER_MIN_ROWS": 1024,
}


@contextlib.contextmanager
def _tpu7x():
    """The push builders size VMEM from pltpu.get_tpu_info(); trace as v7x."""
    from jax._src.pallas.mosaic import tpu_info
    from jax.experimental.pallas import tpu as pltpu

    try:
        from jax._src import tpu_info as core_tpu_info

        modules = (tpu_info, core_tpu_info)
    except ImportError:
        modules = (tpu_info,)
    names = ("get_tpu_info", "get_device_kind", "is_tpu_device")
    saved = [{n: getattr(m, n) for n in names if hasattr(m, n)} for m in modules]
    public = pltpu.get_tpu_info
    info = tpu_info.get_tpu_info_for_chip(
        tpu_info.chip_version_from_device_kind("TPU7x"), 1
    )
    pltpu.get_tpu_info = lambda: info
    for m in modules:
        m.get_tpu_info = lambda: info
        m.get_device_kind = lambda: "TPU7x"
        m.is_tpu_device = lambda: True
    try:
        yield
    finally:
        pltpu.get_tpu_info = public
        for m, s in zip(modules, saved):
            for n, v in s.items():
                setattr(m, n, v)


def _op_jaxpr(rows, envs):
    """The production op's jaxpr at `rows` a shard (DSV4.1's sqrtsoftplus
    router), the recipe's envs plus `envs` set; also the layer cache keys."""
    if len(jax.devices()) < EP:
        pytest.skip(f"needs {EP} host devices (XLA_FLAGS set before jax import)")
    mesh = jax.sharding.Mesh(np.asarray(jax.devices()[:EP]), ("ep",))
    shard, rep = NamedSharding(mesh, P("ep")), NamedSharding(mesh, P())
    e, t = EP * G, EP * rows
    r1 = fe.fp4_scale_rows(HID, 512, padded=True)
    r2 = fe.fp4_scale_rows(INTER, 512, padded=True)
    sds = jax.ShapeDtypeStruct
    args = (
        sds((t, HID), jnp.bfloat16, sharding=shard),
        sds((t, e), jnp.float32, sharding=shard),
        sds((e, HID, 2 * INTER), jnp.float4_e2m1fn, sharding=shard),
        sds((e, INTER, HID), jnp.float4_e2m1fn, sharding=shard),
        sds((e * r1, 2 * INTER), jnp.float32, sharding=shard),
        sds((e * r2, HID), jnp.float32, sharding=shard),
        sds((e,), jnp.float32, sharding=rep),
    )
    with contextlib.ExitStack() as stack:
        for name, value in {**RECIPE, **envs}.items():
            stack.enter_context(getattr(tpu_envs, name).override(value))
        stack.enter_context(_tpu7x())
        layer_k512._LAYER_SM_CACHE.clear()
        op = fe.make_fused_ep_moe(
            mesh,
            expert_format="k512",
            dispatch="push",
            jit=False,
        )
        jx = jax.make_jaxpr(op)(*args)
        keys = list(layer_k512._LAYER_SM_CACHE)
        layer_k512._LAYER_SM_CACHE.clear()
    return str(jx), keys


# --------------------------------------------------------------------------- #
# Through the production op.
# --------------------------------------------------------------------------- #
def _seg_reshapes(jaxpr: str) -> int:
    """XLA reshapes of a table to its 1152 flat seg words (3 x 48 x 8)."""
    return jaxpr.count("i32[1152] = reshape[dimensions=None new_sizes=(1152,)")


@pytest.mark.parametrize("rows", [16, 32])
def test_flat_seg_drops_the_seg_relayout(rows, monkeypatch):
    """The table kernel returns i32[1152] directly: no [3, 48, 8] reshape
    after it, where the [3, g, ep] store needs one."""
    on, _ = _op_jaxpr(rows, {})
    monkeypatch.setattr(plan_kernel_k512, "flat_seg_tables", lambda ep, g: False)
    off, _ = _op_jaxpr(rows, {})
    assert _seg_reshapes(off) >= 1
    assert _seg_reshapes(on) == 0


# --------------------------------------------------------------------------- #
# Bitwise.
# --------------------------------------------------------------------------- #
def _routing(t_local, topk, skew, seed):
    e_total = G * EP
    rng = np.random.default_rng(seed)
    T = t_local * EP
    if skew:
        hot = rng.choice(e_total, size=max(topk, e_total // 12), replace=False)
        idx = np.stack([rng.choice(hot, size=topk, replace=False) for _ in range(T)])
    else:
        idx = np.stack([rng.permutation(e_total)[:topk] for _ in range(T)])
    idx[rng.random(T) < 0.05] = e_total  # rows that route nowhere
    counts = np.stack(
        [
            np.bincount(
                idx[s * t_local : (s + 1) * t_local].reshape(-1), minlength=e_total + 1
            )[:e_total]
            for s in range(EP)
        ]
    ).astype(np.int32)
    return counts


def _flatten(tree):
    out = []
    for x in tree:
        if isinstance(x, (tuple, list)):
            out.extend(_flatten(x))
        else:
            out.append(np.asarray(x))
    return out


@pytest.mark.parametrize("skew", [False, True], ids=["uniform", "skewed"])
@pytest.mark.parametrize("t_local,topk", [(16, 6), (32, 6), (8, 6)])
@pytest.mark.parametrize("light_prepush", [0, 2])
def test_flat_seg_tables_are_the_same_words(
    t_local, topk, skew, light_prepush, monkeypatch
):
    """build_push_tables (interpret mode) with the flat seg store: every
    output equal, the seg words in the [3, g, ep] form's reshape(-1) order."""
    counts = _routing(t_local, topk, skew, seed=t_local * 7 + topk + skew)
    for me in (0, 5, EP - 1):
        seg_start = jnp.asarray(np.cumsum(counts[me]) - counts[me])
        outs = {}
        for flat in (False, True):
            monkeypatch.setattr(
                plan_kernel_k512, "flat_seg_tables", lambda ep, g, flat=flat: flat
            )
            outs[flat] = _flatten(
                plan_kernel_k512.build_push_tables(
                    jnp.asarray(counts), seg_start, jnp.int32(me), ep=EP,
                    n_pre=2, tile_m=128, interpret=True,
                    light_prepush=light_prepush,
                )
            )  # fmt: skip
        assert outs[True][0].shape == (3 * G * EP,)
        assert len(outs[False]) == len(outs[True])
        for a, b in zip(outs[False], outs[True]):
            assert a.shape == b.shape and a.dtype == b.dtype
            np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("skew", [False, True], ids=["uniform", "skewed"])
@pytest.mark.parametrize("light_prepush", [0, 2])
def test_ep_major_store_is_the_transpose(skew, light_prepush):
    """build_push_tables (interpret mode) with ep_major: the five kernel tables
    are the default store's transposed ([ep, g]), every other output equal, so
    the layer's tables_ep_major needs no XLA transpose after the kernel."""
    counts = _routing(32, 6, skew, seed=32 * 7 + 6 + skew)
    for me in (0, 5, EP - 1):
        seg_start = jnp.asarray(np.cumsum(counts[me]) - counts[me])
        outs = [
            plan_kernel_k512.build_push_tables(
                jnp.asarray(counts),
                seg_start,
                jnp.int32(me),
                ep=EP,
                n_pre=2,
                tile_m=128,
                interpret=True,
                light_prepush=light_prepush,
                **kw,
            )  # fmt: skip
            for kw in ({}, {"ep_major": True})
        ]
        base, em = outs
        for a, b in zip(base[4], em[4], strict=True):
            assert a.shape == (G, EP) and b.shape == (EP, G)
            np.testing.assert_array_equal(np.asarray(a).T, np.asarray(b))
        rest = lambda o: _flatten(o[:4] + o[5:])  # noqa: E731
        for a, b in zip(rest(base), rest(em), strict=True):
            np.testing.assert_array_equal(a, b)


def test_flat_seg_needs_lane_aligned_words():
    """g * ep not a multiple of 128: the [3, g, ep] store stays."""
    assert plan_kernel_k512.flat_seg_tables(8, 48)
    assert not plan_kernel_k512.flat_seg_tables(8, 5)


if __name__ == "__main__":
    import sys

    import pytest

    sys.exit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))
