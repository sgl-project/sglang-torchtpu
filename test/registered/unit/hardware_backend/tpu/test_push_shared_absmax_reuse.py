"""CPU checks for SGLANG_TPU_DSV41_FUSED_EP_SHARED_ABSMAX_REUSE: the K512 push
op's in-op shared expert takes the routed rowquant's bf16 row absmax for its x
quant instead of reducing x again.

- env off: the production op (fused_ep.make_fused_ep_moe, k512 push, in-op
  shared expert, split exchange) traces the base tree's program;
- env on: the shared x quant reads the routed absmax (one row reduction fewer)
  and the engagement line is logged once per traced shape;
- the shared expert and routed quant, run with and without the shared absmax at
  the decode buckets (padding rows, a NaN in one), are bitwise equal.
The whole op's bitwise check needs a TPU (the exchange and push are Pallas).

    PYTHONPATH=<tree>/python:<tree> python -m pytest -q <this file>
"""

import contextlib
import hashlib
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


register_tpu_ci(est_time=60, suite="stage-a-test-tpu-unit", chips=1)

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

from sglang_tpu import fp8_swiglu_mlp as mlp  # noqa: E402
from sglang_tpu.envs import envs as tpu_envs  # noqa: E402
from sglang_tpu.models.deepseek_v41 import fused_ep as fe  # noqa: E402
from sglang_tpu.moe.pallas.fused_moe_v2.kernel import (  # noqa: E402
    rowquant_fp8,
    rowquant_fp8_with_absmax,
)
from sglang_tpu.moe.pallas.fused_moe_v2.push_fused_moe import layer_k512  # noqa: E402

EP, HID, INTER, SH_INTER, G = 8, 5120, 2560, 2304, 48
# The universal decode recipe's push envs around the op (c4/c32).
RECIPE = {
    "SGLANG_TPU_DSV41_FUSED_EP_PUSH_SPLIT_EXCHANGE": True,
    "SGLANG_TPU_DSV41_FUSED_EP_PUSH_SHARED_INOP": True,
    "SGLANG_TPU_FUSED_EP_COMBINE_DECODE_CHUNKED": True,
    "SGLANG_TPU_DSV41_FUSED_EP_PUSH_LARGE_SCHEDULE_MIN_ROWS": 1024,
    "SGLANG_TPU_FUSED_EP_V2_PLAN_KERNEL": False,
    "SGLANG_TPU_FUSED_EP_V2_COMBINE_FUSE_SCALES": True,
    "SGLANG_TPU_FUSED_MOE_SC_GATHER_MIN_ROWS": 1024,
}
# sha256[:16] of the env-off jaxpr, recorded from the base tree (18e74e51a4)
# with jax 0.10.2, per op rows a shard (T6/T12 -> 16, T24 -> 32, T48).
BASE_JAXPR_SHA = {
    16: "769743c1d4694374",
    32: "9bbf78c5eedd035e",
    48: "5032e014afd7bde3",
}
REUSE = "SGLANG_TPU_DSV41_FUSED_EP_SHARED_ABSMAX_REUSE"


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


def _op_jaxpr(rows, reuse, shared=True, extra=None):
    """The production op's jaxpr at `rows` a shard, the recipe's envs set."""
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
    weights = (
        sds((HID, 2 * SH_INTER), jnp.float8_e4m3fn, sharding=rep),
        sds((2 * SH_INTER,), jnp.float32, sharding=rep),
        sds((SH_INTER, HID), jnp.float8_e4m3fn, sharding=rep),
        sds((HID,), jnp.float32, sharding=rep),
    )
    with contextlib.ExitStack() as stack:
        for name, value in {**RECIPE, **(extra or {}), REUSE: reuse}.items():
            stack.enter_context(getattr(tpu_envs, name).override(value))
        stack.enter_context(_tpu7x())
        layer_k512._LAYER_SM_CACHE.clear()
        op = fe.make_fused_ep_moe(
            mesh,
            expert_format="k512",
            dispatch="push",
            jit=False,
            shared_limit=10.0 if shared else None,
        )
        if shared:
            jx = jax.make_jaxpr(lambda *a, w: op(*a, shared=w))(*args, w=weights)
        else:
            jx = jax.make_jaxpr(op)(*args)
        keys = list(layer_k512._LAYER_SM_CACHE)
        layer_k512._LAYER_SM_CACHE.clear()
    # Newer jax prints reduce_max[axes=(1,) out_sharding=None]; drop the default
    # so the text checks below read the same on jax 0.10.2 and later.
    return str(jx).replace(" out_sharding=None", ""), keys


def _routed_absmax_var(lines):
    """The routed rowquant's keepdims absmax: abs of the shard's x (the first
    jaxpr input), its row reduce_max, broadcast back to [rows, 1]."""
    x = lines[0].split("lambda ; ")[1].split(":")[0]
    i = next(i for i, ln in enumerate(lines) if ln.strip().endswith(f"= abs {x}"))
    a = lines[i].split(":")[0].strip()
    assert lines[i + 1].strip().endswith(f"reduce_max[axes=(1,)] {a}")
    m = lines[i + 1].split(":")[0].strip()
    assert (
        lines[i + 2]
        .strip()
        .endswith(f"broadcast_in_dim[broadcast_dimensions=(0,)] {m}")
    )
    return lines[i + 2].split(":")[0].strip()


@pytest.mark.parametrize("rows", sorted(BASE_JAXPR_SHA))
def test_env_off_traces_the_base_program(rows):
    """Off: no push option, no key entry, and (jax 0.10.2) the base jaxpr."""
    with tpu_envs.SGLANG_TPU_DSV41_FUSED_EP_SHARED_ABSMAX_REUSE.override(False):
        assert "shared_absmax_reuse" not in fe.push_env_options()
    off, keys = _op_jaxpr(rows, False)
    assert not any("shared_absmax_reuse" in str(k) for k in keys)
    if not jax.__version__.startswith("0.10.2"):
        pytest.skip(f"hashes recorded with jax 0.10.2, have {jax.__version__}")
    assert hashlib.sha256(off.encode()).hexdigest()[:16] == BASE_JAXPR_SHA[rows]


@pytest.mark.parametrize("rows", sorted(BASE_JAXPR_SHA))
def test_env_on_shared_quant_reads_the_routed_absmax(rows, monkeypatch):
    """On: the shared x quant's f32 scale reads the routed absmax (the same
    bf16 [rows, 1] value), one bf16 row reduction of x fewer, and the line is
    logged once for the shape."""
    logged = []
    monkeypatch.setattr(
        layer_k512.logger, "info", lambda fmt, *a: logged.append(fmt % a)
    )
    layer_k512._SHARED_ABSMAX_LOGGED.clear()
    with tpu_envs.SGLANG_TPU_DSV41_FUSED_EP_SHARED_ABSMAX_REUSE.override(True):
        assert fe.push_env_options()["shared_absmax_reuse"] is True
    off, _ = _op_jaxpr(rows, False)
    on, keys = _op_jaxpr(rows, True)
    assert any(("shared_absmax_reuse", True) in k for k in keys)
    assert on.count("reduce_max[axes=(1,)]") == off.count("reduce_max[axes=(1,)]") - 1
    off_l, on_l = off.splitlines(), on.splitlines()
    r_off, r_on = _routed_absmax_var(off_l), _routed_absmax_var(on_l)
    read = lambda ls, r: [
        ln
        for ln in ls
        if ln.strip().endswith(f"new_dtype=float32 weak_type=False] {r}")
    ]
    # Off: only the routed scale reads it; on: the shared scale too, floored.
    assert len(read(off_l, r_off)) == 1
    shared_reads = read(on_l, r_on)
    assert len(shared_reads) == 2
    j = on_l.index(shared_reads[1])
    s = shared_reads[1].split(":")[0].strip()
    assert on_l[j + 1].strip().endswith(f"div {s} 448.0:f32[]")
    assert " max " in on_l[j + 2] and "9.99999996" in on_l[j + 2]
    lines = [ln for ln in logged if "site=shared_absmax_reuse" in ln]
    assert lines == [f"[dsv41] site=shared_absmax_reuse used=True t_local={rows}"]
    _op_jaxpr(rows, True)
    assert [ln for ln in logged if "site=shared_absmax_reuse" in ln] == lines


def test_env_on_without_a_shared_expert_logs_unused(monkeypatch):
    """No in-op shared expert: nothing to share, the program is unchanged."""
    logged = []
    monkeypatch.setattr(
        layer_k512.logger, "info", lambda fmt, *a: logged.append(fmt % a)
    )
    layer_k512._SHARED_ABSMAX_LOGGED.clear()
    off, _ = _op_jaxpr(16, False, shared=False)
    on, _ = _op_jaxpr(16, True, shared=False)
    assert on == off
    assert [ln for ln in logged if "site=shared_absmax_reuse" in ln] == [
        "[dsv41] site=shared_absmax_reuse used=False t_local=16"
    ]


def _bits(a):
    a = np.asarray(a)
    return a.view(np.dtype(f"u{a.dtype.itemsize}"))


@pytest.mark.parametrize("live,rows", [(6, 16), (12, 16), (24, 32), (48, 48), (44, 48)])
@pytest.mark.parametrize("floor", [None, 1e-12])
def test_shared_quant_with_routed_absmax_is_bitwise(live, rows, floor):
    """The routed quant (rowquant_fp8 vs rowquant_fp8_with_absmax) and the
    shared expert (gate_up and the unfused MLP, with and without the routed
    absmax) are bitwise equal at the decode buckets: real rows, zero padding
    rows, one padding row NaN (where the bucket pads), one all-zero real row."""
    rng = np.random.default_rng(rows * 100 + live)
    x = np.zeros((rows, HID), np.float32)
    x[:live] = rng.standard_normal((live, HID)) * 3.0
    x[min(2, live - 1)] = 0.0
    if live < rows:
        x[rows - 1, 7] = np.nan
    x = jnp.asarray(x, jnp.bfloat16)
    w13 = jnp.asarray(rng.uniform(-0.5, 0.5, (HID, 2 * SH_INTER)), jnp.float8_e4m3fn)
    s13 = jnp.full((2 * SH_INTER,), 1.0 / 64, jnp.float32)
    w2 = jnp.asarray(rng.uniform(-0.5, 0.5, (SH_INTER, HID)), jnp.float8_e4m3fn)
    s2 = jnp.full((HID,), 1.0 / 64, jnp.float32)

    @jax.jit
    def run(x):
        q0, sc0 = rowquant_fp8(x)
        q1, sc1, amax = rowquant_fp8_with_absmax(x)
        kw = dict(limit=10.0, scale_floor=floor)
        return (
            (q0, sc0, mlp.fp8_swiglu_gate_up(x, w13, s13, **kw)),
            (q1, sc1, mlp.fp8_swiglu_gate_up(x, w13, s13, x_absmax=amax, **kw)),
            mlp.fp8_swiglu_mlp(x, w13, s13, w2, s2, **kw),
            mlp.fp8_swiglu_mlp(x, w13, s13, w2, s2, x_absmax=amax, **kw),
        )

    assert not mlp.is_supported(x, w13, s13, w2, s2)
    off, on, mlp_off, mlp_on = run(x)
    for a, b in zip(off + (mlp_off,), on + (mlp_on,)):
        np.testing.assert_array_equal(_bits(a), _bits(b))
    if live < rows:
        assert np.isnan(np.asarray(mlp_off[rows - 1], np.float32)).any()


def test_shared_absmax_must_match_x():
    x = jnp.zeros((16, 256), jnp.bfloat16)
    w13 = jnp.zeros((256, 64), jnp.float8_e4m3fn)
    s13 = jnp.ones((64,), jnp.float32)
    with pytest.raises(ValueError, match="x_absmax"):
        mlp.fp8_swiglu_gate_up(
            x, w13, s13, limit=10.0, x_absmax=jnp.zeros((16, 1), jnp.float32)
        )
    with pytest.raises(ValueError, match="x_absmax"):
        mlp.fp8_swiglu_gate_up(
            x, w13, s13, limit=10.0, x_absmax=jnp.zeros((16,), jnp.bfloat16)
        )


@pytest.mark.parametrize("rows", [16, 32])
def test_reuse_with_decode_trims_on_still_reads_the_routed_absmax(rows):
    """With the decode trims (in-kernel shared add) also on, the shared x quant
    still reads the routed absmax: one bf16 row reduction fewer than trims alone,
    and both options sit in the layer key."""
    trims = {"SGLANG_TPU_DSV41_FUSED_EP_PUSH_DECODE_TRIMS": True}
    off, _ = _op_jaxpr(rows, False, extra=trims)
    on, keys = _op_jaxpr(rows, True, extra=trims)
    assert any(("shared_absmax_reuse", True) in k for k in keys)
    assert any("decode_trims" in str(k) for k in keys)
    assert on.count("reduce_max[axes=(1,)]") == off.count("reduce_max[axes=(1,)]") - 1
    on_l = on.splitlines()
    r = _routed_absmax_var(on_l)
    reads = [
        ln
        for ln in on_l
        if ln.strip().endswith(f"new_dtype=float32 weak_type=False] {r}")
    ]
    assert len(reads) == 2


if __name__ == "__main__":
    import sys

    import pytest

    sys.exit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))
