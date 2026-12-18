"""CPU checks for SGLANG_TPU_DSV41_FUSED_EP_W1_TRIM: the K512 push kernel
streams only the logical gate/up columns of each expert's FP4 w1 slab.

- env off: no option reaches the kernel builder (its memo key and kernel name
  are the default build's) and the layer key has no entry;
- env on: each w1 slab copy is two column-sliced copies of the logical size,
  the kernel is named `_w1t`, the layer key carries the option, and the
  engagement line is logged once per traced shape;
- _w1_slab_copy refuses a trim that is not the build's logical size.
Also the `weight_offset` build (a layer read in place from a stack of several
layers' tables): the default build's body plus one offset read and add per
weight / scale table copy.
The bitwise result needs a TPU (on-device A/B in the PR notes): the padded columns
are never read, so the output is the full-slab build's bit for bit.

    PYTHONPATH=<tree>/python:<tree> python -m pytest -q <this file>
"""

import contextlib
import difflib
import os
import re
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

from sglang_tpu.envs import envs as tpu_envs  # noqa: E402
from sglang_tpu.models.deepseek_v41 import fused_ep as fe  # noqa: E402
from sglang_tpu.moe.pallas.fused_moe_v2.push_fused_moe import (  # noqa: E402
    kernel as push_kernel,
)
from sglang_tpu.moe.pallas.fused_moe_v2.push_fused_moe import layer_k512  # noqa: E402

EP, HID, INTER, LOGICAL, SH_INTER, G = 8, 5120, 2560, 2304, 2304, 48
# The universal decode recipe's push envs around the op (c4/c32), as in
# test_push_shared_absmax_reuse.py.
RECIPE = {
    "SGLANG_TPU_DSV41_FUSED_EP_PUSH_SHARED_INOP": True,
    "SGLANG_TPU_FUSED_EP_COMBINE_DECODE_CHUNKED": True,
    "SGLANG_TPU_DSV41_FUSED_EP_PUSH_LARGE_SCHEDULE_MIN_ROWS": 1024,
    "SGLANG_TPU_FUSED_EP_V2_PLAN_KERNEL": False,
    "SGLANG_TPU_FUSED_EP_V2_COMBINE_FUSE_SCALES": True,
    "SGLANG_TPU_FUSED_MOE_SC_GATHER_MIN_ROWS": 1024,
}
TRIM = "SGLANG_TPU_DSV41_FUSED_EP_W1_TRIM"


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


def _op_jaxpr(rows, trim, monkeypatch, extra=None):
    """The production op's jaxpr at `rows` a shard (recipe envs, in-op shared
    expert), the layer keys, and every kwargs dict the kernel builder got."""
    if len(jax.devices()) < EP:
        pytest.skip(f"needs {EP} host devices (XLA_FLAGS set before jax import)")
    builds = []
    real = layer_k512.build_push_moe_kernel
    monkeypatch.setattr(
        layer_k512,
        "build_push_moe_kernel",
        lambda **kw: builds.append(kw) or real(**kw),
    )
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
        for name, value in {**RECIPE, TRIM: trim, **(extra or {})}.items():
            stack.enter_context(getattr(tpu_envs, name).override(value))
        stack.enter_context(_tpu7x())
        layer_k512._LAYER_SM_CACHE.clear()
        op = fe.make_fused_ep_moe(
            mesh, expert_format="k512", dispatch="push", jit=False, shared_limit=10.0
        )
        jx = jax.make_jaxpr(lambda *a, w: op(*a, shared=w))(*args, w=weights)
        keys = list(layer_k512._LAYER_SM_CACHE)
        layer_k512._LAYER_SM_CACHE.clear()
    return str(jx), keys, builds


@pytest.fixture(autouse=True)
def _restore_caches():
    """Fake-TPU7x builds and logged paths stay out of later tests."""
    builds = dict(push_kernel._BUILD_CACHE)
    logged = set(layer_k512._LOGGED_PATHS)
    yield
    push_kernel._BUILD_CACHE.clear()
    push_kernel._BUILD_CACHE.update(builds)
    layer_k512._LOGGED_PATHS.clear()
    layer_k512._LOGGED_PATHS.update(logged)


def _trimmed(line, cols):
    """`line` (a full-slab dma_start / dma_wait) with source and destination
    both cut to `cols` columns, on the same semaphore."""
    if " -> " in line:
        src, rest = line.split(" -> ")
        dst, sem = rest.split(" ", 1)
        return f"{src}[:,{cols}] -> {dst[:-2]}{cols}] {sem}"
    head, dst, sem = line.rsplit(" ", 2)
    return f"{head} {dst[:-2]}{cols}] {sem}"


def _push_kernel_names(jaxpr):
    return set(re.findall(r"name=(push_fused_moe\w*)", jaxpr))


def test_env_off_is_the_default_build(monkeypatch):
    """Off: the builder never sees w1_trim, the key has no entry, and the kernel
    keeps its name."""
    off, keys, builds = _op_jaxpr(16, False, monkeypatch)
    assert builds and not any("w1_trim" in kw for kw in builds)
    assert not any("w1_trim" in str(k) for k in keys)
    names = _push_kernel_names(off)
    assert names and not any("_w1t" in n for n in names)


@pytest.mark.parametrize("rows", [16, 48, 1024])  # 1024: the large schedule
def test_env_on_streams_the_logical_columns(rows, monkeypatch):
    """On: the kernel builder gets the logical size, the kernel is `_w1t`, and
    each w1 slab copy is two copies whose source and destination take 2304
    columns, at 0 and at 2560. Nothing else in the program changes."""
    logged = []
    monkeypatch.setattr(
        layer_k512.logger, "info", lambda fmt, *a: logged.append(fmt % a)
    )
    layer_k512._LOGGED_PATHS.clear()
    off, _, _ = _op_jaxpr(rows, False, monkeypatch)
    on, keys, builds = _op_jaxpr(rows, True, monkeypatch)
    assert builds and all(kw.get("w1_trim") == LOGICAL for kw in builds)
    assert any(("w1_trim", True) in k for k in keys)
    names = _push_kernel_names(on)
    assert names and all(n.endswith("_w1t") for n in names)
    # The only differences: the kernel name, and each full w1 slab copy (start
    # and wait) replaced by exactly two copies of the logical gate and up
    # columns, source and destination cut alike, on the same semaphore.
    diff = list(difflib.unified_diff(off.splitlines(), on.splitlines(), n=0))
    removed = [ln[1:] for ln in diff if ln[:1] == "-" and not ln.startswith("---")]
    added = [ln[1:] for ln in diff if ln[:1] == "+" and not ln.startswith("+++")]
    copies = [ln for ln in removed if "dma_" in ln]
    assert copies and all(ln.rstrip().split(" ")[-2].endswith(",:,:]") for ln in copies)
    gate, up = f":{LOGICAL}", f"{INTER}:{INTER + LOGICAL}"
    expected = sorted(_trimmed(ln, c) for ln in copies for c in (gate, up))
    assert sorted(ln for ln in added if "dma_" in ln) == expected
    rename = lambda ln: re.sub(r"(push_fused_moe\w*)", r"\1_w1t", ln)
    renamed = [rename(ln) for ln in removed if "dma_" not in ln]
    assert sorted(renamed) == sorted(ln for ln in added if "dma_" not in ln)
    lines = [ln for ln in logged if " w1_trim " in ln]
    assert lines == [f"push MoE path: t_local={rows} w1_trim USED"]


def test_slab_copy_off_is_slot_copy_and_refuses_a_wrong_trim():
    assert push_kernel._w1_slab_copy(0, INTER, LOGICAL) is push_kernel._slot_copy
    assert push_kernel._w1_slab_copy(0, INTER, INTER) is push_kernel._slot_copy
    assert callable(push_kernel._w1_slab_copy(LOGICAL, INTER, LOGICAL))
    # A 128-lane tail inside an output chunk: layout 2's half expert (1152 of 1536).
    assert callable(push_kernel._w1_slab_copy(1152, 1536, 1152))
    for trim, logical in ((LOGICAL, INTER), (2048, LOGICAL), (2368, 2368)):
        with pytest.raises(ValueError, match="w1_trim"):
            push_kernel._w1_slab_copy(trim, INTER, logical)


def test_trim_needs_fp4_and_a_padded_logical_size():
    from sglang_tpu.moe.pallas.fused_moe_v2.host import WeightFormat

    with tpu_envs.SGLANG_TPU_DSV41_FUSED_EP_W1_TRIM.override(True):
        assert layer_k512.w1_trim_columns(WeightFormat.FP4, INTER, LOGICAL) == LOGICAL
        assert layer_k512.w1_trim_columns(WeightFormat.FP4, INTER, None) == 0
        assert layer_k512.w1_trim_columns(WeightFormat.FP4, INTER, INTER) == 0
        assert layer_k512.w1_trim_columns(WeightFormat.FP8, INTER, LOGICAL) == 0
    with tpu_envs.SGLANG_TPU_DSV41_FUSED_EP_W1_TRIM.override(False):
        assert layer_k512.w1_trim_columns(WeightFormat.FP4, INTER, LOGICAL) == 0


@pytest.mark.parametrize("inter,logical", [(INTER, LOGICAL), (1536, 1152)])
def test_the_ffn_never_reads_the_padded_columns(inter, logical):
    """The premise of the trim: with the logical size set, expert_ffn_blockscale
    asks the gate/up reader only for columns in [0, logical) and
    [inter, inter + logical) and the down reader for the logical rows of its last
    block, and padded weights (here NaN) leave the output and the intermediate
    scale bit-identical. 1152 ends inside a 256-column output chunk."""
    from sglang_tpu.moe.pallas.fused_moe_v2.kernel import expert_ffn_blockscale

    INTER, LOGICAL = inter, logical  # noqa: N806
    rows, qb = 8, 512
    rng = np.random.default_rng(0)
    act = jnp.asarray(rng.uniform(-2, 2, (rows, HID)), jnp.float8_e4m3fn)
    act_scale = jnp.full((rows, 1), 0.01, jnp.float32)
    w1 = rng.uniform(-1, 1, (HID, 2 * INTER)).astype(np.float32)
    w2 = rng.uniform(-1, 1, (INTER, HID)).astype(np.float32)
    w1s = jnp.full((HID // qb, 2 * INTER), 0.02, jnp.float32)
    w2s = jnp.full((INTER // qb, HID), 0.02, jnp.float32)
    pad_cols = np.r_[LOGICAL:INTER, INTER + LOGICAL : 2 * INTER]

    def run(w1, w2):
        w1, w2 = jnp.asarray(w1, jnp.float8_e4m3fn), jnp.asarray(w2, jnp.float8_e4m3fn)
        asked = []

        def w1_block(b, n0, n1):
            asked.append(("w1", n0, n1))
            return w1[b * qb : (b + 1) * qb, n0:n1]

        def w2_block(b, n0, n1, *, block_rows=None):
            k = qb if block_rows is None else block_rows
            asked.append(("w2", b, k))
            return w2[b * qb : b * qb + k, n0:n1]

        out, mid_scale = expert_ffn_blockscale(
            act,
            act_scale,
            w1_block,
            w2_block,
            w1s,
            w2s,
            qb=qb,
            logical_intermediate_size=LOGICAL,
        )
        return np.asarray(out), np.asarray(mid_scale), asked

    out, scale, asked = run(w1, w2)
    w1_cols = {(n0, n1) for k, n0, n1 in asked if k == "w1"}
    assert w1_cols and all(
        n1 <= LOGICAL or INTER <= n0 < n1 <= INTER + LOGICAL for n0, n1 in w1_cols
    )
    assert {k for t, b, k in asked if t == "w2" and b == INTER // qb - 1} == {
        LOGICAL % qb
    }
    w1p, w2p = w1.copy(), w2.copy()
    w1p[:, pad_cols] = np.nan
    w2p[LOGICAL:] = np.nan
    out_p, scale_p, _ = run(w1p, w2p)
    np.testing.assert_array_equal(out.view(np.uint32), out_p.view(np.uint32))
    np.testing.assert_array_equal(scale.view(np.uint32), scale_p.view(np.uint32))


SMALL = "SGLANG_TPU_DSV41_FUSED_EP_PUSH_SMALL_RUNG"


def test_small_rung_ladder():
    """The small rung goes below the ladder only as a whole number of ROWBLK
    under its first rung; the override's low part keeps choosing the ladder."""
    unit = push_kernel.SMALL_RUNG_UNIT
    lad = push_kernel.ladder_with_small_rung
    assert lad(128, 0) == push_kernel.tile_height_rungs(128) == (64, 128)
    assert lad(128, 16 * unit) == (16, 64, 128)
    assert lad(128, 16 * unit + 4) == (16, 32, 64, 96, 128)
    assert lad(128, 64 * unit) == (64, 128)  # not below the first rung
    assert lad(128, 15 * unit) == (64, 128)  # not a whole ROWBLK
    assert lad(64, 16 * unit) == (16, 32, 64)


@pytest.mark.parametrize(
    "rows,engaged", [(16, True), (64, True), (80, False), (1024, False)]
)
def test_small_rung_reaches_decode_builds_only(rows, engaged, monkeypatch):
    """SGLANG_TPU_DSV41_FUSED_EP_PUSH_SMALL_RUNG=16: decode steps (at most
    SMALL_RUNG_MAX_ROWS rows a shard) build the kernel with the 16-row rung
    (encoded in height_rungs_override, also the layer key); larger steps keep
    the default build; off is the default build."""
    # Snapshot: the second call's builder wrapper chains onto the first's list.
    off = [kw["height_rungs_override"] for kw in _op_jaxpr(rows, False, monkeypatch)[2]]
    _, keys, on = _op_jaxpr(rows, False, monkeypatch, extra={SMALL: 16})
    assert off and set(off) == {0}
    want = 16 * push_kernel.SMALL_RUNG_UNIT if engaged else 0
    assert on and all(kw["height_rungs_override"] == want for kw in on)


@pytest.mark.parametrize("rows,engaged", [(16, True), (80, False)])
def test_small_rung_engagement_line(rows, engaged, monkeypatch):
    """One site=push_small_rung line per (t_local, rung, used): used=True only
    when the rung changes the kernel's ladder; no line with the env off."""
    lines = []
    monkeypatch.setattr(
        layer_k512.logger, "info", lambda fmt, *a: lines.append(fmt % a)
    )
    layer_k512._SMALL_RUNG_LOGGED.clear()
    _op_jaxpr(rows, False, monkeypatch)
    assert not [ln for ln in lines if "push_small_rung" in ln]
    _op_jaxpr(rows, False, monkeypatch, extra={SMALL: 16})
    _op_jaxpr(rows, False, monkeypatch, extra={SMALL: 16})
    # 64 is the default ladder's first rung already: set, but not engaged.
    _op_jaxpr(rows, False, monkeypatch, extra={SMALL: 64})
    got = [ln for ln in lines if "push_small_rung" in ln]
    assert got == [
        f"[moe] site=push_small_rung used={engaged} t_local={rows} rung=16 max_rows=64",
        f"[moe] site=push_small_rung used=False t_local={rows} rung=64 max_rows=64",
    ]


MAX_ROWS = "SGLANG_TPU_DSV41_FUSED_EP_PUSH_SMALL_RUNG_MAX_ROWS"


@pytest.mark.parametrize(
    "rows,max_rows,engaged",
    [
        (96, 64, False),
        (96, 192, True),
        (192, 192, True),
        (80, 79, False),
        (16, 0, False),
    ],
)
def test_small_rung_max_rows_moves_the_gate(rows, max_rows, engaged, monkeypatch):
    """SMALL_RUNG_MAX_ROWS (default 64) is the largest step that builds the
    rung; the default leaves larger buckets on the default build."""
    lines = []
    monkeypatch.setattr(
        layer_k512.logger, "info", lambda fmt, *a: lines.append(fmt % a)
    )
    layer_k512._SMALL_RUNG_LOGGED.clear()
    extra = {SMALL: 16, MAX_ROWS: max_rows}
    _, _, on = _op_jaxpr(rows, False, monkeypatch, extra=extra)
    want = 16 * push_kernel.SMALL_RUNG_UNIT if engaged else 0
    assert on and all(kw["height_rungs_override"] == want for kw in on)
    got = [ln for ln in lines if "push_small_rung" in ln]
    assert got == [
        f"[moe] site=push_small_rung used={engaged} t_local={rows} rung=16 "
        f"max_rows={max_rows}"
    ]


def test_small_rung_max_rows_default_is_todays_gate():
    """The env default equals the layer's SMALL_RUNG_MAX_ROWS (64), the gate
    the layer applied before the option existed."""
    assert tpu_envs.SGLANG_TPU_DSV41_FUSED_EP_PUSH_SMALL_RUNG_MAX_ROWS.default == (
        layer_k512.SMALL_RUNG_MAX_ROWS
    )


def test_small_rung_max_rows_refuses_negative(monkeypatch):
    with pytest.raises(ValueError, match="small_rung_max_rows must be >= 0"):
        _op_jaxpr(16, False, monkeypatch, extra={SMALL: 16, MAX_ROWS: -1})


EP_MAJOR = "SGLANG_TPU_DSV41_FUSED_EP_PUSH_TABLES_EP_MAJOR"


@pytest.mark.parametrize("rows", [16, 48, 96])
def test_tables_ep_major_reaches_the_build(rows, monkeypatch):
    """SGLANG_TPU_DSV41_FUSED_EP_PUSH_TABLES_EP_MAJOR: every push build gets
    tables_ep_major=True and the layer key says so, and the table kernel stores
    the tables ep-major (no XLA transpose); off (the default), no build
    sees the option and no key carries it, so default builds are unchanged."""
    off_jx, off_keys, off = _op_jaxpr(rows, False, monkeypatch)
    off = [dict(kw) for kw in off]
    on_jx, keys, on = _op_jaxpr(rows, False, monkeypatch, extra={EP_MAJOR: True})
    on = [dict(kw) for kw in on]
    # The kernel name carries the build: "_em" only on the ep-major builds.
    assert not re.search(r"push_fused_moe[^\"]*_em\b", off_jx)
    assert re.search(r"push_fused_moe[^\"]*_em\b", on_jx)
    # The table kernel stores them ep-major: no transpose added after it.
    table_em = r"(moe_push_tables|moe_tc_routing_exchange)\w*_em\b"
    assert not re.search(table_em, off_jx) and re.search(table_em, on_jx)
    # (_ep_major_tables' XLA form: i32[ep, g] = transpose of a [g, ep] table.)
    assert not re.search(rf"i32\[{EP},{G}\] = transpose", on_jx)
    assert off and off_keys and all("tables_ep_major" not in kw for kw in off)
    assert all(
        not any(k[0] == "tables_ep_major" for k in key if isinstance(k, tuple))
        for key in off_keys
    )
    assert on and all(kw.get("tables_ep_major") is True for kw in on)
    assert keys and all(("tables_ep_major", True) in k for k in keys)


def test_ep_major_tables_are_the_transpose():
    """_ep_major_tables hands the kernel t.T of each [g_local, ep] table, and the
    kernel's _EpMajor view reads it back as t[e, d]."""
    g, ep = 48, 8
    tabs = tuple(
        jnp.arange(g * ep, dtype=jnp.int32).reshape(g, ep) * (i + 1) for i in range(5)
    )
    out = layer_k512._ep_major_tables(tabs, g, ep, 16)
    assert len(out) == 5
    for t, o in zip(tabs, out, strict=True):
        assert o.shape == (ep, g)
        view = push_kernel._EpMajor(o)
        for e, d in ((0, 0), (5, 3), (47, 7)):
            assert int(view[e, d]) == int(t[e, d])
    with pytest.raises(ValueError, match="ep-major transport tables"):
        layer_k512._ep_major_tables(tuple(t.T for t in tabs), g, ep, 16)
    # Positive control for test_tables_ep_major_reaches_the_build's regex: the
    # XLA form of this transpose prints as it expects.
    jx = str(
        jax.make_jaxpr(lambda *t: layer_k512._ep_major_tables(t, g, ep, 16))(*tabs)
    )
    assert re.search(rf"i32\[{ep},{g}\] = transpose", jx)


def test_small_rung_refuses_negative_values(monkeypatch):
    """A negative SMALL_RUNG (or override) would encode a negative tile height."""
    with pytest.raises(ValueError, match="small_rung must be >= 0"):
        _op_jaxpr(16, False, monkeypatch, extra={SMALL: -16})


def test_small_rung_is_off_for_k32z_builds():
    """K32Z runs the K512 push path with its own rung ladder and refuses any tile
    override: SMALL_RUNG (on in the DP8 recipes) must leave a K32Z decode build
    alone instead of failing its trace."""
    from sglang_tpu.moe.pallas.fused_moe_v2 import host

    if len(jax.devices()) < EP:
        pytest.skip(f"needs {EP} host devices (XLA_FLAGS set before jax import)")
    mesh = jax.sharding.Mesh(np.asarray(jax.devices()[:EP]), ("ep",))
    shard, rep = NamedSharding(mesh, P("ep")), NamedSharding(mesh, P())
    inter = LOGICAL
    geo = host.k32z_table_geometry(HID, inter)
    e, t = EP * G, EP * 16
    sds = jax.ShapeDtypeStruct
    args = (
        sds((t, HID), jnp.bfloat16, sharding=shard),
        sds((t, e), jnp.float32, sharding=shard),
        sds((e, HID, 2 * inter), jnp.float4_e2m1fn, sharding=shard),
        sds((e, inter, HID), jnp.float4_e2m1fn, sharding=shard),
        sds((e * geo.rows1, geo.cols1), jnp.uint8, sharding=shard),
        sds((e * geo.rows2, geo.cols2), jnp.uint8, sharding=shard),
        sds((e,), jnp.float32, sharding=rep),
    )
    with contextlib.ExitStack() as stack:
        for name, value in {**RECIPE, SMALL: 16}.items():
            stack.enter_context(getattr(tpu_envs, name).override(value))
        stack.enter_context(_tpu7x())
        layer_k512._LAYER_SM_CACHE.clear()
        op = fe.make_fused_ep_moe(
            mesh,
            expert_format="k32z",
            dispatch="push",
            jit=False,
            logical_intermediate_size=inter,
        )
        jax.make_jaxpr(op)(*args)
        layer_k512._LAYER_SM_CACHE.clear()


@pytest.mark.parametrize("ep_major", [False, True])
def test_table_kernel_lowers_for_tpu(ep_major):
    """build_push_tables lowers to Mosaic for TPU with ep_major on and off: the
    ep-major store must not emit what interpret mode accepts but Mosaic rejects
    (a zero-row pad did, on the first in-kernel form)."""
    from sglang_tpu.moe.pallas.fused_moe_v2.push_fused_moe import plan_kernel_k512

    kw = {"ep_major": True} if ep_major else {}

    def build(rows_by_dest, seg_start, me):
        return plan_kernel_k512.build_push_tables(
            rows_by_dest, seg_start, me, ep=EP, n_pre=2, tile_m=128,
            light_prepush=2, **kw,
        )  # fmt: skip

    sds = jax.ShapeDtypeStruct
    with _tpu7x():
        lowered = (
            jax.jit(build)
            .trace(
                sds((EP, EP * G), jnp.int32),
                sds((EP * G,), jnp.int32),
                sds((), jnp.int32),
            )
            .lower(lowering_platforms=("tpu",))
        )
    assert ("_em" in lowered.as_text()) == ep_major


WIDE_PAD = "SGLANG_TPU_DSV41_FUSED_EP_PUSH_WIDE_PAD"


@pytest.mark.parametrize("rows", [48, 96])
def test_wide_pad_reaches_the_build(rows, monkeypatch):
    """SGLANG_TPU_DSV41_FUSED_EP_PUSH_WIDE_PAD=<rows>: a listed step of 288 / 576
    routed pairs (between the pair kernel and whole 1024-pair tiles) runs the
    wide-path kernels on 1024 padded pairs and the key says so; unlisted or off
    (the default), the program and keys are unchanged."""
    off_jx, off_keys, _ = _op_jaxpr(rows, False, monkeypatch)
    other = 80 if rows != 80 else 96
    unl_jx, _, _ = _op_jaxpr(rows, False, monkeypatch, extra={WIDE_PAD: str(other)})
    assert unl_jx == off_jx
    on_jx, on_keys, _ = _op_jaxpr(
        rows, False, monkeypatch, extra={WIDE_PAD: f"{other},{rows}"}
    )
    assert not re.search(r"moe_push_local_ranks_n\d+", off_jx)
    assert (
        "moe_push_local_ranks_n1024" in on_jx
        and "moe_push_pair_rows_ep8_n1024" in on_jx
    )
    assert all(
        not any(k[0] == "wide_pad" for k in key if isinstance(k, tuple))
        for key in off_keys
    )
    assert all(("wide_pad", 1024) in key for key in on_keys)


# --------------------------------------------------------------------------- #
# weight_offset: a layer read in place from a stack of several layers' tables
# (local_expert_moe.stack_layers, the Layout-2 verify megakernel's form).
# --------------------------------------------------------------------------- #
def _kernel_ops(jaxpr):
    """Every eqn of a kernel body, nested bodies inlined: (primitive, operand
    types, result types, scalar params). Variable names are left out, so two
    builds compare by structure."""
    from jax._src import core as jcore

    out = []
    for eqn in jaxpr.eqns:
        params, inner = [], []
        for key, value in sorted(eqn.params.items()):
            values = value if isinstance(value, (tuple, list)) else (value,)
            subs = [
                v for v in values if isinstance(v, (jcore.ClosedJaxpr, jcore.Jaxpr))
            ]
            if subs:
                inner += [(key, getattr(v, "jaxpr", v)) for v in subs]
            else:
                params.append((key, repr(value)))
        types = lambda vs: tuple(str(v.aval) for v in vs)  # noqa: E731
        out.append(
            (eqn.primitive.name, types(eqn.invars), types(eqn.outvars), tuple(params))
        )
        for key, body in inner:
            mark = (("body", key),)
            out += [("<", (), (), mark), *_kernel_ops(body), (">", (), (), mark)]
    return out


def _pallas_calls(jaxpr):
    from jax._src import core as jcore

    for eqn in jaxpr.eqns:
        if eqn.primitive.name == "pallas_call":
            yield eqn
        for value in eqn.params.values():
            for v in value if isinstance(value, (tuple, list)) else (value,):
                if isinstance(v, (jcore.ClosedJaxpr, jcore.Jaxpr)):
                    yield from _pallas_calls(getattr(v, "jaxpr", v))


def test_weight_offset_build_reads_the_stack_in_place(monkeypatch):
    """Layout 2's local MoE op at a prefill size (the push op, ep 1) over a
    stack of 5 layers' tables: the push kernel takes the whole stack and one
    more scalar operand (the layer's first row), is named `_wo`, and its body
    is the default build's except one offset read and one add before each
    weight / scale table copy (start and wait), whose source is the stack.
    The other kernels and every other op are unchanged."""
    from sglang_tpu.models.deepseek_v41 import local_expert_moe as lem

    n, layers, rows, inter, logical = 96, 5, 256, 1536, 1152
    r1 = fe.fp4_scale_rows(HID, 512, padded=True)
    r2 = fe.fp4_scale_rows(inter, 512, padded=True)
    sds = jax.ShapeDtypeStruct

    def operands(experts, base):
        return (
            sds((rows, HID), jnp.bfloat16),
            sds((experts, HID, 2 * inter), jnp.float4_e2m1fn),
            sds((experts, inter, HID), jnp.float4_e2m1fn),
            sds((experts * r1, 2 * inter), jnp.float32),
            sds((experts * r2, HID), jnp.float32),
            *base,
            sds((rows, 6), jnp.int32),
            sds((rows, 6), jnp.float32),
        )

    mesh = jax.sharding.Mesh(np.asarray(jax.devices()[:1]), ("ep",))
    builds, real = [], layer_k512.build_push_moe_kernel
    monkeypatch.setattr(
        layer_k512,
        "build_push_moe_kernel",
        lambda **kw: builds.append(kw) or real(**kw),
    )
    jaxprs = {}
    with contextlib.ExitStack() as stack:
        for name, value in RECIPE.items():
            stack.enter_context(getattr(tpu_envs, name).override(value))
        stack.enter_context(
            tpu_envs.SGLANG_TPU_DSV41_LOCAL_EXPERT_LOOP_MAX_ROWS.override(64)
        )
        stack.enter_context(_tpu7x())
        layer_k512._LAYER_SM_CACHE.clear()
        for stacked in (False, True):
            fn, _, _ = lem._make_jax_fn(mesh, n, logical, stacked)
            base = (sds((1,), jnp.int32),) if stacked else ()
            experts = layers * n if stacked else n
            jaxprs[stacked] = jax.make_jaxpr(fn)(*operands(experts, base)).jaxpr
        layer_k512._LAYER_SM_CACHE.clear()
    assert "weight_offset" not in builds[0] and builds[1]["weight_offset"] is True
    calls = {s: list(_pallas_calls(j)) for s, j in jaxprs.items()}
    names = {s: [c.params["name"] for c in cs] for s, cs in calls.items()}
    push = [
        i for i, name in enumerate(names[False]) if name.startswith("push_fused_moe")
    ]
    assert len(push) == 1 and names[True][push[0]] == names[False][push[0]] + "_wo"
    for i, (off, on) in enumerate(zip(calls[False], calls[True], strict=True)):
        if i != push[0]:
            assert _kernel_ops(off.params["jaxpr"]) == _kernel_ops(on.params["jaxpr"])
    off, on = calls[False][push[0]], calls[True][push[0]]
    grid_off, grid_on = off.params["grid_mapping"], on.params["grid_mapping"]
    assert grid_on.num_index_operands == grid_off.num_index_operands + 1
    assert [str(v.aval) for v in on.invars[: grid_on.num_index_operands]][
        -1
    ] == "int32[1]"
    # The stack's rows (5 x 96) read as the layer's 96 (operand types and ref
    # indexer shapes); the offset ref threads through the control flow that
    # holds the copies (one more closed-over operand there, which can move
    # the others' order: compared as a multiset).
    offset_ref, counts = "Ref<smem>{int32[1]}", ("body_nconsts", "cond_nconsts")

    def normalized(ops):
        out = []
        for prim, ins, outs, params in ops:
            ins = tuple(
                t.replace(f"[{layers * n},", f"[{n},") for t in ins if t != offset_ref
            )
            if prim in ("while", "cond"):
                ins = (
                    (ins[0], *sorted(ins[1:])) if prim == "cond" else tuple(sorted(ins))
                )
            params = tuple(
                (k, v.replace(f"({layers * n}, ", f"({n}, "))
                for k, v in params
                if k not in counts
            )
            out.append((prim, ins, outs, params))
        return out

    a = normalized(_kernel_ops(off.params["jaxpr"]))
    b = normalized(_kernel_ops(on.params["jaxpr"]))
    matcher = difflib.SequenceMatcher(None, a, b, autojunk=False)
    inserted = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        assert tag in ("equal", "insert"), (tag, a[i1:i2][:2], b[j1:j2][:2])
        if tag == "insert":
            inserted += b[j1:j2]
    reads = [op for op in inserted if op[0] == "get"]
    adds = [op for op in inserted if op[0] == "add"]
    assert len(reads) + len(adds) == len(inserted) and len(reads) == len(adds) > 0
    assert all(op[2] == ("int32[]",) for op in inserted)
    # Every weight / scale table copy reads the stack (its 480 rows).
    tables = {f"[{layers * n},{HID},{2 * inter}]", f"[{layers * n},{inter},{HID}]",
              f"[{layers * n},{r1},{2 * inter}]", f"[{layers * n},{r2},{HID}]"}  # fmt: skip
    dmas = [
        op
        for op in _kernel_ops(on.params["jaxpr"])
        if op[0] in ("dma_start", "dma_wait")
    ]
    table_dmas = [op for op in dmas if any(s in op[1][0] for s in tables)]
    assert len(table_dmas) == len(reads)
    assert not any(
        f"[{n}," in op[1][0]
        for op in dmas
        if "hbm" in op[1][0] and "float4" in op[1][0]
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
