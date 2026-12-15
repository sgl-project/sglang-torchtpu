# SPDX-License-Identifier: Apache-2.0
"""CPU tests for SGLANG_TPU_DSV41_ENGRAM_GLUE_FUSE (default off), every piece
bitwise (values and dtypes) against the flag off:

- ``staged_lookup`` (host-staged and HBM paths) with the flag on equals off.
- column_tables / row_range: the SPMD lookup with identity column reshapes and the row-range
  operand equals the rank-operand lookup on 8 CPU devices, even and uneven
  column splits, padded and idle ranks, spread pad, packed shards; the boot
  self-test passes with the range operand; attach_shard registers the range
  (MXFP4 only) and both op callers select it.
- tp8_dedup: with the same ids on every rank, the deduplicated lookup equals the
  full exchange (one all-to-all instead of two), only under the TP8 layout.
- gate_product: the gate's weight product buffer, engaged through the direct tracer's
  parameter / buffer substitution, refreshed in place after post-load, direct
  updates, custom loaders and weight-checker resets, refused under a custom
  loader.
"""

import os
import subprocess
import sys
import textwrap
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.models.deepseek_v41 import engram_glue, engram_host, hooks
from sglang_tpu.models.deepseek_v41.engram_host import (
    local_row_ids,
    pack_rows,
    packed_row_words,
    staged_lookup,
    unpack_rows,
)

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

_FLAG = tpu_envs.SGLANG_TPU_DSV41_ENGRAM_GLUE_FUSE


def _words(payload: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """pack_rows' row layout from uint8 payload [T, H, dim / 2] and scales
    [T, H, blocks]: all heads' payload bytes, then all scale bytes, then
    invalid-scale bytes to the word boundary."""
    tokens = payload.shape[0]
    rows = torch.cat([payload.reshape(tokens, -1), scales.reshape(tokens, -1)], 1)
    tail = (-rows.shape[1]) % 4
    rows = torch.cat([rows, torch.full((tokens, tail), 255, dtype=torch.uint8)], 1)
    return rows.contiguous().view(torch.int32).reshape(-1)


def _assert_bitwise(a, b):
    assert a.dtype == b.dtype and a.shape == b.shape
    assert torch.equal(a.view(torch.int16), b.view(torch.int16))


# ------------------------------------------------------- staged lookup


def _mxfp4_table(rows, dim, seed):
    gen = torch.Generator().manual_seed(seed)
    weight = torch.randint(0, 256, (rows, dim // 2), dtype=torch.uint8, generator=gen)
    scale = torch.randint(0, 256, (rows, dim // 32), dtype=torch.uint8, generator=gen)
    return weight, scale.view(torch.float8_e8m0fnu)


@pytest.mark.parametrize("tokens", [6, 192])
def test_staged_lookup_host_and_hbm_match_flag_off(tokens):
    heads, dim = 24, 256
    weight, scale = _mxfp4_table(rows=500, dim=dim, seed=tokens)
    gen = torch.Generator().manual_seed(tokens + 1)
    indices = torch.randint(0, 500, (tokens, heads), dtype=torch.int64, generator=gen)
    packed = pack_rows(
        weight, scale, indices, row_start=0, padded_tokens=tokens, mxfp4=True
    )
    ids = local_row_ids(tokens, 1, heads, "cpu")[:, 0]
    host = SimpleNamespace(dim=dim, mxfp4=True, tpu_hash_index=0, tpu_hbm_op=None)
    rank = torch.tensor([[0]], dtype=torch.int32)

    def fake_op(hash_ids, table, scales, operand):
        return pack_rows(
            weight,
            scale,
            hash_ids.long(),
            row_start=0,
            padded_tokens=hash_ids.shape[0],
            mxfp4=True,
        )

    hbm = SimpleNamespace(
        dim=dim,
        mxfp4=True,
        tpu_hash_index=0,
        tpu_hbm_op=fake_op,
        tpu_hbm_table=None,
        tpu_hbm_scales=None,
        tpu_hbm_rank=rank,
    )
    staged_ids = (indices.to(torch.int32).reshape(-1),)
    outs = {}
    for flag in (False, True):
        with (
            _FLAG.override(flag),
            tpu_envs.SGLANG_TPU_DSV41_ENGRAM_HBM_MAX_TOKENS.override(256),
        ):
            outs[flag] = (
                staged_lookup(host, ids, (packed,)),
                staged_lookup(hbm, ids, staged_ids),
                # A late-layer tail subset of the host-staged rows.
                staged_lookup(host, ids[torch.tensor([3, 1, 5])], (packed,)),
            )
    for a, b in zip(outs[False], outs[True]):
        _assert_bitwise(a, b)
    _assert_bitwise(outs[True][0], outs[True][1])


# ------------------------------------------------ column_tables / row_range

_LOOKUP_CHECK = textwrap.dedent(
    """
    import os
    os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=8"
    import jax, numpy as np, torch
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from sglang_tpu.models.deepseek_v41 import engram_hbm

    W = 8
    mesh = Mesh(np.array(jax.devices()[:W]), ("model",))
    rng = np.random.default_rng(0)
    put = lambda a: jax.device_put(a, NamedSharding(mesh, P("model", None)))

    def bounds_of(sizes):
        return tuple(int(x) for x in np.concatenate([[0], np.cumsum(sizes)]))

    def world_of(bounds, dim=256):
        plan = engram_hbm.plan_shards(bounds, W)
        n = bounds[-1]
        weight = torch.from_numpy(rng.integers(0, 256, (n, dim // 2), dtype=np.uint8))
        scale = torch.from_numpy(rng.integers(0, 256, (n, dim // 32), dtype=np.uint8))
        return plan, weight, scale

    def operands(plan):
        ranks = np.arange(W, dtype=np.int32)[:, None]
        ranges = np.array([plan.row_range(r) for r in range(W)], np.int32)
        return put(ranks), put(ranges)

    def lookup(plan, weight, scale, ids, padded, glue, packed=False, spread=False):
        shards = [engram_hbm.upload_shard(weight, scale, plan=plan, rank=r,
                                          device="cpu", mxfp4=True, packed=packed)
                  for r in range(W)]
        ranks, ranges = operands(plan)
        fn = jax.jit(engram_hbm.make_lookup(
            mesh, plan, dim=256, padded_tokens=padded, mxfp4=True, packed=packed,
            spread_pad=spread, glue_fuse=glue))
        args = (put(ids.reshape(-1, plan.num_cols).astype(np.int32)),
                put(np.concatenate([s[0].numpy() for s in shards])),
                put(np.concatenate([s[1].numpy() for s in shards])),
                ranges if glue else ranks)
        return np.asarray(fn(*args)), fn, args

    even = bounds_of(rng.integers(150, 300, 24))     # 24 / 8: identity tables
    uneven6 = bounds_of([211, 199, 223, 197, 227, 193])  # ranks own 0 or 1
    uneven26 = bounds_of(rng.integers(50, 90, 26))   # 26 / 8: 3 or 4 per rank
    for name, bounds in (("even", even), ("uneven6", uneven6), ("uneven26", uneven26)):
        plan, weight, scale = world_of(bounds)
        for tokens, padded, counts in ((6, 6, [6] * W),
                                       (12, 16, [12, 0, 5, 12, 1, 12, 7, 3]),
                                       (64, 64, [64, 0, 0, 0, 0, 0, 0, 0]),
                                       (8, 8, [0] * W)):
            lo, hi = np.array(bounds[:-1]), np.array(bounds[1:])
            ids = rng.integers(lo, hi, size=(W, tokens, plan.num_cols))
            ids[:, 0, -1] = bounds[-1] - 1
            ids[:, -1, 0] = bounds[-1] + 3  # past the table: no owner
            for r, n in enumerate(counts):
                ids[r, n:] = -1
            for packed, spread in ((False, False), (False, True), (True, True)):
                off, _, _ = lookup(plan, weight, scale, ids, padded, False,
                                   packed, spread)
                on, _, _ = lookup(plan, weight, scale, ids, padded, True,
                                  packed, spread)
                assert off.dtype == on.dtype == np.int32, (off.dtype, on.dtype)
                np.testing.assert_array_equal(off, on, err_msg=f"{name} {tokens}")

    # Structure: the identity plan drops both column gathers and the dynamic
    # slice of the range constant; uneven plans keep their column gathers.
    def census(bounds, glue):
        plan, weight, scale = world_of(bounds)
        ids = np.zeros((W, 6, plan.num_cols), np.int64)
        _, fn, args = lookup(plan, weight, scale, ids, 6, glue)
        text = str(jax.make_jaxpr(fn)(*args))
        return text.count("gather["), text.count("dynamic_slice[")
    off_g, off_d = census(even, False)
    on_g, on_d = census(even, True)
    assert off_g == on_g + 2 and on_d == 0 < off_d, (off_g, off_d, on_g, on_d)
    un_off_g, _ = census(uneven26, False)
    un_on_g, un_on_d = census(uneven26, True)
    assert un_on_g == un_off_g and un_on_d == 0, (un_off_g, un_on_g, un_on_d)

    # Boot self-test with the range operand, both plans; a corrupted row fails.
    for bounds in (even, uneven6):
        plan, weight, scale = world_of(bounds)
        sids = engram_hbm.sentinel_ids(plan, 2)
        got, _, _ = lookup(plan, weight, scale, np.tile(sids, (W, 1)), 2, True)
        got = got.reshape(W, -1)
        for r in range(W):
            engram_hbm.check_sentinel_rows(
                torch.from_numpy(got[r].copy()), ids=sids, weight=weight,
                scale=scale.view(torch.float8_e8m0fnu), plan=plan, mxfp4=True,
                layer=0)
    try:
        engram_hbm.make_lookup(mesh, plan, dim=96, glue_fuse=True)
        raise AssertionError("an FP8 glue-fuse lookup was accepted")
    except ValueError as e:
        assert "MXFP4" in str(e)
    print("GLUE_LOOKUP_OK")
    """
)


def test_g2_g3_lookup_equals_rank_operand_lookup():
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 5))
    env = dict(os.environ, JAX_PLATFORMS="cpu")
    env["PYTHONPATH"] = os.pathsep.join(
        [os.path.join(root, "python"), root, env.get("PYTHONPATH", "")]
    )
    proc = subprocess.run(
        [sys.executable, "-c", _LOOKUP_CHECK],
        capture_output=True,
        text=True,
        timeout=600,
        env=env,
        stdin=subprocess.DEVNULL,
    )
    assert "GLUE_LOOKUP_OK" in proc.stdout, proc.stderr[-3000:]


# SGLANG_TPU_DSV41_ENGRAM_HBM_TP8_DEDUP: with the same ids on every rank (the TP8
# layout) the deduplicated lookup equals the full exchange bitwise, with one
# all-to-all instead of two; uneven column splits are refused.
_DEDUP_CHECK = textwrap.dedent(
    """
    import os
    os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=8"
    import jax, numpy as np, torch
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from sglang_tpu.models.deepseek_v41 import engram_hbm

    W = 8
    mesh = Mesh(np.array(jax.devices()[:W]), ("model",))
    rng = np.random.default_rng(1)
    put = lambda a: jax.device_put(a, NamedSharding(mesh, P("model", None)))
    sizes = rng.integers(150, 300, 24)
    bounds = tuple(int(x) for x in np.concatenate([[0], np.cumsum(sizes)]))
    plan = engram_hbm.plan_shards(bounds, W)
    n = bounds[-1]
    weight = torch.from_numpy(rng.integers(0, 256, (n, 128), dtype=np.uint8))
    scale = torch.from_numpy(rng.integers(0, 256, (n, 8), dtype=np.uint8))
    ranges = put(np.array([plan.row_range(r) for r in range(W)], np.int32))
    for packed in (False, True):
        shards = [engram_hbm.upload_shard(weight, scale, plan=plan, rank=r,
                                          device="cpu", mxfp4=True, packed=packed)
                  for r in range(W)]
        table = put(np.concatenate([s[0].numpy() for s in shards]))
        scales = put(np.concatenate([s[1].numpy() for s in shards]))
        for tokens, padded in ((6, 6), (12, 16), (24, 24)):
            lo, hi = np.array(bounds[:-1]), np.array(bounds[1:])
            ids = rng.integers(lo, hi, size=(tokens, 24))
            ids[0, -1] = n - 1
            ids[-1, 0] = n + 3  # past the table: no owner
            ids[tokens - 2:] = -1  # padding tokens
            h = put(np.tile(ids, (W, 1)).astype(np.int32))  # every rank the same
            outs, a2a = [], []
            for dedup in (False, True):
                fn = jax.jit(engram_hbm.make_lookup(
                    mesh, plan, dim=256, padded_tokens=padded, mxfp4=True,
                    packed=packed, glue_fuse=True, tp8_dedup=dedup))
                outs.append(np.asarray(fn(h, table, scales, ranges)))
                jaxpr = str(jax.make_jaxpr(fn)(h, table, scales, ranges))
                a2a.append(jaxpr.count("all_to_all["))
            np.testing.assert_array_equal(outs[1], outs[0], err_msg=f"{packed} {tokens}")
            assert a2a == [2, 1], a2a
    # The boot self-test's sentinel ids (the same on every rank) pass.
    shards = [engram_hbm.upload_shard(weight, scale, plan=plan, rank=r, device="cpu",
                                      mxfp4=True) for r in range(W)]
    sids = engram_hbm.sentinel_ids(plan, 2)
    fn = jax.jit(engram_hbm.make_lookup(mesh, plan, dim=256, padded_tokens=2,
                                        mxfp4=True, glue_fuse=True, tp8_dedup=True))
    got = np.asarray(fn(put(np.tile(sids, (W, 1))),
                        put(np.concatenate([s[0].numpy() for s in shards])),
                        put(np.concatenate([s[1].numpy() for s in shards])),
                        ranges)).reshape(W, -1)
    for r in range(W):
        engram_hbm.check_sentinel_rows(
            torch.from_numpy(got[r].copy()), ids=sids, weight=weight,
            scale=scale.view(torch.float8_e8m0fnu), plan=plan, mxfp4=True, layer=0)
    uneven = engram_hbm.plan_shards(tuple(range(0, 27 * 10, 10)), W)  # 26 columns
    for kwargs in (dict(plan=uneven, glue_fuse=True), dict(plan=plan, glue_fuse=False)):
        try:
            engram_hbm.make_lookup(mesh, dim=256, mxfp4=True, tp8_dedup=True, **kwargs)
            raise AssertionError(f"accepted {kwargs}")
        except ValueError:
            pass
    print("DEDUP_LOOKUP_OK")
    """
)


def test_tp8_dedup_lookup_equals_the_full_exchange():
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 5))
    env = dict(os.environ, JAX_PLATFORMS="cpu")
    env["PYTHONPATH"] = os.pathsep.join(
        [os.path.join(root, "python"), root, env.get("PYTHONPATH", "")]
    )
    proc = subprocess.run(
        [sys.executable, "-c", _DEDUP_CHECK],
        capture_output=True,
        text=True,
        timeout=600,
        env=env,
        stdin=subprocess.DEVNULL,
    )
    assert "DEDUP_LOOKUP_OK" in proc.stdout, proc.stderr[-3000:]


@pytest.mark.parametrize("tp8", [False, True])
def test_tp8_dedup_only_under_the_tp8_layout(tp8):
    from sglang_tpu.models.deepseek_v41 import engram_hbm

    bounds = (0, 20, 40, 60, 80)
    plan = engram_hbm.plan_shards(bounds, 2)
    built = []
    with (
        _FLAG.override(True),
        tpu_envs.SGLANG_TPU_DSV41_ENGRAM_HBM_TP8_DEDUP.override(True),
        mock.patch(
            "sglang_tpu.attn_tp_runtime.dsv41_tp8_layout_enabled", return_value=tp8
        ),
    ):
        engram_hbm.attach_shard(
            _embed(True, rows=80),
            hash_index=0,
            column_bounds=bounds,
            world=2,
            rank=1,
            device="cpu",
            build_op=lambda *key: built.append(key) or "op",
        )
    key = (0, plan, 256, True, False, False, 0, False, True)
    assert built == [key + (False, True) if tp8 else key]


def _embed(mxfp4, dim=256, rows=60, seed=3):
    weight, scale = _mxfp4_table(rows, dim, seed)
    if not mxfp4:
        weight = torch.randint(0, 120, (rows, dim), dtype=torch.uint8).view(
            torch.float8_e4m3fn
        )
    embed = torch.nn.Module()
    embed.weight, embed.scale, embed.dim, embed.mxfp4 = weight, scale, dim, mxfp4
    embed.tpu_hash_index = 0
    return embed


@pytest.mark.parametrize("flag", [False, True])
def test_g3_attach_shard_and_both_callers_select_the_operand(flag):
    from sglang_tpu.models.deepseek_v41 import engram_hbm

    bounds = (0, 20, 40, 60)
    built, seen = [], []
    plan = engram_hbm.plan_shards(bounds, 2)

    def build_op(*key):
        built.append(key)

        def op(hash_ids, table, scales, operand):
            seen.append(operand)
            # One rank holding every row (the self-test's contract).
            return pack_rows(
                embed.weight,
                embed.scale,
                hash_ids.long(),
                row_start=0,
                padded_tokens=hash_ids.shape[0],
                mxfp4=True,
            )

        return op

    embed = _embed(True)
    with _FLAG.override(flag):
        engram_hbm.attach_shard(
            embed,
            hash_index=0,
            column_bounds=bounds,
            world=2,
            rank=1,
            device="cpu",
            build_op=build_op,
        )
        engram_hbm._self_test_lookup(embed, layer=0, plan=plan)
        engram_host._hbm_packed_rows(
            embed, torch.zeros(2 * 3, dtype=torch.int32), heads=3
        )
    if flag:
        assert built == [(0, plan, 256, True, False, False, 0, False, True)]
        assert torch.equal(
            embed.tpu_hbm_range, torch.tensor([[20, 60]], dtype=torch.int32)
        )
        assert all(op is embed.tpu_hbm_range for op in seen)
    else:
        assert built == [(0, plan, 256, True)]
        assert "tpu_hbm_range" not in embed._buffers
        assert all(op is embed.tpu_hbm_rank for op in seen)
    assert len(seen) == 2
    # FP8 keeps the rank operand and its op key with the flag on.
    fp8, built[:] = _embed(False), []
    with _FLAG.override(True):
        engram_hbm.attach_shard(
            fp8,
            hash_index=0,
            column_bounds=bounds,
            world=2,
            rank=0,
            device="cpu",
            build_op=lambda *key: built.append(key) or "op",
        )
    assert built == [(0, plan, 256, False)]
    assert "tpu_hbm_range" not in fp8._buffers
    assert engram_host.hbm_lookup_operand(fp8) is fp8.tpu_hbm_rank


def test_g3_op_name_and_fake_shape():
    from sglang_tpu.models.deepseek_v41 import engram_hbm

    names = []

    class _Op:
        def register_fake(self, fn):
            self.fake = fn

    def export(name, fn, **kw):
        names.append(name)
        return _Op()

    plan = engram_hbm.plan_shards(tuple(range(0, 25 * 10, 10)), 8)
    stubs = {
        "torch_tpu": mock.MagicMock(),
        "torch_tpu._internal": mock.MagicMock(),
        "torch_tpu._internal.pallas": mock.MagicMock(),
        "sglang_tpu.pallas_jax_op": SimpleNamespace(cpu_export_jax_op=export),
        "sglang_tpu.models.deepseek_v41.fused_ep_mesh_check": mock.MagicMock(),
    }
    # Import JAX before patching sys.modules: patch.dict removes modules first
    # imported inside it on exit, and a later JAX import then aborts on its
    # native (absl) state.
    import jax  # noqa: F401
    import jax.numpy  # noqa: F401

    with (
        mock.patch.dict(sys.modules, stubs),
        mock.patch.object(engram_hbm, "make_lookup"),
    ):
        op = engram_hbm.build_lookup_op.__wrapped__(
            3, plan, 256, True, False, False, 0, True, True
        )
        engram_hbm.build_lookup_op.__wrapped__(
            3, plan, 256, True, False, False, 0, True
        )
    assert names[0].endswith("_mxfp4sg") and names[1].endswith("_mxfp4s")
    h = torch.zeros(6, 24, dtype=torch.int32)
    out = op.fake(h, None, None, torch.zeros(1, 2, dtype=torch.int32))
    assert out.shape == (6 * packed_row_words(24, 256, 1, mxfp4=True),)


# ----------------------------------------------------------- gate_product


def _engram_module(seed, hc=4, dim=64):
    from sglang.srt.layers.engram import Engram

    gen = torch.Generator().manual_seed(seed)
    m = object.__new__(Engram)
    torch.nn.Module.__init__(m)
    m.q_weight = torch.nn.Parameter(
        torch.randn(hc, dim, generator=gen), requires_grad=False
    )
    m.k_weight = torch.nn.Parameter(
        torch.randn(hc, dim, generator=gen).to(torch.bfloat16), requires_grad=False
    )
    # Tiny and subnormal-producing products stay the same f32 multiply.
    m.k_weight.data[0, :4] = torch.tensor([1e-30, -1e-30, 0.0, -0.0])
    return m


def _model(*engrams):
    model = torch.nn.Module()
    model.model = torch.nn.Module()
    model.model.layers = torch.nn.ModuleList()
    for e in engrams:
        layer = torch.nn.Module()
        layer.engram = e
        model.model.layers.append(layer)
    return model


def _gate_args(m, seed=0, tokens=5):
    gen = torch.Generator().manual_seed(seed)
    hc, dim = m.q_weight.shape
    x = torch.randn(tokens, hc, dim, generator=gen).to(torch.bfloat16)
    kv = torch.randn(tokens, (hc + 1) * dim, generator=gen).to(torch.bfloat16)
    return x, kv


def _gate(m, x, kv):
    from sglang.srt.layers.engram import engram_gate

    return hooks.tpu_dsv41_engram_gate(
        engram_gate, x, kv, m.q_weight, m.k_weight, 1e-6, 1e-6
    )


def _gate_bitwise(a, b):
    assert a.dtype == b.dtype == torch.bfloat16 and a.shape == b.shape
    assert torch.equal(a.view(torch.int16), b.view(torch.int16))


def test_g4_off_is_untouched():
    m = _engram_module(0)
    model = _model(m)
    with _FLAG.override(False), mock.patch.object(engram_glue, "gate_weight_for") as g:
        hooks.tpu_dsv41_prepare_shifted_mhc(None, model, is_nextn=True)
        _gate(m, *_gate_args(m))
    g.assert_not_called()
    assert engram_glue.GATE_WEIGHT not in m._buffers


def test_g4_buffer_bitwise_and_engaged_under_direct_tracer_substitution():
    from torch.nn.utils.stateless import _reparametrize_module

    m = _engram_module(1)
    model = _model(m)
    x, kv = _gate_args(m)
    with _FLAG.override(False):
        want = _gate(m, x, kv)
    with _FLAG.override(True):
        hooks.tpu_dsv41_prepare_shifted_mhc(None, model, is_nextn=False)
        buf = m._buffers[engram_glue.GATE_WEIGHT]
        product = m.q_weight.float() * m.k_weight.float()
        assert buf.dtype == torch.float32
        assert torch.equal(buf.view(torch.int32), product.view(torch.int32))
        _gate_bitwise(_gate(m, x, kv), want)
        # The direct tracer swaps every named parameter and buffer for fresh
        # placeholders (direct_compile: _reparametrize_module, tie_weights,
        # stack_weights); a tag on the original parameter would be lost.
        fresh = {
            name: t.detach().clone()
            for name, t in [*model.named_parameters(), *model.named_buffers()]
        }
        name = next(n for n in fresh if n.endswith(engram_glue.GATE_WEIGHT))
        with _reparametrize_module(model, fresh, tie_weights=True, stack_weights=True):
            assert m.q_weight is fresh["model.layers.0.engram.q_weight"]
            assert engram_glue.gate_weight_for(m.q_weight, m.k_weight) is fresh[name]
            traced = _gate(m, x, kv)
            # Engaged: a different placeholder value changes the output.
            fresh[name].zero_()
            zeroed = _gate(m, x, kv)
        _gate_bitwise(traced, want)
        assert not torch.equal(zeroed, want)
        # Restored: the real buffer again, unchanged.
        assert m._buffers[engram_glue.GATE_WEIGHT] is buf
        _gate_bitwise(_gate(m, x, kv), want)


def test_g4_refresh_in_place_after_direct_update_reset_and_custom_loader():
    m = _engram_module(2)
    model = _model(m)
    x, kv = _gate_args(m, seed=4)
    with _FLAG.override(True):
        hooks.tpu_dsv41_prepare_shifted_mhc(None, model, is_nextn=True)
        buf = m._buffers[engram_glue.GATE_WEIGHT]

        def fresh_want():
            with _FLAG.override(False):
                return _gate(m, x, kv)

        def check():
            assert m._buffers[engram_glue.GATE_WEIGHT] is buf  # copy_, same tensor
            want = m.q_weight.float() * m.k_weight.float()
            assert torch.equal(buf.view(torch.int32), want.view(torch.int32))
            _gate_bitwise(_gate(m, x, kv), fresh_want())

        # Raw direct update: writes the parameter, then the AFTER hook.
        new_q = torch.randn_like(m.q_weight)
        m.q_weight.data.copy_(new_q)
        assert not torch.equal(buf, m.q_weight.float() * m.k_weight.float())
        hooks.tpu_dsv41_refresh_shifted_mhc_after_direct_update(
            None, model, [("model.layers.0.engram.q_weight", new_q)]
        )
        check()

        # Online reload through load_weights -> post_load_weights.
        m.k_weight.data.mul_(2)
        hooks.tpu_dsv41_prepare_shifted_mhc(None, model, is_nextn=False)
        check()

        # Weight checker (the hook wiring of the registry): the product is not a
        # checked tensor, and a reset of the checked tensors refreshes it.
        from sglang.srt.model_executor.weight_checker import WeightChecker
        from sglang.srt.plugins.hook_registry import HookType, _wrap_fn

        checker = WeightChecker.__new__(WeightChecker)
        checker._get_model = lambda: model
        with mock.patch.object(
            WeightChecker,
            "_model_state",
            _wrap_fn(
                WeightChecker._model_state,
                hooks.tpu_dsv41_exclude_packed_mhc_from_weight_checks,
                HookType.AROUND,
            ),
        ):
            names = set(dict(checker._model_state()))
            assert names == {
                "model.layers.0.engram.q_weight",
                "model.layers.0.engram.k_weight",
            }
            reset = _wrap_fn(
                WeightChecker._reset_tensors,
                hooks.tpu_dsv41_refresh_shifted_mhc_after_weight_reset,
                HookType.AFTER,
            )
            with mock.patch(
                "sglang.srt.model_executor.weight_checker._random_like",
                side_effect=lambda t: torch.rand_like(t),
            ):
                reset(checker)
        check()

        # A custom loader that writes the weights: refreshed after it.
        def loader(updater, named, load_format):
            m.q_weight.data.add_(1)
            return True, "ok"

        updater = SimpleNamespace(
            custom_weight_loaders={"my.loader": None}, get_model=lambda: model
        )
        assert hooks.tpu_dsv41_guard_shifted_mhc_custom_loader(
            loader, updater, [], load_format="my.loader"
        ) == (True, "ok")
        check()


def test_g4_refused_under_custom_loader_and_unknown_weights():
    m = _engram_module(3)
    model = _model(m)
    x, kv = _gate_args(m)
    with _FLAG.override(False):
        want = _gate(m, x, kv)
    with _FLAG.override(True):
        with mock.patch.object(
            engram_glue, "_custom_loader_configured", return_value=True
        ):
            hooks.tpu_dsv41_prepare_shifted_mhc(None, model, is_nextn=True)
        assert engram_glue.GATE_WEIGHT not in m._buffers
        _gate_bitwise(_gate(m, x, kv), want)
        # Weights of no registered module (e.g. a caller's own tensors): fallback.
        other = _engram_module(3)
        assert engram_glue.gate_weight_for(other.q_weight, other.k_weight) is None
        _gate_bitwise(_gate(other, x, kv), want)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))


def test_unpack_rows_traces_without_graph_breaks():
    """unpack_rows runs inside compiled programs: it may not graph-break, and it
    matches eager."""
    torch._dynamo.reset()
    g = torch.Generator().manual_seed(11)
    tokens, heads, dim = 6, 24, 256
    payload = torch.randint(
        0, 256, (tokens, heads, dim // 2), dtype=torch.uint8, generator=g
    )
    scales = torch.randint(
        0, 256, (tokens, heads, dim // 32), dtype=torch.uint8, generator=g
    )
    packed = _words(payload, scales)

    def f(p):
        return unpack_rows(p, tokens=tokens, heads=heads, dim=dim, mxfp4=True)

    # Cold: nothing logged yet, and the compiled call runs before any eager one.
    engram_glue._LOGGED.clear()
    with _FLAG.override(True):
        compiled = torch.compile(f, backend="eager", fullgraph=True)(packed)
        eager = f(packed)
    _assert_bitwise(eager, compiled)


def test_log_part_logs_under_the_direct_tracer(caplog):
    """direct_compile traces with torch.compiler._is_compiling_flag set (so
    is_compiling() is True) but runs Python: engagement lines must still print;
    only Dynamo tracing skips them."""
    engram_glue._LOGGED.clear()
    with mock.patch.object(torch.compiler, "_is_compiling_flag", True):
        assert torch.compiler.is_compiling()
        with caplog.at_level("INFO", logger=engram_glue.logger.name):
            engram_glue.log_part("gate_product", True, "buffer")
    assert "site=engram_glue_fuse part=gate_product used=True why=buffer" in caplog.text
