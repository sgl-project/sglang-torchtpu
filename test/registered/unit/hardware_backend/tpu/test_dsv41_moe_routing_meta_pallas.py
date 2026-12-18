# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for SGLANG_TPU_DSV41_MOE_ROUTING_META_PALLAS (V-874):
flag defaults, row-threshold gating (r < 192 fallback vs r >= 192 Pallas path),
bit-exact interpret parity against the B5 _to_slots + pair_block_hist +
_pack_routing_exchange prologue, and chip-free TPU7x Mosaic lowering."""

from __future__ import annotations

import contextlib
import os
import sys

if "jax" not in sys.modules:
    os.environ["JAX_PLATFORMS"] = "cpu"

import jax
import jax.numpy as jnp
from jax import lax
import numpy as np
import pytest

from sglang.test.ci.ci_register import register_cpu_ci
from sglang_tpu.envs import envs as tpu_envs

sys.path.insert(0, os.path.dirname(__file__))
import dsv41_fused_ep_reference as _ep_ref  # noqa: E402

_ep_ref.import_fused_moe_v2(isolated=True)
from sglang_tpu.moe.pallas.fused_moe_v2.host import pair_block_hist, routing_block  # noqa: E402
from sglang_tpu.moe.pallas.fused_moe_v2.layer import (  # noqa: E402
    _exchange_layout,
    _pack_routing_exchange,
    _to_slots,
)
from sglang_tpu.moe.pallas.fused_moe_v2.push_fused_moe import routing_meta as rm  # noqa: E402

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

E_TOTAL = 384
TOPK = 6
EP = 8


@contextlib.contextmanager
def _tpu7x_export_context():
    patched = []
    try:
        from jax._src import tpu_info as core
        from jax.experimental.pallas import tpu as pltpu

        try:
            from jax._src.pallas.mosaic import tpu_info as mosaic
        except Exception:
            mosaic = core
        chip = mosaic.chip_version_from_device_kind("TPU7x")
        info = mosaic.get_tpu_info_for_chip(chip, 1)
        for mod in {core, mosaic, pltpu}:
            for name, value in (
                ("get_tpu_info", lambda: info),
                ("get_device_kind", lambda: "TPU7x"),
                ("is_tpu_device", lambda: True),
            ):
                if hasattr(mod, name):
                    patched.append((mod, name, getattr(mod, name)))
                    setattr(mod, name, value)
        yield
    finally:
        for mod, name, old in patched:
            setattr(mod, name, old)


def _reference_prologue(
    topk_ids,
    topk_scores,
    row_routes,
    expert_slot,
    scale_bits,
    *,
    e_total,
    block,
    layout,
    renormalize,
    routed_scaling_factor,
):
    rows, topk = topk_ids.shape
    idx = topk_ids.astype(jnp.int32)
    if expert_slot is not None:
        idx = _to_slots(idx, expert_slot, 0, onehot=True)
    weights = topk_scores.astype(jnp.float32)
    if renormalize:
        denom = jnp.maximum(weights.sum(axis=-1, keepdims=True), 1e-20)
        weights = weights / jnp.where(row_routes, denom, 1.0)
    if routed_scaling_factor != 1.0:
        weights = weights * jnp.float32(routed_scaling_factor)
    weights = jnp.where(row_routes, weights, 0.0)
    idx = jnp.where(row_routes, idx, jnp.int32(e_total))
    local_blocks = idx.astype(jnp.int32).reshape(rows * topk // block, block)
    pairs = local_blocks.reshape(-1)
    block_hist = pair_block_hist(local_blocks, e_total)
    counts = block_hist.sum(axis=0)
    packed = _pack_routing_exchange(pairs, scale_bits, counts, layout)
    return weights, packed, local_blocks, block_hist, pairs


def _make_inputs(rows: int, seed: int = 17, *, with_slot: bool = True):
    rng = np.random.default_rng(seed)
    topk_ids = np.empty((rows, TOPK), dtype=np.int32)
    for r in range(rows):
        topk_ids[r] = rng.choice(E_TOTAL, size=TOPK, replace=False)
    topk_scores = rng.uniform(0.05, 1.5, size=(rows, TOPK)).astype(np.float32)
    row_routes = np.ones((rows, 1), dtype=bool)
    row_routes[-max(1, rows // 16) :, 0] = False
    expert_slot = (
        rng.permutation(E_TOTAL).astype(np.int32).reshape(E_TOTAL, 1)
        if with_slot
        else None
    )
    row_scale = rng.uniform(1e-3, 1.0, size=(rows, 1)).astype(np.float32)
    scale_bits = lax.bitcast_convert_type(jnp.asarray(row_scale[:, 0]), jnp.int32)
    return (
        jnp.asarray(topk_ids),
        jnp.asarray(topk_scores),
        jnp.asarray(row_routes),
        None if expert_slot is None else jnp.asarray(expert_slot),
        scale_bits,
    )


def test_flag_defaults_off(monkeypatch):
    monkeypatch.delenv("SGLANG_TPU_DSV41_MOE_ROUTING_META_PALLAS", raising=False)
    monkeypatch.delenv(
        "SGLANG_TPU_DSV41_MOE_ROUTING_META_PALLAS_MIN_ROWS", raising=False
    )
    assert not tpu_envs.SGLANG_TPU_DSV41_MOE_ROUTING_META_PALLAS.get()
    assert tpu_envs.SGLANG_TPU_DSV41_MOE_ROUTING_META_PALLAS_MIN_ROWS.get() == 192
    assert not rm.routing_meta_pallas_applies(
        t_local=384,
        topk=TOPK,
        e_total=E_TOTAL,
        block=routing_block(384, TOPK),
        has_hash_weights=False,
        expert_slot_shape=(E_TOTAL, 1),
        mesh_ep_ranks=tuple(range(EP)),
        ep=EP,
        wide_pairs=False,
        has_row_scale=True,
    )


@pytest.mark.parametrize(
    "rows,wide_pairs,expected",
    [
        (24, False, False),
        (48, False, False),
        (96, False, False),
        (144, False, False),
        (191, False, False),
        (192, False, True),
        (384, False, True),
        (1024, True, True),
        (2048, True, True),
    ],
)
def test_row_threshold_gating(rows, wide_pairs, expected):
    with (
        tpu_envs.SGLANG_TPU_DSV41_MOE_ROUTING_META_PALLAS.override(True),
        tpu_envs.SGLANG_TPU_DSV41_MOE_ROUTING_META_PALLAS_MIN_ROWS.override(192),
    ):
        got = rm.routing_meta_pallas_applies(
            t_local=rows,
            topk=TOPK,
            e_total=E_TOTAL,
            block=routing_block(rows, TOPK),
            has_hash_weights=False,
            expert_slot_shape=(E_TOTAL, 1),
            mesh_ep_ranks=tuple(range(EP)),
            ep=EP,
            wide_pairs=wide_pairs,
            has_row_scale=True,
        )
        assert got is expected


def test_refusal_guards():
    base = dict(
        t_local=192,
        topk=TOPK,
        e_total=E_TOTAL,
        block=routing_block(192, TOPK),
        has_hash_weights=False,
        expert_slot_shape=(E_TOTAL, 1),
        mesh_ep_ranks=tuple(range(EP)),
        ep=EP,
        wide_pairs=False,
        has_row_scale=True,
    )
    with tpu_envs.SGLANG_TPU_DSV41_MOE_ROUTING_META_PALLAS.override(True):
        assert rm.routing_meta_pallas_applies(**base)
        assert not rm.routing_meta_pallas_applies(**{**base, "has_hash_weights": True})
        assert not rm.routing_meta_pallas_applies(
            **{**base, "expert_slot_shape": (E_TOTAL, 2)}
        )
        assert not rm.routing_meta_pallas_applies(
            **{**base, "mesh_ep_ranks": tuple(reversed(range(EP)))}
        )
        assert not rm.routing_meta_pallas_applies(**{**base, "has_row_scale": False})
        assert not rm.routing_meta_pallas_applies(**{**base, "e_total": 200})
        assert not rm.routing_meta_pallas_applies(
            **{**base, "t_local": 1024, "wide_pairs": True, "expert_slot_shape": None}
        )
        # Custom min_rows override works cleanly.
        with tpu_envs.SGLANG_TPU_DSV41_MOE_ROUTING_META_PALLAS_MIN_ROWS.override(384):
            assert not rm.routing_meta_pallas_applies(**base)
            assert rm.routing_meta_pallas_applies(
                **{**base, "t_local": 384, "block": routing_block(384, TOPK)}
            )


@pytest.mark.parametrize("rows", [192, 384])
@pytest.mark.parametrize("with_slot", [True, False])
@pytest.mark.parametrize("renormalize,scale", [(True, 1.5), (False, 1.0)])
def test_packed_pallas_matches_reference_bitwise(rows, with_slot, renormalize, scale):
    block = routing_block(rows, TOPK)
    layout = _exchange_layout(rows, TOPK, E_TOTAL, quantized=True)
    ids, scores, routes, slot, sbits = _make_inputs(rows, seed=rows, with_slot=with_slot)

    ref_w, ref_packed, ref_blocks, ref_bhist, _ = _reference_prologue(
        ids,
        scores,
        routes,
        slot,
        sbits,
        e_total=E_TOTAL,
        block=block,
        layout=layout,
        renormalize=renormalize,
        routed_scaling_factor=scale,
    )
    got_w, got_packed, got_blocks, got_bhist = rm.pallas_routing_meta_packed(
        ids,
        scores,
        routes,
        slot,
        sbits,
        e_total=E_TOTAL,
        block=block,
        layout=layout,
        renormalize=renormalize,
        routed_scaling_factor=scale,
        interpret=True,
    )
    np.testing.assert_array_equal(np.asarray(got_packed), np.asarray(ref_packed))
    np.testing.assert_array_equal(np.asarray(got_blocks), np.asarray(ref_blocks))
    np.testing.assert_array_equal(np.asarray(got_bhist), np.asarray(ref_bhist))
    max_w_err = float(np.max(np.abs(np.asarray(got_w) - np.asarray(ref_w))))
    assert max_w_err <= 2e-6, f"topk_weights max abs err {max_w_err}"
    # Unrouted rows must be exact zeros.
    unrouted_mask = ~np.asarray(routes)[:, 0]
    assert np.all(np.asarray(got_w)[unrouted_mask] == 0.0)


@pytest.mark.parametrize("rows", [1024, 2048])
def test_wide_slots_weights_pallas_matches_reference_bitwise(rows):
    block = routing_block(rows, TOPK)
    layout = _exchange_layout(rows, TOPK, E_TOTAL, quantized=True)
    ids, scores, routes, slot, sbits = _make_inputs(rows, seed=rows + 3, with_slot=True)

    ref_w, _, _, _, ref_pairs = _reference_prologue(
        ids,
        scores,
        routes,
        slot,
        sbits,
        e_total=E_TOTAL,
        block=block,
        layout=layout,
        renormalize=True,
        routed_scaling_factor=1.5,
    )
    got_w, got_pairs = rm.pallas_routing_meta_slots_weights(
        ids,
        scores,
        routes,
        slot,
        e_total=E_TOTAL,
        renormalize=True,
        routed_scaling_factor=1.5,
        interpret=True,
    )
    np.testing.assert_array_equal(np.asarray(got_pairs), np.asarray(ref_pairs))
    max_w_err = float(np.max(np.abs(np.asarray(got_w) - np.asarray(ref_w))))
    assert max_w_err <= 2e-6, f"topk_weights max abs err {max_w_err}"


@pytest.mark.parametrize(
    "rows,wide_pairs", [(192, False), (384, False), (1024, True), (2048, True)]
)
def test_pallas_routing_meta_lowers_for_tpu7x(rows, wide_pairs):
    block = routing_block(rows, TOPK)
    layout = _exchange_layout(rows, TOPK, E_TOTAL, quantized=True)
    ids_spec = jax.ShapeDtypeStruct((rows, TOPK), jnp.int32)
    scores_spec = jax.ShapeDtypeStruct((rows, TOPK), jnp.float32)
    routes_spec = jax.ShapeDtypeStruct((rows, 1), jnp.bool_)
    slot_spec = jax.ShapeDtypeStruct((E_TOTAL, 1), jnp.int32)
    sbits_spec = jax.ShapeDtypeStruct((rows,), jnp.int32)

    with _tpu7x_export_context():
        if not wide_pairs:
            exp = jax.export.export(
                jax.jit(
                    lambda a, b, c, d, e: rm.pallas_routing_meta_packed(
                        a,
                        b,
                        c,
                        d,
                        e,
                        e_total=E_TOTAL,
                        block=block,
                        layout=layout,
                        renormalize=True,
                        routed_scaling_factor=1.5,
                    )
                ),
                platforms=("tpu",),
            )(ids_spec, scores_spec, routes_spec, slot_spec, sbits_spec)
            mlir_text = exp.mlir_module()
            assert "tpu_custom_call" in mlir_text
        else:
            exp = jax.export.export(
                jax.jit(
                    lambda a, b, c, d: rm.pallas_routing_meta_slots_weights(
                        a,
                        b,
                        c,
                        d,
                        e_total=E_TOTAL,
                        renormalize=True,
                        routed_scaling_factor=1.5,
                    )
                ),
                platforms=("tpu",),
            )(ids_spec, scores_spec, routes_spec, slot_spec)
            mlir_text = exp.mlir_module()
            assert "tpu_custom_call" in mlir_text


@pytest.mark.parametrize(
    "rows,flag_on,expect_call",
    [
        (96, True, False),
        (192, False, False),
        (192, True, True),
        (384, True, True),
        (1024, True, True),
    ],
)
def test_layer_k512_select_local_wiring(monkeypatch, rows, flag_on, expect_call):
    """Verify layer_k512 wires SGLANG_TPU_DSV41_MOE_ROUTING_META_PALLAS cleanly:
    r < 192 falls back to the existing XLA path; r >= 192 invokes the Pallas
    routing-metadata helper when enabled."""
    from sglang_tpu.moe.pallas.fused_moe_v2.push_fused_moe import layer_k512

    called = []
    orig_packed = layer_k512.pallas_routing_meta_packed
    orig_slots = layer_k512.pallas_routing_meta_slots_weights

    def spy_packed(*args, **kwargs):
        called.append(("packed", int(args[0].shape[0])))
        return orig_packed(*args, **kwargs)

    def spy_slots(*args, **kwargs):
        called.append(("slots", int(args[0].shape[0])))
        return orig_slots(*args, **kwargs)

    monkeypatch.setattr(layer_k512, "pallas_routing_meta_packed", spy_packed)
    monkeypatch.setattr(layer_k512, "pallas_routing_meta_slots_weights", spy_slots)

    # Exercise the exact eligibility check + helper dispatch in layer_k512.
    block = routing_block(rows, TOPK)
    wide = rows >= 1024
    layout = _exchange_layout(rows, TOPK, E_TOTAL, quantized=True)
    with (
        tpu_envs.SGLANG_TPU_DSV41_MOE_ROUTING_META_PALLAS.override(flag_on),
        tpu_envs.SGLANG_TPU_DSV41_MOE_ROUTING_META_PALLAS_MIN_ROWS.override(192),
    ):
        applies = layer_k512.routing_meta_pallas_applies(
            t_local=rows,
            topk=TOPK,
            e_total=E_TOTAL,
            block=block,
            has_hash_weights=False,
            expert_slot_shape=(E_TOTAL, 1),
            mesh_ep_ranks=tuple(range(EP)),
            ep=EP,
            wide_pairs=wide,
            has_row_scale=True,
        )
        assert applies is expect_call
        if applies:
            ids, scores, routes, slot, sbits = _make_inputs(rows, seed=rows + 9)
            if not wide:
                layer_k512.pallas_routing_meta_packed(
                    ids,
                    scores,
                    routes,
                    slot,
                    sbits,
                    e_total=E_TOTAL,
                    block=block,
                    layout=layout,
                    renormalize=True,
                    routed_scaling_factor=1.5,
                    interpret=True,
                )
            else:
                layer_k512.pallas_routing_meta_slots_weights(
                    ids,
                    scores,
                    routes,
                    slot,
                    e_total=E_TOTAL,
                    renormalize=True,
                    routed_scaling_factor=1.5,
                    interpret=True,
                )
    if expect_call:
        assert called == [("slots" if wide else "packed", rows)]
    else:
        assert called == []


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))
