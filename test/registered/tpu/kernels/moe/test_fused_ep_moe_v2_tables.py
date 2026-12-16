# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Adapted for SGLang-TorchTPU from vllm-project/vllm-torchtpu (Apache-2.0).
# Source: tests/kernels/fused_moe/test_fused_ep_moe_v2_tables.py
# Source: tests/kernels/fused_moe/test_fused_ep_moe_v2_exchange.py
"""Routing-table identities, payload round trips and fused metadata parity."""

import sys
from functools import partial
from types import SimpleNamespace

from sglang.test.ci.ci_register import register_tpu_ci

register_tpu_ci(
    est_time=60,
    suite="stage-a-test-tpu-unit",
    chips=1,
    labels=["singlehost", "infra"],
)


import numpy as np
import pytest

jax = pytest.importorskip("jax")
jnp = jax.numpy

from sglang_tpu.moe.pallas.fused_moe_v2 import host, kernel, layer  # noqa: E402
from sglang_tpu.moe.pallas.fused_moe_v2.push_fused_moe import fusion  # noqa: E402
from sglang_tpu.moe.pallas.fused_moe_v2.push_fused_moe import routing  # noqa: E402
from sglang_tpu.moe.pallas.fused_moe_v2.push_fused_moe import (  # noqa: E402
    host as push_host,
)
from sglang_tpu.moe.pallas.fused_moe_v2.push_fused_moe import (  # noqa: E402
    layer as push_layer,
)


@pytest.fixture(autouse=True)
def _cpu_backend():
    """Keep every array in this file off the accelerator."""
    with jax.default_device(jax.devices("cpu")[0]):
        yield


# One decode-sized and one prefill-sized geometry, both at the 512-expert,
# top-10 layout of the 397B model vLLM-TorchTPU serves (8 shards).
GEOMETRIES = [
    pytest.param(8, 64, 64, 10, id="decode_t64_ep8_g64"),
    pytest.param(8, 512, 64, 10, id="prefill_t512_ep8_g64"),
    pytest.param(4, 128, 32, 8, id="ep4_g32_topk8"),
]


def _routing_inputs(ep, t_local, g_local, topk, *, skew, seed):
    """Routing indices and builder arguments for one step.

    `skew` reproduces low concurrency, where only a few experts are selected at
    all and most runs are empty -- the case where the alignment padding and the
    empty-region predicates actually differ from the uniform case.
    """
    e_total = g_local * ep
    T = t_local * ep
    rng = np.random.default_rng(seed)
    if skew:
        hot = rng.choice(e_total, size=max(4, e_total // 12), replace=False)
        idx = rng.choice(hot, size=(T, topk))
    else:
        idx = rng.integers(0, e_total, (T, topk))
    capacity = 128
    stride = host.ragged_stride_bound(T, topk, e_total, capacity)
    block = host.routing_block(t_local, topk)
    return jnp.asarray(idx.astype(np.int32)), dict(
        e_total=e_total,
        ep=ep,
        t_local=t_local,
        block=block,
        tile_m=capacity,
        shard_stride=stride,
    )


def _routing(ep, t_local, g_local, topk, *, skew, seed):
    idx, kwargs = _routing_inputs(ep, t_local, g_local, topk, skew=skew, seed=seed)
    return host.build_routing_tables(idx, **kwargs), kwargs["e_total"]


def _assert_arrays_equal(left, right, *, shard):
    assert len(left) == len(right)
    for i, (actual, expected) in enumerate(zip(left, right)):
        np.testing.assert_array_equal(
            np.asarray(actual),
            np.asarray(expected),
            err_msg=f"shard {shard}, table {i}",
        )


@pytest.mark.parametrize("ep,t_local,g_local,topk", GEOMETRIES)
@pytest.mark.parametrize("skew", [False, True], ids=["uniform", "skewed"])
@pytest.mark.parametrize("seed", [0, 1])
def test_sharded_plan_produces_the_same_kernel_operands(
    ep, t_local, g_local, topk, skew, seed
):
    """The decomposed plan changes plan arithmetic, not kernel inputs."""
    idx, kwargs = _routing_inputs(ep, t_local, g_local, topk, skew=skew, seed=seed)
    whole = host.build_routing_tables(idx, **kwargs)
    e_total = kwargs["e_total"]
    stride = kwargs["shard_stride"]
    flat = np.asarray(idx)
    counts = np.stack(
        [
            np.bincount(
                flat[d * t_local : (d + 1) * t_local].reshape(-1), minlength=e_total
            )
            for d in range(ep)
        ]
    ).astype(np.int32)

    for me in range(ep):
        seen = []

        def all_gather_rows(row, seen=seen):
            seen.append(np.asarray(row))
            return jnp.asarray(counts)

        shard = host.build_routing_tables_sharded(
            idx, jnp.int32(me), all_gather_rows=all_gather_rows, **kwargs
        )
        assert len(seen) == 1
        np.testing.assert_array_equal(seen[0].reshape(-1), counts[me])
        np.testing.assert_array_equal(
            np.asarray(shard.pos),
            np.asarray(whole.arrival_row[me * t_local : (me + 1) * t_local]),
        )

        whole_rows = np.asarray(host.local_slab_rows(whole, me, shard_stride=stride))
        shard_rows = np.asarray(host.local_slab_rows(shard, me, shard_stride=stride))
        whole_live = whole_rows < stride
        shard_live = shard_rows < stride
        np.testing.assert_array_equal(whole_live, shard_live)
        np.testing.assert_array_equal(whole_rows[whole_live], shard_rows[shard_live])

        for builder in (
            host.shard_transport_tables_in_blocks,
            host.shard_push_tables_in_rows,
        ):
            _assert_arrays_equal(
                builder(whole, me, e_total=e_total, ep=ep),
                builder(shard, me, e_total=e_total, ep=ep),
                shard=me,
            )
        whole_experts = host.shard_expert_slabs(whole, me, e_total=e_total, ep=ep)
        shard_experts = host.shard_expert_slabs(shard, me, e_total=e_total, ep=ep)
        _assert_arrays_equal(whole_experts, shard_experts, shard=me)
        np.testing.assert_array_equal(
            np.asarray(host.shard_token_gather(whole, me, shard_stride=stride)),
            np.asarray(host.shard_token_gather(shard, me, shard_stride=stride)),
        )

        whole_visit = host.expert_visit_list(whole_experts[0], g_local)
        shard_visit = host.expert_visit_list(shard_experts[0], g_local)
        _assert_arrays_equal(whole_visit, shard_visit, shard=me)
        np.testing.assert_array_equal(
            np.asarray(
                host.shard_count_vector(
                    whole, whole_experts[0], me, e_total=e_total, ep=ep
                )
            ),
            np.asarray(
                host.shard_count_vector(
                    shard, shard_experts[0], me, e_total=e_total, ep=ep
                )
            ),
        )


@pytest.mark.parametrize("ep,t_local,g_local,topk", GEOMETRIES)
@pytest.mark.parametrize("skew", [False, True], ids=["uniform", "skewed"])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_transport_tables_the_kernel_derives(ep, t_local, g_local, topk, skew, seed):
    """The three tables the kernel no longer prefetches equal the ones it does.

    Checked on every shard, not just rank 0: the builders slice by `me`, so an
    identity can hold at one shard and fail at another.
    """
    routing, e_total = _routing(ep, t_local, g_local, topk, skew=skew, seed=seed)
    for me in range(ep):
        (
            commit_start,
            commit_len,
            contrib_off,
            push_src,
            push_len,
            push_dst,
            _totals,
        ) = host.shard_transport_tables_in_blocks(
            routing, jnp.int32(me), e_total=e_total, ep=ep
        )
        true_rows, recv_row_off, _t = host.shard_push_tables_in_rows(
            routing, jnp.int32(me), e_total=e_total, ep=ep
        )
        del commit_start, true_rows

        np.testing.assert_array_equal(
            np.asarray(push_src),
            np.asarray(contrib_off),
            err_msg=f"push_src != contrib_off on shard {me}",
        )
        np.testing.assert_array_equal(
            np.asarray(push_len),
            np.asarray(commit_len),
            err_msg=f"push_len != commit_len on shard {me}; region_rows is no "
            "longer run_rows_aligned reshaped",
        )
        np.testing.assert_array_equal(
            np.asarray(push_dst) * host.ROWBLK,
            np.asarray(recv_row_off),
            err_msg=f"recv_row_off != push_dst * ROWBLK on shard {me}; "
            "recv_base no longer accumulates ALIGNED run lengths, so the "
            "kernel would push remote rows to the wrong offset",
        )


@pytest.mark.parametrize("ep,t_local,g_local,topk", GEOMETRIES)
@pytest.mark.parametrize("skew", [False, True], ids=["uniform", "skewed"])
def test_receive_offsets_are_block_aligned(ep, t_local, g_local, topk, skew):
    """The premise of the derivation, stated on its own.

    `push_dst * ROWBLK` can only reconstruct a row offset while every receive
    offset is a whole number of blocks. If that stops being true the identity
    above fails too, but this says why in one line.
    """
    routing, e_total = _routing(ep, t_local, g_local, topk, skew=skew, seed=7)
    for me in range(ep):
        _tr, recv_row_off, _t = host.shard_push_tables_in_rows(
            routing, jnp.int32(me), e_total=e_total, ep=ep
        )
        rem = np.asarray(recv_row_off) % host.ROWBLK
        assert not rem.any(), (
            f"receive row offsets are not {host.ROWBLK}-row aligned on shard "
            f"{me}: {np.unique(rem)}"
        )


@pytest.mark.parametrize("ep,t_local,g_local,topk", GEOMETRIES)
@pytest.mark.parametrize("all_padded", [False, True], ids=["partial", "all_padded"])
def test_padded_tokens_are_dropped_from_routing_tables(
    ep, t_local, g_local, topk, all_padded
):
    """Tokens with sentinel expert `e_total` add zero work and match across plans."""
    idx_jnp, kwargs = _routing_inputs(ep, t_local, g_local, topk, skew=False, seed=11)
    e_total = kwargs["e_total"]
    stride = kwargs["shard_stride"]
    idx = np.asarray(idx_jnp).copy()

    if all_padded:
        # Warmup (`_dummy_run`) marks every token on every shard as padded.
        idx[:, :] = e_total
    else:
        # Mark the second half of each shard's tokens as padded (`topk_idx = e_total`),
        # and mark shard 1 as completely padded (`0` active tokens).
        for d in range(ep):
            start = d * t_local if d == 1 else d * t_local + t_local // 2
            idx[start : (d + 1) * t_local, :] = e_total
    idx_padded = jnp.asarray(idx)

    whole = host.build_routing_tables(idx_padded, **kwargs)
    off_shard = host.off_shard_slab_row(stride, ep)

    # Every padded pair's slab_row must be the off-shard sentinel.
    padded_pair_mask = idx.reshape(-1) == e_total
    np.testing.assert_array_equal(
        np.asarray(whole.slab_row)[padded_pair_mask],
        np.full(padded_pair_mask.sum(), off_shard, dtype=np.int32),
    )
    if all_padded:
        np.testing.assert_array_equal(
            np.asarray(whole.run_rows), np.zeros((e_total, ep), dtype=np.int32)
        )
        np.testing.assert_array_equal(
            np.asarray(whole.expert_rows_aligned), np.zeros(e_total, dtype=np.int32)
        )
        np.testing.assert_array_equal(
            np.asarray(whole.recv_rows), np.zeros(ep, dtype=np.int32)
        )
    else:
        # Shard 1 has 0 valid tokens, so it sends 0 rows to every expert.
        np.testing.assert_array_equal(
            np.asarray(whole.run_rows)[:, 1], np.zeros(e_total, dtype=np.int32)
        )

    counts = np.stack(
        [
            np.bincount(
                idx[d * t_local : (d + 1) * t_local][
                    idx[d * t_local : (d + 1) * t_local] < e_total
                ],
                minlength=e_total,
            )
            for d in range(ep)
        ]
    ).astype(np.int32)

    for me in range(ep):
        shard = host.build_routing_tables_sharded(
            idx_padded,
            jnp.int32(me),
            all_gather_rows=lambda _row: jnp.asarray(counts),
            **kwargs,
        )
        np.testing.assert_array_equal(
            np.asarray(shard.pos),
            np.asarray(whole.arrival_row[me * t_local : (me + 1) * t_local]),
        )
        np.testing.assert_array_equal(
            np.asarray(shard.mirror_pos),
            np.asarray(whole.mirror_row[me * t_local : (me + 1) * t_local]),
        )
        whole_rows = np.asarray(host.local_slab_rows(whole, me, shard_stride=stride))
        shard_rows = np.asarray(host.local_slab_rows(shard, me, shard_stride=stride))
        whole_live = whole_rows < stride
        shard_live = shard_rows < stride
        np.testing.assert_array_equal(whole_live, shard_live)
        np.testing.assert_array_equal(whole_rows[whole_live], shard_rows[shard_live])
        for builder in (
            host.shard_transport_tables_in_blocks,
            host.shard_push_tables_in_rows,
            host.shard_expert_slabs,
        ):
            _assert_arrays_equal(
                builder(whole, me, e_total=e_total, ep=ep),
                builder(shard, me, e_total=e_total, ep=ep),
                shard=me,
            )
        np.testing.assert_array_equal(
            np.asarray(host.shard_token_gather(whole, me, shard_stride=stride)),
            np.asarray(host.shard_token_gather(shard, me, shard_stride=stride)),
        )
        whole_experts = host.shard_expert_slabs(whole, me, e_total=e_total, ep=ep)
        shard_experts = host.shard_expert_slabs(shard, me, e_total=e_total, ep=ep)
        whole_visit = host.expert_visit_list(whole_experts[0], g_local)
        shard_visit = host.expert_visit_list(shard_experts[0], g_local)
        _assert_arrays_equal(whole_visit, shard_visit, shard=me)
        if all_padded:
            assert int(np.asarray(whole_visit[1]).item()) == 0


def test_combine_arrivals_isolates_nan_on_unrouted_padded_tokens():
    """NaN arrival rows stay isolated to padded rows and zero out via row_routes."""
    from sglang_tpu.moe.pallas.fused_moe_v2.layer import _combine_arrivals

    # Use t_local=8 so combine_step_tokens(t_local) is 0 and the XLA epilogue runs
    # on CPU without invoking the Pallas TPU combine kernel.
    t_local, topk, lane_blocks, lanes, tile_m = 8, 4, 2, 128, 128
    recv_rows = 32
    arrivals = np.ones((recv_rows, lane_blocks, lanes), dtype=np.float32)
    arrival_scales = np.ones((4, tile_m), dtype=np.float32)

    # Sentinel pairs receive `pos = mirror_pos =` their rank among sentinel pairs
    # within the routing block (`[0, block)`). Poison the entire range `[0, 16)`
    # that the 4 padded tokens (`4 * topk = 16` pairs) index into.
    sentinel_ranks = np.arange(4 * topk, dtype=np.int32).reshape(4, topk)
    arrivals[: 4 * topk] = np.nan
    arrival_scales[0, : 4 * topk] = np.nan

    pos = np.full((t_local, topk), 16, dtype=np.int32)
    mirror_pos = np.full((t_local, topk), 16, dtype=np.int32)
    topk_weights = np.full((t_local, topk), 0.25, dtype=np.float32)

    # Mark rows 4..7 as padded: pos and mirror_pos span [0, 16), topk_weights=0.0.
    pos[4:] = sentinel_ranks
    mirror_pos[4:] = sentinel_ranks
    topk_weights[4:] = 0.0
    row_routes = jnp.asarray([[True]] * 4 + [[False]] * 4)

    combined = _combine_arrivals(
        jnp.asarray(arrivals),
        jnp.asarray(arrival_scales),
        jnp.asarray(pos),
        jnp.asarray(mirror_pos),
        jnp.asarray(topk_weights),
        jnp.bfloat16,
    )
    out = np.asarray(jnp.where(row_routes, combined, jnp.zeros_like(combined)))
    assert np.isfinite(out).all()
    np.testing.assert_allclose(out[:4].astype(np.float32), 1.0)
    np.testing.assert_array_equal(
        out[4:].astype(np.float32), np.zeros((4, lane_blocks * lanes), np.float32)
    )


@pytest.mark.parametrize("scoring_fn", ["softmax", "sigmoid", "sqrtsoftplus"])
def test_row_routes_rejects_nan_and_neg_inf_across_all_scoring_fns(scoring_fn):
    """Both NaN-masked rows and -inf replica-padded rows must return False."""
    from sglang_tpu.moe.pallas.fused_moe_v2.layer import _apply_scoring_fn, _row_routes

    gate_l = jnp.asarray(
        [
            [0.5, -0.2, 1.1, 0.0],
            [np.nan, np.nan, np.nan, np.nan],
            [-np.inf, -np.inf, -np.inf, -np.inf],
            [-np.inf, 0.0, -np.inf, -np.inf],
        ],
        dtype=jnp.float32,
    )
    scores = _apply_scoring_fn(gate_l, scoring_fn)
    routes = np.asarray(_row_routes(scores, gate_l))
    np.testing.assert_array_equal(routes, np.array([[True], [False], [False], [True]]))


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "t_local,topk,e_total,quantized,width",
    [
        (288, 6, 384, True, 2560),  # DP8/DP16 C384-per-host: unchanged
        (144, 6, 384, True, 1536),  # DP32 at 24 per rank: unchanged
        (288, 6, 392, True, 2688),  # DP8 with one spare slot per rank
        (144, 6, 416, True, 1664),  # DP32 with one spare slot per rank
        (240, 3, 128, True, 1152),  # the drafter at DP8
        (120, 3, 160, True, 768),  # the drafter at DP32 with 5 slots
        (256, 4, 32, False, 1152),  # the kernel tests' bf16 shape
    ],
)
def test_payload_width_is_lane_aligned_and_old_widths_are_unchanged(
    t_local, topk, e_total, quantized, width
):
    idx, count_at, got = layer._exchange_layout(t_local, topk, e_total, quantized)
    assert got == width and got % layer.HIDDEN_LANE_BLOCK == 0
    assert (
        idx % layer.HIDDEN_LANE_BLOCK == 0 and count_at % layer.HIDDEN_LANE_BLOCK == 0
    )
    assert count_at + e_total <= got


@pytest.mark.cpu_test
@pytest.mark.parametrize("e_total", [384, 392, 416])
def test_pack_and_unpack_round_trip_with_a_padded_tail(e_total):
    t_local, topk, ep = 144, 6, 2
    lay = layer._exchange_layout(t_local, topk, e_total, True)
    rng = np.random.default_rng(e_total)
    pairs = [
        rng.integers(0, e_total, size=t_local * topk).astype(np.int32)
        for _ in range(ep)
    ]
    scales = [rng.integers(0, 2**30, size=t_local).astype(np.int32) for _ in range(ep)]
    counts = [np.bincount(p, minlength=e_total).astype(np.int32) for p in pairs]
    packed = [
        layer._pack_routing_exchange(
            jnp.asarray(p), jnp.asarray(s), jnp.asarray(c), lay
        )
        for p, s, c in zip(pairs, scales, counts)
    ]
    assert all(p.shape == (lay[-1],) for p in packed)
    exchange = jnp.stack(packed)
    got_pairs, got_bits, got_counts = layer._unpack_routing_exchange(
        exchange, lay, t_local, topk, e_total
    )
    np.testing.assert_array_equal(np.asarray(got_pairs), np.stack(pairs))
    np.testing.assert_array_equal(np.asarray(got_bits), np.concatenate(scales))
    np.testing.assert_array_equal(np.asarray(got_counts), np.stack(counts))


@pytest.mark.cpu_test
def test_unpermute_load_to_ep_rank_order_inverts_mesh_relabeling():
    """Slot counts gathered in mesh order map back to EP-rank slot order."""
    ep, g_local = 4, 6
    e_total = ep * g_local
    mesh_ep_ranks = (2, 0, 3, 1)
    rng = np.random.default_rng(19)
    ep_slots = rng.integers(0, e_total, size=(32, 4), dtype=np.int32)
    mesh_slots = np.asarray(
        layer._relabel_expert_ids_to_mesh_order(
            jnp.asarray(ep_slots), g_local=g_local, mesh_ep_ranks=mesh_ep_ranks
        )
    )
    mesh_counts = np.bincount(mesh_slots.ravel(), minlength=e_total).astype(np.int32)
    ep_counts = np.bincount(ep_slots.ravel(), minlength=e_total).astype(np.int32)
    unpermuted = np.asarray(
        layer._unpermute_load_to_ep_rank_order(
            jnp.asarray(mesh_counts), g_local=g_local, mesh_ep_ranks=mesh_ep_ranks
        )
    )
    np.testing.assert_array_equal(unpermuted, ep_counts)


def test_push_segments_preserve_row_counts_and_destinations():
    """Every non-padding routing pair is sent once to its destination slot."""
    ep, tokens, local_experts, topk = 4, 64, 2, 2
    experts = ep * local_experts
    ids = (np.arange(ep * tokens)[:, None] + np.arange(topk)) % experts
    ids[::7] = experts
    counts = np.stack(
        [
            np.bincount(rows.ravel(), minlength=experts + 1)[:experts]
            for rows in ids.reshape(ep, tokens, topk)
        ]
    ).astype(np.int32)
    by_dest = jnp.asarray(counts)
    runs = push_host.run_tables(by_dest)
    for rank in (0, ep - 1):
        starts = np.cumsum(counts[rank]) - counts[rank]
        segments, metadata, _ = push_host.push_dispatch_segments(
            runs[3],
            runs[2],
            by_dest,
            jnp.int32(rank),
            jnp.asarray(starts),
            e_total=experts,
            ep=ep,
        )
        segments = np.asarray(segments).reshape(3, -1)
        seen = np.zeros(experts, np.int32)
        for packed, start in zip(segments[0], segments[1]):
            size = int(packed) & 65535
            if size:
                dest, local = int(packed) >> 24, (int(packed) >> 16) & 255
                expert = dest * local_experts + local
                assert start == starts[expert]
                seen[expert] += size
        np.testing.assert_array_equal(seen, counts[rank])
        received = counts[:, rank * local_experts : (rank + 1) * local_experts].sum(0)
        np.testing.assert_array_equal(
            np.asarray(metadata)[local_experts + 1 : 2 * local_experts + 1], received
        )


@pytest.mark.parametrize(
    "options,match",
    [
        ({"dispatch": "scatter"}, "dispatch must be one of"),
        ({"push_options": {"sc_prepush": 1}}, 'need dispatch="push"'),
        ({"shared_limit": 10.0}, 'need dispatch="push"'),
        ({"dispatch": "push", "stage": "route"}, "fused stage only"),
        (
            {"dispatch": "push", "push_options": {"sc_pre_push": 1}},
            "unknown push_options",
        ),
        (
            {"dispatch": "push", "push_options": {"early_scale_scatter": 3}},
            "early_scale_scatter is 0, 1 or 2",
        ),
        (
            {"dispatch": "push", "push_options": {"dispatch_ahead": 0}},
            "dispatch_ahead must be >= 1",
        ),
        (
            {"dispatch": "push", "push_options": {"dispatch_ahead": -1}},
            "dispatch_ahead must be >= 1",
        ),
        ({"dispatch": "push", "shared_limit": 10.0}, "requires shared_expert"),
    ],
)
def test_public_dispatch_rejects_invalid_options(options, match):
    with pytest.raises(ValueError, match=match):
        layer.fused_ep_moe_v2(
            None,
            None,
            None,
            None,
            None,
            None,
            topk=6,
            renormalize=True,
            mesh=None,
            capacity=128,
            **options,
        )


def test_push_option_inventory_matches_the_public_wrapper():
    """A new push keyword must be forwarded or exposed as an explicit option."""
    from inspect import signature

    from sglang_tpu.moe.pallas.fused_moe_v2.push_fused_moe import (
        PUSH_OPTIONS,
        fused_ep_moe_push,
    )

    options = signature(fused_ep_moe_push).parameters.keys()
    forwarded = signature(layer.fused_ep_moe_v2).parameters.keys()
    assert set(PUSH_OPTIONS) == options - forwarded


@pytest.mark.parametrize(
    "tokens,ep,generation,expected",
    [
        (288, 16, 7, True),
        (289, 16, 7, False),
        (288, 8, 7, False),
        (288, 16, 6, False),
        (288, 16, -1, False),
    ],
)
def test_push_metadata_admission_checks_geometry_and_target(
    monkeypatch, tokens, ep, generation, expected
):
    monkeypatch.setattr(fusion, "get_tpu_generation", lambda: generation)
    i32 = jax.ShapeDtypeStruct((1,), jnp.int32)
    gathered = SimpleNamespace(
        topk=6, n_tokens=tokens * ep, local_blocks=i32, block_hist=i32
    )
    problem = routing.routing_problem(
        gathered,
        (i32,) * 4,
        i32,
        e_total=384,
        ep=ep,
        t_local=tokens,
        block=host.routing_block(tokens, 6),
        tile_m=128,
        shard_stride=host.ragged_stride_bound(tokens * ep, 6, 384, 128),
    )
    assert (
        fusion.admit("routing", problem, tokens=tokens, buckets=fusion.ROUTING_TOKENS)
        is expected
    )


@pytest.mark.parametrize("interpret", [True, False], ids=["interpret", "tpu"])
@pytest.mark.parametrize("scenario", ["uniform", "padded", "all_padded"])
def test_ep16_fused_metadata_matches_native_tables(monkeypatch, interpret, scenario):
    """Compare all consumer tables at the admitted EP16 geometry on one chip."""
    if interpret:
        device = jax.devices("cpu")[0]
        monkeypatch.setattr(fusion, "get_tpu_generation", lambda: 7)
    else:
        devices = jax.devices()
        if devices[0].platform != "tpu":
            pytest.skip("requires a v7 TPU for routing metadata lowering")
        device = devices[0]
        with jax.default_device(device):
            if fusion.get_tpu_generation() != 7:
                pytest.skip("requires a v7 TPU for routing metadata lowering")
    ep, tokens, experts, topk = 16, 288, 384, 6
    block = host.routing_block(tokens, topk)
    kwargs = dict(
        e_total=experts,
        ep=ep,
        t_local=tokens,
        block=block,
        tile_m=128,
        shard_stride=host.ragged_stride_bound(ep * tokens, topk, experts, 128),
    )
    rng = np.random.default_rng(42)
    choices = experts if scenario == "uniform" else 24
    ids = np.stack(
        [rng.choice(choices, topk, replace=False) for _ in range(ep * tokens)]
    )
    if scenario == "padded":
        ids[::3] = experts
        ids[7 * tokens : 8 * tokens] = experts
    elif scenario == "all_padded":
        ids[:] = experts
    counts = np.stack(
        [
            np.bincount(rows.ravel(), minlength=experts + 1)[:experts]
            for rows in ids.reshape(ep, tokens, topk)
        ]
    ).astype(np.int32)
    fused_calls = []
    fuse = partial(routing.fuse_function, interpret=interpret)

    def record_fusion(fn, args, *, name):
        fused_calls.append(name)
        return fuse(fn, args, name=name)

    monkeypatch.setattr(routing, "fuse_function", record_fusion)
    with jax.default_device(device):
        blocks = jnp.asarray(ids, jnp.int32).reshape(-1, block)
        rows_by_dest = jnp.asarray(counts)
        runs = push_host.run_tables(rows_by_dest)
        for rank in (0, 7, 15):
            local = blocks[
                rank * tokens * topk // block : (rank + 1) * tokens * topk // block
            ]
            gathered = host.GatheredPairs(
                blocks,
                local,
                host.pair_block_hist(local, experts),
                rows_by_dest,
                ep * tokens,
                topk,
            )
            me = jnp.int32(rank)
            fused_calls.clear()
            actual = routing.prepare_routing(me, gathered, runs, **kwargs)
            assert fused_calls == ["moe_push_routing_position_metadata"]
            fused_calls.clear()
            expected = routing.prepare_routing(
                me, gathered, runs, fuse_metadata=False, **kwargs
            )
            assert not fused_calls
            _assert_arrays_equal(
                jax.tree.leaves(actual), jax.tree.leaves(expected), shard=rank
            )


@pytest.mark.parametrize("tile_m,rows", [(64, 1), (128, 1), (256, 2), (512, 4)])
def test_mirror_rows_per_tile_keeps_128_lanes_above_a_lane_block(tile_m, rows):
    """A tile's mirror sublane above 128 lanes is stored as rows of 128."""
    assert host.mirror_rows_per_tile(tile_m) == rows


def test_mirror_rows_per_tile_refuses_a_partial_lane_row():
    with pytest.raises(ValueError):
        host.mirror_rows_per_tile(192)


@pytest.mark.parametrize(
    "capacity,expected_oscl_shape",
    [(64, (2, 1, 64)), (128, (2, 1, 128)), (256, (2, 2, 128))],
)
def test_vmem_scratch_arrays_oscl_vm_shape_follows_mirror_rows(
    capacity, expected_oscl_shape
):
    arrays = dict(
        (name, shape)
        for name, shape, _ in host.vmem_scratch_arrays(
            g_local=4,
            capacity=capacity,
            hidden=512,
            inter=256,
            nbuf=2,
            weight_format=host.WeightFormat.FP8,
        )
    )
    assert arrays["oscl_vm"] == expected_oscl_shape


def test_combine_arrivals_reads_128_lane_mirror_for_256_row_tiles():
    """Flattened 128-lane mirror rows for tile_m=256 match [sublanes, 256] bit-for-bit."""
    t_local, topk, lane_blocks, lanes, tile_m = 8, 4, 2, 128, 256
    sublanes = 6
    recv_rows = 40
    rng = np.random.default_rng(123)
    arrivals = rng.standard_normal((recv_rows, lane_blocks, lanes)).astype(np.float32)
    # Build a [sublanes, 256] logical mirror with NaNs in unwritten slots, then
    # store it as [sublanes * 2, 128] as the kernel now emits.
    logical_scales = np.full((sublanes, tile_m), np.nan, dtype=np.float32)
    pos = rng.integers(0, recv_rows, size=(t_local, topk), dtype=np.int32)
    # Sample mirror positions spanning both halves (< 128 and >= 128) of tiles.
    sub_idx = rng.integers(0, sublanes, size=(t_local, topk), dtype=np.int32)
    off_idx = rng.integers(0, tile_m, size=(t_local, topk), dtype=np.int32)
    off_idx[:, 0] = rng.integers(0, 128, size=t_local, dtype=np.int32)
    off_idx[:, 1] = rng.integers(128, 256, size=t_local, dtype=np.int32)
    mirror_pos = sub_idx * tile_m + off_idx
    chosen_scales = rng.uniform(0.1, 2.0, size=(t_local, topk)).astype(np.float32)
    for t in range(t_local):
        for k in range(topk):
            logical_scales[sub_idx[t, k], off_idx[t, k]] = chosen_scales[t, k]
    topk_weights = rng.uniform(0.05, 0.5, size=(t_local, topk)).astype(np.float32)

    stored_128 = logical_scales.reshape(sublanes * 2, 128)
    out_128 = layer._combine_arrivals(
        jnp.asarray(arrivals),
        jnp.asarray(stored_128),
        jnp.asarray(pos),
        jnp.asarray(mirror_pos),
        jnp.asarray(topk_weights),
        jnp.float32,
    )
    out_256 = layer._combine_arrivals(
        jnp.asarray(arrivals),
        jnp.asarray(logical_scales),
        jnp.asarray(pos),
        jnp.asarray(mirror_pos),
        jnp.asarray(topk_weights),
        jnp.float32,
    )
    assert np.isfinite(np.asarray(out_128)).all()
    np.testing.assert_array_equal(np.asarray(out_128), np.asarray(out_256))


@pytest.mark.parametrize("dispatch", ["all_gather", "push"])
def test_256_row_tile_kernels_lower_for_tpu7x(dispatch):
    """Both all_gather and push MoE kernels with capacity=256 lower cleanly on TPU7x."""
    from jax import export
    from jax.sharding import (
        AbstractDevice,
        AbstractMesh,
        NamedSharding,
    )
    from jax.sharding import PartitionSpec as P
    from jax.sharding import (
        use_abstract_mesh,
    )

    from sglang_tpu.moe.pallas.fused_moe_v2 import kernel as moe_kernel
    from sglang_tpu.moe.pallas.fused_moe_v2.push_fused_moe import kernel as push_kernel

    ep, g_local, hidden, inter, capacity = 8, 4, 512, 256, 256
    e_total = ep * g_local
    t_local, topk = 64, 4
    T = ep * t_local
    stride = host.ragged_stride_bound(T, topk, e_total, capacity)
    recv_rows = host.align_up(t_local * topk + (host.ROWBLK - 1) * e_total, host.ROWBLK)
    lane_blocks = host.row_lane_blocks(hidden)
    scale_rows = host.act_scale_slab_rows(stride)

    mesh = AbstractMesh(
        (ep,),
        ("d",),
        abstract_device=AbstractDevice("TPU7x", 1, "tpu"),
    )
    rep = NamedSharding(mesh, P())
    sds = lambda shape, dtype: jax.ShapeDtypeStruct(shape, dtype, sharding=rep)

    with use_abstract_mesh(mesh):
        tables = tuple(sds((g_local, ep), jnp.int32) for _ in range(5))
        expert_rows = sds((g_local,), jnp.int32)
        expert_base = sds((g_local,), jnp.int32)
        act_scales = sds((scale_rows, host.HIDDEN_LANE_BLOCK), jnp.float32)
        w1 = sds((g_local, hidden, 2 * inter), host.FP8)
        w2 = sds((g_local, inter, hidden), host.FP8)
        w1s = sds((g_local, 2 * inter), jnp.float32)
        w2s = sds((g_local, hidden), jnp.float32)
        visit = sds((g_local,), jnp.int32)
        counts = sds((host.N_COUNTS, ep), jnp.int32)
        rank = sds((1, 1), jnp.int32)

        if dispatch == "all_gather":
            kfn = moe_kernel.build_fused_ep_moe_kernel(
                g_local=g_local,
                capacity=capacity,
                hidden=hidden,
                inter=inter,
                ep=ep,
                ragged_rows_alloc=stride,
                weight_format=host.WeightFormat.FP8,
            )
            token_gather = sds(
                (stride + host.token_gather_window_rows(capacity),), jnp.int32
            )
            act_q = sds((T, lane_blocks, host.HIDDEN_LANE_BLOCK), host.FP8)
            args = (
                tables,
                token_gather,
                expert_rows,
                expert_base,
                act_q,
                act_scales,
                w1,
                w2,
                w1s,
                w2s,
                visit,
                counts,
                rank,
            )
            body = lambda tbls, tg, er, eb, aq, asc, w1_, w2_, w1s_, w2s_, v, c, r: kfn(
                tbls,
                tg,
                er,
                eb,
                aq,
                asc,
                w1_,
                w2_,
                w1s_,
                w2s_,
                recv_rows=recv_rows,
                visit=v,
                counts=c,
                rank=r,
            )
        else:
            kfn = push_kernel.build_push_moe_kernel(
                g_local=g_local,
                capacity=capacity,
                hidden=hidden,
                inter=inter,
                ep=ep,
                ragged_rows_alloc=stride,
                weight_format=host.WeightFormat.FP8,
                push_tokens=t_local,
                sc_prepush=1,
            )
            act_q_sorted = sds(
                (t_local * topk, lane_blocks, host.HIDDEN_LANE_BLOCK), host.FP8
            )
            dpairs = sds((3 * ep * g_local,), jnp.int32)
            dmeta = sds((2 * g_local + 3,), jnp.int32)
            slab = sds((stride, lane_blocks, host.HIDDEN_LANE_BLOCK), host.FP8)
            args = (
                tables,
                expert_rows,
                expert_base,
                act_q_sorted,
                act_scales,
                w1,
                w2,
                w1s,
                w2s,
                visit,
                counts,
                rank,
                dpairs,
                dmeta,
                slab,
            )
            body = (
                lambda tbls, er, eb, aq, asc, w1_, w2_, w1s_, w2s_, v, c, r, dp, dm, sl: (
                    kfn(
                        tbls,
                        er,
                        eb,
                        aq,
                        asc,
                        w1_,
                        w2_,
                        w1s_,
                        w2s_,
                        recv_rows=recv_rows,
                        visit=v,
                        counts=c,
                        rank=r,
                        dispatch=(dp, dm),
                        slab=sl,
                    )
                )
            )

        sm = jax.shard_map(
            body,
            mesh=mesh,
            in_specs=jax.tree.map(lambda _: P(), args),
            out_specs=(P(), P()),
            check_vma=False,
        )
        exported = export.export(jax.jit(sm), platforms=("tpu",))(*args)

        assert "tpu_custom_call" in exported.mlir_module()
        out_avals = exported.out_avals
        assert out_avals[1].shape == (
            host.arrival_mirror_rows(recv_rows, e_total, capacity) * 2,
            128,
        )


def test_agq_min_local_tokens_parameter_default():
    from inspect import signature

    param = signature(layer.fused_ep_moe_v2).parameters["agq_min_local_tokens"]
    assert param.default == layer.AGQ_MIN_LOCAL_TOKENS == 1024


_V7X = SimpleNamespace(smem_capacity_bytes=1 << 20)  # one TPU v7x core


@pytest.mark.parametrize(
    "t_local,topk,scale_words,fits",
    [
        (8192, 10, None, True),  # 640 KiB <= 992 KiB
        (12288, 10, None, True),  # 960 KiB
        (16384, 8, None, False),  # 1,024 KiB
        (16384, 10, None, False),  # 1,280 KiB, vllm-project/vllm-torchtpu#3694
        (4096, 10, 128, True),  # fused scales: 480 KiB + 0.5 KiB
        (8192, 10, 128, True),  # 960 KiB + 0.5 KiB
        (12288, 10, 128, False),  # 1,440 KiB + 0.5 KiB
    ],
)
def test_combine_tables_fit_the_chips_smem_less_headroom(
    t_local, topk, scale_words, fits
):
    assert (
        kernel.combine_tables_fit(t_local, topk, scale_words=scale_words, info=_V7X)
        is fits
    )


def _combine_args(t_local, topk, recv_rows=64, lane_blocks=1, tile_m=128):
    rng = np.random.default_rng(0)
    arrivals = rng.standard_normal((recv_rows, lane_blocks, 128)).astype(np.float32)
    arrival_scales = rng.uniform(0.5, 1.5, (4, tile_m)).astype(np.float32)
    pos = rng.integers(0, recv_rows, (t_local, topk)).astype(np.int32)
    mirror_pos = rng.integers(0, 4 * tile_m, (t_local, topk)).astype(np.int32)
    weights = rng.uniform(0, 1, (t_local, topk)).astype(np.float32)
    expected = np.einsum(
        "tk,tkh->th",
        weights * arrival_scales.reshape(-1)[mirror_pos],
        arrivals.reshape(recv_rows, -1)[pos],
    )
    args = tuple(
        jnp.asarray(a) for a in (arrivals, arrival_scales, pos, mirror_pos, weights)
    )
    return args, expected


def _smem(monkeypatch, capacity):
    info = SimpleNamespace(smem_capacity_bytes=capacity)
    monkeypatch.setattr(kernel.pltpu, "get_tpu_info", lambda: info)


def _no_kernel(**kwargs):
    raise AssertionError(f"the combine kernel was built over SMEM: {kwargs}")


def test_combine_arrivals_uses_xla_when_tables_overflow_smem(monkeypatch):
    t_local, topk = 256, 10  # 20 KiB of tables
    assert kernel.combine_step_tokens(t_local)
    _smem(monkeypatch, host.SMEM_HEADROOM_BYTES + 16 * 1024)
    monkeypatch.setattr(layer, "build_combine_kernel", _no_kernel)
    args, expected = _combine_args(t_local, topk)
    got = layer._combine_arrivals(*args, jnp.float32)
    np.testing.assert_allclose(np.asarray(got), expected, rtol=1e-5, atol=1e-5)


def test_combine_arrivals_uses_kernel_when_tables_fit(monkeypatch):
    t_local, topk = 256, 10
    _smem(monkeypatch, 1 << 20)
    sentinel = jnp.zeros((t_local, 128), jnp.float32)
    built = {}

    def fake_builder(**kwargs):
        built.update(kwargs)
        return lambda arrivals, coef, rows: sentinel

    monkeypatch.setattr(layer, "build_combine_kernel", fake_builder)
    args, _ = _combine_args(t_local, topk)
    assert layer._combine_arrivals(*args, jnp.float32) is sentinel
    assert (built["t_local"], built["topk"]) == (t_local, topk)


def test_push_combine_falls_back_to_plain_kernel_when_fused_tables_overflow(
    monkeypatch,
):
    """Fused scales need 30 KiB of tables here and the plain build 20 KiB; a
    24 KiB budget keeps the plain kernel and skips the fused one."""
    t_local, topk = 256, 10
    _smem(monkeypatch, host.SMEM_HEADROOM_BYTES + 24 * 1024)
    monkeypatch.setattr(push_layer, "build_combine_kernel", _no_kernel)
    sentinel = jnp.zeros((t_local, 128), jnp.float32)
    monkeypatch.setattr(
        layer,
        "build_combine_kernel",
        lambda **kwargs: lambda arrivals, coef, rows: sentinel,
    )
    args, _ = _combine_args(t_local, topk)
    assert push_layer._combine_arrivals_fs(*args, jnp.float32) is sentinel


def test_build_combine_kernel_rejects_oversized_tables_and_unaligned_tokens(
    monkeypatch,
):
    """A direct build raises ValueError instead of failing Mosaic's SMEM
    allocation; the fused build checks its mirror when it is called."""
    pltpu = kernel.pltpu
    v7x = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)
    monkeypatch.setattr(pltpu, "get_tpu_info", lambda: v7x)
    build = partial(
        kernel._build_combine_kernel,
        hidden=128,
        lane_blocks=1,
        wire_dtype=jnp.float32,
        out_dtype=jnp.float32,
    )
    with pytest.raises(ValueError, match="t_local=8"):
        build(t_local=8, topk=10)
    with pytest.raises(ValueError, match=r"1310720 bytes.*1015808-byte SMEM budget"):
        build(t_local=16384, topk=10)
    t_local, topk = 8192, 10  # 960 KiB of fused tables before the mirror
    fused = build(t_local=t_local, topk=topk, fuse_scales=True)
    tables = jnp.zeros((t_local, topk), jnp.int32)
    with pytest.raises(ValueError, match=r"1048576 bytes"):
        fused(
            jnp.zeros((64, 1, 128), jnp.float32),
            jnp.zeros((64, 256), jnp.float32),  # 64 KiB mirror
            tables,
            tables.astype(jnp.float32),
            tables,
        )


@pytest.mark.parametrize(
    "push,t_local,uses_kernel",
    [(False, 12288, True), (False, 16384, False), (True, 8192, True)],
    ids=["t12288_kernel", "t16384_xla", "push_t8192_fused"],
)
def test_combine_at_prefill_buckets_compiles_and_matches_reference(
    push, t_local, uses_kernel
):
    """The vllm-project/vllm-torchtpu#3694 prefill buckets on the chip (top-10,
    hidden 4096).

    12288 x 10 (960 KiB of pos and coef) must compile on the plain kernel and
    16384 x 10 (1,280 KiB) takes the XLA epilogue. Push's fused build at
    8192 x 10 with a 32 KiB mirror sits exactly on the 992 KiB budget, so it
    is the shape that shows whether SMEM_HEADROOM_BYTES is enough.
    """
    devices = jax.devices()
    if devices[0].platform != "tpu":
        pytest.skip("requires a TPU to compile the combine kernel")
    topk, lane_blocks, lanes, tile_m = 10, 32, 128, 128
    hidden = lane_blocks * lanes
    recv_rows, scale_sublanes = 8192, 64
    rng = np.random.default_rng(0)
    arrivals_f32 = rng.standard_normal((recv_rows, lane_blocks, lanes), np.float32)
    scales = rng.uniform(0.5, 1.5, (scale_sublanes, tile_m)).astype(np.float32)
    pos = rng.integers(0, recv_rows, (t_local, topk), dtype=np.int32)
    mirror_pos = rng.integers(0, scale_sublanes * tile_m, (t_local, topk), np.int32)
    weights = rng.uniform(0.0, 1.0, (t_local, topk)).astype(np.float32)

    with jax.default_device(devices[0]):
        scale_words = scales.size if push else None
        assert (
            bool(kernel.combine_step_tokens(t_local))
            and kernel.combine_tables_fit(t_local, topk, scale_words=scale_words)
        ) is uses_kernel
        arrivals = jnp.asarray(arrivals_f32).astype(jnp.float8_e4m3fn)
        combine = push_layer._combine_arrivals_fs if push else layer._combine_arrivals
        combined = combine(
            arrivals,
            jnp.asarray(scales),
            jnp.asarray(pos),
            jnp.asarray(mirror_pos),
            jnp.asarray(weights),
            jnp.bfloat16,
        )
        out = np.asarray(combined.astype(jnp.float32))
        rows_f32 = np.asarray(arrivals.astype(jnp.float32)).reshape(recv_rows, hidden)

    assert out.shape == (t_local, hidden)
    sample = rng.choice(t_local, size=64, replace=False)
    coef = weights[sample] * scales.reshape(-1)[mirror_pos[sample]]
    expected = np.einsum("sk,skh->sh", coef, rows_f32[pos[sample]])
    np.testing.assert_allclose(out[sample], expected, rtol=2e-2, atol=2e-2)


if __name__ == "__main__":
    import pytest

    sys.exit(pytest.main([__file__]))
