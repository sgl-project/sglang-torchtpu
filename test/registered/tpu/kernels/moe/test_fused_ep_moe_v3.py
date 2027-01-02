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
"""Device test for the fused EP MoE kernel of Muse's SP prefill
(sglang_tpu.moe.pallas.fused_moe_v3), in pure JAX.

shard_moe_fn runs inside the caller's shard_map over an 8-way expert axis
and returns every (token, slot) pair's unweighted expert row. The gate is
that output against a float32 dense reference over the same fp4 experts:
e4m3 token rows times their row scales, fp4 weights times their bf16 block
scales, SiLU(gate) * up, then the down projection. The experts reach the
kernel in decode EP's layout (u32 words of e2m1 codes along the
contraction, w13's columns per chunk [gate | up]); the reference reads the
natural layout of the same codes.
"""

import numpy as np

from sglang.test.ci.ci_register import register_tpu_ci

register_tpu_ci(
    est_time=300,
    suite="nightly-tpu-4-v7",
    nightly=True,
    chips=4,
    labels=["singlehost", "infra"],
)

import jax
import jax.numpy as jnp
import pytest
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P

pytestmark = pytest.mark.multichip

AXIS = "ep"
TP = 8
HIDDEN = 2048
INTER = 4096
EXPERTS = 64
TOP_K = 8
TOKENS_PER_SHARD = 128
WEIGHT_BLOCK = 256
# The batch-wide and worst-pair relative L2 bands against the f32 reference:
# the kernel rounds the intermediate to fp8 per activation block and sums
# the scaled partials in bf16. Measured on tpu7x at this shape: 0.0283 and
# 0.0329 (128 and 512 tokens a shard alike).
BATCH_L2_MAX = 0.04
PAIR_L2_MAX = 0.05


@pytest.fixture(scope="module", autouse=True)
def _require_eight_devices():
    """Skip unless this host has the eight-way slice (a fixture, so the PJRT
    client is not built while pytest collects)."""
    if jax.device_count() < TP:
        pytest.skip(f"needs {TP} devices, this host has {jax.device_count()}")


def chunk_cols(two_i, chunk):
    """decode EP's w13 column order: chunk j's gate columns, then its up
    columns (muse_megakernel.common.ep_layout.chunk_cols)."""
    i = two_i // 2
    j = np.arange(i // chunk)[:, None, None]
    half = np.arange(2)[None, :, None] * i
    return (half + j * chunk + np.arange(chunk)[None, None, :]).reshape(-1)


def pack_fp4_rows(codes):
    """[E, K, N] e2m1 codes (uint8, 0..15) -> int32 words [E, K / 8, N],
    nibble j of word w = row 8w + j."""
    e, k, n = codes.shape
    c = codes.astype(np.uint32).reshape(e, k // 8, 8, n)
    words = np.zeros((e, k // 8, n), np.uint32)
    for j in range(8):
        words |= c[:, :, j, :] << np.uint32(4 * j)
    return words.view(np.int32)


def fp4_values(codes):
    """e2m1 codes -> their float32 values."""
    table = np.array(
        [0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6],
        np.float32,
    )
    return table[codes]


def make_case(seed=0):
    rng = np.random.default_rng(seed)
    tokens = TP * TOKENS_PER_SHARD
    w13 = rng.integers(0, 16, (EXPERTS, HIDDEN, 2 * INTER), dtype=np.uint8)
    w2 = rng.integers(0, 16, (EXPERTS, INTER, HIDDEN), dtype=np.uint8)
    s13 = rng.uniform(0.5, 1.5, (EXPERTS, HIDDEN // WEIGHT_BLOCK, 2 * INTER))
    s2 = rng.uniform(0.5, 1.5, (EXPERTS, INTER // WEIGHT_BLOCK, HIDDEN))
    s13 = (s13 / (4 * np.sqrt(HIDDEN))).astype(jnp.bfloat16)
    s2 = (s2 / (4 * np.sqrt(INTER))).astype(jnp.bfloat16)
    x = rng.standard_normal((tokens, HIDDEN)).astype(np.float32)
    amax = np.abs(x).max(axis=1, keepdims=True)
    row_scales = (amax / 448.0).astype(np.float32)
    x8 = (x / row_scales).astype(jnp.float8_e4m3fn)
    ids = np.argsort(rng.random((tokens, EXPERTS)), axis=1)[:, :TOP_K]
    return dict(
        w13=w13, w2=w2, s13=s13, s2=s2, x8=x8, row_scales=row_scales,
        ids=ids.astype(np.int32),
    )  # fmt: skip


def reference_pairs(case):
    """[tokens, TOP_K, HIDDEN] f32: each pair's unweighted expert row."""
    x = np.asarray(case["x8"]).astype(np.float32) * case["row_scales"]
    blk = WEIGHT_BLOCK
    out = np.zeros((x.shape[0], TOP_K, HIDDEN), np.float32)
    for e in range(EXPERTS):
        t, k = np.nonzero(case["ids"] == e)
        if not len(t):
            continue
        s13 = np.repeat(np.asarray(case["s13"][e]).astype(np.float32), blk, axis=0)
        s2 = np.repeat(np.asarray(case["s2"][e]).astype(np.float32), blk, axis=0)
        w13 = fp4_values(case["w13"][e]) * s13
        w2 = fp4_values(case["w2"][e]) * s2
        h = x[t] @ w13
        act = h[:, :INTER] / (1 + np.exp(-h[:, :INTER])) * h[:, INTER:]
        out[t, k] = act @ w2
    return out


def kernel_pairs(case):
    """The kernel's pair rows, as [tokens, TOP_K, HIDDEN] f32."""
    from sglang_tpu.moe.pallas import fused_moe_v3

    el, ts = EXPERTS // TP, TOKENS_PER_SHARD
    chunk = INTER // TP
    cols = chunk_cols(2 * INTER, chunk)
    mesh = Mesh(np.array(jax.devices()[:TP]), (AXIS,))
    shard = NamedSharding(mesh, P(AXIS))
    fn = fused_moe_v3.shard_moe_fn(
        tokens_per_shard=ts,
        num_shards=TP,
        hidden=HIDDEN,
        inter=INTER,
        experts_per_shard=el,
        top_k=TOP_K,
        tile_rows=256,
        axis=AXIS,
        ep_chunk=chunk,
        weight_block=WEIGHT_BLOCK,
    )

    def body(x8, ids, w13, w2, s13, s2, me, row_scales):
        return fn(x8, ids, w13, w2, s13, s2, me, row_scales)

    args = [
        case["x8"],
        case["ids"],
        pack_fp4_rows(case["w13"][..., cols]),
        pack_fp4_rows(case["w2"]),
        np.asarray(case["s13"])[..., cols],
        case["s2"],
        np.arange(TP, dtype=np.int32),
        case["row_scales"],
    ]
    args = [jax.device_put(jnp.asarray(a), shard) for a in args]
    words = jax.jit(
        jax.shard_map(
            body,
            mesh=mesh,
            in_specs=(P(AXIS),) * len(args),
            out_specs=P(AXIS),
            check_vma=False,
        )  # fmt: skip
    )(*args)
    # int32 words [TP * TOP_K * ts, HIDDEN / 256, 128]: word j holds lane
    # blocks 2j (low half) and 2j + 1 (high half) of a bf16 row
    w = np.asarray(words).view(np.uint32)
    lo = (w << np.uint32(16)).view(np.float32)
    hi = (w & np.uint32(0xFFFF0000)).view(np.float32)
    rows = np.stack([lo, hi], axis=2).reshape(TP, TOP_K, ts, HIDDEN)
    return rows.transpose(0, 2, 1, 3).reshape(TP * ts, TOP_K, HIDDEN)


def test_pairs_match_the_dense_reference():
    case = make_case()
    got = kernel_pairs(case)
    want = reference_pairs(case)
    assert np.all(np.isfinite(got))
    batch = np.linalg.norm(got - want) / np.linalg.norm(want)
    pair = np.linalg.norm(got - want, axis=-1) / np.linalg.norm(want, axis=-1)
    assert batch < BATCH_L2_MAX, f"batch relative L2 {batch:.4f}"
    assert pair.max() < PAIR_L2_MAX, f"worst pair relative L2 {pair.max():.4f}"


def test_out_of_range_ids_leave_the_other_pairs_alone():
    """A pair whose id is outside the expert range (a padding token's)
    routes nowhere: every other pair's row stays bit-identical. Its own row
    holds another pair's values, which the caller weights by zero."""
    case = make_case(seed=1)
    bad = dict(case, ids=case["ids"].copy())
    bad["ids"][:64, 0] = EXPERTS + 3
    bad["ids"][64:128, 1] = -1
    got = kernel_pairs(bad)
    assert np.all(np.isfinite(got))
    keep = np.ones(got.shape[:2], bool)
    keep[:64, 0] = keep[64:128, 1] = False
    np.testing.assert_array_equal(got[keep], kernel_pairs(case)[keep])
